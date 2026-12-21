"""Write a run's manifest.json (format: schemas/README.md, "Finalized manifest").

A run's manifest is written twice. `start` runs before the first workflow: it records the
code commit, the hashes of the configuration, fault configuration and task set, and the
model digest and backend version of every endpoint, read from the Ollama server itself.
`finalize` runs after every log is closed: it counts the rows of each record file, checks
that no endpoint's model or backend changed during the run and that every record lies
between the start and end times, records the end time and validates the whole run
directory. It keeps the finalized manifest only if the run validates (--allow-invalid
keeps it anyway, for a run that crashed). Times come from the run's clock anchor
(mafb.inference.clock), the same timeline as the records. Export one anchor for the
whole run first (`eval "$(python -m mafb.clock_anchor)"`), so start, the run and finalize
share it even if the WSL clock jumps while the laptop sleeps: the command line refuses
to start without it, and finalize refuses an anchor more than 1 ms from the one start
recorded (the limit the fault join uses).

    python -m mafb.manifest start results/pilot1 pilot1.json
    ... run the workflows into results/pilot1 ...
    python -m mafb.manifest finalize results/pilot1

The spec file (paths are relative to the spec file's folder):

    {"run_id": "pilot1", "seed": 42, "fault_protocol": "proxy-v1",
     "prompt_version": "v0.2.0", "expected_workflow_count": 60,
     "config": "experiments.json", "fault_config": "faults/pilot.json",
     "task_set": "workload/pilot_questions.jsonl",
     "tokenizer_dir": "~/mafb-tokenizers/qwen2.5-1.5b-instruct",
         (or "tokenizer_id": "mock-whitespace" for a built-in test tokenizer; leave
          both out only for a run without computed token counts)
     "endpoints": {"edge_cpu": {"model": "qwen2.5:1.5b",
                                "ollama_url": "http://127.0.0.1:11434",
                                "hardware_tier": "cpu_laptop"}}}

A run whose attempts carry computed token counts must name its tokenizer here, and finalize
refuses attempts counted with any other. A pinned tokenizer (owner/name@commit) is
recorded with the SHA-256 of its files, and finalize checks the folder still holds them.

ollama_url is the Ollama server itself, not the fault proxy in front of it, so these
checks never appear in the proxy's event logs. Any other endpoint field (url,
quantization, num_parallel, keep_alive, ...) is copied into the manifest as information.
Joining fault evidence before or after finalize is fine: finalize counts
attempt_faults.jsonl if it is there, and the join updates the count if it runs later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RECORD_FILES = ("attempts.jsonl", "workflows.jsonl", "grades.jsonl")
FAULT_FILE = "attempt_faults.jsonl"
_DIGEST = re.compile(r"(?:sha256:)?[a-fA-F0-9]{64}")
_STRINGS = ("run_id", "fault_protocol", "prompt_version")
_PATHS = ("config", "fault_config", "task_set")
_ENDPOINT_REQUIRED = ("model", "ollama_url", "hardware_tier")
_ENDPOINT_RESERVED = ("model_digest", "backend_version")
CLOCK_TOLERANCE_S = 1.0     # manifest and record times may come from different processes
_CLOCK_HINT = ("Export the line printed by `python -m mafb.clock_anchor` once, before start, "
               "and keep it for the run and finalize.")


class ManifestError(Exception):
    """The manifest cannot be written truthfully; nothing was changed."""


def utc_now() -> str:
    """Now on the run's timeline: the process's clock anchor (shared through
    MAFB_CLOCK_ANCHOR when set), like every record time, not a fresh wall-clock read."""
    from .inference import clock
    return datetime.fromtimestamp(clock.now(), timezone.utc).isoformat(timespec="microseconds")


def _anchor() -> str:
    from .inference import clock
    return clock.anchor_string()


def _anchor_shared() -> bool:
    from .inference import clock
    return clock.SHARED


def _check_anchor(stored) -> None:
    """start and finalize must share one clock anchor, as the join requires of the logs
    (mafb.faults.MAX_ANCHOR_GAP_S): otherwise their times are on different timelines."""
    from .faults import MAX_ANCHOR_GAP_S
    from .inference import clock
    try:
        gap = abs(clock.anchor_offset(stored) - clock.anchor_offset(_anchor()))
    except (AttributeError, TypeError, ValueError):
        raise ManifestError("the manifest records no valid clock_anchor") from None
    if gap > MAX_ANCHOR_GAP_S:
        raise ManifestError(f"finalize runs on a different clock anchor from start (they "
                            f"differ by {gap:.3f} s). Finalize in the shell that started the "
                            f"run, or first: export {clock.ENV}={stored}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    except OSError as exc:
        raise ManifestError(f"{path}: {exc}") from None
    return h.hexdigest()


def _get_json(url: str, timeout: float):
    # Never through system proxies (HTTP_PROXY in WSL): same rule as the inference client.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception as exc:
        raise ManifestError(f"{url}: {exc}") from None


def probe_ollama(url: str, model: str, timeout: float = 5.0) -> dict:
    """Ask an Ollama server for its version and the digest of one installed model."""
    base = url.rstrip("/")
    version = _get_json(f"{base}/api/version", timeout)
    version = version.get("version") if isinstance(version, dict) else None
    if not isinstance(version, str) or not version.strip():
        raise ManifestError(f"{base}/api/version: no version reported")
    tags = _get_json(f"{base}/api/tags", timeout)
    models = tags.get("models") if isinstance(tags, dict) else None
    names = {model} | ({f"{model}:latest"} if ":" not in model else set())
    found = [m for m in models or [] if isinstance(m, dict)
             and (m.get("name") in names or m.get("model") in names)]
    if not found:
        raise ManifestError(f"{base}: model {model} is not installed")
    digest = found[0].get("digest")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ManifestError(f"{base}: model {model} has no valid digest ({digest!r})")
    return {"model_digest": digest, "backend_version": version}


def git_state(repo_dir) -> dict:
    """The checked-out commit and whether the code differs from it.

    Dirty means a tracked file changed or an untracked .py file exists; code_status lists
    them (at most 50), so a reviewer can see what differed."""
    def git(*args):
        try:
            out = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True,
                                 text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ManifestError(f"git {args[0]}: {exc}") from None
        if out.returncode != 0:
            raise ManifestError(f"git {args[0]} failed in {repo_dir}: {out.stderr.strip()}")
        return out.stdout

    commit = git("rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ManifestError(f"git rev-parse HEAD gave {commit!r}")
    changed = git("status", "--porcelain", "--untracked-files=no").splitlines()
    # Untracked Python files can change what runs; untracked results and logs cannot.
    new_code = git("ls-files", "--others", "--exclude-standard", "--", "*.py").splitlines()
    status = [line for line in changed if line.strip()] + [f"?? {p}" for p in new_code if p]
    return {"code_commit": commit, "code_dirty": bool(status), "code_status": status[:50]}


def _check_spec(spec) -> None:
    if not isinstance(spec, dict):
        raise ManifestError("the spec must be a JSON object")
    for key in _STRINGS:
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ManifestError(f"spec: {key} must be a nonempty string")
    if "/" in spec["run_id"]:
        raise ManifestError("spec: run_id must not contain '/'")
    if type(spec.get("seed")) is not int:
        raise ManifestError("spec: seed must be an integer")
    n = spec.get("expected_workflow_count")
    if type(n) is not int or n < 1:
        raise ManifestError("spec: expected_workflow_count must be a positive integer")
    for key in _PATHS:
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ManifestError(f"spec: {key} must be a file path")
    endpoints = spec.get("endpoints")
    if not isinstance(endpoints, dict) or not endpoints:
        raise ManifestError("spec: endpoints must name at least one endpoint")
    for name, ep in endpoints.items():
        if not isinstance(ep, dict):
            raise ManifestError(f"spec: endpoint {name} must be an object")
        for key in _ENDPOINT_REQUIRED:
            if not isinstance(ep.get(key), str) or not ep[key].strip():
                raise ManifestError(f"spec: endpoint {name} needs a nonempty {key}")
        for key in _ENDPOINT_RESERVED:
            if key in ep:
                raise ManifestError(f"spec: endpoint {name}: {key} is read from the server, "
                                    "not written in the spec")
    if spec.get("tokenizer_dir") and spec.get("tokenizer_id"):
        raise ManifestError("spec: give tokenizer_dir or tokenizer_id, not both")
    tid = spec.get("tokenizer_id")
    if tid is not None:
        from .tokenizer import is_pinned_id
        if not isinstance(tid, str) or not tid.strip():
            raise ManifestError("spec: tokenizer_id must be a nonempty string")
        if is_pinned_id(tid):
            raise ManifestError(f"spec: {tid} is a pinned tokenizer: give its tokenizer_dir, "
                                "so its files are recorded and checked")


def _resolve(base: Path, value: str) -> Path:
    path = Path(os.path.expanduser(value))
    return path if path.is_absolute() else base / path


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def start(run_dir, spec: dict, *, spec_dir=".", repo_dir=None, probe=probe_ollama,
          git=git_state, now=utc_now) -> dict:
    """Write the manifest of a run that has not begun. Refuses a used run directory."""
    _check_spec(spec)
    root, base = Path(run_dir), Path(spec_dir)
    if (root / "manifest.json").exists():
        raise ManifestError(f"{root / 'manifest.json'} exists: use a fresh run directory")
    used = [n for n in RECORD_FILES + (FAULT_FILE,) if (root / n).exists()]
    if used:
        raise ManifestError(f"{root} already holds {', '.join(used)}: use a fresh run directory")
    repo = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent.parent
    code = git(repo)                    # before anything is written, so it is the code that ran
    hashes = {f"{key}_sha256": _sha256_file(_resolve(base, spec[key])) for key in _PATHS}
    endpoints = {}
    for name, ep in spec["endpoints"].items():
        meta = {k: v for k, v in ep.items() if k != "ollama_url"}
        meta.update(probe(ep["ollama_url"], ep["model"]))
        meta["ollama_url"] = ep["ollama_url"]
        endpoints[name] = meta
    manifest = {
        "schema_version": _schema_version(),
        "run_id": spec["run_id"],
        "started_utc": now(),
        **code,
        "config_sha256": hashes["config_sha256"],
        "fault_config_sha256": hashes["fault_config_sha256"],
        "task_set_sha256": hashes["task_set_sha256"],
        "seed": spec["seed"],
        "fault_protocol": spec["fault_protocol"],
        "prompt_version": spec["prompt_version"],
        "expected_workflow_count": spec["expected_workflow_count"],
        "record_counts": {},
        "endpoints": endpoints,
        "task_set": spec["task_set"],
        "clock_anchor": _anchor(),
        "clock_anchor_shared": _anchor_shared(),
        "python": platform.python_version(),
        "client_host": platform.node(),
        "os": platform.platform(),
    }
    if spec.get("tokenizer_dir"):
        manifest["tokenizer"] = _tokenizer_info(_resolve(base, spec["tokenizer_dir"]))
    elif spec.get("tokenizer_id"):
        manifest["tokenizer"] = {"tokenizer_id": spec["tokenizer_id"], "files": None}
    for key in ("notes", "machine_owner", "power_state"):
        if key in spec:
            manifest[key] = spec[key]
    root.mkdir(parents=True, exist_ok=True)
    _write(root / "manifest.json", manifest)
    return manifest


def _schema_version():
    from .inference import SCHEMA_VERSION
    return SCHEMA_VERSION


def _tokenizer_info(folder: Path) -> dict:
    from .tokenizer import TokenizerError, verify_folder
    try:
        source = verify_folder(folder)
    except TokenizerError as exc:
        raise ManifestError(f"tokenizer: {exc}") from None
    info = {"tokenizer_id": f"{source['repo']}@{source['revision']}", "files": source["files"],
            "dir": str(folder.resolve())}
    try:
        import tokenizers
        info["tokenizers_version"] = tokenizers.__version__
    except ImportError:
        pass
    return info


def _read_counts(root: Path) -> tuple:
    from .validate import read_jsonl
    counts, records, problems = {}, {}, []
    for name in RECORD_FILES + (FAULT_FILE,):
        path = root / name
        if name == FAULT_FILE and not path.exists():
            continue
        if not path.exists():
            problems.append(f"{name}: missing")
            continue
        rows, errors = read_jsonl(path)
        problems.extend(errors)
        counts[name], records[name] = len(rows), rows
    if problems:
        raise ManifestError("records are not readable, so they cannot be counted: "
                            + "; ".join(problems[:5]) + (" ..." if len(problems) > 5 else ""))
    return counts, records


def finalize(run_dir, *, probe=probe_ollama, now=utc_now, recheck=True,
             force=False, allow_invalid=False) -> list:
    """Count the records, recheck the endpoints, record the end time, then validate.

    The finalized manifest is kept only if the whole run then validates; otherwise the
    previous manifest is put back and ManifestError lists the problems. With
    allow_invalid=True an invalid run is finalized anyway (for a run that crashed, say)
    and the validation errors are returned. Every other refusal changes nothing."""
    root = Path(run_dir)
    path = root / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"{path}: {exc}") from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("endpoints"), dict):
        raise ManifestError(f"{path}: not a manifest written by `start`")
    if manifest.get("ended_utc") and not force:
        raise ManifestError(f"{path} is already finalized; pass force=True (--force) "
                            "to recount")
    _check_anchor(manifest.get("clock_anchor"))
    counts, records = _read_counts(root)
    used = {r.get("endpoint") for r in records["attempts.jsonl"]}
    unknown = sorted(str(e) for e in used - manifest["endpoints"].keys())
    if unknown:
        raise ManifestError(f"attempts use endpoints the manifest never checked: "
                            f"{', '.join(unknown)}")
    _check_tokenizer(manifest.get("tokenizer"), records["attempts.jsonl"], recheck)
    if recheck:
        for name, meta in manifest["endpoints"].items():
            if name not in used:
                continue
            seen = probe(meta.get("ollama_url"), meta.get("model"))
            for key in _ENDPOINT_RESERVED:
                if seen[key] != meta.get(key):
                    raise ManifestError(f"endpoint {name}: {key} changed during the run "
                                        f"({meta.get(key)} -> {seen[key]})")
    ended = now()
    started = _parse(manifest.get("started_utc")).timestamp()
    if _parse(ended).timestamp() < started:
        raise ManifestError("the clock is before started_utc; the end time would be invalid")
    _check_span(records, started, _parse(ended).timestamp())
    original = path.read_bytes()
    manifest["ended_utc"] = ended
    manifest["record_counts"] = counts
    manifest["model_recheck"] = "ok" if recheck else "skipped"
    if manifest.get("tokenizer"):
        manifest["tokenizer_recheck"] = ("ok" if recheck and manifest["tokenizer"].get("files")
                                         else "skipped" if manifest["tokenizer"].get("files")
                                         else "not applicable")
    _write(path, manifest)
    from .validate import validate_run_directory
    errors = validate_run_directory(root)
    if errors and not allow_invalid:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(original)
        os.replace(tmp, path)
        raise ManifestError(f"the run does not validate, so it was not finalized "
                            f"({len(errors)} error(s)): " + "; ".join(errors[:5])
                            + (" ..." if len(errors) > 5 else ""))
    return errors


def _check_tokenizer(tok, attempts: list, recheck: bool) -> None:
    """Computed counts need a recorded tokenizer, and a pinned one its file hashes."""
    from .tokenizer import TokenizerError, is_pinned_id, verify_folder
    ids = sorted({r.get("tokenizer_id") for r in attempts} - {None})
    if not ids:
        return
    if not isinstance(tok, dict) or not isinstance(tok.get("tokenizer_id"), str):
        raise ManifestError(f"attempts carry computed token counts ({', '.join(ids)}) but "
                            "the manifest records no tokenizer: give tokenizer_dir in the "
                            "spec when starting the run")
    if ids != [tok["tokenizer_id"]]:
        raise ManifestError(f"attempts were counted with {', '.join(ids)}, "
                            f"not the recorded tokenizer {tok['tokenizer_id']}")
    if not is_pinned_id(tok["tokenizer_id"]):
        return                                          # a built-in test tokenizer
    files = tok.get("files")
    if (not isinstance(files, dict) or not files
            or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
                       for v in files.values())):
        raise ManifestError(f"tokenizer {tok['tokenizer_id']}: the manifest has no valid "
                            "file hashes, so its provenance cannot be checked")
    if not recheck:
        return
    if not isinstance(tok.get("dir"), str):
        raise ManifestError(f"tokenizer {tok['tokenizer_id']}: no folder recorded to recheck")
    try:
        source = verify_folder(Path(tok["dir"]))
    except TokenizerError as exc:
        raise ManifestError(f"tokenizer: {exc}") from None
    if (f"{source['repo']}@{source['revision']}" != tok["tokenizer_id"]
            or source["files"] != files):
        raise ManifestError(f"tokenizer: {tok['dir']} no longer holds the files recorded "
                            "at start")


def _check_span(records: dict, started: float, ended: float) -> None:
    """Every record must lie between started_utc and ended_utc: a manifest started
    after the run began, or finalized before it ended, would describe another run."""
    times = [(r.get("t_start"), r.get("t_end"))
             for name in ("attempts.jsonl", "workflows.jsonl")
             for r in records.get(name, [])]
    starts = [t for t, _ in times if isinstance(t, (int, float))]
    ends = [t for _, t in times if isinstance(t, (int, float))]
    if starts and min(starts) < started - CLOCK_TOLERANCE_S:
        raise ManifestError(f"records begin {started - min(starts):.3f} s before "
                            "started_utc: start the manifest before the run. " + _CLOCK_HINT)
    if ends and max(ends) > ended + CLOCK_TOLERANCE_S:
        raise ManifestError(f"records end {max(ends) - ended:.3f} s after the end time: "
                            "is the run still going, or on another clock? " + _CLOCK_HINT)


def _parse(stamp):
    try:
        return datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        raise ManifestError(f"invalid timestamp {stamp!r} in the manifest") from None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mafb.manifest",
                                 description="Write a run's manifest.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="before the run: code, hashes and endpoint models")
    s.add_argument("run_dir")
    s.add_argument("spec", help="JSON spec; its paths are relative to its own folder")
    f = sub.add_parser("finalize", help="after the run: record counts, recheck, validate")
    f.add_argument("run_dir")
    f.add_argument("--no-recheck", action="store_true",
                   help="do not ask the servers again (recorded as model_recheck: skipped)")
    f.add_argument("--force", action="store_true", help="recount a finalized manifest")
    f.add_argument("--allow-invalid", action="store_true",
                   help="finalize even if the run does not validate (a crashed run)")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "start":
            spec_path = Path(args.spec)
            try:
                spec = json.loads(spec_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ManifestError(f"{spec_path}: {exc}") from None
            if not _anchor_shared():
                raise ManifestError("MAFB_CLOCK_ANCHOR is not set, so finalize and the run "
                                    "could not share this clock. " + _CLOCK_HINT)
            m = start(args.run_dir, spec, spec_dir=spec_path.resolve().parent)
            print(f"started {m['run_id']} at {m['started_utc']} on commit "
                  f"{m['code_commit'][:12]}{' (uncommitted changes)' if m['code_dirty'] else ''}")
            for name, ep in m["endpoints"].items():
                print(f"  {name}: {ep['model']} {ep['model_digest'][:19]} "
                      f"ollama {ep['backend_version']}")
            return 0
        errors = finalize(args.run_dir, recheck=not args.no_recheck, force=args.force,
                          allow_invalid=args.allow_invalid)
    except ManifestError as exc:
        print(f"error, nothing was changed: {exc}", file=sys.stderr)
        return 1
    if errors:
        print(f"finalized, but the run is not valid ({len(errors)} error(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"finalized and valid: {args.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
