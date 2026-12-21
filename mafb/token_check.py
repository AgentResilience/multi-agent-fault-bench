"""Tokenizer check and token accounting for one run (Interface doc section 7, RQ-B).

    python -m mafb.token_check results/pilot1 [--json]

Tokenizer check. On every successful attempt with both counts, compare our computed
count with the server's reported count, separately for prompt and completion tokens and
per endpoint, model and tokenizer. This agreement is the evidence for trusting computed
counts on cut attempts, where the server reports nothing. It also compares content chunks
with reported completion tokens, because one chunk per token would make n_chunks a second
count for cut streams (section 7.1). The difference is always computed minus reported.

Token accounting. For each policy, it adds up what the attempts cost in tokens, prompt
and completion separately (a count of one kind is used even when the other is missing),
two ways:
  - successful only: reported counts of successful attempts, which is what a cost
    estimate built from successful calls sees;
  - all attempts: the reported count where the server sent one, otherwise the computed
    estimate, and zero where the request certainly never reached the server: either
    reached_server is false (attempt_faults.jsonl) or the client never connected
    (conn_refused, connect_timeout). A count with none of these is missing: it adds
    nothing and is counted, never treated as zero.
The run's records are validated first, because contradictory records (for example
server-reported tokens on an attempt that never reached the server) would make the
totals meaningless; --skip-validation runs on them anyway.
The second total is still a lower bound on server work: work the client never saw
(tokens generated after a cut) stays unobserved (section 7, "Unobserved").
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def _read(path: Path) -> list:
    from .validate import read_jsonl
    rows, errors = read_jsonl(path)
    if errors:
        raise ValueError("; ".join(errors[:5]))
    return rows


def _stats(diffs: list) -> dict:
    if not diffs:
        return {"n": 0, "exact": None, "mean_diff": None, "min_diff": None, "max_diff": None}
    return {"n": len(diffs), "exact": sum(d == 0 for d in diffs) / len(diffs),
            "mean_diff": sum(diffs) / len(diffs), "min_diff": min(diffs),
            "max_diff": max(diffs)}


def tokenizer_check(attempts: list) -> list:
    """One row per (endpoint, model, tokenizer_id) over successful attempts."""
    groups = defaultdict(lambda: {"prompt": [], "completion": [], "chunks": []})
    for r in attempts:
        if r.get("status") != "ok":
            continue
        g = groups[(r.get("endpoint"), r.get("model"), r.get("tokenizer_id"))]
        for kind in ("prompt", "completion"):
            rep, comp = r.get(f"{kind}_tokens_reported"), r.get(f"{kind}_tokens_computed")
            if rep is not None and comp is not None:
                g[kind].append(comp - rep)
        if r.get("completion_tokens_reported") is not None:
            g["chunks"].append(r.get("n_chunks", 0) - r["completion_tokens_reported"])
    return [{"endpoint": e, "model": m, "tokenizer_id": t,
             "prompt": _stats(g["prompt"]), "completion": _stats(g["completion"]),
             "chunks_vs_reported": _stats(g["chunks"])}
            for (e, m, t), g in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0])))]


NEVER_SENT = ("conn_refused", "connect_timeout")   # no connection, so nothing was sent
KINDS = ("prompt", "completion")
BASES = ("reported", "computed", "zero", "missing")


def resolve(r: dict, kind: str, reached) -> tuple:
    """(basis, tokens) for one kind of count of one attempt, independently of the other
    kind: a reported prompt count is used even when the completion count is missing.

    basis: reported (the server's count), computed (our tokenizer's estimate), zero (the
    request certainly never reached the server) or missing (no count; tokens is None)."""
    if reached is False or r.get("error_kind") in NEVER_SENT:
        return "zero", 0
    for basis in ("reported", "computed"):
        value = r.get(f"{kind}_tokens_{basis}")
        if value is not None:
            return basis, value
    return "missing", None


def classify(r: dict, reached) -> dict:
    """{kind: (basis, tokens)} for both kinds."""
    return {kind: resolve(r, kind, reached) for kind in KINDS}


def _kind_totals() -> dict:
    return {"tokens": 0, "by_basis": dict.fromkeys(BASES, 0)}


def accounting(attempts: list, faults: list | None) -> list:
    """Per policy and per kind of count: successful-only against all-attempt totals.

    Each kind is added up on its own. Missing counts add nothing and are counted in
    by_basis["missing"], so a total is always read together with how many it lacks."""
    reached = {f["attempt_id"]: f.get("reached_server") for f in faults or []}
    out = defaultdict(lambda: {
        "attempts": 0, "successful": 0, "reach_unknown_estimates": 0,
        "successful_only": {k: {"tokens": 0, "missing": 0} for k in KINDS},
        "all_attempts": {k: _kind_totals() for k in KINDS}})
    for r in attempts:
        p = out[r.get("policy")]
        p["attempts"] += 1
        rs = reached.get(r.get("attempt_id"))
        counts = classify(r, rs)
        for kind, (basis, tokens) in counts.items():
            total = p["all_attempts"][kind]
            total["by_basis"][basis] += 1
            total["tokens"] += tokens or 0
        if rs is None and any(b == "computed" for b, _ in counts.values()):
            p["reach_unknown_estimates"] += 1
        if r.get("status") == "ok":
            p["successful"] += 1
            for kind in KINDS:
                value = r.get(f"{kind}_tokens_reported")
                slot = p["successful_only"][kind]
                if value is None:
                    slot["missing"] += 1
                else:
                    slot["tokens"] += value
    return [{"policy": k, **v} for k, v in sorted(out.items(), key=lambda kv: str(kv[0]))]


class InvalidRun(ValueError):
    pass


def report(run_dir, validate=True) -> dict:
    root = Path(run_dir)
    if validate:
        from .validate import validate_run_directory
        errors = validate_run_directory(root, records_only=True)
        if errors:
            raise InvalidRun(f"the run's records do not validate ({len(errors)} error(s)): "
                             + "; ".join(errors[:5]) + (" ..." if len(errors) > 5 else ""))
    attempts = _read(root / "attempts.jsonl")
    fault_path = root / "attempt_faults.jsonl"
    faults = _read(fault_path) if fault_path.exists() else None
    notes = []
    if faults is None:
        notes.append("no attempt_faults.jsonl: reached_server unknown, so no attempt "
                     "counts as known zero")
    else:
        missing = {r["attempt_id"] for r in attempts} - {f.get("attempt_id") for f in faults}
        if missing:
            notes.append(f"{len(missing)} attempt(s) have no fault row; their "
                         "reached_server is treated as unknown")
    if not any(r.get("tokenizer_id") for r in attempts):
        notes.append("no computed counts: the run had no tokenizer")
    return {"run_dir": str(root), "notes": notes, "tokenizer_check": tokenizer_check(attempts),
            "accounting": accounting(attempts, faults)}


def _fmt(s: dict) -> str:
    if not s["n"]:
        return "n=0"
    return (f"n={s['n']} exact={s['exact']:.1%} mean={s['mean_diff']:+.2f} "
            f"range=[{s['min_diff']:+d}, {s['max_diff']:+d}]")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mafb.token_check",
                                 description="Tokenizer check and token accounting for a run")
    ap.add_argument("run_dir")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    ap.add_argument("--skip-validation", action="store_true",
                    help="report even if the records do not validate")
    args = ap.parse_args(argv)
    try:
        rep = report(args.run_dir, validate=not args.skip_validation)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0
    for note in rep["notes"]:
        print(f"note: {note}")
    print("Tokenizer check (successful attempts; computed minus reported):")
    if not rep["tokenizer_check"]:
        print("  no successful attempts")
    for row in rep["tokenizer_check"]:
        print(f"  {row['endpoint']} / {row['model']} / {row['tokenizer_id']}")
        print(f"    prompt      {_fmt(row['prompt'])}")
        print(f"    completion  {_fmt(row['completion'])}")
        print(f"    chunks      {_fmt(row['chunks_vs_reported'])}")
    print("Token accounting (tokens; missing counts add nothing and are listed):")
    for p in rep["accounting"]:
        print(f"  {p['policy']}: {p['attempts']} attempts, {p['successful']} successful"
              + (f", {p['reach_unknown_estimates']} estimate(s) with reached_server unknown"
                 if p["reach_unknown_estimates"] else ""))
        for kind in KINDS:
            s, a = p["successful_only"][kind], p["all_attempts"][kind]
            basis = ", ".join(f"{b} {n}" for b, n in a["by_basis"].items() if n)
            print(f"    {kind:10s}  successful only {s['tokens']}"
                  + (f" ({s['missing']} missing)" if s["missing"] else "")
                  + f"; all attempts {a['tokens']} ({basis})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
