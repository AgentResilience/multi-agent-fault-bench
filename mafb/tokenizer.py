"""Computed token counts with the model's own tokenizer (Interface doc section 7).

The tokenizer comes from a pinned Hugging Face revision, fetched once into a folder:

    python -m mafb.tokenizer fetch Qwen/Qwen2.5-1.5B-Instruct \\
        989aa7980e4cf806f80c7fef2b1adb7bc71aa306 ~/mafb-tokenizers/qwen2.5-1.5b-instruct

The folder holds tokenizer.json, tokenizer_config.json and source.json, which records the
repository, the revision and the SHA-256 of each file. Loading checks those hashes, so a
changed file is refused rather than silently counted with. Keep the folder outside the
repository: it is several megabytes and is not ours to commit.

    counter = HFTokenCounter.load("~/mafb-tokenizers/qwen2.5-1.5b-instruct")
    counter.tokenizer_id      # "Qwen/Qwen2.5-1.5B-Instruct@989aa79..."

count_prompt renders the chat template as transformers' apply_chat_template does with
add_generation_prompt=True (same sandbox, whitespace rules and helpers; a test compares
the two), then counts the rendered text without adding special tokens again (the template
writes them itself). Special-token text inside a message is counted as that special
token, as the server's tokenizer reads it. count_text counts received content alone,
so it never includes the end-of-turn token the server may count. Both are
client-observable estimates; the tokenizer check (mafb.token_check) measures how closely
they agree with the server's own counts on attempts where both exist.

    python -m mafb.tokenizer count ~/mafb-tokenizers/qwen2.5-1.5b-instruct "Some text"

Requires the tokenizers (0.19 or later, 1.x included) and jinja2 packages
(requirements.txt).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import List, Optional

REQUIRED_FILES = ("tokenizer.json", "tokenizer_config.json")
SOURCE_FILE = "source.json"
HUB_URL = "https://huggingface.co"
_REVISION = re.compile(r"[0-9a-f]{40}")
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_SPECIAL_TOKEN_KEYS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token",
                       "cls_token", "mask_token")
_PROBE = [{"role": "user", "content": "u"}]
FETCH_TIMEOUT_S = 60


def _urlopen(url):
    return urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S)


class TokenizerError(Exception):
    """The tokenizer folder is missing, changed or unusable."""


def is_pinned_id(tokenizer_id) -> bool:
    """True for the IDs HFTokenCounter gives: <owner>/<name>@<40-digit commit>."""
    if not isinstance(tokenizer_id, str) or tokenizer_id.count("@") != 1:
        return False
    repo, revision = tokenizer_id.split("@")
    return bool(_REPO.fullmatch(repo) and _REVISION.fullmatch(revision))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _token_text(value) -> Optional[str]:
    """A special token in tokenizer_config.json is a string or an AddedToken dict."""
    if isinstance(value, dict):
        value = value.get("content")
    return value if isinstance(value, str) else None


def compile_chat_template(source: str):
    """Compile a chat template the way transformers does (same environment and helpers)."""
    import jinja2
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        # transformers overrides jinja's tojson, which would escape HTML characters
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                          separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt):
        return datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env.from_string(source)


class HFTokenCounter:
    """TokenCounter (mafb.inference.client) backed by a Hugging Face tokenizer.

    Safe to share between threads: encoding and template rendering keep no state.
    """

    def __init__(self, tokenizer, chat_template: str, tokenizer_id: str,
                 special_tokens: Optional[dict] = None):
        if not isinstance(tokenizer_id, str) or not tokenizer_id.strip():
            raise TokenizerError("tokenizer_id must be a nonempty string")
        if not isinstance(chat_template, str) or not chat_template.strip():
            raise TokenizerError("the tokenizer has no chat template")
        self._tok = tokenizer
        self.tokenizer_id = tokenizer_id
        self._special = dict(special_tokens or {})
        try:
            import jinja2  # noqa: F401
        except ImportError:
            raise TokenizerError("the jinja2 package is not installed "
                                 "(pip install -r requirements.txt)") from None
        try:                                   # a broken template fails now, not mid-run
            self._template = compile_chat_template(chat_template)
            self.count_prompt(_PROBE)
        except Exception as exc:
            raise TokenizerError(f"the chat template does not render: {exc}") from exc

    @classmethod
    def load(cls, folder) -> "HFTokenCounter":
        """Load a folder made by `fetch`, checking every file against source.json."""
        root = Path(os.path.expanduser(str(folder)))
        source = verify_folder(root)
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise TokenizerError("the tokenizers package is not installed "
                                 "(pip install -r requirements.txt)") from None
        try:
            tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
            if not hasattr(tokenizer, "encode"):    # tokenizers 1.x encodes after compile()
                tokenizer = tokenizer.compile()
        except Exception as exc:
            raise TokenizerError(f"{root / 'tokenizer.json'}: {exc}") from exc
        config = _read_json(root / "tokenizer_config.json")
        template = config.get("chat_template")
        if isinstance(template, list):          # named templates: use the default one
            template = next((t.get("template") for t in template
                             if isinstance(t, dict) and t.get("name") == "default"), None)
        if (root / "chat_template.jinja").exists() and "chat_template.jinja" in source["files"]:
            template = (root / "chat_template.jinja").read_text(encoding="utf-8")
        special = {k: _token_text(config.get(k)) for k in _SPECIAL_TOKEN_KEYS}
        special = {k: v for k, v in special.items() if v is not None}
        extra = config.get("additional_special_tokens")
        if isinstance(extra, list):
            special["additional_special_tokens"] = [t for t in map(_token_text, extra) if t]
        return cls(tokenizer, template, f"{source['repo']}@{source['revision']}", special)

    def render_prompt(self, messages: List[dict]) -> str:
        """The prompt text the model sees, as transformers would render it."""
        chat = [dict(m) for m in messages]
        return self._template.render(messages=chat, tools=None, documents=None,
                                     add_generation_prompt=True, **self._special)

    def count_prompt(self, messages: List[dict]) -> int:
        return self._count(self.render_prompt(messages))

    def count_text(self, text: str) -> int:
        return self._count(text) if text else 0

    def _count(self, text: str) -> int:
        # add_special_tokens=False, as apply_chat_template(tokenize=True) does
        return len(self._tok.encode(text, add_special_tokens=False).ids)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TokenizerError(f"{path}: {exc}") from None
    if not isinstance(data, dict):
        raise TokenizerError(f"{path}: expected a JSON object")
    return data


def verify_folder(root: Path) -> dict:
    """Check source.json and every file it lists. Returns the parsed source.json."""
    if not root.is_dir():
        raise TokenizerError(f"{root}: no such folder (run `python -m mafb.tokenizer fetch`)")
    source = _read_json(root / SOURCE_FILE)
    repo, revision, files = source.get("repo"), source.get("revision"), source.get("files")
    if not isinstance(repo, str) or not _REPO.fullmatch(repo):
        raise TokenizerError(f"{root / SOURCE_FILE}: invalid repo")
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise TokenizerError(f"{root / SOURCE_FILE}: revision must be a 40-digit commit ID")
    if not isinstance(files, dict) or not set(REQUIRED_FILES) <= files.keys():
        raise TokenizerError(f"{root / SOURCE_FILE}: must list {', '.join(REQUIRED_FILES)}")
    for name, digest in files.items():
        path = root / name
        if "/" in name or "\\" in name or name in (".", ".."):
            raise TokenizerError(f"{root / SOURCE_FILE}: invalid file name {name!r}")
        if not path.is_file():
            raise TokenizerError(f"{path}: missing")
        if _sha256(path) != digest:
            raise TokenizerError(f"{path}: changed since it was fetched (SHA-256 mismatch)")
    return source


def fetch(repo: str, revision: str, folder, files=REQUIRED_FILES, hub=HUB_URL,
          opener=_urlopen) -> dict:
    """Download the tokenizer files of one pinned revision and write source.json last.

    A revision must be a commit ID, so the files cannot change later. Fetching into a
    folder that already holds the same revision only checks it.
    """
    if not _REPO.fullmatch(repo or ""):
        raise TokenizerError(f"invalid repository {repo!r} (expected owner/name)")
    if not _REVISION.fullmatch(revision or ""):
        raise TokenizerError("the revision must be a full 40-digit commit ID, not a branch "
                             "or tag, so the tokenizer cannot change under us")
    files = tuple(dict.fromkeys(files))
    if not set(REQUIRED_FILES) <= set(files):
        raise TokenizerError(f"files must include {', '.join(REQUIRED_FILES)}")
    root = Path(os.path.expanduser(str(folder)))
    if (root / SOURCE_FILE).exists():
        source = verify_folder(root)
        if (source["repo"], source["revision"]) != (repo, revision):
            raise TokenizerError(f"{root} already holds {source['repo']}@{source['revision']}")
        if not set(files) <= source["files"].keys():
            raise TokenizerError(f"{root} was fetched without "
                                 f"{', '.join(sorted(set(files) - source['files'].keys()))}")
        HFTokenCounter.load(root)
        return source
    root.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name in files:
        url = f"{hub}/{repo}/resolve/{revision}/{name}"
        fd, tmp = tempfile.mkstemp(dir=root, prefix=f".{name}.")
        try:
            with os.fdopen(fd, "wb") as out, opener(url) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise TokenizerError(f"{url}: HTTP {status}")
                for block in iter(lambda: resp.read(1 << 20), b""):
                    out.write(block)
            os.replace(tmp, root / name)
        except TokenizerError:
            os.unlink(tmp)
            raise
        except Exception as exc:
            os.unlink(tmp)
            raise TokenizerError(f"{url}: {exc}") from exc
        digests[name] = _sha256(root / name)
    source = {"repo": repo, "revision": revision, "files": digests}
    tmp = root / f".{SOURCE_FILE}.tmp"
    tmp.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, root / SOURCE_FILE)
    try:
        HFTokenCounter.load(root)              # refuse a folder we could not use
    except TokenizerError:
        (root / SOURCE_FILE).unlink()          # so it never looks fetched
        raise
    return source


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mafb.tokenizer", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download a pinned tokenizer revision")
    f.add_argument("repo")
    f.add_argument("revision")
    f.add_argument("folder")
    c = sub.add_parser("count", help="count tokens of a text, or of a chat prompt with --chat")
    c.add_argument("folder")
    c.add_argument("text")
    c.add_argument("--chat", action="store_true",
                   help="treat the text as one user message and count the templated prompt")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "fetch":
            source = fetch(args.repo, args.revision, args.folder)
            print(f"ok: {source['repo']}@{source['revision']} in {args.folder}")
        else:
            counter = HFTokenCounter.load(args.folder)
            if args.chat:
                print(counter.count_prompt([{"role": "user", "content": args.text}]))
            else:
                print(counter.count_text(args.text))
    except TokenizerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
