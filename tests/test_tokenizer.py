"""Tests for mafb.tokenizer: the pinned tokenizer folder, the counter and its CLI.

A small byte-level BPE tokenizer is trained here with the tokenizers package and served
through a fake hub, so no test needs the network. When transformers is installed, the
counts are checked against transformers' own apply_chat_template on the same files.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mafb import tokenizer as tk
from mafb.tokenizer import HFTokenCounter, TokenizerError

try:
    import tokenizers
except ImportError:                      # pip install -r requirements.txt
    tokenizers = None
try:
    import jinja2
except ImportError:
    jinja2 = None

REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

# Shaped like Qwen2.5's template: default system prompt, tools branch, loop variables.
TEMPLATE = r"""{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {%- for tool in tools %}
        {{- "\n" }}{{- tool | tojson }}
    {%- endfor %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant") %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"""

CHATS = [
    [{"role": "user", "content": "Solve 12 + 6"}],
    [{"role": "system", "content": "You are a careful checker."},
     {"role": "user", "content": "Plan: add.\nCalculation: 12 + 6 = 18\nFINAL_ANSWER: 18"}],
    [{"role": "user", "content": "Ünïcødé 名字 and emoji 🙂, tabs\tand  spaces  "},
     {"role": "assistant", "content": "18"}, {"role": "user", "content": "again"}],
]


QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
              r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _byte_chars():
    """GPT-2's byte-to-character table, which byte-level BPE vocabularies are written in."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1),
          *range(ord("®"), ord("ÿ") + 1)]
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def build_files():
    """A small tokenizer.json laid out like Qwen2.5's (NFC, the Qwen split regex,
    byte-level BPE, three special tokens), written by hand so it reads the same in
    tokenizers 0.x and 1.x, and a tokenizer_config.json with the chat template."""
    vocab = {c: i for i, c in enumerate(_byte_chars())}
    merges = []
    for word in ("Solve", "Ġ12", "assistant", "user", "system", "FINAL", "ANSWER", "Ġ+",
                 "Ġ=", "ĠQwen", "Ġhelpful"):
        cur = word[0]
        for ch in word[1:]:
            if cur + ch not in vocab:
                merges.append(f"{cur} {ch}")
                vocab[cur + ch] = len(vocab)
            cur += ch
    added = [{"id": len(vocab) + i, "content": t, "single_word": False, "lstrip": False,
              "rstrip": False, "normalized": False, "special": True}
             for i, t in enumerate(SPECIAL)]
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                  "use_regex": False}
    tok = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
           "normalizer": {"type": "NFC"},
           "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
               {"type": "Split", "pattern": {"Regex": QWEN_SPLIT}, "behavior": "Isolated",
                "invert": False}, byte_level]},
           "post_processor": byte_level, "decoder": byte_level,
           "model": {"type": "BPE", "dropout": None, "unk_token": None,
                     "continuing_subword_prefix": "", "end_of_word_suffix": "",
                     "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                     "vocab": vocab, "merges": merges}}
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": None,
              "eos_token": "<|im_end|>",
              "pad_token": {"__type": "AddedToken", "content": "<|endoftext|>", "lstrip": False,
                            "normalized": False, "rstrip": False, "single_word": False,
                            "special": True},
              "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
              "chat_template": TEMPLATE}
    return {"tokenizer.json": json.dumps(tok).encode(),
            "tokenizer_config.json": json.dumps(config).encode()}


class FakeHub:
    """Serves files like huggingface.co/<repo>/resolve/<revision>/<name>."""

    def __init__(self, files, fail=None):
        self.files, self.fail, self.urls = files, fail or {}, []

    def __call__(self, url):
        self.urls.append(url)
        name = url.rsplit("/", 1)[1]
        if name in self.fail:
            raise OSError(self.fail[name])
        return _Resp(self.files[name])


class _Resp(io.BytesIO):
    status = 200


class FakeTokenizer:
    """Stands in for tokenizers.Tokenizer: one token per whitespace-separated piece."""

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append(add_special_tokens)
        return type("E", (), {"ids": text.split()})()


@unittest.skipIf(tokenizers is None or jinja2 is None, "tokenizers or jinja2 is not installed")
class TestFolder(unittest.TestCase):

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name) / "tok"
        self.files = build_files()
        self.hub = FakeHub(self.files)

    def fetch(self, **kw):
        return tk.fetch(REPO, REV, self.dir, opener=self.hub, **kw)

    def test_fetch_writes_pinned_folder_and_loads(self):
        source = self.fetch()
        self.assertEqual(source["repo"], REPO)
        self.assertEqual(sorted(self.hub.urls), sorted(
            f"https://huggingface.co/{REPO}/resolve/{REV}/{n}" for n in tk.REQUIRED_FILES))
        saved = json.loads((self.dir / "source.json").read_text())
        self.assertEqual(saved, source)
        self.assertEqual(sorted(os.listdir(self.dir)),
                         ["source.json", "tokenizer.json", "tokenizer_config.json"])
        counter = HFTokenCounter.load(self.dir)
        self.assertEqual(counter.tokenizer_id, f"{REPO}@{REV}")
        self.assertGreater(counter.count_prompt(CHATS[0]), counter.count_text("Solve 12 + 6"))

    def test_fetch_again_only_checks(self):
        self.fetch()
        self.hub.urls.clear()
        self.fetch()
        self.assertEqual(self.hub.urls, [])

    def test_fetch_refuses_another_revision_in_the_same_folder(self):
        self.fetch()
        with self.assertRaisesRegex(TokenizerError, "already holds"):
            tk.fetch(REPO, "0" * 40, self.dir, opener=self.hub)

    def test_fetch_refuses_branches_and_bad_names(self):
        for repo, rev in ((REPO, "main"), (REPO, REV[:12]), (REPO, REV.upper()),
                          ("no-owner", REV), ("a/b/c", REV), ("", REV)):
            with self.subTest(repo=repo, rev=rev), self.assertRaises(TokenizerError):
                tk.fetch(repo, rev, self.dir, opener=self.hub)
        self.assertEqual(self.hub.urls, [])
        self.assertFalse(self.dir.exists())

    def test_failed_download_leaves_no_source_or_temp_file(self):
        self.hub.fail = {"tokenizer_config.json": "connection reset"}
        with self.assertRaisesRegex(TokenizerError, "connection reset"):
            self.fetch()
        self.assertFalse((self.dir / "source.json").exists())
        self.assertEqual([n for n in os.listdir(self.dir) if n.startswith(".")], [])
        with self.assertRaisesRegex(TokenizerError, "source.json"):
            HFTokenCounter.load(self.dir)
        self.hub.fail = {}
        self.fetch()                          # a retry works
        HFTokenCounter.load(self.dir)

    def test_http_error_status_is_refused(self):
        class Bad(_Resp):
            status = 404
        with self.assertRaisesRegex(TokenizerError, "HTTP 404"):
            tk.fetch(REPO, REV, self.dir, opener=lambda url: Bad(b"not found"))
        self.assertFalse((self.dir / "source.json").exists())

    def test_changed_file_is_refused(self):
        self.fetch()
        with open(self.dir / "tokenizer_config.json", "ab") as f:
            f.write(b" ")
        with self.assertRaisesRegex(TokenizerError, "changed since it was fetched"):
            HFTokenCounter.load(self.dir)

    def test_missing_file_and_bad_source_are_refused(self):
        self.fetch()
        source = json.loads((self.dir / "source.json").read_text())
        cases = {
            "revision must be": {**source, "revision": "main"},
            "invalid repo": {**source, "repo": "x"},
            "must list": {**source, "files": {"tokenizer.json": "0"}},
            "invalid file name": {**source, "files": {**source["files"], "../x": "0"}},
        }
        for message, bad in cases.items():
            with self.subTest(message):
                (self.dir / "source.json").write_text(json.dumps(bad))
                with self.assertRaisesRegex(TokenizerError, message):
                    HFTokenCounter.load(self.dir)
        (self.dir / "source.json").write_text(json.dumps(source))
        (self.dir / "tokenizer.json").unlink()
        with self.assertRaisesRegex(TokenizerError, "missing"):
            HFTokenCounter.load(self.dir)
        with self.assertRaisesRegex(TokenizerError, "no such folder"):
            HFTokenCounter.load(self.dir / "nowhere")

    def test_load_without_the_tokenizers_package(self):
        self.fetch()
        with mock.patch.dict("sys.modules", {"tokenizers": None}):
            with self.assertRaisesRegex(TokenizerError, "tokenizers package"):
                HFTokenCounter.load(self.dir)

    def test_named_templates_and_template_file(self):
        config = json.loads(self.files["tokenizer_config.json"])
        config["chat_template"] = [{"name": "tool_use", "template": "{{ raise_exception('x') }}"},
                                   {"name": "default", "template": TEMPLATE}]
        self.hub.files = {**self.files, "tokenizer_config.json": json.dumps(config).encode()}
        self.fetch()
        named = HFTokenCounter.load(self.dir)
        self.assertIn("<|im_start|>assistant\n", named.render_prompt(CHATS[0]))

        other = self.dir.parent / "jinja"
        config["chat_template"] = None
        self.hub.files = {**self.files, "tokenizer_config.json": json.dumps(config).encode(),
                          "chat_template.jinja": b"{{ messages[0]['content'] }}|end"}
        tk.fetch(REPO, REV, other, opener=self.hub,
                 files=tk.REQUIRED_FILES + ("chat_template.jinja",))
        self.assertEqual(HFTokenCounter.load(other).render_prompt(CHATS[0]), "Solve 12 + 6|end")

    def test_missing_or_broken_template_is_refused_at_load(self):
        config = json.loads(self.files["tokenizer_config.json"])
        for template, message in ((None, "no chat template"),
                                  ("{{ raise_exception('no system role') }}", "no system role"),
                                  ("{% for %}", "does not render")):
            with self.subTest(message):
                config["chat_template"] = template
                folder = self.dir.parent / message.replace(" ", "_")
                self.hub.files = {**self.files,
                                  "tokenizer_config.json": json.dumps(config).encode()}
                with self.assertRaisesRegex(TokenizerError, message):
                    tk.fetch(REPO, REV, folder, opener=self.hub)
                self.assertFalse((folder / "source.json").exists())
        self.hub.files = self.files               # fixed files: a retry fetches again
        tk.fetch(REPO, REV, folder, opener=self.hub)
        HFTokenCounter.load(folder)

    def test_counts_match_transformers_apply_chat_template(self):
        try:
            from transformers import AutoTokenizer
        except Exception:
            self.skipTest("transformers is not installed")
        self.fetch()
        ours = HFTokenCounter.load(self.dir)
        with mock.patch.dict(os.environ, {"TRANSFORMERS_VERBOSITY": "error"}):
            theirs = AutoTokenizer.from_pretrained(str(self.dir))
        for chat in CHATS:
            with self.subTest(chat=chat[-1]["content"][:20]):
                text = theirs.apply_chat_template(chat, add_generation_prompt=True,
                                                  tokenize=False)
                self.assertEqual(ours.render_prompt(chat), text)
                ids = theirs.apply_chat_template(chat, add_generation_prompt=True,
                                                 tokenize=True)
                ids = ids["input_ids"] if hasattr(ids, "keys") else ids
                self.assertEqual(ours.count_prompt(chat), len(ids))
                content = chat[-1]["content"]
                self.assertEqual(ours.count_text(content),
                                 len(theirs(content, add_special_tokens=False)["input_ids"]))

    def test_special_tokens_count_once(self):
        self.fetch()
        counter = HFTokenCounter.load(self.dir)
        # the rendered prompt holds 3 + 3 special tokens for a one-message chat
        n = counter.count_prompt(CHATS[0])
        self.assertEqual(counter.count_text(counter.render_prompt(CHATS[0])), n)
        self.assertEqual(counter.count_text("<|im_end|>"), 1)

    def test_cli(self):
        self.fetch()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(tk.main(["count", str(self.dir), "Solve 12 + 6"]), 0)
            self.assertEqual(tk.main(["count", "--chat", str(self.dir), "Solve 12 + 6"]), 0)
        counter = HFTokenCounter.load(self.dir)
        self.assertEqual(out.getvalue().split(),
                         [str(counter.count_text("Solve 12 + 6")),
                          str(counter.count_prompt(CHATS[0]))])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(tk.main(["count", str(self.dir / "x"), "a"]), 1)
            self.assertEqual(tk.main(["fetch", REPO, "main", str(self.dir / "y")]), 1)
        self.assertIn("error:", err.getvalue())


@unittest.skipIf(tokenizers is None or jinja2 is None, "tokenizers or jinja2 is not installed")
class TestWithClient(unittest.TestCase):
    """The real streaming client fills computed counts from the counter."""

    def test_ok_and_cut_attempts_carry_computed_counts(self):
        from fake_openai_server import FakeOpenAIServer
        from mafb.inference import Endpoint, Limits, OpenAIStreamClient, Single, StepContext, ids
        from mafb.validate import validate_record
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        folder = Path(d.name) / "tok"
        tk.fetch(REPO, REV, folder, opener=FakeHub(build_files()))
        counter = HFTokenCounter.load(folder)
        chunks = ["12 + 6", " = 18", "\nFINAL_ANSWER: 18"]
        scripts = {"*t0*": {"chunks": chunks},
                   "*t1*": {"chunks": chunks, "cut_after": 2, "usage": None}}
        with FakeOpenAIServer(scripts) as server:
            client = OpenAIStreamClient(token_counter=counter)
            for k in (0, 1):
                wf = ids.workflow_id("pilot1", f"t{k}", 0)
                ctx = StepContext("pilot1", wf, f"t{k}", ids.step_id(wf, "worker", 0), "worker")
                res = client.complete(CHATS[1], ctx, Single(Endpoint("cloud", server.url,
                                                                     "qwen2.5:1.5b")), Limits())
                a = res.attempts[0]
                self.assertEqual(validate_record("attempt", a.to_dict()), [])
                self.assertEqual(a.tokenizer_id, f"{REPO}@{REV}")
                self.assertEqual(a.prompt_tokens_computed, counter.count_prompt(CHATS[1]))
                self.assertEqual(a.completion_tokens_computed, counter.count_text(a.content))
                if k == 0:
                    self.assertEqual((a.status, a.token_source), ("ok", "both"))
                    self.assertEqual(a.content, "".join(chunks))
                else:
                    self.assertNotEqual(a.status, "ok")
                    self.assertEqual(a.token_source, "computed")
                    self.assertEqual(a.content, "".join(chunks[:2]))


@unittest.skipIf(jinja2 is None, "jinja2 is not installed")
class TestCounterWithoutTokenizersPackage(unittest.TestCase):
    """The counter's own logic, with a stand-in tokenizer."""

    def counter(self, template=TEMPLATE, **special):
        self.tok = FakeTokenizer()
        return HFTokenCounter(self.tok, template, f"{REPO}@{REV}", special)

    def test_never_adds_special_tokens(self):
        c = self.counter()
        c.count_prompt(CHATS[1])
        c.count_text("a b")
        self.assertEqual(set(self.tok.calls), {False})

    def test_empty_text_is_zero_without_encoding(self):
        c = self.counter()
        self.tok.calls.clear()
        self.assertEqual(c.count_text(""), 0)
        self.assertEqual(self.tok.calls, [])

    def test_template_cannot_change_messages(self):
        with self.assertRaisesRegex(TokenizerError, "does not render"):   # sandboxed
            HFTokenCounter(FakeTokenizer(), "{{ messages[0].update({'content': 'x'}) }}", "a@b")

    def test_block_whitespace_is_trimmed_like_transformers(self):
        # trim_blocks and lstrip_blocks, as transformers compiles chat templates
        c = self.counter("  {% for m in messages %}\n{{ m.content }}\n  {% endfor %}\nY")
        self.assertEqual(c.render_prompt(CHATS[0]), "Solve 12 + 6\nY")

    def test_special_tokens_reach_the_template(self):
        c = self.counter("{{ eos_token }}{{ messages[0].content }}", eos_token="<|im_end|>")
        self.assertEqual(c.render_prompt(CHATS[0]), "<|im_end|>Solve 12 + 6")

    def test_tojson_keeps_non_ascii_like_transformers(self):
        c = self.counter("{{ messages[0].content | tojson }}")
        self.assertEqual(c.render_prompt([{"role": "user", "content": "名 <b>"}]), '"名 <b>"')

    def test_bad_arguments(self):
        for args in ((TEMPLATE, ""), ("", "a@b"), (None, "a@b")):
            with self.subTest(args=args), self.assertRaises(TokenizerError):
                HFTokenCounter(FakeTokenizer(), *args)

    def test_thread_safe_counts(self):
        from concurrent.futures import ThreadPoolExecutor
        c = self.counter()
        want = [c.count_prompt(chat) for chat in CHATS] * 50
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(c.count_prompt, CHATS * 50))
        self.assertEqual(sorted(got), sorted(want))


if __name__ == "__main__":
    unittest.main()
