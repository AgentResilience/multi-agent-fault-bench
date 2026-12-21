"""Tests for mafb.manifest: start and finalize a run's manifest.json.

A finalized manifest must pass validate_run_directory on a real (mock-client) run, and
every refusal must leave the run directory unchanged.
"""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from mafb import manifest as mf
from mafb.inference import Endpoint, MockInferenceClient, Single, EdgeFirst
from mafb.manifest import ManifestError
from mafb.tasks import Task
from mafb.validate import validate_run_directory
from mafb.workflow import run_batch

DIGEST = "65ec06548149" + "a" * 52
PINNED = "Qwen/Qwen2.5-1.5B-Instruct@" + "9" * 40
TASKS = [Task("t1", "Calculate 12 + 6."), Task("t2", "Add 2 to 3.")]
ANSWERS = {"*": "Calculation: 12 + 6 = 18\nFINAL_ANSWER: 18\n"}
TRUTH = {"t1": "x\n#### 18", "t2": "x\n#### 5"}
COMMIT = {"code_commit": "b" * 40, "code_dirty": False}


class FakeProbe:
    def __init__(self):
        self.meta = {}
        self.calls = []

    def __call__(self, url, model):
        self.calls.append((url, model))
        if url in self.meta and isinstance(self.meta[url], Exception):
            raise self.meta[url]
        return dict(self.meta.get(url, {"model_digest": DIGEST, "backend_version": "0.40.17"}))


class ManifestCase(unittest.TestCase):

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name)
        self.run = self.tmp / "run"
        for name, text in (("config.json", "{}"), ("faults.json", "[]"), ("tasks.jsonl", "q\n")):
            (self.tmp / name).write_text(text)
        self.spec = {
            "run_id": "pilot1", "seed": 42, "fault_protocol": "proxy-v1",
            "prompt_version": "v0.2.0", "expected_workflow_count": len(TASKS),
            "config": "config.json", "fault_config": "faults.json", "task_set": "tasks.jsonl",
            "tokenizer_id": "mock-whitespace",           # MockInferenceClient's counter
            "endpoints": {
                "edge_cpu": {"model": "mock", "ollama_url": "http://127.0.0.1:11434",
                             "hardware_tier": "cpu_laptop", "url": "http://127.0.0.1:8001/v1"},
                "cloud": {"model": "mock", "ollama_url": "http://127.0.0.1:21434",
                          "hardware_tier": "rtx5060"}}}
        self.probe = FakeProbe()
        self.t0 = float(int(time.time()) - 3600)     # the run began an hour ago
        self.mock_start = self.t0 + 1
        self.times = iter([self.iso(self.t0), self.iso(self.t0 + 1800),
                           self.iso(self.t0 + 1860)])

    @staticmethod
    def iso(t):
        return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="microseconds")

    def now(self):
        return next(self.times)

    def start(self, **kw):
        return mf.start(self.run, self.spec, spec_dir=self.tmp, probe=self.probe,
                        git=lambda repo: dict(COMMIT), now=self.now, **kw)

    def finalize(self, **kw):
        kw.setdefault("probe", self.probe)
        return mf.finalize(self.run, now=self.now, **kw)

    def execute(self, policy=None, faults=None):
        edge = Endpoint("edge_cpu", "http://edge.invalid", "mock")
        cloud = Endpoint("cloud", "http://cloud.invalid", "mock")
        client = MockInferenceClient(answers=ANSWERS, faults=faults, start_time=self.mock_start,
                                     log_path=str(self.run / "attempts.jsonl"))
        try:
            run_batch(lambda: client, TASKS, TRUTH, self.run, "pilot1",
                      policy or EdgeFirst(edge, cloud), single=True)
        finally:
            client.close()

    def manifest(self):
        return json.loads((self.run / "manifest.json").read_text())

    def tokenizer_folder(self):
        """A folder shaped like `mafb.tokenizer fetch` output, for the pinned PINNED."""
        import hashlib
        folder = self.tmp / "tok"
        folder.mkdir()
        files = {"tokenizer.json": b"{}", "tokenizer_config.json": b"{}"}
        for name, data in files.items():
            (folder / name).write_bytes(data)
        repo, revision = PINNED.split("@")
        (folder / "source.json").write_text(json.dumps({
            "repo": repo, "revision": revision,
            "files": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}}))
        del self.spec["tokenizer_id"]
        self.spec["tokenizer_dir"] = "tok"
        return folder

    def relabel_attempts(self, tokenizer_id):
        """As if the attempts had been counted by the pinned tokenizer."""
        path = self.run / "attempts.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            if r["tokenizer_id"] is not None:
                r["tokenizer_id"] = tokenizer_id
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.run.iterdir()}


class TestStart(ManifestCase):

    def test_start_records_code_hashes_and_endpoints(self):
        m = self.start()
        self.assertEqual(m, self.manifest())
        self.assertEqual(m["started_utc"], self.iso(self.t0))
        self.assertRegex(m["clock_anchor"], r"^[0-9.]+:[0-9.]+$")
        self.assertNotIn("ended_utc", m)
        self.assertEqual(m["record_counts"], {})
        self.assertEqual((m["code_commit"], m["code_dirty"]), ("b" * 40, False))
        import hashlib
        self.assertEqual(m["fault_config_sha256"], hashlib.sha256(b"[]").hexdigest())
        edge = m["endpoints"]["edge_cpu"]
        self.assertEqual((edge["model_digest"], edge["backend_version"], edge["hardware_tier"],
                          edge["url"]), (DIGEST, "0.40.17", "cpu_laptop",
                                         "http://127.0.0.1:8001/v1"))
        self.assertEqual(sorted(self.probe.calls), sorted(
            [("http://127.0.0.1:11434", "mock"), ("http://127.0.0.1:21434", "mock")]))

    def test_unfinalized_run_is_reported_as_such(self):
        self.start()
        self.execute()
        errors = validate_run_directory(self.run)
        self.assertTrue(any("run has not been finalized" in e for e in errors), errors)

    def test_spec_errors(self):
        bad = {
            "run_id must be": {"run_id": ""},
            "must not contain": {"run_id": "a/b"},
            "seed must be": {"seed": "42"},
            "positive integer": {"expected_workflow_count": 0},
            "fault_config must be a file path": {"fault_config": None},
            "at least one endpoint": {"endpoints": {}},
            "needs a nonempty hardware_tier": {"endpoints": {"e": {"model": "m",
                                                                    "ollama_url": "u"}}},
            "read from the server": {"endpoints": {"e": {"model": "m", "ollama_url": "u",
                                                          "hardware_tier": "h",
                                                          "model_digest": DIGEST}}},
        }
        good = dict(self.spec)
        for message, change in bad.items():
            with self.subTest(message):
                self.spec = {**good, **change}
                with self.assertRaisesRegex(ManifestError, message):
                    self.start()
                self.assertFalse(self.run.exists())
        self.spec = {**good, "seed": True}
        with self.assertRaisesRegex(ManifestError, "seed"):
            self.start()

    def test_missing_input_file_or_failed_probe_writes_nothing(self):
        self.spec["task_set"] = "nowhere.jsonl"
        with self.assertRaisesRegex(ManifestError, "nowhere.jsonl"):
            self.start()
        self.spec["task_set"] = "tasks.jsonl"
        self.probe.meta["http://127.0.0.1:21434"] = ManifestError("connection refused")
        with self.assertRaisesRegex(ManifestError, "connection refused"):
            self.start()
        self.assertFalse((self.run / "manifest.json").exists())

    def test_refuses_a_used_run_directory(self):
        self.start()
        with self.assertRaisesRegex(ManifestError, "exists"):
            self.start()
        (self.run / "manifest.json").unlink()
        (self.run / "attempts.jsonl").write_text("")
        with self.assertRaisesRegex(ManifestError, "already holds attempts.jsonl"):
            self.start()

    def test_git_runs_before_anything_is_written(self):
        seen = []

        def git(repo):
            seen.append(self.run.exists())
            return dict(COMMIT)
        mf.start(self.run, self.spec, spec_dir=self.tmp, probe=self.probe, git=git,
                 now=self.now)
        self.assertEqual(seen, [False])

    def test_tokenizer_folder_is_recorded_and_checked(self):
        folder = self.tokenizer_folder()
        m = self.start()
        self.assertEqual(m["tokenizer"]["tokenizer_id"], PINNED)
        self.assertEqual(sorted(m["tokenizer"]["files"]),
                         ["tokenizer.json", "tokenizer_config.json"])
        self.assertEqual(m["tokenizer"]["dir"], str(folder.resolve()))
        (self.run / "manifest.json").unlink()
        (folder / "tokenizer.json").write_bytes(b"{ }")
        with self.assertRaisesRegex(ManifestError, "tokenizer: .*changed"):
            self.start()


class TestTokenizerProvenance(ManifestCase):

    def test_computed_counts_need_a_recorded_tokenizer(self):
        del self.spec["tokenizer_id"]
        self.start()
        self.execute()
        with self.assertRaisesRegex(ManifestError, "records no tokenizer"):
            self.finalize()
        self.assertNotIn("ended_utc", self.manifest())

    def test_spec_tokenizer_errors(self):
        for change, message in (({"tokenizer_id": PINNED}, "give its tokenizer_dir"),
                                ({"tokenizer_dir": "tok"}, "not both"),
                                ({"tokenizer_id": ""}, "nonempty")):
            with self.subTest(message):
                spec = dict(self.spec)
                self.spec = {**spec, **change}
                with self.assertRaisesRegex(ManifestError, message):
                    self.start()
                self.spec = spec
        self.assertFalse(self.run.exists())

    def test_pinned_tokenizer_is_rechecked(self):
        folder = self.tokenizer_folder()
        self.start()
        self.execute()
        self.relabel_attempts(PINNED)
        self.assertEqual(self.finalize(), [])
        m = self.manifest()
        self.assertEqual(m["tokenizer_recheck"], "ok")
        (folder / "tokenizer.json").write_bytes(b"{ }")           # changed after the run
        with self.assertRaisesRegex(ManifestError, "tokenizer: .*changed"):
            self.finalize(force=True)
        self.assertEqual(self.manifest(), m)

    def test_pinned_tokenizer_folder_gone_or_replaced(self):
        folder = self.tokenizer_folder()
        self.start()
        self.execute()
        self.relabel_attempts(PINNED)
        source = json.loads((folder / "source.json").read_text())
        (folder / "source.json").write_text(json.dumps({**source, "revision": "8" * 40}))
        with self.assertRaisesRegex(ManifestError, "no longer holds"):
            self.finalize()
        import shutil
        shutil.rmtree(folder)
        with self.assertRaisesRegex(ManifestError, "no such folder"):
            self.finalize()
        self.assertEqual(self.finalize(recheck=False), [])        # an explicit skip
        self.assertEqual(self.manifest()["tokenizer_recheck"], "skipped")

    def test_pinned_tokenizer_without_hashes_is_refused(self):
        self.tokenizer_folder()
        self.start()
        self.execute()
        self.relabel_attempts(PINNED)
        m = self.manifest()
        for files in (None, {}, {"tokenizer.json": "short"}):
            with self.subTest(files=files):
                m["tokenizer"]["files"] = files
                (self.run / "manifest.json").write_text(json.dumps(m))
                with self.assertRaisesRegex(ManifestError, "no valid file hashes"):
                    self.finalize(recheck=False)

    def test_attempts_counted_with_a_pinned_tokenizer_but_a_builtin_recorded(self):
        self.start()                                     # records mock-whitespace
        self.execute()
        self.relabel_attempts(PINNED)
        with self.assertRaisesRegex(ManifestError, "not the recorded tokenizer mock"):
            self.finalize()

    def test_run_without_computed_counts_needs_no_tokenizer(self):
        del self.spec["tokenizer_id"]
        self.start()
        self.execute()
        self.relabel_attempts(None)
        path = self.run / "attempts.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            r.update(prompt_tokens_computed=None, completion_tokens_computed=None,
                     token_source="reported" if r["prompt_tokens_reported"] is not None
                     else "none")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(self.finalize(), [])
        self.assertNotIn("tokenizer_recheck", self.manifest())


class TestClockAnchor(ManifestCase):

    def test_start_records_the_anchor(self):
        from mafb.inference import clock
        m = self.start()
        self.assertEqual(m["clock_anchor"], clock.anchor_string())
        self.assertEqual(m["clock_anchor_shared"], clock.SHARED)

    def test_finalize_on_another_anchor_is_refused(self):
        """The review case: a 3 s anchor difference must not finalize."""
        from mafb.inference import clock
        self.start()
        self.execute()
        before = (self.run / "manifest.json").read_bytes()
        wall, perf = clock.anchor_string().split(":")
        for shift, ok in ((3.0, False), (0.002, False), (0.0005, True)):
            with self.subTest(shift=shift):
                other = f"{float(wall) + shift!r}:{perf}"
                with mock.patch.object(mf, "_anchor", return_value=other):
                    if ok:
                        self.assertEqual(self.finalize(), [])
                    else:
                        with self.assertRaisesRegex(ManifestError, "different clock anchor"):
                            self.finalize()
                        self.assertEqual((self.run / "manifest.json").read_bytes(), before)

    def test_missing_or_broken_anchor_is_refused(self):
        self.start()
        self.execute()
        m = self.manifest()
        for anchor in (None, "", "nonsense", 5):
            with self.subTest(anchor=anchor):
                m["clock_anchor"] = anchor
                (self.run / "manifest.json").write_text(json.dumps(m))
                with self.assertRaisesRegex(ManifestError, "no valid clock_anchor"):
                    self.finalize()

    def test_cli_start_needs_a_shared_anchor(self):
        (self.tmp / "spec.json").write_text(json.dumps(self.spec))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), \
                mock.patch.object(mf, "_anchor_shared", return_value=False):
            self.assertEqual(mf.main(["start", str(self.run), str(self.tmp / "spec.json")]), 1)
        self.assertIn("MAFB_CLOCK_ANCHOR is not set", err.getvalue())
        self.assertFalse(self.run.exists())


class TestFinalize(ManifestCase):

    def test_finalized_run_is_valid(self):
        self.start()
        self.execute()
        self.assertEqual(self.finalize(), [])
        m = self.manifest()
        self.assertEqual(m["ended_utc"], self.iso(self.t0 + 1800))
        self.assertEqual(m["model_recheck"], "ok")
        attempts = (self.run / "attempts.jsonl").read_text().splitlines()
        self.assertEqual(m["record_counts"], {"attempts.jsonl": len(attempts),
                                              "workflows.jsonl": 2, "grades.jsonl": 2})
        self.assertEqual(validate_run_directory(self.run), [])

    def test_fault_file_is_counted_before_or_after(self):
        self.start()
        self.execute()
        rows = [json.loads(line) for line in (self.run / "attempts.jsonl").read_text().splitlines()]
        faults = "".join(json.dumps({"attempt_id": r["attempt_id"], "fault_key": r["fault_key"],
                                     "reached_server": None, "fault_event_ids": [],
                                     "fault_rule_ids": [], "fault_exposed": None}) + "\n"
                         for r in rows)
        (self.run / "attempt_faults.jsonl").write_text(faults)
        self.assertEqual(self.finalize(), [])
        self.assertEqual(self.manifest()["record_counts"]["attempt_faults.jsonl"], len(rows))
        self.assertEqual(validate_run_directory(self.run, require_faults=True), [])

    def test_model_change_during_the_run_is_refused(self):
        self.start()
        self.execute()
        before = self.snapshot()
        self.probe.meta["http://127.0.0.1:11434"] = {"model_digest": "c" * 64,
                                                     "backend_version": "0.40.17"}
        with self.assertRaisesRegex(ManifestError, "edge_cpu: model_digest changed"):
            self.finalize()
        self.probe.meta["http://127.0.0.1:11434"] = {"model_digest": DIGEST,
                                                     "backend_version": "0.41.0"}
        with self.assertRaisesRegex(ManifestError, "backend_version changed"):
            self.finalize()
        self.assertEqual(self.snapshot(), before)

    def test_unused_endpoint_is_not_rechecked(self):
        self.start()
        self.execute(policy=Single(Endpoint("cloud", "http://cloud.invalid", "mock")))
        self.probe.meta["http://127.0.0.1:11434"] = ManifestError("edge is off now")
        self.assertEqual(self.finalize(), [])

    def test_unreachable_server_or_no_recheck(self):
        self.start()
        self.execute()
        self.probe.meta["http://127.0.0.1:11434"] = ManifestError("connection refused")
        with self.assertRaisesRegex(ManifestError, "connection refused"):
            self.finalize()
        self.assertEqual(self.finalize(recheck=False), [])
        self.assertEqual(self.manifest()["model_recheck"], "skipped")

    def test_endpoint_the_manifest_never_checked_is_refused(self):
        del self.spec["endpoints"]["cloud"]
        self.start()
        self.execute(policy=Single(Endpoint("cloud", "http://cloud.invalid", "mock")))
        with self.assertRaisesRegex(ManifestError, "never checked: cloud"):
            self.finalize()

    def test_attempts_counted_with_another_tokenizer(self):
        self.start()
        self.execute()
        m = self.manifest()
        m["tokenizer"] = {"tokenizer_id": "Qwen/Other@" + "1" * 40}
        (self.run / "manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(ManifestError, "mock-whitespace"):
            self.finalize()

    def test_unreadable_records_are_not_counted(self):
        self.start()
        self.execute()
        with open(self.run / "grades.jsonl", "a") as f:
            f.write('{"half": ')
        before = self.snapshot()
        with self.assertRaisesRegex(ManifestError, "cannot be counted"):
            self.finalize()
        self.assertEqual(self.snapshot(), before)
        (self.run / "grades.jsonl").unlink()
        with self.assertRaisesRegex(ManifestError, "grades.jsonl: missing"):
            self.finalize()

    def test_already_finalized_needs_force(self):
        self.start()
        self.execute()
        self.assertEqual(self.finalize(), [])
        with self.assertRaisesRegex(ManifestError, "already finalized"):
            self.finalize()
        self.assertEqual(self.finalize(force=True), [])
        self.assertEqual(self.manifest()["ended_utc"], self.iso(self.t0 + 1860))

    def test_end_before_start_is_refused(self):
        self.start()
        self.execute()
        self.times = iter([self.iso(self.t0 - 60)])
        with self.assertRaisesRegex(ManifestError, "before started_utc"):
            self.finalize()
        self.assertNotIn("ended_utc", self.manifest())

    def test_invalid_run_is_not_finalized_unless_allowed(self):
        self.start()
        self.execute()
        lines = (self.run / "workflows.jsonl").read_text().splitlines()
        (self.run / "workflows.jsonl").write_text(lines[0] + "\n")
        before = (self.run / "manifest.json").read_bytes()
        with self.assertRaisesRegex(ManifestError, "does not validate.*expected_workflow_count"):
            self.finalize()
        self.assertEqual((self.run / "manifest.json").read_bytes(), before)
        self.assertFalse((self.run / "manifest.json.tmp").exists())
        errors = self.finalize(allow_invalid=True)
        self.assertTrue(errors)
        self.assertIn("ended_utc", self.manifest())

    def test_manifest_started_after_the_run_is_refused(self):
        self.mock_start = self.t0 - 5            # the run began before start was written
        self.start()
        self.execute()
        with self.assertRaisesRegex(ManifestError, "before started_utc: start the manifest"):
            self.finalize()
        self.assertNotIn("ended_utc", self.manifest())

    def test_finalize_before_the_run_ended_is_refused(self):
        self.mock_start = self.t0 + 10
        self.start()
        self.execute()
        self.times = iter([self.iso(self.t0 + 5)])     # records go on after this
        with self.assertRaisesRegex(ManifestError, "after the end time"):
            self.finalize()
        self.assertNotIn("ended_utc", self.manifest())

    def test_small_clock_differences_are_tolerated(self):
        self.mock_start = self.t0 - 0.5           # within CLOCK_TOLERANCE_S
        self.start()
        self.execute()
        self.assertEqual(self.finalize(), [])

    def test_default_times_use_the_run_clock(self):
        from mafb.inference import clock
        with mock.patch.object(clock, "now", return_value=1234567890.25):
            self.assertEqual(mf.utc_now(), "2009-02-13T23:31:30.250000+00:00")

    def test_missing_or_broken_manifest(self):
        with self.assertRaisesRegex(ManifestError, "manifest.json"):
            self.finalize()
        self.run.mkdir()
        (self.run / "manifest.json").write_text("[]")
        with self.assertRaisesRegex(ManifestError, "not a manifest"):
            self.finalize()


class TestProbeAndGit(unittest.TestCase):

    def serve(self, tags, version={"version": "0.40.17"}):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = {"/api/version": version, "/api/tags": tags}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_probe_reads_version_and_digest_without_system_proxies(self):
        url = self.serve({"models": [{"name": "other:1b", "digest": "d" * 64},
                                     {"name": "qwen2.5:1.5b", "model": "qwen2.5:1.5b",
                                      "digest": DIGEST}]})
        proxies = {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9",
                   "NO_PROXY": "", "no_proxy": ""}
        with mock.patch.dict(os.environ, proxies):
            self.assertEqual(mf.probe_ollama(url + "/", "qwen2.5:1.5b"),
                             {"model_digest": DIGEST, "backend_version": "0.40.17"})

    def test_probe_matches_latest_tag(self):
        url = self.serve({"models": [{"name": "llama3:latest", "digest": DIGEST}]})
        self.assertEqual(mf.probe_ollama(url, "llama3")["model_digest"], DIGEST)
        with self.assertRaisesRegex(ManifestError, "not installed"):
            mf.probe_ollama(url, "llama3:8b")

    def test_probe_refusals(self):
        cases = (({"models": [{"name": "m", "digest": "short"}]}, {"version": "1"}, "no valid digest"),
                 ({"models": []}, {"version": "1"}, "not installed"),
                 ({"models": [{"name": "m", "digest": DIGEST}]}, {}, "no version"),
                 ({"oops": 1}, {"version": "1"}, "not installed"))
        for tags, version, message in cases:
            with self.subTest(message):
                url = self.serve(tags, version)
                with self.assertRaisesRegex(ManifestError, message):
                    mf.probe_ollama(url, "m")
        from fake_openai_server import closed_port
        port = closed_port()
        with self.assertRaisesRegex(ManifestError, f"127.0.0.1:{port}"):
            mf.probe_ollama(f"http://127.0.0.1:{port}", "m", timeout=2)

    def test_git_state(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ManifestError, "git rev-parse failed"):
                mf.git_state(d)
            env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                   "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
            for cmd in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
                subprocess.run(["git", "-C", d, *cmd], check=True, env=env)
            state = mf.git_state(d)
            self.assertRegex(state["code_commit"], r"^[0-9a-f]{40}$")
            self.assertFalse(state["code_dirty"])
            Path(d, "results.jsonl").write_text("")        # untracked output: still clean
            self.assertEqual(mf.git_state(d)["code_status"], [])
            Path(d, "sub").mkdir()
            Path(d, "sub", "new.py").write_text("")
            state = mf.git_state(d)
            self.assertEqual((state["code_dirty"], state["code_status"]), (True, ["?? sub/new.py"]))
            Path(d, "sub", "new.py").unlink()
            Path(d, "t.txt").write_text("a")
            subprocess.run(["git", "-C", d, "add", "t.txt"], check=True)
            subprocess.run(["git", "-C", d, "commit", "-q", "-m", "t"], check=True, env=env)
            self.assertFalse(mf.git_state(d)["code_dirty"])
            Path(d, "t.txt").write_text("b")
            self.assertEqual(mf.git_state(d)["code_status"], [" M t.txt"])


class TestCli(ManifestCase):

    def test_finalize_cli(self):
        self.start()
        self.execute()
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            self.assertEqual(mf.main(["finalize", str(self.run)]), 1)   # probe: no server
            self.assertIn("nothing was changed", err.getvalue())
            self.assertEqual(mf.main(["finalize", "--no-recheck", str(self.run)]), 0)
            self.assertIn("finalized and valid", out.getvalue())
            self.assertEqual(mf.main(["finalize", str(self.run)]), 1)
            self.assertIn("already finalized", err.getvalue())

    def test_start_cli_reports_errors(self):
        (self.tmp / "spec.json").write_text(json.dumps({**self.spec, "seed": None}))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), \
                mock.patch.object(mf, "_anchor_shared", return_value=True):
            self.assertEqual(mf.main(["start", str(self.run), str(self.tmp / "spec.json")]), 1)
            self.assertEqual(mf.main(["start", str(self.run), str(self.tmp / "none.json")]), 1)
        self.assertIn("seed must be an integer", err.getvalue())
        self.assertFalse(self.run.exists())


if __name__ == "__main__":
    unittest.main()
