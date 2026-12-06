"""Unit tests for mafb.inference: IDs, seeded fault decisions, the log writer and the mock
client. Standard library only, so CI needs nothing extra.

    python -m unittest discover -s tests -p "test_*.py" -v
"""
import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mafb.inference import (SCHEMA_VERSION, AttemptLogWriter, EdgeFirst, Endpoint,  # noqa: E402
                            Limits, MockInferenceClient, Single, StepContext, ids)

EDGE = Endpoint("edge_cpu", "http://127.0.0.1:18081/v1/chat/completions", "qwen2.5:1.5b")
CLOUD = Endpoint("cloud", "http://127.0.0.1:18082/v1/chat/completions", "qwen2.5:1.5b")
MSGS = [{"role": "user", "content": "Natalia sold 48 clips in April and half as many in May."}]


def ctx(task="gsm8k-0007", role="worker", k=0, rep=0, run="pilot1"):
    wf = ids.workflow_id(run, task, rep)
    return StepContext(run_id=run, workflow_id=wf, task_id=task,
                       step_id=ids.step_id(wf, role, k), role=role)


def check_invariants(test, attempts):
    """Attempt Log invariants 1-7 and the per-step limit (10)."""
    for i, r in enumerate(attempts):
        if r.status == "ok":                                                     # 1
            test.assertIsNotNone(r.t_first_token)
            test.assertTrue(r.content_complete)
            test.assertIsNone(r.error_kind)
            test.assertIsNotNone(r.finish_reason)
        else:                                                                    # 2
            test.assertIsNotNone(r.error_kind)
            test.assertFalse(r.content_complete)
        test.assertEqual(r.ttft_s is None, r.t_first_token is None)              # 3
        test.assertEqual(r.t_first_token is None, r.n_chunks == 0)
        seq = [t for t in (r.t_start, r.t_headers, r.t_first_token,              # 4
                           r.t_last_token, r.t_end) if t is not None]
        test.assertEqual(seq, sorted(seq))
        test.assertEqual(r.attempt_index, i)                                     # 5
        if i:
            test.assertGreaterEqual(r.t_start, attempts[i - 1].t_end)
        test.assertEqual(r.retry_reason == "none", r.attempt_index == 0)         # 6
        for name in ("prompt_tokens_reported", "completion_tokens_reported",     # 7
                     "prompt_tokens_computed", "completion_tokens_computed"):
            v = getattr(r, name)
            test.assertTrue(v is None or (isinstance(v, int) and v >= 0), name)
    test.assertLessEqual(sum(r.retry_reason == "endpoint_fallback" for r in attempts), 1)


class TestIds(unittest.TestCase):
    def test_formats(self):
        c = ctx()
        self.assertEqual(c.workflow_id, "pilot1/gsm8k-0007/r0")
        self.assertEqual(c.step_id, "pilot1/gsm8k-0007/r0/worker0")
        aid = ids.attempt_id(c.step_id, 1)
        self.assertEqual(aid, "pilot1/gsm8k-0007/r0/worker0/a1")
        self.assertEqual(ids.fault_key(aid, "pilot1"), "gsm8k-0007/r0/worker0/a1")

    def test_slash_rejected(self):
        with self.assertRaises(ValueError):
            ids.workflow_id("run/1", "t", 0)

    def test_fault_key_same_across_runs(self):
        a = ids.attempt_id(ctx(run="cpu_run").step_id, 0)
        b = ids.attempt_id(ctx(run="gpu_run").step_id, 0)
        self.assertEqual(ids.fault_key(a, "cpu_run"), ids.fault_key(b, "gpu_run"))

    def test_fault_fires_deterministic_and_calibrated(self):
        keys = [f"gsm8k-{i:04d}/r0/worker0/a0" for i in range(2000)]
        first = [ids.fault_fires(0, "r1", k, 0.3) for k in keys]
        self.assertEqual(first, [ids.fault_fires(0, "r1", k, 0.3) for k in keys])
        self.assertAlmostEqual(sum(first) / len(first), 0.3, delta=0.04)
        self.assertNotEqual(first, [ids.fault_fires(1, "r1", k, 0.3) for k in keys])


class TestMockClient(unittest.TestCase):
    def test_single_ok(self):
        m = MockInferenceClient(answers={"*/worker*": "so she sold 72 clips. FINAL_ANSWER: 72"})
        res = m.complete(MSGS, ctx(), Single(CLOUD), Limits())
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.served_by, "cloud")
        self.assertIn("FINAL_ANSWER: 72", res.content)
        self.assertEqual(len(res.attempts), 1)
        r = res.attempts[0]
        self.assertIsNone(r.ttft_deadline_s)            # first-token deadline is edge-only
        self.assertEqual(r.token_source, "both")
        check_invariants(self, res.attempts)

    def test_fault_induced_fallback(self):
        m = MockInferenceClient(answers={"*": "FINAL_ANSWER: 72"},
                                faults={"*/worker0/a0": "conn_reset"})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits())
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.served_by, "cloud")
        a0, a1 = res.attempts
        self.assertEqual((a0.status, a0.error_kind), ("transport_error", "conn_reset"))
        self.assertEqual(a1.retry_reason, "endpoint_fallback")
        check_invariants(self, res.attempts)

    def test_load_induced_fallback_without_fault(self):
        m = MockInferenceClient(answers={"*": "FINAL_ANSWER: 72"}, ttft={"edge_cpu": 3.0})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits(ttft_deadline_s=2.0))
        a0 = res.attempts[0]
        self.assertEqual((a0.status, a0.error_kind), ("aborted", "ttft_deadline"))
        self.assertTrue(a0.cancelled_by_client)
        self.assertAlmostEqual(a0.total_s, 2.0, places=6)
        self.assertIsNone(a0.completion_tokens_reported)   # unknown is not zero
        self.assertEqual(a0.completion_tokens_computed, 0)
        self.assertEqual(res.served_by, "cloud")
        check_invariants(self, res.attempts)

    def test_partial_content_kept_on_stream_cut(self):
        m = MockInferenceClient(answers={"*": "one two three four five six seven eight"},
                                faults={"*/a0": "stream_cut", "*/a1": "stream_cut"})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits())
        self.assertEqual((res.status, res.failure_reason), ("failed", "all_attempts_failed"))
        for r in res.attempts:
            self.assertEqual(r.content, "one two three four")
            self.assertFalse(r.content_complete)
            self.assertEqual(r.token_source, "computed")
        check_invariants(self, res.attempts)

    def test_deadline_exhausted_before_fallback(self):
        m = MockInferenceClient(faults={"*/a0": "ttft_deadline"})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD),
                         Limits(ttft_deadline_s=2.0, step_deadline_s=2.0))
        self.assertEqual((res.status, res.failure_reason), ("failed", "deadline_exhausted"))
        self.assertEqual(len(res.attempts), 1)              # no second connection opened
        check_invariants(self, res.attempts)

    def test_step_deadline_mid_stream(self):
        m = MockInferenceClient(answers={"*": " ".join(["w"] * 100)}, tokens_per_s=10)
        res = m.complete(MSGS, ctx(), Single(CLOUD), Limits(step_deadline_s=3.0))
        r = res.attempts[0]
        self.assertEqual((r.status, r.error_kind), ("aborted", "step_deadline"))
        self.assertGreater(r.n_chunks, 0)
        self.assertAlmostEqual(r.total_s, 3.0, places=6)
        self.assertEqual(res.failure_reason, "deadline_exhausted")
        check_invariants(self, res.attempts)

    def test_http_error_and_length_stop(self):
        m = MockInferenceClient(answers={"*": "a b c d e"}, faults={"*/a0": "http_500"})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits(), max_tokens=3)
        a0, a1 = res.attempts
        self.assertEqual((a0.status, a0.http_status), ("http_error", 500))
        self.assertEqual((a1.finish_reason, a1.content), ("length", "a b c"))
        check_invariants(self, res.attempts)

    def test_log_written_and_threads(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "attempts.jsonl")
            m = MockInferenceClient(answers={"*": "FINAL_ANSWER: 1"},
                                    faults={"*/worker0/a0": "conn_reset"}, log_path=path)

            def run(i):
                m.complete(MSGS, ctx(task=f"gsm8k-{i:04d}"), EdgeFirst(EDGE, CLOUD), Limits())

            threads = [threading.Thread(target=run, args=(i,)) for i in range(20)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            m.close()
            with open(path) as f:
                rows = [json.loads(line) for line in f]
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({r["attempt_id"] for r in rows}), 40)   # invariant 9
        self.assertNotIn("fault_exposed", rows[0])                     # lives in attempt_faults.jsonl


class TestMockReviewFixes(unittest.TestCase):
    """Regression tests for the three PR1 review findings."""

    MULTI = "Calculation: 12 + 6 = 18\nFINAL_ANSWER: 18"

    def test_multiline_content_preserved(self):
        m = MockInferenceClient(answers={"*": self.MULTI})
        res = m.complete(MSGS, ctx(), Single(CLOUD), Limits())
        self.assertEqual(res.content, self.MULTI)
        self.assertEqual(res.attempts[0].content_sha256, ids.sha256_text(self.MULTI))
        check_invariants(self, res.attempts)

    def test_cut_stream_keeps_exact_prefix(self):
        text = "line one\nline two\n\nline three\tend  "
        m = MockInferenceClient(answers={"*": text}, faults={"*/a0": "stream_cut"})
        r = m.complete(MSGS, ctx(), Single(CLOUD), Limits()).attempts[0]
        self.assertTrue(text.startswith(r.content))
        self.assertIn("\n", r.content)
        self.assertEqual(r.content, "line one\nline")           # 7 chunks, cut after 3
        m2 = MockInferenceClient(answers={"*": text})
        self.assertEqual(m2.complete(MSGS, ctx(), Single(CLOUD), Limits()).content, text)

    def test_connect_timeout_capped_by_step_deadline(self):
        m = MockInferenceClient(faults={"*/a0": "connect_timeout"})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD),
                         Limits(connect_timeout_s=5.0, step_deadline_s=1.0))
        self.assertEqual(res.failure_reason, "deadline_exhausted")
        self.assertEqual(len(res.attempts), 1)
        r = res.attempts[0]
        self.assertEqual((r.status, r.error_kind), ("aborted", "step_deadline"))
        self.assertAlmostEqual(r.total_s, 1.0, places=6)
        check_invariants(self, res.attempts)

    def test_stream_idle_capped_by_step_deadline(self):
        m = MockInferenceClient(answers={"*": "a b c d e f"}, faults={"*/a0": "stream_idle"})
        res = m.complete(MSGS, ctx(), Single(CLOUD),
                         Limits(stream_idle_s=10.0, step_deadline_s=2.0))
        r = res.attempts[0]
        self.assertEqual((r.status, r.error_kind), ("aborted", "step_deadline"))
        self.assertAlmostEqual(r.total_s, 2.0, places=6)
        self.assertEqual(r.content, "a b c")               # prefix received before the stall
        check_invariants(self, res.attempts)

    def test_no_attempt_exceeds_step_budget(self):
        kinds = ["connect_timeout", "conn_reset", "http_503", "ttft_deadline",
                 "read_timeout", "stream_cut", "stream_idle", None]
        for budget in (0.003, 0.05, 0.5, 1.0, 3.0):
            for kind in kinds:
                faults = {"*/a0": kind} if kind else {}
                m = MockInferenceClient(answers={"*": " ".join(["w"] * 40)}, faults=faults)
                res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD),
                                 Limits(step_deadline_s=budget))
                spent = res.attempts[-1].t_end - res.attempts[0].t_start
                self.assertLessEqual(spent, budget + 1e-6, (budget, kind))   # float epoch rounding
                check_invariants(self, res.attempts)

    def test_deadline_tie_is_deterministic(self):
        m = MockInferenceClient(faults={"*/a0": "ttft_deadline"})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD),
                         Limits(ttft_deadline_s=1.0, step_deadline_s=1.0))
        self.assertEqual(res.attempts[0].error_kind, "step_deadline")
        self.assertEqual(res.failure_reason, "deadline_exhausted")

    def test_consecutive_steps_are_causally_ordered(self):
        m = MockInferenceClient(start_time=1000.0)
        planner = m.complete(MSGS, ctx(role="planner"), Single(CLOUD), Limits())
        worker = m.complete(MSGS, ctx(role="worker"), Single(CLOUD), Limits())
        self.assertGreaterEqual(worker.attempts[0].t_start, planner.attempts[-1].t_end)
        self.assertEqual(m.now(ctx().workflow_id), worker.attempts[-1].t_end)

    def test_clock_is_per_workflow_and_injectable(self):
        m = MockInferenceClient(start_time=0.0)
        a = ctx(task="gsm8k-0001")
        m.complete(MSGS, a, Single(CLOUD), Limits())
        b = m.complete(MSGS, ctx(task="gsm8k-0002"), Single(CLOUD), Limits())
        self.assertEqual(b.attempts[0].t_start, 0.0)       # other workflows don't wait
        before = m.now(a.workflow_id)
        m.advance(a.workflow_id, 0.25)                     # runner-side time between steps
        nxt = m.complete(MSGS, ctx(task="gsm8k-0001", role="checker"), Single(CLOUD), Limits())
        self.assertAlmostEqual(nxt.attempts[0].t_start, before + 0.25, places=9)
        with self.assertRaises(ValueError):
            m.advance(a.workflow_id, -1.0)


class TestMockTimeoutOrdering(unittest.TestCase):
    """Second review round: every phase obeys the earliest active limit."""

    def test_ttft_deadline_beats_connect_timeout(self):
        m = MockInferenceClient(faults={"*/a0": "connect_timeout"})
        res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD),
                         Limits(ttft_deadline_s=2.0, connect_timeout_s=5.0))
        a0 = res.attempts[0]
        self.assertEqual((a0.status, a0.error_kind), ("aborted", "ttft_deadline"))
        self.assertAlmostEqual(a0.total_s, 2.0, places=6)
        self.assertEqual(res.served_by, "cloud")
        check_invariants(self, res.attempts)

    def test_headers_never_after_end(self):
        for kw in ({"step_deadline_s": 0.003}, {"ttft_deadline_s": 0.003}):
            m = MockInferenceClient()
            res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits(**kw))
            a0 = res.attempts[0]
            self.assertIsNone(a0.t_headers, kw)
            self.assertAlmostEqual(a0.total_s, 0.003, places=6)
            check_invariants(self, res.attempts)

    def test_read_timeout_beats_longer_stream_idle(self):
        m = MockInferenceClient(answers={"*": "a b c d"}, faults={"*/a0": "stream_idle"})
        r = m.complete(MSGS, ctx(), Single(CLOUD),
                       Limits(stream_idle_s=10.0, read_timeout_s=4.0)).attempts[0]
        self.assertEqual((r.status, r.error_kind), ("aborted", "read_timeout"))
        self.assertFalse(r.cancelled_by_client)
        self.assertAlmostEqual(r.t_end - r.t_last_token, 4.0, places=6)
        self.assertEqual(r.content, "a b")

    def test_slow_chunks_trip_stream_idle(self):
        m = MockInferenceClient(answers={"*": "a b c d"}, tokens_per_s=0.1)   # 10 s gaps
        r = m.complete(MSGS, ctx(), Single(CLOUD), Limits(stream_idle_s=5.0)).attempts[0]
        self.assertEqual((r.error_kind, r.content), ("stream_idle", "a"))
        self.assertAlmostEqual(r.t_end - r.t_first_token, 5.0, places=6)

    def test_slow_chunks_trip_read_timeout_without_idle_watchdog(self):
        m = MockInferenceClient(answers={"*": "a b c d"}, tokens_per_s=0.1)
        r = m.complete(MSGS, ctx(), Single(CLOUD),
                       Limits(stream_idle_s=None, read_timeout_s=7.0)).attempts[0]
        self.assertEqual((r.error_kind, r.content), ("read_timeout", "a"))

    def test_event_exactly_at_limit_is_delivered(self):
        m = MockInferenceClient(start_time=0.0, ttft={"edge_cpu": 2.0})
        r = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD),
                       Limits(ttft_deadline_s=2.0)).attempts[0]
        self.assertEqual(r.status, "ok")                    # first token at exactly 2.0

    def test_tie_ranking_is_consistent(self):
        cases = [  # (limits, fault, expected winner)
            (dict(ttft_deadline_s=1.0, step_deadline_s=1.0), "ttft_deadline", "step_deadline"),
            (dict(ttft_deadline_s=1.0, connect_timeout_s=1.0), "connect_timeout", "ttft_deadline"),
            (dict(stream_idle_s=3.0, read_timeout_s=3.0), "stream_idle", "stream_idle"),
            (dict(step_deadline_s=1.0, connect_timeout_s=1.0, ttft_deadline_s=None),
             "connect_timeout", "step_deadline"),
        ]
        for kw, fault, winner in cases:
            m = MockInferenceClient(start_time=0.0, answers={"*": "a b c d"},
                                    faults={"*/a0": fault})
            r = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits(**kw)).attempts[0]
            self.assertEqual(r.error_kind, winner, kw)

    def test_grid_never_breaks_invariants_or_limits(self):
        faults = [None, "connect_timeout", "conn_reset", "http_500", "ttft_deadline",
                  "read_timeout", "stream_cut", "stream_idle", "stream_incomplete", "bad_json"]
        for fault in faults:
            for ttft_dl in (None, 0.003, 0.5, 2.0):
                for idle in (None, 0.05, 10.0):
                    for read in (0.003, 0.2, 120.0):
                        for step in (None, 0.003, 0.3, 5.0):
                            for tps in (5.0, 100.0):
                                lim = Limits(ttft_deadline_s=ttft_dl, stream_idle_s=idle,
                                             read_timeout_s=read, connect_timeout_s=1.0,
                                             step_deadline_s=step)
                                m = MockInferenceClient(
                                    start_time=0.0, tokens_per_s=tps,
                                    answers={"*": "one two\nthree four five six"},
                                    faults={"*/a0": fault} if fault else {})
                                res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), lim)
                                key = (fault, ttft_dl, idle, read, step, tps)
                                check_invariants(self, res.attempts)
                                for r in res.attempts:
                                    self.assertLessEqual(r.t_start, r.t_end, key)
                                    if r.t_headers is not None:
                                        self.assertLessEqual(r.t_headers, r.t_end, key)
                                    if r.ttft_deadline_s is not None and r.n_chunks == 0:
                                        self.assertLessEqual(r.total_s,
                                                             r.ttft_deadline_s + 1e-9, key)
                                if step is not None:
                                    spent = res.attempts[-1].t_end - res.attempts[0].t_start
                                    self.assertLessEqual(spent, step + 1e-9, key)


class TestInputValidation(unittest.TestCase):
    """Bad inputs fail at the call site with a clear message, not later in the validator."""

    def test_schema_version_matches_attempt_log_doc(self):
        self.assertEqual(SCHEMA_VERSION, "0.2")

    def test_id_helpers_reject_bad_parts(self):
        for args in [("", "t", 0), ("r", "", 0), ("r", "t", -1), ("r", "t", True),
                     ("r", " t", 0), ("r", "t", 1.0)]:
            with self.assertRaises(ValueError, msg=args):
                ids.workflow_id(*args)
        wf = ids.workflow_id("r", "t", 0)
        for role, k in [("worker1", 0), ("work/er", 0), ("", 0), ("worker", -1)]:
            with self.assertRaises(ValueError, msg=(role, k)):
                ids.step_id(wf, role, k)
        with self.assertRaises(ValueError):
            ids.attempt_id(ids.step_id(wf, "worker"), -1)
        for p in (-0.1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError, msg=p):
                ids.fault_fires(0, "r1", "k", p)
        self.assertTrue(ids.fault_fires(0, "r1", "k", 1.0))
        self.assertFalse(ids.fault_fires(0, "r1", "k", 0.0))

    def test_step_context_rejects_inconsistent_ids(self):
        wf = ids.workflow_id("run", "task", 0)
        good = dict(run_id="run", workflow_id=wf, task_id="task",
                    step_id=ids.step_id(wf, "worker", 0), role="worker")
        StepContext(**good)
        bad = [dict(role="critic", step_id=ids.step_id(wf, "critic", 0)),
               dict(step_id=ids.step_id(wf, "checker", 0)),           # role mismatch
               dict(workflow_id="run/other/r0"),
               dict(run_id="other"),
               dict(semantic_retry_of=ids.step_id(wf, "worker", 0)),  # points at itself
               dict(semantic_retry_of="run/task/r1/worker0")]         # other workflow
        for change in bad:
            with self.assertRaises(ValueError, msg=change):
                StepContext(**{**good, **change})

    def test_limits_reject_bad_values(self):
        for kw in [dict(ttft_deadline_s=0), dict(stream_idle_s=-1), dict(read_timeout_s=None),
                   dict(connect_timeout_s=0), dict(step_deadline_s=float("inf")),
                   dict(ttft_deadline_s=float("nan")), dict(read_timeout_s="5")]:
            with self.assertRaises(ValueError, msg=kw):
                Limits(**kw)
        Limits(ttft_deadline_s=None, stream_idle_s=None, step_deadline_s=None)

    def test_endpoints_and_policy(self):
        with self.assertRaises(ValueError):
            Endpoint("", "http://x", "m")
        with self.assertRaises(ValueError):
            EdgeFirst(EDGE, EDGE)

    def test_mock_rejects_bad_config(self):
        for kw in [dict(faults={"*": "conn_rest"}), dict(faults={"*": "http_200"}),
                   dict(faults={"*": "step_deadline"}), dict(answers={"*": "  "}),
                   dict(default_answer=""), dict(tokens_per_s=0), dict(ttft={"cloud": -1})]:
            with self.assertRaises(ValueError, msg=kw):
                MockInferenceClient(**kw)
        m = MockInferenceClient()
        with self.assertRaises(ValueError):
            m.complete(MSGS, ctx(), Single(CLOUD), Limits(), max_tokens=0)

    def test_log_writer_rejects_nan_and_closed(self):
        with tempfile.TemporaryDirectory() as d:
            w = AttemptLogWriter(os.path.join(d, "a", "attempts.jsonl"))   # creates the dir
            r = MockInferenceClient().complete(MSGS, ctx(), Single(CLOUD), Limits()).attempts[0]
            r.total_s = float("nan")
            with self.assertRaises(ValueError):
                w.write(r)
            w.close()
            w.close()                                                     # idempotent
            r.total_s = 1.0
            with self.assertRaises(ValueError):
                w.write(r)


class TestMockFaultKinds(unittest.TestCase):

    def test_stream_incomplete_and_bad_json(self):
        for kind, status in (("stream_incomplete", "transport_error"),
                             ("bad_json", "protocol_error")):
            m = MockInferenceClient(answers={"*": "a b c d"}, faults={"*/a0": kind})
            res = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits())
            a0, a1 = res.attempts
            self.assertEqual((a0.status, a0.error_kind, a0.content), (status, kind, "a b"))
            self.assertFalse(a0.cancelled_by_client)
            self.assertEqual(res.served_by, "cloud")
            check_invariants(self, res.attempts)

    def test_error_class_set_for_every_failure(self):
        for kind in ("connect_timeout", "conn_refused", "conn_reset", "http_503",
                     "ttft_deadline", "read_timeout", "stream_cut", "stream_idle",
                     "stream_incomplete", "bad_json"):
            m = MockInferenceClient(faults={"*/a0": kind})
            r = m.complete(MSGS, ctx(), EdgeFirst(EDGE, CLOUD), Limits()).attempts[0]
            self.assertNotEqual(r.status, "ok", kind)
            self.assertTrue(r.error_class and r.error_msg, kind)
            self.assertLessEqual(len(r.error_msg), 300)

    def test_first_token_never_before_headers(self):
        m = MockInferenceClient(ttft={"cloud": 0.0})
        r = m.complete(MSGS, ctx(), Single(CLOUD), Limits()).attempts[0]
        self.assertGreaterEqual(r.t_first_token, r.t_headers)
        check_invariants(self, [r])

    def test_unmatched_attempts_use_default_answer(self):
        m = MockInferenceClient(answers={"*/planner*": "Plan"})
        res = m.complete(MSGS, ctx(role="worker"), Single(CLOUD), Limits())
        self.assertEqual(res.content, "FINAL_ANSWER: 0")


class TestRunnerShapedWorkflow(unittest.TestCase):
    """End to end the way the runner will use the mock: planner, worker, checker rejects,
    worker retries once (semantic retry), checker accepts. Max 5 steps, 10 attempts."""

    def test_full_workflow_log_is_valid(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "attempts.jsonl")
            m = MockInferenceClient(
                start_time=0.0, log_path=path,
                answers={"*/planner0/*": "Plan:\n1. add\n2. check",
                         "*/worker0/*": "12 + 5 = 17\nFINAL_ANSWER: 17",
                         "*/worker1/*": "12 + 6 = 18\nFINAL_ANSWER: 18",
                         "*/checker0/*": "VERDICT: REJECT", "*/checker1/*": "VERDICT: ACCEPT"},
                faults={"*/worker0/a0": "stream_cut", "*/checker1/a0": "conn_refused"},
                ttft={"edge_cpu": 0.3, "cloud": 0.2})
            wf = ids.workflow_id("pilot1", "gsm8k-0007", 0)
            plan = [("planner", 0, None), ("worker", 0, None), ("checker", 0, None),
                    ("worker", 1, ids.step_id(wf, "worker", 0)), ("checker", 1, None)]
            results = []
            for role, k, retry_of in plan:
                c = StepContext("pilot1", wf, "gsm8k-0007", ids.step_id(wf, role, k), role,
                                semantic_retry_of=retry_of)
                results.append(m.complete(MSGS, c, EdgeFirst(EDGE, CLOUD),
                                          Limits(step_deadline_s=30.0)))
            m.close()
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
        self.assertTrue(all(r.status == "ok" for r in results))
        self.assertEqual(results[3].content, "12 + 6 = 18\nFINAL_ANSWER: 18")
        attempts = [a for r in results for a in r.attempts]
        self.assertEqual(len(rows), len(attempts))
        self.assertLessEqual(len(rows), 10)
        self.assertEqual(len({r["attempt_id"] for r in rows}), len(rows))
        self.assertTrue(all(r["schema_version"] == SCHEMA_VERSION for r in rows))
        for r in results:
            check_invariants(self, r.attempts)
        for prev, nxt in zip(attempts, attempts[1:]):                    # causal order
            self.assertGreaterEqual(nxt.t_start, prev.t_end)
        self.assertEqual(rows[1]["content"], attempts[1].content)        # newlines round-trip


if __name__ == "__main__":
    unittest.main()
