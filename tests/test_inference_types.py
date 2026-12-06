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

from mafb.inference import (EdgeFirst, Endpoint, Limits, MockInferenceClient, Single,  # noqa: E402
                            StepContext, ids)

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


if __name__ == "__main__":
    unittest.main()
