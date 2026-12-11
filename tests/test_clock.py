"""The process's one timestamp anchor (mafb.inference.clock, Interface doc section 4.1).

Every epoch timestamp must come from one wall-clock read per process plus perf_counter
differences, in the client, the mock and the runner. A wall-clock jump during a run (WSL
time sync, waking from sleep, NTP) must then leave the records consistent: attempts inside
their step, in order, no overlap.
"""

import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from test_inference_types import check_invariants     # also puts the repo on sys.path

from fake_openai_server import FakeOpenAIServer
from mafb.inference import (EdgeFirst, Endpoint, Limits, MockInferenceClient,
                            OpenAIStreamClient, StepContext, clock, ids)
from mafb.tasks import Task
from mafb.validate import validate_record, validate_run_records
from mafb.workflow import grade_workflow, run_workflow

MSGS = [{"role": "user", "content": "What is 12 + 6?"}]


def ctx(step=0):
    wf = ids.workflow_id("run", "t1", 0)
    return StepContext("run", wf, "t1", ids.step_id(wf, "worker", step), "worker")


def jumping_wall_clock(jump_s):
    """time.time() that is jump_s seconds off, as after a wall-clock step."""
    real = time.time
    return mock.patch("time.time", lambda: real() + jump_s)


class TestAnchor(unittest.TestCase):

    def test_now_is_on_the_wall_clock(self):
        self.assertLess(abs(clock.now() - time.time()), 1.0)

    def test_differences_are_perf_counter_differences(self):
        a = clock.perf()
        self.assertAlmostEqual(clock.to_epoch(a + 1.25) - clock.to_epoch(a), 1.25, places=6)

    def test_anchor_does_not_follow_a_wall_clock_jump(self):
        before = clock.now()
        with jumping_wall_clock(3600):
            after = clock.now()
        self.assertGreaterEqual(after, before)
        self.assertLess(after - before, 1.0)

    def test_mock_default_start_uses_the_anchor(self):
        with jumping_wall_clock(-3600):
            start = MockInferenceClient().start_time
        self.assertLess(abs(start - clock.now()), 1.0)


class TestClientUsesTheAnchor(unittest.TestCase):

    def setUp(self):
        # Edge is slow (first token after the TTFT deadline) so the step has two attempts.
        self.server = FakeOpenAIServer({"*/a0": {"delay_first": 0.3}})
        self.server.__enter__()
        self.policy = EdgeFirst(Endpoint("edge_cpu", self.server.url, "m"),
                                Endpoint("cloud", self.server.url, "m"))

    def tearDown(self):
        self.server.__exit__(None, None, None)

    def test_client_never_reads_the_wall_clock(self):
        # Only the thread running the client is checked: the fake server's HTTP library
        # reads the wall clock for its Date header, which is fine.
        real, client_thread, reads = time.time, threading.get_ident(), []

        def watched():
            if threading.get_ident() == client_thread:
                reads.append(1)
            return real()

        with mock.patch("time.time", watched):
            res = OpenAIStreamClient().complete(MSGS, ctx(), self.policy,
                                                Limits(ttft_deadline_s=0.1))
        self.assertEqual(res.served_by, "cloud")
        self.assertEqual(reads, [])

    def test_records_stay_consistent_across_a_wall_clock_jump(self):
        # A step window measured the way the runner will measure it, with the wall
        # clock stepping back and forward while the step runs.
        for jump in (-0.002, 0.002, -3600, 3600):
            with self.subTest(jump_s=jump):
                step_start = clock.now()
                with jumping_wall_clock(jump):
                    res = OpenAIStreamClient().complete(MSGS, ctx(), self.policy,
                                                        Limits(ttft_deadline_s=0.1))
                step_end = clock.now()
                a0, a1 = res.attempts
                check_invariants(self, res.attempts)
                for a in (a0, a1):
                    self.assertEqual(validate_record("attempt", a.to_dict()), [])
                    self.assertLessEqual(step_start, a.t_start)
                    self.assertLessEqual(a.t_end, step_end)
                self.assertLessEqual(a0.t_end, a1.t_start)     # in order, no overlap


class TestRunnerUsesTheAnchor(unittest.TestCase):
    """Runner and client together: one timeline for steps and attempts."""

    SCRIPTS = {
        "*/planner0/*": {"chunks": ["1. Add 12 and 6."]},
        "*/worker0/a0": {"delay_first": 0.3},                # edge too slow -> fallback
        "*/worker0/a1": {"chunks": ["12 + 6 = 18\n", "FINAL_ANSWER: 18"]},
        "*/checker0/*": {"chunks": ["Correct.\n", "VERDICT: ACCEPT"]},
    }

    def run_workflow(self, wall_clock):
        # mafb.workflow.time is patched too, in case the runner kept its own wall-clock read.
        with FakeOpenAIServer(self.SCRIPTS) as srv, TemporaryDirectory() as tmp:
            log = Path(tmp) / "attempts.jsonl"
            client = OpenAIStreamClient(log_path=str(log))
            policy = EdgeFirst(Endpoint("edge_cpu", srv.url, "m"), Endpoint("cloud", srv.url, "m"))
            try:
                with mock.patch("time.time", wall_clock), \
                     mock.patch("mafb.workflow.time", wall_clock, create=True):
                    workflow = run_workflow(client, Task("t1", "Calculate 12 + 6."), "run", 0,
                                            policy, limits=Limits(ttft_deadline_s=0.1),
                                            workflow_deadline_s=10)
            finally:
                client.close()
            attempts = [json.loads(line) for line in log.read_text().splitlines()]
        return workflow, attempts

    def test_runner_never_reads_the_wall_clock(self):
        real, runner_thread, reads = time.time, threading.get_ident(), []

        def watched():
            if threading.get_ident() == runner_thread:
                reads.append(1)
            return real()

        workflow, attempts = self.run_workflow(watched)
        self.assertEqual(workflow["status"], "completed")
        self.assertEqual(len(attempts), 4)                  # planner, edge, cloud, checker
        self.assertEqual(reads, [])

    def test_run_records_stay_valid_across_a_wall_clock_jump(self):
        real = time.time
        for jump in (-0.002, 0.002, -3600, 3600):
            with self.subTest(jump_s=jump):
                workflow, attempts = self.run_workflow(lambda: real() + jump)
                grade = grade_workflow(workflow, "ref\n#### 18")
                self.assertEqual(validate_run_records(attempts, [workflow], [grade]), [])


if __name__ == "__main__":
    unittest.main()
