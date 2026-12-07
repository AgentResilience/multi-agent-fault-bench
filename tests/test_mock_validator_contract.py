"""Contract test between PR1 (inference types and mock client) and PR2 (record validation).

Every attempt record the mock can produce must pass validate_record, including after a
round trip through the attempt log file. If either side changes the record format or an
invariant, this test fails in CI before the change reaches main (Attempt Log section 5).
"""

import os
import random
import tempfile
import unittest

from mafb.inference import (EdgeFirst, Endpoint, Limits, MockInferenceClient, Single,
                            StepContext, ids)
from mafb.validate import parse_json, validate_record

EDGE = Endpoint("edge_cpu", "http://127.0.0.1:28081/v1/chat/completions", "qwen2.5:1.5b")
EDGE_GPU = Endpoint("edge_gpu", "http://127.0.0.1:28083/v1/chat/completions", "qwen2.5:1.5b")
CLOUD = Endpoint("cloud", "http://127.0.0.1:28082/v1/chat/completions", "qwen2.5:1.5b")
MSGS = [{"role": "user", "content": "Solve 12 + 6"}]
FAULT_KINDS = [None, "connect_timeout", "conn_refused", "conn_reset", "http_404", "http_500",
               "http_503", "ttft_deadline", "read_timeout", "stream_cut", "stream_idle",
               "stream_incomplete", "bad_json"]
ANSWERS = ["FINAL_ANSWER: 18", "x", "12 + 6 = 18\nFINAL_ANSWER: 18",
           "  leading and trailing space  ", "VERDICT: ACCEPT"]


def make_ctx(role="worker", k=0, task="gsm8k-0007", rep=0):
    wf = ids.workflow_id("contract", task, rep)
    retry_of = ids.step_id(wf, "worker", 0) if (role == "worker" and k == 1) else None
    return StepContext("contract", wf, task, ids.step_id(wf, role, k), role,
                       semantic_retry_of=retry_of)


class TestMockOutputPassesValidator(unittest.TestCase):

    def assert_valid(self, attempts, label):
        for a in attempts:
            errors = validate_record("attempt", a.to_dict())
            self.assertEqual(errors, [], f"{label}: {a.attempt_id}: {errors}")

    def test_every_fault_kind_under_every_policy(self):
        policies = {"single_edge_cpu": Single(EDGE), "single_edge_gpu": Single(EDGE_GPU),
                    "single_cloud": Single(CLOUD), "edge_cpu_first": EdgeFirst(EDGE, CLOUD),
                    "edge_gpu_first": EdgeFirst(EDGE_GPU, CLOUD)}
        for kind in FAULT_KINDS:
            for second in (None, "conn_reset"):
                for name, policy in policies.items():
                    faults = {}
                    if kind:
                        faults["*/a0"] = kind
                    if second:
                        faults["*/a1"] = second
                    m = MockInferenceClient(faults=faults)
                    res = m.complete(MSGS, make_ctx(), policy, Limits())
                    self.assert_valid(res.attempts, f"{kind}/{second}/{name}")

    def test_randomised_limits_timing_and_answers(self):
        rng = random.Random(20261207)                    # fixed seed: same cases every run
        for case in range(600):
            limits = Limits(
                ttft_deadline_s=rng.choice([None, 0.01, 0.3, 2.0]),
                stream_idle_s=rng.choice([None, 0.05, 1.0, 10.0]),
                read_timeout_s=rng.choice([0.02, 0.5, 120.0]),
                connect_timeout_s=rng.choice([0.001, 0.5, 5.0]),
                step_deadline_s=rng.choice([None, 0.003, 0.2, 10.0]))
            faults = {}
            for index in (0, 1):
                kind = rng.choice(FAULT_KINDS)
                if kind is not None:
                    faults[f"*/a{index}"] = kind
            m = MockInferenceClient(start_time=rng.choice([0.0, 1.7e9]),
                                    tokens_per_s=rng.choice([0.5, 5.0, 50.0, 1000.0]),
                                    ttft={"edge_cpu": rng.choice([0.0, 0.05, 1.0, 3.0]),
                                          "edge_gpu": rng.choice([0.0, 0.05, 0.5]),
                                          "cloud": rng.choice([0.0, 0.05, 1.0])},
                                    answers={"*": rng.choice(ANSWERS)}, faults=faults)
            policy = rng.choice([Single(EDGE), Single(EDGE_GPU), Single(CLOUD),
                                 EdgeFirst(EDGE, CLOUD), EdgeFirst(EDGE_GPU, CLOUD)])
            res = m.complete(MSGS, make_ctx(), policy, limits,
                             max_tokens=rng.choice([1, 2, 256]))
            self.assert_valid(res.attempts, f"case {case}")

    def test_full_workflow_round_trips_through_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "attempts.jsonl")
            m = MockInferenceClient(
                start_time=0.0, log_path=path,
                answers={"*/planner0/*": "Plan:\n1. add",
                         "*/worker*/*": "12 + 6 = 18\nFINAL_ANSWER: 18",
                         "*/checker0/*": "VERDICT: REJECT", "*/checker1/*": "VERDICT: ACCEPT"},
                faults={"*/worker0/a0": "stream_cut", "*/checker1/a0": "http_503"})
            for role, k in [("planner", 0), ("worker", 0), ("checker", 0),
                            ("worker", 1), ("checker", 1)]:
                m.complete(MSGS, make_ctx(role, k), EdgeFirst(EDGE, CLOUD),
                           Limits(step_deadline_s=30.0))
            m.close()
            with open(path, encoding="utf-8") as f:
                rows = [parse_json(line) for line in f]
        self.assertEqual(len(rows), 7)                   # two steps fell back to cloud
        for row in rows:
            self.assertEqual(validate_record("attempt", row), [], row["attempt_id"])


if __name__ == "__main__":
    unittest.main()
