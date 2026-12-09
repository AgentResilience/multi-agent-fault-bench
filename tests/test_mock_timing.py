"""Mock timing must not depend on how large the epoch start time is (issue #2).

At epoch scale (~1.7e9 s) a float cannot separate instants ~0.2 µs apart, so comparing
absolute times let rounding reorder a first token and its deadline, or skip a fallback.
The mock now compares offsets from the attempt start and adds the epoch only when it
writes a record; these cases must come out the same for every start time.
"""

import unittest

from test_inference_types import check_invariants     # also puts the repo on sys.path

from mafb.inference import (EdgeFirst, Endpoint, Limits, MockInferenceClient, Single,
                            StepContext, ids)
from mafb.validate import validate_record

EDGE = Endpoint("edge_cpu", "http://edge.invalid", "m")
CLOUD = Endpoint("cloud", "http://cloud.invalid", "m")
STARTS = (0.0, 2.0 ** 30, 1.7e9, 4.1e9)        # zero, test value, today, year ~2100
NS = 1e-8                                      # 10 ns


def run(start, policy, limits, **client_kw):
    client = MockInferenceClient(answers={"*": "Working 12 + 6\nFINAL_ANSWER: 18"},
                                 start_time=start, **client_kw)
    wf = ids.workflow_id("r", "t", 0)
    ctx = StepContext("r", wf, "t", ids.step_id(wf, "worker", 0), "worker")
    return client.complete([{"role": "user", "content": "x"}], ctx, policy, limits)


class TestMockTimingAtEpochScale(unittest.TestCase):

    def outcome(self, start, policy, limits, **kw):
        res = run(start, policy, limits, **kw)
        check_invariants(self, res.attempts)
        for a in res.attempts:
            self.assertEqual(validate_record("attempt", a.to_dict()), [], a.attempt_id)
        return [(a.endpoint, a.error_kind) for a in res.attempts], res.failure_reason

    def same_for_every_start(self, expected, policy, limits, **kw):
        for start in STARTS:
            with self.subTest(start=start):
                self.assertEqual(self.outcome(start, policy, limits, **kw), expected)

    def test_first_token_just_after_the_deadline_is_an_abort(self):
        self.same_for_every_start(
            ([("edge_cpu", "ttft_deadline"), ("cloud", None)], None),
            EdgeFirst(EDGE, CLOUD), Limits(ttft_deadline_s=0.3 - NS),
            ttft={"edge_cpu": 0.3, "cloud": 0.1})

    def test_first_token_just_before_the_deadline_is_delivered(self):
        self.same_for_every_start(
            ([("edge_cpu", None)], None),
            EdgeFirst(EDGE, CLOUD), Limits(ttft_deadline_s=0.3),
            ttft={"edge_cpu": 0.3 - NS})

    def test_fallback_is_not_skipped_when_the_step_budget_is_just_larger(self):
        self.same_for_every_start(
            ([("edge_cpu", "ttft_deadline"), ("cloud", "step_deadline")], "deadline_exhausted"),
            EdgeFirst(EDGE, CLOUD), Limits(ttft_deadline_s=0.3, step_deadline_s=0.3 + NS),
            ttft={"edge_cpu": 5.0, "cloud": 0.1})

    def test_stream_idle_just_shorter_than_the_chunk_gap(self):
        gap = 0.25                                         # tokens_per_s=4
        self.same_for_every_start(
            ([("cloud", "stream_idle")], "all_attempts_failed"),
            Single(CLOUD), Limits(stream_idle_s=gap - NS), tokens_per_s=4)
        self.same_for_every_start(
            ([("cloud", None)], None),
            Single(CLOUD), Limits(stream_idle_s=gap + NS), tokens_per_s=4)

    def test_durations_are_exact_offsets(self):
        a = run(1.7e9, Single(CLOUD), Limits(), ttft={"cloud": 0.3}, tokens_per_s=4).attempts[0]
        self.assertEqual(a.ttft_s, 0.3)                    # not rounded at epoch scale
        self.assertEqual(a.tpot_s, 0.25)
        self.assertAlmostEqual(a.t_end - a.t_start, a.total_s, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
