"""Semantic validation and corrupted-record regression tests."""

import unittest

from mafb.validate import validate_record

from test_record_schemas import make_attempts
from test_workflow_schemas import (
    workflow_record,
    grade_record,
)


class TestAttemptValidation(unittest.TestCase):

    def setUp(self):
        self.record = make_attempts()[0]

    def test_valid_attempt(self):
        self.assertEqual(
            validate_record("attempt", self.record), []
        )

    def test_valid_fallback(self):
        for record in make_attempts("conn_reset"):
            self.assertEqual(
                validate_record("attempt", record), []
            )

    def test_valid_interrupted_stream(self):
        for record in make_attempts("stream_cut"):
            self.assertEqual(
                validate_record("attempt", record), []
            )

    def test_corrupted_attempts(self):
        cases = [
            (
                {"attempt_id": "incorrect"},
                "attempt_id",
            ),
            (
                {"fault_key": "incorrect"},
                "fault_key",
            ),
            (
                {"attempt_index": 2},
                "maximum two attempts",
            ),
            (
                {"retry_reason": "endpoint_fallback"},
                "retry_reason",
            ),
            (
                {"content_complete": False},
                "incomplete content",
            ),
            (
                {"error_kind": "conn_reset"},
                "error_kind",
            ),
            (
                {"finish_reason": None},
                "finish_reason",
            ),
            (
                {"cancelled_by_client": True},
                "cancelled",
            ),
            (
                {"t_end": None},
                "no t_end",
            ),
            (
                {"total_s": 999.0},
                "total_s inconsistent",
            ),
            (
                {"t_headers": self.record["t_end"] + 1},
                "timestamps are out of order",
            ),
            (
                {"ttft_s": None},
                "TTFT",
            ),
            (
                {"ttft_s": 99.0},
                "ttft_s inconsistent",
            ),
            (
                {"tpot_s": 99.0},
                "tpot_s inconsistent",
            ),
            (
                {"content_sha256": "0" * 64},
                "content_sha256 mismatch",
            ),
            (
                {"token_source": "none"},
                "token_source",
            ),
            (
                {"tokenizer_id": None},
                "tokenizer_id",
            ),
            (
                {"prompt_tokens_cached_reported": 99999},
                "cached tokens exceed",
            ),
            (
                {"total_s": float("nan")},
                "NaN or infinity",
            ),
            (
                {"total_s": float("inf")},
                "NaN or infinity",
            ),
        ]

        for updates, expected in cases:
            with self.subTest(updates=updates):
                record = {
                    **self.record,
                    **updates,
                }

                errors = validate_record(
                    "attempt", record
                )

                self.assertTrue(
                    any(expected in e for e in errors),
                    errors,
                )


class TestFaultValidation(unittest.TestCase):

    def setUp(self):
        self.record = {
            "attempt_id": "run/task/r0/worker0/a0",
            "fault_key": "task/r0/worker0/a0",
            "reached_server": None,
            "fault_event_ids": [],
            "fault_rule_ids": [],
            "fault_exposed": None,
        }

    def test_unknown_exposure(self):
        self.assertEqual(
            validate_record("fault", self.record), []
        )

    def test_exposure_requires_evidence(self):
        self.record["fault_exposed"] = True

        self.assertTrue(
            validate_record("fault", self.record)
        )

    def test_confirmed_exposure(self):
        self.record["fault_exposed"] = True
        self.record["fault_event_ids"] = ["event1"]

        self.assertEqual(
            validate_record("fault", self.record), []
        )


class TestGradeValidation(unittest.TestCase):

    def test_valid_grade(self):
        self.assertEqual(
            validate_record("grade", grade_record()), []
        )

    def test_decimal_equality(self):
        record = grade_record()
        record["expected_answer"] = "18.00"

        self.assertEqual(
            validate_record("grade", record), []
        )

    def test_wrong_answer_marked_correct(self):
        record = grade_record()
        record["extracted_answer"] = "15"

        self.assertTrue(
            validate_record("grade", record)
        )

    def test_invalid_unparseable_grade(self):
        record = grade_record()
        record["parse_status"] = "unparseable"

        self.assertTrue(
            validate_record("grade", record)
        )

    def test_invalid_unevaluated_grade(self):
        record = grade_record()
        record["parse_status"] = "not_evaluated"

        self.assertTrue(
            validate_record("grade", record)
        )


class TestWorkflowValidation(unittest.TestCase):

    def test_valid_workflow(self):
        self.assertEqual(
            validate_record(
                "workflow", workflow_record()
            ), []
        )

    def test_inconsistent_duration(self):
        record = workflow_record()
        record["total_s"] = 999.0

        self.assertTrue(
            validate_record("workflow", record)
        )

    def test_completed_with_failure_reason(self):
        record = workflow_record()
        record["failure_reason"] = "inference_failed"

        self.assertTrue(
            validate_record("workflow", record)
        )

    def test_inconsistent_final_answer(self):
        record = workflow_record()
        record["final_answer_step_id"] = None

        self.assertTrue(
            validate_record("workflow", record)
        )


if __name__ == "__main__":
    unittest.main()
