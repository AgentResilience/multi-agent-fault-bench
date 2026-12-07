"""Structural tests for workflow and grade records."""

import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

from mafb.inference import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]


def load_validator(filename):
    schema = json.loads(
        (ROOT / "schemas" / filename).read_text()
    )
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


WORKFLOW = load_validator("workflow.schema.json")
GRADE = load_validator("grade.schema.json")


def workflow_record():
    wid = "pilot1/gsm8k-0007/r0"
    sid = f"{wid}/single0"

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": "pilot1",
        "workflow_id": wid,
        "task_id": "gsm8k-0007",
        "repetition": 0,
        "strategy": "edge_only",

        "t_start": 100.0,
        "t_end": 101.0,
        "total_s": 1.0,
        "workflow_deadline_s": 10.0,
        "deadline_met": True,

        "status": "completed",
        "failure_reason": None,

        "steps": [{
            "step_id": sid,
            "role": "single",
            "semantic_retry_of": None,
            "t_start": 100.0,
            "t_end": 101.0,
            "total_s": 1.0,
            "step_deadline_s": 10.0,
            "status": "ok",
            "failure_reason": None,
            "attempt_ids": [f"{sid}/a0"],
            "served_by": "edge_cpu",
            "finish_reason": "stop",
        }],

        "semantic_retry_count": 0,
        "checker_verdict": None,
        "final_answer": "FINAL_ANSWER: 18",
        "final_answer_step_id": sid,
    }


def grade_record():
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": "pilot1",
        "workflow_id": "pilot1/gsm8k-0007/r0",
        "task_id": "gsm8k-0007",
        "expected_answer": "18",
        "extracted_answer": "18",
        "parse_status": "ok",
        "is_correct": True,
        "evaluator_version": "0.1.0",
    }


class TestWorkflowSchema(unittest.TestCase):

    def test_valid_workflow(self):
        WORKFLOW.validate(workflow_record())

    def test_invalid_strategy(self):
        record = workflow_record()
        record["strategy"] = "random"
        self.assertFalse(WORKFLOW.is_valid(record))

    def test_semantic_retry_limit(self):
        record = workflow_record()
        record["semantic_retry_count"] = 2
        self.assertFalse(WORKFLOW.is_valid(record))

    def test_step_limit(self):
        record = workflow_record()
        record["steps"] *= 6
        self.assertFalse(WORKFLOW.is_valid(record))

    def test_attempt_limit(self):
        record = workflow_record()
        step = record["steps"][0]
        step["attempt_ids"] = [
            f"{step['step_id']}/a{i}"
            for i in range(3)
        ]
        self.assertFalse(WORKFLOW.is_valid(record))

    def test_deadline_before_attempt(self):
        record = workflow_record()

        record.update(
            status="deadline_exceeded",
            failure_reason="deadline_exhausted",
            deadline_met=False,
            final_answer=None,
            final_answer_step_id=None,
        )

        record["steps"][0].update(
            status="failed",
            failure_reason="deadline_exhausted",
            attempt_ids=[],
            served_by=None,
            finish_reason=None,
        )

        WORKFLOW.validate(record)

    def test_invalid_checker_verdict(self):
        record = workflow_record()
        record["checker_verdict"] = "maybe"
        self.assertFalse(WORKFLOW.is_valid(record))


class TestGradeSchema(unittest.TestCase):

    def test_correct_grade(self):
        GRADE.validate(grade_record())

    def test_incorrect_grade(self):
        record = grade_record()
        record["extracted_answer"] = "15"
        record["is_correct"] = False
        GRADE.validate(record)

    def test_unparseable_grade(self):
        record = grade_record()
        record.update(
            extracted_answer=None,
            parse_status="unparseable",
            is_correct=False,
        )
        GRADE.validate(record)

    def test_not_evaluated_grade(self):
        record = grade_record()
        record.update(
            extracted_answer=None,
            parse_status="not_evaluated",
            is_correct=None,
        )
        GRADE.validate(record)

    def test_decimal_precision(self):
        record = grade_record()
        record.update(
            expected_answer="0.00000001",
            extracted_answer="0.00000001",
        )
        GRADE.validate(record)

    def test_invalid_numeric_format(self):
        record = grade_record()
        record["expected_answer"] = "18 apples"
        self.assertFalse(GRADE.is_valid(record))

    def test_missing_correctness(self):
        record = grade_record()
        del record["is_correct"]
        self.assertFalse(GRADE.is_valid(record))


if __name__ == "__main__":
    unittest.main()
