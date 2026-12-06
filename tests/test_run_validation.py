"""Cross-record validation of complete experimental runs."""

import unittest
from copy import deepcopy

from mafb.validate import validate_run_records
from mafb._record_validation import TIME_TOLERANCE

from test_record_schemas import make_attempts
from test_workflow_schemas import (
    workflow_record,
    grade_record,
)


def make_run(fallback=False):
    attempts = make_attempts(
        "conn_reset" if fallback else None
    )

    workflow = workflow_record()
    grade = grade_record()
    step = workflow["steps"][0]

    wid = workflow["workflow_id"]
    sid = step["step_id"]

    for index, attempt in enumerate(attempts):
        attempt.update(
            run_id=workflow["run_id"],
            workflow_id=wid,
            task_id=workflow["task_id"],
            step_id=sid,
            role="single",
            semantic_retry_of=None,
            attempt_id=f"{sid}/a{index}",
            fault_key=f"gsm8k-0007/r0/single0/a{index}",
        )

    first = attempts[0]
    last = attempts[-1]

    duration = last["t_end"] - first["t_start"]

    workflow.update(
        strategy=(
            "edge_first" if fallback else "edge_only"
        ),
        t_start=first["t_start"],
        t_end=last["t_end"],
        total_s=duration,
        final_answer=last["content"],
    )

    step.update(
        t_start=first["t_start"],
        t_end=last["t_end"],
        total_s=duration,
        attempt_ids=[
            a["attempt_id"] for a in attempts
        ],
        served_by=last["endpoint"],
        finish_reason=last["finish_reason"],
    )

    faults = [
        {
            "attempt_id": a["attempt_id"],
            "fault_key": a["fault_key"],
            "reached_server": None,
            "fault_event_ids": [],
            "fault_rule_ids": [],
            "fault_exposed": None,
        }
        for a in attempts
    ]

    return attempts, [workflow], [grade], faults


class TestRunValidation(unittest.TestCase):

    def setUp(self):
        self.attempts, self.workflows, self.grades, self.faults = (
            make_run()
        )

    def errors(self):
        return validate_run_records(
            self.attempts,
            self.workflows,
            self.grades,
            self.faults,
        )

    def assert_error(self, message):
        errors = self.errors()

        self.assertTrue(
            any(message in e for e in errors),
            errors,
        )

    def test_valid_complete_run(self):
        self.assertEqual(self.errors(), [])

    def test_deadline_rounding_and_measured_overrun(self):
        workflow = self.workflows[0]
        step = workflow["steps"][0]
        duration = workflow["total_s"]
        for budget in (duration, duration - TIME_TOLERANCE / 2):
            with self.subTest(budget=budget):
                step["step_deadline_s"] = budget
                self.assertEqual(self.errors(), [])
        step["step_deadline_s"] = duration - TIME_TOLERANCE * 2
        self.assert_error("overrun must be classified")
        workflow.update(status="deadline_exceeded", failure_reason="deadline_exhausted")
        self.assertEqual(self.errors(), [])
        self.assertEqual(step["total_s"], duration)

    def test_dispatched_budget_rounding(self):
        step = self.workflows[0]["steps"][0]
        step["step_deadline_s"] = step["total_s"]
        self.attempts[0]["step_deadline_s"] = step["step_deadline_s"] + TIME_TOLERANCE / 2
        self.assertEqual(self.errors(), [])
        self.attempts[0]["step_deadline_s"] = step["step_deadline_s"] + TIME_TOLERANCE * 2
        self.assert_error("dispatched deadline exceeds step budget")

    def test_reached_server_false_requires_no_model_response(self):
        self.faults[0]["reached_server"] = False
        self.assert_error("reached_server=false")

        attempts, workflows, grades, faults = make_run(True)
        faults[0]["reached_server"] = False
        self.assertEqual(validate_run_records(attempts, workflows, grades, faults), [])
        first = attempts[0]
        first.update(t_headers=first["t_end"], http_status=200)
        self.assertEqual(validate_run_records(attempts, workflows, grades, faults), [])
        first.update(prompt_tokens_reported=0, token_source="both")
        self.assertIn("reached_server=false", "\n".join(
            validate_run_records(attempts, workflows, grades, faults)
        ))

    def test_valid_fallback_run(self):
        self.assertEqual(
            validate_run_records(*make_run(True)),
            [],
        )

    def test_fault_analysis_pending(self):
        self.assertEqual(
            validate_run_records(
                self.attempts,
                self.workflows,
                self.grades,
            ),
            [],
        )

    def test_duplicate_attempt(self):
        self.attempts.append(
            deepcopy(self.attempts[0])
        )

        self.assert_error("duplicate attempt_id")

    def test_duplicate_grade(self):
        self.grades.append(
            deepcopy(self.grades[0])
        )

        self.assert_error("duplicate grade")

    def test_duplicate_workflow(self):
        self.workflows.append(
            deepcopy(self.workflows[0])
        )

        self.assert_error("duplicate workflow_id")

    def test_missing_attempt(self):
        self.attempts.clear()

        self.assert_error("missing attempt")

    def test_orphan_attempt(self):
        self.workflows.clear()

        self.assert_error("orphan attempt")

    def test_missing_grade(self):
        self.grades.clear()

        self.assert_error("missing grade")

    def test_orphan_grade(self):
        self.workflows.clear()

        self.assert_error("orphan grade")

    def test_grade_task_mismatch(self):
        self.grades[0]["task_id"] = "other-task"

        self.assert_error("grade task_id mismatch")

    def test_missing_fault_record(self):
        self.faults.clear()

        self.assert_error("missing fault record")

    def test_duplicate_fault_record(self):
        self.faults.append(
            deepcopy(self.faults[0])
        )

        self.assert_error("duplicate fault attempt_id")

    def test_orphan_fault_record(self):
        self.faults[0]["attempt_id"] = "unknown"

        self.assert_error("orphan fault record")

    def test_fault_key_mismatch(self):
        self.faults[0]["fault_key"] = "incorrect"

        self.assert_error("fault_key mismatch")

    def test_final_answer_mismatch(self):
        self.workflows[0]["final_answer"] = (
            "FINAL_ANSWER: 999"
        )

        self.assert_error("final answer content mismatch")

    def test_wrong_serving_endpoint(self):
        self.workflows[0]["steps"][0]["served_by"] = (
            "incorrect-endpoint"
        )

        self.assert_error("served_by mismatch")

    def test_attempt_outside_step(self):
        self.workflows[0]["steps"][0]["t_start"] += 0.01
        self.workflows[0]["steps"][0]["total_s"] = (
            self.workflows[0]["steps"][0]["t_end"]
            - self.workflows[0]["steps"][0]["t_start"]
        )

        self.assert_error("starts outside step")

    def test_attempt_task_mismatch(self):
        self.attempts[0]["task_id"] = "different-task"

        self.assert_error("invalid attempt workflow identity")

    def test_fallback_after_success(self):
        self.attempts, self.workflows, self.grades, self.faults = (
            make_run(True)
        )

        first, second = self.attempts
        successful = deepcopy(second)

        # Keep the first attempt's identity and position,
        # but make it a successful attempt.
        for key in (
            "attempt_id", "attempt_index",
            "fault_key", "retry_reason",
        ):
            successful[key] = first[key]

        self.attempts[0] = successful

        self.assert_error(
            "fallback after successful attempt"
        )

    def test_invalid_workflow_sequence(self):
        step = self.workflows[0]["steps"][0]
        step["role"] = "checker"

        self.assert_error("invalid workflow step sequence")


if __name__ == "__main__":
    unittest.main()
