"""Run fixtures with explicit telemetry and no inference-client dependency."""

import unittest
from dataclasses import asdict

from mafb.inference import SCHEMA_VERSION, AttemptRecord, ids
from mafb.validate import validate_run_records
from test_workflow_schemas import grade_record, workflow_record

ANSWER = "Calculation\nFINAL_ANSWER: 18"
REJECT = "Check the arithmetic\nVERDICT: REJECT"
ACCEPT = "VERDICT: ACCEPT"


def fixture(path, *, task="gsm8k-0007", repetition=0, status="completed", reason=None, budget=30):
    workflow = workflow_record()
    wid = ids.workflow_id(workflow["run_id"], task, repetition)
    workflow.update(task_id=task, workflow_id=wid, repetition=repetition, steps=[], status=status,
                    failure_reason=reason, workflow_deadline_s=budget,
                    final_answer=None, final_answer_step_id=None)
    workflow["strategy"] = "edge_first" if any(len(outputs) > 1 for _, outputs in path) else "edge_only"
    attempts = []
    counts = {}
    now = workflow["t_start"]
    for role, outputs in path:
        k = counts.get(role, 0)
        counts[role] = k + 1
        sid = ids.step_id(wid, role, k)
        retry = ids.step_id(wid, "worker") if role == "worker" and k else None
        if retry:
            workflow.update(semantic_retry_count=1, checker_verdict=None)
        step = dict(step_id=sid, role=role, semantic_retry_of=retry,
                    t_start=now, step_deadline_s=None, attempt_ids=[])
        last = None
        for index, output in enumerate(outputs):
            truncated = isinstance(output, tuple)
            content = output[0] if truncated else output or ""
            success = output is not None
            aid = ids.attempt_id(sid, index)
            last = AttemptRecord(
                schema_version=SCHEMA_VERSION, run_id=workflow["run_id"], workflow_id=wid,
                task_id=task, step_id=sid, role=role, semantic_retry_of=retry,
                attempt_index=index, attempt_id=aid, fault_key=ids.fault_key(aid, workflow["run_id"]),
                policy="edge_first" if workflow["strategy"] == "edge_first" else "single",
                endpoint="cloud" if index else "edge_cpu", model="fixture",
                retry_reason="endpoint_fallback" if index else "none",
                ttft_deadline_s=None, stream_idle_s=None, read_timeout_s=5,
                connect_timeout_s=1, step_deadline_s=None, max_tokens=64,
                temperature=0, prompt_sha256=ids.sha256_text(role),
                t_start=now, t_end=now + 1, total_s=1,
                t_first_token=now + .5 if success else None,
                t_last_token=now + .5 if success else None,
                ttft_s=.5 if success else None, n_chunks=int(success),
                status="ok" if success else "transport_error",
                error_kind=None if success else "conn_reset",
                content=content, content_complete=success, content_sha256=ids.sha256_text(content),
                finish_reason=("length" if truncated else "stop") if success else None,
            )
            attempts.append(asdict(last))
            step["attempt_ids"].append(aid)
            now += 1
        ok = last is not None and last.status == "ok"
        step.update(t_end=now, total_s=now - step["t_start"], status="ok" if ok else "failed",
                    failure_reason=None if ok else "all_attempts_failed" if outputs else "deadline_exhausted",
                    served_by=last.endpoint if ok else None, finish_reason=last.finish_reason if ok else None)
        workflow["steps"].append(step)
        if ok and role in ("worker", "single"):
            workflow.update(final_answer=last.content, final_answer_step_id=sid)
        if ok and role == "checker":
            workflow["checker_verdict"] = {ACCEPT: "accept", REJECT: "reject"}.get(last.content, "invalid")
    workflow.update(t_end=now, total_s=now - workflow["t_start"],
                    deadline_met=now - workflow["t_start"] <= budget)
    grade = grade_record()
    grade.update(task_id=task, workflow_id=wid)
    if workflow["final_answer"] is None:
        grade.update(parse_status="not_evaluated", is_correct=None, extracted_answer=None)
    elif workflow["final_answer"] != ANSWER:
        grade.update(parse_status="unparseable", is_correct=False, extracted_answer=None)
    return attempts, [workflow], [grade]


class WorkflowIntegration(unittest.TestCase):
    def test_valid_runs(self):
        first = [("planner", ["Plan"]), ("worker", [ANSWER])]
        corrected = first + [("checker", [REJECT]), ("worker", [ANSWER])]
        for name, path, options in [
            ("single", [("single", [ANSWER])], {}),
            ("three roles", first + [("checker", [ACCEPT])], {}),
            ("corrected", corrected + [("checker", [ACCEPT])], {}),
            ("double rejection", corrected + [("checker", [REJECT])], {}),
            ("fallback", [("single", [None, ANSWER])], {}),
            ("both endpoints fail", [("single", [None, None])],
             dict(status="failed", reason="inference_failed")),
            ("before attempt", [("single", [])],
             dict(status="deadline_exceeded", reason="deadline_exhausted", budget=0)),
            ("during run", first,
             dict(status="deadline_exceeded", reason="deadline_exhausted", budget=1)),
            ("invalid verdict", first + [("checker", ["ACCEPT"])],
             dict(status="failed", reason="invalid_verdict")),
            ("truncated", [("single", [("Calculation only",)])], {}),
            ("observed overrun", [("single", [ANSWER])],
             dict(status="deadline_exceeded", reason="deadline_exhausted", budget=.5)),
        ]:
            with self.subTest(name=name):
                self.assertEqual(validate_run_records(*fixture(path, **options)), [])

    def test_overlapping_workflows(self):
        first = fixture([("single", [ANSWER])])
        second = fixture([("single", [ANSWER])], task="gsm8k-0008")
        self.assertEqual(validate_run_records(*(a + b for a, b in zip(first, second))), [])

    def test_deadline_classification_requires_timing_evidence(self):
        attempts, workflows, grades = fixture([("single", [])],
                                                status="deadline_exceeded", reason="deadline_exhausted")
        self.assertIn("no evidence of deadline exhaustion",
                      "\n".join(validate_run_records(attempts, workflows, grades)))
        self.assertIn("overrun must be classified",
                      "\n".join(validate_run_records(*fixture([("single", [ANSWER])], budget=.5))))

    def test_edge_first_cannot_silently_skip_fallback_or_continue_after_deadline(self):
        attempts, workflows, grades = fixture([("single", [None])], status="failed", reason="inference_failed")
        workflows[0]["strategy"] = attempts[0]["policy"] = "edge_first"
        self.assertIn("missing cloud fallback", "\n".join(validate_run_records(attempts, workflows, grades)))

        attempts, workflows, grades = fixture([("single", [None, ANSWER])])
        attempts[0].update(status="aborted", error_kind="step_deadline",
                           cancelled_by_client=True, step_deadline_s=1)
        self.assertIn("fallback after step deadline", "\n".join(validate_run_records(attempts, workflows, grades)))

    def test_repetitions_require_consistent_ground_truth(self):
        attempts, workflows, grades = fixture([("single", [ANSWER])])
        other_attempts, other_workflows, other_grades = fixture([("single", [ANSWER])], repetition=1)
        other_grades[0].update(expected_answer="19", is_correct=False)
        errors = validate_run_records(attempts + other_attempts, workflows + other_workflows, grades + other_grades)
        self.assertIn("inconsistent expected answer", "\n".join(errors))

    def test_integral_json_numbers_preserve_identity(self):
        attempts, workflows, grades = fixture([("single", [ANSWER])])
        attempts[0]["attempt_index"] = workflows[0]["repetition"] = 0.0
        self.assertEqual(validate_run_records(attempts, workflows, grades), [])

    def test_step_only_overrun_can_retain_successful_attempt(self):
        attempts, workflows, grades = fixture([("single", [ANSWER])],
                                                status="deadline_exceeded", reason="deadline_exhausted")
        workflows[0]["steps"][0]["step_deadline_s"] = .5
        attempts[0]["step_deadline_s"] = .5
        self.assertEqual(validate_run_records(attempts, workflows, grades), [])

    def test_dispatch_budget_cannot_exceed_step_budget(self):
        attempts, workflows, grades = fixture([("single", [ANSWER])])
        step = workflows[0]["steps"][0]
        step["step_deadline_s"] = 2
        attempts[0]["step_deadline_s"] = 2.25
        self.assertIn("dispatched deadline exceeds step budget",
                      "\n".join(validate_run_records(attempts, workflows, grades)))
        attempts[0]["step_deadline_s"] = 1.75
        self.assertEqual(validate_run_records(attempts, workflows, grades), [])

    def test_deadline_met_uses_recorded_duration_without_rounding_up_budget(self):
        attempts, workflows, grades = fixture([("single", [ANSWER])], budget=.9999995)
        workflows[0]["deadline_met"] = True
        self.assertIn("deadline_met disagrees", "\n".join(validate_run_records(attempts, workflows, grades)))

    def test_corrupt_runs(self):
        path = [("planner", ["Plan"]), ("worker", [ANSWER]), ("checker", [REJECT]),
                ("worker", [ANSWER]), ("checker", [ACCEPT])]
        for change, expected in [
            (lambda a, w, g: a[0].update(prompt_tokens_reported=10), "token_source"),
            (lambda a, w, g: a[0].update(endpoint="cloud"), "endpoint disagrees"),
            (lambda a, w, g: w.update(final_answer_step_id=w["steps"][1]["step_id"]), "latest successful"),
            (lambda a, w, g: g.update(extracted_answer="17", is_correct=False), "grade disagrees"),
            (lambda a, w, g: w.update(checker_verdict="reject"), "checker verdict disagrees"),
            (lambda a, w, g: w.update(deadline_met=False), "deadline_met disagrees"),
        ]:
            with self.subTest(expected=expected):
                attempts, workflows, grades = fixture(path)
                change(attempts, workflows[0], grades[0])
                self.assertIn(expected, "\n".join(validate_run_records(attempts, workflows, grades)))
