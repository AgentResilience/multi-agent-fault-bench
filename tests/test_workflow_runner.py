"""Exercise the workflow protocol with deterministic, independent telemetry."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, local
import unittest

from mafb.inference import AttemptRecord, EdgeFirst, Endpoint, Limits, Single, StepResult, ids
from mafb.tasks import Task, load_answers, load_tasks
from mafb.validate import validate_run_directory, validate_run_records
from mafb.workflow import Generation, grade_workflow, run_batch, run_workflow
from test_workflow_integration import ACCEPT, ANSWER, REJECT, fixture

EDGE = Endpoint("edge_cpu", "http://edge.invalid", "scripted")
CLOUD = Endpoint("cloud", "http://cloud.invalid", "scripted")
TASK = Task("task", "Calculate 12 + 6.")
REFERENCE = "Unused reference explanation\n#### 18"


class Scripted:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.now = 100.0
        self.calls = []
        self.attempts = []

    def clock(self):
        return self.now

    def complete(self, messages, ctx, policy, limits, max_tokens, temperature):
        self.calls.append((messages, ctx, limits, max_tokens, temperature))
        outputs = next(self.replies)
        records = fixture([("single", outputs)])[0]
        attempts = []
        for record in records:
            aid = ids.attempt_id(ctx.step_id, record["attempt_index"])
            shift = self.now - record["t_start"]
            for key in ("t_start", "t_end", "t_first_token", "t_last_token"):
                if record[key] is not None:
                    record[key] += shift
            policy_name = "edge_first" if isinstance(policy, EdgeFirst) else "single"
            endpoint = record["endpoint"] if isinstance(policy, EdgeFirst) else policy.endpoint.name
            record.update(run_id=ctx.run_id, task_id=ctx.task_id, workflow_id=ctx.workflow_id,
                          step_id=ctx.step_id, role=ctx.role, semantic_retry_of=ctx.semantic_retry_of,
                          attempt_id=aid, fault_key=ids.fault_key(aid, ctx.run_id),
                          policy=policy_name, endpoint=endpoint, prompt_sha256=ids.prompt_sha256(messages),
                          step_deadline_s=limits.step_deadline_s, max_tokens=max_tokens, temperature=temperature)
            self.now = record["t_end"]
            attempts.append(AttemptRecord(**record))
        self.attempts.extend(attempts)
        last = attempts[-1]
        if last.status == "ok":
            return StepResult("ok", last.content, last.endpoint, attempts=attempts)
        return StepResult("failed", None, None, "all_attempts_failed", attempts)


class TestWorkflowRunner(unittest.TestCase):
    def execute(self, replies, policy=Single(EDGE), **options):
        client = Scripted(replies)
        workflow = run_workflow(client, TASK, "run", 0, policy, clock=client.clock, **options)
        grade = grade_workflow(workflow, REFERENCE)
        self.assertEqual(validate_run_records(
            (attempt.to_dict() for attempt in client.attempts), [workflow], [grade],
        ), [])
        for messages, *_ in client.calls:
            self.assertNotIn(REFERENCE, json.dumps(messages))
            self.assertNotIn("Unused reference explanation", json.dumps(messages))
        return client, workflow, grade

    def test_correction_uses_feedback_and_latest_candidate(self):
        client, workflow, grade = self.execute(
            [["Plan"], ["Wrong\nFINAL_ANSWER: 17"], [REJECT], [ANSWER], [ACCEPT]],
            generation={"worker": Generation(96, 0.2)},
        )
        self.assertEqual([ctx.role for _, ctx, *_ in client.calls],
                         ["planner", "worker", "checker", "worker", "checker"])
        retry_messages, ctx, _, max_tokens, temperature = client.calls[3]
        self.assertIn(REJECT, retry_messages[1]["content"])
        self.assertEqual(ctx.semantic_retry_of, workflow["steps"][1]["step_id"])
        self.assertEqual((max_tokens, temperature), (96, 0.2))
        self.assertEqual(workflow["final_answer_step_id"], ctx.step_id)
        self.assertTrue(grade["is_correct"])

    def test_checker_and_grade_are_independent(self):
        for verdict, status in [("Invalid", "failed"), (REJECT, "completed")]:
            with self.subTest(verdict=verdict):
                replies = [["Plan"], [ANSWER], [verdict]]
                if verdict == REJECT:
                    replies.extend([[ANSWER], [REJECT]])
                client, workflow, grade = self.execute(replies)
                self.assertEqual(len(client.calls), len(replies))
                self.assertEqual(workflow["status"], status)
                self.assertTrue(grade["is_correct"])

    def test_failed_correction_preserves_previous_candidate(self):
        _, workflow, grade = self.execute([["Plan"], [ANSWER], [REJECT], [None]])
        self.assertEqual(workflow["status"], "failed")
        self.assertIsNone(workflow["checker_verdict"])
        self.assertEqual(workflow["final_answer_step_id"], workflow["steps"][1]["step_id"])
        self.assertTrue(grade["is_correct"])

    def test_client_owns_fallback(self):
        policy = EdgeFirst(EDGE, CLOUD)
        client, workflow, grade = self.execute([[None, ANSWER]], policy=policy, single=True)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(workflow["steps"][0]["served_by"], "cloud")
        self.assertTrue(grade["is_correct"])
        client, workflow, grade = self.execute([[None, None]], policy=policy, single=True)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(workflow["failure_reason"], "inference_failed")
        self.assertIsNone(grade["is_correct"])

    def test_deadlines_stop_dispatch_and_keep_overrun(self):
        client, workflow, _ = self.execute([], workflow_deadline_s=0)
        self.assertEqual(client.calls, [])
        self.assertEqual(workflow["steps"][0]["attempt_ids"], [])
        self.assertEqual(workflow["status"], "deadline_exceeded")

        client, workflow, grade = self.execute(
            [["Plan"], [ANSWER]], workflow_deadline_s=1.5, limits=Limits(step_deadline_s=2),
        )
        self.assertEqual([call[2].step_deadline_s for call in client.calls], [1.5, .5])
        self.assertEqual(workflow["total_s"], 2)
        self.assertFalse(workflow["deadline_met"])
        self.assertEqual(workflow["status"], "deadline_exceeded")
        self.assertTrue(grade["is_correct"])

    def test_truncation_preserves_finish_reason(self):
        _, workflow, grade = self.execute([[("partial calculation",)]], single=True)
        self.assertEqual(workflow["steps"][0]["finish_reason"], "length")
        self.assertEqual(grade["parse_status"], "unparseable")

    def test_append_only_batch_persists_concurrent_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            barrier = Barrier(2)

            class Synchronized(Scripted):
                def complete(self, *args):
                    barrier.wait(timeout=3)
                    return super().complete(*args)

            clients = []
            thread = local()

            def create():
                client = Synchronized([[ANSWER]])
                clients.append(client)
                thread.client = client
                return client

            tasks = [TASK, replace(TASK, task_id="second")]
            answers = {task.task_id: REFERENCE for task in tasks}
            run_batch(create, tasks, answers, root, "run", Single(EDGE),
                      single=True, concurrency=2, clock=lambda: thread.client.clock())
            attempts = [attempt.to_dict() for client in clients for attempt in client.attempts]
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0]["t_start"], attempts[1]["t_start"])
            (root / "attempts.jsonl").write_text(
                "".join(json.dumps(attempt) + "\n" for attempt in attempts)
            )
            self.assertEqual(validate_run_directory(root, records_only=True), [])

    def test_batch_records_validate_and_refuse_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = Scripted([[ANSWER]])
            args = (lambda: client, [TASK], {TASK.task_id: REFERENCE}, root, "run", Single(EDGE))
            run_batch(*args, single=True, clock=client.clock)
            (root / "attempts.jsonl").write_text(json.dumps(client.attempts[0].to_dict()) + "\n")
            self.assertEqual(validate_run_directory(root, records_only=True), [])
            with self.assertRaises(FileExistsError):
                run_batch(*args, single=True, clock=client.clock)

    def test_task_and_answer_loading_keeps_inputs_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions, answers = root / "questions", root / "answers"
            questions.write_text('{"task_id":"task","question":"Calculate 12 + 6."}\n')
            answers.write_text(json.dumps(dict(task_id="task", answer=REFERENCE)) + "\n")
            self.assertEqual(load_tasks(questions), [TASK])
            self.assertEqual(load_answers(answers), {"task": REFERENCE})
