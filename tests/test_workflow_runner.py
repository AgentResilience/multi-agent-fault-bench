"""Exercise the workflow protocol with deterministic, independent telemetry."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, local
import unittest
from unittest.mock import patch

from mafb._record_validation import TIME_TOLERANCE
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

    def test_failed_checker_preserves_worker_output_and_failure(self):
        for replies, candidate_index in [
            ([["Plan"], [ANSWER], [None]], 1),
            ([["Plan"], ["FINAL_ANSWER: 17"], [REJECT], [ANSWER], [None]], 3),
        ]:
            with self.subTest(candidate_index=candidate_index):
                _, workflow, grade = self.execute(replies)
                self.assertEqual((workflow["status"], workflow["failure_reason"]),
                                 ("failed", "inference_failed"))
                self.assertEqual(workflow["final_answer_step_id"], workflow["steps"][candidate_index]["step_id"])
                self.assertTrue(grade["is_correct"])

    def test_step_only_overrun_ends_workflow_and_preserves_candidate(self):
        client = Scripted([[ANSWER]])
        workflow = run_workflow(client, TASK, "run", 0, Single(EDGE), single=True,
                                limits=Limits(step_deadline_s=.5), workflow_deadline_s=5,
                                clock=client.clock)
        self.assertEqual(client.calls[0][2].step_deadline_s, .5)
        self.assertEqual(workflow["status"], "deadline_exceeded")
        self.assertTrue(workflow["deadline_met"])
        self.assertEqual(workflow["final_answer"], ANSWER)
        self.assertTrue(grade_workflow(workflow, REFERENCE)["is_correct"])

    def test_step_overrun_rounding_preserves_elapsed_time(self):
        for margin, status in (
            (TIME_TOLERANCE / 2, "completed"),
            (TIME_TOLERANCE * 2, "deadline_exceeded"),
        ):
            with self.subTest(margin=margin):
                client = Scripted([[ANSWER]])
                workflow = run_workflow(
                    client, TASK, "run", 0, Single(EDGE), single=True,
                    limits=Limits(step_deadline_s=1 - margin), workflow_deadline_s=5,
                    clock=client.clock,
                )
                self.assertEqual(workflow["status"], status)
                self.assertTrue(workflow["deadline_met"])
                self.assertEqual(workflow["total_s"], 1)
                self.assertEqual(workflow["steps"][0]["total_s"], 1)
                self.assertEqual(workflow["final_answer"], ANSWER)

    def test_prompt_time_is_charged_before_dispatch(self):
        from mafb.workflow import Prompts

        for prompt_time, expected in [(1, .5), (1.5, None)]:
            with self.subTest(prompt_time=prompt_time):
                client = Scripted([[ANSWER]])

                def prompt(question):
                    client.now += prompt_time
                    return [{"role": "user", "content": question}]

                workflow = run_workflow(client, TASK, "run", 0, Single(EDGE), single=True,
                                        prompts=Prompts(single=prompt), clock=client.clock,
                                        limits=Limits(step_deadline_s=1.5), workflow_deadline_s=2)
                self.assertEqual([call[2].step_deadline_s for call in client.calls],
                                 [] if expected is None else [expected])
                self.assertEqual(workflow["status"], "deadline_exceeded")

    def test_real_workflow_clock_uses_elapsed_time_with_epoch_anchor(self):
        client = Scripted([])
        with patch("mafb.inference.clock.WALL_ANCHOR", 100), \
             patch("mafb.inference.clock.PERF_ANCHOR", 10), \
             patch("mafb.inference.clock.perf", side_effect=[10, 10, 10.25, 10.5]):
            workflow = run_workflow(client, TASK, "run", 0, Single(EDGE), workflow_deadline_s=0)
        self.assertEqual(client.calls, [])
        self.assertEqual((workflow["t_start"], workflow["t_end"], workflow["total_s"]), (100, 100.5, .5))

    def test_batch_metrics_use_all_submitted_workflows_for_reliability(self):
        scripts = {
            "completed": [["Plan"], [ANSWER], [REJECT], [ANSWER], [REJECT]],
            "salvaged": [["Plan"], [ANSWER], [None]],
            "failed": [[None]],
            "wrong": [["Plan"], ["Wrong"], [ACCEPT]],
        }
        clients = iter(Scripted(replies) for replies in scripts.values())
        thread = local()

        def create():
            thread.client = next(clients)
            return thread.client

        with TemporaryDirectory() as tmp:
            result = run_batch(create, [replace(TASK, task_id=key) for key in scripts],
                               dict.fromkeys(scripts, REFERENCE), tmp, "run", Single(EDGE),
                               workflow_deadline_s=10, clock=lambda: thread.client.clock())
        self.assertEqual(result["completed_accuracy"], .5)
        self.assertEqual(result["salvaged_answer_accuracy"], 1)
        self.assertEqual(result["correct_completion_within_deadline_rate"], .25)

    def test_batch_stops_dispatching_after_error_but_logs_in_flight_result(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            barrier = Barrier(2)
            invoked = []
            thread = local()

            class OneFailure(Scripted):
                def complete(self, messages, ctx, *options):
                    invoked.append(ctx.task_id)
                    barrier.wait(timeout=3)
                    if ctx.task_id == "fails":
                        raise RuntimeError("client failure")
                    return super().complete(messages, ctx, *options)

            def create():
                thread.client = OneFailure([[ANSWER]])
                return thread.client

            keys = ("fails", "in-flight", "undispatched")
            with self.assertRaisesRegex(RuntimeError, "client failure"):
                run_batch(create, [replace(TASK, task_id=key) for key in keys],
                          dict.fromkeys(keys, REFERENCE), root, "run", Single(EDGE),
                          single=True, concurrency=2, clock=lambda: thread.client.clock())
            self.assertCountEqual(invoked, keys[:2])
            for filename in ("workflows.jsonl", "grades.jsonl"):
                self.assertEqual(json.loads((root / filename).read_text())["task_id"], "in-flight")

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
