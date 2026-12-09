"""Exercise persisted workflows against the merged inference client."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from mafb import agents
from mafb.inference import SCHEMA_VERSION, EdgeFirst, Endpoint, Limits, MockInferenceClient, Single, ids
from mafb.tasks import Task
from mafb.validate import validate_run_directory
from mafb.workflow import Prompts, run_batch


EDGE = Endpoint("edge_cpu", "http://edge.invalid", "mock")
CLOUD = Endpoint("cloud", "http://cloud.invalid", "mock")
TASK = Task("addition", "Calculate 12 + 6.")
ANSWER = "Calculation: 12 + 6 = 18\nFINAL_ANSWER: 18\n"
GROUND_TRUTH = "Private reference\n#### 18"


class MockWorkflowIntegration(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def read(self, name):
        return [json.loads(line) for line in (self.root / name).read_text().splitlines()]

    def batch(self, tasks, policy, *, answers, faults=None, **options):
        client = MockInferenceClient(
            answers=answers, faults=faults, start_time=2**30, tokens_per_s=8,
            ttft={"edge_cpu": .0625, "cloud": .0625}, log_path=str(self.root / "attempts.jsonl"),
        )
        try:
            stats = run_batch(
                lambda: client, tasks, {task.task_id: GROUND_TRUTH for task in tasks},
                self.root, "run", policy, **options,
            )
        finally:
            client.close()

        files = ("attempts.jsonl", "workflows.jsonl", "grades.jsonl")
        attempts, workflows, grades = (self.read(name) for name in files)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": "run",
            "started_utc": "2004-01-10T13:37:04Z",
            "ended_utc": "2004-01-10T13:38:04Z",
            "code_commit": "a" * 40,
            "code_dirty": False,
            "config_sha256": ids.sha256_text("mock config"),
            "fault_config_sha256": ids.sha256_text("mock faults"),
            "seed": 0,
            "fault_protocol": "mock-v1",
            "prompt_version": "test-v1",
            "task_set_sha256": ids.sha256_text("mock tasks"),
            "endpoints": {
                attempt["endpoint"]: {
                    "model": attempt["model"],
                    "model_digest": ids.sha256_text("mock"),
                    "backend_version": "test",
                    "hardware_tier": attempt["endpoint"],
                }
                for attempt in attempts
            },
            "expected_workflow_count": len(tasks),
            "record_counts": dict(zip(files, map(len, (attempts, workflows, grades)))),
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        self.assertEqual(validate_run_directory(self.root), [])
        for row in attempts + workflows + grades:
            self.assertEqual(row["schema_version"], SCHEMA_VERSION)
        for workflow in workflows:
            self.assertEqual(workflow["t_end"], client.now(workflow["workflow_id"]))
        return attempts, workflows, grades, stats

    def test_single_agent_with_multiline_answer_and_simulated_prompt_time(self):
        attempts, (workflow,), (grade,), stats = self.batch(
            [TASK], Single(CLOUD), answers={"*": ANSWER},
            single=True, simulated_prompt_s=.25, workflow_deadline_s=4,
        )
        self.assertEqual(attempts[0]["t_start"] - workflow["t_start"], .25)
        self.assertEqual(attempts[0]["step_deadline_s"], 3.75)
        self.assertEqual(workflow["final_answer"], ANSWER)
        self.assertTrue(grade["is_correct"])
        self.assertEqual(stats["correct_completion_within_deadline_rate"], 1)

    def test_concurrent_five_step_workflows_with_correction_and_fallback(self):
        both_planning = Barrier(2)
        other_task = Task("second", "Add 12 to 6.")

        def planner(question):
            both_planning.wait(timeout=5)
            return agents.planner_messages(question)

        attempts, workflows, grades, _ = self.batch(
            [TASK, other_task], EdgeFirst(EDGE, CLOUD), concurrency=2,
            prompts=Prompts(planner=planner), simulated_prompt_s=.125, workflow_deadline_s=10,
            answers={
                "*/planner0/*": "Plan: add the two numbers.",
                "*/worker0/*": "Calculation: 12 + 6 = 17\nFINAL_ANSWER: 17",
                "*/checker0/*": "Recheck addition.\nVERDICT: REJECT",
                "*/worker1/*": ANSWER,
                "*/checker1/*": "The arithmetic is correct.\nVERDICT: ACCEPT",
            },
            faults={"*/addition/*/worker1/a0": "conn_reset"},
        )
        self.assertEqual(len(attempts), 11)
        self.assertEqual([w["t_start"] for w in workflows], [2**30, 2**30])
        self.assertTrue(all(g["is_correct"] for g in grades))
        for workflow in workflows:
            self.assertEqual((workflow["status"], workflow["checker_verdict"]), ("completed", "accept"))
            steps = workflow["steps"]
            self.assertEqual([step["role"] for step in steps],
                             ["planner", "worker", "checker", "worker", "checker"])
            self.assertEqual(steps[3]["semantic_retry_of"], steps[1]["step_id"])
            self.assertEqual(workflow["final_answer_step_id"], steps[3]["step_id"])
            for previous, current in zip(steps, steps[1:]):
                self.assertEqual(previous["t_end"], current["t_start"])
            retry = [a for a in attempts if a["step_id"] == steps[3]["step_id"]]
            expected = ["edge_cpu", "cloud"] if workflow["task_id"] == TASK.task_id else ["edge_cpu"]
            self.assertEqual([a["endpoint"] for a in retry], expected)
            self.assertTrue(all(a["semantic_retry_of"] == steps[1]["step_id"] for a in retry))

    def test_zero_budget_produces_failure_without_building_prompt(self):
        def unexpected_prompt(_):
            self.fail("zero budget must skip prompt construction")

        attempts, (workflow,), (grade,), stats = self.batch(
            [TASK], Single(EDGE), answers={"*": ANSWER}, single=True,
            prompts=Prompts(single=unexpected_prompt), workflow_deadline_s=0,
        )
        self.assertEqual(attempts, [])
        self.assertEqual(workflow["steps"][0]["step_deadline_s"], 0)
        self.assertEqual(workflow["status"], "deadline_exceeded")
        self.assertEqual(grade["parse_status"], "not_evaluated")
        self.assertEqual(stats["correct_completion_within_deadline_rate"], 0)

    def test_prompt_can_exhaust_positive_budget_before_dispatch(self):
        attempts, (workflow,), _, _ = self.batch(
            [TASK], Single(EDGE), answers={"*": ANSWER}, single=True,
            workflow_deadline_s=2, limits=Limits(step_deadline_s=.25), simulated_prompt_s=.25,
        )
        self.assertEqual(attempts, [])
        self.assertEqual(workflow["status"], "deadline_exceeded")
        self.assertEqual(workflow["steps"][0]["total_s"], .25)
        self.assertTrue(workflow["deadline_met"])

    def test_midstream_budget_exhaustion_keeps_prefix_without_fallback(self):
        attempts, (workflow,), (grade,), _ = self.batch(
            [TASK], EdgeFirst(EDGE, CLOUD), answers={"*": ANSWER}, single=True,
            workflow_deadline_s=.125,
        )
        self.assertEqual(len(attempts), 1)
        self.assertEqual((attempts[0]["error_kind"], attempts[0]["content"]),
                         ("step_deadline", "Calculation:"))
        self.assertEqual(workflow["status"], "deadline_exceeded")
        self.assertIsNone(workflow["final_answer"])
        self.assertEqual(grade["parse_status"], "not_evaluated")
