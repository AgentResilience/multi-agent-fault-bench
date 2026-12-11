"""Bounded workflow execution on the shared synchronous inference protocol."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
import json
import math
from pathlib import Path
from typing import Callable

from . import agents
from ._output import parse_verdict
from ._record_validation import TIME_TOLERANCE
from .evaluator import EVALUATOR_VERSION, evaluate, extract_ground_truth
from .inference import clock as inference_clock
from .inference import (
    SCHEMA_VERSION, EdgeFirst, Endpoint, InferenceClient, Limits, MockInferenceClient,
    Single, StepContext, ids,
)
from .tasks import Task


@dataclass(frozen=True)
class Generation:
    max_tokens: int = 256
    temperature: float = 0.0

    def __post_init__(self):
        if (isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int)
                or self.max_tokens < 1 or not math.isfinite(self.temperature) or self.temperature < 0):
            raise ValueError("Invalid generation settings")


@dataclass(frozen=True)
class Prompts:
    planner: Callable = agents.planner_messages
    worker: Callable = agents.worker_messages
    checker: Callable = agents.checker_messages
    single: Callable = agents.single_messages


def _strategy(policy):
    edge_names = {"edge_cpu", "edge_gpu"}
    if isinstance(policy, EdgeFirst):
        if (isinstance(policy.edge, Endpoint) and isinstance(policy.cloud, Endpoint)
                and policy.edge.name in edge_names and policy.cloud.name == "cloud"):
            return "edge_first"
    elif isinstance(policy, Single) and isinstance(policy.endpoint, Endpoint):
        if policy.endpoint.name in edge_names:
            return "edge_only"
        if policy.endpoint.name == "cloud":
            return "cloud_only"
    raise ValueError("Policy endpoints do not match the workflow routing contract")


def run_workflow(
    client: InferenceClient, task: Task, run_id, repetition, policy, *,
    single=False, limits=Limits(), workflow_deadline_s=None,
    prompts=Prompts(), generation=None, clock=None, simulated_prompt_s=0.0,
):
    """Return one finalized workflow record. The client owns attempt logging."""
    if not isinstance(limits, Limits):
        raise TypeError("limits must be a Limits instance")
    for option, value in (("workflow_deadline_s", workflow_deadline_s),
                          ("simulated_prompt_s", simulated_prompt_s)):
        if value is None and option == "workflow_deadline_s":
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{option} must be finite and nonnegative")
    strategy = _strategy(policy)
    workflow_id = ids.workflow_id(run_id, task.task_id, repetition)
    mock_clock = clock is None and isinstance(client, MockInferenceClient)
    if simulated_prompt_s and not mock_clock:
        raise ValueError("simulated_prompt_s requires the default mock clock")
    if mock_clock:
        clock = partial(client.now, workflow_id)
    if clock is None:
        clock = inference_clock.perf
        clock_start = clock()
        start = inference_clock.to_epoch(clock_start)
    else:
        clock_start = start = clock()
    steps = []
    status, failure = "completed", None
    candidate = candidate_step = verdict = None
    semantic_retries = 0

    def execute(role, index, build_messages, retry_of=None):
        nonlocal status, failure
        sid = ids.step_id(workflow_id, role, index)
        step_start = clock()
        budget = limits.step_deadline_s
        if workflow_deadline_s is not None:
            remaining = max(0, workflow_deadline_s - (step_start - clock_start))
            budget = remaining if budget is None else min(remaining, budget)
        result = None
        if budget != 0:
            messages = build_messages()
            if simulated_prompt_s:
                client.advance(workflow_id, simulated_prompt_s)
            ctx = StepContext(run_id, workflow_id, task.task_id, sid, role, retry_of)
            settings = generation.get(role, Generation()) if generation else Generation()
            elapsed = clock() - step_start
            effective = None if budget is None else max(0, budget - elapsed)
            if effective != 0:
                result = client.complete(
                    messages, ctx, policy, replace(limits, step_deadline_s=effective),
                    settings.max_tokens, settings.temperature,
                )

        end = clock()
        ok = result is not None and result.status == "ok"
        reason = None if ok else result.failure_reason if result else "deadline_exhausted"
        attempts = result.attempts if result else []
        if result is not None and ok and (not attempts or result.content is None):
            raise ValueError(f"{sid} returned success without a candidate and attempt")
        steps.append(dict(
            step_id=sid, role=role, semantic_retry_of=retry_of,
            t_start=start + (step_start - clock_start), t_end=start + (end - clock_start),
            total_s=end - step_start,
            step_deadline_s=budget, status="ok" if ok else "failed", failure_reason=reason,
            attempt_ids=[attempt.attempt_id for attempt in attempts],
            served_by=result.served_by if ok else None,
            finish_reason=attempts[-1].finish_reason if ok else None,
        ))
        if reason == "deadline_exhausted":
            status, failure = "deadline_exceeded", reason
        elif reason == "all_attempts_failed":
            status, failure = "failed", "inference_failed"
        elif not ok:
            raise ValueError(f"{sid} returned no recognized failure reason")
        if ((budget is not None and end - step_start - budget > TIME_TOLERANCE)
                or (workflow_deadline_s is not None
                    and end - clock_start > workflow_deadline_s)):
            status, failure = "deadline_exceeded", "deadline_exhausted"
        return result.content if ok else None

    question = task.question
    if single:
        candidate = execute("single", 0, lambda: prompts.single(question))
        if candidate is not None:
            candidate_step = steps[-1]["step_id"]
    else:
        plan = execute("planner", 0, lambda: prompts.planner(question))
        feedback = None
        for index in range(2):
            if status != "completed":
                break
            retry_of = candidate_step if index else None
            if index:
                semantic_retries = 1
                verdict = None
            output = execute(
                "worker", index,
                lambda: prompts.worker(question, plan, candidate, feedback),
                retry_of,
            )
            if output is not None:
                candidate, candidate_step = output, steps[-1]["step_id"]
            if status != "completed":
                break
            feedback = execute("checker", index, lambda: prompts.checker(question, candidate))
            if feedback is not None:
                verdict = parse_verdict(feedback) or "invalid"
                if verdict == "invalid" and status == "completed":
                    status, failure = "failed", "invalid_verdict"
            if verdict != "reject":
                break

    end = clock()
    elapsed = end - clock_start
    measured = None if workflow_deadline_s is None else elapsed <= workflow_deadline_s
    if measured is False:
        status, failure = "deadline_exceeded", "deadline_exhausted"
    return dict(
        schema_version=SCHEMA_VERSION, run_id=run_id, task_id=task.task_id,
        workflow_id=workflow_id, repetition=repetition, strategy=strategy,
        t_start=start, t_end=start + elapsed, total_s=elapsed, workflow_deadline_s=workflow_deadline_s,
        deadline_met=measured, status=status, failure_reason=failure, steps=steps,
        semantic_retry_count=semantic_retries, checker_verdict=verdict,
        final_answer=candidate, final_answer_step_id=candidate_step,
    )


def grade_workflow(workflow, ground_truth):
    candidate = workflow["final_answer"]
    grade = evaluate(candidate, ground_truth) if candidate is not None else None
    expected = grade.expected if grade else extract_ground_truth(ground_truth)
    return dict(
        schema_version=SCHEMA_VERSION,
        **{key: workflow[key] for key in ("run_id", "task_id", "workflow_id")},
        expected_answer=format(expected, "f"),
        extracted_answer=format(grade.predicted, "f") if grade and grade.predicted is not None else None,
        parse_status=grade.parse_status if grade else "not_evaluated",
        is_correct=grade.is_correct if grade else None,
        evaluator_version=EVALUATOR_VERSION,
    )


def run_batch(client_factory, tasks, answers, output_dir, run_id, policy, *,
              concurrency=1, repetitions=1, **workflow_options):
    """Append finalized pairs to new log files and return batch metrics."""
    if any(type(value) is not int or value < 1 for value in (concurrency, repetitions)):
        raise ValueError("Concurrency and repetitions must be positive")
    tasks = list(tasks)
    keys = {task.task_id for task in tasks}
    if not tasks or len(keys) != len(tasks) or keys != set(answers):
        raise ValueError("Tasks and answers must have matching unique IDs")
    for answer in answers.values():
        extract_ground_truth(answer)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    jobs = ((task, rep) for task in tasks for rep in range(repetitions))
    submitted = len(tasks) * repetitions
    completed = completed_correct = salvaged = salvaged_correct = deadline_correct = 0

    def execute(job):
        task, rep = job
        return run_workflow(client_factory(), task, run_id, rep, policy, **workflow_options)

    outputs = (root / "workflows.jsonl", root / "grades.jsonl")
    if any(path.exists() for path in outputs):
        raise FileExistsError("Workflow or grade log already exists")
    with outputs[0].open("x", encoding="utf-8") as workflows, \
         outputs[1].open("x", encoding="utf-8") as grades, \
         ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = deque(pool.submit(execute, next(jobs)) for _ in range(min(concurrency, submitted)))
        failure = None
        while pending:
            try:
                workflow = pending.popleft().result()
            except Exception as exc:
                # Preserve results from jobs already dispatched before the error.
                if failure is None:
                    failure = exc
                continue
            grade = grade_workflow(workflow, answers[workflow["task_id"]])
            for log, record in ((workflows, workflow), (grades, grade)):
                log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
            correct = grade["is_correct"] is True
            if workflow["status"] == "completed":
                completed += 1
                completed_correct += correct
                deadline_correct += correct and workflow["deadline_met"] is True
            elif workflow["final_answer"] is not None:
                salvaged += 1
                salvaged_correct += correct
            if failure is None:
                job = next(jobs, None)
                if job is not None:
                    pending.append(pool.submit(execute, job))
        if failure is not None:
            raise failure

    return {
        "submitted_workflows": submitted,
        "completed_workflows": completed,
        "correct_completed_workflows": completed_correct,
        "salvaged_answers": salvaged,
        "correct_salvaged_answers": salvaged_correct,
        "correct_completions_within_deadline": deadline_correct,
        "completed_accuracy": completed_correct / completed if completed else None,
        "salvaged_answer_accuracy": salvaged_correct / salvaged if salvaged else None,
        "correct_completion_within_deadline_rate": (
            deadline_correct / submitted if workflow_options.get("workflow_deadline_s") is not None else None
        ),
    }
