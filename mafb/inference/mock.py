"""MockInferenceClient: same interface as the real client, no network, no model.

Behaviour is scripted per attempt_id pattern (fnmatch), so the workflow runner and
evaluator can be tested end to end in milliseconds. Times are simulated (no sleeping),
but every record follows the attempt-log rules, so it also exercises the validator.

    client = MockInferenceClient(
        answers={"*/planner*": "Plan: ...", "*/worker*": "FINAL_ANSWER: 18",
                 "*/checker*": "VERDICT: ACCEPT"},
        faults={"*/worker0/a0": "ttft_deadline",          # forces a fallback
                "*gsm8k-0003*/checker0/a*": "conn_reset"},
        ttft={"edge_cpu": 0.3, "cloud": 0.2})

Supported fault kinds:
    ttft_deadline, stream_idle, read_timeout, step_deadline (via the budget),
    connect_timeout, conn_refused, conn_reset, stream_cut, http_<code> (e.g. http_500)
"""
from __future__ import annotations

import fnmatch
import threading
import time
from typing import Dict, List, Optional

from . import ids
from .log import AttemptLogWriter
from .types import (SCHEMA_VERSION, AttemptRecord, EdgeFirst, Endpoint, Limits,
                    Single, StepContext, StepResult)

_TRANSPORT_ERROR_CLASS = {
    "connect_timeout": "ConnectTimeout",
    "conn_refused": "ConnectionError",
    "conn_reset": "ConnectionError",
    "stream_cut": "ChunkedEncodingError",
}


def _match(table: Dict[str, str], key: str) -> Optional[str]:
    for pattern, value in table.items():
        if fnmatch.fnmatchcase(key, pattern):
            return value
    return None


def _words(text: str) -> List[str]:
    return text.split()


class MockInferenceClient:
    tokenizer_id = "mock-whitespace"

    def __init__(self, answers: Optional[Dict[str, str]] = None,
                 faults: Optional[Dict[str, str]] = None,
                 ttft: Optional[Dict[str, float]] = None,
                 tokens_per_s: float = 20.0,
                 log_path: Optional[str] = None,
                 default_answer: str = "FINAL_ANSWER: 0"):
        self.answers = answers or {}
        self.faults = faults or {}
        self.ttft = ttft or {}
        self.tokens_per_s = tokens_per_s
        self.default_answer = default_answer
        self.log = AttemptLogWriter(log_path) if log_path else None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public
    def complete(self, messages: List[dict], ctx: StepContext, policy,
                 limits: Limits, max_tokens: int = 256,
                 temperature: float = 0.0) -> StepResult:
        if isinstance(policy, Single):
            plan = [(policy.endpoint, "none", None)]
            policy_name = "single"
        elif isinstance(policy, EdgeFirst):
            plan = [(policy.edge, "none", limits.ttft_deadline_s),
                    (policy.cloud, "endpoint_fallback", None)]
            policy_name = "edge_first"
        else:
            raise TypeError(f"unknown policy: {policy!r}")

        clock = time.time()               # simulated step clock, starts now
        step_start = clock
        attempts: List[AttemptRecord] = []
        for index, (endpoint, retry_reason, ttft_deadline) in enumerate(plan):
            remaining = None
            if limits.step_deadline_s is not None:
                remaining = limits.step_deadline_s - (clock - step_start)
                if remaining <= 0:
                    return StepResult("failed", None, None, "deadline_exhausted", attempts)
            rec = self._attempt(messages, ctx, endpoint, index, retry_reason, policy_name,
                                limits, ttft_deadline, remaining, max_tokens, temperature,
                                clock)
            attempts.append(rec)
            if self.log:
                self.log.write(rec)
            clock = rec.t_end
            if rec.status == "ok":
                return StepResult("ok", rec.content, endpoint.name, None, attempts)
            if rec.error_kind == "step_deadline":
                return StepResult("failed", None, None, "deadline_exhausted", attempts)
        return StepResult("failed", None, None, "all_attempts_failed", attempts)

    def close(self) -> None:
        if self.log:
            self.log.close()

    # ----------------------------------------------------------------- helpers
    def _attempt(self, messages, ctx, endpoint: Endpoint, index, retry_reason, policy_name,
                 limits: Limits, ttft_deadline, remaining, max_tokens, temperature,
                 t0) -> AttemptRecord:
        aid = ids.attempt_id(ctx.step_id, index)
        answer = _match(self.answers, aid) or self.default_answer
        fault = _match(self.faults, aid)
        out_words = _words(answer)[:max_tokens]
        prompt_tokens = sum(len(_words(str(m.get("content", "")))) for m in messages)
        per_tok = 1.0 / self.tokens_per_s
        ttft = self.ttft.get(endpoint.name, 0.1)

        rec = AttemptRecord(
            schema_version=SCHEMA_VERSION, run_id=ctx.run_id, workflow_id=ctx.workflow_id,
            task_id=ctx.task_id, step_id=ctx.step_id, role=ctx.role,
            semantic_retry_of=ctx.semantic_retry_of, attempt_index=index, attempt_id=aid,
            fault_key=ids.fault_key(aid, ctx.run_id), policy=policy_name,
            endpoint=endpoint.name, model=endpoint.model, retry_reason=retry_reason,
            ttft_deadline_s=ttft_deadline, stream_idle_s=limits.stream_idle_s,
            read_timeout_s=limits.read_timeout_s, connect_timeout_s=limits.connect_timeout_s,
            step_deadline_s=limits.step_deadline_s, max_tokens=max_tokens,
            temperature=temperature, prompt_sha256=ids.prompt_sha256(messages), t_start=t0,
            req_bytes=len(str(messages).encode()), tokenizer_id=self.tokenizer_id,
            prompt_tokens_computed=prompt_tokens)

        # --- faults that stop the attempt before any response arrives
        if fault in ("connect_timeout", "conn_refused", "conn_reset"):
            dur = limits.connect_timeout_s if fault == "connect_timeout" else 0.002
            return self._finish(rec, t0 + dur, "transport_error", fault, [],
                                prompt_reached=False)
        if fault and fault.startswith("http_"):
            rec.http_status = int(fault.split("_", 1)[1])
            rec.t_headers = t0 + 0.004
            return self._finish(rec, t0 + 0.005, "http_error", fault, [])

        rec.t_headers = t0 + 0.004
        # --- time to first token, with the deadlines that can cut it short
        limits_before_first = []
        if ttft_deadline is not None:
            limits_before_first.append((ttft_deadline, "ttft_deadline", True))
        if fault == "ttft_deadline":
            ttft = max(ttft, (ttft_deadline or 2.0) + 1.0)
        if fault == "read_timeout":
            limits_before_first.append((limits.read_timeout_s, "read_timeout", False))
            ttft = limits.read_timeout_s + 1.0
        if remaining is not None:
            limits_before_first.append((remaining, "step_deadline", True))
        for limit, kind, by_client in sorted(limits_before_first):
            if ttft > limit:
                rec.cancelled_by_client = by_client
                return self._finish(rec, t0 + limit, "aborted", kind, [])

        # --- streaming: decide how many content events arrive
        n = len(out_words)
        cut_at, cut_kind = None, None
        if fault in ("stream_cut", "stream_idle"):
            cut_at, cut_kind = max(1, n // 2), fault
        if remaining is not None:
            fits = int((remaining - ttft) / per_tok) + 1
            if fits < n and (cut_at is None or fits < cut_at):
                cut_at, cut_kind = max(1, fits), "step_deadline"

        received = out_words if cut_at is None else out_words[:cut_at]
        rec.t_first_token = t0 + ttft
        rec.t_last_token = rec.t_first_token + per_tok * (len(received) - 1)
        if cut_kind is None:
            rec.finish_reason = "length" if len(_words(answer)) > max_tokens else "stop"
            rec.prompt_tokens_reported = prompt_tokens
            rec.completion_tokens_reported = len(received)
            return self._finish(rec, rec.t_last_token + 0.001, "ok", None, received)
        if cut_kind == "stream_cut":
            return self._finish(rec, rec.t_last_token + 0.001, "transport_error",
                                "stream_cut", received)
        if cut_kind == "stream_idle":
            rec.cancelled_by_client = True
            return self._finish(rec, rec.t_last_token + (limits.stream_idle_s or 10.0),
                                "aborted", "stream_idle", received)
        rec.cancelled_by_client = True        # step_deadline mid-stream
        return self._finish(rec, t0 + remaining, "aborted", "step_deadline", received)

    def _finish(self, rec: AttemptRecord, t_end: float, status: str, error_kind,
                received: List[str], prompt_reached: bool = True) -> AttemptRecord:
        rec.t_end = t_end
        rec.total_s = t_end - rec.t_start
        rec.status = status
        rec.error_kind = error_kind
        if error_kind:
            rec.error_class = _TRANSPORT_ERROR_CLASS.get(error_kind, "MockFault")
            rec.error_msg = f"mock fault: {error_kind}"
        rec.content = " ".join(received)
        rec.content_sha256 = ids.sha256_text(rec.content)
        rec.n_chunks = len(received)
        rec.content_complete = status == "ok"
        rec.completion_tokens_computed = len(received)
        # prompt_reached=False (refused at connect): the prompt estimate is kept, but the
        # server never saw it; attempt_faults.jsonl records that as reached_server=false.
        if rec.t_first_token is not None:
            rec.ttft_s = rec.t_first_token - rec.t_start
            n = rec.completion_tokens_reported or rec.n_chunks
            if n and n >= 2:
                rec.tpot_s = (rec.t_last_token - rec.t_first_token) / (n - 1)
                rec.tpot_basis = ("reported_tokens" if rec.completion_tokens_reported
                                  else "chunks")
        reported = rec.completion_tokens_reported is not None
        computed = rec.completion_tokens_computed is not None
        rec.token_source = ("both" if reported and computed else
                            "reported" if reported else
                            "computed" if computed else "none")
        rec.resp_bytes = len(rec.content.encode())
        return rec
