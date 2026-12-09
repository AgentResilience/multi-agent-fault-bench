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

Simulated time is kept per workflow: each step starts where the previous step of the
same workflow ended, so timestamps stay causally ordered (parallel workflows do not wait
for each other). Pass start_time for reproducible timestamps; now(workflow_id) reads the
clock and advance(workflow_id, s) adds runner-side time between steps.

Content is streamed in whitespace-preserving chunks: "".join(chunks) == the scripted
answer, so newlines survive and a cut stream keeps an exact prefix.

Each attempt is simulated as a timeline of events (connected, headers, first token, each
content event, end of stream). While waiting for the next event, every limit that is active
in that phase is checked, and the earliest one to expire ends the attempt:
    connecting:          step deadline, first-token deadline, connect timeout
    headers/first token: step deadline, first-token deadline, read timeout
    between chunks:      step deadline, stream-idle timeout, read timeout
Tie rules, applied everywhere: an event that arrives exactly at a limit is delivered (a limit
fires only if the event is still missing after it), and limits that expire at the same
instant are ranked step_deadline > ttft_deadline > stream_idle > read_timeout >
connect_timeout.

All timing is computed as offsets in seconds from the start of the step and the attempt;
the epoch start time is added only when a timestamp is written to the record. At epoch
scale (~1.7e9 s) a float cannot separate instants ~0.2 µs apart, which would let
rounding reorder an event and a limit.

Fault kinds (one per attempt; the first matching pattern wins, in dict order):
    before any response:  connect_timeout, conn_refused, conn_reset, http_<4xx|5xx>
    before the first token: ttft_deadline (slow first token), read_timeout (none arrives)
    mid-stream, after half the chunks: stream_cut (connection drops), stream_idle (stalls),
        stream_incomplete (closes cleanly without [DONE]), bad_json (unparseable chunk)
    step_deadline is not a fault kind: set Limits.step_deadline_s instead.
Unknown kinds are rejected when the client is built, so a typo cannot silently run clean.
"""
from __future__ import annotations

import fnmatch
import json
import math
import re
import threading
import time
from typing import Dict, List, Optional

from . import ids
from .log import AttemptLogWriter
from .types import (SCHEMA_VERSION, AttemptRecord, EdgeFirst, Endpoint, Limits,
                    Single, StepContext, StepResult)

# error_class mirrors what the real client records (Interface doc 4.3)
_ERROR_CLASS = {
    "connect_timeout": "ConnectTimeout",
    "conn_refused": "ConnectionError",
    "conn_reset": "ConnectionError",
    "stream_cut": "ChunkedEncodingError",
    "stream_incomplete": "StreamIncomplete",
    "bad_json": "JSONDecodeError",
    "read_timeout": "ReadTimeout",
    "ttft_deadline": "WatchdogAbort",
    "stream_idle": "WatchdogAbort",
    "step_deadline": "WatchdogAbort",
}
_MID_STREAM = ("stream_cut", "stream_idle", "stream_incomplete", "bad_json")
_FAULT_KINDS = ("connect_timeout", "conn_refused", "conn_reset", "ttft_deadline",
                "read_timeout") + _MID_STREAM


def _check_fault(kind) -> None:
    if kind in _FAULT_KINDS:
        return
    m = re.fullmatch(r"http_(\d{3})", kind) if isinstance(kind, str) else None
    if m and 400 <= int(m.group(1)) <= 599:
        return
    raise ValueError(f"unknown mock fault kind {kind!r}; use one of {_FAULT_KINDS} "
                     f"or http_<400-599>")


def _positive(name: str, v, allow_zero: bool = False) -> float:
    if (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            or v < 0 or (v == 0 and not allow_zero)):
        raise ValueError(f"{name} must be a finite number {'>= 0' if allow_zero else '> 0'}"
                         f", got {v!r}")
    return float(v)


def _match(table: Dict[str, str], key: str) -> Optional[str]:
    for pattern, value in table.items():
        if fnmatch.fnmatchcase(key, pattern):
            return value
    return None


def _words(text: str) -> List[str]:
    return text.split()


def _chunks(text: str) -> List[str]:
    """Split into one chunk per word, keeping all whitespace: "".join(result) == text."""
    parts = re.findall(r"\s*\S+", text)
    if not parts:
        return [text] if text else []
    tail = text[len("".join(parts)):]
    parts[-1] += tail                    # trailing whitespace stays with the last chunk
    return parts


# tie-break when two limits expire at the same instant (lower wins)
_PRIORITY = {"step_deadline": 0, "ttft_deadline": 1, "stream_idle": 2, "read_timeout": 3,
             "connect_timeout": 4}
_CLIENT_LIMITS = ("step_deadline", "ttft_deadline", "stream_idle")   # our own watchdogs
_INF = float("inf")


def _expired(t_event: float, limits):
    """Earliest limit that expires before t_event, or None. limits: [(abs_time, kind)]."""
    hit = [(t, k) for t, k in limits if t is not None and t_event > t]
    return min(hit, key=lambda x: (x[0], _PRIORITY[x[1]])) if hit else None


class MockInferenceClient:
    tokenizer_id = "mock-whitespace"

    def __init__(self, answers: Optional[Dict[str, str]] = None,
                 faults: Optional[Dict[str, str]] = None,
                 ttft: Optional[Dict[str, float]] = None,
                 tokens_per_s: float = 20.0,
                 log_path: Optional[str] = None,
                 default_answer: str = "FINAL_ANSWER: 0",
                 start_time: Optional[float] = None):
        self.answers = dict(answers or {})
        self.faults = dict(faults or {})
        self.ttft = dict(ttft or {})
        for pattern, kind in self.faults.items():
            _check_fault(kind)
        for pattern, text in self.answers.items():
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"answer for {pattern!r} must be non-empty text")
        if not isinstance(default_answer, str) or not default_answer.strip():
            raise ValueError("default_answer must be non-empty text")
        for name, t in self.ttft.items():
            _positive(f"ttft[{name!r}]", t, allow_zero=True)
        self.tokens_per_s = _positive("tokens_per_s", tokens_per_s)
        self.default_answer = default_answer
        self.log = AttemptLogWriter(log_path) if log_path else None
        self._lock = threading.Lock()
        self.start_time = time.time() if start_time is None else float(start_time)
        self._clock: Dict[str, float] = {}      # workflow_id -> simulated time

    def now(self, workflow_id: str) -> float:
        with self._lock:
            return self._clock.get(workflow_id, self.start_time)

    def advance(self, workflow_id: str, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot move the simulated clock backwards")
        with self._lock:
            self._clock[workflow_id] = (self._clock.get(workflow_id, self.start_time)
                                        + seconds)

    # ------------------------------------------------------------------ public
    def complete(self, messages: List[dict], ctx: StepContext, policy,
                 limits: Limits, max_tokens: int = 256,
                 temperature: float = 0.0) -> StepResult:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError(f"max_tokens must be an int >= 1, got {max_tokens!r}")
        if not isinstance(ctx, StepContext) or not isinstance(limits, Limits):
            raise TypeError("ctx must be a StepContext and limits a Limits")
        if isinstance(policy, Single):
            plan = [(policy.endpoint, "none", None)]
            policy_name = "single"
        elif isinstance(policy, EdgeFirst):
            plan = [(policy.edge, "none", limits.ttft_deadline_s),
                    (policy.cloud, "endpoint_fallback", None)]
            policy_name = "edge_first"
        else:
            raise TypeError(f"unknown policy: {policy!r}")

        clock = self.now(ctx.workflow_id)    # continue the workflow's simulated clock
        elapsed = 0.0                        # seconds since the step started
        attempts: List[AttemptRecord] = []
        result = None
        for index, (endpoint, retry_reason, ttft_deadline) in enumerate(plan):
            remaining = None
            if limits.step_deadline_s is not None:
                remaining = limits.step_deadline_s - elapsed
                if remaining <= 0:
                    result = StepResult("failed", None, None, "deadline_exhausted", attempts)
                    break
            rec, duration = self._attempt(messages, ctx, endpoint, index, retry_reason,
                                          policy_name, limits, ttft_deadline, remaining,
                                          max_tokens, temperature, clock)
            attempts.append(rec)
            if self.log:
                self.log.write(rec)
            elapsed += duration
            clock = rec.t_end
            if rec.status == "ok":
                result = StepResult("ok", rec.content, endpoint.name, None, attempts)
                break
            if rec.error_kind == "step_deadline":
                result = StepResult("failed", None, None, "deadline_exhausted", attempts)
                break
        if result is None:
            result = StepResult("failed", None, None, "all_attempts_failed", attempts)
        with self._lock:                     # never move a workflow's clock backwards
            self._clock[ctx.workflow_id] = max(clock, self._clock.get(ctx.workflow_id, clock))
        return result

    def close(self) -> None:
        if self.log:
            self.log.close()

    # ----------------------------------------------------------------- helpers
    def _attempt(self, messages, ctx, endpoint: Endpoint, index, retry_reason, policy_name,
                 limits: Limits, ttft_deadline, remaining, max_tokens, temperature,
                 t0):
        """Simulate one attempt starting at epoch t0. Returns (record, duration in s).

        Every time below is an offset in seconds from t0; _finish converts to epoch."""
        aid = ids.attempt_id(ctx.step_id, index)
        answer = _match(self.answers, aid) or self.default_answer
        fault = _match(self.faults, aid)
        all_chunks = _chunks(answer)         # answers are checked non-empty in __init__
        out = all_chunks[:max_tokens]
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
            req_bytes=len(json.dumps({"model": endpoint.model, "messages": messages,
                                       "max_tokens": max_tokens, "temperature": temperature,
                                       "stream": True}, ensure_ascii=False).encode()), tokenizer_id=self.tokenizer_id,
            prompt_tokens_computed=prompt_tokens)

        hard = remaining                     # step deadline, as an offset (or None)
        ttft_at = ttft_deadline              # first-token deadline, as an offset (or None)
        received: List[str] = []
        times = {}                           # first / last content offsets

        def stop(hit):
            t_limit, kind = hit
            if received:
                times["first"], times["last"] = t_first, t_prev
            if kind in _CLIENT_LIMITS:
                rec.cancelled_by_client = True
                return self._finish(rec, t_limit, "aborted", kind, received, times)
            if kind == "connect_timeout":
                return self._finish(rec, t_limit, "transport_error", kind, [], times,
                                    prompt_reached=False)
            return self._finish(rec, t_limit, "aborted", kind, received, times)  # read_timeout

        t_first = t_prev = None

        # --- 1. connecting
        if fault == "connect_timeout":
            t_conn = _INF
        else:
            t_conn = 0.002                   # connected, or refused/reset at this moment
        hit = _expired(t_conn, [(hard, "step_deadline"), (ttft_at, "ttft_deadline"),
                                (limits.connect_timeout_s, "connect_timeout")])
        if hit:
            return stop(hit)
        if fault in ("conn_refused", "conn_reset"):
            return self._finish(rec, t_conn, "transport_error", fault, [], times,
                                prompt_reached=False)

        # --- 2. response headers (and an HTTP error body right after them)
        waiting = [(hard, "step_deadline"), (ttft_at, "ttft_deadline"),
                   (t_conn + limits.read_timeout_s, "read_timeout")]
        t_hdr = 0.004
        hit = _expired(t_hdr, waiting)
        if hit:
            return stop(hit)
        rec.t_headers = t0 + t_hdr
        waiting[2] = (t_hdr + limits.read_timeout_s, "read_timeout")
        if fault and fault.startswith("http_"):
            t_err = 0.005
            hit = _expired(t_err, waiting)
            if hit:
                return stop(hit)
            rec.http_status = int(fault.split("_", 1)[1])
            return self._finish(rec, t_err, "http_error", fault, [], times)

        # --- 3. first content event
        if fault == "ttft_deadline":
            ttft = max(ttft, (ttft_deadline or 2.0) + 1.0)
        t_next = _INF if fault == "read_timeout" else max(ttft, t_hdr)
        hit = _expired(t_next, waiting)
        if hit:
            return stop(hit)
        t_first = t_prev = t_next
        received.append(out[0])

        # --- 4. remaining content events, then the end of the stream
        deliver = len(out)
        if fault in _MID_STREAM:
            deliver = max(1, len(out) // 2)
        for i in range(1, deliver + 1):
            if i < deliver:
                t_next = t_first + i * per_tok                 # next chunk
            elif fault == "stream_idle":
                t_next = _INF                                  # stream stalls
            else:
                t_next = t_prev + 0.001                        # end of stream or cut
            limits_now = [(hard, "step_deadline"),
                          (None if limits.stream_idle_s is None
                           else t_prev + limits.stream_idle_s, "stream_idle"),
                          (t_prev + limits.read_timeout_s, "read_timeout")]
            hit = _expired(t_next, limits_now)
            if hit:
                return stop(hit)
            if i < deliver:
                received.append(out[i])
                t_prev = t_next

        times["first"], times["last"] = t_first, t_prev
        if fault in ("stream_cut", "stream_incomplete"):
            return self._finish(rec, t_next, "transport_error", fault, received, times)
        if fault == "bad_json":
            return self._finish(rec, t_next, "protocol_error", fault, received, times)
        rec.finish_reason = "length" if len(all_chunks) > max_tokens else "stop"
        rec.prompt_tokens_reported = prompt_tokens
        rec.completion_tokens_reported = len(received)
        return self._finish(rec, t_next, "ok", None, received, times)

    def _finish(self, rec: AttemptRecord, t_end: float, status: str, error_kind,
                received: List[str], times, prompt_reached: bool = True):
        """t_end and times are offsets from rec.t_start; returns (record, duration)."""
        t0 = rec.t_start
        rec.t_end = t0 + t_end
        rec.total_s = t_end
        if times.get("first") is not None:
            rec.t_first_token = t0 + times["first"]
            rec.t_last_token = t0 + times["last"]
        rec.status = status
        rec.error_kind = error_kind
        if error_kind:
            rec.error_class = _ERROR_CLASS.get(
                error_kind, "HTTPError" if error_kind.startswith("http_") else "MockFault")
            rec.error_msg = f"mock fault: {error_kind}"[:300]
        rec.content = "".join(received)
        rec.content_sha256 = ids.sha256_text(rec.content)
        rec.n_chunks = len(received)
        rec.content_complete = status == "ok"
        rec.completion_tokens_computed = len(received)
        # prompt_reached=False (refused at connect): the prompt estimate is kept, but the
        # server never saw it; attempt_faults.jsonl records that as reached_server=false.
        if rec.t_first_token is not None:
            rec.ttft_s = times["first"]
            n = rec.completion_tokens_reported or rec.n_chunks
            if n and n >= 2:
                rec.tpot_s = (times["last"] - times["first"]) / (n - 1)
                rec.tpot_basis = ("reported_tokens" if rec.completion_tokens_reported
                                  else "chunks")
        reported = rec.completion_tokens_reported is not None
        computed = rec.completion_tokens_computed is not None
        rec.token_source = ("both" if reported and computed else
                            "reported" if reported else
                            "computed" if computed else "none")
        rec.resp_bytes = len(rec.content.encode())
        return rec, t_end
