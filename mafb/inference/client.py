"""Real streaming client for OpenAI-compatible endpoints (Ollama through the fault proxy).

Implements the InferenceClient interface (Interface doc section 3), with the timing rules
of section 4, edge-first fallback of section 5 and fault tagging of section 6.1. Writes one
AttemptRecord per physical request, in the format checked by mafb.validate.

Design notes
- http.client, not requests: our watchdog must be able to stop an attempt at any moment,
  including while waiting for the response headers, and system proxy variables
  (HTTP_PROXY in WSL) must never reroute measurement traffic. Every attempt opens its own
  socket and sends "Connection: close", so one proxy connection is one attempt.
- One watchdog thread per attempt enforces the first-token deadline, stream idle and the
  step deadline. It records which limit fired before it shuts the socket down, so an abort
  is never mistaken for a network error (section 4.2). The connect phase is bounded the
  same way through the socket timeout.
- Timestamps: time.time() is read once at t_start; every later time is t_start plus a
  time.perf_counter() difference (section 4.1).
- Tie rule, the same as the mock: when two limits expire at the same moment, the ranking
  is step_deadline > ttft_deadline > stream_idle > read_timeout > connect_timeout.

Computed token counts come from an optional token counter (see TokenCounter). Without one
they stay null, which the record format allows; the tokenizer itself lands with token
accounting (build plan PR6).
"""

from __future__ import annotations

import errno
import http.client
import json
import math
import socket
import threading
import time
from typing import List, Optional, Protocol
from urllib.parse import urlsplit

from . import ids
from .log import AttemptLogWriter
from .types import (SCHEMA_VERSION, AttemptRecord, EdgeFirst, Endpoint, Limits, Single,
                    StepContext, StepResult)

_WATCHDOG_KINDS = ("step_deadline", "ttft_deadline", "stream_idle")
_PRIORITY = {"step_deadline": 0, "ttft_deadline": 1, "stream_idle": 2, "read_timeout": 3,
             "connect_timeout": 4}
_ERROR_BODY_LIMIT = 4096          # bytes of an HTTP error body kept for error_msg
_MAX_LINE = 1 << 20               # one SSE line above 1 MiB is treated as a protocol error
_FINISH_REASONS = ("stop", "length")   # what the record format accepts for a successful attempt


class TokenCounter(Protocol):
    """Counts tokens with the model's own tokenizer (Interface doc section 7)."""
    tokenizer_id: str

    def count_prompt(self, messages: List[dict]) -> int: ...

    def count_text(self, text: str) -> int: ...


class _Abort(Exception):
    """Raised inside an attempt when a limit has ended it."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


class _Watchdog:
    """Per-attempt timer thread. Fires the earliest active limit, then shuts the socket."""

    def __init__(self, clock, step_deadline_at, ttft_deadline_at, stream_idle_s):
        self._clock = clock                   # returns seconds on the perf_counter scale
        self._step_at = step_deadline_at      # absolute perf time or None
        self._ttft_at = ttft_deadline_at      # absolute perf time or None
        self._idle_s = stream_idle_s
        self._last_content = None             # perf time of the last content event
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._finished = False
        self._sock = None
        self.fired: Optional[str] = None
        self.fired_at: Optional[float] = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def attach(self, sock):
        with self._lock:
            self._sock = sock
            fired = self.fired is not None
        if fired:
            self._shutdown(sock)

    def content_event(self, t):
        with self._lock:
            self._last_content = t
        self._wake.set()

    def finish(self) -> Optional[str]:
        """Stop the watchdog. Returns the limit that fired first, if any."""
        with self._lock:
            self._finished = True
            fired = self.fired
        self._wake.set()
        self._thread.join(timeout=1.0)
        return fired

    def _deadlines(self):
        out = []
        if self._step_at is not None:
            out.append((self._step_at, "step_deadline"))
        if self._last_content is None:
            if self._ttft_at is not None:
                out.append((self._ttft_at, "ttft_deadline"))
        elif self._idle_s is not None:
            out.append((self._last_content + self._idle_s, "stream_idle"))
        return out

    def _run(self):
        while True:
            with self._lock:
                if self._finished:
                    return
                deadlines = self._deadlines()
            if not deadlines:
                self._wake.wait()
                self._wake.clear()
                continue
            at, kind = min(deadlines, key=lambda d: (d[0], _PRIORITY[d[1]]))
            delay = at - self._clock()
            if delay > 0:
                self._wake.wait(delay)
                self._wake.clear()
                continue                     # re-evaluate: content may have arrived
            with self._lock:
                if self._finished:
                    return
                self.fired, self.fired_at = kind, self._clock()
                sock = self._sock
            if sock is not None:
                self._shutdown(sock)
            return

    @staticmethod
    def _shutdown(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class OpenAIStreamClient:
    """InferenceClient for OpenAI-compatible streaming endpoints.

    log_path: attempts.jsonl of the run; every attempt is appended there.
    token_counter: optional TokenCounter for computed token counts.
    """

    def __init__(self, log_path: Optional[str] = None,
                 token_counter: Optional[TokenCounter] = None):
        self.log = AttemptLogWriter(log_path) if log_path else None
        self.token_counter = token_counter

    def close(self) -> None:
        if self.log:
            self.log.close()

    # ------------------------------------------------------------------ step level
    def complete(self, messages: List[dict], ctx: StepContext, policy,
                 limits: Limits, max_tokens: int = 256,
                 temperature: float = 0.0) -> StepResult:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError(f"max_tokens must be an int >= 1, got {max_tokens!r}")
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature < 0):
            raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")
        if not isinstance(ctx, StepContext) or not isinstance(limits, Limits):
            raise TypeError("ctx must be a StepContext and limits a Limits")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise TypeError("messages must be a list of dicts")
        if isinstance(policy, Single):
            plan = [(policy.endpoint, "none", None)]
            policy_name = "single"
        elif isinstance(policy, EdgeFirst):
            plan = [(policy.edge, "none", limits.ttft_deadline_s),
                    (policy.cloud, "endpoint_fallback", None)]   # no first-token deadline
            policy_name = "edge_first"
        else:
            raise TypeError(f"unknown policy: {policy!r}")

        step_start = time.perf_counter()
        step_deadline_at = (None if limits.step_deadline_s is None
                            else step_start + limits.step_deadline_s)
        attempts: List[AttemptRecord] = []
        for index, (endpoint, retry_reason, ttft_deadline) in enumerate(plan):
            if step_deadline_at is not None and time.perf_counter() >= step_deadline_at:
                return StepResult("failed", None, None, "deadline_exhausted", attempts)
            rec = self._attempt(messages, ctx, endpoint, index, retry_reason, policy_name,
                                limits, ttft_deadline, step_deadline_at, max_tokens,
                                temperature)
            attempts.append(rec)
            if self.log:
                self.log.write(rec)
            if rec.status == "ok":
                return StepResult("ok", rec.content, endpoint.name, None, attempts)
            if rec.error_kind == "step_deadline":
                return StepResult("failed", None, None, "deadline_exhausted", attempts)
        return StepResult("failed", None, None, "all_attempts_failed", attempts)

    # ------------------------------------------------------------------ one attempt
    def _attempt(self, messages, ctx, endpoint: Endpoint, index, retry_reason, policy_name,
                 limits: Limits, ttft_deadline, step_deadline_at, max_tokens,
                 temperature) -> AttemptRecord:
        aid = ids.attempt_id(ctx.step_id, index)
        fkey = ids.fault_key(aid, ctx.run_id)
        body = json.dumps({"model": endpoint.model, "messages": messages,
                           "max_tokens": max_tokens, "temperature": temperature,
                           "stream": True, "stream_options": {"include_usage": True}},
                          ensure_ascii=False).encode("utf-8")
        rec = AttemptRecord(
            schema_version=SCHEMA_VERSION, run_id=ctx.run_id, workflow_id=ctx.workflow_id,
            task_id=ctx.task_id, step_id=ctx.step_id, role=ctx.role,
            semantic_retry_of=ctx.semantic_retry_of, attempt_index=index, attempt_id=aid,
            fault_key=fkey, policy=policy_name, endpoint=endpoint.name, model=endpoint.model,
            retry_reason=retry_reason, ttft_deadline_s=ttft_deadline,
            stream_idle_s=limits.stream_idle_s, read_timeout_s=limits.read_timeout_s,
            connect_timeout_s=limits.connect_timeout_s,
            step_deadline_s=limits.step_deadline_s, max_tokens=max_tokens,
            temperature=temperature, prompt_sha256=ids.prompt_sha256(messages),
            t_start=0.0, req_bytes=len(body))
        if self.token_counter is not None:
            rec.tokenizer_id = self.token_counter.tokenizer_id
            rec.prompt_tokens_computed = self.token_counter.count_prompt(messages)

        st = _AttemptState()
        wall0, perf0 = time.time(), time.perf_counter()     # section 4.1: one wall read
        rec.t_start = wall0

        def epoch(p):
            return wall0 + (p - perf0)

        ttft_at = None if ttft_deadline is None else perf0 + ttft_deadline
        dog = _Watchdog(time.perf_counter, step_deadline_at, ttft_at, limits.stream_idle_s)
        dog.start()
        conn = None
        try:
            conn = self._connect(endpoint, limits, perf0, step_deadline_at, ttft_at, st)
            dog.attach(conn.sock)
            conn.sock.settimeout(limits.read_timeout_s)       # per-recv read timeout
            parts = urlsplit(endpoint.url)
            path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            conn.putrequest("POST", path, skip_accept_encoding=True)
            for name, value in (("Content-Type", "application/json"),
                                ("Accept", "text/event-stream"),
                                ("Connection", "close"),
                                ("Content-Length", str(len(body))),
                                ("X-Attempt-ID", aid), ("X-Fault-Key", fkey)):
                conn.putheader(name, value)
            conn.endheaders(body)
            resp = conn.getresponse()
            st.t_headers = time.perf_counter()
            st.http_status = resp.status
            if resp.status != 200:
                st.error_body = self._read_error_body(resp, st)
                raise _HttpError(resp.status)
            self._read_stream(resp, st, dog)
        except _HttpError as e:
            st.outcome = ("http_error", f"http_{e.status}", "HTTPError",
                          f"HTTP {e.status}: {st.error_body}".rstrip(": "))
        except _Abort as e:
            st.outcome = ("aborted", e.kind, "WatchdogAbort", f"limit reached: {e.kind}")
        except _StreamEnd:
            pass                               # outcome already set by the stream reader
        except BaseException as e:             # noqa: BLE001 - classified below
            if not isinstance(e, Exception):
                raise                          # KeyboardInterrupt etc. are not failures
            try:
                st.outcome = self._classify(e, st)
            except Exception:
                if dog.fired is None:
                    raise                      # a real programming error
                # The socket was shut down by the watchdog; the abort below decides.
        finally:
            fired = dog.finish()
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            t_close = time.perf_counter()
        # Earliest event wins, the same rule as the mock. An outcome observed by the time
        # the limit fired stands (a finished stream, a bad chunk, a server close); one seen
        # later, such as the error caused by the watchdog's own shutdown or a [DONE] read
        # after the limit, becomes the abort. An HTTP error status counts from its headers,
        # since only its body read can be cut short by the abort.
        if fired is not None:
            outcome = st.outcome[0] if st.outcome is not None else None
            settled_in_time = (outcome is not None and st.t_end is not None
                               and st.t_end <= dog.fired_at)
            http_error_in_time = (outcome == "http_error" and st.t_headers is not None
                                  and st.t_headers <= dog.fired_at)
            if http_error_in_time:
                st.t_end = (dog.fired_at if st.t_end is None
                            else min(st.t_end, dog.fired_at))
            elif not settled_in_time:
                st.outcome = ("aborted", fired, "WatchdogAbort", f"limit reached: {fired}")
                st.t_end = dog.fired_at
        return self._finish(rec, st, epoch, t_close)

    # ---------------------------------------------------------------- connect phase
    def _connect(self, endpoint, limits, perf0, step_deadline_at, ttft_at, st):
        parts = urlsplit(endpoint.url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"endpoint URL must be http(s)://host[:port]/path, "
                             f"got {endpoint.url!r}")
        # The connect wait is bounded by the earliest of: connect timeout, first-token
        # deadline, step deadline. Which one bound it decides the error_kind.
        bounds = [(perf0 + limits.connect_timeout_s, "connect_timeout")]
        if ttft_at is not None:
            bounds.append((ttft_at, "ttft_deadline"))
        if step_deadline_at is not None:
            bounds.append((step_deadline_at, "step_deadline"))
        at, kind = min(bounds, key=lambda b: (b[0], _PRIORITY[b[1]]))
        wait = at - time.perf_counter()
        if wait <= 0:
            st.t_end = at
            raise _Abort(kind) if kind != "connect_timeout" else _ConnectTimeout(at)
        cls = (http.client.HTTPSConnection if parts.scheme == "https"
               else http.client.HTTPConnection)
        conn = cls(parts.hostname, parts.port, timeout=wait)
        try:
            conn.connect()
        except (socket.timeout, TimeoutError) as e:
            st.t_end = time.perf_counter()
            if kind == "connect_timeout":
                raise _ConnectTimeout(st.t_end) from e
            raise _Abort(kind) from e
        return conn

    # ---------------------------------------------------------------- stream phase
    def _read_stream(self, resp, st, dog):
        done = False
        for line in self._lines(resp, st):
            text = line.strip()
            if not text or text.startswith(b":") or not text.startswith(b"data:"):
                continue                                    # blank line, comment, event:
            data = text[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            try:
                chunk = json.loads(data.decode("utf-8"))
                if not isinstance(chunk, dict):
                    raise ValueError("chunk is not a JSON object")
            except (ValueError, UnicodeDecodeError) as e:
                st.outcome = ("protocol_error", "bad_json", type(e).__name__, str(e))
                st.t_end = time.perf_counter()
                raise _StreamEnd()
            self._apply_chunk(chunk, st, dog)
        st.t_end = time.perf_counter()
        if done:
            problem = self._unusable_success(st)
            st.outcome = (("ok", None, None, None) if problem is None else
                          ("protocol_error", "bad_json", "ProtocolError", problem))
        else:
            msg = st.server_error or "stream closed without [DONE]"
            st.outcome = ("transport_error", "stream_incomplete", "StreamIncomplete", msg)
        raise _StreamEnd()

    @staticmethod
    def _unusable_success(st):
        """Why a stream that ended with [DONE] still cannot count as a success, or None.

        A successful record needs content, a first-token time and a finish_reason of stop or
        length. A server that breaks that contract is reported as a protocol error rather
        than written as an invalid "ok" record.
        """
        if not st.received:
            return "stream finished without any content"
        if st.finish_reason is None:
            return "stream finished without a finish_reason"
        if st.finish_reason not in _FINISH_REASONS:
            return f"unsupported finish_reason {st.finish_reason!r}"
        return None

    @staticmethod
    def _lines(resp, st):
        """Yield raw body lines as soon as they arrive.

        Uses read1() rather than readline(): on a chunked body, readline() quietly treats
        broken chunk framing as a clean end, which would hide a cut stream. read1()
        raises IncompleteRead instead, which is classified as stream_cut.
        """
        buf = b""
        while True:
            nl = buf.find(b"\n")
            if nl >= 0:
                line, buf = buf[:nl + 1], buf[nl + 1:]
                yield line
                continue
            if len(buf) > _MAX_LINE:
                st.outcome = ("protocol_error", "bad_json", "ProtocolError",
                              "SSE line longer than 1 MiB")
                st.t_end = time.perf_counter()
                raise _StreamEnd()
            data = resp.read1(65536)
            if not data:
                if buf:
                    yield buf                              # last line without newline
                return
            st.resp_bytes += len(data)
            buf += data

    @staticmethod
    def _apply_chunk(chunk, st, dog):
        if isinstance(chunk.get("error"), (dict, str)):
            err = chunk["error"]
            st.server_error = str(err.get("message", err) if isinstance(err, dict) else err)
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            st.usage, st.t_usage = usage, time.perf_counter()
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return
        choice = choices[0]
        delta = choice.get("delta")
        content = delta.get("content") if isinstance(delta, dict) else None
        if isinstance(content, str) and content:
            now = time.perf_counter()
            if st.t_first is None:
                st.t_first = now
            st.t_last = now
            st.add_content(content, now)
            dog.content_event(now)
        if choice.get("finish_reason"):
            st.finish_reason = choice["finish_reason"]

    @staticmethod
    def _read_error_body(resp, st):
        try:
            raw = resp.read(_ERROR_BODY_LIMIT)
        except (OSError, http.client.HTTPException):
            return ""
        st.resp_bytes += len(raw)
        st.t_end = time.perf_counter()
        return raw.decode("utf-8", "replace").strip()

    # ---------------------------------------------------------------- classification
    @staticmethod
    def _classify(e: Exception, st) -> tuple:
        """Map an exception to (status, error_kind, error_class, error_msg). Section 4.3."""
        name, msg = type(e).__name__, str(e) or type(e).__name__
        if st.t_end is None:
            st.t_end = time.perf_counter()
        if isinstance(e, _ConnectTimeout):
            return ("transport_error", "connect_timeout", "ConnectTimeout", msg)
        if isinstance(e, (socket.timeout, TimeoutError)):
            # Only reads can time out here: connect timeouts are raised as _ConnectTimeout.
            return ("aborted", "read_timeout", name, msg)
        if st.t_headers is None:
            if isinstance(e, ConnectionRefusedError) or (
                    isinstance(e, OSError) and e.errno == errno.ECONNREFUSED):
                return ("transport_error", "conn_refused", name, msg)
            if isinstance(e, (socket.gaierror,)):
                return ("transport_error", "conn_refused", name, msg)
            if isinstance(e, (OSError, http.client.HTTPException)):
                return ("transport_error", "conn_reset", name, msg)
        else:
            # ValueError: http.client cannot parse a chunk size, i.e. the body framing
            # was broken off mid-way. That is a cut stream, not a JSON problem.
            if isinstance(e, (OSError, http.client.HTTPException, ValueError)):
                return ("transport_error", "stream_cut", name, msg)
        raise e                     # a programming error, not a network failure

    # ---------------------------------------------------------------- record
    def _finish(self, rec: AttemptRecord, st, epoch, t_close) -> AttemptRecord:
        status, kind, err_class, err_msg = st.outcome
        t_end = st.t_end if st.t_end is not None else t_close
        rec.t_end = epoch(t_end)
        rec.total_s = rec.t_end - rec.t_start
        if st.t_headers is not None and st.t_headers <= t_end:
            rec.t_headers = epoch(st.t_headers)
            rec.http_status = st.http_status
        rec.status = status
        rec.error_kind = kind
        rec.error_class = err_class
        rec.error_msg = None if err_msg is None else str(err_msg)[:300]
        rec.cancelled_by_client = kind in _WATCHDOG_KINDS
        received = [c for c, t in zip(st.received, st.content_times()) if t <= t_end]
        rec.content = "".join(received)
        rec.content_sha256 = ids.sha256_text(rec.content)
        rec.n_chunks = len(received)
        rec.content_complete = status == "ok"
        if received:
            rec.t_first_token = epoch(st.t_first)
            rec.t_last_token = epoch(st.content_times()[len(received) - 1])
            rec.ttft_s = rec.t_first_token - rec.t_start
        if status == "ok":
            rec.finish_reason = st.finish_reason
        # Like content, usage only counts if it arrived by t_end. Otherwise an attempt
        # aborted just before the stream finished would mix full token counts with
        # trimmed content times and give a wrong TPOT.
        usage = st.usage if st.t_usage is not None and st.t_usage <= t_end else {}
        rec.prompt_tokens_reported = _int_or_none(usage.get("prompt_tokens"))
        rec.completion_tokens_reported = _int_or_none(usage.get("completion_tokens"))
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            rec.prompt_tokens_cached_reported = _int_or_none(details.get("cached_tokens"))
        if self.token_counter is not None:
            rec.completion_tokens_computed = self.token_counter.count_text(rec.content)
        if rec.t_first_token is not None:
            n = rec.completion_tokens_reported or rec.n_chunks
            if n >= 2:
                rec.tpot_s = (rec.t_last_token - rec.t_first_token) / (n - 1)
                rec.tpot_basis = ("reported_tokens" if rec.completion_tokens_reported
                                  else "chunks")
        reported = any(v is not None for v in (rec.prompt_tokens_reported,
                                               rec.completion_tokens_reported,
                                               rec.prompt_tokens_cached_reported))
        computed = any(v is not None for v in (rec.prompt_tokens_computed,
                                               rec.completion_tokens_computed))
        rec.token_source = ("both" if reported and computed else "reported" if reported
                            else "computed" if computed else "none")
        rec.resp_bytes = st.resp_bytes
        return rec


class _AttemptState:
    """Everything observed during one attempt, on the perf_counter clock."""

    def __init__(self):
        self.t_headers = None
        self.t_first = None
        self.t_last = None
        self.t_end = None
        self.http_status = None
        self.error_body = ""
        self.server_error = None
        self.received: List[str] = []
        self._times: List[float] = []
        self.finish_reason = None
        self.usage = None
        self.t_usage = None
        self.resp_bytes = 0
        self.outcome = None

    def add_content(self, text: str, t: float) -> None:
        self.received.append(text)
        self._times.append(t)

    def content_times(self):
        return self._times


def _int_or_none(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


class _HttpError(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


class _ConnectTimeout(Exception):
    def __init__(self, at):
        super().__init__("connect timed out")
        self.at = at


class _StreamEnd(Exception):
    """Internal: the stream reader has set the outcome."""
