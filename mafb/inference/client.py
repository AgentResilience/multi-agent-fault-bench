"""Real streaming client for OpenAI-compatible endpoints (Ollama through the fault proxy).

Implements the InferenceClient interface (Interface doc section 3), with the timing rules
of section 4, edge-first fallback of section 5 and fault tagging of section 6.1. Writes one
AttemptRecord per physical request, in the format checked by mafb.validate.

Design notes
- http.client, not requests: our watchdog must be able to stop an attempt at any moment,
  including while waiting for the response headers, and system proxy variables
  (HTTP_PROXY in WSL) must never reroute measurement traffic. Every attempt opens its own
  socket and sends "Connection: close", so one proxy connection is one attempt.
- Limits (first-token deadline, stream idle, step deadline; section 4.2) are decided from
  the recorded event times, so the result does not depend on thread scheduling. One
  watchdog thread per attempt shuts the socket down when a limit expires, so a blocked
  read is interrupted; the error that shutdown causes is never mistaken for a network
  error. The connect phase, including the name lookup, is bounded by the same limits.
- Timestamps: every epoch time is the process's one wall-clock anchor plus a
  time.perf_counter() difference (mafb.inference.clock, section 4.1), so a wall-clock
  jump during a run cannot misalign records. Durations are perf_counter differences.
- Tie rule, the same as the mock: when two limits expire at the same moment, the ranking
  is step_deadline > ttft_deadline > stream_idle > read_timeout > connect_timeout.

Computed token counts come from an optional token counter (see TokenCounter). Without one
they stay null, which the record format allows; the tokenizer itself lands with token
accounting (build plan PR6).
"""

from __future__ import annotations

import errno
import http.client
import ipaddress
import json
import math
import socket
import threading
import time
from functools import partial
from typing import List, Optional, Protocol
from urllib.parse import urlsplit

from . import clock, ids
from .log import AttemptLogWriter
from .types import (SCHEMA_VERSION, AttemptRecord, EdgeFirst, Endpoint, Limits, Single,
                    StepContext, StepResult)

_WATCHDOG_KINDS = ("step_deadline", "ttft_deadline", "stream_idle")
_PRIORITY = {"step_deadline": 0, "ttft_deadline": 1, "stream_idle": 2, "read_timeout": 3,
             "connect_timeout": 4}
_ERROR_BODY_LIMIT = 4096          # bytes of an HTTP error body kept for error_msg
_MAX_LINE = 1 << 20               # one SSE line above 1 MiB is treated as a protocol error
_FINISH_REASONS = ("stop", "length")   # what the record format accepts for a successful attempt
_MAX_TOKEN_COUNT = 10 ** 12      # larger "token counts" are treated as malformed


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
        self.fired_at: Optional[float] = None        # when the thread actually fired
        self.fired_limit_at: Optional[float] = None  # the limit time it fired for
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
        """Stop the watchdog. Returns the limit that fired first, if any.

        Does not wait for the thread: once _finished is set under the lock it cannot
        fire any more, and a thread that is scheduled late must not delay the attempt
        (or the fallback after it). A shutdown it may still be doing hits an already
        closed socket and fails harmlessly."""
        with self._lock:
            self._finished = True
            fired = self.fired
        self._wake.set()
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
                self.fired, self.fired_at, self.fired_limit_at = kind, self._clock(), at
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

        # The step budget starts with the first attempt, so an attempt aborted by the step
        # deadline ends exactly step_deadline_s after the first attempt's t_start.
        step_deadline_at = None
        attempts: List[AttemptRecord] = []
        for index, (endpoint, retry_reason, ttft_deadline) in enumerate(plan):
            if step_deadline_at is not None and time.perf_counter() >= step_deadline_at:
                return StepResult("failed", None, None, "deadline_exhausted", attempts)
            rec, step_deadline_at = self._attempt(
                messages, ctx, endpoint, index, retry_reason, policy_name, limits,
                ttft_deadline, step_deadline_at, max_tokens, temperature)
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
                 temperature):
        """Run one attempt. Returns the record and the step deadline (perf time or None)."""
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
        perf0 = time.perf_counter()
        rec.t_start = clock.to_epoch(perf0)       # section 4.1: the process's one anchor
        st.t_start = perf0

        epoch = clock.to_epoch

        if step_deadline_at is None and limits.step_deadline_s is not None:
            step_deadline_at = perf0 + limits.step_deadline_s
        ttft_at = None if ttft_deadline is None else perf0 + ttft_deadline
        dog = _Watchdog(time.perf_counter, step_deadline_at, ttft_at, limits.stream_idle_s)
        dog.start()
        conn = resp = None
        try:
            conn = self._connect(endpoint, limits, perf0, step_deadline_at, ttft_at, st)
            sock = conn.sock          # http.client hands it to the response later on
            dog.attach(sock)
            sock.settimeout(limits.read_timeout_s)            # per-recv read timeout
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
                st.error_body = self._read_error_body(resp, sock, st)
                raise _HttpError(resp.status)
            self._read_stream(resp, st, dog)
        except _HttpError as e:
            msg = f"HTTP {e.status}: {st.error_body}".rstrip(": ")
            if 400 <= e.status <= 599:
                st.outcome = ("http_error", f"http_{e.status}", "HTTPError", msg)
            else:
                # The record format keeps http_error for 4xx/5xx. Any other status that
                # is not 200 (201, 204, 302, ...) means no stream: a protocol error.
                st.outcome = ("protocol_error", "bad_json", "UnexpectedStatus",
                              f"unexpected {msg}")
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
            # With "Connection: close", http.client hands the socket to the response, and
            # conn.close() leaves the response open. Close both, so the connection (and
            # the fault proxy's view of it) ends when the attempt ends.
            for part in (resp, conn):
                if part is not None:
                    try:
                        part.close()
                    except OSError:
                        pass
            t_close = time.perf_counter()
        self._apply_limits(st, dog, fired, step_deadline_at, ttft_at,
                           limits.stream_idle_s, t_close)
        return self._finish(rec, st, epoch, t_close), step_deadline_at

    @staticmethod
    def _apply_limits(st, dog, fired, step_deadline_at, ttft_at, idle_s, t_close):
        """Earliest event wins, the same rule as the mock, decided from the timeline.

        The watchdog thread only interrupts blocking reads; it can run late under load.
        Whether a limit ended the attempt is decided here from the recorded event times,
        so a stream that finished after a limit is an abort even if the thread had not
        fired yet. An outcome observed by a limit's time stands (an event exactly at the
        limit is delivered). A non-200 status counts from its headers.

        Two times are kept apart: the limit's time (the logical cutoff) decides which
        events count, and the record's t_end is when the attempt actually ended, so
        total_s includes the real cancellation overhead. The cutoff can be recovered
        from the record's limit fields (t_start + ttft_deadline_s, t_last_token +
        stream_idle_s, or the first attempt's t_start + step_deadline_s).
        """
        status_failure = st.http_status is not None and st.http_status != 200
        observed = (st.t_headers if status_failure
                    else st.t_end if st.t_end is not None else t_close)
        candidates = []
        if step_deadline_at is not None:
            candidates.append((step_deadline_at, "step_deadline"))
        if ttft_at is not None and (st.t_first is None or st.t_first > ttft_at):
            candidates.append((ttft_at, "ttft_deadline"))
        if idle_s is not None and st.t_first is not None:
            times = st.content_times() + [observed]
            for prev, nxt in zip(times, times[1:]):
                if nxt - prev > idle_s:
                    candidates.append((prev + idle_s, "stream_idle"))
                    break
        if fired is not None:                  # the thread did cut the connection
            candidates.append((dog.fired_limit_at, fired))
        expired = [c for c in candidates if c[0] < observed]
        if expired:
            at, kind = min(expired, key=lambda c: (c[0], _PRIORITY[c[1]]))
            st.outcome = ("aborted", kind, "WatchdogAbort", f"limit reached: {kind}")
            st.cutoff = at                     # events after this do not count
            st.t_end = t_close                 # when the attempt really ended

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
        # Name lookup and every address tried share the one bound above; TLS (https)
        # is still set up by http.client on top of the socket this returns.
        conn._create_connection = partial(_bounded_create_connection, at)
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
        """Parse the SSE body.

        An event's data may span several data: lines (joined with newlines, as the SSE
        format defines). Each event is handled as soon as its data forms a complete JSON
        object, so servers that leave out the blank line between events are not delayed;
        data that is still incomplete at a blank line or at the end is a protocol error.
        """
        done = False
        pending = []                                        # data lines of the current event

        def bad(e):
            st.outcome = ("protocol_error", "bad_json", type(e).__name__, str(e))
            st.t_end = time.perf_counter()
            raise _StreamEnd()

        def handle(final):
            """Handle the pending event; returns False while it may still continue."""
            data = b"\n".join(pending)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as e:
                bad(e)
            try:
                chunk = json.loads(text)
            except ValueError as e:
                if not final:
                    return False                            # a multi-line event, so far
                bad(e)
            if not isinstance(chunk, dict):
                bad(ValueError("chunk is not a JSON object"))
            pending.clear()
            self._apply_chunk(chunk, st, dog)
            return True

        for line in self._lines(resp, st):
            text = line.strip()
            if not text:                                    # blank line ends an event
                if pending:
                    handle(final=True)
                continue
            if text.startswith(b":") or not text.startswith(b"data:"):
                continue                                    # comment, event:, id:, retry:
            data = text[5:].strip()
            if data == b"[DONE]" and not pending:
                done = True
                break
            pending.append(data)
            if sum(len(d) for d in pending) > _MAX_LINE:
                bad(ValueError("SSE event longer than 1 MiB"))
            handle(final=False)
        if pending:
            handle(final=True)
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
            # Merge field by field: a later report that leaves a count out (or sends a
            # malformed one) must not erase a count seen earlier.
            now = time.perf_counter()
            details = usage.get("prompt_tokens_details")
            for name, value in (("prompt", usage.get("prompt_tokens")),
                                ("completion", usage.get("completion_tokens")),
                                ("cached", details.get("cached_tokens")
                                 if isinstance(details, dict) else None)):
                count = _int_or_none(value)
                if count is not None:
                    st.usage[name] = (count, now)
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
    def _read_error_body(resp, sock, st):
        """Keep the part of the error body that has already arrived; never wait for more.

        The failure is already known from the status line, and the body is only for the
        error message. Servers usually send a short error body together with the
        headers, so it is normally already here; a stalled body must not use up the
        step budget and hold back the fallback.
        """
        raw = b""
        try:
            sock.settimeout(0.0)                # non-blocking: only what has arrived
            while len(raw) < _ERROR_BODY_LIMIT:
                data = resp.read1(_ERROR_BODY_LIMIT - len(raw))
                if not data:
                    break
                raw += data
        except (OSError, http.client.HTTPException, ValueError):
            pass                               # keep whatever arrived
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
        rec.total_s = t_end - st.t_start
        cutoff = st.cutoff if st.cutoff is not None else t_end    # what counts as received
        if st.t_headers is not None and st.t_headers <= cutoff:
            rec.t_headers = epoch(st.t_headers)
            if 100 <= st.http_status <= 599:    # the range the record format accepts
                rec.http_status = st.http_status
        rec.status = status
        rec.error_kind = kind
        rec.error_class = err_class
        rec.error_msg = None if err_msg is None else _valid_text(str(err_msg))[:300]
        rec.cancelled_by_client = kind in _WATCHDOG_KINDS
        received = [c for c, t in zip(st.received, st.content_times()) if t <= cutoff]
        rec.content = _valid_text("".join(received))
        rec.content_sha256 = ids.sha256_text(rec.content)
        rec.n_chunks = len(received)
        rec.content_complete = status == "ok"
        t_last = None
        if received:
            t_last = st.content_times()[len(received) - 1]
            rec.t_first_token = epoch(st.t_first)
            rec.t_last_token = epoch(t_last)
            rec.ttft_s = st.t_first - st.t_start          # durations from perf times

        if status == "ok":
            rec.finish_reason = st.finish_reason
        # Like content, a count only counts if it arrived by the cutoff. Otherwise an
        # attempt aborted just before the stream finished would mix full token counts
        # with trimmed content times and give a wrong TPOT.
        def reported(name):
            count, t = st.usage.get(name, (None, None))
            return count if t is not None and t <= cutoff else None

        rec.prompt_tokens_reported = reported("prompt")
        rec.completion_tokens_reported = reported("completion")
        cached = reported("cached")
        if cached is not None and (rec.prompt_tokens_reported is None
                                   or cached <= rec.prompt_tokens_reported):
            rec.prompt_tokens_cached_reported = cached   # else: impossible report, dropped
        if self.token_counter is not None:
            rec.completion_tokens_computed = self.token_counter.count_text(rec.content)
        if rec.t_first_token is not None:
            n = rec.completion_tokens_reported or rec.n_chunks
            if n >= 2:
                rec.tpot_s = (t_last - st.t_first) / (n - 1)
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
        self.usage = {}                 # "prompt" / "completion" / "cached" -> (count, perf time)
        self.cutoff = None              # perf time of the limit that ended the attempt
        self.t_start = None             # perf time the attempt started
        self.resp_bytes = 0
        self.outcome = None

    def add_content(self, text: str, t: float) -> None:
        self.received.append(text)
        self._times.append(t)

    def content_times(self):
        return self._times


def _bounded_create_connection(deadline_at, address, timeout=None, source_address=None):
    """socket.create_connection with one deadline (perf time) for the whole connect.

    socket.create_connection gives the name lookup no time limit and gives every
    address (e.g. ::1 then 127.0.0.1 for "localhost") the full timeout again.
    Here the lookup runs in a helper thread so it can be abandoned at the deadline,
    and the addresses share what is left. Raises socket.timeout at the deadline.
    """
    host, port = address
    infos = _resolve(host, port, deadline_at)
    last_error = None
    for family, type_, proto, _, sockaddr in infos:
        left = deadline_at - time.perf_counter()
        if left <= 0:
            raise socket.timeout("connect timed out")
        sock = socket.socket(family, type_, proto)
        try:
            sock.settimeout(left)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as e:
            sock.close()
            if isinstance(e, socket.timeout):
                raise
            last_error = e                     # e.g. refused on ::1, try 127.0.0.1
    raise last_error or OSError(f"no addresses for {host!r}")


def _resolve(host, port, deadline_at):
    try:
        ipaddress.ip_address(host)             # a literal address needs no lookup
        return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM, 0,
                                  socket.AI_NUMERICHOST)
    except ValueError:
        pass
    result = {}

    def lookup():
        try:
            result["infos"] = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except BaseException as e:             # noqa: BLE001 - handed to the caller
            result["error"] = e

    worker = threading.Thread(target=lookup, daemon=True)
    worker.start()
    worker.join(max(0.0, deadline_at - time.perf_counter()))
    if worker.is_alive():                      # left running; it holds no resources of ours
        raise socket.timeout(f"name lookup for {host!r} timed out")
    if "error" in result:
        raise result["error"]
    return result["infos"]


def _int_or_none(v):
    ok = isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= _MAX_TOKEN_COUNT
    return v if ok else None


def _valid_text(text: str) -> str:
    """Make text encodable as UTF-8 so the record can be hashed and logged.

    JSON escapes can carry UTF-16 surrogates; a pair split across chunks is joined
    back into its character, a lone surrogate becomes U+FFFD.
    """
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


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
