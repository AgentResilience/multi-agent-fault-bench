"""
Application-level fault-injection proxy (TCP).

Sits between the client and an inference server and injects:
  - one-way delay and jitter on every chunk, in both directions (RTT grows by ~2x delay)
  - bandwidth limits, fixed or replayed from a trace (t_s,kbps[,rtt_ms])
  - wall-clock outages, scheduled in seconds from the proxy's start:
      reset      open connections are reset and new ones refused with a reset
      blackhole  a shared gate stops forwarding in both directions on every connection,
                 open (conn_frozen_by_outage) or new (held_in_outage); nothing is
                 closed. When the window ends, blackhole_end decides: "resume" (default)
                 opens the gate, so held bytes flow and held connections go upstream;
                 "reset" resets every stalled connection.
  - event-aligned rules, checked against each connection's attempt (Interface doc 6.3):
      {"rules": [{"id": "r1", "match": {"role": "worker", "attempt": 0},
                  "action": "refuse", "p": 0.3}, ...]}
    match keys (all optional; a value or a list of values): task, role, retry, attempt
    actions:
      refuse                  reset the connection; nothing reaches the server
      blackhole               accept and read, never answer; nothing reaches the server
      delay_first_byte_ms     hold the whole response back by "ms" milliseconds
      reset_after_events      forward "n" content events, then reset
      stall_after_events      forward "n" content events, then go silent (nothing closed)
    A content event is an SSE event whose first choice has non-empty delta.content,
    parsed the same way as the client parses it. Whether a rule fires is
    SHA-256(seed, rule_id, fault_key) < p (mafb.inference.ids.fault_fires), so the same
    attempt gets the same fault on every machine and in any order; the first rule that
    matches and fires is applied. Connections without an X-Fault-Key are never matched.
    rule_fired records the decision. For reset/stall rules exactly one outcome follows:
    conn_reset_by_rule or conn_stalled_by_rule when the cut was applied to a client that
    was still connected, or rule_not_applied with the reason (stream_ended: fewer than n
    content events, not_200, unparseable, client_gone, upstream_failed, outage_reset,
    proxy_stopped or cancelled). The cut follows the n-th event as soon as the client
    has acknowledged it, with no pause; its event records whether that delivery was
    "acknowledged", "unconfirmed" (not within 0.2 s, so the client may not have the
    last event) or "unknown" (no acknowledgement information on this platform), and
    flush_wait_s, the time the cut waited for it.

Every connection is tagged before any fault decision: the proxy reads the request
head (at most 1 s and 64 KiB), takes X-Attempt-ID and X-Fault-Key from it and then
forwards it unchanged. Every event row carries event_id, attempt_id and fault_key, so
analysis joins faults to attempts by attempt ID rather than by time. request_forwarded
marks the first request bytes sent upstream and request_complete the whole request
(head plus Content-Length body); conn_end is the last event of every connection and
summarises how much of the request went up (complete / partial / none / unknown). This relies on one
attempt per connection, which the client guarantees with "Connection: close"; further
requests on a kept-alive connection would share the first one's tags and rule decision.
A client that gives up while held or frozen in a blackhole window never has (the rest
of) its request sent upstream afterwards (client_left_while_held,
request_dropped_client_left, which also records how many bytes had already gone up).
If a connection is cut before its request head is complete, its events keep the tags
from the header lines that did arrive; the tag_source column says how complete they
are. Timestamps use the process's one clock anchor (mafb.inference.clock), and the
outage schedule follows elapsed time, so a wall-clock jump moves neither.

Runs without root, so it works in WSL and in CI. It does not drop individual
packets (TCP retransmits would hide that anyway); use Linux `tc netem` on a real
Linux host for packet-level loss.

Usage:
    python faultproxy.py --listen 127.0.0.1:18080 --target 127.0.0.1:11434 \
        --config faults/outage.json --log results/proxy_events.csv --name edge
"""
import argparse
import asyncio
import csv
import json
try:
    import fcntl
    import termios
except ImportError:                               # Windows: no TIOCOUTQ
    pass
import math
import random
import re
import signal
import socket
import struct
import time
from dataclasses import dataclass

from mafb.inference import clock, ids

LOG_FIELDS = ["epoch_s", "elapsed_s", "event", "conn", "detail",
              "event_id", "attempt_id", "fault_key", "rule_id", "tag_source"]
# tag_source of a connection event: where its attempt_id/fault_key come from.
#   header       the request head was complete and carried at least one of the tags
#   absent       the request head was complete and carried neither (untagged client)
#   partial      the head was not complete yet; the tags shown come from its complete
#                header lines, and either one may still be missing
#   unavailable  no complete tag line had arrived (attribution is unknown, not absent)
# Proxy-wide events (conn -1) leave it empty.
OUTAGE_MODES = ("reset", "blackhole")
BLACKHOLE_ENDS = ("resume", "reset")

HEAD_WAIT_S = 1.0             # how long the proxy waits for the request head
MAX_HEAD = 65536              # request and response heads larger than this are not parsed
FLUSH_WAIT_S = 0.2            # longest wait for the client to acknowledge bytes before a cut
_TAG_VALUE = re.compile(r"[^\x00-\x1f\x7f]{1,1024}")
_FAULT_KEY = re.compile(r"(?P<task>[^/]+)/r(?P<rep>\d+)/(?P<role>[a-z_]+)(?P<retry>\d+)"
                        r"/a(?P<attempt>\d+)")


# ------------------------------------------------------------------ event-aligned rules
ACTIONS = {"refuse": None, "blackhole": None, "delay_first_byte_ms": "ms",
           "reset_after_events": "n", "stall_after_events": "n"}
MATCH_KEYS = {"task": str, "role": str, "retry": int, "attempt": int}


@dataclass(frozen=True)
class Rule:
    id: str
    match: dict               # key -> frozenset of allowed values
    action: str
    value: float              # ms or n; 0 for actions without a parameter
    p: float

    def matches(self, parts):
        return all(parts[key] in allowed for key, allowed in self.match.items())

    def detail(self):
        param = ACTIONS[self.action]
        out = {"action": self.action, "p": self.p}
        if param:
            out[param] = self.value
        return json.dumps(out)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def parse_rules(spec):
    """Validate the "rules" list of a fault config; raise ValueError on any mistake."""
    if not isinstance(spec, list):
        raise ValueError("rules must be a list")
    rules, seen = [], set()
    for k, r in enumerate(spec):
        where = f"rules[{k}]"
        if not isinstance(r, dict):
            raise ValueError(f"{where} must be an object")
        rid, action = r.get("id"), r.get("action")
        if not isinstance(rid, str) or not rid.strip() or rid != rid.strip():
            raise ValueError(f"{where}: id must be a non-empty string")
        if rid in seen:
            raise ValueError(f"{where}: duplicate rule id {rid!r}")
        seen.add(rid)
        if action not in ACTIONS:
            raise ValueError(f"{where}: action must be one of {sorted(ACTIONS)}")
        param = ACTIONS[action]
        allowed = {"id", "match", "action", "p", "_comment"} | ({param} if param else set())
        unknown = set(r) - allowed
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        p = r.get("p")
        if (isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
                or not 0 <= p <= 1):
            raise ValueError(f"{where}: p must be a probability in [0, 1]")
        value = 0
        if param == "ms":
            value = r.get("ms")
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{where}: ms must be a number >= 0")
        elif param == "n":
            value = r.get("n")
            if not _is_int(value) or value < 0:
                raise ValueError(f"{where}: n must be an integer >= 0")
        match = r.get("match", {})
        if not isinstance(match, dict):
            raise ValueError(f"{where}: match must be an object")
        sets = {}
        for key, want in match.items():
            if key not in MATCH_KEYS:
                raise ValueError(f"{where}: unknown match key {key!r}; use {sorted(MATCH_KEYS)}")
            values = want if isinstance(want, list) else [want]
            if MATCH_KEYS[key] is int:
                ok = bool(values) and all(_is_int(v) and v >= 0 for v in values)
                kind = "non-negative integer"
            else:
                ok = bool(values) and all(isinstance(v, str) and v for v in values)
                kind = "non-empty string"
            if not ok:
                raise ValueError(f"{where}: match {key!r} must be a {kind} "
                                 "or a non-empty list of them")
            sets[key] = frozenset(values)
        rules.append(Rule(rid, sets, action, value, float(p)))
    return rules


def fault_key_parts(fault_key):
    """task, role, retry and attempt of a fault key, or None if it has another shape."""
    m = _FAULT_KEY.fullmatch(fault_key or "")
    if not m:
        return None
    return {"task": m["task"], "role": m["role"], "retry": int(m["retry"]),
            "attempt": int(m["attempt"])}


def choose_rule(rules, seed, fault_key):
    """The first rule that matches this attempt and fires, or None."""
    parts = fault_key_parts(fault_key)
    if parts is None:
        return None
    for rule in rules:
        if rule.matches(parts) and ids.fault_fires(seed, rule.id, fault_key, rule.p):
            return rule
    return None


# ------------------------------------------------------------------ request tagging
def parse_tags(head):
    """(attempt_id, fault_key) from the complete header lines of a request head.

    Missing or malformed values come back as "". Only lines that end in CRLF are read,
    so a head cut off by the size or time limit cannot yield a truncated ID."""
    end = head.find(b"\r\n\r\n")
    if end < 0:
        end = max(head.rfind(b"\r\n"), 0)
    found = {}
    for line in head[:end].split(b"\r\n")[1:]:          # [0] is the request line
        name, sep, value = line.partition(b":")
        name = name.strip().lower()
        if not sep or name not in (b"x-attempt-id", b"x-fault-key") or name in found:
            continue
        text = value.strip().decode("latin-1")
        found[name] = text if _TAG_VALUE.fullmatch(text) else ""
    return found.get(b"x-attempt-id", ""), found.get(b"x-fault-key", "")


def tag_state(head):
    """(attempt_id, fault_key, tag_source) for the request head read so far."""
    attempt_id, fault_key = parse_tags(head)
    tagged = bool(attempt_id or fault_key)
    if b"\r\n\r\n" in head:
        return attempt_id, fault_key, "header" if tagged else "absent"
    return attempt_id, fault_key, "partial" if tagged else "unavailable"


async def read_head(reader, progress=None):
    """Read until the end of the request head, 64 KiB or 1 s, whichever comes first.

    progress(bytes so far) is called after every read, so tags from complete header lines
    are known even if the head is interrupted. Returns the bytes read; they are
    forwarded unchanged."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + HEAD_WAIT_S
    buf = b""
    while b"\r\n\r\n" not in buf and len(buf) < MAX_HEAD:
        left = deadline - loop.time()
        if left <= 0:
            break
        try:
            data = await asyncio.wait_for(reader.read(MAX_HEAD - len(buf)), left)
        except (asyncio.TimeoutError, ConnectionError, OSError):
            break
        if not data:
            break
        buf += data
        if progress is not None:
            progress(buf)
    return buf


# ------------------------------------------------------------------ response parsing
class ContentEvents:
    """Finds where the n-th SSE content event ends in a raw HTTP/1.1 response stream.

    Handles chunked and plain bodies. Events are read the way the client reads them:
    data lines are joined with newlines and an event counts as soon as its data is a
    complete JSON object whose first choice has non-empty delta.content. With n = 0
    the cut point is the end of the response head. Responses other than 200, or ones
    that cannot be parsed, never reach the cut point."""

    def __init__(self, n):
        self.n = n
        self.count = 0
        self.done = False
        self.outcome = None          # "stream_ended", "not_200" or "unparseable"
        self._head = b""
        self._in_body = False
        self._chunked = False
        self._chunk_left = 0
        self._chunk_state = "size"
        self._size_line = b""
        self._line = b""
        self._pending = []

    def feed(self, raw):
        """Offset in raw just after the n-th content event, or None if not reached yet."""
        i, end = 0, len(raw)
        while i < end and not self.done:
            if not self._in_body:
                combined = self._head + raw[i:]
                stop = combined.find(b"\r\n\r\n")
                if stop < 0:
                    self._head = combined
                    if len(combined) > MAX_HEAD:
                        self.done, self.outcome = True, "unparseable"
                    return None
                i += stop + 4 - len(self._head)
                lines = combined[:stop].split(b"\r\n")
                parts = lines[0].split()
                status_ok = len(parts) >= 2 and parts[1] == b"200"
                for line in lines[1:]:
                    name, _, value = line.partition(b":")
                    if (name.strip().lower() == b"transfer-encoding"
                            and b"chunked" in value.lower()):
                        self._chunked = True
                self._head, self._in_body = b"", True
                if not status_ok:
                    self.done, self.outcome = True, "not_200"
                    return None
                if self.n == 0:
                    self.done = True
                    return i
            elif not self._chunked:
                return self._body(raw, i, end)
            elif self._chunk_state == "size":
                nl = raw.find(b"\n", i)
                if nl < 0:
                    self._size_line += raw[i:]
                    if len(self._size_line) > 1024:
                        self.done, self.outcome = True, "unparseable"
                    return None
                line, self._size_line = self._size_line + raw[i:nl], b""
                i = nl + 1
                try:
                    size = int(line.split(b";")[0].strip(), 16)
                except ValueError:
                    self.done, self.outcome = True, "unparseable"
                    return None
                if size <= 0:                    # last chunk: the cut point was never reached
                    self.done, self.outcome = True, "stream_ended"
                    return None
                self._chunk_left, self._chunk_state = size, "data"
            elif self._chunk_state == "data":
                take = min(self._chunk_left, end - i)
                cut = self._body(raw, i, i + take)
                if cut is not None:
                    return cut
                i += take
                self._chunk_left -= take
                if self._chunk_left == 0:
                    self._chunk_state = "crlf"
            else:                                 # the CRLF after a chunk's data
                nl = raw.find(b"\n", i)
                if nl < 0:
                    return None
                i, self._chunk_state = nl + 1, "size"
        return None

    def _body(self, raw, start, stop):
        i = start
        while i < stop:
            nl = raw.find(b"\n", i, stop)
            if nl < 0:
                self._line += raw[i:stop]
                if len(self._line) > (1 << 20):
                    self.done, self.outcome = True, "unparseable"
                return None
            line, self._line = (self._line + raw[i:nl]).strip(), b""
            i = nl + 1
            if self._event_line(line):
                self.done = True
                return i
        return None

    def _event_line(self, text):
        """Feed one SSE line; True when it completes the n-th content event."""
        if not text:
            self._pending.clear()                 # blank line: an incomplete event is dropped
            return False
        if text.startswith(b":") or not text.startswith(b"data:"):
            return False
        data = text[5:].strip()
        if data == b"[DONE]" and not self._pending:
            self.done, self.outcome = True, "stream_ended"
            return False
        self._pending.append(data)
        try:
            chunk = json.loads(b"\n".join(self._pending).decode("utf-8"))
        except ValueError:
            return False                          # maybe a multi-line event, so far
        self._pending.clear()
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str) and content:
                self.count += 1
                return self.count >= self.n
        return False


# ------------------------------------------------------------------ fault config
class Faults:
    def __init__(self, cfg, seed):
        self.delay = cfg.get("delay_ms", 0) / 1000
        self.jitter = cfg.get("jitter_ms", 0) / 1000
        self.kbps = cfg.get("bandwidth_kbps")          # None = unlimited
        self.trace = self._load_trace(cfg.get("trace"))
        self.trace_loop = cfg.get("trace_loop", True)
        self.outages = self._expand_outages(cfg.get("outages", []))
        self.mode = cfg.get("outage_mode", "reset")
        self.blackhole_end = cfg.get("blackhole_end", "resume")
        if self.mode not in OUTAGE_MODES:
            raise ValueError(f"outage_mode must be one of {OUTAGE_MODES}")
        if self.blackhole_end not in BLACKHOLE_ENDS:
            raise ValueError(f"blackhole_end must be one of {BLACKHOLE_ENDS}")
        self.rules = parse_rules(cfg.get("rules", []))
        self.seed = seed
        self.rng = random.Random(seed)
        self.perf0 = clock.perf()                        # outages follow elapsed time only

    @staticmethod
    def _load_trace(path):
        if not path:
            return None
        rows = []
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append((float(r["t_s"]),
                             float(r["kbps"]) if r.get("kbps") else None,
                             float(r["rtt_ms"]) if r.get("rtt_ms") else None))
        rows.sort()
        return rows

    @staticmethod
    def _expand_outages(spec):
        """[{start_s, duration_s}] or {first_s, every_s, duration_s, count}."""
        out = []
        for o in spec:
            if "every_s" in o:
                for k in range(int(o.get("count", 1000))):
                    s = o.get("first_s", 0) + k * o["every_s"]
                    out.append((s, s + o["duration_s"]))
            else:
                out.append((o["start_s"], o["start_s"] + o["duration_s"]))
        return sorted(out)

    def elapsed(self):
        return clock.perf() - self.perf0

    def in_outage(self, t=None):
        t = self.elapsed() if t is None else t
        return any(s <= t < e for s, e in self.outages)

    def _trace_point(self, t):
        if not self.trace:
            return None, None
        span = self.trace[-1][0] or 1.0
        if self.trace_loop:
            t = t % span
        point = self.trace[0]
        for row in self.trace:
            if row[0] <= t:
                point = row
            else:
                break
        return point[1], point[2]

    def one_way_delay(self):
        kbps, rtt_ms = self._trace_point(self.elapsed())
        base = rtt_ms / 2000 if rtt_ms is not None else self.delay
        d = base + (self.rng.gauss(0, self.jitter) if self.jitter else 0)
        return max(0.0, d)

    def bandwidth_kbps(self):
        kbps, _ = self._trace_point(self.elapsed())
        return kbps if kbps is not None else self.kbps

    def choose_rule(self, fault_key):
        return choose_rule(self.rules, self.seed, fault_key) if self.rules else None


# ------------------------------------------------------------------ proxy
def _unacknowledged(sock):
    """Bytes the peer has not acknowledged yet (Linux), or None where that is unknown."""
    try:
        return struct.unpack("i", fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ,
                                              b"\0\0\0\0"))[0]
    except (NameError, AttributeError, OSError, ValueError):
        return None


async def flushed(writer):
    """Wait, at most FLUSH_WAIT_S, until everything written to writer has been
    acknowledged by the peer, so a reset that follows loses none of it.

    Returns {"delivery": ..., "flush_wait_s": ...} for the outcome event, where
    delivery is "acknowledged" (confirmed), "unconfirmed" (the wait ran out or the
    connection closed first, so the client may not have the last event), or "unknown"
    (handed to the kernel, but this platform cannot tell whether it was acknowledged)."""
    transport = writer.transport
    sock = writer.get_extra_info("socket")
    start = time.monotonic()
    delivery = "unconfirmed"
    while time.monotonic() - start < FLUSH_WAIT_S and not transport.is_closing():
        if not transport.get_write_buffer_size():
            pending = _unacknowledged(sock) if sock is not None else None
            if pending is None:
                delivery = "unknown"
                break
            if pending == 0:
                delivery = "acknowledged"
                break
        await asyncio.sleep(0.0005)
    return {"delivery": delivery, "flush_wait_s": round(time.monotonic() - start, 6)}


def hard_reset(writer):
    """Close with a TCP reset (RST) rather than a FIN, discarding anything unsent."""
    if writer is None:
        return
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except OSError:
            pass
    writer.transport.abort()


class Conn:
    def __init__(self, cid, cwriter):
        self.cid = cid
        self.cwriter = cwriter
        self.swriter = None
        self.tasks = []
        self.client_gone = asyncio.Event()       # the client closed its side or went away
        self.down_delay = 0.0                    # delay_first_byte_ms, in seconds
        self.counter = None                      # ContentEvents for reset/stall rules
        self.cut_action = None                   # "reset" or "stall"
        self.cut_done = False
        self.not_applied_reason = None
        self.up_bytes = 0                        # request bytes forwarded upstream
        self.request = {}                        # request size tracking (track_request)
        self.admitted = False                    # past the outage checks and rules
        self.forwarded = False
        self.killed = False
        self.kill_reason = "connection_reset"    # outage_reset / proxy_stopped when known


_CUT = object()


class Proxy:
    def __init__(self, listen, target, faults, log_path, name="proxy"):
        self.listen_host, self.listen_port = listen
        self.target = target
        self.f = faults
        self.name = name
        self.conns = {}
        self.handlers = set()                     # running handle() tasks
        self.tags = {}
        self.next_id = 0
        self.seq = 0
        self.gate = None                          # set = forwarding allowed
        self.log_file = open(log_path, "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(LOG_FIELDS)
        self.event("proxy_start", -1, json.dumps({"target": f"{target[0]}:{target[1]}",
                                                  "name": name, "seed": faults.seed,
                                                  "clock_anchor": clock.anchor_string()}))

    def event(self, name, conn, detail="", rule_id=""):
        self.seq += 1
        attempt_id, fault_key, source = self.tags.get(
            conn, ("", "", "" if conn == -1 else "unavailable"))
        self.log.writerow([f"{clock.now():.6f}", f"{self.f.elapsed():.6f}", name, conn, detail,
                           f"{self.name}:{self.seq}", attempt_id, fault_key, rule_id, source])
        self.log_file.flush()

    async def pump(self, conn, reader, writer, direction, first=b""):
        """Copy bytes, holding each chunk for delay+jitter and bandwidth, in order.

        Reading and delayed writing run concurrently: every chunk is stamped when it
        arrives and released at arrival + delay, so a constant delay shifts the whole
        stream without bunching tokens together. Writing waits while the blackhole gate
        is closed. Downstream, a reset/stall rule cuts the stream after its n-th
        content event."""
        queue = asyncio.Queue()
        up = direction == "up"
        extra = 0.0 if up else conn.down_delay
        counter = None if up else conn.counter

        async def read_side():
            link_free = release = time.monotonic()

            async def put(data):
                nonlocal link_free, release
                now = time.monotonic()
                release = max(release, now + self.f.one_way_delay() + extra)  # keep order
                kbps = self.f.bandwidth_kbps()
                if kbps:
                    link_free = max(link_free, release) + len(data) * 8 / (kbps * 1000)
                    release = link_free
                if counter is not None and not counter.done:
                    cut = counter.feed(data)
                    if cut is not None:
                        if cut:
                            await queue.put((release, data[:cut]))
                        await queue.put((release, _CUT))
                        return False
                await queue.put((release, data))
                return True

            try:
                if first and not await put(first):
                    return
                while True:
                    data = await reader.read(65536)
                    if not data or not await put(data):
                        break
            except (ConnectionError, OSError, asyncio.CancelledError):
                pass
            finally:
                await queue.put((None, None))
                if up:
                    conn.client_gone.set()

        async def write_side():
            while True:
                release, data = await queue.get()
                if data is None:
                    break
                wait = release - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                await self.gate.wait()            # blackhole window: hold, never close
                if conn.killed:
                    break
                if up and conn.client_gone.is_set():
                    # The client has gone (e.g. it gave up while frozen): its queued request
                    # bytes would only load the server, so they are dropped, not forwarded.
                    queued = len(data) if isinstance(data, bytes) else 0
                    while not queue.empty():
                        _, rest = queue.get_nowait()
                        queued += len(rest) if isinstance(rest, bytes) else 0
                    if queued:
                        self.event("request_dropped_client_left", conn.cid, json.dumps(
                            {"queued_bytes": queued, "forwarded_bytes": conn.up_bytes}))
                    break
                if data is _CUT:
                    await self.cut(conn)
                    break
                writer.write(data)
                await writer.drain()
                if up:
                    conn.up_bytes += len(data)
                if up and not conn.forwarded:
                    conn.forwarded = True
                    self.event("request_forwarded", conn.cid)
                if up:
                    self.track_request(conn, data)

        rtask = asyncio.create_task(read_side())
        try:
            await write_side()
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            rtask.cancel()
            if counter is not None and not conn.cut_done:
                # Every reset/stall rule_fired ends in exactly one of conn_reset_by_rule,
                # conn_stalled_by_rule or rule_not_applied (with the reason).
                conn.cut_done = True
                # What the response showed comes first: a client that closes right after
                # [DONE] is not a reason the rule was skipped.
                reason = (conn.kill_reason if conn.killed else
                          counter.outcome or
                          ("client_gone" if conn.client_gone.is_set() else "stream_ended"))
                self.event("rule_not_applied", conn.cid, json.dumps(
                    {"reason": reason, "content_events": counter.count}))
            try:
                writer.close()
            except Exception:
                pass

    def track_request(self, conn, data):
        """Log request_complete once the whole request (head + Content-Length body) has
        gone upstream; request_forwarded alone only says that its first bytes did."""
        if conn.request.get("total") is None and not conn.request.get("unknown"):
            head = conn.request.setdefault("head", bytearray())
            head += data[:MAX_HEAD + 4 - len(head)]
            end = head.find(b"\r\n\r\n")
            if end < 0:
                if len(head) > MAX_HEAD:
                    conn.request["unknown"] = "head too large"
                return
            length = 0
            for line in bytes(head[:end]).split(b"\r\n")[1:]:
                name, _, value = line.partition(b":")
                name = name.strip().lower()
                if name == b"transfer-encoding":
                    conn.request["unknown"] = "chunked request body"
                    return
                if name == b"content-length":
                    try:
                        length = int(value.strip())
                    except ValueError:
                        conn.request["unknown"] = "bad Content-Length"
                        return
            conn.request["total"] = end + 4 + length
            del conn.request["head"]
        total = conn.request.get("total")
        if total is not None and not conn.request.get("complete") and conn.up_bytes >= total:
            conn.request["complete"] = True
            self.event("request_complete", conn.cid, json.dumps({"bytes": total}))

    async def cut(self, conn):
        """Apply a reset/stall rule once the n-th content event has been forwarded.

        No artificial pause: the reset follows as soon as the client has acknowledged the
        forwarded bytes (a reset discards unsent ones; acknowledged ones stay readable).
        The outcome event says whether that delivery was confirmed and how long the
        wait took. If the client has already gone, the rule is logged as not applied.
        Exactly one outcome is logged, also if the proxy cancels this while waiting."""
        count = conn.counter.count
        try:
            flush = await flushed(conn.cwriter)
        except asyncio.CancelledError:
            if not conn.cut_done:
                conn.cut_done = True
                self.event("rule_not_applied", conn.cid, json.dumps(
                    {"reason": conn.kill_reason if conn.killed else "cancelled",
                     "content_events": count}))
            raise
        conn.cut_done = True
        if conn.client_gone.is_set() or conn.cwriter.transport.is_closing():
            self.event("rule_not_applied", conn.cid, json.dumps(
                {"reason": "client_gone", "content_events": count, **flush}))
            return
        if conn.cut_action == "reset":
            self.event("conn_reset_by_rule", conn.cid,
                       json.dumps({"content_events": count, **flush}))
            conn.killed = True
            hard_reset(conn.cwriter)
            hard_reset(conn.swriter)
        else:
            self.event("conn_stalled_by_rule", conn.cid,
                       json.dumps({"content_events": count, **flush}))
            await conn.client_gone.wait()         # silent until the client gives up

    async def wait_gate(self, conn, creader):
        """Hold a new connection while the blackhole gate is closed.

        Returns the bytes the client sent meanwhile, to forward after the head, or None
        when the connection must not go upstream: it was reset by the outage, or the
        client gave up while held (its request would only load the server)."""
        more, left = bytearray(), asyncio.Event()

        async def watch():
            try:
                while True:
                    data = await creader.read(65536)
                    if not data:
                        break
                    more.extend(data)
            except (ConnectionError, OSError):
                pass
            left.set()

        tasks = [asyncio.create_task(watch()), asyncio.create_task(self.gate.wait()),
                 asyncio.create_task(left.wait())]
        try:
            await asyncio.wait(tasks[1:], return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
        if conn.killed or conn.cwriter.transport.is_closing():
            return None
        if left.is_set():
            self.event("client_left_while_held", conn.cid)
            return None
        return bytes(more)

    @staticmethod
    async def swallow(creader):
        """Read and drop the client's bytes, answering nothing, until the client leaves."""
        try:
            while await creader.read(65536):
                pass
        except (ConnectionError, OSError):
            pass

    async def handle(self, creader, cwriter):
        cid = self.next_id
        self.next_id += 1
        conn = Conn(cid, cwriter)
        self.conns[cid] = conn
        task = asyncio.current_task()
        self.handlers.add(task)
        try:
            await self._serve(conn, creader)
        finally:
            self.handlers.discard(task)
            if conn.counter is not None and not conn.cut_done:   # pumps never ran
                conn.cut_done = True
                reason = conn.not_applied_reason or (
                    conn.kill_reason if conn.killed else "client_gone")
                self.event("rule_not_applied", cid, json.dumps(
                    {"reason": reason, "content_events": conn.counter.count}))
            if not cwriter.transport.is_closing():
                cwriter.close()                   # every path ends with the client closed
            # The last event of every connection: its presence tells the join that the
            # connection's evidence is complete (not cut off by a truncated log).
            total = conn.request.get("total")
            self.event("conn_end", cid, json.dumps({
                "request_bytes_forwarded": conn.up_bytes,
                "request_bytes": total,
                "request": ("complete" if conn.request.get("complete") else
                            "unknown" if conn.request.get("unknown") or (
                                total is None and conn.up_bytes) else
                            "partial" if conn.up_bytes else "none")}))
            self.conns.pop(cid, None)
            self.tags.pop(cid, None)

    async def _serve(self, conn, creader):
        cid, cwriter = conn.cid, conn.cwriter
        def progress(buf):                        # tags as soon as their lines are complete
            self.tags[cid] = tag_state(buf)

        self.tags[cid] = tag_state(b"")
        head = await read_head(creader, progress)  # tag first: before any fault decision
        self.tags[cid] = tag_state(head)
        fault_key = self.tags[cid][1]
        if conn.killed:                           # reset by an outage while being tagged
            return

        if self.f.mode == "reset" and self.f.in_outage():
            self.event("refused_in_outage", cid, "reset")
            conn.killed = True
            hard_reset(cwriter)
            return
        if not self.gate.is_set():
            self.event("held_in_outage", cid, "blackhole")
            more = await self.wait_gate(conn, creader)
            if more is None:
                return
            head += more

        rule = self.f.choose_rule(fault_key)
        if rule is not None:
            self.event("rule_fired", cid, rule.detail(), rule_id=rule.id)
            if rule.action == "refuse":
                conn.killed = True
                hard_reset(cwriter)
                return
            if rule.action == "blackhole":
                await self.swallow(creader)
                self.event("conn_close", cid)
                return
            if rule.action == "delay_first_byte_ms":
                conn.down_delay = rule.value / 1000
            else:
                conn.counter = ContentEvents(int(rule.value))
                conn.cut_action = "reset" if rule.action == "reset_after_events" else "stall"

        conn.admitted = True
        try:
            sreader, swriter = await asyncio.open_connection(*self.target)
        except OSError as e:
            self.event("upstream_connect_failed", cid, str(e))
            conn.not_applied_reason = "upstream_failed"
            hard_reset(cwriter)
            return
        if conn.killed or cwriter.transport.is_closing():
            hard_reset(swriter)
            return
        conn.swriter = swriter
        self.event("conn_open", cid)
        conn.tasks = [asyncio.create_task(self.pump(conn, creader, swriter, "up", head)),
                      asyncio.create_task(self.pump(conn, sreader, cwriter, "down"))]
        await asyncio.gather(*conn.tasks, return_exceptions=True)
        self.event("conn_close", cid)

    def cut_all(self):
        for cid, conn in list(self.conns.items()):
            if conn.killed:
                continue
            conn.killed, conn.kill_reason = True, "outage_reset"
            for t in conn.tasks:
                t.cancel()
            hard_reset(conn.cwriter)
            hard_reset(conn.swriter)
            self.event("conn_reset_by_outage", cid)

    async def outage_clock(self):
        for s, e in self.f.outages:
            now = self.f.elapsed()
            if e <= now:
                continue
            if s > now:
                await asyncio.sleep(s - now)
            window = json.dumps({"start_s": s, "end_s": e, "mode": self.f.mode})
            self.event("outage_start", -1, window)
            if self.f.mode == "reset":
                self.cut_all()
            else:
                self.gate.clear()
                for cid, conn in list(self.conns.items()):   # in flight: frozen, not closed
                    if conn.admitted and not conn.killed:
                        self.event("conn_frozen_by_outage", cid)
            await asyncio.sleep(max(0, e - self.f.elapsed()))
            if self.f.mode == "blackhole":
                if self.f.blackhole_end == "reset":
                    self.cut_all()
                self.gate.set()
            self.event("outage_end", -1, window)

    async def run(self, stop=None, ready=None, quiet=False):
        """Serve until stop is set (SIGINT/SIGTERM when stop is None)."""
        self.gate = asyncio.Event()
        self.gate.set()
        server = await asyncio.start_server(self.handle, self.listen_host, self.listen_port)
        self.listen_port = server.sockets[0].getsockname()[1]
        clock_task = asyncio.create_task(self.outage_clock())
        if stop is None:
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, stop.set)
        if not quiet:
            print(f"faultproxy listening on {self.listen_host}:{self.listen_port} -> "
                  f"{self.target[0]}:{self.target[1]}", flush=True)
        if ready is not None:
            ready()
        async with server:
            await stop.wait()
            server.close()                        # no new connections
            for _ in range(50):                   # up to 0.5 s for open ones to log their close
                if not self.conns:
                    break
                await asyncio.sleep(0.01)
            # Held, stalled or blackholed connections never end by themselves, and the
            # server would wait for them (Python 3.12+), so reset what is left.
            for cid, conn in list(self.conns.items()):
                conn.killed, conn.kill_reason = True, "proxy_stopped"
                for t in conn.tasks:
                    t.cancel()
                hard_reset(conn.cwriter)
                hard_reset(conn.swriter)
                self.event("conn_reset_by_proxy_stop", cid)
            self.gate.set()                       # wake connections held at the gate
            for _ in range(50):
                if not self.conns:
                    break
                await asyncio.sleep(0.01)
            # Anything still running (e.g. a connection accepted while stopping) is
            # cancelled and awaited, so every client socket is closed before the loop ends.
            pending = list(self.handlers)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        clock_task.cancel()
        self.event("proxy_stop", -1)
        self.log_file.close()


def hostport(s):
    h, p = s.rsplit(":", 1)
    return h, int(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:18080")
    ap.add_argument("--target", required=True, help="host:port of the real server")
    ap.add_argument("--config", help="JSON fault config; omit for a transparent proxy")
    ap.add_argument("--log", default="proxy_events.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", help="prefix of event IDs, e.g. edge or cloud; must be unique "
                    "among the proxies of a run (default: proxy<listen port>)")
    args = ap.parse_args()
    name = args.name or f"proxy{hostport(args.listen)[1]}"
    cfg = json.load(open(args.config)) if args.config else {}
    try:
        faults = Faults(cfg, args.seed)
    except ValueError as e:
        raise SystemExit(f"invalid fault config {args.config}: {e}")
    asyncio.run(Proxy(hostport(args.listen), hostport(args.target),
                      faults, args.log, name).run())


if __name__ == "__main__":
    main()
