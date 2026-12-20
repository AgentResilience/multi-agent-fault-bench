"""faultproxy.py: attempt tagging, the blackhole gate and event-aligned rules.

Interface doc sections 6.1 to 6.3. The integration tests run the real proxy in a
thread between the real client and the fake OpenAI server, then read its event log.
"""

import asyncio
import csv
import json
import os
import random
import socket
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_inference_types import check_invariants     # also puts the repo on sys.path

import faultproxy
from fake_openai_server import FakeOpenAIServer
from mafb.inference import (EdgeFirst, Endpoint, Limits, OpenAIStreamClient, Single,
                            StepContext, clock, ids)
from mafb.validate import validate_record

MSGS = [{"role": "user", "content": "What is 12 + 6?"}]
NO_WATCHDOGS = Limits(ttft_deadline_s=None, stream_idle_s=None, read_timeout_s=10)


def ctx(role="worker", k=0, task="t1"):
    wf = ids.workflow_id("run", task, 0)
    return StepContext("run", wf, task, ids.step_id(wf, role, k), role)


class RunningProxy:
    """faultproxy.Proxy on a free port, in its own thread and event loop."""

    def __init__(self, target_port, cfg=None, seed=0, name="edge"):
        self._tmp = TemporaryDirectory()
        self.log = Path(self._tmp.name) / "events.csv"
        self.proxy = faultproxy.Proxy(("127.0.0.1", 0), ("127.0.0.1", target_port),
                                      faultproxy.Faults(cfg or {}, seed), str(self.log), name)
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._main, daemon=True)

    def _main(self):
        asyncio.set_event_loop(self._loop)
        self._stop = asyncio.Event()
        self._loop.run_until_complete(self.proxy.run(self._stop, ready=self._ready.set,
                                                     quiet=True))

    def __enter__(self):
        self._thread.start()
        self._ready.wait(5)
        self.port = self.proxy.listen_port
        self.url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        return self

    def __exit__(self, *exc):
        self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)
        if self._thread.is_alive():
            raise AssertionError("the proxy did not stop within 5 s")
        self._loop.close()
        self._final = self.events()           # the complete log, kept after cleanup
        self._tmp.cleanup()

    def events(self):
        if hasattr(self, "_final"):
            return self._final
        with open(self.log, newline="") as f:
            return list(csv.DictReader(f))

    def named(self, name):
        return [e for e in self.events() if e["event"] == name]


def request_bytes(attempt_id="", fault_key=""):
    body = json.dumps({"model": "m", "messages": MSGS, "stream": True}).encode()
    head = ["POST /v1/chat/completions HTTP/1.1", "Host: x", "Connection: close",
            "Content-Type: application/json", f"Content-Length: {len(body)}"]
    if attempt_id:
        head.append(f"X-Attempt-ID: {attempt_id}")
    if fault_key:
        head.append(f"X-Fault-Key: {fault_key}")
    return ("\r\n".join(head) + "\r\n\r\n").encode() + body


def read_all(sock):
    """Bytes until the peer closes; raises ConnectionResetError on a reset."""
    out = b""
    while True:
        data = sock.recv(65536)
        if not data:
            return out
        out += data


# ---------------------------------------------------------------------------- units
class TestTags(unittest.TestCase):

    def test_reads_both_headers_case_insensitively(self):
        head = b"POST / HTTP/1.1\r\nx-attempt-id: run/t1/r0/worker0/a0\r\n" \
               b"X-FAULT-KEY:  t1/r0/worker0/a0 \r\n\r\n{}"
        self.assertEqual(faultproxy.parse_tags(head),
                         ("run/t1/r0/worker0/a0", "t1/r0/worker0/a0"))

    def test_missing_cut_off_or_malformed_values_are_empty(self):
        self.assertEqual(faultproxy.parse_tags(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n"), ("", ""))
        self.assertEqual(faultproxy.parse_tags(b""), ("", ""))
        # The head was cut off in the middle of the X-Fault-Key line: never half an ID.
        self.assertEqual(faultproxy.parse_tags(
            b"POST / HTTP/1.1\r\nX-Attempt-ID: a/b\r\nX-Fault-Key: t1/r0/wor"), ("a/b", ""))
        self.assertEqual(faultproxy.parse_tags(
            b"POST / HTTP/1.1\r\nX-Attempt-ID: a\x01b\r\n\r\n"), ("", ""))
        # Only the first of repeated headers counts.
        self.assertEqual(faultproxy.parse_tags(
            b"POST / HTTP/1.1\r\nX-Fault-Key: k1\r\nX-Fault-Key: k2\r\n\r\n"), ("", "k1"))


class TestRules(unittest.TestCase):

    def rules(self, *spec):
        return faultproxy.parse_rules(list(spec))

    def test_fault_key_parts(self):
        self.assertEqual(faultproxy.fault_key_parts("gsm8k-0007/r2/checker1/a3"),
                         {"task": "gsm8k-0007", "role": "checker", "retry": 1, "attempt": 3})
        for bad in ("", "run/t1/r0/worker0/a0", "t1/r0/worker/a0", "t1/r0/worker0"):
            self.assertIsNone(faultproxy.fault_key_parts(bad), bad)

    def test_matching(self):
        r1, r2 = self.rules({"id": "r1", "match": {"role": "worker", "attempt": 0},
                             "action": "refuse", "p": 1},
                            {"id": "r2", "match": {"role": ["checker", "planner"]},
                             "action": "blackhole", "p": 1})
        choose = lambda key: faultproxy.choose_rule([r1, r2], 0, key)
        self.assertIs(choose("t1/r0/worker0/a0"), r1)
        self.assertIsNone(choose("t1/r0/worker0/a1"))
        self.assertIs(choose("t1/r0/checker2/a1"), r2)
        self.assertIs(choose("t9/r1/planner0/a0"), r2)
        self.assertIsNone(choose(""))
        self.assertIsNone(choose("not a fault key"))

    def test_firing_is_the_shared_seeded_decision(self):
        # Same function as the client side (mafb.inference.ids), so every machine and
        # every run order picks the same attempts.
        rule, = self.rules({"id": "r1", "action": "refuse", "p": 0.3})
        keys = [f"t{n}/r0/worker0/a0" for n in range(2000)]
        fired = [k for k in keys if faultproxy.choose_rule([rule], 7, k)]
        self.assertEqual(fired, [k for k in keys if ids.fault_fires(7, "r1", k, 0.3)])
        self.assertAlmostEqual(len(fired) / len(keys), 0.3, delta=0.05)
        shuffled = random.Random(1).sample(keys, len(keys))
        self.assertEqual(sorted(k for k in shuffled if faultproxy.choose_rule([rule], 7, k)),
                         sorted(fired))
        other_seed = [k for k in keys if faultproxy.choose_rule([rule], 8, k)]
        self.assertNotEqual(fired, other_seed)

    def test_first_rule_that_fires_wins(self):
        never, always, later = self.rules({"id": "a", "action": "refuse", "p": 0},
                                          {"id": "b", "action": "blackhole", "p": 1},
                                          {"id": "c", "action": "refuse", "p": 1})
        self.assertIs(faultproxy.choose_rule([never, always, later], 0, "t/r0/worker0/a0"),
                      always)

    def test_invalid_configs_are_rejected(self):
        bad = [
            "not a list",
            [{"action": "refuse", "p": 1}],                                  # no id
            [{"id": "r", "action": "refuse", "p": 1}] * 2,                   # duplicate
            [{"id": "r", "action": "explode", "p": 1}],
            [{"id": "r", "action": "refuse"}],                               # no p
            [{"id": "r", "action": "refuse", "p": 1.5}],
            [{"id": "r", "action": "refuse", "p": True}],
            [{"id": "r", "action": "refuse", "p": 1, "n": 2}],               # stray param
            [{"id": "r", "action": "reset_after_events", "p": 1}],           # no n
            [{"id": "r", "action": "reset_after_events", "n": -1, "p": 1}],
            [{"id": "r", "action": "stall_after_events", "n": 2.5, "p": 1}],
            [{"id": "r", "action": "delay_first_byte_ms", "ms": -5, "p": 1}],
            [{"id": "r", "action": "refuse", "p": 1, "match": {"agent": "x"}}],
            [{"id": "r", "action": "refuse", "p": 1, "match": {"attempt": "0"}}],
            [{"id": "r", "action": "refuse", "p": 1, "match": {"role": []}}],
            [{"id": "r", "action": "refuse", "p": 1, "match": {"retry": True}}],
        ]
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                faultproxy.parse_rules(spec)
        for cfg in ({"outage_mode": "drop"}, {"blackhole_end": "maybe"}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                faultproxy.Faults(cfg, 0)

    def test_valid_config(self):
        rules = faultproxy.Faults({"rules": [
            {"id": "r1", "match": {"role": "worker", "attempt": 0}, "action": "refuse", "p": 0.3},
            {"id": "r2", "match": {"role": "checker"}, "action": "reset_after_events",
             "n": 20, "p": 0.3, "_comment": "illustration from the Interface doc"},
            {"id": "r3", "action": "delay_first_byte_ms", "ms": 250, "p": 1},
        ]}, 0).rules
        self.assertEqual([r.id for r in rules], ["r1", "r2", "r3"])
        self.assertEqual(json.loads(rules[1].detail()),
                         {"action": "reset_after_events", "p": 0.3, "n": 20})

    def test_shipped_fault_configs_are_valid(self):
        root = Path(__file__).resolve().parent.parent
        here = os.getcwd()
        os.chdir(root)                       # trace paths are relative to the repo root
        try:
            for path in sorted((root / "faults").glob("*.json")):
                with self.subTest(path=path.name):
                    faultproxy.Faults(json.loads(path.read_text()), 0)
        finally:
            os.chdir(here)


def sse_response(events, chunked=True, status=200, per_chunk=1):
    """A raw HTTP response and, per content event, the offset where it is complete."""
    head = (f"HTTP/1.1 {status} OK\r\nContent-Type: text/event-stream\r\n"
            + ("Transfer-Encoding: chunked\r\n" if chunked else "") + "\r\n").encode()
    raw, ends = bytearray(head), []
    groups = [events[i:i + per_chunk] for i in range(0, len(events), per_chunk)]
    for group in groups:
        body, marks = b"", []
        for item in group:
            data, is_content = item[0], item[1]
            if is_content:
                marks.append(len(body) + item[2])
            body += data
        start = len(raw) + (len(f"{len(body):x}\r\n") if chunked else 0)
        ends += [start + m for m in marks]
        raw += (f"{len(body):x}\r\n".encode() + body + b"\r\n") if chunked else body
    if chunked:
        raw += b"0\r\n\r\n"
    return bytes(raw), ends, len(head)


def event(content=None, role=None, multiline=False, blank=True, crlf=False):
    delta = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    text = json.dumps({"choices": [{"index": 0, "delta": delta}]}, indent=1 if multiline else None)
    nl = "\r\n" if crlf else "\n"
    data = "".join(f"data: {line}{nl}" for line in text.split("\n")).encode()
    # The event counts once its last data line is complete, as in the client; the cut
    # point is right after that line, before any blank line.
    return data + (nl.encode() if blank else b""), bool(content), len(data)


class TestContentEvents(unittest.TestCase):

    def cut_at(self, raw, n, sizes):
        counter, pos = faultproxy.ContentEvents(n), 0
        for size in sizes:
            piece = raw[pos:pos + size]
            cut = counter.feed(piece)
            if cut is not None:
                return pos + cut
            pos += size
            if pos >= len(raw):
                return None
        return None

    def splits(self, raw, seed):
        rng = random.Random(seed)
        yield [len(raw)]
        yield [1] * len(raw)
        for _ in range(20):
            out, left = [], len(raw)
            while left > 0:
                out.append(min(left, rng.randint(1, 40)))
                left -= out[-1]
            yield out

    def check(self, events, **kw):
        raw, ends, head_len = sse_response(events, **kw)
        for n in range(len(ends) + 2):
            want = head_len if n == 0 else (ends[n - 1] if n <= len(ends) else None)
            for k, sizes in enumerate(self.splits(raw, n)):
                with self.subTest(n=n, split=k, **kw):
                    self.assertEqual(self.cut_at(raw, n, sizes), want)

    def stream(self, **style):
        return ([event(content="", role="assistant", **style)]
                + [event(content=w, **style) for w in ("Hel", "lo", " wor", "ld")]
                + [event(**style), (b'data: {"choices": [], "usage": {"x": 1}}\n\n', False),
                   (b": keep-alive comment\n\n", False), (b"data: [DONE]\n\n", False)])

    def test_cut_points_in_every_framing(self):
        self.check(self.stream())
        self.check(self.stream(), per_chunk=3)
        self.check(self.stream(), chunked=False)
        self.check(self.stream(multiline=True))
        self.check(self.stream(blank=False))
        self.check(self.stream(crlf=True))

    def test_the_end_of_the_response_is_recognised(self):
        # [DONE] or the last chunk ends the response before n was reached, so the proxy
        # can say "stream_ended" even if the client closes at the same moment.
        for chunked in (True, False):
            raw, ends, _ = sse_response(self.stream(), chunked=chunked)
            for sizes in self.splits(raw, 3):
                with self.subTest(chunked=chunked, sizes=len(sizes)):
                    counter = faultproxy.ContentEvents(50)
                    pos = 0
                    for size in sizes:
                        self.assertIsNone(counter.feed(raw[pos:pos + size]))
                        pos += size
                    self.assertEqual((counter.count, counter.outcome), (len(ends), "stream_ended"))
        counter = faultproxy.ContentEvents(50)
        counter.feed(sse_response(self.stream()[:3])[0][:-5])       # cut short, no [DONE]
        self.assertIsNone(counter.outcome)

    def test_non_200_and_unparseable_streams_never_cut(self):
        raw, _, _ = sse_response(self.stream(), status=503)
        self.assertIsNone(self.cut_at(raw, 0, [len(raw)]))
        self.assertIsNone(self.cut_at(raw, 1, [len(raw)]))
        garbage = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\ndata: x\r\n"
        self.assertIsNone(self.cut_at(garbage, 1, [len(garbage)]))


# ---------------------------------------------------------------------- integration
class ProxyTest(unittest.TestCase):

    def setUp(self):
        self.server = FakeOpenAIServer(getattr(self, "SCRIPTS", {}))
        self.server.__enter__()

    def tearDown(self):
        self.server.__exit__(None, None, None)

    def complete(self, proxy, limits=NO_WATCHDOGS, context=None, policy=None):
        policy = policy or Single(Endpoint("edge_cpu", proxy.url, "m"))
        res = OpenAIStreamClient().complete(MSGS, context or ctx(), policy, limits)
        check_invariants(self, res.attempts)
        for a in res.attempts:
            self.assertEqual(validate_record("attempt", a.to_dict()), [])
        return res


class TestTagging(ProxyTest):

    def test_every_event_of_a_connection_carries_its_attempt(self):
        with RunningProxy(self.server.port) as proxy:
            res = self.complete(proxy)
        events = proxy.events()
        a, = res.attempts
        self.assertEqual(a.status, "ok")
        conn = [e for e in events if e["conn"] != "-1"]
        self.assertEqual([e["event"] for e in conn],
                         ["conn_open", "request_forwarded", "request_complete", "conn_close",
                          "conn_end"])
        size = len(self.server.requests[0][1]) and json.loads(conn[2]["detail"])["bytes"]
        self.assertEqual(json.loads(conn[-1]["detail"]),
                         {"request_bytes_forwarded": size, "request_bytes": size,
                          "request": "complete"})
        for e in conn:
            self.assertEqual((e["attempt_id"], e["fault_key"], e["tag_source"]),
                             (a.attempt_id, a.fault_key, "header"))
        self.assertTrue(all(e["tag_source"] == "" for e in events if e["conn"] == "-1"))
        ids_ = [e["event_id"] for e in events]
        self.assertEqual(len(ids_), len(set(ids_)))
        self.assertTrue(all(i.startswith("edge:") for i in ids_))
        # The headers reach the server unchanged.
        headers, _ = self.server.requests[0]
        self.assertEqual(headers["x-attempt-id"], a.attempt_id)
        self.assertEqual(headers["x-fault-key"], a.fault_key)
        # Same timeline as the attempt (one clock anchor per process).
        fwd = float(conn[1]["epoch_s"])
        self.assertTrue(a.t_start - 1e-3 <= fwd <= a.t_end + 1e-3)

    def test_a_slow_request_head_is_forwarded_untagged(self):
        # The proxy waits at most 1 s for the head, so a slow client is never blocked.
        with RunningProxy(self.server.port,
                          {"rules": [{"id": "all", "action": "refuse", "p": 1}]}) as proxy:
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                time.sleep(1.2)
                s.sendall(request_bytes("run/t1/r0/worker0/a0", "t1/r0/worker0/a0"))
                reply = read_all(s)
        events = proxy.events()
        self.assertTrue(reply.startswith(b"HTTP/1.1 200"), reply[:80])
        self.assertEqual(self.server.requests[0][0]["x-attempt-id"], "run/t1/r0/worker0/a0")
        opened, = [e for e in events if e["event"] == "conn_open"]
        self.assertEqual((opened["attempt_id"], opened["fault_key"], opened["tag_source"]),
                         ("", "", "unavailable"))
        self.assertEqual([e for e in events if e["event"] == "rule_fired"], [])


    def test_tags_survive_an_interrupted_head(self):
        # Complete tag lines have arrived but not the end of the head when the outage
        # resets the connection: the reset is still attributed, marked as partial.
        cfg = {"outages": [{"start_s": 0.3, "duration_s": 0.4}], "outage_mode": "reset"}
        with RunningProxy(self.server.port, cfg) as proxy:
            partial = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
            partial.sendall(b"POST /v1/chat/completions HTTP/1.1\r\n"
                            b"X-Attempt-ID: run/t1/r0/worker0/a0\r\n"
                            b"X-Fault-Key: t1/r0/worker0/a0\r\nContent-Le")
            silent = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
            silent.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nX-Attempt-ID: run/t2")
            time.sleep(0.5)
            partial.close()
            silent.close()
        resets = {e["conn"]: e for e in proxy.named("conn_reset_by_outage")}
        self.assertEqual(len(resets), 2)
        got = sorted((e["attempt_id"], e["fault_key"], e["tag_source"]) for e in resets.values())
        self.assertEqual(got, [("", "", "unavailable"),
                               ("run/t1/r0/worker0/a0", "t1/r0/worker0/a0", "partial")])

    def test_a_fault_key_alone_is_partial_or_header(self):
        self.assertEqual(faultproxy.tag_state(b"POST / HTTP/1.1\r\nX-Fault-Key: t1/r0/worker0/a0"
                                              b"\r\nX-Attempt-ID: run/t1/r0/wor"),
                         ("", "t1/r0/worker0/a0", "partial"))
        self.assertEqual(faultproxy.tag_state(b"POST / HTTP/1.1\r\nX-Fault-Key: k\r\n\r\n"),
                         ("", "k", "header"))
        self.assertEqual(faultproxy.tag_state(b"POST / HTTP/1.1\r\nHost: x\r\n"),
                         ("", "", "unavailable"))
        self.assertEqual(faultproxy.tag_state(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n"),
                         ("", "", "absent"))

    def test_untagged_client_is_marked_absent(self):
        with RunningProxy(self.server.port) as proxy:
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                s.sendall(request_bytes())
                read_all(s)
        opened, = proxy.named("conn_open")
        self.assertEqual((opened["attempt_id"], opened["tag_source"]), ("", "absent"))


class TestRuleActions(ProxyTest):
    SCRIPTS = {"*": {"chunks": ["one ", "two ", "three ", "four ", "five"], "gap": 0.05}}

    def rule(self, action, p=1, match=None, **param):
        return {"rules": [{"id": "r1", "match": match or {"role": "worker", "attempt": 0},
                           "action": action, "p": p, **param}]}

    def fired(self, proxy, attempt):
        fired, = proxy.named("rule_fired")
        self.assertEqual((fired["rule_id"], fired["attempt_id"], fired["fault_key"]),
                         ("r1", attempt.attempt_id, attempt.fault_key))
        return fired

    def test_refuse(self):
        with RunningProxy(self.server.port, self.rule("refuse")) as proxy:
            a, = self.complete(proxy).attempts
        self.fired(proxy, a)
        self.assertEqual(proxy.named("request_forwarded"), [])
        self.assertEqual((a.status, a.error_kind), ("transport_error", "conn_reset"))
        self.assertEqual(self.server.requests, [])               # never reached the server

    def test_refuse_then_fallback_is_not_matched(self):
        # Only attempt 0 matches, so the fallback through the same proxy is served.
        with RunningProxy(self.server.port, self.rule("refuse")) as proxy:
            policy = EdgeFirst(Endpoint("edge_cpu", proxy.url, "m"),
                               Endpoint("cloud", proxy.url, "m"))
            res = self.complete(proxy, Limits(ttft_deadline_s=1.0), policy=policy)
        self.assertEqual(len(proxy.named("rule_fired")), 1)
        self.assertEqual([a.status for a in res.attempts], ["transport_error", "ok"])
        self.assertEqual(res.served_by, "cloud")

    def test_blackhole(self):
        with RunningProxy(self.server.port, self.rule("blackhole")) as proxy:
            a, = self.complete(proxy, Limits(ttft_deadline_s=None, read_timeout_s=0.5)).attempts
        self.fired(proxy, a)
        self.assertEqual(proxy.named("request_forwarded"), [])
        self.assertEqual(len(proxy.named("conn_close")), 1)      # closed once the client left
        self.assertEqual((a.status, a.error_kind), ("aborted", "read_timeout"))
        self.assertEqual(self.server.requests, [])

    def test_delay_first_byte(self):
        with RunningProxy(self.server.port, self.rule("delay_first_byte_ms", ms=600)) as proxy:
            slow, = self.complete(proxy).attempts
            fast, = self.complete(proxy, context=ctx(role="checker")).attempts   # not matched
            # Edge first: the delayed edge misses its first-token deadline, cloud serves.
            policy = EdgeFirst(Endpoint("edge_cpu", proxy.url, "m"),
                               Endpoint("cloud", self.server.url, "m"))
            late = self.complete(proxy, Limits(ttft_deadline_s=0.3), context=ctx(task="t2"),
                                 policy=policy)
        self.assertEqual([e["attempt_id"] for e in proxy.named("rule_fired")],
                         [slow.attempt_id, late.attempts[0].attempt_id])
        self.assertEqual((slow.status, fast.status), ("ok", "ok"))
        self.assertGreaterEqual(slow.ttft_s, 0.6)
        self.assertLess(fast.ttft_s, 0.4)
        self.assertEqual([(a.status, a.error_kind) for a in late.attempts],
                         [("aborted", "ttft_deadline"), ("ok", None)])

    def test_reset_after_events(self):
        with RunningProxy(self.server.port, self.rule("reset_after_events", n=2)) as proxy:
            a, = self.complete(proxy).attempts
        self.fired(proxy, a)
        reset, = proxy.named("conn_reset_by_rule")
        self.assertEqual(reset["attempt_id"], a.attempt_id)
        self.assertEqual(json.loads(reset["detail"])["delivery"], "acknowledged")
        self.assertEqual(a.status, "transport_error")
        self.assertIn(a.error_kind, ("conn_reset", "stream_cut"))
        self.assertEqual((a.content, a.n_chunks), ("one two ", 2))

    def test_reset_after_zero_events(self):
        with RunningProxy(self.server.port, self.rule("reset_after_events", n=0)) as proxy:
            a, = self.complete(proxy).attempts
        self.assertEqual(a.status, "transport_error")
        self.assertEqual(a.n_chunks, 0)
        self.assertIsNotNone(a.t_headers)

    def test_stall_after_events(self):
        with RunningProxy(self.server.port, self.rule("stall_after_events", n=3)) as proxy:
            a, = self.complete(proxy, Limits(ttft_deadline_s=None, stream_idle_s=0.4)).attempts
        self.fired(proxy, a)
        self.assertEqual(len(proxy.named("conn_stalled_by_rule")), 1)
        self.assertEqual(len(proxy.named("conn_close")), 1)      # closed once the client left
        self.assertEqual((a.status, a.error_kind), ("aborted", "stream_idle"))
        self.assertEqual((a.content, a.n_chunks), ("one two three ", 3))

    def test_events_beyond_the_stream_change_nothing(self):
        with RunningProxy(self.server.port, self.rule("reset_after_events", n=50)) as proxy:
            a, = self.complete(proxy).attempts
        self.assertEqual(proxy.named("conn_reset_by_rule"), [])
        self.assertEqual((a.status, a.content), ("ok", "one two three four five"))
        self.assertEqual(self.not_applied(proxy, a), {"reason": "stream_ended",
                                                      "content_events": 5})

    def not_applied(self, proxy, attempt):
        row, = proxy.named("rule_not_applied")
        self.assertEqual(row["attempt_id"], attempt.attempt_id)
        return json.loads(row["detail"])

    def test_reset_is_not_delayed(self):
        # The reset follows the n-th event at once (it used to wait 50 ms), so a short step
        # budget sees a cut stream rather than running out first.
        with RunningProxy(self.server.port, self.rule("reset_after_events", n=1,
                                                      match={})) as proxy:
            results = [self.complete(proxy, Limits(ttft_deadline_s=None, step_deadline_s=0.1),
                                     context=ctx(task=f"t{k}")).attempts[0] for k in range(5)]
        self.assertEqual({(a.status, a.error_kind) for a in results},
                         {("transport_error", "stream_cut")})
        gaps = sorted(a.t_end - a.t_last_token for a in results)
        self.assertLess(gaps[2], 0.03, gaps)               # median; 50 ms or more before
        self.assertEqual(len(proxy.named("conn_reset_by_rule")), 5)
        self.assertEqual(proxy.named("rule_not_applied"), [])

    def test_rule_not_applied_when_the_client_left_first(self):
        # The client gives up (stream idle) before the 4th event: no reset is claimed.
        self.server.scripts["*"] = {"chunks": ["one ", "two ", "three ", "four "], "gap": 0.4}
        with RunningProxy(self.server.port, self.rule("reset_after_events", n=4)) as proxy:
            a, = self.complete(proxy, Limits(ttft_deadline_s=None, stream_idle_s=0.2)).attempts
        self.assertEqual((a.status, a.error_kind), ("aborted", "stream_idle"))
        self.assertEqual(proxy.named("conn_reset_by_rule"), [])
        self.assertEqual(self.not_applied(proxy, a)["reason"], "client_gone")

    def cut_scenario(self, *, client_gone=False, peer_reads=True, cancel_after=None,
                     action="reset"):
        """proxy.cut() on a real connection; returns the events it logged after start.

        peer_reads=False: the peer never reads and 16 MB are queued, so the bytes cannot
        be acknowledged. cancel_after: cancel cut() after this many seconds."""
        async def scenario(proxy):
            proxy.gate = asyncio.Event()
            proxy.gate.set()
            served, stop = asyncio.Event(), asyncio.Event()

            async def peer(r, w):
                try:
                    if peer_reads:
                        while await r.read(65536):
                            pass
                    else:
                        await stop.wait()
                    w.close()
                    await w.wait_closed()
                except (ConnectionError, OSError):
                    pass
                finally:
                    served.set()

            server = await asyncio.start_server(peer, "127.0.0.1", 0)
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", server.sockets[0].getsockname()[1])
            writer.write(b"x" * (16 << 20 if not peer_reads else 1000))
            conn = faultproxy.Conn(7, writer)
            conn.counter, conn.cut_action = faultproxy.ContentEvents(2), action
            conn.counter.count = 2
            if client_gone:
                conn.client_gone.set()
            proxy.tags[7] = ("run/t1/r0/checker0/a0", "t1/r0/checker0/a0", "header")
            task = asyncio.create_task(proxy.cut(conn))
            if action == "stall" and cancel_after is None:
                await asyncio.sleep(0.3)
                conn.client_gone.set()
            if cancel_after is not None:
                await asyncio.sleep(cancel_after)
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            stop.set()
            faultproxy.hard_reset(writer)
            await served.wait()
            server.close()
            await server.wait_closed()

        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.csv"
            proxy = faultproxy.Proxy(("127.0.0.1", 0), ("127.0.0.1", 9),
                                     faultproxy.Faults({}, 0), str(log), "edge")
            asyncio.run(scenario(proxy))
            proxy.log_file.close()
            with open(log, newline="") as f:
                events = list(csv.DictReader(f))[1:]          # after proxy_start
        for e in events:
            self.assertEqual(e["attempt_id"], "run/t1/r0/checker0/a0")
        return [(e["event"], json.loads(e["detail"])) for e in events]

    def test_cut_is_not_claimed_for_a_client_that_already_left(self):
        (event, detail), = self.cut_scenario(client_gone=True)
        self.assertEqual((event, detail["reason"], detail["delivery"]),
                         ("rule_not_applied", "client_gone", "acknowledged"))

    def test_unconfirmed_delivery_is_reported_not_assumed(self):
        # The client does not acknowledge the forwarded bytes in time: the cut still
        # happens, but its event says the last event may not have arrived, and how long
        # the cut waited.
        for action, kind in (("reset", "conn_reset_by_rule"),
                             ("stall", "conn_stalled_by_rule")):
            with self.subTest(action=action):
                (event, detail), = self.cut_scenario(peer_reads=False, action=action)
                self.assertEqual((event, detail["delivery"]), (kind, "unconfirmed"))
                self.assertGreaterEqual(detail["flush_wait_s"], faultproxy.FLUSH_WAIT_S)

    def test_cancelled_while_waiting_still_has_one_outcome(self):
        outcomes = self.cut_scenario(peer_reads=False, cancel_after=0.05)
        self.assertEqual(outcomes, [("rule_not_applied", {"reason": "cancelled",
                                                          "content_events": 2})])

    def test_rule_not_applied_says_what_cut_the_connection(self):
        # A wall-clock reset outage cuts the stream before the rule's 50th event.
        self.server.scripts["*"] = {"chunks": [f"w{i} " for i in range(10)], "gap": 0.1}
        cfg = {**self.rule("reset_after_events", n=50),
               "outages": [{"start_s": 0.4, "duration_s": 0.5}], "outage_mode": "reset"}
        with RunningProxy(self.server.port, cfg) as proxy:
            a, = self.complete(proxy).attempts
        self.assertEqual(a.status, "transport_error")
        self.assertEqual(self.not_applied(proxy, a)["reason"], "outage_reset")
        # The proxy stops while a stream with a pending rule is still running.
        self.server.scripts["*"] = {"chunks": [f"w{i} " for i in range(30)], "gap": 0.1}
        proxy = RunningProxy(self.server.port, self.rule("reset_after_events", n=50))
        with proxy:
            done = threading.Thread(target=lambda: self.complete(proxy), daemon=True)
            done.start()
            time.sleep(0.4)
        done.join(5)
        row, = proxy.named("rule_not_applied")
        self.assertEqual(json.loads(row["detail"])["reason"], "proxy_stopped")

    def test_rule_not_applied_when_the_server_is_down(self):
        from fake_openai_server import closed_port
        with RunningProxy(closed_port(), self.rule("reset_after_events", n=2)) as proxy:
            a, = self.complete(proxy).attempts
        self.assertEqual(a.status, "transport_error")
        self.assertEqual([e["event"] for e in proxy.events() if e["conn"] != "-1"],
                         ["rule_fired", "upstream_connect_failed", "rule_not_applied",
                          "conn_end"])
        self.assertEqual(self.not_applied(proxy, a)["reason"], "upstream_failed")
        self.assertEqual(json.loads(proxy.named("conn_end")[0]["detail"])["request"], "none")

    def test_rule_not_applied_to_an_error_response(self):
        self.server.scripts["*"] = {"status": 503}
        with RunningProxy(self.server.port, self.rule("stall_after_events", n=0)) as proxy:
            a, = self.complete(proxy).attempts
        self.assertEqual(a.error_kind, "http_503")
        self.assertEqual(self.not_applied(proxy, a)["reason"], "not_200")

    def test_stop_resets_connections_that_would_never_end(self):
        # A blackholed client that never gives up must not keep the proxy from stopping.
        with RunningProxy(self.server.port, self.rule("blackhole")) as proxy:
            s = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
            s.sendall(request_bytes("run/t1/r0/worker0/a0", "t1/r0/worker0/a0"))
            time.sleep(0.2)
            t0 = time.monotonic()
        s.close()
        self.assertFalse(proxy._thread.is_alive())
        self.assertLess(time.monotonic() - t0, 3)
        stopped, = proxy.named("conn_reset_by_proxy_stop")
        self.assertEqual(stopped["attempt_id"], "run/t1/r0/worker0/a0")
        self.assertEqual(proxy.events()[-1]["event"], "proxy_stop")

    def test_untagged_connections_are_never_matched(self):
        with RunningProxy(self.server.port, self.rule("refuse", match={})) as proxy:
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                s.sendall(request_bytes())
                reply = read_all(s)
        self.assertEqual(proxy.named("rule_fired"), [])
        self.assertTrue(reply.startswith(b"HTTP/1.1 200"))


class TestWallClockOutages(ProxyTest):
    # A stream of ~1.4 s, so it is in flight when the window opens.
    SCRIPTS = {"*": {"chunks": [f"w{i} " for i in range(8)], "gap": 0.2}}

    def outage(self, mode, start=0.6, duration=1.2, **extra):
        return {"outages": [{"start_s": start, "duration_s": duration}],
                "outage_mode": mode, **extra}

    def run_two(self, proxy, limits=NO_WATCHDOGS):
        """One request in flight when the window opens, one started inside it."""
        out = {}

        def go(key, delay, context):
            time.sleep(delay)
            out[key] = self.complete(proxy, limits, context=context).attempts[0]

        threads = [threading.Thread(target=go, args=("open", 0.2, ctx())),
                   threading.Thread(target=go, args=("new", 0.9, ctx(task="t2")))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        return out["open"], out["new"]

    def test_blackhole_holds_and_resumes(self):
        with RunningProxy(self.server.port, self.outage("blackhole")) as proxy:
            t0 = clock.now()                   # the records' timeline, not the live wall clock
            open_, new = self.run_two(proxy)
        held, = proxy.named("held_in_outage")
        frozen, = proxy.named("conn_frozen_by_outage")
        self.assertEqual(frozen["attempt_id"], open_.attempt_id)
        end, = proxy.named("outage_end")
        self.assertEqual(proxy.named("conn_reset_by_outage"), [])
        self.assertEqual((open_.status, new.status), ("ok", "ok"))
        self.assertEqual(open_.content, "".join(f"w{i} " for i in range(8)))
        self.assertEqual(held["attempt_id"], new.attempt_id)
        # Nothing moved during the window: the held request went upstream only after it.
        window_end = float(end["epoch_s"])
        self.assertGreaterEqual(new.t_first_token, window_end - 0.05)
        self.assertGreaterEqual(open_.t_end - t0, 1.5)

    def test_blackhole_end_reset(self):
        with RunningProxy(self.server.port,
                          self.outage("blackhole", blackhole_end="reset")) as proxy:
            open_, new = self.run_two(proxy)
        resets = {e["attempt_id"] for e in proxy.named("conn_reset_by_outage")}
        self.assertEqual(resets, {open_.attempt_id, new.attempt_id})
        for a in (open_, new):
            self.assertEqual(a.status, "transport_error", a.error_kind)
        self.assertEqual(len(self.server.requests), 1)            # the held one never went up

    def test_blackhole_looks_like_silence_to_the_watchdogs(self):
        with RunningProxy(self.server.port, self.outage("blackhole", duration=1.8)) as proxy:
            open_, new = self.run_two(proxy, Limits(ttft_deadline_s=None, stream_idle_s=0.4,
                                                    read_timeout_s=0.5))
        self.assertEqual((open_.status, open_.error_kind), ("aborted", "stream_idle"))
        self.assertEqual((new.status, new.error_kind), ("aborted", "read_timeout"))
        # The held request whose client gave up is not sent upstream when the window ends.
        left, = proxy.named("client_left_while_held")
        self.assertEqual(left["attempt_id"], new.attempt_id)
        self.assertEqual([h["x-attempt-id"] for h, _ in self.server.requests], [open_.attempt_id])

    def test_abandoned_request_on_a_frozen_connection_is_dropped(self):
        # The head went upstream before the window; the body arrives while frozen and the
        # client leaves: the body must not be completed upstream after recovery.
        with RunningProxy(self.server.port, self.outage("blackhole", start=0.3,
                                                        duration=0.6)) as proxy:
            raw = request_bytes("run/t1/r0/worker0/a0", "t1/r0/worker0/a0")
            split = raw.index(b"\r\n\r\n") + 4
            s = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
            s.sendall(raw[:split])
            time.sleep(0.45)
            s.sendall(raw[split:])
            time.sleep(0.1)
            s.close()
            time.sleep(0.8)                                # past the end of the window
        dropped, = proxy.named("request_dropped_client_left")
        frozen, = proxy.named("conn_frozen_by_outage")
        self.assertEqual(json.loads(dropped["detail"]),
                         {"queued_bytes": len(raw) - split, "forwarded_bytes": split})
        self.assertEqual({dropped["attempt_id"], frozen["attempt_id"]}, {"run/t1/r0/worker0/a0"})
        for _, body in self.server.requests:              # never a complete request
            self.assertNotIn("messages", body)

    def test_abandoned_queued_request_is_dropped(self):
        # With a one-way delay, the whole request is still queued when the window opens.
        cfg = self.outage("blackhole", start=0.3, duration=0.6, delay_ms=400)
        with RunningProxy(self.server.port, cfg) as proxy:
            time.sleep(0.15)
            s = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
            s.sendall(request_bytes("run/t1/r0/worker0/a0", "t1/r0/worker0/a0"))
            time.sleep(0.4)
            s.close()
            time.sleep(0.8)
        self.assertEqual(len(proxy.named("request_dropped_client_left")), 1)
        self.assertEqual(proxy.named("request_forwarded"), [])
        self.assertEqual(self.server.requests, [])

    def test_partly_forwarded_request_is_not_complete(self):
        # Bandwidth-limited upload cut by a reset window: the first bytes went up, the
        # rest did not, so there is request_forwarded but no request_complete.
        cfg = self.outage("reset", start=0.5, duration=0.3, bandwidth_kbps=200)
        with RunningProxy(self.server.port, cfg) as proxy:
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "x" * 30000}],
                               "stream": True}).encode()
            head = ("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                    f"Content-Length: {len(body)}\r\nX-Attempt-ID: run/t1/r0/worker0/a0\r\n"
                    "X-Fault-Key: t1/r0/worker0/a0\r\n\r\n").encode()
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                s.sendall(head)
                try:
                    for k in range(0, len(body), 2000):      # an upload in small pieces
                        s.sendall(body[k:k + 2000])
                        time.sleep(0.05)
                    read_all(s)
                except OSError:                              # reset by the outage
                    pass
        self.assertEqual(len(proxy.named("request_forwarded")), 1)
        self.assertEqual(proxy.named("request_complete"), [])
        end = json.loads(proxy.named("conn_end")[0]["detail"])
        self.assertEqual(end["request"], "partial")
        self.assertLess(end["request_bytes_forwarded"], end["request_bytes"])

    def test_chunked_request_length_is_unknown(self):
        with RunningProxy(self.server.port) as proxy:
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                          b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                          b"2\r\n{}\r\n0\r\n\r\n")
                read_all(s)
        self.assertEqual(proxy.named("request_complete"), [])
        self.assertEqual(json.loads(proxy.named("conn_end")[0]["detail"])["request"], "unknown")

    def test_body_sent_while_held_is_forwarded(self):
        # A request whose body arrives during the window reaches the server whole.
        with RunningProxy(self.server.port, self.outage("blackhole", start=0.2,
                                                        duration=0.6)) as proxy:
            time.sleep(0.4)
            raw = request_bytes("run/t1/r0/worker0/a0", "t1/r0/worker0/a0")
            split = raw.index(b"\r\n\r\n") + 4
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                s.sendall(raw[:split])
                time.sleep(0.15)
                s.sendall(raw[split:])
                reply = read_all(s)
        self.assertTrue(reply.startswith(b"HTTP/1.1 200"), reply[:80])
        _, body = self.server.requests[0]
        self.assertEqual(body["messages"], MSGS)
        self.assertEqual(len(proxy.named("held_in_outage")), 1)

    def test_reset_mode_sends_a_real_reset(self):
        # Before, the proxy closed with a FIN, which a client reads as a clean end.
        with RunningProxy(self.server.port, self.outage("reset", start=0.5)) as proxy:
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                s.sendall(request_bytes("run/t1/r0/worker0/a0", "t1/r0/worker0/a0"))
                with self.assertRaises(ConnectionResetError):
                    read_all(s)
            time.sleep(0.2)
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as s:
                s.sendall(request_bytes("run/t2/r0/worker0/a0", "t2/r0/worker0/a0"))
                with self.assertRaises(ConnectionResetError):
                    read_all(s)
        cut, = proxy.named("conn_reset_by_outage")
        refused, = proxy.named("refused_in_outage")
        self.assertEqual(cut["attempt_id"], "run/t1/r0/worker0/a0")
        self.assertEqual(refused["attempt_id"], "run/t2/r0/worker0/a0")


if __name__ == "__main__":
    unittest.main()
