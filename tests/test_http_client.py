"""Tests for the real streaming client against a scriptable local server.

Each test checks the outcome against Interface doc section 4.3, and every record must pass
both the shared invariants and the record validator, the same bar as the mock.
"""

import http.client
import os
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from fake_openai_server import FakeOpenAIServer, closed_port
from test_inference_types import check_invariants

from mafb.inference import client as client_module
from mafb.inference import (EdgeFirst, Endpoint, Limits, OpenAIStreamClient, Single,
                            StepContext, ids)
from mafb.validate import parse_json, validate_record

MSGS = [{"role": "user", "content": "Solve 12 + 6"}]
SLACK = 0.25          # scheduling slack allowed on top of a limit when timing real aborts


def ctx(role="worker", k=0, task="gsm8k-0007"):
    wf = ids.workflow_id("pilot1", task, 0)
    return StepContext("pilot1", wf, task, ids.step_id(wf, role, k), role)


def ep(name, url):
    return Endpoint(name, url, "qwen2.5:1.5b")


class ClientTestCase(unittest.TestCase):
    """Starts one fake server per test and validates every record produced."""

    scripts = {}

    def setUp(self):
        self.server = FakeOpenAIServer(self.scripts_for_test())
        self.server.__enter__()
        self.edge = ep("edge_cpu", self.server.url)
        self.cloud = ep("cloud", self.server.url)

    def tearDown(self):
        self.server.__exit__(None, None, None)

    def scripts_for_test(self):
        return {}

    def run_step(self, scripts, policy=None, limits=Limits(), client=None, c=None, **kw):
        self.server.scripts = scripts
        client = client or OpenAIStreamClient()
        res = client.complete(MSGS, c or ctx(), policy or Single(self.cloud), limits, **kw)
        self.assert_valid(res)
        return res

    def assert_valid(self, res):
        check_invariants(self, res.attempts)
        for a in res.attempts:
            self.assertEqual(validate_record("attempt", a.to_dict()), [], a.attempt_id)
            self.assertLessEqual(a.t_start, a.t_end)
            if a.t_headers is not None:
                self.assertLessEqual(a.t_headers, a.t_end)


class TestSuccessfulStreams(ClientTestCase):

    def test_ok_stream_records_everything(self):
        res = self.run_step({"*": {"chunks": ["12 + 6 = 18", "\n", "FINAL_ANSWER: 18"],
                                   "usage": {"prompt_tokens": 30, "completion_tokens": 3,
                                             "prompt_tokens_details": {"cached_tokens": 29}}}})
        a = res.attempts[0]
        self.assertEqual((res.status, res.served_by), ("ok", "cloud"))
        self.assertEqual(res.content, "12 + 6 = 18\nFINAL_ANSWER: 18")   # newline kept
        self.assertEqual((a.status, a.error_kind, a.finish_reason), ("ok", None, "stop"))
        self.assertEqual((a.n_chunks, a.http_status), (3, 200))
        self.assertEqual((a.prompt_tokens_reported, a.completion_tokens_reported,
                          a.prompt_tokens_cached_reported), (30, 3, 29))
        self.assertEqual((a.token_source, a.tpot_basis), ("reported", "reported_tokens"))
        self.assertIsNone(a.prompt_tokens_computed)
        self.assertAlmostEqual(a.t_start, time.time(), delta=5)
        self.assertGreater(a.req_bytes, 0)
        self.assertGreater(a.resp_bytes, len(a.content))

    def test_role_only_chunk_is_not_the_first_token(self):
        res = self.run_step({"*": {"delay_first": 0.3, "chunks": ["hi"],
                                   "usage": {"prompt_tokens": 12, "completion_tokens": 1}}})
        a = res.attempts[0]
        self.assertGreaterEqual(a.ttft_s, 0.3)
        self.assertEqual(a.n_chunks, 1)
        self.assertIsNone(a.tpot_s)                    # one token: no TPOT

    def test_length_stop_and_chunk_based_tpot(self):
        res = self.run_step({"*": {"chunks": ["a", "b", "c"], "finish_reason": "length",
                                   "usage": None}}, max_tokens=3)
        a = res.attempts[0]
        self.assertEqual((a.status, a.finish_reason), ("ok", "length"))
        self.assertEqual((a.token_source, a.tpot_basis), ("none", "chunks"))

    def test_request_is_tagged_and_uses_one_connection_per_attempt(self):
        res = self.run_step({"*/a0": {"status": 503}}, policy=EdgeFirst(self.edge, self.cloud))
        self.assertEqual(len(res.attempts), 2)
        self.assertEqual(self.server.connections, 2)
        for (headers, body), a in zip(self.server.requests, res.attempts):
            self.assertEqual(headers["x-attempt-id"], a.attempt_id)
            self.assertEqual(headers["x-fault-key"], a.fault_key)
            self.assertEqual(headers["connection"], "close")
            self.assertTrue(body["stream"])
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertEqual((body["max_tokens"], body["temperature"]), (256, 0.0))
            self.assertEqual(body["messages"], MSGS)

    def test_url_query_string_is_kept(self):
        res = self.run_step({}, policy=Single(ep("cloud", self.server.url + "?api-version=1")))
        self.assertEqual(res.status, "ok")
        self.assertEqual(self.server.paths, ["/v1/chat/completions?api-version=1"])

    def test_system_proxy_variables_are_ignored(self):
        bogus = f"http://127.0.0.1:{closed_port()}"
        with mock.patch.dict(os.environ, {"HTTP_PROXY": bogus, "http_proxy": bogus,
                                          "NO_PROXY": "", "no_proxy": ""}):
            res = self.run_step({})
        self.assertEqual(res.status, "ok")

    def test_computed_counts_from_a_token_counter(self):
        class Counter:
            tokenizer_id = "test/whitespace@1"

            def count_prompt(self, messages):
                return sum(len(m["content"].split()) for m in messages)

            def count_text(self, text):
                return len(text.split())

        res = self.run_step({}, client=OpenAIStreamClient(token_counter=Counter()))
        a = res.attempts[0]
        self.assertEqual((a.prompt_tokens_computed, a.completion_tokens_computed), (4, 2))
        self.assertEqual((a.token_source, a.tokenizer_id), ("both", "test/whitespace@1"))


class TestFailures(ClientTestCase):
    """One test per row of the error table (Interface doc section 4.3)."""

    def check(self, a, status, kind, cancelled=False, chunks=None):
        self.assertEqual((a.status, a.error_kind, a.cancelled_by_client),
                         (status, kind, cancelled))
        self.assertFalse(a.content_complete)
        self.assertTrue(a.error_class and a.error_msg)
        if chunks is not None:
            self.assertEqual(a.n_chunks, chunks)

    def test_http_error(self):
        res = self.run_step({"*": {"status": 503, "error_body": "model is loading"}})
        a = res.attempts[0]
        self.check(a, "http_error", "http_503", chunks=0)
        self.assertEqual(a.http_status, 503)
        self.assertIn("model is loading", a.error_msg)
        self.assertEqual(res.failure_reason, "all_attempts_failed")

    def test_conn_refused(self):
        dead = ep("cloud", f"http://127.0.0.1:{closed_port()}/v1/chat/completions")
        res = self.run_step({}, policy=Single(dead))
        self.check(res.attempts[0], "transport_error", "conn_refused", chunks=0)
        self.assertIsNone(res.attempts[0].t_headers)

    def test_conn_reset_before_headers(self):
        res = self.run_step({"*": {"reset_before_headers": True}})
        self.check(res.attempts[0], "transport_error", "conn_reset", chunks=0)

    def test_stream_cut_keeps_partial_content(self):
        res = self.run_step({"*": {"chunks": ["one", " two", " three"], "cut_after": 2}})
        a = res.attempts[0]
        self.check(a, "transport_error", "stream_cut", chunks=2)
        self.assertEqual(a.content, "one two")
        self.assertIsNone(a.finish_reason)

    def test_broken_chunk_framing_is_a_stream_cut(self):
        res = self.run_step({"*": {"chunks": ["a", "b", "c"], "garbage_after": 1}})
        self.check(res.attempts[0], "transport_error", "stream_cut", chunks=1)

    def test_stream_incomplete(self):
        res = self.run_step({"*": {"end": "close"}})
        self.check(res.attempts[0], "transport_error", "stream_incomplete", chunks=2)

    def test_server_error_chunk_is_kept_in_the_message(self):
        res = self.run_step({"*": {"error_chunk": "out of memory"}})
        a = res.attempts[0]
        self.check(a, "transport_error", "stream_incomplete", chunks=2)
        self.assertIn("out of memory", a.error_msg)

    def test_bad_json(self):
        res = self.run_step({"*": {"chunks": ["a", "b", "c"], "bad_json_after": 1}})
        self.check(res.attempts[0], "protocol_error", "bad_json", chunks=1)

    def test_done_without_content_is_a_protocol_error(self):
        res = self.run_step({"*": {"chunks": []}})
        a = res.attempts[0]
        self.check(a, "protocol_error", "bad_json", chunks=0)
        self.assertEqual(a.error_class, "ProtocolError")
        self.assertIn("without any content", a.error_msg)

    def test_done_without_finish_reason_is_a_protocol_error(self):
        res = self.run_step({"*": {"chunks": ["a"], "finish_reason": None}})
        a = res.attempts[0]
        self.check(a, "protocol_error", "bad_json", chunks=1)
        self.assertIn("finish_reason", a.error_msg)

    def test_unsupported_finish_reason_is_a_protocol_error(self):
        res = self.run_step({"*": {"chunks": ["a"], "finish_reason": "tool_calls"}})
        a = res.attempts[0]
        self.check(a, "protocol_error", "bad_json", chunks=1)
        self.assertIn("tool_calls", a.error_msg)
        self.assertIsNone(a.finish_reason)

    def test_unusable_edge_answer_falls_back_to_cloud(self):
        res = self.run_step({"*/a0": {"chunks": []}}, policy=EdgeFirst(self.edge, self.cloud))
        self.assertEqual([a.status for a in res.attempts], ["protocol_error", "ok"])
        self.assertEqual(res.served_by, "cloud")

    def test_connect_timeout(self):
        def slow_connect(conn):
            time.sleep(conn.timeout)
            raise socket.timeout("timed out")

        with mock.patch.object(http.client.HTTPConnection, "connect", slow_connect):
            res = self.run_step({}, limits=Limits(connect_timeout_s=0.2))
        a = res.attempts[0]
        self.check(a, "transport_error", "connect_timeout", chunks=0)
        self.assertGreaterEqual(a.total_s, 0.2)
        self.assertLess(a.total_s, 0.2 + SLACK)


class TestLimits(ClientTestCase):
    """Watchdogs and the read timeout: the earliest active limit ends the attempt."""

    def assert_ended_at(self, a, limit):
        self.assertGreaterEqual(a.total_s, limit - 0.01)
        self.assertLess(a.total_s, limit + SLACK)

    def test_ttft_deadline_before_headers_then_fallback(self):
        res = self.run_step({"*/a0": {"delay_headers": 1.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=0.2))
        a0, a1 = res.attempts
        self.assertEqual((a0.status, a0.error_kind, a0.cancelled_by_client),
                         ("aborted", "ttft_deadline", True))
        self.assertIsNone(a0.t_headers)
        self.assert_ended_at(a0, 0.2)
        self.assertEqual((res.status, res.served_by), ("ok", "cloud"))
        self.assertEqual((a1.retry_reason, a1.ttft_deadline_s), ("endpoint_fallback", None))
        self.assertGreaterEqual(a1.t_start, a0.t_end)

    def test_ttft_deadline_after_headers(self):
        res = self.run_step({"*/a0": {"delay_first": 1.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=0.2))
        a0 = res.attempts[0]
        self.assertEqual(a0.error_kind, "ttft_deadline")
        self.assertIsNotNone(a0.t_headers)
        self.assertEqual(a0.n_chunks, 0)

    def test_http_error_status_before_the_limit_stands(self):
        # The 500 arrives in time but its body is slow: the attempt failed with HTTP 500,
        # and the abort only cuts the body read short.
        res = self.run_step({"*/a0": {"status": 500, "delay_error_body": 1.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=0.3))
        a0 = res.attempts[0]
        self.assertEqual((a0.status, a0.error_kind, a0.http_status, a0.cancelled_by_client),
                         ("http_error", "http_500", 500, False))
        self.assert_ended_at(a0, 0.3)
        self.assertEqual(res.served_by, "cloud")

    def test_http_error_status_after_the_limit_is_an_abort(self):
        res = self.run_step({"*/a0": {"status": 500, "delay_headers": 1.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=0.2))
        a0 = res.attempts[0]
        self.assertEqual((a0.status, a0.error_kind, a0.http_status),
                         ("aborted", "ttft_deadline", None))

    def test_failure_seen_before_the_limit_is_not_relabelled(self):
        # The bad chunk is seen at once; the first-token deadline expires only while the
        # attempt is being wrapped up. The earlier event, the protocol error, must stand.
        real_finish = client_module._Watchdog.finish

        def slow_finish(dog):
            time.sleep(0.6)
            return real_finish(dog)

        with mock.patch.object(client_module._Watchdog, "finish", slow_finish):
            res = self.run_step({"*/a0": {"bad_json_after": 0}},
                                policy=EdgeFirst(self.edge, self.cloud),
                                limits=Limits(ttft_deadline_s=0.3))
        a0 = res.attempts[0]
        self.assertEqual((a0.status, a0.error_kind, a0.cancelled_by_client),
                         ("protocol_error", "bad_json", False))
        self.assertLess(a0.total_s, 0.3)

    def test_unexpected_error_after_an_abort_is_still_an_abort(self):
        # Whatever the socket shutdown makes http.client raise, the record is the abort.
        def odd(e, st):
            raise RuntimeError("unexpected library error")

        with mock.patch.object(OpenAIStreamClient, "_classify", staticmethod(odd)):
            res = self.run_step({"*": {"chunks": ["a", "b"], "stall_after": 1}},
                                limits=Limits(stream_idle_s=0.2))
        self.assertEqual(res.attempts[0].error_kind, "stream_idle")

    def test_unexpected_error_without_an_abort_is_raised(self):
        def odd(e, st):
            raise RuntimeError("unexpected library error")

        with mock.patch.object(OpenAIStreamClient, "_classify", staticmethod(odd)):
            with self.assertRaises(RuntimeError):
                self.run_step({"*": {"reset_before_headers": True}})

    def test_ttft_deadline_beats_connect_timeout(self):
        def slow_connect(conn):
            time.sleep(conn.timeout)
            raise socket.timeout("timed out")

        with mock.patch.object(http.client.HTTPConnection, "connect", slow_connect):
            res = self.run_step({}, policy=EdgeFirst(self.edge, self.cloud),
                                limits=Limits(ttft_deadline_s=0.2, connect_timeout_s=1.0))
        a0 = res.attempts[0]
        self.assertEqual((a0.status, a0.error_kind), ("aborted", "ttft_deadline"))
        self.assert_ended_at(a0, 0.2)

    def test_stream_idle_keeps_partial_content(self):
        res = self.run_step({"*": {"chunks": ["a", "b", "c", "d"], "stall_after": 2}},
                            limits=Limits(stream_idle_s=0.3))
        a = res.attempts[0]
        self.assertEqual((a.status, a.error_kind, a.cancelled_by_client),
                         ("aborted", "stream_idle", True))
        self.assertEqual(a.content, "ab")
        idle = a.t_end - a.t_last_token
        self.assertGreaterEqual(idle, 0.29)
        self.assertLess(idle, 0.3 + SLACK)

    def test_read_timeout_before_headers(self):
        res = self.run_step({"*": {"delay_headers": 1.0}},
                            limits=Limits(read_timeout_s=0.2, stream_idle_s=None))
        a = res.attempts[0]
        self.assertEqual((a.status, a.error_kind, a.cancelled_by_client),
                         ("aborted", "read_timeout", False))
        self.assert_ended_at(a, 0.2)

    def test_read_timeout_beats_longer_stream_idle(self):
        res = self.run_step({"*": {"chunks": ["a", "b", "c"], "stall_after": 1}},
                            limits=Limits(read_timeout_s=0.2, stream_idle_s=2.0))
        a = res.attempts[0]
        self.assertEqual((a.error_kind, a.content, a.cancelled_by_client),
                         ("read_timeout", "a", False))

    def test_step_deadline_mid_stream(self):
        res = self.run_step({"*": {"chunks": ["w"] * 30, "gap": 0.05}},
                            limits=Limits(step_deadline_s=0.4))
        a = res.attempts[0]
        self.assertEqual((a.status, a.error_kind, a.cancelled_by_client),
                         ("aborted", "step_deadline", True))
        self.assertEqual(res.failure_reason, "deadline_exhausted")
        self.assertGreater(a.n_chunks, 0)
        self.assert_ended_at(a, 0.4)

    def test_usage_read_after_the_limit_is_not_recorded(self):
        # Simulate a socket shutdown that loses the race: the stream still finishes, with
        # usage, after the step deadline. The record must only keep what arrived in time.
        with mock.patch("mafb.inference.client._Watchdog._shutdown", staticmethod(lambda s: None)):
            res = self.run_step({"*": {"chunks": ["a", "b", "c"], "gap": 0.3,
                                       "usage": {"prompt_tokens": 9, "completion_tokens": 3}}},
                                limits=Limits(step_deadline_s=0.45))
        a = res.attempts[0]
        self.assertEqual((a.status, a.error_kind), ("aborted", "step_deadline"))
        self.assertEqual(a.n_chunks, 2)
        self.assertIsNone(a.completion_tokens_reported)
        self.assertEqual((a.token_source, a.tpot_basis), ("none", "chunks"))

    def test_step_deadline_stops_before_fallback(self):
        res = self.run_step({"*/a0": {"delay_first": 2.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=1.0, step_deadline_s=0.3))
        self.assertEqual(len(res.attempts), 1)
        self.assertEqual(res.attempts[0].error_kind, "step_deadline")
        self.assertEqual(res.failure_reason, "deadline_exhausted")
        self.assertEqual(self.server.connections, 1)

    def test_step_deadline_covers_the_fallback(self):
        res = self.run_step({"*/a0": {"delay_first": 2.0}, "*/a1": {"delay_first": 2.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=0.2, step_deadline_s=0.5))
        a0, a1 = res.attempts
        self.assertEqual((a0.error_kind, a1.error_kind), ("ttft_deadline", "step_deadline"))
        self.assertEqual(res.failure_reason, "deadline_exhausted")
        self.assertLess(a1.t_end - a0.t_start, 0.5 + SLACK)


class TestLogAndConcurrency(ClientTestCase):

    def test_every_attempt_is_logged_and_valid(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "attempts.jsonl")
            client = OpenAIStreamClient(log_path=path)
            self.run_step({"*/a0": {"cut_after": 1}}, policy=EdgeFirst(self.edge, self.cloud),
                          client=client)
            client.close()
            with open(path, encoding="utf-8") as f:
                rows = [parse_json(line) for line in f]
        self.assertEqual([r["attempt_index"] for r in rows], [0, 1])
        for row in rows:
            self.assertEqual(validate_record("attempt", row), [])

    def test_parallel_workflows(self):
        self.server.scripts = {"*": {"chunks": ["x"] * 5, "gap": 0.02}}
        client = OpenAIStreamClient()
        results = [None] * 8

        def work(i):
            results[i] = client.complete(MSGS, ctx(task=f"gsm8k-{i:04d}"),
                                         Single(self.cloud), Limits())

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertTrue(all(r.status == "ok" for r in results))
        self.assertEqual(self.server.connections, 8)
        self.assertEqual(len({r.attempts[0].attempt_id for r in results}), 8)
        for r in results:
            self.assert_valid(r)

    def test_input_checks(self):
        client = OpenAIStreamClient()
        with self.assertRaises(ValueError):
            client.complete(MSGS, ctx(), Single(self.cloud), Limits(), max_tokens=0)
        with self.assertRaises(ValueError):
            client.complete(MSGS, ctx(), Single(self.cloud), Limits(), temperature=-1)
        with self.assertRaises(TypeError):
            client.complete("hi", ctx(), Single(self.cloud), Limits())
        bad = ep("cloud", "ftp://127.0.0.1/x")
        with self.assertRaises(ValueError):
            client.complete(MSGS, ctx(), Single(bad), Limits())


if __name__ == "__main__":
    unittest.main()
