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
from urllib.parse import urlsplit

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
        # The 500 arrives in time but its body is slow: the attempt failed with HTTP 500
        # at once, without waiting for the body (or for the first-token deadline).
        res = self.run_step({"*/a0": {"status": 500, "delay_error_body": 1.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=0.1))
        a0 = res.attempts[0]
        self.assertEqual((a0.status, a0.error_kind, a0.http_status, a0.cancelled_by_client),
                         ("http_error", "http_500", 500, False))
        self.assertLess(a0.total_s, 0.1)
        self.assertEqual(res.served_by, "cloud")

    def test_stalled_error_body_does_not_block_the_fallback(self):
        # The status line already says the edge failed; its body is only diagnostic and
        # is not waited for. Even a short step budget leaves the cloud its turn.
        for budget in (0.15, 1.0):
            with self.subTest(step_budget=budget):
                t = time.perf_counter()
                res = self.run_step({"*/a0": {"status": 500, "delay_error_body": 2.0}},
                                    policy=EdgeFirst(self.edge, self.cloud),
                                    limits=Limits(ttft_deadline_s=5, step_deadline_s=budget))
                elapsed = time.perf_counter() - t
                a0, a1 = res.attempts
                self.assertEqual((a0.error_kind, a0.http_status), ("http_500", 500))
                self.assertLess(a0.total_s, 0.05)
                self.assertEqual((res.status, res.served_by), ("ok", "cloud"))
                self.assertLess(elapsed, budget)

    def test_error_body_sent_with_the_headers_is_kept(self):
        a = self.run_step({"*": {"status": 404, "error_body": "model not found"}}).attempts[0]
        self.assertIn("model not found", a.error_msg)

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


def late_watchdog(delay=0.3):
    """Patch the watchdog thread to start late, as under heavy scheduling delay."""
    real_run = client_module._Watchdog._run

    def run(dog):
        time.sleep(delay)
        real_run(dog)

    return mock.patch.object(client_module._Watchdog, "_run", run)


class TestReviewFindings(ClientTestCase):
    """Regression tests for the cases found in review (PR #6)."""

    # 1. Statuses the record format cannot store as http_error
    def test_non_200_success_and_redirect_statuses_are_protocol_errors(self):
        for status in (201, 204, 302):
            with self.subTest(status=status):
                a = self.run_step({"*": {"status": status}}).attempts[0]
                self.assertEqual((a.status, a.error_kind, a.error_class, a.http_status),
                                 ("protocol_error", "bad_json", "UnexpectedStatus", status))
                self.assertIn(str(status), a.error_msg)

    def test_unexpected_status_on_edge_falls_back_to_cloud(self):
        res = self.run_step({"*/a0": {"status": 302}}, policy=EdgeFirst(self.edge, self.cloud))
        self.assertEqual([a.status for a in res.attempts], ["protocol_error", "ok"])

    def test_status_outside_the_record_range_is_not_stored(self):
        a = self.run_step({"*": {"status": 600}}).attempts[0]
        self.assertEqual((a.status, a.http_status), ("protocol_error", None))
        self.assertIn("600", a.error_msg)

    # 2. Limits are decided from the timeline, not from when the watchdog thread runs
    def test_late_watchdog_cannot_turn_a_late_stream_into_a_success(self):
        with late_watchdog():
            res = self.run_step({"*": {"chunks": ["a", "b", "c"], "gap": 0.05}},
                                limits=Limits(step_deadline_s=0.08))
        a = res.attempts[0]
        self.assertEqual((a.status, a.error_kind, a.cancelled_by_client),
                         ("aborted", "step_deadline", True))
        self.assertEqual(a.n_chunks, 2)            # "c" arrived at ~0.1 s, after the cutoff
        self.assertLessEqual(a.t_last_token, a.t_start + a.step_deadline_s)   # logical cutoff
        self.assertGreaterEqual(a.total_s, 0.08)   # t_end: when the attempt really ended
        self.assertEqual(res.failure_reason, "deadline_exhausted")

    def test_late_watchdog_first_token_deadline_still_falls_back(self):
        with late_watchdog():
            res = self.run_step({"*/a0": {"delay_first": 0.15}},
                                policy=EdgeFirst(self.edge, self.cloud),
                                limits=Limits(ttft_deadline_s=0.1))
        a0, a1 = res.attempts
        self.assertEqual((a0.error_kind, a0.n_chunks), ("ttft_deadline", 0))
        self.assertGreaterEqual(a0.total_s, 0.1)
        self.assertGreaterEqual(a1.t_start, a0.t_end)
        self.assertEqual((a1.status, res.served_by), ("ok", "cloud"))

    def test_late_cancellation_time_is_kept(self):
        # The first token never comes in time and the watchdog only runs at ~0.3 s, so
        # the socket is really closed then. The limit (0.1 s) classifies the attempt;
        # total_s keeps the real 0.3 s, so recovery overhead is not hidden.
        with late_watchdog(0.3):
            res = self.run_step({"*/a0": {"delay_first": 2.0}},
                                policy=EdgeFirst(self.edge, self.cloud),
                                limits=Limits(ttft_deadline_s=0.1))
        a0, a1 = res.attempts
        self.assertEqual((a0.error_kind, a0.cancelled_by_client), ("ttft_deadline", True))
        self.assertGreaterEqual(a0.total_s, 0.3)
        self.assertLess(a0.total_s, 0.3 + SLACK)
        self.assertGreaterEqual(a1.t_start, a0.t_end)
        self.assertEqual(res.served_by, "cloud")

    def test_on_time_watchdog_ends_close_to_the_limit(self):
        res = self.run_step({"*/a0": {"delay_first": 2.0}},
                            policy=EdgeFirst(self.edge, self.cloud),
                            limits=Limits(ttft_deadline_s=0.1))
        a0 = res.attempts[0]
        self.assertGreaterEqual(a0.total_s, 0.1)
        self.assertLess(a0.total_s, 0.1 + SLACK)

    def test_late_watchdog_stream_idle(self):
        with late_watchdog():
            res = self.run_step({"*": {"chunks": ["a", "b"], "gap": 0.2}},
                                limits=Limits(stream_idle_s=0.1))
        a = res.attempts[0]
        self.assertEqual((a.error_kind, a.n_chunks), ("stream_idle", 1))   # "b" came at 0.2 s
        self.assertGreaterEqual(a.t_end - a.t_last_token, a.stream_idle_s)

    def test_finish_exactly_at_the_limit_is_delivered(self):
        # Tie rule: an event at the limit's time is delivered, as in the mock.
        st = client_module._AttemptState()
        st.outcome, st.t_end = ("ok", None, None, None), 10.0
        client_module.OpenAIStreamClient._apply_limits(st, None, None, 10.0, None, None, 10.0)
        self.assertEqual(st.outcome[0], "ok")

    # 3. Stalled error body: see TestLimits.test_stalled_error_body_does_not_block_the_fallback

    # 4. Token usage
    def test_later_partial_usage_does_not_erase_earlier_counts(self):
        a = self.run_step({"*": {"usage": [
            {"prompt_tokens": 12, "completion_tokens": 2,
             "prompt_tokens_details": {"cached_tokens": 4}},
            {"completion_tokens": 2, "prompt_tokens": None, "prompt_tokens_details": {}},
        ]}}).attempts[0]
        self.assertEqual((a.prompt_tokens_reported, a.completion_tokens_reported,
                          a.prompt_tokens_cached_reported), (12, 2, 4))

    def test_later_usage_updates_a_count(self):
        a = self.run_step({"*": {"usage": [{"prompt_tokens": 12, "completion_tokens": 1},
                                           {"completion_tokens": 2}]}}).attempts[0]
        self.assertEqual((a.prompt_tokens_reported, a.completion_tokens_reported), (12, 2))

    def test_impossible_or_malformed_counts_are_dropped(self):
        a = self.run_step({"*": {"usage": {
            "prompt_tokens": 3, "completion_tokens": 10 ** 400,
            "prompt_tokens_details": {"cached_tokens": 9}}}}).attempts[0]
        self.assertEqual((a.prompt_tokens_reported, a.completion_tokens_reported,
                          a.prompt_tokens_cached_reported, a.token_source), (3, None, None, "reported"))
        for bad in (-1, 2.0, "2", True):
            with self.subTest(value=bad):
                a = self.run_step({"*": {"usage": {"completion_tokens": bad}}}).attempts[0]
                self.assertIsNone(a.completion_tokens_reported)

    # Non-blocking notes from the same review
    def test_lone_surrogate_in_content_does_not_crash_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "attempts.jsonl")
            c = OpenAIStreamClient(log_path=log)
            res = self.run_step({"*": {"chunks": ["ok \ud83d", "!"]}}, client=c)
            c.close()
            self.assertEqual(res.content, "ok \ufffd!")
            with open(log, encoding="utf-8") as f:
                self.assertEqual(validate_record("attempt", parse_json(f.read())), [])

    def test_surrogate_pair_split_across_chunks_is_joined(self):
        res = self.run_step({"*": {"chunks": ["hi \ud83d", "\ude00"]}})
        self.assertEqual(res.content, "hi \U0001F600")

    def test_multiline_sse_events(self):
        res = self.run_step({"*": {"multiline": True, "chunks": ["a", "b"]}})
        self.assertEqual((res.status, res.content), ("ok", "ab"))
        self.assertEqual(res.attempts[0].completion_tokens_reported, 2)

    def test_events_without_blank_lines(self):
        res = self.run_step({"*": {"no_blank_lines": True, "chunks": ["a", "b"]}})
        self.assertEqual((res.status, res.content), ("ok", "ab"))

    def test_connection_is_closed_when_the_attempt_ends(self):
        # The fault proxy logs one connection per attempt, so the socket must really be
        # closed when complete() returns, not whenever Python cleans it up.
        opened = []
        real_connect = client_module._bounded_create_connection

        def track(*args, **kw):
            sock = real_connect(*args, **kw)
            opened.append(sock)
            return sock

        with mock.patch.object(client_module, "_bounded_create_connection", track):
            for script in ({}, {"status": 500}, {"bad_json_after": 0}):
                with self.subTest(script=script):
                    self.run_step({"*": script})
                    self.assertEqual(opened[-1].fileno(), -1)     # -1: closed

    # Name lookup and connect share one bound
    def fake_dns(self, table):
        """Patch name lookup: host -> list of (ip, port) or a delay in seconds."""
        real = socket.getaddrinfo
        port = urlsplit(self.server.url).port

        def getaddrinfo(host, p, *args, **kw):
            entry = table.get(host)
            if entry is None:
                return real(host, p, *args, **kw)
            if isinstance(entry, Exception):
                raise entry
            if isinstance(entry, (int, float)):
                time.sleep(entry)
                entry = [("127.0.0.1", port)]
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", addr) for addr in entry]

        return mock.patch("socket.getaddrinfo", getaddrinfo)

    def url_for(self, host):
        return self.server.url.replace("127.0.0.1", host)

    def test_slow_name_lookup_is_bounded_by_the_first_token_deadline(self):
        with self.fake_dns({"slow-dns.test": 1.0}):
            t = time.perf_counter()
            res = self.run_step({}, policy=EdgeFirst(ep("edge_cpu", self.url_for("slow-dns.test")),
                                                     self.cloud),
                                limits=Limits(ttft_deadline_s=0.2))
            elapsed = time.perf_counter() - t
        self.assertLess(elapsed, 0.2 + SLACK)          # really stopped waiting, not just recorded
        a0, a1 = res.attempts
        self.assertEqual(a0.error_kind, "ttft_deadline")
        self.assertGreaterEqual(a0.total_s, 0.2)
        self.assertEqual((a1.status, res.served_by), ("ok", "cloud"))

    def test_slow_name_lookup_is_a_connect_timeout(self):
        with self.fake_dns({"slow-dns.test": 1.0}):
            t = time.perf_counter()
            res = self.run_step({}, policy=Single(ep("cloud", self.url_for("slow-dns.test"))),
                                limits=Limits(connect_timeout_s=0.2))
            elapsed = time.perf_counter() - t
        self.assertEqual(res.attempts[0].error_kind, "connect_timeout")
        self.assertLess(elapsed, 0.2 + SLACK)

    def test_next_address_is_tried_after_a_refusal(self):
        port = urlsplit(self.server.url).port
        with self.fake_dns({"two-addr.test": [("127.0.0.1", closed_port()), ("127.0.0.1", port)]}):
            res = self.run_step({}, policy=Single(ep("cloud", self.url_for("two-addr.test"))))
        self.assertEqual(res.status, "ok")

    def test_failed_name_lookup_is_a_connection_failure(self):
        with self.fake_dns({"missing.test": socket.gaierror(-2, "Name or service not known")}):
            res = self.run_step({}, policy=Single(ep("cloud", self.url_for("missing.test"))))
        self.assertEqual(res.attempts[0].error_kind, "conn_refused")

    def test_malformed_event_is_still_a_protocol_error(self):
        res = self.run_step({"*": {"bad_json_after": 1}})
        self.assertEqual(res.attempts[0].error_kind, "bad_json")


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
