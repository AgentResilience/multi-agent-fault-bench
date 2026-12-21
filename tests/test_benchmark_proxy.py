"""benchmark.py must not send loopback traffic through a system or VPN proxy.

The fault proxy and local servers listen on 127.0.0.1; if HTTP_PROXY is set (e.g. by a
VPN), requests would otherwise route that traffic through the proxy and add its latency.
"""

import json
import os
import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import benchmark  # noqa: E402


class _SSE(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        for piece in ("Hello", " world"):
            data = b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode()
            self._chunk(data + b"\n\n")
        self._chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")

    def _chunk(self, data):
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def log_message(self, *args):
        pass


def _dead_proxy():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


class TestLoopbackIgnoresProxy(unittest.TestCase):

    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _SSE)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"
        benchmark.drop_session(self.url)
        benchmark.drop_session("http://example.com/")

    def tearDown(self):
        benchmark.drop_session(self.url)
        benchmark.drop_session("http://example.com/")
        self.server.shutdown()
        self.server.server_close()

    def test_is_loopback(self):
        for url in ("http://127.0.0.1:18080/v1", "http://localhost:11434/v1",
                    "http://LOCALHOST/x", "http://[::1]:8000/v1", "http://127.4.5.6/"):
            self.assertTrue(benchmark.is_loopback(url), url)
        for url in ("https://api.groq.com/openai/v1", "http://10.0.0.5:11434/v1",
                    "http://127.example.com/", "", None):
            self.assertFalse(benchmark.is_loopback(url), url)

    def test_loopback_request_bypasses_proxy_env(self):
        dead = _dead_proxy()
        env = {k: dead for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy",
                                 "ALL_PROXY", "all_proxy")}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("NO_PROXY", None)
            os.environ.pop("no_proxy", None)
            rec = benchmark.stream_once(self.url, {}, {"model": "m"}, 2, 5)
        self.assertEqual(rec["status"], 200, rec["error"])
        self.assertEqual(rec["n_chunks"], 2)
        self.assertIsNotNone(rec["ttft_s"])

    def test_remote_session_still_uses_env(self):
        # Cloud URLs keep the normal behaviour, so a VPN can still reach them.
        self.assertFalse(benchmark.session(self.url).trust_env)
        self.assertTrue(benchmark.session("http://example.com/").trust_env)
        self.assertTrue(benchmark.session().trust_env)

    def test_failed_request_drops_only_its_session(self):
        remote = benchmark.session("http://example.com/")
        dead = _dead_proxy() + "/v1/chat/completions"
        rec = benchmark.stream_once(dead, {}, {"model": "m"}, 1, 1)
        self.assertEqual(rec["status"], -1)
        self.assertIs(benchmark.session("http://example.com/"), remote)



class TestTimeline(unittest.TestCase):
    """Request epochs come from the run's clock anchor, like the proxies' event logs, so
    outage windows line up with requests even when the wall clock has drifted."""

    def test_request_epochs_use_the_shared_clock(self):
        from types import SimpleNamespace
        rec = {"status": 200, "ttft_s": 0.1, "total_s": 0.5, "completion_tokens": 3,
               "n_chunks": 3, "error": "", "req_bytes": 1, "resp_bytes": 1}
        args = SimpleNamespace(strategy="single", url="http://127.0.0.1:1/v1/chat/completions",
                               model="m", connect_timeout=1, timeout=1, endpoint_label="edge")
        with mock.patch.object(benchmark, "stream_once", return_value=dict(rec)), \
                mock.patch.object(benchmark.clock, "now", side_effect=[1000.0, 1000.5]), \
                mock.patch("time.time", return_value=5.0):
            out = benchmark.do_request(args, {}, lambda model: {})
        self.assertEqual((out["t_start_epoch"], out["t_end_epoch"]), (1000.0, 1000.5))


if __name__ == "__main__":
    unittest.main()
