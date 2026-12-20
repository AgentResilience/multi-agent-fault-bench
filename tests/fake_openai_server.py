"""Scriptable OpenAI-compatible streaming server for testing the real client.

Behaviour is chosen per attempt by matching the X-Attempt-ID header against fnmatch
patterns. Each script is a dict; every key is optional:

    chunks          content pieces to stream (default ["Hello", " world"])
    role_first      send a role-only chunk before the content (default True)
    status          HTTP status; anything but 200 sends `error_body` and stops
    delay_error_body  seconds between the error status line and its body
    delay_headers   seconds to wait before sending the status line
    delay_first     seconds between the headers and the first content chunk
    gap             seconds between content chunks
    stall_after     stop sending (but keep the socket open) after N content chunks
    cut_after       reset the connection in the middle of the chunk after N content chunks
    cut_pause       seconds to wait before the cut so earlier chunks are read (default 0.2)
    garbage_after   send a broken chunk-size line after N content chunks, then close
    bad_json_after  send an unparseable data line after N content chunks
    error_chunk     send {"error": {"message": ...}} and close without [DONE]
    reset_before_headers  read the request, then reset the connection
    end             "done" (default) or "close" (end the body cleanly without [DONE])
    finish_reason   "stop" (default) or "length"
    multiline       send each JSON event over several data: lines
    no_blank_lines  leave out the blank line between events
    usage           dict for the usage chunk, a list of dicts for several usage chunks,
                    or None to omit it
"""

from __future__ import annotations

import fnmatch
import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_USAGE = {"prompt_tokens": 12, "completion_tokens": 2,
                 "prompt_tokens_details": {"cached_tokens": 4}}


class FakeOpenAIServer:
    def __init__(self, scripts=None):
        self.scripts = dict(scripts or {})
        self.requests = []                   # (headers dict, body dict) per request
        self.paths = []                      # request path (with query) per request
        self.connections = 0
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):    # keep test output quiet
                pass

            def setup(self):
                super().setup()
                with server._lock:
                    server.connections += 1

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                try:
                    raw = self.rfile.read(length)
                except ConnectionError:       # reset mid-request, as fault tests do
                    raw = b""
                if len(raw) < length:         # cut off: an incomplete request is not one
                    self.close_connection = True
                    return
                body = json.loads(raw or b"{}")
                headers = {k.lower(): v for k, v in self.headers.items()}
                with server._lock:
                    server.requests.append((headers, body))
                    server.paths.append(self.path)
                script = server.script_for(headers.get("x-attempt-id", ""))
                try:
                    server.respond(self, script, body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass                     # the client went away; that is the test
                self.close_connection = True

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def script_for(self, attempt_id):
        for pattern, script in self.scripts.items():
            if fnmatch.fnmatchcase(attempt_id, pattern):
                return script
        return {}

    # ------------------------------------------------------------------ responding
    @staticmethod
    def _reset(handler):
        sock = handler.connection
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.close()

    def respond(self, h, s, body):
        if s.get("reset_before_headers"):
            self._reset(h)
            return
        time.sleep(s.get("delay_headers", 0))
        status = s.get("status", 200)
        if status != 200:
            payload = json.dumps({"error": {"message": s.get("error_body", "unavailable")}})
            h.send_response(status)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(payload)))
            h.send_header("Connection", "close")
            h._headers_buffer.append(b"\r\n")      # end of headers, not sent yet
            head, h._headers_buffer = b"".join(h._headers_buffer), []
            if s.get("delay_error_body"):
                h.wfile.write(head)                  # body stalls after the headers
                h.wfile.flush()
                time.sleep(s["delay_error_body"])
                h.wfile.write(payload.encode())
            else:                                    # like real servers: one write
                h.wfile.write(head + payload.encode())
            h.wfile.flush()
            return
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Transfer-Encoding", "chunked")
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.flush()

        def send(obj_or_raw):
            if isinstance(obj_or_raw, bytes):
                data = obj_or_raw
            else:
                text = json.dumps(obj_or_raw, indent=1 if s.get("multiline") else None)
                data = b"".join(b"data: " + line.encode() + b"\n"
                                for line in text.split("\n"))
                if not s.get("no_blank_lines"):
                    data += b"\n"
            h.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            h.wfile.flush()

        def delta(**kw):
            return {"id": "x", "object": "chat.completion.chunk", "model": body.get("model"),
                    "choices": [{"index": 0, "delta": kw, "finish_reason": None}]}

        if s.get("role_first", True):
            send(delta(role="assistant", content=""))
        time.sleep(s.get("delay_first", 0))
        chunks = s.get("chunks", ["Hello", " world"])
        for i, piece in enumerate(chunks):
            if i == s.get("stall_after"):
                time.sleep(s.get("stall_s", 3.0))
                return
            if i == s.get("cut_after"):
                # A reset makes the kernel drop data the client has not read yet, so give
                # the client time to read the earlier chunks; otherwise the test is racy.
                time.sleep(s.get("cut_pause", 0.2))
                h.wfile.write(b"40\r\ndata: {\"choi")      # half a chunk, then reset
                h.wfile.flush()
                self._reset(h)
                return
            if i == s.get("garbage_after"):
                h.wfile.write(b"zz\r\n")
                h.wfile.flush()
                return
            if i == s.get("bad_json_after"):
                send(b"data: {not json\n\n")
                return
            if i:
                time.sleep(s.get("gap", 0))
            send(delta(content=piece))
        if "error_chunk" in s:
            send({"error": {"message": s["error_chunk"]}})
            h.wfile.write(b"0\r\n\r\n")
            return
        final = delta()
        final["choices"][0]["finish_reason"] = s.get("finish_reason", "stop")
        send(final)
        usage = s.get("usage", DEFAULT_USAGE)
        for report in (usage if isinstance(usage, list) else [usage]):
            if report is not None:
                send({"id": "x", "object": "chat.completion.chunk", "choices": [],
                      "usage": report})
        if s.get("end", "done") == "done":
            send(b"data: [DONE]\n\n")
        h.wfile.write(b"0\r\n\r\n")                    # clean end of the chunked body
        h.wfile.flush()


def closed_port() -> int:
    """A local port with nothing listening on it (connection refused)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port
