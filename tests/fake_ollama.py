"""A stand-in for an Ollama server process, for process-stop tests.

Serves /api/version, /api/ps and streaming /v1/chat/completions. Like Ollama, it starts
with no model loaded and loads the model on the first chat request (taking --load-s).

    python tests/fake_ollama.py --port 21500 --pidfile /tmp/fake.pid
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--pidfile", required=True)
    ap.add_argument("--model", default="m")
    ap.add_argument("--load-s", type=float, default=0.2)
    ap.add_argument("--tokens", type=int, default=5)
    ap.add_argument("--token-delay", type=float, default=0.02)
    args = ap.parse_args()
    state = {"loaded": False}
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/version":
                self.reply({"version": "fake"})
            elif self.path == "/api/tags":
                self.reply({"models": [{"name": args.model, "model": args.model}]})
            elif self.path == "/api/ps":
                self.reply({"models": [{"name": args.model, "model": args.model}]
                            if state["loaded"] else []})
            else:
                self.send_error(404)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with lock:
                if not state["loaded"]:
                    time.sleep(args.load_s)
                    state["loaded"] = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(obj):
                data = (b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode())
                        + b"\n\n")
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            try:
                for i in range(args.tokens):
                    time.sleep(args.token_delay)
                    send({"choices": [{"index": 0, "delta": {"content": f"t{i} "},
                                       "finish_reason": None}]})
                send({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                send(b"[DONE]")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    with open(args.pidfile, "w") as f:
        f.write(str(os.getpid()))
    server.serve_forever()


if __name__ == "__main__":
    main()
