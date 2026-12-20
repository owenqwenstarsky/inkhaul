#!/usr/bin/env python3
# Stand-in for llama-server in the worker tests: same CLI shape, a few routes.

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

START = time.time()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    args, extra = ap.parse_known_args()

    if os.environ.get("FAKE_EXIT_AT_START"):
        sys.exit(3)
    load_s = float(os.environ.get("FAKE_LOAD_SECONDS", "0"))
    state = {"argv": sys.argv[1:], "extra": extra, "model": args.m,
             "env": {k: v for k, v in os.environ.items() if k.startswith(("LLAMA_", "HF_"))}}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def send_json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if time.time() - START < load_s:
                return self.send_json(503, {"error": {"message": "Loading model", "type": "unavailable_error", "code": 503}})
            if self.path == "/health":
                return self.send_json(200, {"status": "ok"})
            if self.path == "/props":
                return self.send_json(200, {"total_slots": int(os.environ.get("LLAMA_ARG_N_PARALLEL", "4"))})
            if self.path == "/v1/models":
                return self.send_json(200, {"object": "list", "data": [{"id": "fake"}]})
            if self.path == "/state":
                return self.send_json(200, state)
            if self.path == "/crash":
                os._exit(7)
            return self.send_json(404, {"error": {"message": "not found", "type": "not_found_error", "code": 404}})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/v1/chat/completions":
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for word in ["h\u00e9", "llo", "!"]:
                        ev = "data: " + json.dumps({"choices": [{"delta": {"content": word}}]}, ensure_ascii=False) + "\n\n"
                        raw = ev.encode()
                        # split inside the multibyte char to check the decoder
                        cut = raw.find("\u00e9".encode()) + 1 or 12
                        for part in (raw[:cut], raw[cut:]):
                            self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                            self.wfile.flush()
                    tail = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(tail):x}\r\n".encode() + tail + b"\r\n0\r\n\r\n")
                    return
                return self.send_json(200, {"echo": body, "choices": [{"message": {"content": "ok"}}]})
            if self.path == "/completion":
                return self.send_json(200, {"content": "native", "echo": body})
            return self.send_json(400, {"error": {"message": "bad route", "type": "invalid_request_error", "code": 400}})

    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
