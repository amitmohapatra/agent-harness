"""A model-free chat completions endpoint for the stage 4 rehearsal (``DRY=1``): every request is
answered "dry run" with a fixed usage (100 in, 10 out), streamed when asked; ``/models`` lists
one model. It proves the runners start, write their rows, and that the table and the cap work;
it proves nothing about a model.

    python handoff/haiku/fake_endpoint.py <port>
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USAGE = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def _send(self, body: bytes, kind: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send(json.dumps({"object": "list", "data": [{"id": "dry", "object": "model"}]}).encode())

    def do_POST(self) -> None:
        asked = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        model = asked.get("model", "dry")
        if not asked.get("stream"):
            self._send(json.dumps({
                "id": "dry", "object": "chat.completion", "created": 0, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "dry run"}}],
                "usage": USAGE,
            }).encode())  # fmt: skip
            return
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "dry run"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": USAGE},
        ]
        body = "".join(
            "data: " + json.dumps({"id": "dry", "object": "chat.completion.chunk", "created": 0,
                                   "model": model, **c}) + "\n\n"
            for c in chunks
        ) + "data: [DONE]\n\n"  # fmt: skip
        self._send(body.encode(), "text/event-stream")


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
