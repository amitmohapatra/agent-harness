"""The spend meter: a reverse proxy between the Bifrost gateway and Anthropic's API.

Bifrost's Anthropic provider has ``network_config.base_url`` set to this proxy, so every model
call of the job (the harness's, the Claude Code CLI's, Kimi Code's, the memory service's) passes
here on its way to ``--upstream``. For each one it:

* refuses a model other than the ones allowed (``--allow``, the owner's ``claude-haiku-5-5``),
  with a 400 the caller does not retry;
* refuses every call once the job's spend reaches ``--cap`` US dollars (a 400 too: a 429 or 5xx
  would be retried), so a loop cannot run away;
* forwards it unchanged (streaming passes through as it arrives), reads the usage Anthropic
  answers (``usage`` of a reply; ``message_start`` / ``message_delta`` of a stream) and appends
  a line to ``--ledger`` (JSONL): path, model, status, tokens, dollars. Never a header, a key or
  a prompt.

Prices are ``claude-haiku-5-5``'s card from agent-harness ``benchmark/cost/prices.py`` (USD per
million tokens): input 0.10, cache read 0.01, 5-minute cache write 0.125, output 0.50; a request
whose prompt is over 100,000 tokens is priced on its long card (0.50 / 0.05 / 0.625 / 2.50).

Standard library only.  ``python meter.py --port 18099 --ledger meter.jsonl --cap 5``
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

#: USD per million tokens: input, cache read, cache write (5 min), output; the long card past
#: LONG_FROM prompt tokens.
CARD = (0.10, 0.01, 0.125, 0.50)
LONG = (0.50, 0.05, 0.625, 2.50)
LONG_FROM = 100_000
#: Request headers not forwarded (hop-by-hop, and the encoding: the reply is read for usage).
DROP_REQUEST = {"host", "connection", "keep-alive", "proxy-connection", "transfer-encoding",
                "te", "trailer", "upgrade", "accept-encoding", "content-length"}
DROP_REPLY = {"connection", "keep-alive", "transfer-encoding", "content-length",
              "content-encoding", "trailer", "upgrade"}


def dollars(usage: dict[str, int]) -> float:
    inp = usage.get("input_tokens", 0)
    read = usage.get("cache_read_input_tokens", 0)
    write = usage.get("cache_creation_input_tokens", 0)
    out = usage.get("output_tokens", 0)
    card = LONG if inp + read + write > LONG_FROM else CARD
    return (inp * card[0] + read * card[1] + write * card[2] + out * card[3]) / 1e6


class Ledger:
    def __init__(self, path: str, cap: float) -> None:
        self.path, self.cap = path, cap
        self.usd = 0.0
        self.lock = threading.Lock()

    def over(self) -> bool:
        with self.lock:
            return self.usd >= self.cap

    def write(self, row: dict) -> None:
        with self.lock:
            self.usd += row.get("usd", 0.0)
            row["spent"] = round(self.usd, 6)
            with open(self.path, "a") as out:
                out.write(json.dumps(row) + "\n")


def usage_of_stream(lines: list[bytes]) -> dict[str, int]:
    """The usage a stream's events report: message_start's, updated by each message_delta."""
    usage: dict[str, int] = {}
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        try:
            event = json.loads(raw[5:].strip() or b"{}")
        except ValueError:
            continue
        if event.get("type") == "message_start":
            usage.update({k: v for k, v in (event.get("message", {}).get("usage") or {}).items()
                          if isinstance(v, int)})
        elif event.get("type") == "message_delta":
            usage.update({k: v for k, v in (event.get("usage") or {}).items()
                          if isinstance(v, int)})
    return usage


def make_handler(upstream: str, ledger: Ledger, allow: set[str], dump: str | None = None):
    up = urlsplit(upstream)
    counter = iter(range(1, 10**9))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # no request lines
            return

        def refuse(self, status: int, message: str, model: str | None) -> None:
            body = json.dumps({"type": "error", "error": {
                "type": "invalid_request_error", "message": f"services meter: {message}"}}).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            ledger.write({"t": time.time(), "path": self.path.split("?")[0], "model": model,
                          "status": status, "refused": message, "usd": 0.0})

        def forward(self) -> None:
            started = time.monotonic()
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length else b""
            path = self.path.split("?")[0]
            model = None
            if body and self.command == "POST":
                try:
                    model = json.loads(body).get("model")
                except ValueError:
                    model = None
            charged = self.command == "POST" and path.endswith("/messages")
            if dump and charged:  # the diagnostic suite: each model request's body, kept
                with open(f"{dump}/{time.time():.6f}-{next(counter):06d}.json", "wb") as kept:
                    kept.write(body)
            if charged and model not in allow:
                return self.refuse(400, f"model {model!r} is not allowed (only "
                                   f"{', '.join(sorted(allow))})", model)
            if charged and ledger.over():
                return self.refuse(400, f"the job's spend cap ${ledger.cap:g} is reached", model)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in DROP_REQUEST}
            headers["accept-encoding"] = "identity"
            conn_type = (http.client.HTTPSConnection if up.scheme == "https"
                         else http.client.HTTPConnection)
            conn = conn_type(up.hostname, up.port, timeout=600)
            try:
                conn.request(self.command, self.path, body=body or None, headers=headers)
                reply = conn.getresponse()
                self.send_response(reply.status)
                for k, v in reply.getheaders():
                    if k.lower() not in DROP_REPLY:
                        self.send_header(k, v)
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                streamed = "text/event-stream" in (reply.getheader("content-type") or "")
                kept: list[bytes] = []
                buffer = b""
                while True:
                    chunk = reply.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                    if streamed:
                        buffer += chunk
                        *done, buffer = buffer.split(b"\n")
                        kept += [line for line in done if b"usage" in line]
                    else:
                        kept.append(chunk)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            finally:
                conn.close()
            usage: dict[str, int] = {}
            if streamed:
                usage = usage_of_stream([*kept, buffer])
            elif charged:
                try:
                    usage = {k: v for k, v in (json.loads(b"".join(kept)).get("usage") or {}).items()
                             if isinstance(v, int)}
                except ValueError:
                    usage = {}
            ledger.write({"t": time.time(), "path": path, "method": self.command, "model": model,
                          "status": reply.status, "stream": streamed,
                          "ms": int((time.monotonic() - started) * 1000), **usage,
                          "usd": round(dollars(usage), 8) if charged else 0.0})

        do_GET = do_POST = do_DELETE = do_PUT = do_PATCH = forward

    return Handler


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--ledger", required=True)
    p.add_argument("--cap", type=float, required=True, help="US dollars for the whole job")
    p.add_argument("--upstream", default="https://api.anthropic.com")
    p.add_argument("--allow", default="claude-haiku-5-5", help="comma-separated model names")
    p.add_argument("--dump", help="a folder each model request's body is written to (diag)")
    a = p.parse_args(argv)
    ledger = Ledger(a.ledger, a.cap)
    server = ThreadingHTTPServer(("127.0.0.1", a.port),
                                 make_handler(a.upstream, ledger, set(a.allow.split(",")), a.dump))
    server.daemon_threads = True
    sys.stdout.write(f"meter on 127.0.0.1:{a.port} -> {a.upstream}, cap ${a.cap:g}\n")
    sys.stdout.flush()
    server.serve_forever()


if __name__ == "__main__":
    main()
