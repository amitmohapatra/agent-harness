"""A local stand-in for the metering proxy that freeconv's Claude cell is routed through.

    python meter.py --upstream https://api.anthropic.com --allow-anthropic \\
        --key-file <file holding the real key> --model claude-haiku-5-5 --cap 0.50 \\
        --checkout /home/user/wt-skills --port 18999 --ledger-file <path> --log <path>

What it does, and nothing else:

* ``/<job>/v1/<rest>`` is passed to ``<upstream>/v1/<rest>`` (query string kept) and the answer is
  streamed back as it arrives, byte for byte (no buffering: a server-sent event reaches the
  client as soon as the upstream sends it).
* The client's key (a dummy) is dropped; the real one, read once from ``--key-file``, is put on
  the upstream request in the client's own scheme (``x-api-key``, or ``Authorization: Bearer``).
  No key and no auth header is ever written: not to the log, an error body or the ledger.
* A request naming any model but ``--model`` is refused before it is forwarded; so is a
  POST/PUT/PATCH whose JSON body names no model, a HEAD or OPTIONS, and every request of a job
  whose ledger has reached ``--cap`` (a cap of 0 forwards nothing) or that had a whole billable
  answer whose usage could not be read (``unmetered``: its cap could not hold). A refusal
  is HTTP 400 with ``x-should-retry: false`` and an ``invalid_request_error`` body: the Claude
  Code CLI (2.1.325, bundled in claude_agent_sdk) retries 408, 409, 429, 5xx and some 401/403s,
  and never a 400 that says ``x-should-retry: false``.
* The ledger, per job, in US dollars, priced with the checkout's own table
  (``benchmark/cost/prices.py``) exactly as the harness prices Claude Code's usage: a plain
  answer's ``usage``; a stream's ``message_start`` usage overlaid by its last ``message_delta``
  usage; input, output, cache reads, and cache writes split 5-minute / 1-hour; the long-prompt
  card per request. An OpenAI-compatible ``chat/completions`` answer is counted from its
  ``usage`` too. Token counting (``messages/count_tokens``) and every other path cost nothing.
* ``GET /_ledger`` answers ``{job: {"usd": float, ...}}``, the shape freeconv's ``ledger_of``
  reads (it reads ``usd`` only).
* The access log has one line per request: method, job, path, status, bytes, seconds. A
  request outside ``/<job>/v1/...`` is logged (job ``-``), answered 404 and never forwarded.
* With ``--ledger-file`` an existing ledger is read at start: a restart keeps each job's
  spend and cap (a new run wants a new job name or a new file).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

#: Headers never passed on, either way: hop-by-hop ones, those the stand-in sets itself, and
#: the client's credentials (replaced by the real key).
HOP = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
                 "trailers", "transfer-encoding", "upgrade", "host", "content-length"})  # fmt: skip
CREDENTIALS = frozenset({"x-api-key", "authorization"})
#: A JSON answer kept to read its usage at most this large; a larger one passes uncounted.
KEPT_BYTES = 8 * 2**20


def refusal(message: str) -> Response:
    """A refusal the Claude Code CLI does not retry (see the module docstring)."""
    body = {"type": "error", "error": {"type": "invalid_request_error",
                                       "message": f"metering stand-in: {message}"}}  # fmt: skip
    return JSONResponse(body, status_code=400, headers={"x-should-retry": "false"})


class Ledger:
    """Each job's spend and counts, written to ``path`` (when given) after every change."""

    FIELDS = ("requests", "refused", "errors", "input_tokens", "output_tokens",
              "cache_read_tokens", "cache_write_tokens", "cache_write_1h_tokens",
              "long_card_requests", "unmetered")  # fmt: skip

    def __init__(self, prices: Any, price: Any, path: Path | None) -> None:
        self.prices, self.price, self.path = prices, price, path
        self.jobs: dict[str, dict[str, Any]] = {}
        if path is not None and path.exists():  # a restart goes on from what was spent
            self.jobs = {k: dict(v) for k, v in json.loads(path.read_text()).items()}

    def job(self, name: str) -> dict[str, Any]:
        found = self.jobs.setdefault(name, {"usd": 0.0})
        for field in self.FIELDS:
            found.setdefault(field, 0)
        return found

    def count(self, name: str, field: str) -> None:
        self.job(name)[field] += 1
        self.save()

    def priced(self, plain: int, output: int, read: int, written: int, hour: int) -> tuple[float, bool]:  # fmt: skip
        """What one request costs, as the harness prices Claude Code's usage
        (``adapters/claude.py``: every prompt token is input; ``complex.Spend.add``: the card
        its prompt picks)."""
        prompt = plain + read + written
        card = self.price.card(prompt)
        usd = self.prices.dollars(card, input_tokens=prompt, output_tokens=output, cached=read,
                                  written=written, written_1h=hour)  # fmt: skip
        return usd, card is not self.price

    def add(self, name: str, plain: int, output: int, read: int, written: int, hour: int) -> None:
        usd, long = self.priced(plain, output, read, written, hour)
        j = self.job(name)
        j["usd"] += usd
        j["input_tokens"] += plain
        j["output_tokens"] += output
        j["cache_read_tokens"] += read
        j["cache_write_tokens"] += written
        j["cache_write_1h_tokens"] += hour
        j["long_card_requests"] += long
        self.save()

    def snapshot(self) -> dict[str, Any]:
        return {name: {**j, "usd": round(j["usd"], 9)} for name, j in self.jobs.items()}

    def save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=1))
        os.replace(tmp, self.path)


def anthropic_tokens(usage: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """(plain input, output, cache read, cache written, of it kept an hour) of an Anthropic
    ``usage``: ``cache_creation_input_tokens`` is the write total, its ``cache_creation``
    split says how much is kept an hour (``budget.written_for_an_hour``)."""

    def n(key: str) -> int:
        return int(usage.get(key) or 0)

    split = usage.get("cache_creation")
    split = split if isinstance(split, dict) else {}
    hour = int(split.get("ephemeral_1h_input_tokens") or 0)
    written = n("cache_creation_input_tokens") or (
        int(split.get("ephemeral_5m_input_tokens") or 0) + hour
    )
    return n("input_tokens"), n("output_tokens"), n("cache_read_input_tokens"), written, min(hour, written)  # fmt: skip


def openai_tokens(usage: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """The same of an OpenAI-compatible ``usage`` (its prompt tokens include the cached)."""
    details = usage.get("prompt_tokens_details")
    read = int((details or {}).get("cached_tokens") or 0) if isinstance(details, dict) else 0
    prompt = int(usage.get("prompt_tokens") or 0)
    return max(prompt - read, 0), int(usage.get("completion_tokens") or 0), read, 0, 0


class Meter:
    """Reads an answer's usage as its bytes pass, never holding a stream back."""

    def __init__(self, kind: str | None, stream: bool) -> None:
        self.kind, self.stream = kind, stream  # kind: "anthropic", "openai" or None (free)
        self.buffer = bytearray()
        self.kept = bytearray()
        self.start: dict[str, Any] | None = None
        self.delta: dict[str, Any] = {}
        self.openai: dict[str, Any] | None = None

    def feed(self, chunk: bytes) -> None:
        if self.kind is None:
            return
        if not self.stream:
            if len(self.kept) + len(chunk) <= KEPT_BYTES:
                self.kept += chunk
            return
        self.buffer += chunk
        while (cut := self.buffer.find(b"\n")) >= 0:
            line, self.buffer = bytes(self.buffer[:cut]).rstrip(b"\r"), self.buffer[cut + 1 :]
            if line.startswith(b"data:"):
                self.event(line[5:].strip())

    def event(self, data: bytes) -> None:
        try:
            found = json.loads(data)
        except ValueError:
            return
        if not isinstance(found, dict):
            return
        if found.get("type") == "message_start":
            self.start = dict((found.get("message") or {}).get("usage") or {})
        elif found.get("type") == "message_delta" and isinstance(found.get("usage"), dict):
            self.delta.update({k: v for k, v in found["usage"].items() if v is not None})
        elif isinstance(found.get("usage"), dict):  # an OpenAI-compatible chunk with usage
            self.openai = found["usage"]

    def tokens(self) -> tuple[int, int, int, int, int] | None:
        """What the upstream reported it billed, or ``None`` when it reported nothing."""
        if self.kind is None:
            return None
        if not self.stream:
            try:
                usage = json.loads(bytes(self.kept)).get("usage")
            except (ValueError, AttributeError):
                return None
            if not isinstance(usage, dict):
                return None
            return anthropic_tokens(usage) if self.kind == "anthropic" else openai_tokens(usage)
        if self.kind == "anthropic":
            if self.start is None:
                return None
            return anthropic_tokens({**self.start, **self.delta})
        return openai_tokens(self.openai) if self.openai is not None else None


def build(upstream: str, key: str, model: str, cap: float, ledger: Ledger, log: Any) -> Starlette:
    root = upstream.rstrip("/").removesuffix("/v1")
    client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0), trust_env=True)

    def logged(method: str, job: str, path: str, status: int, size: int, began: float) -> None:
        log.write(f"{method} {job} {path} {status} {size} {time.monotonic() - began:.3f}\n")
        log.flush()

    async def relay(request: Request) -> Response:
        began = time.monotonic()
        job, rest = request.path_params["job"], request.path_params["rest"]
        shown = f"/v1/{rest}"
        if request.method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            answer = refusal(f"method {request.method} is not passed on")
            logged(request.method, job, shown, answer.status_code, len(answer.body), began)
            return answer
        body = await request.body()
        asked = None
        if body and "json" in request.headers.get("content-type", ""):
            try:
                parsed = json.loads(body)
                asked = parsed.get("model") if isinstance(parsed, dict) else None
            except ValueError:
                pass
        reason = None
        held = ledger.job(job)
        if held["usd"] >= cap:
            reason = f"job {job} reached its cap of ${cap}"
        elif held["unmetered"]:
            reason = f"job {job} had an answer whose usage could not be read: its cap cannot hold"
        elif request.method in ("POST", "PUT", "PATCH") and asked is None:
            reason = "a request that names no model (in a JSON body) is not passed on"
        elif asked is not None and asked != model:
            reason = f"model {str(asked)[:80]!r} is not allowed here; only {model}"
        if reason is not None:
            ledger.count(job, "refused")
            answer = refusal(reason)
            logged(request.method, job, shown, answer.status_code, len(answer.body), began)
            return answer
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP | CREDENTIALS}
        headers["accept-encoding"] = "identity"  # the bytes pass as sent, and can be read
        if "authorization" in request.headers and "x-api-key" not in request.headers:
            headers["authorization"] = f"Bearer {key}"
        else:
            headers["x-api-key"] = key
        url = httpx.URL(f"{root}/v1/{rest}", query=request.url.query.encode())
        try:
            sent = client.build_request(request.method, url, headers=headers, content=body)
            answer = await client.send(sent, stream=True)
        except httpx.HTTPError as exc:
            ledger.count(job, "errors")
            failed = JSONResponse({"type": "error", "error": {
                "type": "api_error", "message": f"metering stand-in: upstream {type(exc).__name__}"}},
                status_code=502)  # fmt: skip
            logged(request.method, job, shown, 502, len(failed.body), began)
            return failed
        kind = ("anthropic" if rest.rstrip("/").endswith("messages")
                else "openai" if rest.rstrip("/").endswith("chat/completions") else None)  # fmt: skip
        if answer.status_code != 200:
            kind = None  # an error answer bills nothing
        stream = "text/event-stream" in answer.headers.get("content-type", "")
        meter = Meter(kind, stream)
        ledger.count(job, "requests")
        if answer.status_code >= 400:
            ledger.count(job, "errors")

        async def passed() -> Any:
            size, ended = 0, False
            try:
                async for chunk in answer.aiter_raw():
                    size += len(chunk)
                    meter.feed(chunk)
                    yield chunk
                ended = True
            finally:
                # the books first: a client that leaves cancels this, and the close may not end
                tokens = meter.tokens()
                if tokens is not None:
                    ledger.add(job, *tokens)
                elif kind is not None and ended:  # a whole billable answer with no usage read
                    ledger.count(job, "unmetered")
                logged(request.method, job, shown, answer.status_code, size, began)
                await answer.aclose()

        kept = {k: v for k, v in answer.headers.items() if k.lower() not in HOP}
        return StreamingResponse(passed(), status_code=answer.status_code, headers=kept)

    async def spent(request: Request) -> Response:
        return JSONResponse(ledger.snapshot())

    async def nowhere(request: Request) -> Response:
        """Anything outside ``/<job>/v1/...``: logged, never forwarded."""
        answer = JSONResponse({"type": "error", "error": {"type": "not_found_error",
                                                          "message": "metering stand-in: no route"}},
                              status_code=404, headers={"x-should-retry": "false"})  # fmt: skip
        logged(request.method, "-", request.url.path[:200], 404, len(answer.body), time.monotonic())
        return answer

    every = ["GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"]
    return Starlette(routes=[Route("/_ledger", spent, methods=["GET"]),
                             Route("/{job}/v1/{rest:path}", relay, methods=every),
                             Route("/{anything:path}", nowhere, methods=every)])  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--upstream", required=True, help="the API's origin, e.g. http://127.0.0.1:9")
    p.add_argument("--key-file", required=True, help="a file holding the real key (read once)")
    p.add_argument("--model", required=True, help="the one model allowed")
    p.add_argument("--cap", type=float, required=True, help="US dollars per job")
    p.add_argument("--checkout", required=True, help="the repo checkout whose prices are used")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18999)
    p.add_argument("--ledger-file", default=None)
    p.add_argument("--log", default=None, help="the access log (default: stderr)")
    p.add_argument("--allow-anthropic", action="store_true",
                   help="allow Anthropic's own host as upstream (a paid run)")  # fmt: skip
    args = p.parse_args(argv)
    host = (urlsplit(args.upstream).hostname or "").lower()
    if urlsplit(args.upstream).scheme not in ("http", "https") or not host:
        p.error("--upstream is an http(s) origin")
    if (host == "anthropic.com" or host.endswith(".anthropic.com")) and not args.allow_anthropic:
        p.error(f"--upstream is Anthropic's own host ({host}): pass --allow-anthropic to spend")
    if not math.isfinite(args.cap) or args.cap < 0:
        p.error("--cap is a finite number of dollars, 0 or more")
    sys.path.insert(0, str(Path(args.checkout).resolve()))
    from benchmark.cost import prices  # the checkout's own table

    price = prices.price_of(args.model)
    if price is None:
        p.error(f"{args.model} has no price in {args.checkout}/benchmark/cost/prices.py")
    key = Path(args.key_file).read_text().strip()
    if not key:
        p.error("--key-file is empty")
    log = open(args.log, "a", buffering=1) if args.log else sys.stderr  # noqa: SIM115
    ledger = Ledger(prices, price, Path(args.ledger_file) if args.ledger_file else None)
    ledger.save()
    log.write(f"meter: upstream {host}, model {args.model}, cap ${args.cap} per job, "
              f"listening on {args.host}:{args.port}\n")  # fmt: skip
    log.flush()
    app = build(args.upstream, key, args.model, args.cap, ledger, log)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
