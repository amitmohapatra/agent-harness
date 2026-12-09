"""The metering stand-in (meter.py) against a stub upstream on localhost: no real model, no
real key, no network beyond 127.0.0.1. Run with:

    PYTHONPATH=/home/user/wt-skills/src:/home/user/wt-skills \\
      /home/user/wt-skills/.venv/bin/python -m pytest -p no:cacheprovider -q test_meter.py
"""

from __future__ import annotations

import asyncio
import json
import math
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
CHECKOUT = "/home/user/wt-skills"
MODEL = "claude-haiku-5-5"
REAL = "sk-REAL-test-key-7f3a9c"  # a dummy standing in for the real key: never sent anywhere
DUMMY = "dummy"
CAP = 0.05


# --------------------------------------------------------------------------- stub upstream
class Stub:
    """An Anthropic-shaped upstream: records what it received, answers by the body's
    ``stub`` field, and keeps the exact bytes it sent."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        self.sent: dict[str, bytes] = {}
        self.gate = threading.Event()
        self.gate_was_open: bool | None = None
        self.hang_closed = threading.Event()

    def app(self) -> Starlette:
        async def any_path(request: Request) -> Response:
            body = await request.body()
            self.received.append({"method": request.method, "path": request.url.path,
                                  "query": request.url.query, "headers": dict(request.headers),
                                  "body": body})  # fmt: skip
            if request.url.path.endswith("/count_tokens"):
                return self.raw("count", 200, b'{"input_tokens":1234}')
            if request.method == "GET":
                return self.raw("models", 200, b'{"data":[{"id":"claude-haiku-5-5"}]}')
            asked = json.loads(body) if body else {}
            how = asked.get("stub", "plain")
            if how == "plain":
                answer = {"id": "msg_1", "type": "message", "role": "assistant",
                          "content": [{"type": "text", "text": "hi"}], "model": MODEL,
                          "stop_reason": "end_turn", "usage": asked["usage"]}  # fmt: skip
                return self.raw(asked.get("tag", "plain"), 200, json.dumps(answer).encode())
            if how == "openai":
                answer = {"object": "chat.completion", "choices": [], "usage": asked["usage"]}
                return self.raw("openai", 200, json.dumps(answer).encode())
            if how in ("429", "529", "500"):
                kind = {"429": "rate_limit_error", "529": "overloaded_error", "500": "api_error"}
                err = json.dumps({"type": "error", "error": {"type": kind[how], "message": "x"}})
                extra = {"retry-after": "7"} if how == "429" else {}
                return self.raw(how, int(how), err.encode(), extra)
            if how == "nousage":  # a whole 200 that says nothing of its usage
                return self.raw("nousage", 200, b'{"id":"msg_3","type":"message","content":[]}')
            if how in ("stream", "drop", "hang"):
                return StreamingResponse(self.events(asked, how), media_type="text/event-stream")
            return JSONResponse({"error": "no such stub"}, status_code=418)

        return Starlette(routes=[Route("/{p:path}", any_path,
                                       methods=["GET", "POST", "PUT", "PATCH", "DELETE"])])  # fmt: skip

    def raw(self, tag: str, status: int, body: bytes, headers: dict[str, str] | None = None) -> Response:  # fmt: skip
        self.sent[tag] = body
        return Response(body, status_code=status, media_type="application/json", headers=headers)

    async def events(self, asked: dict[str, Any], how: str) -> Any:
        def ev(name: str, data: dict[str, Any]) -> bytes:
            return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()

        start = ev("message_start", {"type": "message_start", "message": {
            "id": "msg_2", "type": "message", "role": "assistant", "content": [], "model": MODEL,
            "usage": asked["start_usage"]}})  # fmt: skip
        out = [start]
        self.sent[how] = start
        yield start
        if how == "drop":
            await asyncio.sleep(0.2)
            raise RuntimeError("stub drops the stream")  # the connection is cut mid-body
        if how == "hang":  # the rest never comes: the client leaves first
            try:
                await asyncio.sleep(10)
            finally:
                self.hang_closed.set()
            return
        # the rest only once the client has the first event (the test opens the gate then)
        self.gate_was_open = await asyncio.to_thread(self.gate.wait, 10)
        rest = [
            ev("content_block_start", {"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "text", "text": ""}}),
            ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                       "delta": {"type": "text_delta", "text": "hello"}}),
            ev("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                 "usage": asked["delta_usage"]}),
            ev("message_stop", {"type": "message_stop"}),
        ]  # fmt: skip
        for chunk in rest:
            out.append(chunk)
            yield chunk
        self.sent[how] = b"".join(out)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(url: str) -> None:
    for _ in range(100):
        try:
            httpx.get(url, timeout=0.5)
            return
        except httpx.HTTPError:
            time.sleep(0.05)
    raise RuntimeError(f"{url} did not come up")


@pytest.fixture(scope="module")
def stub() -> Any:
    s = Stub()
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(s.app(), host="127.0.0.1", port=port,
                                           log_level="critical", access_log=False))  # fmt: skip
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_up(f"http://127.0.0.1:{port}/health")
    s.port = port  # type: ignore[attr-defined]
    yield s
    server.should_exit = True
    thread.join(5)


class Meter:
    def __init__(self, folder: Path, upstream_port: int, cap: float) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "key").write_text(REAL + "\n")
        self.port = free_port()
        self.log, self.ledger, self.stderr = folder / "access.log", folder / "ledger.json", folder / "stderr"  # fmt: skip
        self.proc = subprocess.Popen(
            [sys.executable, str(HERE / "meter.py"), "--upstream", f"http://127.0.0.1:{upstream_port}",
             "--key-file", str(folder / "key"), "--model", MODEL, "--cap", str(cap),
             "--checkout", CHECKOUT, "--port", str(self.port), "--log", str(self.log),
             "--ledger-file", str(self.ledger)],
            stdout=subprocess.DEVNULL, stderr=self.stderr.open("w"),
        )  # fmt: skip
        self.base = f"http://127.0.0.1:{self.port}"
        wait_up(f"{self.base}/_ledger")
        self.bodies: list[bytes] = []  # everything the stand-in answered the tests

    def post(self, job: str, payload: dict[str, Any], path: str = "v1/messages") -> httpx.Response:
        r = httpx.post(f"{self.base}/{job}/{path}", json={"model": MODEL, **payload},
                       headers={"x-api-key": DUMMY, "anthropic-version": "2023-06-01"}, timeout=10)  # fmt: skip
        self.bodies.append(r.content)
        return r

    def spent(self) -> dict[str, Any]:
        r = httpx.get(f"{self.base}/_ledger", timeout=5)
        self.bodies.append(r.content)
        return r.json()

    def written(self) -> str:
        """Everything the stand-in wrote: its log, its stderr, its ledger, its answers."""
        parts = [p.read_text() for p in (self.log, self.stderr, self.ledger) if p.exists()]
        return "\n".join(parts) + b"\n".join(self.bodies).decode(errors="replace")

    def check(self) -> None:
        """Nothing the stand-in wrote holds a key or an auth header; each access line holds
        method, job, path, status, bytes and seconds."""
        written = self.written()
        assert self.log.read_text().strip() and self.ledger.read_text().strip()
        assert REAL not in written and "REAL-test" not in written and DUMMY not in written
        assert "x-api-key" not in written.lower() and "authorization" not in written.lower()
        for line in self.log.read_text().splitlines():
            if line.startswith("meter: "):  # a start line
                continue
            method, job, path, status, size, seconds = line.split(" ")
            assert method in ("GET", "POST", "HEAD") and path.startswith("/") and status.isdigit()
            assert job and size.isdigit() and float(seconds) >= 0

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait(5)
        self.check()  # its stderr whole, tracebacks included


@pytest.fixture(scope="module")
def meter(stub: Stub, tmp_path_factory: Any) -> Any:
    m = Meter(tmp_path_factory.mktemp("meter"), stub.port, CAP)  # type: ignore[attr-defined]
    yield m
    m.stop()


def usage(i: int = 0, o: int = 0, read: int = 0, w5: int = 0, w1: int = 0) -> dict[str, Any]:
    return {"input_tokens": i, "output_tokens": o, "cache_read_input_tokens": read,
            "cache_creation_input_tokens": w5 + w1,
            "cache_creation": {"ephemeral_5m_input_tokens": w5, "ephemeral_1h_input_tokens": w1}}  # fmt: skip


def harness_usd(u: dict[str, Any]) -> float:
    """What the harness's own accounting charges for this usage: Claude Code's usage as
    ``adapters/claude.py`` reports it, priced by ``complex.Spend.add``."""
    from trellis.harness import budget

    from benchmark.cost import complex as cx
    from benchmark.cost import prices

    cached, written = u["cache_read_input_tokens"], u["cache_creation_input_tokens"]
    spend = cx.Spend(prices.price_of(MODEL), None)
    spend.add(u["input_tokens"] + cached + written, u["output_tokens"], cached, written,
              written_1h=budget.written_for_an_hour(u))  # fmt: skip
    return spend.usd


# --------------------------------------------------------------------------- 1. pass-through
def test_1_plain_answer_passes_byte_for_byte(meter: Meter, stub: Stub) -> None:
    r = meter.post("p1", {"stub": "plain", "tag": "p1", "usage": usage(10, 5)})
    assert r.status_code == 200 and r.content == stub.sent["p1"]


def test_1_stream_passes_byte_for_byte_and_unbuffered(meter: Meter, stub: Stub) -> None:
    payload = {"model": MODEL, "stream": True, "stub": "stream",
               "start_usage": usage(1000, 1, 3000, 300, 200),
               "delta_usage": {"output_tokens": 200}}  # fmt: skip
    got = b""
    with httpx.stream("POST", f"{meter.base}/s1/v1/messages?beta=true", json=payload,
                      headers={"x-api-key": DUMMY}, timeout=8) as r:  # fmt: skip
        chunks = r.iter_raw()
        while b"\n\n" not in got:  # the first event, while the stub still holds the rest
            got += next(chunks)
        first_before_rest = not stub.gate.is_set()
        stub.gate.set()
        for chunk in chunks:
            got += chunk
    assert first_before_rest and stub.gate_was_open is True  # the stub sent the rest only after
    assert got.startswith(b"event: message_start") and got == stub.sent["stream"]
    assert stub.received[-1]["query"] == "beta=true"


# --------------------------------------------------------------------------- 2. ledger
CLASSES = {
    # job: (usage, hand-calculated US dollars on claude-haiku-5-5's cards)
    "c-input": (usage(i=10_000), 10_000 * 0.10 / 1e6),
    "c-output": (usage(o=4_000), 4_000 * 0.50 / 1e6),
    "c-read": (usage(read=50_000), 50_000 * 0.01 / 1e6),
    "c-write5m": (usage(w5=8_000), 8_000 * 0.125 / 1e6),
    "c-write1h": (usage(w1=5_000), 5_000 * 0.20 / 1e6),
    # prompt 110,000 > 100,000: every token on the long card
    "c-long": (usage(i=90_000, read=20_000, o=1_000), (90_000 * 0.50 + 20_000 * 0.05 + 1_000 * 2.50) / 1e6),  # fmt: skip
}


@pytest.mark.parametrize("job", list(CLASSES))
def test_2_each_price_class_matches_the_hand_figure_and_the_harness(meter: Meter, job: str) -> None:
    u, hand = CLASSES[job]
    assert meter.post(job, {"stub": "plain", "tag": job, "usage": u}).status_code == 200
    got = meter.spent()[job]
    assert math.isclose(got["usd"], hand, rel_tol=1e-9, abs_tol=1e-12), (got, hand)
    assert math.isclose(got["usd"], harness_usd(u), rel_tol=1e-9, abs_tol=1e-12)
    assert got["requests"] == 1 and got["long_card_requests"] == (job == "c-long")


def test_2_a_stream_is_priced_from_message_start_and_the_last_delta(meter: Meter) -> None:
    got = meter.spent()["s1"]  # test_1's stream: start usage, then 200 output in the delta
    hand = (1000 * 0.10 + 3000 * 0.01 + 300 * 0.125 + 200 * 0.20 + 200 * 0.50) / 1e6
    assert math.isclose(got["usd"], hand, rel_tol=1e-9)
    assert math.isclose(got["usd"], harness_usd({**usage(1000, 200, 3000, 300, 200)}), rel_tol=1e-9)
    assert (got["input_tokens"], got["output_tokens"], got["cache_read_tokens"],
            got["cache_write_tokens"], got["cache_write_1h_tokens"]) == (1000, 200, 3000, 500, 200)  # fmt: skip


def test_2_token_counting_and_other_paths_cost_nothing(meter: Meter, stub: Stub) -> None:
    r = meter.post("t1", {"messages": []}, path="v1/messages/count_tokens")
    assert r.status_code == 200 and r.content == stub.sent["count"]
    r = httpx.get(f"{meter.base}/t1/v1/models", headers={"x-api-key": DUMMY}, timeout=5)
    assert r.status_code == 200 and r.content == stub.sent["models"]
    got = meter.spent()["t1"]
    assert got["usd"] == 0 and got["requests"] == 2


def test_2_an_openai_compatible_answer_passes_and_is_counted(meter: Meter, stub: Stub) -> None:
    u = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}}  # fmt: skip
    r = httpx.post(f"{meter.base}/o1/v1/chat/completions",
                   json={"model": MODEL, "stub": "openai", "usage": u},
                   headers={"authorization": f"Bearer {DUMMY}"}, timeout=5)  # fmt: skip
    assert r.status_code == 200 and r.content == stub.sent["openai"]
    assert stub.received[-1]["headers"]["authorization"] == f"Bearer {REAL}"
    assert "x-api-key" not in stub.received[-1]["headers"]
    hand = (600 * 0.10 + 400 * 0.01 + 100 * 0.50) / 1e6
    assert math.isclose(meter.spent()["o1"]["usd"], hand, rel_tol=1e-9)


# --------------------------------------------------------------------------- 3. keys
def test_3_the_dummy_never_reaches_upstream_and_the_real_key_goes_only_there(meter: Meter, stub: Stub) -> None:  # fmt: skip
    meter.post("k1", {"model": "claude-opus-5-5", "stub": "plain"})  # a refusal's body too
    assert stub.received, "nothing reached the stub"
    via_meter = [g for g in stub.received if g["path"] != "/health"]  # (the fixture's own probe)
    assert len(via_meter) >= 10
    for got in via_meter:
        assert DUMMY not in " ".join(got["headers"].values())
        assert got["headers"].get("x-api-key") == REAL or got["headers"].get("authorization") == f"Bearer {REAL}"  # fmt: skip
    meter.check()  # again at the end of the file, and at every instance's stop


# --------------------------------------------------------------------------- 4. refusals
def test_4_another_model_is_refused_unforwarded(meter: Meter, stub: Stub) -> None:
    before = len(stub.received)
    r = meter.post("m1", {"model": "claude-sonnet-5-5", "stub": "plain", "usage": usage(1)})
    assert r.status_code == 400 and r.headers["x-should-retry"] == "false"
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert len(stub.received) == before and meter.spent()["m1"]["refused"] == 1


def test_4_a_job_at_its_cap_is_refused_unforwarded(meter: Meter, stub: Stub) -> None:
    big = usage(i=600_000)  # $0.30 on the long card: past the $0.05 cap in one request
    assert meter.post("cap1", {"stub": "plain", "tag": "cap1", "usage": big}).status_code == 200
    before = len(stub.received)
    r = meter.post("cap1", {"stub": "plain", "tag": "cap1", "usage": usage(1)})
    assert r.status_code == 400 and r.headers["x-should-retry"] == "false"
    assert len(stub.received) == before
    got = meter.spent()["cap1"]
    assert got["refused"] == 1 and math.isclose(got["usd"], 0.30, rel_tol=1e-9)
    # another job is not held by this one's cap
    assert meter.post("cap2", {"stub": "plain", "tag": "cap2", "usage": usage(1)}).status_code == 200


def test_4_a_cap_of_zero_forwards_nothing_at_all(stub: Stub, tmp_path: Path) -> None:
    zero = Meter(tmp_path / "zero", stub.port, 0.0)  # type: ignore[attr-defined]
    try:
        before = len(stub.received)
        codes = [zero.post("z", {"stub": "plain", "usage": usage(1)}).status_code,
                 zero.post("z", {"messages": []}, path="v1/messages/count_tokens").status_code,
                 httpx.get(f"{zero.base}/z/v1/models", timeout=5).status_code]  # fmt: skip
        assert codes == [400, 400, 400] and len(stub.received) == before
        assert zero.spent()["z"] == {**zero.spent()["z"], "usd": 0.0, "requests": 0, "refused": 3}
    finally:
        zero.stop()  # checks what it wrote


def test_4_a_restart_keeps_the_ledger_and_the_cap(stub: Stub, tmp_path: Path) -> None:
    first = Meter(tmp_path / "r", stub.port, CAP)  # type: ignore[attr-defined]
    try:
        assert first.post("r1", {"stub": "plain", "tag": "r1", "usage": usage(i=600_000)}).status_code == 200  # fmt: skip
    finally:
        first.stop()
    again = Meter(tmp_path / "r", stub.port, CAP)  # type: ignore[attr-defined]
    try:
        before = len(stub.received)
        assert again.post("r1", {"stub": "plain", "usage": usage(1)}).status_code == 400
        assert len(stub.received) == before and math.isclose(again.spent()["r1"]["usd"], 0.30)
    finally:
        again.stop()


def test_4_anthropic_as_upstream_needs_the_flag(tmp_path: Path) -> None:
    (tmp_path / "key").write_text(REAL)
    run = subprocess.run(
        [sys.executable, str(HERE / "meter.py"), "--upstream", "https://api.anthropic.com",
         "--key-file", str(tmp_path / "key"), "--model", MODEL, "--cap", "1",
         "--checkout", CHECKOUT, "--port", str(free_port())],
        capture_output=True, text=True, timeout=20,
    )  # fmt: skip
    assert run.returncode != 0 and "--allow-anthropic" in run.stderr and REAL not in run.stderr


# --------------------------------------------------------------------------- 5. upstream errors
@pytest.mark.parametrize("code", ["429", "529", "500"])
def test_5_an_upstream_error_reaches_the_client_as_it_is_and_costs_nothing(meter: Meter, stub: Stub, code: str) -> None:  # fmt: skip
    job = f"e{code}"
    r = meter.post(job, {"stub": code})
    assert r.status_code == int(code) and r.content == stub.sent[code]
    if code == "429":
        assert r.headers["retry-after"] == "7"
    got = meter.spent()[job]
    assert got["usd"] == 0 and got["errors"] == 1 and got["requests"] == 1


def test_5_a_dropped_stream_is_dropped_for_the_client_and_its_start_is_counted(meter: Meter, stub: Stub) -> None:  # fmt: skip
    payload = {"model": MODEL, "stream": True, "stub": "drop", "start_usage": usage(2000, 1)}
    got = b""
    with pytest.raises(httpx.HTTPError):  # the client sees the cut, not a clean end
        with httpx.stream("POST", f"{meter.base}/d1/v1/messages", json=payload,
                          headers={"x-api-key": DUMMY}, timeout=8) as r:  # fmt: skip
            for chunk in r.iter_raw():
                got += chunk
    assert got == stub.sent["drop"]  # what was sent before the cut reached the client
    time.sleep(0.2)
    hand = (2000 * 0.10 + 1 * 0.50) / 1e6  # message_start's usage: billed; the rest unknown
    assert math.isclose(meter.spent()["d1"]["usd"], hand, rel_tol=1e-9)


# --------------------------------------------------------------------------- 6. freeconv
def test_6_freeconvs_own_client_functions_accept_it(meter: Meter, stub: Stub, tmp_path: Path) -> None:  # fmt: skip
    from benchmark.cost import freeconv as fc

    base = fc.job_url(f"http://127.0.0.1:{meter.port}/x/v1", "fc-10")
    assert base == f"http://127.0.0.1:{meter.port}/fc-10/v1" and fc.job_of(base) == "fc-10"
    route = fc.claude_route(base, MODEL, tmp_path / "claude-config")  # no longer refuses
    assert route["ANTHROPIC_BASE_URL"] == f"http://127.0.0.1:{meter.port}/fc-10"
    assert route["ANTHROPIC_API_KEY"] == DUMMY and route["ANTHROPIC_SMALL_FAST_MODEL"] == MODEL
    # a request as the CLI makes it on that route: the base, then /v1/messages
    r = httpx.post(f"{route['ANTHROPIC_BASE_URL']}/v1/messages?beta=true",
                   json={"model": MODEL, "stub": "plain", "tag": "fc", "usage": usage(100, 10)},
                   headers={"x-api-key": route["ANTHROPIC_API_KEY"]}, timeout=5)  # fmt: skip
    assert r.status_code == 200 and stub.received[-1]["path"] == "/v1/messages"
    assert stub.received[-1]["headers"]["x-api-key"] == REAL
    ledger = fc.ledger_of(base)
    assert math.isclose(ledger["fc-10"]["usd"], (100 * 0.10 + 10 * 0.50) / 1e6, rel_tol=1e-9)
    table = fc.spend_table([{"cell": "claude:off", "usd": 0.0}], [{"index": 9, "cell": "claude:off"}],
                           "fc", base, {})  # fmt: skip
    assert table[0]["job"] == "fc-10" and math.isclose(table[0]["ledger_usd"], ledger["fc-10"]["usd"], abs_tol=1e-6)  # fmt: skip
    with pytest.raises(RuntimeError):  # Anthropic's own /v1 is still no route
        fc.claude_route("https://api.anthropic.com/v1", MODEL, tmp_path / "c2")


# --------------------------------------------------------------------------- hardening
def test_7_a_client_that_leaves_mid_stream_is_booked_and_logged(meter: Meter, stub: Stub) -> None:
    payload = {"model": MODEL, "stream": True, "stub": "hang", "start_usage": usage(3000, 1)}
    with httpx.stream("POST", f"{meter.base}/h1/v1/messages", json=payload,
                      headers={"x-api-key": DUMMY}, timeout=8) as r:  # fmt: skip
        got = b""
        for chunk in r.iter_raw():
            got += chunk
            if b"\n\n" in got:
                break  # the client leaves with the stream still open
    assert stub.hang_closed.wait(5), "the stand-in kept the upstream stream open"
    for _ in range(50):
        if "h1" in meter.spent() and meter.spent()["h1"]["usd"] > 0:
            break
        time.sleep(0.05)
    assert math.isclose(meter.spent()["h1"]["usd"], (3000 * 0.10 + 1 * 0.50) / 1e6, rel_tol=1e-9)
    assert any(" h1 /v1/messages 200 " in line for line in meter.log.read_text().splitlines())


def test_7_a_whole_answer_with_no_usage_blocks_its_job(meter: Meter, stub: Stub) -> None:
    assert meter.post("u1", {"stub": "nousage"}).status_code == 200
    before = len(stub.received)
    r = meter.post("u1", {"stub": "plain", "usage": usage(1)})
    assert r.status_code == 400 and len(stub.received) == before
    got = meter.spent()["u1"]
    assert got["unmetered"] == 1 and got["refused"] == 1 and got["usd"] == 0


def test_7_a_post_naming_no_model_is_refused_unforwarded(meter: Meter, stub: Stub) -> None:
    before = len(stub.received)
    r = httpx.post(f"{meter.base}/n1/v1/messages", content=b"model=x",
                   headers={"x-api-key": DUMMY, "content-type": "text/plain"}, timeout=5)  # fmt: skip
    meter.bodies.append(r.content)
    r2 = httpx.post(f"{meter.base}/n1/v1/messages", json={"messages": []},
                    headers={"x-api-key": DUMMY}, timeout=5)  # fmt: skip
    meter.bodies.append(r2.content)
    assert (r.status_code, r2.status_code) == (400, 400) and len(stub.received) == before


def test_7_anything_off_the_route_is_logged_and_never_forwarded(meter: Meter, stub: Stub) -> None:
    before = len(stub.received)
    a = httpx.get(f"{meter.base}/fc-10/api/hello", headers={"x-api-key": DUMMY}, timeout=5)
    b = httpx.head(f"{meter.base}/fc-10/v1/messages", headers={"x-api-key": DUMMY}, timeout=5)
    meter.bodies += [a.content, b.content]
    assert (a.status_code, b.status_code) == (404, 400) and len(stub.received) == before
    lines = meter.log.read_text().splitlines()
    assert any(line.startswith("GET - /fc-10/api/hello 404 ") for line in lines)
    assert any(line.startswith("HEAD fc-10 /v1/messages 400 ") for line in lines)


def test_9_nothing_written_holds_a_key_after_everything_above(meter: Meter) -> None:
    meter.check()  # the refusals, the upstream errors, the dropped stream's traceback included
