"""The scenarios' server process (``tests/scenarios/serve.py``) on this machine alone, no
service (or the memory fake over HTTP): what it keeps of its chats is kept in its test's own
folder, and what it could not deliver reaches the process that reads the chat."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from tests.scenarios import conftest as scenarios
from tests.scenarios.brains import parse, token
from tests.scenarios.kit import Served, answered, free_port, history
from tests.support.invariants import left_in
from tests.support.memory import FakeMemoryService
from trellis.harness.agui.sse import decode
from trellis.harness.sandbox import CONVERSATION


@pytest.mark.parametrize("servers", [1, 2])
async def test_a_servers_chat_folder_is_in_the_tests_own_folder(
    servers: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code works in its conversation's own folder, kept past the turn (for days, until
    the chat is idle) and found by every server of the machine: a test's servers share one place
    for them, in the test's folder. Left in the temporary folder, INV-9 found it."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp))
    for service in ("MEMORY_URL", "RUNS_URL"):
        monkeypatch.delenv(service, raising=False)
    made = tmp_path / "test"
    for n in range(servers):
        port = free_port()
        agents = [{"adapter": "claude_agent_sdk", "id": "chatty"}]
        spec = {"mode": "agui", "port": port, "agents": agents}
        served = await Served(spec, made, f"s{n}").started()
        try:
            said = {"id": f"m{n}", "role": "user", "content": f"{token('c', n)} hi"}
            async with httpx.AsyncClient(timeout=60) as c:
                answered = await c.post(
                    f"http://127.0.0.1:{port}/agui/chatty/run",
                    headers={"x-user": "ada"},
                    json={"threadId": "t", "messages": [said]},
                )
        finally:
            served.stop()
        finished = decode(answered.text)[-1][1]
        assert finished.get("outcome") == {"type": "success"}, served.log.read_text()[-2000:]
        assert parse(finished["result"]).mine == token("c", n)
    assert left_in(temp, set(), str(made)) == []
    assert len([p for p in made.rglob(f"{CONVERSATION}*") if p.is_dir()]) == 1  # the one chat's


@contextlib.asynccontextmanager
async def over_http(service: FakeMemoryService) -> AsyncIterator[str]:
    """``service`` at a URL, for processes of their own."""

    async def answer(request: Request) -> Response:
        if request.url.path.startswith("/health"):
            return Response()
        sent = httpx.Request(
            request.method, str(request.url), headers=request.headers, content=await request.body()
        )
        got = await service._served(sent)
        return Response(got.content, got.status_code, dict(got.headers))

    methods = ["GET", "POST", "PUT", "PATCH", "DELETE"]
    app = Starlette(routes=[Route("/{path:path}", answer, methods=methods)])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign]
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn says so with a flag only
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        await task


async def test_every_turn_the_servers_left_undelivered_is_read_by_the_next_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three servers whose memory takes no turn after each chat's first, stopped with the rest
    in their deployment's spool; memory back, the scenarios' reader is the deployment's next
    process: it delivers every turn a run reported finished, in order, before it reads. With
    no spool (the suite's fixture gives this process none) it read each chat's start alone."""
    service = FakeMemoryService()
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("TRELLIS_API_KEY", "deployment")
    monkeypatch.delenv("RUNS_URL", raising=False)
    monkeypatch.delenv("TRELLIS_SPOOL_DIR", raising=False)
    sent: dict[str, list[str]] = {}
    async with over_http(service) as url, httpx.AsyncClient(timeout=60) as c:
        monkeypatch.setenv("MEMORY_URL", url)
        agents = [{"adapter": "function", "id": "busy"}]
        ports = [free_port() for _ in range(3)]
        servers = [
            Served({"mode": "agui", "port": port, "agents": agents}, tmp_path, f"s{n}")
            for n, port in enumerate(ports)
        ]

        async def say(chat: int, n: int) -> None:
            tok = token(f"c{chat}", n)
            said = {"id": f"m{chat}-{n}", "role": "user", "content": f"{tok} hi"}
            done = await c.post(
                f"http://127.0.0.1:{ports[chat % 3]}/agui/busy/run",
                headers={"x-user": "ada"},
                json={"threadId": f"c{chat}", "messages": [said]},
            )
            finished = decode(done.text)[-1][1]
            assert finished.get("outcome") == {"type": "success"}, finished
            sent.setdefault(f"c{chat}", []).append(tok)

        try:
            await asyncio.gather(*(s.started() for s in servers))
            await asyncio.gather(*(say(chat, 1) for chat in range(6)))
            service.failures["messages"] = 503
            for n in range(2, 6):
                await asyncio.gather(*(say(chat, n) for chat in range(6)))
        finally:
            await asyncio.gather(*(asyncio.to_thread(s.stop) for s in servers))
        service.failures.clear()
        async with scenarios.harness() as h:
            for thread, tokens in sent.items():
                kept = await history(h, user="ada", agent_id="busy", thread=thread)
                assert answered(kept) == tokens, (thread, kept)
