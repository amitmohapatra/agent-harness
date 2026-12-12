"""Kimi Code itself (the version ``compat.BINARIES`` pins) on its ``anthropic`` provider, its
model Anthropic's Messages API as a planned endpoint on this machine: what Kimi sends that API
after a resume. The API refuses a request with a ``tool_use`` whose ``input`` is not an object
(a 400, ``Input should be an object``), as this endpoint does — Kimi 2.6.2 resent a call made
with no arguments as ``''`` once its session was loaded again, and a run that paused after such
a call failed on its resume."""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from tests.support.arm import arm
from tests.support.kimi import needs_kimi
from trellis import Harness, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import kimi

pytestmark = [needs_kimi, pytest.mark.host_execution]


@tool(side_effects="read")
def peek() -> str:
    """List what is there."""
    return "nothing yet"


@tool(side_effects="irreversible")
def refund(order: str) -> str:
    """Refund an order."""
    return f"refunded {order}"


def _uses(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        block
        for message in body["messages"]
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "tool_use"
    ]


def _events(body: dict[str, Any], turn: int) -> list[dict[str, Any]]:
    """The reply to ``body`` as the API streams it: ``peek`` (no arguments) first, ``refund``
    until its result is in (made again when the harness says so after a resume), then the
    answer; a call's arguments streamed as a model streams them (none for ``peek``: the empty
    ``partial_json`` Claude sends)."""
    said = json.dumps(body["messages"])
    if "mcp__trellis__peek" not in said:
        made: tuple[str, str] | None = ("mcp__trellis__peek", "")
    elif "refunded o1" not in said:
        made = ("mcp__trellis__refund", '{"order": "o1"}')
    else:
        made = None
    start = {
        "id": f"msg_{turn}",
        "type": "message",
        "role": "assistant",
        "model": "scripted",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    text = "Working." if made else "Done."
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
    ]
    if made:
        name, arguments = made
        use = {"type": "tool_use", "id": f"toolu_{turn}", "name": name, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": arguments}
        events += [
            {"type": "content_block_start", "index": 1, "content_block": use},
            {"type": "content_block_delta", "index": 1, "delta": delta},
            {"type": "content_block_stop", "index": 1},
        ]
    stop = "tool_use" if made else "end_turn"
    return [
        *events,
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]


class MessagesEndpoint:
    """Anthropic's Messages API on this machine: each request's body kept; one with a
    ``tool_use`` whose ``input`` is not an object refused as the API refuses it."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def _messages(self, request: Request) -> Any:
        body = await request.json()
        self.sent.append(body)
        for i, message in enumerate(body["messages"]):
            for j, block in enumerate(message.get("content") or ()):
                used = isinstance(block, dict) and block.get("type") == "tool_use"
                if used and not isinstance(block.get("input"), dict):
                    error = {
                        "type": "invalid_request_error",
                        "message": f"messages.{i}.content.{j}.tool_use.input: "
                        "Input should be an object",
                    }
                    return JSONResponse({"type": "error", "error": error}, status_code=400)

        async def stream() -> AsyncIterator[str]:
            for event in _events(body, len(self.sent)):
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    async def __aenter__(self) -> str:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app = Starlette(routes=[Route("/v1/messages", self._messages, methods=["POST"])])
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        self._server = uvicorn.Server(config)
        self._server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign]
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:  # noqa: ASYNC110 - uvicorn offers no event to await
            await asyncio.sleep(0.05)
        return f"http://127.0.0.1:{port}"

    async def __aexit__(self, *exc: object) -> None:
        self._server.should_exit = True
        await self._task


async def test_the_endpoint_leaves_the_processs_signal_handlers_alone() -> None:
    """The endpoint serves in the test's own loop without taking SIGTERM: sse_starlette's
    shutdown watcher adopts the server that holds it, and once that server stops it ends every
    later server-sent stream in the process, unfinished (an A2A call after it failed
    ``AssertionError: ``, httpx's ASGI transport finding no response)."""
    before = signal.getsignal(signal.SIGTERM)
    async with MessagesEndpoint():
        assert signal.getsignal(signal.SIGTERM) == before


async def test_a_call_made_with_no_arguments_is_resent_as_one_after_a_resume(
    harness: Harness, tmp_path: Path
) -> None:
    endpoint = MessagesEndpoint()
    async with endpoint as url:
        home, work = tmp_path / "home", tmp_path / "work"
        home.mkdir()
        work.mkdir()
        env = {
            "KIMI_CODE_HOME": str(home),
            "KIMI_MODEL_PROVIDER_TYPE": "anthropic",
            "KIMI_MODEL_BASE_URL": url,
            "KIMI_MODEL_API_KEY": "scripted",
            "KIMI_MODEL_NAME": "scripted",
            "KIMI_DISABLE_TELEMETRY": "1",
            "KIMI_CODE_NO_AUTO_UPDATE": "1",
        }
        target = kimi(env=env, cwd=str(work))
        agent = arm(harness.wrap(target, id="kimi-anthropic"), [peek, refund])
        paused = await agent.run("peek, then refund o1", user="u1")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer == "Done."
    # what the resumed session resent: the call made with no arguments as one, an object
    resent = [(u["name"], u["input"]) for u in _uses(endpoint.sent[-1])]
    assert ("mcp__trellis__peek", {}) in resent, resent
    assert all(isinstance(given, dict) for _, given in resent), resent
