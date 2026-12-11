"""A tool call that says no time limit of its own still has one: an MCP tool the gateway runs
:data:`~trellis.harness.tools.base.REMOTE_TIMEOUT_SECONDS`, a function
:data:`~trellis.harness.tools.base.FUNCTION_TIMEOUT_SECONDS` — past it the call times out as any
other does and the run goes on. A limit given (``call_timeout=``) is the one kept, ``None``
none. The defaults are made small here; each test is bounded so a hang fails it."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from tests.support.arm import arm
from tests.support.gateway import URL, FakeGateway
from trellis import Harness, Runtime, Settings, tool
from trellis.harness.tools import base, sources, toolbox

#: These tests are about how long a call may take, not whether it asks.
pytestmark = pytest.mark.usefixtures("writes_unasked")

SMALL = 0.05


class HungGateway(FakeGateway):
    """A gateway whose MCP server lists one tool that reads, and never answers a call."""

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/mcp/tool/execute":  # the gateway runs the call
            await asyncio.Event().wait()
        return await super().handle(request)

    def _rpc(self, message: dict[str, Any]) -> httpx.Response:
        if message["method"] != "tools/list":
            return super()._rpc(message)
        read = {"name": "crm-get", "inputSchema": {}, "annotations": {"readOnlyHint": True}}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"tools": [read]}})


async def never() -> str:
    """Never answers."""
    await asyncio.Event().wait()
    return "never"


@pytest.fixture
def small_function_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The function default, small: a signature default is read when the function is made, so
    it is ``tool``'s and ``FunctionTool``'s that are patched."""
    made, init = tool.__kwdefaults__, sources.FunctionTool.__init__.__kwdefaults__
    assert made is not None and init is not None
    monkeypatch.setitem(made, "call_timeout", SMALL)
    monkeypatch.setitem(init, "timeout", SMALL)


def test_a_function_tool_has_the_default_unless_it_gives_one() -> None:
    assert tool(never, side_effects="read").tool.timeout == base.FUNCTION_TIMEOUT_SECONDS
    assert sources.as_source(never).tool.timeout == base.FUNCTION_TIMEOUT_SECONDS  # type: ignore[attr-defined]
    assert tool(never, side_effects="read", call_timeout=5).tool.timeout == 5
    assert tool(never, side_effects="read", call_timeout=None).tool.timeout is None  # no limit


async def test_a_hung_gateway_mcp_tool_ends_at_the_default_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(toolbox, "REMOTE_TIMEOUT_SECONDS", SMALL)
    fake = HungGateway()
    settings = Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")

    async def read(input: str, agent: Runtime) -> str:
        said = await agent.tools.call("crm-get", id="c1")
        return f"{said} / went on"

    async with asyncio.timeout(10), Harness(config=settings, gateway=fake.gateway()) as h:
        done = await h.wrap(read, id="crm").run("go", user="ada")
    assert str(done.answer).startswith(f"crm-get timed out after {SMALL}s")
    assert str(done.answer).endswith(" / went on")


@pytest.mark.usefixtures("small_function_default")
async def test_a_hung_function_tool_ends_at_the_default_and_the_run_goes_on(
    harness: Harness,
) -> None:
    async def read(input: str, agent: Runtime) -> str:
        said = await agent.tools.call("never")
        return f"{said} / went on"

    agent = arm(harness.wrap(read, id="hung"), [tool(never, side_effects="read")])
    async with asyncio.timeout(10):
        done = await agent.run("go", user="u")
    assert done.answer == f"never timed out after {SMALL}s / went on", (done.status, done.error)


@pytest.mark.usefixtures("small_function_default")
async def test_a_longer_limit_given_is_the_one_kept(harness: Harness) -> None:
    @tool(side_effects="read", call_timeout=5)
    async def slow() -> str:
        """Answers after the default, within its own limit."""
        await asyncio.sleep(SMALL * 4)
        return "answered"

    async def read(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("slow")

    async with asyncio.timeout(10):
        done = await arm(harness.wrap(read, id="slow"), [slow]).run("go", user="u")
    assert done.answer == "answered"
