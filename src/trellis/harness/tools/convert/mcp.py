"""Harness tools as one MCP server (the official SDK's low-level ``Server``), for a framework
that reaches tools only over MCP: an ACP agent (``adapters.acp``), which is handed MCP servers
when its session starts.

The adapter serves it for the agent's process (:func:`served`: streamable HTTP on the loopback
interface, every request carrying a bearer token of its own) as a relay (:func:`relayed`): each
call is handed to the run being served — its own server's (:attr:`Tools.called`), in that run's
context, so each call runs as the run's (``trellis.current()``) — for a process that outlives
the attempt that started it (a conversation's kept ACP agent: ``bridges.acp_live``). Every call
goes to the bridge, as every framework's does; a call that pauses the run tells the agent it
waits (:data:`WAITING`), and one that comes once the run paused at another (Kimi makes a
message's calls one after the other, and the turn's cancel may land late) is not run and says
so (``convert.NOT_RUN``). A result longer than ``tools.results.MAX_CHARS`` — or than the
agent's own cut, where it keeps a shorter one itself (:attr:`Tools.most`: Kimi Code's 50,000
characters) — is kept in the run and the model reads a preview naming where (a file the
agent's own ``Read`` opens); the server's ``read_file`` reads what that cannot (listed from
the start: an agent lists a server's tools once, when its session starts). A call still under
way when the attempt ends (the run cancelled, out of time, or paused at another call) is
cancelled there, as an in-process tool is: it never runs on past the run's end.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import mcp_types as types
from mcp.server.lowlevel import Server

from trellis.harness.runtime import Paused, current
from trellis.harness.tools import bridge, results
from trellis.harness.tools.base import Tool
from trellis.harness.tools.convert import NO_TOOL, NOT_RUN, SERVER, WAITING

#: Where the server answers, under its origin.
PATH: Final = "/mcp"
#: How long the server waits for its socket at the start of an attempt, at most.
START_SECONDS: Final = 10.0
#: What the agent is told about a call the attempt's end cut short.
STOPPED: Final = "The run ended before this tool finished."
#: How long, at the attempt's end, the server has to answer what it still owes (its calls are
#: cancelled first).
STOP_SECONDS: Final = 1


class Tools(Server[Any]):
    """The harness's tools as an MCP server, and the calls it has under way: each runs in a
    task of its own, which the attempt's end cancels (:meth:`stopped`). ``listing`` lists them,
    ``called`` makes a call (in the context it is awaited in); ``reached`` is set once a client
    was given the listing (a connection alone is not a client that has the tools)."""

    def __init__(
        self,
        calls: set[asyncio.Task[Any]],
        listing: Callable[[Any, Any], Awaitable[types.ListToolsResult]],
        called: Callable[[str, dict[str, Any]], Awaitable[types.CallToolResult]],
    ) -> None:
        async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
            return await called(params.name, dict(params.arguments or {}))

        async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
            listed = await listing(ctx, params)
            self.reached.set()
            return listed

        super().__init__(SERVER, on_list_tools=list_tools, on_call_tool=call_tool)
        self.reached = asyncio.Event()
        self.calls = calls
        self.listing = listing
        self.called = called
        #: each tool it lists, by name with its input schema (not its wording of the moment)
        self.listed: list[tuple[str, Any]] = []
        #: the longest result the agent's model reads whole (``results.readable``): the
        #: harness's cut, or the agent's own where it keeps a shorter result itself (its
        #: ``Profile.results``, set by the adapter), so the harness keeps it first
        self.most: int = results.MAX_CHARS
        #: what ended a call that was not an error (``BaseException``: the worker dying,
        #: ``SystemExit``): the run's to raise (the attempt serving it), not this request's —
        #: raised here it ended the server's own task group, and the run went on
        self.fatal: BaseException | None = None

    async def stopped(self) -> None:
        """Every call still under way cancelled, and its end waited for."""
        under_way = list(self.calls)
        for call in under_way:
            call.cancel()
        await asyncio.gather(*under_way, return_exceptions=True)


def convert(tools: Sequence[Tool]) -> Tools:
    by_name = {t.name: t for t in tools}
    calls: set[asyncio.Task[Any]] = set()
    readers = results.readers()  # the run's: converted in it

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        listed = [_listed(t) for t in tools]
        listed.extend(
            types.Tool(name=name, description=description, input_schema=schema)
            for name, description, schema, _ in readers
        )
        return types.ListToolsResult(tools=listed)

    async def called(name: str, args: dict[str, Any]) -> types.CallToolResult:
        runtime = current()
        if runtime is not None and runtime.pending is not None:  # paused at another call
            return _result(NOT_RUN, error=True)
        return await made(name, args)

    async def made(name: str, args: dict[str, Any]) -> types.CallToolResult:
        reader = next((r for r in readers if r[0] == name), None)
        if reader is not None:
            return _result(await reader[3](args), error=False)
        tool = by_name.get(name)
        if tool is None:
            return _result(NO_TOOL.format(name=name), error=True)
        # a task of its own (in this context: the run's), which the attempt's end can cancel
        call = asyncio.ensure_future(bridge.call(tool, args))
        calls.add(call)
        call.add_done_callback(calls.discard)
        try:
            await asyncio.wait({call})
        finally:
            call.cancel()  # this request cancelled: its call with it (nothing, once it ended)
        if call.cancelled():
            return _result(STOPPED, error=True)
        error = call.exception()
        if error is not None and not isinstance(error, Exception):
            server.fatal = error  # the attempt raises it (``fatal``)
            return _result(STOPPED, error=True)
        try:
            outcome = call.result()
        except Paused:  # the run stops here (the adapter reads the pause from the runtime)
            return _result(WAITING, error=True)
        text = results.readable(outcome.output, tool.name, server.most, call=(name, dict(args)))
        return _result(text, error=not outcome.ok)

    server = Tools(calls, list_tools, called)
    server.listed = [(t.name, t.spec.input_schema) for t in tools]
    server.listed.extend((name, schema) for name, _, schema, _ in readers)
    return server


def relayed(
    server: Tools, call: Callable[[str, dict[str, Any]], Awaitable[types.CallToolResult]]
) -> Tools:
    """``server``'s tools, listed as it lists them (an agent lists a server's tools once, when
    its session starts), each call handed to ``call``: the run being served's own."""
    relay = Tools(set(), server.listing, call)
    relay.listed = server.listed
    return relay


def refused(text: str) -> types.CallToolResult:
    """What a call nothing could make is answered: ``text``, as an error."""
    return _result(text, error=True)


def _listed(tool: Tool) -> types.Tool:
    schema = tool.spec.input_schema or {}
    return types.Tool(
        name=tool.name,
        description=tool.spec.description or tool.name,
        input_schema={**schema, "type": "object", "properties": schema.get("properties") or {}},
    )


def _result(text: str, *, error: bool) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(text=text)], is_error=error)


@dataclass(frozen=True, slots=True)
class Served:
    """Where an attempt's server answers, the header every request must carry, and whether a
    client carrying it was given the server's tools (``reached``: :attr:`Tools.reached`)."""

    url: str
    token: str
    reached: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}


def _quiet_server() -> type:
    import uvicorn

    class Quiet(uvicorn.Server):
        """A server that leaves the process's signal handlers alone (``uvicorn.Server`` takes
        SIGINT and SIGTERM while it serves): the application's — a worker's graceful stop —
        stay its own."""

        @contextlib.contextmanager
        def capture_signals(self) -> Iterator[None]:
            yield

    return Quiet


@contextlib.asynccontextmanager
async def served(server: Tools) -> AsyncIterator[Served]:
    """``server`` over streamable HTTP on ``127.0.0.1`` (a port the system picks) for as long as
    the block runs, in this task's context: its calls run in the run that serves it. Each
    request needs the bearer token made for it (another process on the machine has none).
    When the block ends, its calls still under way are cancelled before the server stops."""
    import uvicorn
    from starlette.responses import Response

    _Server = _quiet_server()

    token = secrets.token_urlsafe(24)
    app = server.streamable_http_app(
        streamable_http_path=PATH, stateless_http=True, json_response=True
    )
    expected = f"Bearer {token}".encode()

    async def guarded(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != expected:
            await Response(status_code=401)(scope, receive, send)
            return
        await app(scope, receive, send)

    config = uvicorn.Config(
        guarded,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        lifespan="on",
        # the attempt is over: a call still under way is cut short now (the run's end says
        # why), not waited for
        timeout_graceful_shutdown=STOP_SECONDS,
    )
    web = _Server(config)
    task = asyncio.create_task(web.serve())
    try:
        async with asyncio.timeout(START_SECONDS):
            while not web.started:  # noqa: ASYNC110 - uvicorn says so with a flag only
                await asyncio.sleep(0.01)
        port = web.servers[0].sockets[0].getsockname()[1]
        yield Served(f"http://127.0.0.1:{port}{PATH}", token, server.reached)
    finally:
        await server.stopped()
        web.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await task


__all__ = [
    "PATH",
    "SERVER",
    "STOPPED",
    "WAITING",
    "Served",
    "Tools",
    "convert",
    "refused",
    "relayed",
    "served",
]
