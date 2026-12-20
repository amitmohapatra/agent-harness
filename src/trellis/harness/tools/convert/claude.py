"""Harness tools as one in-process MCP server for the Claude Agent SDK.

Claude names them ``mcp__trellis__<tool>``; the harness's ``can_use_tool`` lets them through
(the bridge is their permission check). A call that pauses the run tells the CLI it waits
(:data:`WAITING`): the run stops there, and the resumed session calls the tool again. A call
that the process's own end stops (a ``BaseException`` that is no cancellation: ``SystemExit``,
``KeyboardInterrupt``) ends the attempt with it (``Runtime.stopped_by``), as it ends any
framework's: the SDK runs the call in its tool server's task group, which it would otherwise
end for the rest of the process's life while the CLI went on, every later call failing.

A result longer than ``tools.results.MAX_CHARS`` is kept in the run and the model reads a
preview naming where: a file in the CLI's folder its own ``Read`` opens. The server's
``read_file`` reads what that cannot (``results.READ_FILE_OWN_DESCRIPTION``: an earlier run, other
chats' files). The CLI lists a server's tools once, when its session starts (the SDK carries no
``list_changed``), so ``read_file`` is listed from the start.

Claude Code saves an MCP tool's result longer than its own cut (:data:`MOST`, shorter than
``tools.results.MAX_CHARS``) to a file of its session's, which neither ``read_file`` nor
``query_result`` reads and the journal does not hold: the harness keeps one that long first,
as it does for Kimi Code (``adapters.acp.Profile.results``).

Claude Code defers every MCP server's tools behind its own tool search (``ToolSearch``: the
model is told their names, and loads the ones it needs before it calls one) unless the
server's config, or the tool's own ``_meta`` (:data:`ALWAYS_LOAD`), says ``alwaysLoad``. The
tools the harness's server lists in a run that are the harness's own (``list_runs``, the
schedule tools, ``read_file``, ``query_result``, memory's, its shell) or the app's front end's
are listed loaded (:func:`loading`): described to the model up front, as on every other
adapter, never left to a search the model may not make (its note names ``list_runs``). The
team's on it, those its agent's toolbox lists (the agent's builder declared them, or the
gateway serves them for the virtual key: ``Agent.teams``), are left to Claude Code's search, as
a team's own servers' tools are: in an A/B on real runs the right skill was opened before the
first data tool in 46 of 60 runs so, 30 of 60 with them loaded. The server's config says
nothing of it, and a team's own servers and Claude Code's own tools keep their own loading.

A CLI process that serves several turns of a conversation (``bridges.claude_live``) lists the
server once, for all of them, while each turn has its own tools (bound to its run): that
process is given :func:`relayed`, a server that lists what the first turn's lists and hands
each call to the turn being served (:func:`handler`: that turn's own tool of the name).
"""

from __future__ import annotations

import asyncio
import json
import weakref
from collections.abc import Awaitable, Callable, Collection, Sequence
from contextvars import ContextVar
from typing import Any, Final, cast

from claude_agent_sdk import McpSdkServerConfig, create_sdk_mcp_server
from claude_agent_sdk import tool as sdk_tool
from mcp.server.context import ServerMiddleware

from trellis.harness.bounded import Attached
from trellis.harness.runtime import Paused, current
from trellis.harness.tools import bridge, results
from trellis.harness.tools.base import Tool
from trellis.harness.tools.convert import MCP_PREFIX as PREFIX
from trellis.harness.tools.convert import SERVER, WAITING

#: What the CLI is told about a call the process's own end stopped (the attempt ends with it).
STOPPED: Final = "The worker running this call stopped before it finished; it did not complete."
#: The longest MCP tool result Claude Code hands its model whole: past it, it saves the result
#: to its session's ``tool-results`` folder and the model reads a 2,000-byte preview (the
#: bundled CLI, 2.1.325: an MCP tool's ``maxResultSizeChars`` of 100,000 under its default
#: ceiling of 50,000 characters, unless the server's ``_meta`` names another; its remote
#: configuration may name one per tool). The harness keeps a result this long first.
MOST: Final = 50_000


#: The key of a ``tools/call`` request's ``_meta`` under which Claude Code names the tool call
#: it makes (its ``tool_use_id``, the one its hooks and permission requests carry).
CALL_META: Final = "claudecode/toolUseId"
#: The tool call the request being served is (:func:`named_call`); ``None``: not said.
_CALL: ContextVar[str | None] = ContextVar("claude_tool_call", default=None)
#: The key of a listed tool's ``_meta`` under which Claude Code loads it, never deferring it
#: behind its tool search (the bundled CLI, 2.1.325; the SDK sets none of it).
ALWAYS_LOAD: Final = "anthropic/alwaysLoad"


async def named_call(ctx: Any, call_next: Callable[[Any], Awaitable[Any]]) -> Any:
    """The MCP server middleware of a server made here (``mcp.server.Server.middleware``): the
    request is served knowing which of Claude's tool calls it is (:func:`call_id`), which
    the SDK's tool handlers are not given."""
    token = _CALL.set((ctx.meta or {}).get(CALL_META))
    try:
        return await call_next(ctx)
    finally:
        _CALL.reset(token)


def named(tool: str) -> str:
    """The harness tool ``tool`` as Claude names it."""
    return f"{PREFIX}{tool}"


def bare(name: str) -> str | None:
    """The harness tool's own name, of Claude's name for a tool; ``None``: not a harness
    tool (a built-in, another server's)."""
    return name.removeprefix(PREFIX) if name.startswith(PREFIX) else None


def call_id() -> str | None:
    """Claude's id of the tool call a handler is serving now (:func:`named_call`)."""
    return _CALL.get()


#: A tool's handler, as the SDK calls it: its arguments in, an MCP tool result out.
Handler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
#: The SDK tools each server made here serves, kept on the server's instance (the config itself
#: goes to the CLI as JSON, less the instance: it carries nothing else): a relayed tool holds a
#: live session, which holds the server (:class:`Attached`).
_SERVED: Attached[Any, list[Any]] = Attached("served")
#: The tools each server made here leaves to the tool search (:func:`loading`), by its instance.
_DEFERRED: weakref.WeakKeyDictionary[Any, frozenset[str]] = weakref.WeakKeyDictionary()


def convert(tools: Sequence[Tool]) -> McpSdkServerConfig:
    readers = [_reader(*r) for r in results.readers()]
    return _server([*(_one(t) for t in tools), *readers])


def _server(served: list[Any]) -> McpSdkServerConfig:
    server = create_sdk_mcp_server(SERVER, tools=served)
    server["instance"].middleware.append(named_call)
    _SERVED[server["instance"]] = served
    return server


def loading(server: McpSdkServerConfig, deferred: Collection[str]) -> McpSdkServerConfig:
    """``server`` (one :func:`convert` made) listing every tool it serves but ``deferred`` (the
    team's: ``Agent.teams``) loaded: each one's ``_meta`` says :data:`ALWAYS_LOAD`, as its
    ``tools/list`` answers."""
    left = _DEFERRED[server["instance"]] = frozenset(deferred)
    server["instance"].middleware.append(_listed_loaded(left))
    return server


def _listed_loaded(deferred: frozenset[str]) -> ServerMiddleware[Any]:
    """The middleware of a server listing its tools but ``deferred`` loaded: a request's answer
    reaches it as it goes on the wire (a dict, ``_meta`` as such)."""

    async def middleware(ctx: Any, call_next: Callable[[Any], Awaitable[Any]]) -> Any:
        answer = await call_next(ctx)
        if ctx.method != "tools/list":
            return answer
        tools = [
            t
            if t["name"] in deferred
            else {**t, "_meta": {**(t.get("_meta") or {}), ALWAYS_LOAD: True}}
            for t in answer["tools"]
        ]
        return {**answer, "tools": tools}

    return middleware


def listing(server: McpSdkServerConfig) -> tuple[tuple[str, str], ...]:
    """What ``server`` (one :func:`convert` made) offers: each tool's name and input schema
    (as JSON) — what a CLI process that lists it once must have for good to serve a later
    turn. Not the descriptions: a tool's wording may change from one turn to the next (the
    app's own controls ``ask_user`` names), and the process keeps the wording it listed."""
    return tuple(
        (t.name, json.dumps(t.input_schema, sort_keys=True, default=str))
        for t in _SERVED[server["instance"]]
    )


def handler(server: McpSdkServerConfig, name: str) -> Handler:
    """The handler of ``server``'s tool ``name``."""
    [found] = [t.handler for t in _SERVED[server["instance"]] if t.name == name]
    return cast("Handler", found)


def lists(server: McpSdkServerConfig | None, name: str) -> bool:
    """Whether ``server`` (none: no harness tool) lists the tool ``name``."""
    return server is not None and any(t.name == name for t in _SERVED[server["instance"]])


def tool_handler(tool: Tool) -> Handler:
    """The handler a server :func:`convert` makes gives ``tool``, made alone."""
    return cast("Handler", _one(tool).handler)


def relayed(
    server: McpSdkServerConfig, call: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
) -> McpSdkServerConfig:
    """A server that lists what ``server`` lists (loaded as :func:`loading` lists it) and hands
    each call to ``call`` (the tool's name, its arguments): the one a CLI process serving
    several turns is given."""

    def relay(tool: Any) -> Any:
        async def relayed_call(args: dict[str, Any]) -> dict[str, Any]:
            return await call(tool.name, args)

        return sdk_tool(tool.name, tool.description, tool.input_schema)(relayed_call)

    made = _server([relay(t) for t in _SERVED[server["instance"]]])
    return loading(made, _DEFERRED.get(server["instance"], ()))


def _one(tool: Tool) -> Any:
    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        try:
            outcome = await bridge.call(tool, dict(args))
        except Paused:  # the run stops here (the harness reads the pause from the runtime)
            return {"content": [{"type": "text", "text": WAITING}], "is_error": True}
        except BaseException as exc:
            runtime = current()
            if isinstance(exc, Exception | asyncio.CancelledError) or runtime is None:
                raise
            runtime.stopped_by = exc  # the attempt ends with it (``ClaudeAdapter``)
            return {"content": [{"type": "text", "text": STOPPED}], "is_error": True}
        text = results.readable(outcome.output, tool.name, MOST)
        content = [{"type": "text", "text": text}]
        return {"content": content, "is_error": not outcome.ok}

    return sdk_tool(tool.name, tool.spec.description or tool.name, _schema(tool))(handler)


def _reader(
    name: str,
    description: str,
    schema: dict[str, Any],
    answer: Callable[[dict[str, Any]], Awaitable[str]],
) -> Any:
    """A tool reading a large result the run keeps (``tools.results.readers``: ``read_file``
    its pages, ``query_result`` SQL over its rows — saving them as a file in a run with no tool
    that runs code)."""

    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": await answer(dict(args))}]}

    return sdk_tool(name, description, schema)(handler)


def _schema(tool: Tool) -> dict[str, Any]:
    """The tool's input schema as the SDK takes a JSON schema: with a ``type`` and
    ``properties`` — any other dict it reads as a map of argument names to Python types, and
    an MCP tool without arguments declares only ``{"type": "object"}``."""
    schema = tool.spec.input_schema or {}
    return {**schema, "type": "object", "properties": schema.get("properties") or {}}
