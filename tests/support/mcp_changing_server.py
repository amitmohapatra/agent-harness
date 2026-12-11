"""An MCP server whose tools change while it runs, over stdio: ``python -m
tests.support.mcp_changing_server``. Every request reads the table the file ``TOOLS`` holds —
``{"tools": [{"name", "description", "schema", "annotations"}], "down": false, "protocol":
false}`` (``protocol``: an unknown tool is answered with the protocol's invalid-params error) — so a test
changes the server's tools by rewriting it: a tool added, removed, renamed, described or shaped
otherwise. A call is checked against the schema the table holds now (an error the model reads
where it does not fit), and each call adds a line, ``{"tool", "args"}``, to the file ``RAN``
names (``"refused": true`` too, for one that did not fit). ``"down": true`` exits the process at its next request and at its start, as a
server that went away; set back to false, the next process answers.

``NOTIFY`` makes it say when its table changed, as soon as it does (it watches the file):
``modern`` — on a 2026-07-28 connection, on the ``subscriptions/listen`` streams it serves;
``legacy`` — it speaks the handshake era only, and sends ``notifications/tools/list_changed``
on the connection. Unset, it says nothing (a server that does not notify)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
from jsonschema import Draft202012Validator
from mcp import MCPError
from mcp.server.lowlevel import NotificationOptions, Server
from mcp.server.runner import serve_loop
from mcp.server.stdio import stdio_server
from mcp.server.subscriptions import InMemorySubscriptionBus, ListenHandler, ToolsListChanged
from mcp_types import INVALID_PARAMS

#: how often the table's file is looked at, when the server notifies
WATCH_SECONDS = 0.02
#: the connection a handshake-era server notifies on (the first request's)
SESSIONS: list[Any] = []


def table() -> dict[str, Any]:
    held = json.loads(Path(os.environ["TOOLS"]).read_text())
    if held.get("down"):
        os._exit(1)
    return held


def _ran(call: dict[str, Any]) -> None:
    with Path(os.environ["RAN"]).open("a") as ran:
        ran.write(json.dumps(call) + "\n")


def _failed(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


async def listed(ctx: Any, _params: Any) -> types.ListToolsResult:
    if not SESSIONS:
        SESSIONS.append(ctx.session)
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name=t["name"],
                description=t.get("description"),
                input_schema=t.get("schema") or {"type": "object"},
                annotations=types.ToolAnnotations(**t["annotations"])
                if t.get("annotations")
                else None,
            )
            for t in table()["tools"]
        ]
    )


async def called(_ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    tools = {t["name"]: t for t in table()["tools"]}
    found = tools.get(params.name)
    if found is None:
        if table().get("protocol"):
            raise MCPError(INVALID_PARAMS, f"Unknown tool: {params.name}")
        return _failed(f"Unknown tool: {params.name}")
    args = params.arguments or {}
    problems = sorted(
        e.message for e in Draft202012Validator(found.get("schema") or {}).iter_errors(args)
    )
    if problems:
        _ran({"tool": params.name, "args": args, "refused": True})
        return _failed(f"Input validation error: {'; '.join(problems)}")
    _ran({"tool": params.name, "args": args})
    said = f"ran {params.name} {json.dumps(args, sort_keys=True)}"
    return types.CallToolResult(content=[types.TextContent(type="text", text=said)])


BUS = InMemorySubscriptionBus()
NOTIFY = os.environ.get("NOTIFY", "")
server = Server(
    "Changing Box",
    on_list_tools=listed,
    on_call_tool=called,
    on_subscriptions_listen=ListenHandler(BUS) if NOTIFY == "modern" else None,
)


def _held() -> str:
    return Path(os.environ["TOOLS"]).read_text()


async def watched() -> None:
    """Say each change of the table: on the listen streams, or the handshake-era connection."""
    seen = _held()
    while True:
        await anyio.sleep(WATCH_SECONDS)
        now = _held()
        if now == seen:
            continue
        seen = now
        if NOTIFY == "modern":
            await BUS.publish(ToolsListChanged())
        elif SESSIONS:
            await SESSIONS[0].send_tool_list_changed()


async def main() -> None:
    table()  # down: gone before it answers
    async with stdio_server() as (read, write), anyio.create_task_group() as group:
        if NOTIFY:
            group.start_soon(watched)
        if NOTIFY == "legacy":
            options = server.create_initialization_options(NotificationOptions(tools_changed=True))
            async with server.lifespan(server) as state:
                await serve_loop(server, read, write, lifespan_state=state, init_options=options)
        else:
            await server.run(read, write, server.create_initialization_options())
        group.cancel_scope.cancel()


if __name__ == "__main__":
    anyio.run(main)
