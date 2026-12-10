"""An MCP server whose tools change while it runs, over stdio: ``python -m
tests.support.mcp_changing_server``. Every request reads the table the file ``TOOLS`` holds —
``{"tools": [{"name", "description", "schema", "annotations"}], "down": false}`` — so a test
changes the server's tools by rewriting it: a tool added, removed, renamed, described or shaped
otherwise. A call is checked against the schema the table holds now (an error the model reads
where it does not fit), and each call adds a line, ``{"tool", "args"}``, to the file ``RAN``
names (``"refused": true`` too, for one that did not fit). ``"down": true`` exits the process at its next request and at its start, as a
server that went away; set back to false, the next process answers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
from jsonschema import Draft202012Validator
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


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


async def listed(_ctx: Any, _params: Any) -> types.ListToolsResult:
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


server = Server("Changing Box", on_list_tools=listed, on_call_tool=called)


async def main() -> None:
    table()  # down: gone before it answers
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
