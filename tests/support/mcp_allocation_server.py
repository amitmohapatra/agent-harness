"""An MCP server, on the official SDK, over stdio: the company's allocation backend
(``tests/support/allocation.py``), its scenarios as JSON text — the owner's shape, or with
``lifted`` its rows a level up."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

sys.path.insert(0, str(Path(__file__).parents[2]))

from tests.support.allocation import build

server = MCPServer("Alloc")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def get_allocation(season: str, lifted: bool = False) -> CallToolResult:
    """The allocation scenarios of a season, every plan's rows."""
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(build(lifted=lifted)))])


if __name__ == "__main__":
    server.run("stdio")
