"""An MCP server, on the official SDK, over stdio: one tool whose result carries ``_meta``
(hints for a screen) beside its text."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

server = MCPServer("Charts")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def chart() -> CallToolResult:
    """The sales chart, its screen hints in ``_meta``."""
    return CallToolResult(
        content=[TextContent(type="text", text="sales up 4%")],
        _meta={"ui": {"component": "LineChart", "hint": "SCREEN-ONLY-HINT"}},
    )


if __name__ == "__main__":
    server.run("stdio")
