"""A company's UI service as an MCP server, on the official SDK, over stdio: its tools return a
view (an A2UI-shaped payload of its own) bound to the run's stored results under the reserved
key ``trellis/view``, in ``structuredContent`` or in ``_meta``."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

server = MCPServer("UI")
READ = ToolAnnotations(read_only_hint=True)
VIEW_KEY = "trellis/view"
#: a UI service's own declarative payload (shaped as A2UI v1.0 messages): opaque to the harness
MESSAGES = [
    {"version": "v1.0", "createSurface": {"surfaceId": "regions-1", "catalogId": "acme"}},
    {"version": "v1.0", "updateComponents": {"surfaceId": "regions-1", "components": [
        {"id": "root", "component": "List", "children": {"path": "/regions", "componentId": "row"}},
        {"id": "row", "component": "Text", "text": {"path": "region"}},
    ]}},
    {"version": "v1.0", "updateDataModel": {"surfaceId": "regions-1", "path": "/",
                                            "value": {"title": "Regions", "regions": []}}},
]  # fmt: skip
BIND = {
    "/2/updateDataModel/value/regions": {"ref": "r2", "table": "regions", "rows": "objects"},
    "orders": {"ref": "r1", "table": "orders", "sort": ["-total"], "limit": 2},
}


@server.tool(annotations=READ)
def structured() -> CallToolResult:
    """The regions view, as the tool's structured result."""
    view = {VIEW_KEY: {"view": MESSAGES, "bind": BIND}}
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
    )


@server.tool(annotations=READ)
def meta() -> CallToolResult:
    """The regions view, in the result's ``_meta``."""
    return CallToolResult(
        content=[TextContent(type="text", text="the regions view")],
        _meta={VIEW_KEY: {"view": MESSAGES, "bind": BIND}},
    )


@server.tool(annotations=READ)
def broken() -> CallToolResult:
    """A view bound to no place in it."""
    return CallToolResult(
        content=[TextContent(type="text", text="a view")],
        _meta={VIEW_KEY: {"view": MESSAGES, "bind": {"/9/x": {"ref": "r2", "table": "regions"}}}},
    )


@server.tool(annotations=READ)
def render_ui(payload: dict[str, Any]) -> str:
    """Render an A2UI payload on the user's screen. Where rows of a stored result belong, write
    {"trellis/rows": {"ref": <its ref>, "table": <its table>}}: they are put there for you."""
    model = payload["messages"][2]["updateDataModel"]["value"]
    regions = model["regions"]
    return f"rendered {len(regions)} regions, first {regions[0]['region']}"


if __name__ == "__main__":
    server.run("stdio")
