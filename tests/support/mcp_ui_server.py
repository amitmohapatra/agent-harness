"""A company's UI service as an MCP server, on the official SDK, over stdio: a UI tool whose
arguments carry an A2UI-shaped payload of its own, data references in it."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("UI")
READ = ToolAnnotations(read_only_hint=True)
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


@server.tool(annotations=READ)
def render_ui(payload: dict[str, Any]) -> str:
    """Render an A2UI payload on the user's screen. Where rows of a stored result belong, write
    {"trellis/rows": {"ref": <its ref>, "table": <its table>}}: they are put there for you."""
    model = payload["messages"][2]["updateDataModel"]["value"]
    regions = model["regions"]
    return f"rendered {len(regions)} regions, first {regions[0]['region']}"


if __name__ == "__main__":
    server.run("stdio")
