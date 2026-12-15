"""An MCP server, on the official SDK, over stdio: one tool per way a server's result can come
— text only, structured content only, both, an image beside a large text, ``_meta`` beside a
large text, and an error carrying ``_meta``. Each large one is :data:`ROWS` (past the keep
limit as JSON)."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
    ToolAnnotations,
)

server = MCPServer("Shapes")
READ = ToolAnnotations(read_only_hint=True)
#: 1,500 rows, about 100,000 characters of JSON: past the keep limit (80,000)
ROWS: list[dict[str, Any]] = [{"id": n, "store": f"S{n % 7}", "pad": "p" * 40} for n in range(1500)]
TEXT = json.dumps(ROWS)
PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


@server.tool(annotations=READ)
def text_only() -> CallToolResult:
    """Rows as text."""
    return CallToolResult(content=[TextContent(type="text", text=TEXT)])


@server.tool(annotations=READ)
def structured_only() -> CallToolResult:
    """Rows as structured content only."""
    return CallToolResult(content=[], structured_content={"rows": ROWS})


@server.tool(annotations=READ)
def both() -> CallToolResult:
    """Rows as text and as structured content."""
    return CallToolResult(
        content=[TextContent(type="text", text=TEXT)], structured_content={"rows": ROWS}
    )


@server.tool(annotations=READ)
def image_and_text() -> CallToolResult:
    """A chart image beside the rows."""
    blocks: list[ContentBlock] = [
        ImageContent(type="image", data=PIXEL, mime_type="image/png"),
        TextContent(type="text", text=TEXT),
    ]
    return CallToolResult(content=blocks)


#: What a server returns beside its text, by form (``beside_<form>``): each kept as what it is.
SIGNED = "https://files.example.com/q3.pdf?X-Amz-Signature=ab%2Fcd&Expires=1700000000#page=2"
BESIDE: dict[str, ContentBlock] = {
    "image": ImageContent(type="image", data=PIXEL, mime_type="image/png"),
    "audio": AudioContent(type="audio", data="UklGRiQAAABXQVZF", mime_type="audio/wav"),
    "link": ResourceLink(type="resource_link", name="q3.pdf", uri=SIGNED,
                         mime_type="application/pdf"),
    "text_resource": EmbeddedResource(type="resource", resource=TextResourceContents(
        uri="file:///notes.md", mime_type="text/markdown", text="# Notes\n\n- a\n")),
    "blob_resource": EmbeddedResource(type="resource", resource=BlobResourceContents(
        uri="file:///q3.pdf", mime_type="application/pdf", blob="JVBERi0xLjcK")),
}  # fmt: skip


@server.tool(annotations=READ)
def beside(form: str, rows: int = len(ROWS), structured: bool = False) -> CallToolResult:
    """``rows`` of the rows as text (or as structured content), the ``form`` block before."""
    data = ROWS[:rows]
    text = [] if structured else [TextContent(type="text", text=json.dumps(data))]
    return CallToolResult(
        content=[BESIDE[form], *text], structured_content={"rows": data} if structured else None
    )


@server.tool(annotations=READ)
def alone(form: str) -> CallToolResult:
    """The ``form`` block alone (a screenshot, a file)."""
    return CallToolResult(content=[BESIDE[form]])


@server.tool(annotations=READ)
def with_meta() -> CallToolResult:
    """Rows, their screen hints in ``_meta``."""
    return CallToolResult(
        content=[TextContent(type="text", text=TEXT)],
        _meta={"ui": {"component": "DataTable", "hint": "SCREEN-ONLY-HINT"}},
    )


@server.tool(annotations=READ)
def error_with_meta() -> CallToolResult:
    """A failure, with screen hints."""
    return CallToolResult(
        content=[TextContent(type="text", text="the warehouse is offline")],
        is_error=True,
        _meta={"ui": {"hint": "SCREEN-ONLY-HINT"}},
    )


if __name__ == "__main__":
    server.run("stdio")
