"""An MCP server's content that is no text — an image, audio, an embedded resource (text or
blob), a resource link — alone and beside text or structured content, under the keep limit and
past it, end to end on ReAct over the chat surface (a real stdio server, the real readers).

Kept as what it is: the text or structured content is the result's data (its tables, exactly
the rows); each file is kept for the run's user (a ``file`` event, served by the files route,
byte for byte) and a link stays its URI; the model reads a line naming each, never base64."""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.mcp_shapes_server import BESIDE, ROWS, SIGNED
from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, Settings, mcp, stdio
from trellis.harness.agui.sse import decode
from trellis.harness.tools.mcp import CONTENT

PATH = "/chat"
SERVER = Path(__file__).parents[1] / "support" / "mcp_shapes_server.py"
#: the start of each block's base64: never in what the model reads
BASE64 = ("iVBORw0KGgo", "UklGRiQ", "JVBERi0")


def _bytes(form: str) -> bytes | None:
    """What the file kept of ``form``'s block holds; ``None``: a link, no file."""
    block: Any = BESIDE[form]
    held = getattr(block, "resource", block)
    if form == "link":
        return None
    if getattr(held, "text", None) is not None:
        return str(held.text).encode()
    return base64.b64decode(getattr(held, "data", None) or held.blob)


async def _run(tmp_path: Path, call: str, args: dict[str, Any]) -> tuple[Any, ...]:
    harness = Harness(config=Settings(files_url=(tmp_path / "files").as_uri()))
    model = PlannedChat([(f"shapes-{call}", args)])
    server = mcp(stdio(sys.executable, str(SERVER)), name="shapes")
    app = FastAPI()

    def user_of(request: Request) -> str:
        return "u1"

    harness.wrap(ReAct("You read.", model, tools=[server]), id="shapes").serve_chat(
        app, path=PATH, identity=user_of
    )
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a")
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
    events = [e for _, e in decode((await http.post(f"{PATH}/run", json=body)).text)]
    assert events[-1]["outcome"]["type"] == "success", events[-1]
    return harness, http, model, events


async def _file_served(http: httpx.AsyncClient, events: list[dict[str, Any]], want: bytes) -> str:
    (filed,) = [e["value"] for e in events if e.get("name") == "file"]
    got = await http.get(filed["url"])
    assert got.status_code == 200 and got.content == want
    return str(filed["file"])


@pytest.mark.parametrize("form", list(BESIDE))
@pytest.mark.parametrize("rows", [5, len(ROWS)], ids=["under_the_keep_limit", "kept"])
@pytest.mark.parametrize("structured", [False, True], ids=["text", "structured"])
async def test_content_beside_the_data_is_kept_as_what_it_is(
    tmp_path: Path, form: str, rows: int, structured: bool
) -> None:
    args = {"form": form, "rows": rows, "structured": structured}
    harness, http, model, events = await _run(tmp_path, "beside", args)
    said = model.said()
    assert not any(b in said for b in BASE64), said[:2000]
    assert CONTENT in said  # what else the result held, said first
    want = _bytes(form)
    if want is None:
        assert SIGNED in said  # the link, exactly
    else:
        assert await _file_served(http, events, want) in said
    (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    run_id = events[-1]["runId"]
    call = result.get("metadata", {}).get("trellis", {}).get("result")
    if rows == len(ROWS):  # kept: the data is its table, named as without the block
        assert len(said) < 25_000 and call
        route = f"{PATH}/runs/{run_id}/results/{call}/tables"
        listed = (await http.get(route)).json()["tables"]
        table = "rows" if structured else "result"
        assert [(t["name"], t["rows"]) for t in listed] == [(table, len(ROWS))]
        page = (await http.get(f"{route}/{table}", params={"rows": "objects", "limit": "3"})).json()
        assert page["rows"] == ROWS[:3]
    else:
        assert str(ROWS[4]["pad"]) in said
    await http.aclose()
    await harness.aclose()


@pytest.mark.parametrize("form", list(BESIDE))
async def test_content_alone_is_kept_and_named_to_the_model(tmp_path: Path, form: str) -> None:
    harness, http, model, events = await _run(tmp_path, "alone", {"form": form})
    said = model.said()
    assert not any(b in said for b in BASE64)
    want = _bytes(form)
    assert (SIGNED if want is None else await _file_served(http, events, want)) in said
    await http.aclose()
    await harness.aclose()
