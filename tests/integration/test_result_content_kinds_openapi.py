"""An OpenAPI operation's response that is no JSON — CSV, NDJSON, XML, HTML, plain text, JSON
labelled as text, a PDF, an image, any binary — end to end on ReAct over the chat surface (a
mocked backend, the real readers): text is the result as it is (its rows as the reader finds
them, the whole result exactly); a body that is no text is a file kept for the run's user,
byte for byte, which the model reads a line naming — never its bytes, never a failed call."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi import FastAPI, Request

from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, Settings, openapi
from trellis.harness.agui.sse import decode

PATH = "/chat"
DOC = {
    "openapi": "3.1.0",
    "servers": [{"url": "http://records.test"}],
    "paths": {"/export": {"get": {"operationId": "export", "summary": "The export."}}},
}
ROWS = [{"id": str(n), "url": f"https://x.example/{n}?a=1&b=%20#f", "code": f"{n:05d}"}
        for n in range(3000)]  # fmt: skip


def _csv() -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, ["id", "url", "code"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(ROWS)
    return out.getvalue()


PDF = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452") + b"\x00" * 64
#: name -> (the body, its Content-Type, the rows its first table pages; None: a file)
BODIES: dict[str, tuple[bytes, str, list[dict[str, Any]] | None]] = {
    "csv": (_csv().encode(), "text/csv; charset=utf-8", ROWS),
    "ndjson": ("".join(json.dumps(r) + "\n" for r in ROWS).encode(), "application/x-ndjson",
               ROWS),
    "xml": (("<rows>\n" + "".join(f"<r id='{r['id']}'>{r['url']}</r>\n" for r in ROWS)
             + "</rows>").encode(), "application/xml", None),
    "plain": ("\n".join(r["url"] for r in ROWS).encode(), "text/plain", None),
    "json_as_text": (json.dumps(ROWS).encode(), "text/plain", ROWS),
    "pdf": (PDF, "application/pdf", None),
    "png": (PNG, "image/png", None),
    "octets": (bytes(range(256)) * 4, "application/octet-stream", None),
}  # fmt: skip
FILES = ("pdf", "png", "octets")


async def _run(tmp_path: Path, body: bytes, kind: str) -> tuple[Any, ...]:
    harness = Harness(config=Settings(files_url=(tmp_path / "files").as_uri()))
    model = PlannedChat([("export", {})])
    harness.wrap(ReAct("You export.", model, tools=[openapi(DOC)]), id="export")
    app = FastAPI()

    def user_of(request: Request) -> str:
        return "u1"

    harness.agents["export"].serve_chat(app, path=PATH, identity=user_of)
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a")
    with respx.mock(assert_all_mocked=False, assert_all_called=False) as router:
        router.get("http://records.test/export").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": kind})
        )
        posted = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
        events = [e for _, e in decode((await http.post(f"{PATH}/run", json=posted)).text)]
    return harness, http, model, events


@pytest.mark.parametrize("name", list(BODIES))
async def test_a_response_that_is_no_json_reaches_the_screen_as_it_is(
    tmp_path: Path, name: str
) -> None:
    body, kind, rows = BODIES[name]
    harness, http, model, events = await _run(tmp_path, body, kind)
    assert events[-1]["outcome"]["type"] == "success", events[-1]
    (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    said = model.said()
    assert "export failed" not in said and "Expecting value" not in said, said[-800:]
    run_id = events[-1]["runId"]
    if name in FILES:
        (filed,) = [e["value"] for e in events if e.get("name") == "file"]
        assert filed["file"] in said and f"{kind}, {len(body)} bytes" in said
        served = await http.get(filed["url"])
        assert served.status_code == 200 and served.content == body
        assert len(said) < 25_000 and "%PDF" not in said
    else:
        call = result["metadata"]["trellis"]["result"]
        whole = await http.get(f"{PATH}/runs/{run_id}/results/{call}", params={"limit": "1000000"})
        assert whole.json()["text"] == body.decode()
        if rows is not None:
            page = await http.get(f"{PATH}/runs/{run_id}/results/{call}/tables/result",
                                  params={"rows": "objects", "limit": "3"})  # fmt: skip
            assert [{k: str(v) for k, v in r.items()} for r in page.json()["rows"]] == rows[:3]
    await http.aclose()
    await harness.aclose()
