"""Corner cases of where a large result comes from and how big it is, end to end on ReAct
over the chat surface (a scripted model, the real readers, no stand-in): a function tool
returning Python values JSON has no place for, an MCP server's result in each of its forms,
and the limits exactly at and one past each (the stream's 2,000-character preview, the
80,000-character keep in Python characters and UTF-16 units, the view's bound).

Cases are the review's inventory (``R-``, ``E-``, ``P-`` ids); a case the harness does not
meet yet is a strict xfail naming its finding."""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import json
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from pydantic import BaseModel

from tests.support.mcp_shapes_server import ROWS
from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, Settings, mcp, stdio, tool
from trellis.harness import views
from trellis.harness.agui.sse import decode
from trellis.harness.events import PREVIEW_CHARS
from trellis.harness.tools import bound, results

PATH = "/chat"
SERVER = Path(__file__).parents[1] / "support" / "mcp_shapes_server.py"
#: how many items make each function tool's result past the keep limit
MANY = 4_000


@dataclasses.dataclass
class Line:
    sku: str
    qty: int


class Plan(BaseModel):
    plan: str
    units: int


def _values(name: str) -> Any:
    """A tool's return value, past the keep limit as JSON: each a Python value JSON has no
    place for, or one ``json.dumps`` refuses (R-44, R-47)."""
    made: dict[str, Any] = {
        "datetime": lambda: [{"at": datetime.datetime(2024, 1, 1, n % 24)} for n in range(MANY)],
        "decimal": lambda: [{"price": decimal.Decimal(f"{n}.10")} for n in range(MANY)],
        "uuid": lambda: [{"id": uuid.UUID(int=n)} for n in range(MANY)],
        "bytes": lambda: [{"blob": b"\x00\xff" * 10} for _ in range(MANY)],
        "dataclass": lambda: [Line(f"S{n}", n) for n in range(MANY)],
        "pydantic": lambda: [Plan(plan=f"p{n}", units=n) for n in range(MANY)],
        "set": lambda: {"skus": set(range(20_000))},
        "tuple_keys": lambda: {(n, n + 1): "x" * 10 for n in range(MANY)},
        "nan": lambda: [{"v": float("nan")} for _ in range(2 * MANY)],
    }
    return made[name]()


def _served(agent: Any) -> httpx.AsyncClient:
    app = FastAPI()

    def user_of(request: Request) -> str:
        return request.headers.get("x-user", "")

    agent.serve_chat(app, path=PATH, identity=user_of)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
    )


async def _chat(http: httpx.AsyncClient) -> tuple[str, list[dict[str, Any]]]:
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
    events = [e for _, e in decode((await http.post(f"{PATH}/run", json=body)).text)]
    return str(events[-1]["runId"]), events


def _strict(text: str) -> Any:
    def refuse(constant: str) -> Any:
        raise ValueError(constant)

    return json.loads(text, parse_constant=refuse)


def _results(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == "TOOL_CALL_RESULT"]


@pytest.fixture
def harness() -> Iterator[Harness]:
    yield Harness(config=Settings())


# --------------------------------------------------------------------------- tool source
@pytest.mark.parametrize(
    "name",
    ["datetime", "decimal", "uuid", "bytes", "dataclass", "pydantic", "set", "tuple_keys",
     "nan"],
)  # fmt: skip
async def test_a_function_tools_python_values_are_kept_previewed_as_json_and_read_whole(
    harness: Harness, name: str
) -> None:
    """R-44 to R-47, P-06: whatever a function returns, the run goes on, the stream's preview
    is strict JSON, the model reads a stub, and the whole result is read back by its call."""

    @tool(side_effects="read")
    def export() -> Any:
        """The export."""
        return _values(name)

    model = PlannedChat([("export", {})])
    agent = harness.wrap(ReAct("You export.", model, tools=[export]), id="export")
    async with _served(agent) as http:
        run_id, events = await _chat(http)
        assert events[-1]["type"] == "RUN_FINISHED", events[-1]
        assert events[-1]["outcome"]["type"] == "success", events[-1]
        (result,) = _results(events)
        _strict(result["content"])  # what JavaScript's JSON.parse takes
        assert len(model.said()) < 25_000  # the model read a stub, not the export
        call = result["metadata"]["trellis"]["result"]
        whole = await http.get(f"{PATH}/runs/{run_id}/results/{call}", params={"limit": "1000"})
        assert whole.status_code == 200 and whole.json()["total"] > results.MAX_CHARS
    await harness.aclose()


async def test_a_function_returning_a_generator_reads_as_its_text_and_the_run_goes_on(
    harness: Harness,
) -> None:
    """R-47: a value with no JSON (a generator) is its text, kept as nothing to page."""

    @tool(side_effects="read")
    def export() -> Any:
        """The export."""
        return (n for n in range(MANY))

    model = PlannedChat([("export", {})])
    agent = harness.wrap(ReAct("You export.", model, tools=[export]), id="export")
    async with _served(agent) as http:
        _, events = await _chat(http)
    assert events[-1]["outcome"]["type"] == "success"
    assert "generator object" in model.said()
    await harness.aclose()


IMAGE_BESIDE = pytest.mark.xfail(
    strict=True,
    reason="R-53b: with an image beside a large text, the kept result's table is the image "
    "block (type, data, mime_type), not the text's rows",
)


@pytest.mark.parametrize(
    "form",
    ["text_only", "structured_only", "both", pytest.param("image_and_text", marks=IMAGE_BESIDE),
     "with_meta"],
)  # fmt: skip
async def test_an_mcp_servers_large_result_in_each_form_is_kept_and_paged_by_its_call(
    harness: Harness, form: str
) -> None:
    """R-49, R-53, E-09: text, structured content, both, an image beside the text, ``_meta``
    beside it: kept, the model reads a stub (never the screen's ``_meta``), the screen pages
    every row by the call its event names."""
    model = PlannedChat([(f"shapes-{form}", {})])
    server = mcp(stdio(sys.executable, str(SERVER)), name="shapes")
    agent = harness.wrap(ReAct("You read.", model, tools=[server]), id="shapes")
    async with _served(agent) as http:
        run_id, events = await _chat(http)
        assert events[-1]["outcome"]["type"] == "success", events[-1]
        (result,) = _results(events)
        said = model.said()
        assert len(said) < 25_000 and "SCREEN-ONLY-HINT" not in said
        call = result["metadata"]["trellis"]["result"]
        route = f"{PATH}/runs/{run_id}/results/{call}/tables"
        listed = await http.get(route)
        assert listed.status_code == 200, listed.text
        totals = {t["name"]: t["rows"] for t in listed.json()["tables"]}
        assert len(ROWS) in totals.values(), totals
    await harness.aclose()


async def test_an_mcp_error_carrying_meta_reaches_the_model_as_an_error_and_the_run_goes_on(
    harness: Harness,
) -> None:
    """R-52: an ``isError`` result is the call's error the model reads; its ``_meta`` never."""
    model = PlannedChat([("shapes-error_with_meta", {})])
    server = mcp(stdio(sys.executable, str(SERVER)), name="shapes")
    agent = harness.wrap(ReAct("You read.", model, tools=[server]), id="shapes")
    async with _served(agent) as http:
        _, events = await _chat(http)
    assert events[-1]["outcome"]["type"] == "success"
    said = model.said()
    assert "the warehouse is offline" in said and "SCREEN-ONLY-HINT" not in said
    await harness.aclose()


# --------------------------------------------------------------------------- size boundaries
@pytest.mark.parametrize(("size", "cut"), [(PREVIEW_CHARS, False), (PREVIEW_CHARS + 1, True)])
async def test_the_streams_preview_is_whole_at_its_limit_and_cut_one_past(
    harness: Harness, size: int, cut: bool
) -> None:
    """P-02: a text result of exactly 2,000 characters is shown whole, of 2,001 cut."""

    @tool(side_effects="read")
    def note() -> str:
        """The note."""
        return "n" * size

    agent = harness.wrap(ReAct("x", PlannedChat([("note", {})]), tools=[note]), id="note")
    async with _served(agent) as http:
        _, events = await _chat(http)
    (result,) = _results(events)
    truncated = result.get("metadata", {}).get("trellis", {}).get("truncated", False)
    assert truncated is cut
    assert (result["content"] == "n" * size) is not cut
    await harness.aclose()


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("k" * results.MAX_CHARS, False),
        ("k" * (results.MAX_CHARS + 1), True),
        ("\U0001f600" * (results.MAX_CHARS // 2), False),  # 80,000 UTF-16 units
        ("\U0001f600" * (results.MAX_CHARS // 2 + 1), True),  # 80,002 UTF-16 units
    ],
    ids=["at_limit", "one_past", "emoji_at_limit", "emoji_one_past"],
)
async def test_a_result_at_the_keep_limit_is_read_whole_and_one_past_it_is_kept(
    harness: Harness, text: str, kept: bool
) -> None:
    """E-04 on ReAct: whole at 80,000 characters (Python's and UTF-16's count), kept past it."""

    @tool(side_effects="read")
    def report() -> str:
        """The report."""
        return text

    model = PlannedChat([("report", {})])
    agent = harness.wrap(ReAct("x", model, tools=[report]), id="report")
    async with _served(agent) as http:
        _, events = await _chat(http)
    assert events[-1]["outcome"]["type"] == "success"
    assert (json.dumps(text)[1:-1] in model.said()) is not kept  # as the request escapes it
    await harness.aclose()


@pytest.mark.parametrize("over", [0, 1])
def test_a_filled_view_at_its_bound_is_sent_and_one_past_is_refused(
    monkeypatch: pytest.MonkeyPatch, over: int
) -> None:
    """The view bound (``bound.MAX_VIEW_CHARS``, 1,000,000), lowered: exactly at it is sent,
    one character past it is a ``BadView`` naming its size."""
    view = {"component": "DataTable", "rows": ["r" * 50]}
    monkeypatch.setattr(bound, "MAX_VIEW_CHARS", len(json.dumps(view)) - over)
    if over:
        with pytest.raises(views.BadView, match="characters filled"):
            bound.within(view)
    else:
        bound.within(view)
