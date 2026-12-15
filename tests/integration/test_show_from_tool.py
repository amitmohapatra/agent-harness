"""A tool's own view: the company's UI service, given to the agent as a tool (a function, an
OpenAPI operation, an MCP tool: its name and arguments its own), returns a view whose places
are bound to the run's stored results under the one reserved key ``trellis/view``. In a run a
front end started, the harness checks each binding, fills its first page (as ``show`` does),
sends the view as the ``render`` event, and the model reads a short confirmation in the view's
place; a bad binding is a tool error naming it. With no front end, the result is the tool's.

The stored-result readers are stood in for (``tests/support/shown.py``)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.integration.test_show import REGIONS, RESULTS, ROW_MARK, chat, rendered, result_of
from tests.support.mcp_ui_server import MESSAGES
from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from trellis import Harness, ReAct, Settings, mcp, openapi, stdio, tool
from trellis.contracts import RunEventType
from trellis.harness.tools.tool_view import VIEW_KEY

POINTER = "/2/updateDataModel/value/regions"


def marked(bind: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {VIEW_KEY: {"view": copy.deepcopy(MESSAGES), "bind": bind}, **more}


GOOD = {
    POINTER: {"ref": "r2", "table": "regions", "rows": "objects"},
    "orders": {"ref": "r1", "table": "orders", "sort": ["-total"], "limit": 2},
}
SURFACE_SERVER = Path(__file__).parents[1] / "support" / "mcp_ui_server.py"


@pytest.fixture
async def harness() -> Any:
    async with Harness(config=Settings()) as h:
        yield h


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    Stored(None, RESULTS).install(monkeypatch)


def ui_tool(answer: Any) -> Any:
    @tool(side_effects="read")
    def compose_view(ref: str, table: str) -> Any:
        """Compose a view of a stored result's table on the user's screen."""
        return copy.deepcopy(answer)

    return compose_view


CALL = ("compose_view", {"ref": "r2", "table": "regions"})


def check_shown(events: list[dict[str, Any]], said: str, *, told: bool = True) -> None:
    """The view rendered, filled; the model told it was shown (``told``), never its rows."""
    (shown,) = rendered(events)
    (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert shown["tool_call_id"] == result["toolCallId"] and shown["view_id"].startswith("view_")
    assert shown["view"][2]["updateDataModel"]["value"]["regions"] == REGIONS
    assert shown["data"]["orders"]["rows"] == [[119, "EU", 1190], [118, "US", 1180]]
    assert shown["bind"] == GOOD
    filled = copy.deepcopy(shown["view"])
    filled[2]["updateDataModel"]["value"]["regions"] = []
    assert filled == MESSAGES  # nothing else of the payload changed
    confirmed = f"Shown {shown['view_id']}; {POINTER}: regions of r2, 2 rows; orders: orders of r1, 120 rows"
    assert not told or confirmed in said
    assert "createSurface" not in said and "1190" not in said and ROW_MARK not in said


async def test_a_function_tools_view_is_rendered_and_the_model_reads_a_confirmation(
    harness: Harness,
) -> None:
    model = PlannedChat([CALL])
    agent = harness.wrap(ReAct("x", model, tools=[ui_tool(marked(GOOD, note="kept"))]), id="f")
    events = await chat(agent)
    assert events[-1]["outcome"]["type"] == "success"
    said = model.said()
    check_shown(events, said)
    told = json.loads(result_of(events).replace("'", '"'))
    assert told == {VIEW_KEY: told[VIEW_KEY], "note": "kept"}  # the tool's other keys, as is
    assert told[VIEW_KEY] in json.loads(said)[-1][-1]["content"]


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (marked({"rows": {"ref": "r2", "table": "customers"}}), "binding rows: no table customers"),
        (marked({"rows": {"ref": "r1", "table": "orders", "colour": "red"}}),
         "binding rows: unknown key colour"),
        (marked({"/9/x": {"ref": "r2", "table": "regions"}}), "binding /9/x: no such place"),
        (marked({"rows": {"ref": "r7", "table": "orders"}}), "no stored result r7 in this run"),
        (marked({"rows": {"ref": "r1", "table": "orders", "columns": ["colour"]}}),
         "binding rows: no column colour"),
        ({VIEW_KEY: [1]}, f"{VIEW_KEY} is an object of view and bind"),
        ({VIEW_KEY: {"bind": {}}}, f"{VIEW_KEY} is an object of view and bind"),
        ({VIEW_KEY: {"view": {}, "bind": {}, "x": 1}}, "an opaque view has view and bind only: unknown key x"),
        ({VIEW_KEY: {"view": {}, "bind": [1]}}, "bind is an object of bindings"),
    ],
)  # fmt: skip
async def test_a_view_that_cannot_be_shown_is_a_tool_error_naming_what(
    harness: Harness, answer: Any, said: str
) -> None:
    model = PlannedChat([CALL])
    events = await chat(harness.wrap(ReAct("x", model, tools=[ui_tool(answer)]), id="bad"))
    (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert not rendered(events) and said in result["content"]
    assert said in model.said() and events[-1]["outcome"]["type"] == "success"


async def test_without_a_front_end_the_result_is_the_tools_own(harness: Harness) -> None:
    """Nothing to render to: the result is left as the tool returned it, view and all."""
    model = PlannedChat([CALL])
    agent = harness.wrap(ReAct("x", model, tools=[ui_tool(marked(GOOD))]), id="code")
    events = [e async for e in agent.stream("show", user="u1")]
    (result,) = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert result.data["output"] == marked(GOOD)
    assert not [e for e in events if e.type is RunEventType.CUSTOM and e.data["name"] == "render"]
    assert "createSurface" in model.said()


async def test_a_result_with_no_view_is_as_it_was(harness: Harness) -> None:
    """Ordinary data, even one with a key like the marker's, is the model's as it was."""
    plain = {"view": MESSAGES, "bind": GOOD, "trellis": {"view": 1}}
    model = PlannedChat([CALL])
    events = await chat(harness.wrap(ReAct("x", model, tools=[ui_tool(plain)]), id="plain"))
    (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert not rendered(events) and "failed" not in result["content"]
    assert "createSurface" in model.said()


def operation_document() -> dict[str, Any]:
    op = {
        "operationId": "composeView",
        "parameters": [{"name": "ref", "in": "query", "schema": {"type": "string"}}],
        "responses": {"200": {"description": "a view"}},
    }
    return {"openapi": "3.1.0", "servers": [{"url": "http://ui.test"}],
            "paths": {"/views": {"get": op}}}  # fmt: skip


@respx.mock
async def test_an_openapi_operations_view_is_rendered(harness: Harness) -> None:
    respx.get(url__regex=r"http://ui\.test/views").mock(
        return_value=httpx.Response(200, json=marked(GOOD))
    )
    model = PlannedChat([("composeView", {"ref": "r2"})])
    agent = harness.wrap(ReAct("x", model, tools=[openapi(operation_document())]), id="oa")
    events = await chat(agent)
    check_shown(events, model.said())


@pytest.mark.parametrize("carrier", ["structured", "meta"])
async def test_an_mcp_tools_view_is_rendered(harness: Harness, carrier: str) -> None:
    """In ``structuredContent`` (what the model reads: the view replaced by the confirmation)
    or in ``_meta`` (the spec's place for what is not the model's: the model reads the tool's
    own text; the view is rendered and left off the result's event)."""
    model = PlannedChat([(f"ui-{carrier}", {})])
    server = mcp(stdio(sys.executable, str(SURFACE_SERVER)), name="ui")
    events = await chat(harness.wrap(ReAct("x", model, tools=[server]), id=f"m{carrier}"))
    check_shown(events, model.said(), told=carrier == "structured")
    (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert VIEW_KEY not in (result.get("meta") or {})
    if carrier == "meta":
        assert "the regions view" in model.said()


async def test_an_mcp_tools_bad_view_in_meta_is_a_tool_error(harness: Harness) -> None:
    model = PlannedChat([("ui-broken", {})])
    server = mcp(stdio(sys.executable, str(SURFACE_SERVER)), name="ui")
    events = await chat(harness.wrap(ReAct("x", model, tools=[server]), id="mbroken"))
    assert not rendered(events)
    assert "binding /9/x: no such place in the view" in result_of(events)
