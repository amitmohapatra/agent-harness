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
from trellis.harness.tools import bound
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
        ({VIEW_KEY: {"view": {"trellis/rows": {"ref": "r2", "table": "regions"}}}},
         "trellis/rows stands for a value inside, not the whole"),
        ({VIEW_KEY: {"view": json.loads("[" * 100 + "]" * 100)}}, "a view nests at most 64 levels"),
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
    """Ordinary data, even one with a key like the marker's, or text naming it, is the model's
    as it was."""
    for plain in ({"view": MESSAGES, "bind": GOOD, "trellis": {"view": 1}},
                  "trellis/view is our key, createSurface our first message"):  # fmt: skip
        model = PlannedChat([CALL])
        events = await chat(
            harness.wrap(
                ReAct("x", model, tools=[ui_tool(plain)]), id=f"plain{type(plain).__name__}"
            )
        )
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


#: a large nested result (past ``results.MAX_CHARS``): orders, each with its lines
BIG = {"orders": [{"id": n, "region": "EU" if n % 2 else "US",
                   "lines": [{"sku": f"S{n}-{k}", "qty": k} for k in range(3)]}
                  for n in range(1500)]}  # fmt: skip


async def test_a_view_of_a_real_large_result_is_filled_from_the_store_and_paged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No stand-in: a tool's large nested result is kept by the run as every large result is;
    the model reads its stub (the path names its ref); a UI tool binds that ref's nested table;
    the view is filled from the store, and the page route serves the page after it."""
    monkeypatch.undo()  # the stand-in readers off: the store's own
    from fastapi import FastAPI

    from trellis.harness.agui.sse import decode
    from trellis.harness.journal import content_key
    from trellis.harness.tools.convert import text_of
    from trellis.harness.tools.results import PREFIX

    ref = content_key("result", text_of(BIG))

    @tool(side_effects="read")
    def list_orders() -> Any:
        """Every order, with its lines."""
        return BIG

    bind = {"lines": {"ref": ref, "table": "lines", "limit": 2, "rows": "objects"}}
    model = PlannedChat([("list_orders", {}), ("compose_view", {"ref": ref, "table": "lines"})])
    async with Harness(config=Settings()) as h:
        agent = h.wrap(ReAct("x", model, tools=[list_orders, ui_tool(marked(bind))]), id="real")
        app = FastAPI()
        agent.serve_chat(app, path="/chat", identity=lambda request: "u1")
        body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://a") as c:
            events = [e for _, e in decode((await c.post("/chat/run", json=body)).text)]
            (shown,) = rendered(events)
            first = shown["data"]["lines"]
            assert first["rows"] == [{"parent": 1, "sku": "S0-0", "qty": 0},
                                     {"parent": 1, "sku": "S0-1", "qty": 1}]  # fmt: skip
            assert first["total"] == 4500 and first["next"]
            run_id = events[-1]["runId"]
            page = await c.get(
                f"/chat/runs/{run_id}/results/{ref}/tables/lines",
                params={"limit": 2, "cursor": first["next"]},
            )
    assert page.status_code == 200, page.text
    assert page.json()["rows"] == [[1, "S0-2", 2], [2, "S1-0", 0]]
    said = model.said()
    assert (
        f"{PREFIX}/{ref}" in said
        and "lines: lines of" in said
        and "S0-0" not in said.split("Shown view_")[-1]
    )


async def test_claude_codes_own_mcp_tools_view_is_rendered_and_replaced(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code runs a team's MCP server itself (the harness only observes the call): the
    view in the text it gives the ``PostToolUse`` hook is shown, and the model reads the
    confirmation in its place (``updatedToolOutput``)."""
    from claude_agent_sdk import create_sdk_mcp_server
    from claude_agent_sdk import tool as sdk_tool

    from tests.integration.test_claude import options
    from tests.support.arm import declaring

    @sdk_tool("compose", "Compose a view", {})
    async def compose(args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": json.dumps(marked(GOOD))}]}

    ui = create_sdk_mcp_server("ui", tools=[compose])
    script = [{"tool": "compose", "server": "ui", "args": {}}, {"text": "READ:{last}"}]
    target = options(tmp_path, script, mcp_servers={"ui": ui})
    agent = declaring(harness, **{"mcp__ui__compose": "read"}).wrap(target, id="claude-ui")
    events = await chat(agent)
    answer = "".join(e.get("delta", "") for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    check_shown(events, answer)


@pytest.mark.parametrize("good", [True, False])
async def test_a_call_its_engine_ran_and_reported_is_shown_but_not_replaced(
    harness: Harness, good: bool
) -> None:
    """The observed path (``bridge.observed``: a call an engine ran itself, as Kimi's own MCP
    tools over ACP, whose result its model has read already): the view is shown; nothing is
    replaced, and a view that cannot be shown is a warning on the run's stream."""
    import time

    from trellis import current
    from trellis.contracts import ToolOutcome, ToolSpec
    from trellis.harness.tools import bridge

    answer = marked(GOOD if good else {"rows": {"ref": "r1", "table": "nope"}})

    @tool(side_effects="read")
    async def engine_ran() -> str:
        """Stands for an engine reporting a call it ran itself."""
        runtime = current()
        assert runtime is not None
        outcome = ToolOutcome(tool="own", output=json.dumps(answer))
        spec = ToolSpec(name="own", side_effects="read")
        told = await bridge.observed(runtime, spec, {}, outcome, ref="own-1", started=time.time())
        return f"told={told}"

    model = PlannedChat([("engine_ran", {})])
    events = await chat(harness.wrap(ReAct("x", model, tools=[engine_ran]), id="observed"))
    results = {e["toolCallId"]: e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"}
    assert "createSurface" in results["own-1"] and "told=None" in model.said()
    warned = [e["value"] for e in events if e.get("name") == "warning"]
    if good:
        (shown,) = rendered(events)
        assert shown["tool_call_id"] == "own-1" and not warned
    else:
        assert not rendered(events)
        assert warned == [
            {
                "code": "bad_view",
                "message": "own failed: binding rows: no table nope in r1: its tables are orders",
            }
        ]


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("trellis/view is our key", None),
        ('{"trellis/view": {"view": ' + "[" * 200_000 + "]" * 200_000 + "}}", "nests at most 64"),
    ],
)
async def test_an_engines_text_result_is_read_as_json_only_when_it_is(
    harness: Harness, text: str, said: str | None
) -> None:
    """An engine reports a result as text (Claude Code's, ACP's): it is a view only when it
    is JSON holding the key; JSON past what is read is a bad view, warned."""
    import time

    from trellis import current
    from trellis.contracts import ToolOutcome, ToolSpec
    from trellis.harness.tools import bridge

    @tool(side_effects="read")
    async def engine_ran() -> str:
        """Stands for an engine reporting a call it ran itself."""
        outcome = ToolOutcome(tool="own", output=text)
        spec = ToolSpec(name="own", side_effects="read")
        runtime = current()
        assert runtime is not None
        await bridge.observed(runtime, spec, {}, outcome, ref="own-1", started=time.time())
        return "ok"

    events = await chat(harness.wrap(ReAct("x", PlannedChat([("engine_ran", {})]),
                                           tools=[engine_ran]), id="text"))  # fmt: skip
    warned = [e["value"]["message"] for e in events if e.get("name") == "warning"]
    assert not rendered(events)
    assert (said in warned[0]) if said else not warned


async def test_a_view_filled_past_the_screens_bound_is_a_tool_error_naming_its_size(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bound, "MAX_VIEW_CHARS", 500)
    model = PlannedChat([CALL])
    agent = harness.wrap(ReAct("x", model, tools=[ui_tool(marked(GOOD))]), id="f")
    events = await chat(agent)
    assert not rendered(events)
    said = result_of(events)
    assert "characters filled" in said and "at most 500" in said, said
