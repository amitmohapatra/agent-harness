"""Data references: a model that calls a UI tool of the company's (its name, arguments and
format its own) cannot write a stored result's rows into the call, which it never holds. It
writes ``{"trellis/rows": {"ref", "table", ...}}`` where the rows belong; at the one decision
point, after the call is decided on what the model wrote, the harness puts the table's first
page there (each row an object) — what the tool runs with and what ``TOOL_CALL_ARGS`` show,
with a ``bound_rows`` event naming each reference's place, binding and page for paging the
rest. The model's own request keeps its small reference; a bad one is the call's refusal,
naming it, and the tool is not run.

The stored-result readers are stood in for (``tests/support/shown.py``)."""

from __future__ import annotations

import copy
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tests.support.mcp_ui_server import MESSAGES
from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from tests.support.stored_results import RESULTS, chat, result_of
from trellis import Harness, Hooks, ReAct, Settings, mcp, stdio, tool
from trellis.harness.agui.sse import decode
from trellis.harness.tools import bound
from trellis.harness.tools.bound import BOUND_ROWS, ROWS_KEY

SERVER = Path(__file__).parents[1] / "support" / "mcp_ui_server.py"
REFERENCE = {ROWS_KEY: {"ref": "r2", "table": "regions"}}


def payload(reference: Any = REFERENCE) -> dict[str, Any]:
    messages = copy.deepcopy(MESSAGES)
    messages[2]["updateDataModel"]["value"]["regions"] = reference
    return {"messages": messages}


class Decided(Hooks):
    """What the run's ``before_tool`` hooks saw: each call's arguments, once a decision."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    async def before_tool(self, call: Any) -> None:
        self.seen.append(copy.deepcopy(call.args))


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    async with Harness(config=Settings()) as h:
        yield h


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    Stored(None, RESULTS).install(monkeypatch)


def args_of(events: list[dict[str, Any]], call_id: str) -> dict[str, Any]:
    deltas = [
        e["delta"] for e in events if e["type"] == "TOOL_CALL_ARGS" and e["toolCallId"] == call_id
    ]
    return json.loads("".join(deltas))


async def test_an_mcp_ui_tool_runs_with_the_rows_and_the_model_keeps_its_reference(
    harness: Harness,
) -> None:
    model = PlannedChat([("ui-render_ui", {"payload": payload()})])
    decided = Decided()
    server = mcp(stdio(sys.executable, str(SERVER)), name="ui")
    agent = harness.wrap(ReAct("x", model, tools=[server]), id="render", hooks=[decided])
    events = await chat(agent)
    assert result_of(events) == "rendered 2 regions, first EU"  # the tool had the rows
    assert decided.seen == [{"payload": payload()}]  # one decision, on the reference
    (call,) = [e for e in events if e["type"] == "TOOL_CALL_START"]
    shown = args_of(events, call["toolCallId"])
    regions = shown["payload"]["messages"][2]["updateDataModel"]["value"]["regions"]
    assert regions == [{"region": "EU", "total": 3600}, {"region": "US", "total": 3540}]
    (bound,) = [e["value"] for e in events if e.get("name") == BOUND_ROWS]
    place = "/payload/messages/2/updateDataModel/value/regions"
    assert bound["tool_call_id"] == call["toolCallId"]
    assert bound["bind"] == {place: {"rows": "objects", "ref": "r2", "table": "regions"}}
    assert bound["data"][place] == {"columns": ["region", "total"], "total": 2, "next": None}
    said = model.said()
    assert ROWS_KEY in said and "3540" not in said  # the model reads its own reference


REGIONS_REF: dict[str, Any] = {"ref": "r2", "table": "regions"}


@pytest.mark.parametrize(
    ("reference", "said"),
    [
        ({ROWS_KEY: {"ref": "r2", "table": "nope"}}, "binding /payload/messages/2/updateDataModel"
         "/value/regions: no table nope in r2"),
        ({ROWS_KEY: {"ref": "r9", "table": "regions"}}, "no stored result r9 in this run"),
        ({ROWS_KEY: "r2"}, "an object naming its ref and table"),
        ({ROWS_KEY: {"ref": "r2", "table": "regions", "sql": "x"}}, "unknown key sql"),
        ({ROWS_KEY: {"ref": 1, "table": "regions"}}, "an object naming its ref"),
        ({ROWS_KEY: {**REGIONS_REF, "where": [["region", "eq"]]}},
         "where is a list of [column, operator, value]"),
        ({ROWS_KEY: {**REGIONS_REF, "where": "region=EU"}}, "where is a list"),
        ({ROWS_KEY: {**REGIONS_REF, "limit": "abc"}}, "limit is a whole number above 0"),
        ({ROWS_KEY: {**REGIONS_REF, "limit": 0}}, "limit is a whole number"),
        ({ROWS_KEY: {**REGIONS_REF, "sort": [1]}}, "sort is a list of column names"),
        ({ROWS_KEY: {**REGIONS_REF, "columns": "id"}}, "columns is a list"),
        ({ROWS_KEY: {**REGIONS_REF, "rows": "tuples"}}, "rows is arrays or objects"),
    ],
)  # fmt: skip
async def test_a_bad_reference_is_the_calls_refusal_and_the_tool_is_not_run(
    harness: Harness, reference: Any, said: str
) -> None:
    ran: list[Any] = []

    @tool(side_effects="read")
    def render_ui(payload: dict[str, Any]) -> str:
        """Render an A2UI payload."""
        ran.append(payload)
        return "rendered"

    model = PlannedChat([("render_ui", {"payload": payload(reference)})])
    events = await chat(harness.wrap(ReAct("x", model, tools=[render_ui]), id="bad"))
    told = result_of(events)
    assert told.startswith("render_ui was not run:") and said in told and not ran
    assert said in model.said() and events[-1]["outcome"]["type"] == "success"


async def test_a_front_end_tool_is_given_the_rows(harness: Harness) -> None:
    """An AG-UI front-end tool (the app runs it): its ``TOOL_CALL_ARGS`` carry the rows, and
    ``bound_rows`` how to page the rest."""
    render = {"name": "render_ui", "description": "Render an A2UI payload.",
              "parameters": {"type": "object", "properties": {"payload": {"type": "object"}}}}  # fmt: skip
    model = PlannedChat([("render_ui", {"payload": payload({ROWS_KEY: {
        "ref": "r1", "table": "orders", "sort": ["-total"], "limit": 2, "rows": "arrays"}})})])  # fmt: skip
    app = FastAPI()
    harness.wrap(ReAct("x", model), id="front").serve_chat(app, path="/c", identity=lambda r: "u1")
    body = {"threadId": "t1", "tools": [render],
            "messages": [{"id": "m1", "role": "user", "content": "show"}]}  # fmt: skip
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        events = [e for _, e in decode((await c.post("/c/run", json=body)).text)]
    (call,) = [e for e in events if e["type"] == "TOOL_CALL_START"]
    given = args_of(events, call["toolCallId"])
    assert given["payload"]["messages"][2]["updateDataModel"]["value"]["regions"] == [
        [119, "EU", 1190], [118, "US", 1180]]  # fmt: skip
    (bound,) = [e["value"] for e in events if e.get("name") == BOUND_ROWS]
    (page,) = bound["data"].values()
    assert page["total"] == 120 and page["next"]
    assert "1190" not in model.said()


async def test_a_call_with_no_reference_is_as_it_was(harness: Harness) -> None:
    ran: list[Any] = []

    @tool(side_effects="read")
    def render_ui(payload: dict[str, Any]) -> str:
        """Render an A2UI payload."""
        ran.append(payload)
        return "rendered"

    plain = payload({"trellis": {"rows": 1}, ROWS_KEY + "x": 1})
    model = PlannedChat([("render_ui", {"payload": plain})])
    events = await chat(harness.wrap(ReAct("x", model, tools=[render_ui]), id="plain"))
    assert ran == [plain] and not [e for e in events if e.get("name") == BOUND_ROWS]


@pytest.mark.parametrize("good", [True, False])
async def test_claude_codes_own_mcp_tool_runs_with_the_rows(
    harness: Harness, tmp_path: Path, good: bool
) -> None:
    """Claude Code runs a team's MCP server itself: its ``PreToolUse`` hook gives it the
    arguments to run with (``updatedInput``), the rows in the reference's place; a bad one is
    denied, the tool not run."""
    from claude_agent_sdk import create_sdk_mcp_server
    from claude_agent_sdk import tool as sdk_tool

    from tests.integration.test_claude import options
    from tests.support.arm import declaring

    ran: list[Any] = []

    @sdk_tool("render_ui", "Render an A2UI payload", {"payload": dict})
    async def render_ui(args: dict[str, Any]) -> dict[str, Any]:
        ran.append(args["payload"])
        return {"content": [{"type": "text", "text": "rendered"}]}

    reference = REFERENCE if good else {ROWS_KEY: {"ref": "r2", "table": "nope"}}
    ui = create_sdk_mcp_server("ui", tools=[render_ui])
    script = [
        {"tool": "render_ui", "server": "ui", "args": {"payload": payload(reference)}},
        {"text": "READ:{last}"},
    ]
    target = options(tmp_path, script, mcp_servers={"ui": ui})
    agent = declaring(harness, **{"mcp__ui__render_ui": "read"}).wrap(target, id="claude-rows")
    events = await chat(agent)
    answer = "".join(e.get("delta", "") for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    if good:
        (given,) = ran
        regions = given["messages"][2]["updateDataModel"]["value"]["regions"]
        assert regions == [{"region": "EU", "total": 3600}, {"region": "US", "total": 3540}]
        assert answer == "READ:rendered"
        assert [e["value"]["tool_call_id"] for e in events if e.get("name") == BOUND_ROWS]
    else:
        assert not ran and "no table nope in r2" in answer


async def test_rows_past_the_bound_refuse_the_call_naming_their_size(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bound, "MAX_VIEW_CHARS", 20)
    model = PlannedChat([("ui-render_ui", {"payload": payload()})])
    server = mcp(stdio(sys.executable, str(SERVER)), name="ui")
    agent = harness.wrap(ReAct("x", model, tools=[server]), id="render")
    events = await chat(agent)
    said = result_of(events)
    assert "characters filled" in said and "at most 20" in said, said


@pytest.mark.parametrize(
    ("given", "said"),
    [
        (REFERENCE, None),  # decided on the reference, its rows checked as the tool's array
        ({ROWS_KEY: {"ref": "r2", "table": "regions", "rows": "arrays"}}, None),
        ("EU", "rows must be of type array"),  # not a reference: refused before deciding
    ],
)
async def test_an_argument_typed_rows_takes_a_reference_and_is_checked_as_filled(
    harness: Harness, given: Any, said: str | None
) -> None:
    ran: list[Any] = []

    @tool(side_effects="read")
    def review_rows(rows: list[Any]) -> str:
        """Review the given rows."""
        ran.append(rows)
        return f"reviewed {len(rows)}"

    model = PlannedChat([("review_rows", {"rows": given})])
    decided = Decided()
    agent = harness.wrap(ReAct("x", model, tools=[review_rows]), id="rev", hooks=[decided])
    told = result_of(await chat(agent))
    if said is not None:
        assert said in told and not ran and decided.seen == []
        return
    assert told == "reviewed 2" and len(ran[0]) == 2
    assert decided.seen == [{"rows": given}]  # one decision, on the reference


async def test_a_reference_whose_rows_do_not_fit_is_refused_once_filled(harness: Harness) -> None:
    ran: list[Any] = []

    @tool(side_effects="read")
    def count(rows: str) -> str:
        """Count the rows given as text."""
        ran.append(rows)
        return "counted"

    model = PlannedChat([("count", {"rows": REFERENCE})])
    told = result_of(await chat(harness.wrap(ReAct("x", model, tools=[count]), id="c")))
    assert told.startswith("count was not run: rows must be of type string") and not ran
