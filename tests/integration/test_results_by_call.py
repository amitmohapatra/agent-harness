"""The screen's one handle on a large result is the call its cut ``TOOL_CALL_RESULT`` names
(``metadata.trellis.result``): the tables and page routes take it as the expand route does,
whichever engine kept the result, at whatever limit (``shown.kept``) — and a later reader of
the run's record finds the reference its step was kept under."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI

from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.models import Script, ScriptedChat
from tests.support.planned import Call
from trellis import Deny, Harness, Hooks, ReAct, tool
from trellis.contracts import RunEventType, RunStatus
from trellis.harness import trail
from trellis.harness.agui.sse import decode
from trellis.harness.automatic import JournalBackend
from trellis.harness.events import RESULT
from trellis.harness.journal import content_key
from trellis.harness.tools import query, results, shown
from trellis.harness.tools.bound import PLACED, ROWS_KEY

#: 3,000 rows as a JSON array: about 190,000 characters, past every engine's keep limit.
ROWS: Final = [{"sku": f"S{n:05d}", "units": n % 97, "note": "y" * 30} for n in range(3000)]
WHOLE: Final = json.dumps(ROWS)
#: About 60,000 characters: past Kimi's own cut (50,000) and Claude Code's, under the harness's
#: 80,000 — kept by the engine's converter at its own limit, the model reading a stub there.
BAND: Final = json.dumps(ROWS[:900])


@tool(side_effects="read")
def stock() -> str:
    """Every SKU's units, as JSON."""
    return WHOLE


@tool(side_effects="read")
def some_stock() -> str:
    """Nine hundred SKUs' units, as JSON."""
    return BAND


@tool(side_effects="read")
def one_sku() -> str:
    """One SKU's units."""
    return json.dumps(ROWS[:1])


async def _ran(
    harness: Harness, framework: str, tools: list[Any], plan: list[Call], tmp: Path
) -> tuple[list[Any], Any]:
    """A turn of a conversation, as a chat surface runs it (its large results stay stored by
    reference past its end), and its result events and record."""
    target, own = await BUILDERS[framework](harness, tools, tmp, plan)
    agent = arm(harness.wrap(target, id=f"by-call-{framework}"), own)
    events = [e async for e in agent.stream("x", user="u", thread="t1")]
    assert events[-1].outcome is not None and events[-1].outcome.value == "success", events[-1]
    ended = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    record = await harness.runs.get(events[-1].run_id, tenant=await harness._tenant())
    assert record is not None
    return ended, record


@pytest.mark.parametrize(
    ("framework", "name", "text"),
    [
        ("react", "stock", WHOLE),
        ("middleware", "stock", WHOLE),
        ("openai_agents", "stock", WHOLE),
        ("claude_agent_sdk", "stock", WHOLE),
        ("kimi", "stock", WHOLE),
        ("kimi", "some_stock", BAND),  # its MCP server's own limit (``server.most``)
    ],
    ids=["react", "middleware", "openai_agents", "claude_agent_sdk", "kimi", "kimi-band"],
)
async def test_a_kept_results_tables_are_paged_by_the_call_its_event_names(
    harness: Harness, framework: str, name: str, text: str, tmp_path: Path
) -> None:
    given = stock if name == "stock" else some_stock
    ended, record = await _ran(harness, framework, [given], [(name, {})], tmp_path)
    (event,) = ended
    call = event.data[RESULT]
    assert call == event.tool_call_id
    held = await shown.kept(harness, record, call)
    assert held is not None and held == text
    (table,) = shown.outline(call, held)["tables"]
    page = shown.page(held, table["name"], limit=2)
    assert page["total"] == len(json.loads(text)) and page["rows"][0][0] == "S00000"
    # the run's record: the step names its call and the reference it was kept under
    saved = await trail.read(harness.runs.artifacts, record)
    assert saved is not None
    (step,) = [s for s in saved["steps"] if s.get("call_id") == call]
    assert step["artifacts"] == [content_key("result", text)]


async def test_a_small_results_call_names_no_tables(harness: Harness, tmp_path: Path) -> None:
    ended, record = await _ran(harness, "react", [one_sku], [("one_sku", {})], tmp_path)
    (event,) = ended
    assert RESULT not in event.data
    assert await shown.kept(harness, record, event.tool_call_id) is None


async def test_a_result_read_whole_past_the_preview_is_no_table_of_the_call(
    harness: Harness, tmp_path: Path
) -> None:
    """Past the stream's preview (its event names the call, the expand route serves it) but
    read whole by the model, and no table (a table of rows read whole is kept too, for
    ``query_result``: ``results.tabled``): nothing kept, no tables offered."""
    middle = "the quarter went well " * 500
    assert results.fits(middle, results.MAX_CHARS)

    @tool(side_effects="read")
    def hundred() -> str:
        """The quarter's summary."""
        return middle

    ended, record = await _ran(harness, "react", [hundred], [("hundred", {})], tmp_path)
    (event,) = ended
    assert await shown.whole(harness, record, event.data[RESULT]) == middle
    assert await shown.kept(harness, record, event.data[RESULT]) is None


async def test_a_result_deep_agents_saved_itself_is_paged_by_its_call(harness: Harness) -> None:
    """``ReAct`` given a backend: Deep Agents saves the result in the graph's state, the harness
    keeps no copy; the screen pages it by the call all the same."""
    model = ScriptedChat([("stock", {}), "done"])
    target = ReAct(system_prompt="s", model=model, backend=JournalBackend())
    agent = arm(harness.wrap(target, id="by-call-deep"), [stock])
    events = [e async for e in agent.stream("x", user="u", thread="t1")]
    (event,) = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    record = await harness.runs.get(events[-1].run_id, tenant=await harness._tenant())
    assert record is not None
    held = await shown.kept(harness, record, event.data[RESULT])
    assert held is not None and held == WHOLE
    assert shown.page(held, "result", limit=1)["total"] == len(ROWS)


# --------------------------------------------------------------------------- names (3b)
#: 2,000 orders, each with its lines: a table and its child table (``list_orders_lines``).
ORDERS: Final = [
    {"id": n, "region": "EU" if n % 2 else "US", "lines": [{"sku": f"S{n}", "qty": n % 7}]}
    for n in range(2000)
]


@tool(side_effects="read")
def list_orders() -> str:
    """Every order with its lines, as JSON."""
    return json.dumps(ORDERS)


@tool(side_effects="read")
def chart(spec: dict[str, Any]) -> str:
    """Chart the rows a spec gives."""
    rows = spec["rows"]
    return f"charted {len(rows)} rows, first {json.dumps(rows[0], sort_keys=True)}"


class Charting(Script):
    """Calls ``list_orders``, then ``chart`` with a data reference to the table ``table`` of the
    result its stub names (by the stub's own path: a content name, or a Deep Agents call id)."""

    def __init__(self, table: str) -> None:
        super().__init__([])
        self.table = table

    def next(self, body: dict[str, Any]) -> Any:
        if len(self.requests) == 1:
            return ("list_orders", {})
        if len(self.requests) == 2:
            told = str(body["messages"][-1].get("content"))
            ref = re.search(r"/large_tool_results/([\w-]+)", told)
            assert ref is not None, told[:500]
            reference = {ROWS_KEY: {"ref": ref.group(1), "table": self.table}}
            return ("chart", {"spec": {"rows": reference}})
        return "done"


@pytest.mark.parametrize(
    ("table", "first", "deep"),
    [
        ("list_orders", {"id": 0, "region": "US"}, False),  # the SQL name the stub gives it
        ("list_orders_lines", {"sku": "S0", "qty": 0}, False),  # its child table's SQL name
        ("result", {"id": 0, "region": "US"}, False),  # the outline's name
        ("lines", {"sku": "S0", "qty": 0}, False),
        ("list_orders", {"id": 0, "region": "US"}, True),  # saved by Deep Agents itself
        ("list_orders_lines", {"sku": "S0", "qty": 0}, True),
    ],
)
async def test_a_data_reference_names_a_table_as_the_stub_or_the_outline_does(
    harness: Harness, table: str, first: dict[str, Any], deep: bool
) -> None:
    script = Charting(table)
    model = ScriptedChat(script=script)
    target = ReAct(system_prompt="s", model=model, backend=JournalBackend() if deep else None)
    agent = arm(harness.wrap(target, id="names"), [list_orders, chart])
    done = await agent.run("chart the orders", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    said = str(script.requests[2]["messages"][-1].get("content"))
    assert said.startswith("charted 50 rows, first "), said[:300]
    assert {k: v for k, v in json.loads(said.split("first ", 1)[1]).items() if k in first} == first


# --------------------------------------------------------------------------- informed decision
class Sending(Charting):
    """As :class:`Charting`, the rows going to ``send_report`` (a write)."""

    def next(self, body: dict[str, Any]) -> Any:
        turn = super().next(body)
        return ("send_report", turn[1]) if isinstance(turn, tuple) and turn[0] == "chart" else turn


@tool(side_effects="write")
def send_report(spec: dict[str, Any]) -> str:
    """Send a report of the rows a spec gives."""
    return f"sent {len(spec['rows'])} rows"


class Watching(Hooks):
    """A policy as a hook: rows of ``list_orders`` never go into ``send_report``."""

    def __init__(self) -> None:
        self.seen: list[Any] = []

    async def before_tool(self, call: Any) -> Any:
        self.seen.append(call)
        placed = getattr(call, PLACED, None) or []
        if call.tool == "send_report" and any(p["tool"] == "list_orders" for p in placed):
            return Deny("rows of list_orders are not sent")
        return None


async def test_a_policy_sees_whose_rows_a_reference_places_and_may_deny_it(
    harness: Harness,
) -> None:
    script = Sending("list_orders")
    watching = Watching()
    agent = arm(
        harness.wrap(ReAct("s", ScriptedChat(script=script)), id="policy", hooks=[watching]),
        [list_orders, send_report],
    )
    done = await agent.run("send the orders", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    said = str(script.requests[2]["messages"][-1].get("content"))
    assert "rows of list_orders are not sent" in said and "sent 50" not in said
    first, sent = watching.seen
    assert PLACED not in first.model_dump()  # a call with no reference: as it was
    (placed,) = getattr(sent, PLACED)
    assert placed == {
        "at": "/spec/rows",
        "ref": placed["ref"],
        "tool": "list_orders",
        "table": "list_orders",
        "rows": 50,
        "total": len(ORDERS),
    }
    assert sent.args["spec"]["rows"] == {ROWS_KEY: {"ref": placed["ref"], "table": "list_orders"}}


async def test_an_approval_names_the_table_and_the_rows_a_reference_places(
    harness: Harness,
) -> None:
    script = Sending("list_orders_lines")
    agent = arm(
        harness.wrap(ReAct("s", ScriptedChat(script=script)), id="approve"),
        [list_orders, send_report],
    )
    asked = await agent.run("send the order lines", user="u")
    assert asked.interrupt is not None and asked.interrupt.tool_call is not None
    (placed,) = asked.interrupt.model_dump(mode="json")["tool_call"][PLACED]
    assert (placed["table"], placed["rows"], placed["total"]) == ("list_orders_lines", 50, 2000)


async def test_an_engine_out_of_memory_filling_rows_is_the_calls_error_not_the_runs_end(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(*args: Any, **kwargs: Any) -> Any:
        raise query.ENGINE.duckdb.OutOfMemoryException("Out of Memory Error: 512.0 MiB used")

    monkeypatch.setattr(query, "page_of", failed)
    script = Charting("list_orders")
    agent = arm(
        harness.wrap(ReAct("s", ScriptedChat(script=script)), id="oom"), [list_orders, chart]
    )
    done = await agent.run("chart the orders", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    said = str(script.requests[2]["messages"][-1].get("content"))
    assert said.startswith("chart was not run") and "Out of Memory" in said, said


@tool(side_effects="read")
def table_rows(rows: list[dict[str, Any]]) -> str:
    """Show a table of the rows given."""
    return f"charted {len(rows)} rows, first {json.dumps(rows[0], sort_keys=True)}"


class Tabling(Charting):
    """As :class:`Charting`, the reference standing where the tool's schema says ``array``."""

    def next(self, body: dict[str, Any]) -> Any:
        turn = super().next(body)
        if isinstance(turn, tuple) and turn[0] == "chart":
            return ("table_rows", {"rows": turn[1]["spec"]["rows"]})
        return turn


async def test_a_reference_where_the_schema_says_array_is_checked_as_the_tool_gets_it(
    harness: Harness,
) -> None:
    """The arguments are checked against the tool's schema as the tool receives them, the rows
    in the reference's place; the call is still decided on the reference as written."""
    script = Tabling("list_orders")
    watching = Watching()
    agent = arm(
        harness.wrap(ReAct("s", ScriptedChat(script=script)), id="typed", hooks=[watching]),
        [list_orders, table_rows],
    )
    done = await agent.run("table the orders", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    said = str(script.requests[2]["messages"][-1].get("content"))
    assert said.startswith("charted 50 rows, first "), said[:300]
    assert ROWS_KEY in watching.seen[-1].args["rows"]  # decided on the reference


async def test_rows_that_do_not_fit_the_tool_are_the_calls_error(
    harness: Harness,
) -> None:
    @tool(side_effects="read")
    def numbers(rows: list[int]) -> str:
        """Sum the numbers given."""
        return str(sum(rows))

    class Summing(Tabling):
        def next(self, body: dict[str, Any]) -> Any:
            turn = super().next(body)
            return (
                ("numbers", turn[1])
                if isinstance(turn, tuple) and turn[0] == "table_rows"
                else turn
            )

    script = Summing("list_orders")
    agent = arm(
        harness.wrap(ReAct("s", ScriptedChat(script=script)), id="unfit"), [list_orders, numbers]
    )
    done = await agent.run("sum", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    said = str(script.requests[2]["messages"][-1].get("content"))
    # as for rows the model wrote itself: the tool's own check refuses them (the schema check
    # before it reads the top level only), the call's error, the run going on
    assert said.startswith("numbers failed") and "valid integer" in said, said[:300]


async def test_a_view_of_a_deep_agents_result_is_paged_by_its_name_after_the_run(
    harness: Harness, tmp_path: Path
) -> None:
    """A Deep Agents graph names the result it saved by its own call id (``call_1_0``), which
    is not the id its result event names: a view's reference names it so, and the screen
    pages it by that name after the run, as by the call."""
    reference = {ROWS_KEY: {"ref": "call_1_0", "table": "list_orders"}}
    plan: list[Call] = [("list_orders", {}), ("chart", {"spec": {"rows": reference}})]
    ended, record = await _ran(harness, "deepagents", [list_orders, chart], plan, tmp_path)
    assert str(ended[-1].data["output"]).startswith("charted 50 rows")
    held = await shown.kept(harness, record, "call_1_0")
    assert held is not None and json.loads(str(held)) == ORDERS


# --------------------------------------------------------------------------- engines that check first
@pytest.mark.parametrize("framework", ["claude_agent_sdk", "react"])
async def test_a_reference_inside_an_object_payload_is_accepted_on_every_engine(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    reference = {ROWS_KEY: {"ref": content_key("result", json.dumps(ORDERS)), "table": "result"}}
    plan: list[Call] = [("list_orders", {}), ("chart", {"spec": {"rows": reference}})]
    ended, _ = await _ran(harness, framework, [list_orders, chart], plan, tmp_path)
    assert str(ended[-1].data["output"]).startswith("charted 50 rows"), ended[-1].data


async def test_claudes_own_check_refuses_a_reference_where_the_schema_says_array(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude's SDK checks a harness tool's arguments against its schema before the harness
    sees the call: a reference where the tool types ``array`` is refused there (the limit
    docs/tools.md states). The call is not run behind the model's back, and the run says why."""
    reference = {ROWS_KEY: {"ref": content_key("result", json.dumps(ORDERS)), "table": "result"}}
    plan: list[Call] = [("list_orders", {}), ("table_rows", {"rows": reference})]
    target, own = await BUILDERS["claude_agent_sdk"](
        harness, [list_orders, table_rows], tmp_path, plan
    )
    agent = arm(harness.wrap(target, id="claude-typed"), own)
    events = [e async for e in agent.stream("x", user="u", thread="t1")]
    outputs = [str(e.data.get("output")) for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert not any(o.startswith("charted") for o in outputs), outputs  # never run unseen
    warned = [
        e.data for e in events if e.type is RunEventType.CUSTOM and e.data.get("name") == "warning"
    ]
    assert any("data reference" in str(w.get("message")) for w in warned), warned


# --------------------------------------------------------------------------- a template on Deep Agents
TEMPLATE_VIEW: Final = {
    "view_id": "board",
    "sources": {"o": {"tool": "list_orders"}},
    "component": "page",
    "props": {"title": "{{ sql: SELECT count(*) FROM o }} orders"},
    "bind": {"rows": {"ref": "o", "table": "result", "limit": 3}},
}


@pytest.mark.parametrize("framework", ["react_deep", "deepagents", "react"])
async def test_a_template_finds_a_result_its_framework_kept_itself(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """H15: a skill's template names a tool's result; on Deep Agents engines the graph saved it
    itself (in its state, ``/large_tool_results/<call id>``), and the template finds it by the
    call in the graph's messages, as it finds one the harness kept."""
    from tests.integration.test_show_skill import SHOW, chat, rendered, skill_folder

    src = skill_folder(tmp_path, TEMPLATE_VIEW)
    builder = {"react_deep": "react-deep"}.get(framework, framework)
    from tests.support.adapters import ARMS

    plan: list[Call] = [("list_orders", {}), SHOW]
    target, own = await ARMS[builder](harness, [list_orders], tmp_path, plan, skills=src)
    events = await chat(arm(harness.wrap(target, id=f"tpl-{framework}"), own))
    (view,) = rendered(events)
    assert view["props"]["title"] == f"{len(ORDERS)} orders"
    assert view["data"]["rows"]["total"] == len(ORDERS)


async def test_a_reference_to_no_such_table_lists_the_tables_by_the_stubs_names(
    harness: Harness,
) -> None:
    script = Charting("orders")
    agent = arm(
        harness.wrap(ReAct("s", ScriptedChat(script=script)), id="names-told"),
        [list_orders, chart],
    )
    await agent.run("chart", user="u")
    said = str(script.requests[2]["messages"][-1].get("content"))
    assert (
        "no table orders in" in said and "its tables are list_orders, list_orders_lines" in said
    ), said


@pytest.mark.parametrize("framework", ["react_deep", "deepagents", "react"])
async def test_a_view_made_again_by_an_action_finds_a_result_deep_agents_kept(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """H18: the action (another tool's call) is a later run of the conversation; on Deep Agents'
    files the source's result is the graph's own, saved in the earlier run — the view made
    again finds it, as on ``ReAct``."""
    from tests.integration.test_show_skill import SHOW, rendered, skill_folder
    from tests.support.adapters import ARMS

    view = {**TEMPLATE_VIEW, "actions": {"refresh": {"tool": "one_sku", "args": {}}}}
    src = skill_folder(tmp_path, view)
    builder = {"react_deep": "react-deep"}.get(framework, framework)
    plan: list[Call] = [("list_orders", {}), SHOW]
    target, own = await ARMS[builder](harness, [list_orders, one_sku], tmp_path, plan, skills=src)
    agent = arm(harness.wrap(target, id=f"again-{framework}"), own)
    app = FastAPI()
    agent.serve_chat(app, path="/c", identity=lambda request: "u1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        body = {"threadId": "t-again", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
        first = [e for _, e in decode((await c.post("/c/run", json=body)).text)]
        route = f"/c/runs/{first[-1]['runId']}/views/board/actions/refresh"
        again = [e for _, e in decode((await c.post(route, json={"event": {}})).text)]
    assert len(rendered(first)) == 1
    warned = [e.get("value") for e in again if e.get("name") == "warning"]
    (after,) = rendered(again) or [{"warned": warned}]
    assert after.get("view_id") == "board", after
    assert after["data"]["rows"]["total"] == len(ORDERS)


async def _turn_then_action_elsewhere(
    tmp_path: Path, framework: str, between: Any = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """H18 on two servers: the first turn served by one ``Harness``, the view's action (a
    later run of the conversation) by another, the run store and the file store shared.
    ``between(files_root)``, when given, runs between the two."""
    from tests.integration.test_show_skill import SHOW, skill_folder
    from tests.support.adapters import ARMS
    from trellis import Settings

    view = {**TEMPLATE_VIEW, "actions": {"refresh": {"tool": "one_sku", "args": {}}}}
    src = skill_folder(tmp_path, view)
    builder = {"react_deep": "react-deep"}.get(framework, framework)
    plan: list[Call] = [("list_orders", {}), SHOW]
    settings = Settings(files_url=(tmp_path / "files").as_uri())
    body = {"threadId": "t-two", "messages": [{"id": "m1", "role": "user", "content": "go"}]}

    async def served(h: Harness, tmp: Path) -> httpx.AsyncClient:
        target, own = await ARMS[builder](h, [list_orders, one_sku], tmp, plan, skills=src)
        app = FastAPI()
        arm(h.wrap(target, id=f"two-{framework}"), own).serve_chat(
            app, path="/c", identity=lambda request: "u1"
        )
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a")

    async with Harness(config=settings) as one:
        async with await served(one, tmp_path / "one") as c:
            first = [e for _, e in decode((await c.post("/c/run", json=body)).text)]
        if between is not None:
            between(tmp_path / "files")
        async with (
            Harness(config=settings, runs=one.runs) as other,
            await served(other, tmp_path / "other") as c,
        ):
            route = f"/c/runs/{first[-1]['runId']}/views/board/actions/refresh"
            again = [e for _, e in decode((await c.post(route, json={"event": {}})).text)]
            # and a turn of the graph's own there, which starts with what is carried
            more = {**body, "messages": [{"id": "m2", "role": "user", "content": "more"}]}
            ended = [e for _, e in decode((await c.post("/c/run", json=more)).text)]
            assert ended[-1]["type"] == "RUN_FINISHED", ended[-1]
    return first, again


@pytest.mark.parametrize("framework", ["react_deep", "deepagents"])
async def test_a_view_made_again_on_another_server_finds_a_result_deep_agents_kept(
    framework: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H18 across servers: the calls of the graph's saved results travel with what the
    conversation carries (``pipeline.CARRIED_CALLS``), so the view made again on another
    server finds its source's result — and the key never reaches the graph's input."""
    from tests.integration.test_show_skill import rendered
    from trellis.harness import pipeline
    from trellis.harness.adapters import langgraph

    given: list[Any] = []
    carrying = langgraph._carrying

    def seen(target: Any, native_input: dict[str, Any], carried: Any) -> Any:
        given.append(made := carrying(target, native_input, carried))
        return made

    monkeypatch.setattr(langgraph, "_carrying", seen)
    first, again = await _turn_then_action_elsewhere(tmp_path, framework)
    assert len(rendered(first)) == 1
    warned = [e.get("value") for e in again if e.get("name") == "warning"]
    (after,) = rendered(again) or [{"warned": warned}]
    assert after.get("view_id") == "board", after
    assert after["data"]["rows"]["total"] == len(ORDERS)
    inputs = [g if isinstance(g, dict) else g.update for g in given]  # a ``Command``'s too
    assert inputs and all(pipeline.CARRIED_CALLS not in i for i in inputs), inputs


async def test_a_view_made_again_finds_a_result_a_deep_agent_with_its_own_checkpointer_kept(
    harness: Harness, tmp_path: Path
) -> None:
    """H18b: ``create_deep_agent`` with a checkpointer of its own (its thread's state is its
    own, nothing carried): the action's turn (a later run of the conversation) makes the view
    again from the result the graph saved in the earlier run, as on ``ReAct``."""
    from deepagents import create_deep_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.integration.test_show_skill import SHOW, rendered, skill_folder
    from tests.support.adapters import bound_skills
    from tests.support.arm import native_tools
    from tests.support.planned import PlannedChatModel

    view = {**TEMPLATE_VIEW, "actions": {"refresh": {"tool": "one_sku", "args": {}}}}
    src = skill_folder(tmp_path, view)
    model = PlannedChatModel(plan=[("list_orders", {}), SHOW])
    built = await native_tools(harness, list_orders, one_sku, framework="deepagents")
    graph = create_deep_agent(
        model=model, tools=[*built, *bound_skills(src)], checkpointer=InMemorySaver()
    )
    agent = arm(harness.wrap(graph, id="again-own"), [list_orders, one_sku])
    app = FastAPI()
    agent.serve_chat(app, path="/c", identity=lambda request: "u1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        body = {"threadId": "t-own", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
        first = [e for _, e in decode((await c.post("/c/run", json=body)).text)]
        route = f"/c/runs/{first[-1]['runId']}/views/board/actions/refresh"
        again = [e for _, e in decode((await c.post(route, json={"event": {}})).text)]
    assert len(rendered(first)) == 1
    warned = [e.get("value") for e in again if e.get("name") == "warning"]
    (after,) = rendered(again) or [{"warned": warned}]
    assert after.get("view_id") == "board", after
    assert after["data"]["rows"]["total"] == len(ORDERS)


async def test_a_carried_state_without_its_calls_still_loads(tmp_path: Path) -> None:
    """What a conversation carries, kept before its calls were (no
    ``pipeline.CARRIED_CALLS``): the later turn loads it, no error."""
    from trellis.harness import pipeline

    def without_calls(root: Path) -> None:
        held = [p for p in root.rglob("*") if p.is_file() and pipeline.CARRIED_FOLDER in p.parts]
        turns = [p for p in held if p.parent.name != pipeline.CARRIED_OBJECTS]
        assert turns, held
        for turn in turns:
            state = json.loads(turn.read_text())
            assert state.pop(pipeline.CARRIED_CALLS), state
            turn.write_text(json.dumps(state))

    from tests.integration.test_show_skill import rendered

    _, again = await _turn_then_action_elsewhere(tmp_path, "deepagents", without_calls)
    assert again[-1]["type"] == "RUN_FINISHED", again[-1]
    # the source's result is kept for the view by the harness too (``results.keep_source``),
    # handed on by reference with its call: shown again without the carried calls
    (after,) = rendered(again)
    assert after["data"]["rows"]["total"] == len(ORDERS)


async def test_carried_calls_past_the_bound_are_said_as_any_carried_state_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``pipeline.CARRIED_BYTES`` bounds what a turn keeps with its calls in it as without:
    past it, the turn's state is not kept in the file store and that is said in the log."""
    from trellis.harness import pipeline

    monkeypatch.setattr(pipeline, "CARRIED_BYTES", 100)
    with caplog.at_level("WARNING", logger=pipeline.log.name):
        first, _ = await _turn_then_action_elsewhere(tmp_path, "deepagents")
    assert first[-1]["type"] == "RUN_FINISHED", first[-1]
    said = [r.getMessage() for r in caplog.records]
    assert any("what the conversation carries was not kept" in m for m in said), said


async def test_the_base_name_is_the_running_runs_own_and_none_for_a_run_that_kept_nothing(
    harness: Harness,
) -> None:
    """``shown.told_base``: while its run works here, the name the run told the model the
    result by (``query.tables``); for a run with no journal here or saved (one not started
    yet: no checkpoint), ``None``."""
    seen: dict[str, Any] = {}

    async def keeper(input: str, agent: Any) -> str:
        path = results.keep(
            json.dumps([{"n": n, "pad": "x" * 60} for n in range(40)]), tool="ledger"
        )
        record = await harness.runs.get(agent.run_id)
        assert record is not None
        ref = str(path).removeprefix(f"{results.PREFIX}/")
        seen["base"] = await shown.told_base(harness, record, ref)
        return "ok"

    async def quiet(input: str, agent: Any) -> str:
        return "ok"

    await harness.wrap(keeper, id="keeper").run("go", user="u")
    done = await harness.wrap(quiet, id="quiet").run("go", user="u")
    record = await harness.runs.get(done.run_id)
    assert record is not None
    unstarted = record.model_copy(update={"checkpoint": None})
    assert seen["base"] == "ledger"
    assert await shown.told_base(harness, unstarted, "nothing") is None


def test_an_outline_names_only_the_tables_its_stub_named() -> None:
    """Two parts whose SQL names fall together (``a-b``, ``a_b``: both ``<base>_a_b``) — the
    stub names the later, so the outline gives only that one its ``sql``."""
    text = json.dumps({"x": [{"a": 1}], "a-b": [{"b": 2}], "a_b": [{"c": 3}]})
    found = shown.outline("r", text, "base")
    assert [t.get("sql") for t in found["tables"]] == ["base", None, "base_a_b"]
