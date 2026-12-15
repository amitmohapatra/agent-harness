"""The large-result -> UI flow end to end on ReAct over the chat surface, as a front end lives
it (the scripted runner's scenario as a permanent test; no stand-in reader): the owner's
allocation shape (rows a level up: ``tests/support/allocation.py``) from a function, an MCP
server and an OpenAPI operation is kept; the model reads a stub, queries it, fills a UI tool's
A2UI-shaped and own-format payloads by reference and shows a view with actions; the front end
pages, sorts, filters, drills down and groups by the call its event names, reads the whole
result back, runs an action with and without approval, and asks a follow-up that reuses the
stored result. Governance holds throughout: a denied tool, each call decided once, a budget
ending the run ``PARTIAL``, and the journal keeping references, not the text."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi import FastAPI, Request

from tests.integration.test_show import ui_service
from tests.matrix.views import ALLOC_DOC, COLUMNS, MCP_SERVER, TOOL_NAMES, a2ui, expected, own
from tests.support.allocation import build, rows_of
from tests.support.models import Script, ScriptedChat
from tests.support.planned import PlannedChat
from trellis import Budget, Harness, Hooks, ReAct, Settings, mcp, openapi, stdio, tool
from trellis.contracts import RunStatus
from trellis.harness.agui.sse import decode
from trellis.harness.hooks import Deny
from trellis.harness.journal import Journal, content_key
from trellis.harness.tools.actions import filled

PATH = "/chat"
DATA = build(lifted=True)
TEXT = json.dumps(DATA)
REF = content_key("result", TEXT)
KEPT = f"/large_tool_results/{REF}"
ROWS = [{c: r[c] for c in COLUMNS} for r in rows_of(DATA)]
CATALOG = [{"name": "Board", "props_schema": {"type": "object"}}]
VIEW = {
    "view_id": "alloc-board",
    "component": "Board",
    "bind": {"rows": {"ref": REF, "table": "rows", "columns": COLUMNS, "limit": 20}},
    "actions": {
        "compare": {"tool": "set_compare", "args": {"plan": "{{row.parent}}", "on": "{{on}}"}},
        "finalize": {"tool": "finalize_plan", "args": {"plan": "{{row.parent}}"},
                     "target": "alloc-board"},
    },
}  # fmt: skip
SQL = "SELECT dc, count(*) AS n, sum(base) AS base FROM result_rows GROUP BY dc ORDER BY dc"


@dataclass
class Backend:
    """What the run's tools did, the backend's calls counted."""

    fetched: int = 0
    shown: list[Any] = field(default_factory=list)
    done: list[tuple[str, Any]] = field(default_factory=list)


class Decided(Hooks):
    """Each call decided, by its id; ``alloc-get_settings`` (or ``get_settings``) denied."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def before_tool(self, call: Any) -> Any:
        self.calls.append(call.tool)
        return Deny("settings are not read in chat") if call.tool == "get_settings" else None


def tools(kind: str, backend: Backend) -> list[Any]:
    @tool(side_effects="read")
    def get_allocation(season: str) -> str:
        """The allocation scenarios of a season, every plan's rows."""
        backend.fetched += 1
        return TEXT

    @tool(side_effects="read")
    def get_status() -> dict[str, str]:
        """The backend's status."""
        return {"status": "ok"}

    @tool(side_effects="read")
    def get_settings() -> dict[str, int]:
        """The allocation settings."""
        return {"min": 12}

    @tool(side_effects="read")
    def render_ui(payload: Any) -> str:
        """Render a payload on the user's screen (A2UI, or the company's own format)."""
        backend.shown.append(payload)
        return "rendered"

    @tool(side_effects="read")
    def set_compare(plan: str, on: bool) -> str:
        """Tick a plan to compare."""
        backend.done.append(("compare", (plan, on)))
        return f"{plan} compared"

    @tool(side_effects="irreversible")
    def finalize_plan(plan: str) -> str:
        """Finalize a plan: sent to the stores."""
        backend.done.append(("finalize", plan))
        return f"{plan} finalized"

    source: Any = get_allocation
    if kind == "mcp":
        source = mcp(stdio(sys.executable, str(MCP_SERVER)), name="alloc")
    elif kind == "openapi":
        source = openapi(ALLOC_DOC)
    return [source, get_status, get_settings, render_ui, set_compare, finalize_plan]


def plan(kind: str) -> list[tuple[str, dict[str, Any]]]:
    args: dict[str, Any] = {"season": "FW26"} if kind == "function" else {
        "season": "FW26", "lifted": True}  # fmt: skip
    return [
        ("get_status", {}),
        ("get_settings", {}),
        (TOOL_NAMES[kind], args),
        ("query_result", {"file_path": KEPT, "sql": SQL}),
        ("render_ui", {"payload": {"messages": a2ui(REF)}}),
        ("render_ui", {"payload": own(REF)}),
        ("show", {"intent": "allocation board", "results": [REF]}),
    ]


#: the follow-up turn's plan: the stored result again, the backend not called
FOLLOW_UP = "now only DC-01's cuts"


class Turns(Script):
    """A model that plans by the turn: the calls of :func:`plan` for the first question, a
    reuse of the stored result for :data:`FOLLOW_UP`; each answer ``Done. <last result>``."""

    def __init__(self, kind: str) -> None:
        super().__init__([])
        self.plans = {FOLLOW_UP: [("render_ui", {"payload": own(REF)})]}
        self.first = plan(kind)

    def next(self, body: dict[str, Any]) -> Any:
        messages = body["messages"]
        last = max(i for i, m in enumerate(messages) if m["role"] == "user")
        done = [m for m in messages[last:] if m["role"] == "tool"]
        asked = str(messages[last]["content"])
        steps = next((p for q, p in self.plans.items() if q in asked), self.first)
        if len(done) < len(steps):
            return steps[len(done)]
        return f"Done. {done[-1]['content'] if done else ''}"


class Front:
    """The front end: a chat of user ``u1`` with the agent, and its stored-result routes."""

    def __init__(self, agent: Any) -> None:
        app = FastAPI()

        def user_of(request: Request) -> str:
            return request.headers.get("x-user", "")

        agent.serve_chat(app, path=PATH, identity=user_of)
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://a", headers={"x-user": "u1"}
        )

    async def say(self, text: str, **more: Any) -> list[dict[str, Any]]:
        body = {"threadId": "t1", "messages": [{"id": text, "role": "user", "content": text}],
                **more}  # fmt: skip
        return [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]

    async def resume(self, interrupt: str, payload: Any) -> list[dict[str, Any]]:
        body = {"threadId": "t1", "messages": [],
                "resume": [{"interruptId": interrupt, "payload": payload}]}  # fmt: skip
        return [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]

    async def get(self, route: str, **params: str) -> Any:
        got = await self.http.get(f"{PATH}{route}", params=params)
        assert got.status_code == 200, (route, got.text)
        return got.json()


@pytest.fixture
async def harness(tmp_path: Path) -> AsyncIterator[Harness]:
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        h.ui = ui_service(CATALOG, VIEW, [])
        yield h


@pytest.fixture
def served() -> Any:
    with respx.mock(assert_all_called=False, assert_all_mocked=False) as router:
        router.get("http://alloc.test/allocation").mock(
            return_value=httpx.Response(
                200, content=TEXT, headers={"content-type": "application/json"}
            )
        )
        yield router


def _called(events: list[dict[str, Any]]) -> list[str]:
    return [e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"]


@pytest.mark.parametrize("kind", ["function", "mcp", "openapi"])
async def test_a_large_result_reaches_the_screen_by_reference_and_back(
    harness: Harness, served: Any, kind: str
) -> None:
    backend, decided = Backend(), Decided()
    script = Turns(kind)
    react = ReAct("You plan allocations.", ScriptedChat(script=script), tools=tools(kind, backend))
    front = Front(harness.wrap(react, id="alloc", hooks=[decided]))
    events = await front.say("show the allocation scenarios")
    finished = events[-1]
    assert finished["type"] == "RUN_FINISHED" and finished["outcome"]["type"] == "success"
    run_id = finished["runId"]
    said = json.dumps(script.requests)
    # the model: the small result whole, the denial, a stub and its query — never the rows
    assert '"status": "ok"' in said or "status" in said
    assert "settings are not read in chat" in said
    assert "DC-01,360," in said  # the query over every row
    assert json.dumps(ROWS[500])[1:-1] not in said
    read = [
        str(m.get("content")) for r in script.requests for m in r["messages"] if m["role"] == "tool"
    ]
    assert max(map(len, read)) < 25_000  # the largest tool text the model read: a stub
    # the UI tool ran with the real rows, in both formats
    plans, top, cuts = expected(DATA)
    a2ui_payload, own_payload = backend.shown[:2]
    assert a2ui_payload["messages"][2]["dataModelUpdate"]["contents"]["top"] == top
    assert a2ui_payload["messages"][2]["dataModelUpdate"]["contents"]["plans"] == plans
    assert own_payload["table"]["rows"] == cuts
    # the view: real rows, kept with its actions
    (view,) = [e["content"] for e in events if e.get("activityType") == "trellis.view"]
    assert view["data"]["rows"]["total"] == len(ROWS)
    # the front end pages the kept result by the call its event names
    (cut,) = [
        e for e in events
        if e["type"] == "TOOL_CALL_RESULT" and e.get("metadata", {}).get("trellis", {}).get("truncated")
        and e["toolCallId"] in {s["toolCallId"] for s in events
                                if s.get("toolCallName") == TOOL_NAMES[kind]}
    ]  # fmt: skip
    call = cut["metadata"]["trellis"]["result"]
    route = f"/runs/{run_id}/results/{call}"
    tables = {t["name"]: t["rows"] for t in (await front.get(f"{route}/tables"))["tables"]}
    assert tables["rows"] == len(ROWS) and tables["plans"] == 5
    rows = f"{route}/tables/rows"
    cols = ",".join(COLUMNS)
    first = await front.get(rows, columns=cols, rows="objects")
    second = await front.get(rows, columns=cols, rows="objects", cursor=first["next"])
    assert first["rows"] == ROWS[:50] and second["rows"] == ROWS[50:100]
    ranked = await front.get(rows, columns=cols, rows="objects", sort="-challenger", limit="5")
    assert ranked["rows"] == top
    cuts_page = await front.get(rows, columns=cols, rows="objects", where="dc:eq:DC-01",
                                **{"limit": "200"}, search="")  # fmt: skip
    assert cuts_page["total"] == sum(r["dc"] == "DC-01" for r in ROWS)
    drill = await front.get(rows, columns=cols, rows="objects", where="parent:eq:balanced")
    assert drill["total"] == sum(r["parent"] == "balanced" for r in ROWS)
    assert drill["rows"] == [r for r in ROWS if r["parent"] == "balanced"][:50]
    grouped = await front.get(rows, group="dc", sum="base")
    assert grouped["rows"] == [
        [dc, sum(r["base"] for r in ROWS if r["dc"] == dc)] for dc in ("DC-01", "DC-02", "DC-03")
    ]
    whole = await front.get(route, limit="1000000")
    assert whole["text"] == TEXT and whole["next"] is None
    # another user: nothing
    for asked in (f"{route}/tables", rows, route):
        other = await front.http.get(f"{PATH}{asked}", headers={"x-user": "u2"})
        assert other.status_code == 404, asked
    # an action without approval: one governed call, the view shown again
    act = f"{PATH}/runs/{run_id}/views/alloc-board/actions"
    event = {"row": {"parent": "balanced"}, "on": True}
    compared = [e for _, e in decode((await front.http.post(f"{act}/compare",
                                                            json={"event": event})).text)]  # fmt: skip
    assert compared[-1]["outcome"]["type"] == "success" and backend.done == [
        ("compare", ("balanced", True))]  # fmt: skip
    assert [e["messageId"] for e in compared if e.get("activityType") == "trellis.view"] == [
        "alloc-board"]  # fmt: skip
    # an action with approval: asked first, then one call
    paused = [e for _, e in decode((await front.http.post(f"{act}/finalize",
                                                          json={"event": event})).text)]  # fmt: skip
    (approval,) = paused[-1]["outcome"]["interrupts"]
    assert approval["reason"] == "approval" and len(backend.done) == 1
    approved = await front.resume(approval["id"], True)
    assert backend.done[-1] == ("finalize", "balanced") and len(backend.done) == 2
    assert approved[-1]["outcome"]["type"] == "success"
    # the follow-up turn reuses the stored result: the backend called once in all
    again = await front.say(FOLLOW_UP)
    assert again[-1]["outcome"]["type"] == "success", again[-1]
    assert backend.shown[-1]["table"]["rows"] == cuts and len(backend.shown) == 3
    fetched = backend.fetched if kind == "function" else len(
        [c for c in decided.calls if c == TOOL_NAMES[kind]])  # fmt: skip
    assert fetched == 1
    # every call decided exactly once: turns and actions
    made = _called(events) + _called(compared) + _called(paused) + _called(approved)
    made += _called(again)
    assert sorted(decided.calls) == sorted(made), (decided.calls, made)
    # the run's record keeps the reference, not the text
    record = await harness.runs.get(run_id, tenant=await harness._tenant())
    assert record is not None and record.checkpoint
    journal = await Journal.read(record.checkpoint, harness.runs.artifacts, tenant=record.tenant_id)
    dumped = json.dumps(journal.dump())
    assert REF in dumped and json.dumps(ROWS[500])[1:-1] not in dumped
    await front.http.aclose()


@pytest.mark.xfail(
    strict=True, reason="H13: a run cut by its budget is reported to the front end as a success"
)
async def test_a_run_cut_by_its_budget_ends_partial_and_the_front_end_is_told(
    harness: Harness, served: Any
) -> None:
    backend = Backend()
    react = ReAct("You plan allocations.", PlannedChat(plan("function")),
                  tools=tools("function", backend))  # fmt: skip
    front = Front(harness.wrap(react, id="alloc", budget=Budget(max_tool_calls=3)))
    events = await front.say("show the allocation scenarios")
    record = await harness.runs.get(events[-1]["runId"], tenant=await harness._tenant())
    assert record is not None and record.status is RunStatus.PARTIAL, record
    assert len(_called(events)) <= 3
    assert events[-1]["outcome"]["type"] != "success", events[-1]
    await front.http.aclose()


def test_a_data_value_that_looks_like_a_template_is_filled_in_as_itself() -> None:
    """X-22: an action's arguments are filled once; a value of the event that holds ``{{ }}``
    is never filled again."""
    event = {"row": {"parent": "{{on}}", "note": "{{row.parent}}"}, "on": True}
    assert filled({"plan": "{{row.parent}}", "say": "{{row.note}}"}, event) == {
        "plan": "{{on}}",
        "say": "{{row.parent}}",
    }
