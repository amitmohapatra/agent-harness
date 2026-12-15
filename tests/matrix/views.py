"""The large-result -> UI flow as matrix features (``F26v*``): a nested result of the owner's
allocation shape (``tests/support/allocation.py``) from each tool kind — a function, an MCP
server, an OpenAPI operation — is kept; the scripted model never reads its rows, it calls a
UI tool of the company's with data references (``{"trellis/rows": {...}}``) where the rows
belong, in an A2UI-shaped payload and in a format of its own; the tool runs with the real
rows (a sort, a filter, a projection), each call decided once on its references.

The ref the model writes is the one the stub names: the result's content name
(``content_key``), known before the run since the backend's text is fixed."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, Final

import httpx
import respx

from tests.matrix.world import World
from tests.support.allocation import build, rows_of
from tests.support.planned import Call
from trellis import Hooks, mcp, openapi, stdio, tool
from trellis.harness.journal import content_key
from trellis.harness.tools.bound import ROWS_KEY

MCP_SERVER: Final = Path(__file__).parents[1] / "support" / "mcp_allocation_server.py"
#: what the drill-down table shows of a row (columns whose JSON types the reader keeps: H3)
COLUMNS: Final = ["parent", "store", "dc", "base", "challenger", "delta"]
#: the backend as an OpenAPI operation, at ``http://alloc.test``
ALLOC_DOC: Final = {
    "openapi": "3.1.0",
    "servers": [{"url": "http://alloc.test"}],
    "paths": {"/allocation": {"get": {
        "operationId": "get_allocation",
        "parameters": [{"name": "season", "in": "query", "schema": {"type": "string"}},
                       {"name": "lifted", "in": "query", "schema": {"type": "boolean"}}],
    }}},
}  # fmt: skip
#: the backend's tool, as each kind names it
TOOL_NAMES: Final = {"function": "get_allocation", "mcp": "alloc-get_allocation",
                     "openapi": "get_allocation"}  # fmt: skip


def reference(ref: str, table: str, **asked: Any) -> dict[str, Any]:
    return {ROWS_KEY: {"ref": ref, "table": table, **asked}}


def a2ui(ref: str) -> list[dict[str, Any]]:
    """An A2UI-shaped payload: KPI cards of the plans, the top five rows by the challenger."""
    return [
        {"beginRendering": {"surfaceId": "alloc", "root": "board"}},
        {"surfaceUpdate": {"surfaceId": "alloc", "components": [
            {"id": "board", "component": {"Column": {"children": ["cards", "top"]}}},
            {"id": "cards", "component": {"List": {"dataBinding": "/plans"}}},
            {"id": "top", "component": {"Table": {"dataBinding": "/top"}}},
        ]}},
        {"dataModelUpdate": {"surfaceId": "alloc", "contents": {
            "plans": reference(ref, "plans", columns=["key", "name", "risk"]),
            "top": reference(ref, "rows", columns=COLUMNS, sort=["-challenger"], limit=5),
        }}},
    ]  # fmt: skip


def own(ref: str) -> dict[str, Any]:
    """A format of the company's own: a filtered drill-down of one DC's cuts."""
    where = [["dc", "eq", "DC-01"], ["delta", "lt", "0"]]
    return {"layout": "drill", "title": "DC-01 cuts",
            "table": {"rows": reference(ref, "rows", columns=COLUMNS, where=where, limit=3)}}  # fmt: skip


def expected(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Any], list[Any]]:
    """What the UI tool must be given, computed straight from the data: the plans, the top
    five by the challenger (ties in the table's order), DC-01's first three cuts."""
    plans = [
        {"key": pid, "name": p["name"], "risk": p["risk"]}
        for pid, p in data["data"]["iris"]["plans"].items()
    ]
    rows = [{c: r[c] for c in COLUMNS} for r in rows_of(data)]
    top = sorted(rows, key=lambda r: -r["challenger"])[:5]
    cuts = [r for r in rows if r["dc"] == "DC-01" and r["delta"] < 0][:3]
    return plans, top, cuts


class Decided(Hooks):
    """Every call the run decides, as its ``before_tool`` hooks see it: once a call."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, Any]] = []

    async def before_tool(self, call: Any) -> None:
        self.seen.append((call.tool, json.loads(json.dumps(call.args))))


Scenario = Callable[[World], Coroutine[Any, Any, None]]


def flow(kind: str, *, lifted: bool = True) -> Scenario:
    """The flow with the backend as ``kind`` (``function``, ``mcp``, ``openapi``), on the
    owner's shape (``lifted=False``) or the rows a level up."""

    async def scenario(w: World) -> None:
        data = build(lifted=lifted)
        text = json.dumps(data)
        ref = content_key("result", text)
        shown: list[dict[str, Any]] = []

        @tool(side_effects="read")
        def get_allocation(season: str) -> str:
            """The allocation scenarios of a season, every plan's rows."""
            return text

        @tool(side_effects="read")
        def render_ui(payload: Any) -> str:
            """Render a payload on the user's screen (A2UI, or the company's own format)."""
            shown.append(payload)
            return "rendered"

        backend: Any = {"function": get_allocation, "mcp": None, "openapi": None}[kind]
        if kind == "mcp":
            backend = mcp(stdio(sys.executable, str(MCP_SERVER)), name="alloc")
        elif kind == "openapi":
            backend = openapi(ALLOC_DOC)
        args: dict[str, Any] = {"season": "FW26"} if kind == "function" else {
            "season": "FW26", "lifted": lifted}  # fmt: skip
        plan: list[Call] = [
            (TOOL_NAMES[kind], args),
            ("render_ui", {"payload": {"messages": a2ui(ref)}}),
            ("render_ui", {"payload": own(ref)}),
        ]
        decided = Decided()
        with respx.mock(assert_all_called=False, assert_all_mocked=False) as router:
            router.get("http://alloc.test/allocation").mock(
                return_value=httpx.Response(
                    200, content=text, headers={"content-type": "application/json"}
                )
            )
            o = (await w.go([backend, render_ui], plan, hooks=[decided])).succeeded()
        plans, top, cuts = expected(data)
        assert len(shown) == 2, (len(shown), o.answer)
        contents = shown[0]["messages"][2]["dataModelUpdate"]["contents"]
        assert contents["plans"] == plans and contents["top"] == top, contents
        assert shown[1]["table"]["rows"] == cuts and shown[1]["title"] == "DC-01 cuts"
        # each call decided once, the UI tool's on the references the model wrote
        assert [t for t, _ in decided.seen].count("render_ui") == 2, decided.seen
        assert [a for t, a in decided.seen if t == "render_ui"] == [p[1] for p in plan[1:]]
        assert o.answer == "Done. rendered", o.answer

    return scenario
