"""``show`` with a skill's view template that names its own data: sources by name (a tool's
call, narrowed by its arguments, or every call of it as one table), the rows of the skill's SQL
kept as a derived result a binding names, nodes shown only when an SQL check holds, a node
repeated a row each, and text filled from SQL and from the row. Every SQL is the skill's, read
from its loaded version, and runs as ``query_result`` runs the model's: read-only, over the
run's own stored results.

The results are real: each tool call's large result is kept by the run (``results.keep``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, Settings, skills, tool
from trellis.harness.agui.sse import decode
from trellis.harness.journal import content_key

PATH = "/chat"
TOTALS = {"EU": [10, 20, 30, 40, 50, 60], "US": [5, 15, 25, 35, 45, 55, 65]}


def orders(region: str) -> str:
    rows = [{"id": n, "total": t} for n, t in enumerate(TOTALS.get(region, [1, 2, 3, 4, 5]))]
    return json.dumps({"orders": rows})


@tool(side_effects="read")
def sales(region: str) -> str:
    """The orders of a region."""
    return orders(region)


@tool(side_effects="read")
def plans() -> str:
    """The plans."""
    return "plan,score\n" + "\n".join(f"P{n},{n * 3}" for n in range(1, 7))


CALLS = [("sales", {"region": "EU"}), ("sales", {"region": "US"}), ("plans", {})]
SOURCES = {
    "eu": {"tool": "sales", "args": {"region": "EU"}},
    "every_sale": {"tool": "sales", "all": True},
    "kpis": {"sql": "queries/kpis.sql"},
}
KPIS = (
    "SELECT region, count(*) AS orders, sum(total) AS total FROM every_sale "
    "GROUP BY region ORDER BY region"
)
VIEW = {
    "sources": SOURCES,
    "component": "page",
    "props": {"title": "{{ sql: SELECT count(*) FROM every_sale }} orders",
              "meta": {"note": "best {{ sql: queries/best.sql }}"},
              "tags": ["{{ sql: queries/best.sql }}", 3]},
    "children": [
        {"component": "table", "bind": {"rows": {"ref": "eu", "table": "orders"}}},
        {"component": "kpis", "bind": {"rows": {"ref": "kpis", "table": "result"}}},
        {"component": "apac", "when": "SELECT count(*) FROM every_sale WHERE region = 'APAC'"},
        {"component": "seen", "when": "queries/has_eu.sql"},
        {"component": "card", "repeat": "SELECT region, total FROM kpis ORDER BY region",
         "props": {"label": "{{row.region}}: {{ row.total }}",
                   "orders": "{{ sql: SELECT count(*) FROM every_sale WHERE region = {{row.region}} }}"},
         "bind": {"rows": {"ref": "every_sale", "table": "result",
                           "where": [["region", "eq", "{{row.region}}"]], "limit": 1}}},
    ],
}  # fmt: skip


def skill_folder(tmp_path: Path, view: Any = None, **queries: str) -> Any:
    folder = tmp_path / "risk-review"
    (folder / "views").mkdir(parents=True)
    (folder / "queries").mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: risk-review\ndescription: Review risk.\n---\nShow views/review.json."
    )
    (folder / "views" / "review.json").write_text(json.dumps(VIEW if view is None else view))
    files = {
        "kpis": KPIS,
        "best": "SELECT max(total) FROM every_sale",
        "has_eu": "SELECT count(*) > 0 FROM eu",
        **queries,
    }
    for name, sql in files.items():
        (folder / "queries" / f"{name}.sql").write_text(sql)
    return skills.directory(tmp_path)


SHOW = ("show", {"template": "risk-review/views/review.json", "results": []})


async def chat(agent: Any, messages: Any = None) -> list[dict[str, Any]]:
    app = FastAPI()
    agent.serve_chat(app, path=PATH, identity=lambda request: "u1")
    said = messages or [{"id": "m1", "role": "user", "content": "review"}]
    body = {"threadId": "t1", "messages": said}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        response = await c.post(f"{PATH}/run", json=body)
    return [event for _, event in decode(response.text)]


def rendered(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        e["content"]
        for e in events
        if e.get("type") == "ACTIVITY_SNAPSHOT" and e.get("activityType") == "trellis.view"
    ]


def said(events: list[dict[str, Any]]) -> str:
    return str([e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"][-1])


@pytest.fixture
async def harness() -> Any:
    async with Harness(config=Settings()) as h:
        yield h


async def shown_by(harness: Harness, src: Any, calls: Any = CALLS) -> list[dict[str, Any]]:
    model = PlannedChat([*calls, SHOW])
    agent = harness.wrap(ReAct("You review.", model, tools=[sales, plans], skills=src), id="rv")
    return await chat(agent)


async def test_a_template_names_its_sources_derives_results_and_fills_its_text(
    harness: Harness, tmp_path: Path
) -> None:
    events = await shown_by(harness, skill_folder(tmp_path))
    (view,) = rendered(events)
    assert said(events).startswith("Shown page")
    assert "sources" not in view and view["props"]["title"] == "13 orders"
    assert view["props"]["meta"] == {"note": "best 65"} and view["props"]["tags"] == ["65", 3]
    table, kpis, seen, *cards = view["children"]
    assert [c["component"] for c in view["children"]] == ["table", "kpis", "seen", "card", "card"]
    # a tool's call narrowed by its arguments: that call's stored result, by its own ref
    assert table["data"]["rows"]["total"] == 6
    assert table["bind"]["rows"]["ref"] == content_key("result", orders("EU"))
    # the skill's SQL over every call as one table: a derived result a binding names
    assert kpis["data"]["rows"]["rows"] == [["EU", 6, 210], ["US", 7, 245]]
    derived = "region,orders,total\nEU,6,210\nUS,7,245"
    assert kpis["bind"]["rows"]["ref"] == content_key("result", derived)
    assert "when" not in seen
    assert [c["props"]["label"] for c in cards] == ["EU: 210", "US: 245"]
    assert [c["props"]["orders"] for c in cards] == ["6", "7"]
    first = cards[1]["data"]["rows"]
    assert first["columns"] == ["id", "total", "region"] and first["total"] == 7
    assert first["rows"] == [[0, 5, "US"]]


async def test_a_template_with_none_of_it_is_shown_as_before(
    harness: Harness, tmp_path: Path
) -> None:
    plain = {"component": "note", "props": {"text": "{{ kept as it is }}"}}
    (view,) = rendered(await shown_by(harness, skill_folder(tmp_path, plain), calls=[]))
    assert view["props"] == {"text": "{{ kept as it is }}"} and view["children"] == []


async def test_a_root_whose_check_fails_is_not_shown(harness: Harness, tmp_path: Path) -> None:
    view = {"sources": SOURCES, "component": "page", "when": "SELECT false"}
    events = await shown_by(harness, skill_folder(tmp_path, view))
    assert not rendered(events)
    assert "Not shown: the template's when check of its root did not hold" in said(events)


@pytest.mark.parametrize(
    ("view", "told"),
    [
        ({"sources": {"s": {"tool": "sales"}}, "component": "p"},
         "source s: 2 stored calls of sales match ({\"region\": \"EU\"}; {\"region\": \"US\"})"),
        ({"sources": {"s": {"tool": "sales", "args": {"region": "APAC"}}}, "component": "p"},
         "source s: no stored call of sales with {\"region\": \"APAC\"}"),
        ({"sources": {"s": {"tool": "orders"}}, "component": "p"},
         "source s: no stored result of orders; stored results come from: plans, sales"),
        ({"sources": {"s": {"tool": "orders", "all": True}}, "component": "p"},
         "source s: no stored result of orders"),
        ({"sources": {"s": {"tool": "sales", "all": True, "args": {}}}, "component": "p"},
         "source s: args narrows a tool's calls, all takes every one: not both"),
        ({"sources": {"s": {"ref": "result-nothing"}}, "component": "p"},
         "source s: no stored result result-nothing"),
        ({"sources": {"s": {"sql": "SELECT 1", "x": 1}}, "component": "p"},
         "source s: unknown key x"),
        ({"sources": {"s": {"colour": 1}}, "component": "p"},
         "source s: names a tool, a ref or sql"),
        ({"sources": {"s": 1}, "component": "p"}, "source s: names a tool, a ref or sql"),
        ({"sources": {"result": {"sql": "SELECT 1"}}, "component": "p"},
         "source result: a source's name is a SQL name"),
        ({"sources": [], "component": "p"}, "sources: an object of sources by name"),
        ([1], "a view is an object naming its component"),
        ({"component": "p", "children": [1]}, "a view is an object naming its component"),
        ({"sources": {"s": {"sql": "DELETE FROM plans"}}, "component": "p"},
         "source s: the query failed: not authorized: only one SELECT runs"),
        ({"component": "p", "when": "COPY plans TO 'x.csv'"},
         "when of p at /: the query failed: not authorized: only one SELECT runs"),
        ({"component": "p", "when": "SELECT " + "1+" * 2_600 + "1"},
         "when of p at /: the query is longer than 5000 characters"),
        ({"sources": {"s": {"sql": "queries/none.sql"}}, "component": "p"},
         "source s: "),
        ({"component": "p", "children": [{"component": "c", "when": "SELECT nope"}]},
         "when of c at /children/0: the query failed"),
        ({"component": "p", "props": {"t": "{{ sql: SELECT 1 WHERE false }}"}},
         "text of p at /: the query returned no row"),
        ({"component": "p", "props": {"t": "{{row.x}}"}},
         "text of p at /: {{row.x}} is filled only in a repeated node"),
        ({"component": "p", "repeat": "SELECT 1 AS a"}, "repeat of p at /: the root of a view is not repeated"),
        ({"component": "p", "children": [{"component": "c", "repeat": "SELECT 1 AS a",
                                          "props": {"t": "{{row.b}}"}}]},
         "text of c at /children/0: no column b in the row (a)"),
        ({"component": "p", "children": [{"component": "c",
                                          "repeat": "SELECT * FROM range(300)"}]},
         "repeat of c at /children/0: more than 200 rows: aggregate, or LIMIT them"),
    ],
)  # fmt: skip
async def test_a_template_that_cannot_be_filled_is_a_tool_error_naming_where(
    harness: Harness, tmp_path: Path, view: Any, told: str
) -> None:
    events = await shown_by(harness, skill_folder(tmp_path, view))
    assert not rendered(events) and told in said(events), said(events)
    assert events[-1]["outcome"]["type"] == "success"


async def test_a_derived_result_past_what_a_query_loads_is_refused(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.harness.tools import query

    monkeypatch.setattr(query, "LOAD_CHARS", 40)
    view = {"sources": {"s": {"sql": "SELECT * FROM range(20)"}}, "component": "p"}
    events = await shown_by(harness, skill_folder(tmp_path, view), calls=[])
    assert "source s: its rows are more than 40 characters" in said(events)


async def test_a_source_may_name_a_stored_result_by_its_ref_and_a_derived_row(
    harness: Harness, tmp_path: Path
) -> None:
    ref = content_key("result", orders("EU"))
    view = {
        "sources": {"eu": {"ref": ref}, "best": {"sql": "SELECT max(total) AS best FROM eu"}},
        "component": "p",
        "props": {"best": "{{ sql: SELECT best FROM best }}"},
        "bind": {"rows": {"ref": "best", "table": "result"}},
    }
    (shown,) = rendered(await shown_by(harness, skill_folder(tmp_path, view)))
    assert shown["props"]["best"] == "60" and shown["data"]["rows"]["rows"] == [[60]]
    assert shown["bind"]["rows"]["ref"] == content_key("result", "best\n60")


async def test_a_later_turn_names_an_earlier_turns_call_by_its_arguments(
    harness: Harness, tmp_path: Path
) -> None:
    """The calls a turn kept are handed on with their arguments (``ResultRef.args``): a later
    turn, by an agent that holds none of them in its process, narrows a tool's calls by them."""
    src = skill_folder(tmp_path, {"sources": {"us": SOURCES["eu"] | {"args": {"region": "US"}}},
                                  "component": "p",
                                  "bind": {"rows": {"ref": "us", "table": "orders"}}})  # fmt: skip
    first = PlannedChat(CALLS[:2])
    await chat(harness.wrap(ReAct("x", first, tools=[sales, plans], skills=src), id="rv"))
    harness.agents.pop("rv")  # a later turn served by an agent that holds none of them
    later = PlannedChat([SHOW])
    asked = [{"id": "m1", "role": "user", "content": "review"},
             {"id": "m2", "role": "user", "content": "show it"}]  # fmt: skip
    agent = harness.wrap(ReAct("x", later, tools=[sales, plans], skills=src), id="rv")
    events = await chat(agent, asked)
    assert [e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"] == ["show"]
    (view,) = rendered(events)
    assert view["bind"]["rows"]["ref"] == content_key("result", orders("US"))
    assert view["data"]["rows"]["total"] == 7
