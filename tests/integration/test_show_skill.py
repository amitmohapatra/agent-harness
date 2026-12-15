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
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI

from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.planned import PlannedChat
from trellis import Harness, Hooks, ReAct, Settings, skills, tool
from trellis.contracts import RunStatus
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


def compact(rows: Any) -> str:
    """A derived result's text: its rows as the engine writes them, a JSON array of objects."""
    return json.dumps(rows, separators=(",", ":"))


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
    derived = [
        {"region": "EU", "orders": 6, "total": 210},
        {"region": "US", "orders": 7, "total": 245},
    ]
    assert kpis["bind"]["rows"]["ref"] == content_key("result", compact(derived))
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
        ({"component": "p", "bind": {"rows": "eu"}},
         "binding rows: an object naming its ref and table"),
        ({"sources": {"s": {"sql": 'SELECT 1 AS "a|b" WHERE false'}}, "component": "p"},
         "source s: a column named with | (a|b): name it in the SQL"),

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
    assert shown["bind"]["rows"]["ref"] == content_key("result", compact([{"best": 60}]))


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


#: a region's orders past what a model reads whole (``results.MAX_CHARS``): kept on every adapter
BIG_TOTALS: Final = list(range(9_000))


@tool(side_effects="read")
def big_sales(region: str) -> str:
    """Every order of a region, as JSON."""
    return json.dumps({"orders": [{"id": n, "region": region, "total": n} for n in BIG_TOTALS]})


class Called(Hooks):
    """The call each result the run kept is the result of, read as it ends."""

    def __init__(self) -> None:
        self.calls: dict[str, Any] = {}

    async def on_run_end(self, run: Any, result: Any) -> None:
        self.calls = dict(run.kept_calls)


@pytest.mark.parametrize(
    "framework",
    ["react", "middleware", "openai_agents", "claude_agent_sdk",
     pytest.param("kimi", marks=pytest.mark.host_execution)],
)  # fmt: skip
async def test_every_adapter_keeps_the_call_a_large_result_is_of(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """What a view's source names a call by — its tool and its arguments — is kept with its
    large result whatever runs the agent: the harness's converted tools on each adapter."""
    plan = [("big_sales", {"region": "EU"}), ("big_sales", {"region": "US"})]
    target, own = await BUILDERS[framework](harness, [big_sales], tmp_path, plan)
    seen = Called()
    agent = arm(harness.wrap(target, id=f"calls-{framework}", hooks=[seen]), own)
    assert (await agent.run("sales", user="u1")).status is RunStatus.SUCCESS
    assert sorted(seen.calls.values(), key=str) == [
        ("big_sales", {"region": r}) for r in ("EU", "US")
    ]


@tool(side_effects="read")
def stock(region: str) -> str:
    """Every store's stock in a region, as JSON: each row names its own region too."""
    rows = [{"store": f"{region}-{n}", "region": region.lower(), "units": n} for n in range(6)]
    return json.dumps({"stores": rows})


async def test_every_call_as_one_table_keeps_an_argument_a_result_column_also_names(
    harness: Harness, tmp_path: Path
) -> None:
    """Under ``all`` an argument named as a column of the result is its own column
    (``arg_<name>``), the result's column as it was: neither is lost."""
    view = {"sources": {"every": {"tool": "stock", "all": True}}, "component": "p",
            "props": {"t": "{{ sql: SELECT string_agg(DISTINCT region || '/' || arg_region, ',' "
                            "ORDER BY region || '/' || arg_region) FROM every }}"},
            "bind": {"rows": {"ref": "every", "table": "result", "limit": 1}}}  # fmt: skip
    model = PlannedChat([("stock", {"region": "EU"}), ("stock", {"region": "US"}), SHOW])
    src = skill_folder(tmp_path, view)
    agent = harness.wrap(ReAct("x", model, tools=[stock], skills=src), id="clash")
    events = await chat(agent)
    assert said(events).startswith("Shown p"), said(events)
    (shown,) = rendered(events)
    assert shown["props"]["t"] == "eu/EU,us/US"
    assert shown["data"]["rows"]["columns"] == ["store", "region", "units", "arg_region"]
    assert shown["data"]["rows"]["total"] == 12


async def test_a_derived_result_with_no_rows_or_one_column_of_text_is_read_as_its_table(
    harness: Harness, tmp_path: Path
) -> None:
    """A derived result is read back as the table its SQL made: with no row, its columns and
    no row (not a line of text); of one column of text, that column (not lines)."""
    view = {"sources": {"none": {"sql": "SELECT region, total FROM (SELECT 'EU' AS region, "
                                         "1 AS total) WHERE false"},
                        "names": {"sql": "SELECT * FROM (VALUES ('US'), ('EU')) AS v(region)"}},
            "component": "p",
            "props": {"n": "{{ sql: SELECT count(*) FROM none }}",
                      "names": "{{ sql: SELECT string_agg(region, ',' ORDER BY region) "
                               "FROM names }}"},
            "bind": {"rows": {"ref": "none", "table": "result"}}}  # fmt: skip
    (shown,) = rendered(await shown_by(harness, skill_folder(tmp_path, view), calls=[]))
    assert shown["props"]["n"] == "0" and shown["props"]["names"] == "EU,US"
    assert shown["data"]["rows"] == {"columns": ["region", "total"], "rows": [], "total": 0,
                                     "next": None}  # fmt: skip


async def test_a_derived_results_rows_that_cannot_be_read_whole_are_said(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine failing while it reads every row (its time out, say) after their first
    page was read is said as the source's error, as any failed query is."""
    from trellis.harness.tools import query

    ran = query.run

    async def run(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("save"):
            return "Error: the query failed: took too long"
        return await ran(*args, **kwargs)

    monkeypatch.setattr(query, "run", run)
    view = {"sources": {"s": {"sql": "SELECT * FROM range(3)"}}, "component": "p"}
    events = await shown_by(harness, skill_folder(tmp_path, view), calls=[])
    assert "source s: the query failed: took too long" in said(events)


LIVE: dict[str, list[int]] = {}


@tool(side_effects="read")
def live_sales(region: str) -> str:
    """The orders of a region as they are now."""
    return json.dumps({"orders": [{"id": n, "total": t} for n, t in enumerate(LIVE[region])]})


REFRESH = {"tool": "live_sales", "args": {"region": "EU"}}
LIVE_VIEW = {"view_id": "board", "sources": {"eu": REFRESH}, "component": "page",
             "props": {"title": "{{ sql: SELECT sum(total) FROM eu }}"},
             "actions": {"refresh": REFRESH},
             "bind": {"rows": {"ref": "eu", "table": "orders"}}}  # fmt: skip


async def acted(
    tmp_path: Path, view: Any, view_id: str | None = "board"
) -> tuple[list[Any], list[Any]]:
    """The events of a turn that shows ``view`` (a template) and of its ``refresh`` action,
    made once the region's orders changed."""
    LIVE["EU"] = [10, 20, 30, 40, 50]  # a table: kept
    model = PlannedChat([("live_sales", {"region": "EU"}), SHOW])
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        agent = h.wrap(
            ReAct("x", model, tools=[live_sales], skills=skill_folder(tmp_path, view)), id="rv"
        )
        app = FastAPI()
        agent.serve_chat(app, path=PATH, identity=lambda request: "u1")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://a") as c:
            body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
            first = [e for _, e in decode((await c.post(f"{PATH}/run", json=body)).text)]
            LIVE["EU"] = [10, 20, 30, 40, 50, 60]
            shown_as = view_id or rendered(first)[0]["view_id"]
            route = f"{PATH}/runs/{first[-1]['runId']}/views/{shown_as}/actions/refresh"
            again = [e for _, e in decode((await c.post(route, json={"event": {}})).text)]
    return first, again


async def test_a_template_view_shown_again_after_an_action_runs_its_sources_again(
    tmp_path: Path,
) -> None:
    """An action's call returns a newer result of the call a template's source names: the view
    shown again runs the template's sources and SQL again, on the newest matching call."""
    first, again = await acted(tmp_path, LIVE_VIEW)
    (before,) = rendered(first)
    (after,) = rendered(again)
    assert before["data"]["rows"]["total"] == 5 and before["props"]["title"] == "150"
    assert after["view_id"] == "board" and after["data"]["rows"]["total"] == 6
    assert after["props"]["title"] == "210"
    assert after["bind"]["rows"]["ref"] == content_key("result", json.dumps(
        {"orders": [{"id": n, "total": t} for n, t in enumerate(LIVE["EU"])]}))  # fmt: skip


async def test_a_view_shown_again_takes_the_newest_call_of_a_source_that_names_no_args(
    tmp_path: Path,
) -> None:
    """H14: a source names a tool and no arguments; the action calls it with others than the
    first call had. Shown again, the view takes the newest call's result (the action's), not
    an ambiguity a first ``show`` would refuse."""
    LIVE["US"] = [1, 2, 3, 4, 5, 6, 7]
    view = {**LIVE_VIEW, "sources": {"eu": {"tool": "live_sales"}},
            "actions": {"refresh": {"tool": "live_sales", "args": {"region": "US"}}}}  # fmt: skip
    first, again = await acted(tmp_path, view)
    assert rendered(first)[0]["data"]["rows"]["total"] == 5
    (after,) = rendered(again)
    assert after["view_id"] == "board" and after["data"]["rows"]["total"] == 7


async def test_a_template_view_whose_root_is_not_shown_after_an_action_is_a_warning(
    tmp_path: Path,
) -> None:
    view = {**LIVE_VIEW, "when": "SELECT count(*) < 6 FROM eu"}
    first, again = await acted(tmp_path, view)
    assert len(rendered(first)) == 1 and rendered(again) == []
    [warned] = [e["value"] for e in again if e.get("name") == "warning"]
    assert "view board not shown again: Not shown" in warned["message"]
    assert again[-1]["outcome"]["type"] == "success"  # the action's call stands


async def test_a_template_in_a_format_of_its_own_is_made_again_after_an_action(
    tmp_path: Path,
) -> None:
    view = {"sources": {"eu": REFRESH}, "view": {"rows": []}, "actions": {"refresh": REFRESH},
            "bind": {"/rows": {"ref": "eu", "table": "orders"}}}  # fmt: skip
    first, again = await acted(tmp_path, view, view_id=None)
    (before,) = rendered(first)
    (after,) = rendered(again)
    assert len(before["view"]["rows"]) == 5 and len(after["view"]["rows"]) == 6
    assert after["view_id"] == before["view_id"]  # under its id: it replaces it on screen
