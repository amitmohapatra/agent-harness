"""``show``: a view of the run's stored results sent to its front end (an AG-UI
``ACTIVITY_SNAPSHOT`` of type ``trellis.view``, keyed by the view's id) without pausing the run. The harness knows no component: two UI
services with different catalogs and layouts are shown the same results; a view may bind
several results. Offered only in a run a front end started, with a UI service or a skill's
view template; anywhere else the model's request is what it was without it.

The stored-result readers are stood in for (``tests/support/shown.py``); the UI service is an
app of the test's own."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from trellis import Harness, ReAct, Settings, skills
from trellis.contracts import RunStatus, ToolError
from trellis.harness.agui.sse import decode
from trellis.harness.clients.ui import UIService

PATH = "/chat"
ORDERS = [{"id": n, "region": "EU" if n % 2 else "US", "total": n * 10} for n in range(120)]
REGIONS = [{"region": "EU", "total": 3600}, {"region": "US", "total": 3540}]
RESULTS = {"r1": {"orders": ORDERS}, "r2": {"regions": REGIONS}}
ROW_MARK = "2990"  # a value of a row past the first page: never in what the model reads

TABLE_SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}}
#: two UI services, each its own components and layout over the same two results
LAYOUTS: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "dashboard": (
        [
            {"name": "Dashboard", "props_schema": {"type": "object"}},
            {"name": "DataTable", "props_schema": TABLE_SCHEMA},
            {"name": "BarChart", "props_schema": {"type": "object", "required": ["x"]}},
        ],
        {
            "component": "Dashboard",
            "children": [
                {
                    "component": "DataTable",
                    "props": {"title": "Orders"},
                    "bind": {"rows": {"ref": "r1", "table": "orders", "sort": ["-total"],
                                      "limit": 2}},
                },
                {
                    "component": "BarChart",
                    "props": {"x": "region"},
                    "bind": {"series": {"ref": "r2", "table": "regions"}},
                },
            ],
        },
    ),
    "cards": (
        [
            {"name": "card-stack", "props_schema": {"type": "object"}},
            {"name": "kpi-card", "props_schema": {"type": "object"}},
        ],
        {
            "component": "card-stack",
            "bind": {"items": {"ref": "r2", "table": "regions", "columns": ["region"]}},
            "children": [
                {"component": "kpi-card",
                 "bind": {"value": {"ref": "r1", "table": "orders", "where": [["region", "eq", "EU"]],
                                    "limit": 1}}},
            ],
        },
    ),
}  # fmt: skip


def ui_service(catalog: list[dict[str, Any]], view: dict[str, Any], seen: list[Any]) -> UIService:
    app = FastAPI()

    @app.get("/catalog")
    async def listed() -> Any:
        return catalog

    @app.post("/compose")
    async def compose(request: Request) -> Any:
        seen.append(await request.json())
        return view

    return UIService("http://ui", transport=httpx.ASGITransport(app=app))


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    async with Harness(config=Settings()) as h:
        yield h


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    Stored(None, RESULTS).install(monkeypatch)


async def chat(agent: Any, text: str = "show my orders") -> list[dict[str, Any]]:
    """The AG-UI events of one chat run of ``agent``."""
    app = FastAPI()
    agent.serve_chat(app, path=PATH, identity=lambda request: "u1")
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": text}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        response = await c.post(f"{PATH}/run", json=body)
    return [event for _, event in decode(response.text)]


def activities(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("activityType") == "trellis.view"]


def rendered(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["content"] for e in activities(events)]


def result_of(events: list[dict[str, Any]]) -> str:
    (said,) = [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    return str(said)


SHOW = ("show", {"intent": "orders by region", "results": ["r1", "r2"]})


@pytest.mark.parametrize("layout", list(LAYOUTS))
async def test_a_view_of_the_ui_services_own_components_is_rendered_and_the_run_goes_on(
    harness: Harness, layout: str
) -> None:
    catalog, view = LAYOUTS[layout]
    composed: list[Any] = []
    harness.ui = ui_service(catalog, view, composed)
    model = PlannedChat([SHOW])
    events = await chat(harness.wrap(ReAct("You report.", model), id="reports"))
    assert events[-1]["type"] == "RUN_FINISHED" and events[-1]["outcome"]["type"] == "success"
    (shown,) = rendered(events)
    assert shown["component"] == view["component"] and shown["view_id"].startswith("view_")
    assert [o["ref"] for o in composed[0]["outlines"]] == ["r1", "r2"]
    assert composed[0]["intent"] == "orders by region"
    pages = {**shown["data"], **{k: v for c in shown["children"] for k, v in c["data"].items()}}
    if layout == "dashboard":
        assert pages["rows"]["rows"] == [[119, "EU", 1190], [118, "US", 1180]]
        assert pages["rows"]["total"] == 120 and pages["series"]["total"] == 2
    else:
        assert pages["items"] == {"columns": ["region"], "rows": [["EU"], ["US"]], "total": 2,
                                  "next": None}  # fmt: skip
        assert pages["value"]["rows"] == [[1, "EU", 10]] and pages["value"]["total"] == 60
    said = result_of(events)
    assert said.startswith(f"Shown {view['component']}")
    assert ("120 rows" if layout == "dashboard" else "60 rows") in said
    assert "1190" not in said and ROW_MARK not in model.said()
    assert said in model.said()  # the model's next request holds the confirmation


async def test_the_same_view_has_the_same_id(harness: Harness) -> None:
    catalog, view = LAYOUTS["cards"]
    harness.ui = ui_service(catalog, view, [])
    agent = harness.wrap(ReAct("You report.", PlannedChat([SHOW])), id="reports")
    first, again = rendered(await chat(agent)), rendered(await chat(agent))
    assert first[0]["view_id"] == again[0]["view_id"]


@pytest.mark.parametrize(
    ("view", "said"),
    [
        ({"component": "PieChart"}, "no component PieChart"),
        ({"component": "BarChart", "props": {}}, "BarChart props: missing required argument(s): x"),
        ({"component": "DataTable", "props": {"title": 3}}, "title must be of type string"),
        ({"component": "DataTable", "bind": {"rows": {"ref": "r1", "table": "customers"}}},
         "binding rows: no table customers in r1"),
        ({"component": "DataTable", "bind": {"rows": {"ref": "r1", "table": "orders",
                                                      "columns": ["colour"]}}},
         "binding rows: no column colour"),
        ({"component": "DataTable", "bind": {"rows": {"ref": "r7", "table": "orders"}}},
         "no stored result r7"),
        ([1], "a view is an object naming its component"),
        ({"component": "DataTable", "bind": {"rows": "r1"}},
         "binding rows: an object naming its ref and table"),
    ],
)  # fmt: skip
async def test_a_view_that_cannot_be_shown_is_a_tool_error_naming_what(
    harness: Harness, view: Any, said: str
) -> None:
    harness.ui = ui_service(LAYOUTS["dashboard"][0], view, [])  # type: ignore[arg-type]
    events = await chat(harness.wrap(ReAct("You report.", PlannedChat([SHOW])), id="reports"))
    assert not rendered(events) and said in result_of(events)
    assert events[-1]["outcome"]["type"] == "success"  # the model read it; the run went on


async def test_a_ui_service_down_is_a_tool_error(harness: Harness) -> None:
    async def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    harness.ui = UIService("http://ui", transport=httpx.MockTransport(down))
    events = await chat(harness.wrap(ReAct("You report.", PlannedChat([SHOW])), id="reports"))
    assert "the UI service at http://ui did not answer /catalog: ConnectError" in result_of(events)
    assert events[-1]["outcome"]["type"] == "success"


async def test_an_unknown_result_is_a_tool_error(harness: Harness) -> None:
    harness.ui = ui_service(*LAYOUTS["dashboard"], [])
    plan = [("show", {"intent": "x", "results": ["r9"]})]
    events = await chat(harness.wrap(ReAct("You report.", PlannedChat(plan)), id="reports"))
    assert "no stored result r9 in this run" in result_of(events)


def skill_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "sales-report"
    (folder / "views").mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: sales-report\ndescription: Report sales by region.\n---\nShow the regions."
    )
    view = {"component": "region-table", "bind": {"rows": {"ref": "r2", "table": "regions"}}}
    (folder / "views" / "regions.json").write_text(json.dumps(view))
    return tmp_path


async def test_a_skills_view_template_is_shown_without_a_ui_service(
    harness: Harness, tmp_path: Path
) -> None:
    src = skills.directory(skill_folder(tmp_path))
    template = {"template": "sales-report/views/regions.json", "results": ["r2"]}
    model = PlannedChat([("show", template)])
    events = await chat(harness.wrap(ReAct("You report.", model, skills=src), id="reports"))
    (shown,) = rendered(events)
    assert shown["component"] == "region-table" and shown["data"]["rows"]["total"] == 2
    bad = PlannedChat([("show", {"template": "sales-report/SKILL.md", "results": ["r2"]})])
    events = await chat(harness.wrap(ReAct("You report.", bad, skills=src), id="reports2"))
    assert "no view template sales-report/SKILL.md" in result_of(events)


async def test_without_a_ui_service_or_template_an_intent_is_a_tool_error(
    harness: Harness, tmp_path: Path
) -> None:
    src = skills.directory(skill_folder(tmp_path))
    events = await chat(harness.wrap(ReAct("You report.", PlannedChat([SHOW]), skills=src), id="r"))
    assert "no UI service is configured" in result_of(events)


def offered(model: PlannedChat) -> list[str]:
    return [t["function"]["name"] for t in model.requests[0].get("tools") or ()]


async def test_show_is_offered_only_where_a_front_end_can_render_it(
    harness: Harness, tmp_path: Path
) -> None:
    plain = PlannedChat([])
    await chat(harness.wrap(ReAct("You report.", plain), id="plain"))  # no UI service, no template
    assert "show" not in offered(plain)
    untemplated = tmp_path / "plain-skill"
    untemplated.mkdir()
    (untemplated / "SKILL.md").write_text("---\nname: plain-skill\ndescription: Plain.\n---\nx")
    skilled = PlannedChat([])
    src = skills.directory(tmp_path)
    await chat(harness.wrap(ReAct("You report.", skilled, skills=src), id="skilled"))
    assert "show" not in offered(skilled)  # a skill with no view template
    harness.ui = ui_service(*LAYOUTS["dashboard"], [])
    from_code = PlannedChat([])
    done = await harness.wrap(ReAct("You report.", from_code), id="code").run("hi", user="u1")
    assert done.status is RunStatus.SUCCESS and "show" not in offered(from_code)
    chatting = PlannedChat([])
    await chat(harness.wrap(ReAct("You report.", chatting), id="chatting"))
    assert "show" in offered(chatting)


async def test_a_request_is_unchanged_where_show_is_not_offered(tmp_path: Path) -> None:
    """A UI service configured changes nothing for a run no front end started: its model's
    request is the same as without one."""
    sent = []
    for configured in (False, True):
        async with Harness(config=Settings()) as h:
            if configured:
                h.ui = ui_service(*LAYOUTS["dashboard"], [])
            model = PlannedChat([])
            await h.wrap(ReAct("You report.", model), id="same").run("hi", user="u1")
            sent.append(model.requests[0])
    assert sent[0] == sent[1]


def test_a_render_event_reaches_an_a2a_caller_as_data() -> None:
    from trellis.contracts import AgentExecutionContext, RunEvent, RunEventType
    from trellis.harness.a2a.translate import update_for, values

    context = AgentExecutionContext.create(tenant_id="t", agent_id="a", agent_run_id="run_1")
    view = {"view_id": "view_1", "component": "kpi-card", "data": {"value": {"total": 2}}}
    event = RunEvent.of(context, RunEventType.CUSTOM, 0, data={"name": "render", "view": view})
    update = update_for(event)
    assert update is not None
    assert values(update.parts) == [{"event": "CUSTOM", "name": "render", "view": view}]


async def test_a_views_own_keys_are_kept_and_a_bindings_unknown_key_refused(
    harness: Harness,
) -> None:
    """What the UI service puts on a view's nodes is its own: sent back as it is. A binding
    is the harness's: a key it does not know is refused, named."""
    view = {
        "component": "Dashboard",
        "layout": {"columns": 2},
        "children": [
            {"component": "DataTable", "slot": "left", "props": {"title": "Orders"},
             "bind": {"rows": {"ref": "r1", "table": "orders", "limit": 1}}},
        ],
    }  # fmt: skip
    harness.ui = ui_service(LAYOUTS["dashboard"][0], view, [])
    agent = harness.wrap(ReAct("You report.", PlannedChat([SHOW])), id="reports")
    (shown,) = rendered(await chat(agent))
    assert shown["layout"] == {"columns": 2} and shown["children"][0]["slot"] == "left"
    (again,) = rendered(await chat(agent))
    assert again["view_id"] == shown["view_id"]
    loose = {"component": "DataTable",
             "bind": {"rows": {"ref": "r1", "table": "orders", "colour": "red"}}}  # fmt: skip
    harness.ui = ui_service(LAYOUTS["dashboard"][0], loose, [])
    events = await chat(harness.wrap(ReAct("You report.", PlannedChat([SHOW])), id="loose"))
    assert not rendered(events) and "binding rows: unknown key colour" in result_of(events)


#: a UI service that speaks a declarative UI format of its own (here shaped as A2UI v1.0: a
#: surface, its components and its data model): the harness reads none of it, and fills the
#: one place a binding names by JSON Pointer
SURFACE = {
    "component": "surface",
    "messages": [
        {"version": "v1.0", "createSurface": {"surfaceId": "regions-1", "catalogId": "acme"}},
        {"version": "v1.0", "updateComponents": {"surfaceId": "regions-1", "components": [
            {"id": "root", "component": "List",
             "children": {"path": "/regions", "componentId": "row"}},
            {"id": "row", "component": "Text", "text": {"path": "region"}},
        ]}},
        {"version": "v1.0", "updateDataModel": {"surfaceId": "regions-1", "path": "/",
                                                "value": {"title": "Regions", "regions": []}}},
    ],
    "bind": {"/messages/2/updateDataModel/value/regions": {"ref": "r2", "table": "regions",
                                                           "rows": "objects"}},
}  # fmt: skip
POINTER = "/messages/2/updateDataModel/value/regions"


async def test_a_binding_by_pointer_fills_the_ui_services_own_payload_and_nothing_else(
    harness: Harness,
) -> None:
    catalog = [{"name": "surface", "props_schema": {"type": "object"}}]
    harness.ui = ui_service(catalog, SURFACE, [])
    (shown,) = rendered(await chat(harness.wrap(ReAct("x", PlannedChat([SHOW])), id="surf")))
    filled = shown["messages"][2]["updateDataModel"]["value"]["regions"]
    assert filled == REGIONS  # each row an object keyed by its columns
    assert shown["data"][POINTER]["total"] == 2 and shown["data"][POINTER]["next"] is None
    shown["messages"][2]["updateDataModel"]["value"]["regions"] = []
    assert json.dumps(shown["messages"]) == json.dumps(SURFACE["messages"])


@pytest.mark.parametrize(
    ("bind", "said"),
    [
        ({"/messages/9/x": {"ref": "r2", "table": "regions"}}, "binding /messages/9/x: no"),
        ({"/messages/0/version/x": {"ref": "r2", "table": "regions"}}, "binding /messages/0/"),
        (
            {"rows": {"ref": "r2", "table": "regions", "rows": "tuples"}},
            "rows is arrays or objects",
        ),
    ],
)
async def test_a_pointer_that_names_no_place_or_a_bad_row_shape_is_refused(
    harness: Harness, bind: dict[str, Any], said: str
) -> None:
    catalog = [{"name": "surface", "props_schema": {"type": "object"}}]
    harness.ui = ui_service(catalog, {**SURFACE, "bind": bind}, [])
    events = await chat(harness.wrap(ReAct("x", PlannedChat([SHOW])), id="surf"))
    assert not rendered(events) and said in result_of(events)


async def test_a_pointer_may_name_a_list_item(harness: Harness) -> None:
    catalog = [{"name": "surface", "props_schema": {"type": "object"}}]
    bind = {"/messages/0": {"ref": "r2", "table": "regions", "columns": ["region"]}}
    harness.ui = ui_service(catalog, {**SURFACE, "bind": bind}, [])
    (shown,) = rendered(await chat(harness.wrap(ReAct("x", PlannedChat([SHOW])), id="surf")))
    assert shown["messages"][0] == [["EU"], ["US"]] and len(shown["messages"]) == 3
    bind = {"/messages/7": {"ref": "r2", "table": "regions"}}
    harness.ui = ui_service(catalog, {**SURFACE, "bind": bind}, [])
    events = await chat(harness.wrap(ReAct("x", PlannedChat([SHOW])), id="surf2"))
    assert "binding /messages/7: no such place in the view" in result_of(events)


async def test_a_template_that_is_not_json_or_a_skill_gone_is_said(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = skill_folder(tmp_path)
    (folder / "sales-report" / "views" / "broken.json").write_text("{")
    src = skills.directory(folder)
    plan = [("show", {"template": "sales-report/views/broken.json", "results": ["r2"]})]
    events = await chat(harness.wrap(ReAct("x", PlannedChat(plan), skills=src), id="broken"))
    assert "the view template sales-report/views/broken.json is not JSON" in result_of(events)

    async def gone(self: Any, name: str, scope: Any = None) -> Any:
        raise ToolError(f"skill {name} is gone")

    monkeypatch.setattr(type(src), "document", gone)
    model = PlannedChat([])
    await chat(harness.wrap(ReAct("x", model, skills=src), id="gone"))
    assert "show" not in offered(model)


async def test_a_view_is_an_activity_its_id_names_a_later_view_of_that_id_replaces(
    harness: Harness, tmp_path: Path
) -> None:
    """A view is AG-UI's own addressable activity, and only that: an ``ACTIVITY_SNAPSHOT``
    whose ``messageId`` is the view's id, ``replace`` set — so a later view of that id (a
    later step, a later turn) replaces it on screen. Its members are the 1.0 schema's alone
    (no thread or run on an activity)."""
    folder = skill_folder(tmp_path)
    fixed = {"view_id": "regions", "component": "region-table",
             "bind": {"rows": {"ref": "r2", "table": "regions", "limit": 1}}}  # fmt: skip
    (folder / "sales-report" / "views" / "fixed.json").write_text(json.dumps(fixed))
    template = "sales-report/views/fixed.json"
    plan = [("show", {"template": template, "results": ["r2"]}),
            ("show", {"template": template, "results": ["r2", "r1"]})]  # fmt: skip
    src = skills.directory(folder)
    agent = harness.wrap(ReAct("You report.", PlannedChat(plan), skills=src), id="reports")
    events = await chat(agent)
    first, second = activities(events)
    assert first["messageId"] == second["messageId"] == "regions"
    assert set(first) == {"type", "timestamp", "messageId", "activityType", "content", "replace"}
    assert first["type"] == "ACTIVITY_SNAPSHOT" and first["replace"] is True
    assert first["content"]["data"]["rows"]["rows"] == [["EU", 3600]]
    assert not [e for e in events if e.get("name") == "render"]  # one carrier
    later = activities(await chat(agent))
    assert [a["messageId"] for a in later] == ["regions", "regions"]


def test_only_a_render_with_a_view_is_an_activity() -> None:
    """A ``render`` event with no view naming its id is the ``CUSTOM`` event it is."""
    from trellis.contracts import AgentExecutionContext, RunEvent, RunEventType
    from trellis.harness.agui.translate import translate

    context = AgentExecutionContext.create(tenant_id="t", agent_id="a", agent_run_id="run_1")

    def kind(**data: Any) -> str | None:
        found = translate(RunEvent.of(context, RunEventType.CUSTOM, 0, data=data))
        return None if found is None else found.type.value

    assert kind(name="render", view={"view_id": "v1", "component": "x"}) == "ACTIVITY_SNAPSHOT"
    assert kind(name="render", view="v1") == "CUSTOM"
    assert kind(name="render", view={"component": "x"}) == "CUSTOM"
    assert kind(name="file", file="a.csv") == "CUSTOM"
