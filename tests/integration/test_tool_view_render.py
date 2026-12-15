"""How a tool's own view (``tools.tool_view``: ``{"trellis/view": {view, bind}}`` in its
result) reaches the screen: its bindings by JSON Pointer into the tool's own payload, each
checked; an AG-UI ``ACTIVITY_SNAPSHOT`` of type ``trellis.view`` keyed by the view's id, which
a later view of that id replaces; the ``render`` event an A2A caller gets as data. The
stored-result readers are stood in for (``tests/support/shown.py``)."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from tests.support.viewed import REGIONS, RESULTS, activities, chat, rendered, result_of
from trellis import Harness, ReAct, Settings, tool
from trellis.harness.tools.tool_view import VIEW_KEY

#: a UI service's own declarative payload (here shaped as A2UI v1.0: a surface, its components
#: and its data model): the harness reads none of it, and fills the one place a binding names
MESSAGES = [
    {"version": "v1.0", "createSurface": {"surfaceId": "regions-1", "catalogId": "acme"}},
    {"version": "v1.0", "updateComponents": {"surfaceId": "regions-1", "components": [
        {"id": "root", "component": "List", "children": {"path": "/regions", "componentId": "row"}},
        {"id": "row", "component": "Text", "text": {"path": "region"}},
    ]}},
    {"version": "v1.0", "updateDataModel": {"surfaceId": "regions-1", "path": "/",
                                            "value": {"title": "Regions", "regions": []}}},
]  # fmt: skip
POINTER = "/2/updateDataModel/value/regions"
BIND = {POINTER: {"ref": "r2", "table": "regions", "rows": "objects"}}


@pytest.fixture
async def harness() -> Any:
    async with Harness(config=Settings()) as h:
        yield h


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    Stored(None, RESULTS).install(monkeypatch)


def ui_tool(bind: dict[str, Any]) -> Any:
    @tool(side_effects="read")
    def compose_view() -> Any:
        """Compose a view of the regions on the user's screen."""
        return {VIEW_KEY: {"view": copy.deepcopy(MESSAGES), "bind": bind}}

    return compose_view


async def shown_by(
    harness: Harness, bind: dict[str, Any], calls: int = 1, name: str = "surf"
) -> list[Any]:
    plan = [("compose_view", {})] * calls
    agent = harness.wrap(ReAct("x", PlannedChat(plan), tools=[ui_tool(bind)]), id=name)
    return await chat(agent)


async def test_a_binding_by_pointer_fills_the_tools_own_payload_and_nothing_else(
    harness: Harness,
) -> None:
    (shown,) = rendered(await shown_by(harness, BIND))
    assert shown["view"][2]["updateDataModel"]["value"]["regions"] == REGIONS
    assert shown["data"][POINTER]["total"] == 2 and shown["data"][POINTER]["next"] is None
    shown["view"][2]["updateDataModel"]["value"]["regions"] = []
    assert json.dumps(shown["view"]) == json.dumps(MESSAGES)


@pytest.mark.parametrize(
    ("bind", "said"),
    [
        ({"/9/x": {"ref": "r2", "table": "regions"}}, "binding /9/x: no"),
        ({"/0/version/x": {"ref": "r2", "table": "regions"}}, "binding /0/"),
        (
            {"rows": {"ref": "r2", "table": "regions", "rows": "tuples"}},
            "rows is arrays or objects",
        ),
        ({"rows": {"ref": "r2", "table": "regions", "colour": "red"}}, "rows: unknown key colour"),
    ],
)
async def test_a_pointer_that_names_no_place_a_bad_row_shape_or_an_unknown_key_is_refused(
    harness: Harness, bind: dict[str, Any], said: str
) -> None:
    events = await shown_by(harness, bind)
    assert not rendered(events) and said in result_of(events)


async def test_a_pointer_may_name_a_list_item(harness: Harness) -> None:
    bind = {"/0": {"ref": "r2", "table": "regions", "columns": ["region"]}}
    (shown,) = rendered(await shown_by(harness, bind))
    assert shown["view"][0] == [["EU"], ["US"]] and len(shown["view"]) == 3
    events = await shown_by(harness, {"/7": {"ref": "r2", "table": "regions"}}, name="surf2")
    assert "binding /7: no such place in the view" in result_of(events)


async def test_a_view_is_an_activity_its_id_names_a_later_view_of_that_id_replaces(
    harness: Harness,
) -> None:
    """A view is AG-UI's own addressable activity, and only that: an ``ACTIVITY_SNAPSHOT``
    whose ``messageId`` is the view's id, ``replace`` set — so a later view of that id
    replaces it on screen. Its members are the 1.0 schema's alone (no thread or run on an
    activity)."""
    events = await shown_by(harness, BIND, calls=2)
    first, second = activities(events)
    assert first["messageId"] == second["messageId"] == first["content"]["view_id"]
    assert set(first) == {"type", "timestamp", "messageId", "activityType", "content", "replace"}
    assert first["type"] == "ACTIVITY_SNAPSHOT" and first["replace"] is True
    assert not [e for e in events if e.get("name") == "render"]  # one carrier


def test_a_render_event_reaches_an_a2a_caller_as_data() -> None:
    from trellis.contracts import AgentExecutionContext, RunEvent, RunEventType
    from trellis.harness.a2a.translate import update_for, values

    context = AgentExecutionContext.create(tenant_id="t", agent_id="a", agent_run_id="run_1")
    view = {"view_id": "view_1", "component": "kpi-card", "data": {"value": {"total": 2}}}
    event = RunEvent.of(context, RunEventType.CUSTOM, 0, data={"name": "render", "view": view})
    update = update_for(event)
    assert update is not None
    assert values(update.parts) == [{"event": "CUSTOM", "name": "render", "view": view}]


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


ORDERS_TABLE = {"ref": "r1", "table": "orders"}


def nested(depth: int) -> dict[str, Any]:
    view: dict[str, Any] = {"leaf": True}
    for _ in range(depth):
        view = {"box": [view]}
    return view


def marker(view: Any = None, **made: Any) -> dict[str, Any]:
    return {VIEW_KEY: {"view": copy.deepcopy(MESSAGES) if view is None else view, **made}}


@pytest.mark.parametrize(
    ("made", "said"),
    [
        (marker(bind={"rows": {"ref": "r1"}}), "binding rows: an object naming its ref and table"),
        (marker(bind={"rows": {"ref": 1, "table": "orders"}}), "binding rows: an object naming its ref"),
        (marker(bind=["r1"]), "bind is an object of bindings"),
        (marker(bind="r1"), "bind is an object of bindings"),
        (marker(bind={"rows": {**ORDERS_TABLE, "where": [["region", "eq"]]}}),
         "binding rows: where is a list of [column, operator, value]"),
        (marker(bind={"rows": {**ORDERS_TABLE, "where": "region=EU"}}), "binding rows: where is a list"),
        (marker(bind={"rows": {**ORDERS_TABLE, "limit": "abc"}}),
         "binding rows: limit is a whole number above 0"),
        (marker(bind={"rows": {**ORDERS_TABLE, "limit": 0}}), "binding rows: limit is a whole number"),
        (marker(bind={"rows": {**ORDERS_TABLE, "sort": [1]}}), "binding rows: sort is a list of column names"),
        (marker(bind={"rows": {**ORDERS_TABLE, "columns": "id"}}), "binding rows: columns is a list"),
        (marker(nested(64), bind={}), "a view nests at most 64 levels deep"),
        (marker([{"c": 1}] * 10_001, bind={}), "a view holds at most 10000 objects and lists"),
        (marker(bind={}, x=1), "an opaque view has view and bind only: unknown key x"),
    ],
)  # fmt: skip
async def test_a_malformed_view_is_a_tool_error_naming_its_part(
    harness: Harness, made: dict[str, Any], said: str
) -> None:
    """Every check of a view's bindings and size names the part it refuses; the run goes on."""

    @tool(side_effects="read")
    def compose_view() -> Any:
        """Compose a view of the regions on the user's screen."""
        return copy.deepcopy(made)

    agent = harness.wrap(ReAct("x", PlannedChat([("compose_view", {})]), tools=[compose_view]),
                         id="malformed")  # fmt: skip
    events = await chat(agent)
    assert not rendered(events) and said in result_of(events), result_of(events)
    assert events[-1]["outcome"]["type"] == "success"
