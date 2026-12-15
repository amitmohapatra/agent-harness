"""``show``'s views checked before anything is shown: a malformed ``bind``, a binding of the
wrong types, a view too deep or too large, a pointer to the harness's own part of a node and
a malformed catalog are each a ``BadView`` naming the part (a tool error the model reads),
never a crash. A UI service's opaque view (``{"view": <its own payload>, "bind": {...}}``,
A2UI-shaped here) needs no catalog: one with an empty catalog, or none (``404``), is shown.

The stored-result readers are stood in for (``tests/support/shown.py``)."""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.integration.test_show import REGIONS, RESULTS, SHOW, chat, rendered, result_of
from tests.support.mcp_ui_server import MESSAGES
from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from trellis import Harness, ReAct, Settings
from trellis.harness.clients.ui import UIService
from trellis.harness.tools.bound import MAX_DEPTH, MAX_NODES

NO_CATALOG = object()


def service(view: Any, catalog: Any = NO_CATALOG, seen: list[Any] | None = None) -> UIService:
    """A UI service composing ``view``, serving ``catalog`` (none: ``404``)."""
    app = FastAPI()
    if catalog is not NO_CATALOG:

        @app.get("/catalog")
        async def listed() -> Any:
            return catalog

    @app.post("/compose")
    async def compose(request: Request) -> Any:
        (seen if seen is not None else []).append(await request.json())
        return view

    return UIService("http://ui", transport=httpx.ASGITransport(app=app))


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    async with Harness(config=Settings()) as h:
        yield h


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    Stored(None, RESULTS).install(monkeypatch)


async def shown_by(harness: Harness, ui: UIService, id: str = "reports") -> list[dict[str, Any]]:
    harness.ui = ui
    return await chat(harness.wrap(ReAct("You report.", PlannedChat([SHOW])), id=id))


def table(bind: Any, **more: Any) -> dict[str, Any]:
    return {"component": "DataTable", "bind": bind, **more}


def nested(depth: int) -> dict[str, Any]:
    view: dict[str, Any] = {"component": "leaf"}
    for _ in range(depth):
        view = {"component": "box", "children": [view]}
    return view


ORDERS = {"ref": "r1", "table": "orders"}


@pytest.mark.parametrize(
    ("view", "said"),
    [
        (table({"rows": {"ref": "r1"}}), "binding rows: an object naming its ref and table"),
        (table({"rows": {"ref": 1, "table": "orders"}}), "binding rows: an object naming its ref"),
        (table(["r1"]), "bind is an object of bindings"),
        (table("r1"), "bind is an object of bindings"),
        (table({"rows": {**ORDERS, "where": [["region", "eq"]]}}),
         "binding rows: where is a list of [column, operator, value]"),
        (table({"rows": {**ORDERS, "where": "region=EU"}}), "binding rows: where is a list"),
        (table({"rows": {**ORDERS, "limit": "abc"}}), "binding rows: limit is a whole number above 0"),
        (table({"rows": {**ORDERS, "limit": 0}}), "binding rows: limit is a whole number"),
        (table({"rows": {**ORDERS, "sort": [1]}}), "binding rows: sort is a list of column names"),
        (table({"rows": {**ORDERS, "columns": "id"}}), "binding rows: columns is a list"),
        (table({"rows": {**ORDERS, "rows": 2}}), "binding rows: rows is arrays or objects"),
        (table({}, children="x"), "DataTable: children is a list of views"),
        (table({}, children=[1]), "a view is an object naming its component"),
        (nested(MAX_DEPTH), f"a view nests at most {MAX_DEPTH} levels deep"),
        (table({}, children=[{"component": "c"}] * (MAX_NODES + 1)),
         f"a view holds at most {MAX_NODES} objects and lists"),
        (table({"/bind": ORDERS}), "binding /bind: names the harness's own part of the view"),
        (table({"/component": ORDERS}), "binding /component: names the harness's own part"),
        (table({"/": ORDERS}), "binding /: names the harness's own part of the view"),
        ({"view": MESSAGES, "bind": {"/9/x": ORDERS}}, "binding /9/x: no such place in the view"),
        ({"view": MESSAGES, "bind": [1]}, "bind is an object of bindings"),
        ({"view": MESSAGES, "x": 1}, "an opaque view has view and bind only: unknown key x"),
    ],
)  # fmt: skip
async def test_a_malformed_view_is_a_bad_view_naming_its_part(
    harness: Harness, view: Any, said: str
) -> None:
    events = await shown_by(harness, service(view))  # no catalog: nothing but the view checked
    assert not rendered(events) and f"show failed: {said}" in result_of(events)
    assert events[-1]["outcome"]["type"] == "success"


@pytest.mark.parametrize("catalog", [{"DataTable": {}}, [{"props_schema": {}}], ["DataTable"]])
async def test_a_malformed_catalog_is_a_bad_view(harness: Harness, catalog: Any) -> None:
    events = await shown_by(harness, service(table({}), catalog))
    said = "the UI service's catalog is not a list of named components"
    assert not rendered(events) and said in result_of(events)


async def test_a_view_within_the_bounds_is_shown(harness: Harness) -> None:
    events = await shown_by(harness, service(nested(MAX_DEPTH // 2 - 1)))
    assert len(rendered(events)) == 1


POINTER = "/2/updateDataModel/value/regions"
OPAQUE = {
    "view": MESSAGES,
    "bind": {POINTER: {"ref": "r2", "table": "regions", "rows": "objects"},
             "orders": {"ref": "r1", "table": "orders", "sort": ["-total"], "limit": 2}},
}  # fmt: skip


@pytest.mark.parametrize("catalog", [NO_CATALOG, [], [{"name": "DataTable"}]])
async def test_a_ui_services_opaque_view_is_filled_by_pointer_whatever_its_catalog(
    harness: Harness, catalog: Any
) -> None:
    """``/compose`` answers ``{"view", "bind"}`` — no ``component``: the payload is the
    service's own (A2UI here), no node of it is looked up in a catalog."""
    composed: list[Any] = []
    events = await shown_by(harness, service(OPAQUE, catalog, composed))
    (shown,) = rendered(events)
    assert shown["view"][2]["updateDataModel"]["value"]["regions"] == REGIONS
    assert shown["data"]["orders"]["total"] == 120 and shown["bind"] == OPAQUE["bind"]
    filled = copy.deepcopy(shown["view"])
    filled[2]["updateDataModel"]["value"]["regions"] = []
    assert filled == MESSAGES and composed[0]["intent"] == "orders by region"
    said = result_of(events)
    assert (
        said
        == f"Shown {shown['view_id']}; {POINTER}: regions of r2, 2 rows; orders: orders of r1, 120 rows"
    )


async def test_a_tree_view_with_no_catalog_is_not_checked_against_one(harness: Harness) -> None:
    events = await shown_by(harness, service(table({"rows": ORDERS}, props={"any": 1})))
    (shown,) = rendered(events)
    assert shown["component"] == "DataTable" and shown["data"]["rows"]["total"] == 120


async def test_a_catalog_the_service_fails_to_serve_is_a_typed_error(harness: Harness) -> None:
    app = FastAPI()

    @app.get("/catalog")
    async def broken() -> Any:
        raise RuntimeError("down")

    ui = UIService("http://ui", transport=httpx.ASGITransport(app=app, raise_app_exceptions=False))
    said = result_of(await shown_by(harness, ui))
    assert "the UI service at http://ui did not answer /catalog: HTTPStatusError" in said


DEEP = '{"component": "box", "children": [' * 5_000 + "{}" + "]}" * 5_000


async def test_a_view_deeper_than_json_is_read_is_a_bad_view(
    harness: Harness, tmp_path: Any
) -> None:
    """A ``/compose`` answer or a skill's template nested past what JSON is read to (a
    ``RecursionError`` where it is parsed) is a ``BadView``, not a crash."""
    from fastapi.responses import Response

    from trellis import skills

    app = FastAPI()

    @app.post("/compose")
    async def compose() -> Any:
        return Response(DEEP, media_type="application/json")

    ui = UIService("http://ui", transport=httpx.ASGITransport(app=app))
    said = result_of(await shown_by(harness, ui))
    assert "show failed: the UI service's answer to /compose nests too deep to read" in said
    folder = tmp_path / "deep" / "views"
    folder.mkdir(parents=True)
    (folder.parent / "SKILL.md").write_text("---\nname: deep\ndescription: Deep.\n---\nx")
    (folder / "v.json").write_text(DEEP)
    plan = [("show", {"template": "deep/views/v.json", "results": ["r1"]})]
    harness.ui = None
    agent = harness.wrap(
        ReAct("x", PlannedChat(plan), skills=skills.directory(tmp_path)), id="deep-template"
    )
    said = result_of(await chat(agent))
    assert f"show failed: a view nests at most {MAX_DEPTH} levels deep" in said
