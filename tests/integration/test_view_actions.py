"""Actions on a shown view (``tools/actions.py``): an event on a component, sent to ``POST
{path}/runs/{run}/views/{view}/actions/{name}``, becomes one governed call of the agent's tool
— its arguments filled from the event — made by a turn of the run's conversation with no model
step; a write asks first, a rejected one changes nothing; a call that succeeds shows the target
view again under its id. Only the run's own user. The stored-result readers are stood in for
(``tests/support/shown.py``); the UI service is an app of the test's own."""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.integration.test_show import RESULTS, ui_service
from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from trellis import Harness, ReAct, Settings, tool
from trellis.harness.agui.sse import decode

PATH = "/chat"
CATALOG = [{"name": "Board", "props_schema": {"type": "object"}},
           {"name": "Card", "props_schema": {"type": "object"}}]  # fmt: skip
REVIEW = {"tool": "review_region",
          "args": {"region": "{{row.region}}", "total": "{{ row.total }}",
                   "note": "review {{row.region}} at {{row.total}}"}}  # fmt: skip
FINALIZE = {"tool": "finalize_region", "args": {"region": "{{row.region}}"}, "target": "board"}
VIEW = {
    "view_id": "board",
    "component": "Board",
    "bind": {"rows": {"ref": "r2", "table": "regions", "limit": 1}},
    "children": [
        {
            "component": "Card",
            "actions": {"review": REVIEW, "finalize": FINALIZE},
            "bind": {"region": {"ref": "r2", "table": "regions", "columns": ["region"]}},
        }
    ],
}
ROW = {"row": {"region": "EU", "total": 3600}}

done: list[tuple[str, Any]] = []


@tool(side_effects="read")
async def review_region(region: str, total: int, note: str) -> str:
    """Review a region's plan."""
    done.append(("review", (region, total, note)))
    return f"{region} reviewed"


@tool(side_effects="irreversible")
async def finalize_region(region: str) -> str:
    """Finalize a region's plan."""
    done.append(("finalize", region))
    return f"{region} finalized"


@tool(side_effects="read")
async def review_rows(rows: list[Any]) -> str:
    """Review the given rows of a region."""
    done.append(("rows", rows))
    return f"{len(rows)} rows reviewed"


class Chat:
    def __init__(
        self, harness: Harness, model: PlannedChat, *, id: str = "planner", more: Any = ()
    ) -> None:
        self.model = model
        app = FastAPI()
        given = [review_region, finalize_region, review_rows, *more]
        react = ReAct("You plan.", model, tools=given)

        def user_of(request: Request) -> str:
            return request.headers.get("x-user", "")

        harness.wrap(react, id=id).serve_chat(app, path=PATH, identity=user_of)
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://a", headers={"x-user": "u1"}
        )

    async def show(self) -> str:
        body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "plan"}]}
        events = [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]
        assert events[-1]["type"] == "RUN_FINISHED", events[-1]
        return str(events[-1]["runId"])

    async def act(self, run_id: str, name: str, event: Any = ROW, **kw: Any) -> httpx.Response:
        route = f"{PATH}/runs/{run_id}/views/board/actions/{name}"
        return await self.http.post(route, json={"event": event}, **kw)

    async def resume(self, interrupt: str, payload: Any, **more: Any) -> list[dict[str, Any]]:
        body = {"threadId": "t1", "messages": [],
                "resume": [{"interruptId": interrupt, "payload": payload}], **more}  # fmt: skip
        return [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    Stored(None, RESULTS).install(monkeypatch)
    done.clear()


@pytest.fixture
async def chat(tmp_path: Path) -> AsyncIterator[Chat]:
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        h.ui = ui_service(CATALOG, VIEW, [])
        made = Chat(h, PlannedChat([("show", {"intent": "plans", "results": ["r2"]})]))
        yield made
        await made.http.aclose()


def events_of(response: httpx.Response) -> list[dict[str, Any]]:
    assert response.status_code == 200, response.text
    return [e for _, e in decode(response.text)]


def views(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("activityType") == "trellis.view"]


async def test_a_read_action_is_one_governed_call_and_shows_its_view_again(chat: Chat) -> None:
    shown_by = await chat.show()
    asked = len(chat.model.requests)
    events = events_of(await chat.act(shown_by, "review"))
    assert done == [("review", ("EU", 3600, "review EU at 3600"))]  # a number stays one
    (start,) = [e for e in events if e["type"] == "TOOL_CALL_START"]
    assert start["toolCallName"] == "review_region"
    (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert result["content"] == "EU reviewed"
    (again,) = views(events)
    assert again["messageId"] == "board" and again["content"]["data"]["rows"]["total"] == 2
    kinds = [e["type"] for e in events]
    assert kinds.index("TOOL_CALL_RESULT") < kinds.index("ACTIVITY_SNAPSHOT")
    finished = events[-1]
    assert finished["type"] == "RUN_FINISHED" and finished["outcome"]["type"] == "success"
    assert finished["result"] == "EU reviewed"
    assert finished["threadId"] == "t1" and finished["runId"] != shown_by  # a turn of the chat
    assert len(chat.model.requests) == asked  # no model step
    # the view shown again is kept by the action's turn too: an action from it works there
    events = events_of(await chat.act(finished["runId"], "review"))
    assert events[-1]["outcome"]["type"] == "success" and len(done) == 2


async def test_a_write_asks_first_and_a_rejected_one_changes_nothing(chat: Chat) -> None:
    shown_by = await chat.show()
    paused = events_of(await chat.act(shown_by, "finalize"))
    (approval,) = paused[-1]["outcome"]["interrupts"]
    assert approval["reason"] == "approval"
    assert approval["metadata"]["tool_call"]["tool"] == "finalize_region"
    assert approval["metadata"]["tool_call"]["args"] == {"region": "EU"}
    assert done == []
    rejected = await chat.resume(approval["id"], False)
    assert rejected[-1]["outcome"]["type"] == "success" and done == [] and not views(rejected)
    paused = events_of(await chat.act(shown_by, "finalize"))
    (approval,) = paused[-1]["outcome"]["interrupts"]
    asked = len(chat.model.requests)
    approved = await chat.resume(approval["id"], True, state={"plan": "base"})  # the app's state
    assert len(chat.model.requests) == asked  # still the action's turn: no model step
    assert done == [("finalize", "EU")] and approved[-1]["result"] == "EU finalized"
    assert [v["messageId"] for v in views(approved)] == ["board"]  # its target, shown again


@pytest.mark.parametrize(
    ("asked", "status", "said"),
    [
        ({"headers": {"x-user": "u2"}}, 404, "no run"),
        ({"name": "purge"}, 404, "no action purge on view board"),
        ({"event": {}}, 422, "action review: the event carries no row.region"),
        ({"event": {"row": {"region": "EU", "total": "many"}}}, 422, "total"),
    ],
)
async def test_an_action_is_refused_naming_what(
    chat: Chat, asked: dict[str, Any], status: int, said: str
) -> None:
    shown_by = await chat.show()
    name = asked.pop("name", "review")
    event = asked.pop("event", ROW)
    refused = await chat.act(shown_by, name, event, **asked)
    assert refused.status_code == status and said in refused.json()["detail"], refused.text
    unknown = await chat.http.post(f"{PATH}/runs/{shown_by}/views/nope/actions/review", json={})
    assert unknown.status_code == 404
    assert done == []


@pytest.mark.parametrize(
    ("actions", "said"),
    [
        ({"x": {"tool": "nope"}}, "action x: no tool nope in this run"),
        ({"x": {"tool": "review_region", "colour": 1}}, "action x: colour: Extra inputs"),
        ("x", "actions of board: an object of actions by event name"),
    ],
)
async def test_a_view_whose_actions_cannot_be_made_is_a_tool_error(
    tmp_path: Path, actions: Any, said: str
) -> None:
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        h.ui = ui_service(CATALOG, {**VIEW, "actions": actions}, [])
        chat = Chat(h, PlannedChat([("show", {"intent": "plans", "results": ["r2"]})]))
        await chat.show()
        assert said in json.dumps(chat.model.requests[-1])
        await chat.http.aclose()


async def test_an_action_declared_twice_differently_is_refused_and_a_view_without_keeps_nothing(
    tmp_path: Path,
) -> None:
    files = tmp_path / "files"
    twice = {**VIEW, "actions": {"review": FINALIZE}}
    async with Harness(config=Settings(files_url=files.as_uri())) as h:
        for n, (view, said) in enumerate(
            ((twice, "action review is declared twice, differently"),
             ({"component": "Board"}, "Shown Board"))
        ):  # fmt: skip
            h.ui = ui_service(CATALOG, view, [])
            model = PlannedChat([("show", {"intent": "plans", "results": ["r2"]})])
            chat = Chat(h, model, id=f"planner{n}")
            await chat.show()
            assert said in json.dumps(model.requests[-1])
            await chat.http.aclose()
    assert not files.exists()  # nothing kept: no view declared an action


async def test_a_target_not_kept_or_not_shown_now_is_a_warning_and_the_call_stands(
    chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.harness.tools import actions

    shown_by = await chat.show()
    elsewhere = {**FINALIZE, "tool": "review_region", "args": REVIEW["args"], "target": "chart"}
    original = actions.kept

    async def with_target(*args: Any) -> Any:
        found = await original(*args)
        if found is not None:
            found["actions"]["review"] = elsewhere
        return found

    monkeypatch.setattr(actions, "kept", with_target)
    events = events_of(await chat.act(shown_by, "review"))
    warned = [e for e in events if e.get("name") == "warning"]
    assert warned and "no view chart of run" in warned[0]["value"]["message"]
    assert events[-1]["result"] == "EU reviewed" and not views(events)
    Stored("other-run", RESULTS).install(monkeypatch)  # its results read no more
    monkeypatch.setattr(actions, "kept", original)
    events = events_of(await chat.act(shown_by, "review"))
    warned = [e for e in events if e.get("name") == "warning"]
    assert "view board not shown again: no stored result r2" in warned[0]["value"]["message"]
    assert events[-1]["result"] == "EU reviewed"


async def test_a_tool_the_agent_has_no_more_ends_the_turn_with_an_error_naming_it(
    chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.harness.tools import actions

    shown_by = await chat.show()
    original = actions.turn

    async def gone(runtime: Any) -> Any:
        runtime.toolbox.pop("review_region")
        return await original(runtime)

    monkeypatch.setattr(actions, "turn", gone)
    events = events_of(await chat.act(shown_by, "review"))
    assert events[-1]["type"] == "RUN_ERROR"
    assert "action review: no tool review_region in this run" in events[-1]["message"]
    assert done == []


def test_an_argument_template_is_filled_from_the_event_at_any_depth() -> None:
    from trellis.harness.tools.actions import filled

    template = {"ids": ["{{row.id}}", 3], "keep": None, "say": "for {{who}}", "on": True}
    event = {"row": {"id": 7}, "who": "Ann"}
    assert filled(template, event) == {"ids": [7, 3], "keep": None, "say": "for Ann", "on": True}


async def test_an_actions_data_reference_is_decided_as_declared_and_run_with_its_rows(
    tmp_path: Path,
) -> None:
    where = [["region", "eq", "{{row.region}}"]]
    rows = {"trellis/rows": {"ref": "r2", "table": "regions", "where": where}}
    action = {"tool": "review_rows", "args": {"rows": rows}}
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        h.ui = ui_service(CATALOG, {**VIEW, "actions": {"rows": action}}, [])
        chat = Chat(h, PlannedChat([("show", {"intent": "plans", "results": ["r2"]})]))
        events = events_of(await chat.act(await chat.show(), "rows"))
        await chat.http.aclose()
    assert done == [("rows", [{"region": "EU", "total": 3600}])]
    (start,) = [e for e in events if e["type"] == "TOOL_CALL_START"]
    assert events[-1]["outcome"]["type"] == "success" and events[-1]["result"] == "1 rows reviewed"
    assert start["toolCallName"] == "review_rows"


#: a UI tool of the company's: its view in its result, bound to a stored table, with an action
TOOL_VIEW = {"trellis/view": {"view": {"rows": []}, "actions": {"review": REVIEW},
                              "bind": {"/rows": {"ref": "r2", "table": "regions"}}}}  # fmt: skip


@tool(side_effects="read")
def compose_board() -> Any:
    """Compose the plans board on the user's screen."""
    return copy.deepcopy(TOOL_VIEW)


@tool(side_effects="read")
def render_ui(payload: dict[str, Any]) -> str:
    """Render a payload of the UI service's own on the user's screen."""
    return "rendered"


async def test_a_view_in_a_tools_result_declares_actions_the_route_makes(tmp_path: Path) -> None:
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        chat = Chat(h, PlannedChat([("compose_board", {})]), more=[compose_board])
        body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "plan"}]}
        first = [e for _, e in decode((await chat.http.post(f"{PATH}/run", json=body)).text)]
        (shown,) = views(first)
        view_id = shown["messageId"]
        route = f"{PATH}/runs/{first[-1]['runId']}/views/{view_id}/actions/review"
        events = events_of(await chat.http.post(route, json={"event": ROW}))
        other = await chat.http.post(route, json={"event": ROW}, headers={"x-user": "u2"})
        await chat.http.aclose()
    assert shown["content"]["actions"] == {"review": REVIEW}
    assert done == [("review", ("EU", 3600, "review EU at 3600"))]
    (again,) = views(events)
    assert again["messageId"] == view_id and again["content"]["view"]["rows"][0] == ["EU", 3600]
    assert events[-1]["outcome"]["type"] == "success" and other.status_code == 404


async def test_a_ui_calls_event_is_a_governed_call_through_the_call_route(tmp_path: Path) -> None:
    """A payload the harness does not know as a view (a UI tool's own arguments, data
    references in them): its events reach a tool of the agent's by the call that rendered
    it, as one governed call of a turn of the conversation — the run's own user only, a call
    that put stored rows on its screen only."""
    payload = {"payload": {"rows": {"trellis/rows": {"ref": "r2", "table": "regions"}}}}
    plan = [("render_ui", payload), ("review_region", {"region": "US", "total": 1, "note": "n"})]
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        chat = Chat(h, PlannedChat(plan), more=[render_ui])
        body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "plan"}]}
        first = [e for _, e in decode((await chat.http.post(f"{PATH}/run", json=body)).text)]
        ui, plain = [e["toolCallId"] for e in first if e["type"] == "TOOL_CALL_START"]
        run = first[-1]["runId"]
        done.clear()

        async def made(call: str, tool: str, args: Any, **kw: Any) -> httpx.Response:
            route = f"{PATH}/runs/{run}/calls/{call}/actions/{tool}"
            return await chat.http.post(route, json={"args": args}, **kw)

        review = {"region": "EU", "total": 3600, "note": "checked"}
        events = events_of(await made(ui, "review_region", review))
        refused = [
            await made(ui, "review_region", review, headers={"x-user": "u2"}),  # another's
            await made(plain, "review_region", review),  # a call that rendered no rows
            await made("call_nope", "review_region", review),
        ]
        paused = events_of(await made(ui, "finalize_region", {"region": "EU"}))
        await chat.http.aclose()
    assert done == [("review", ("EU", 3600, "checked"))]
    (start,) = [e for e in events if e["type"] == "TOOL_CALL_START"]
    assert start["toolCallName"] == "review_region" and events[-1]["result"] == "EU reviewed"
    assert events[-1]["outcome"]["type"] == "success" and events[-1]["runId"] != run
    assert [r.status_code for r in refused] == [404, 404, 404]
    (approval,) = paused[-1]["outcome"]["interrupts"]  # a write asks first, as any call
    assert approval["metadata"]["tool_call"]["tool"] == "finalize_region"
