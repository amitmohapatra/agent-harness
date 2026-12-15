"""Actions on a shown view (``tools/actions.py``): an event on a component, sent to ``POST
{path}/runs/{run}/views/{view}/actions/{name}``, becomes one governed call of the agent's tool
— its arguments filled from the event — made by a turn of the run's conversation with no model
step; a write asks first, a rejected one changes nothing; a call that succeeds shows the target
view again under its id. Only the run's own user. The stored-result readers are stood in for
(``tests/support/shown.py``); the UI service is an app of the test's own."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from tests.support.viewed import RESULTS
from trellis import Harness, ReAct, Settings, tool
from trellis.harness.agui.sse import decode

PATH = "/chat"
REVIEW = {"tool": "review_region",
          "args": {"region": "{{row.region}}", "total": "{{ row.total }}",
                   "note": "review {{row.region}} at {{row.total}}"}}  # fmt: skip
FINALIZE = {"tool": "finalize_region", "args": {"region": "{{row.region}}"}, "target": "board"}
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


def events_of(response: httpx.Response) -> list[dict[str, Any]]:
    assert response.status_code == 200, response.text
    return [e for _, e in decode(response.text)]


def views(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("activityType") == "trellis.view"]


def test_an_argument_template_is_filled_from_the_event_at_any_depth() -> None:
    from trellis.harness.tools.actions import filled

    template = {"ids": ["{{row.id}}", 3], "keep": None, "say": "for {{who}}", "on": True}
    event = {"row": {"id": 7}, "who": "Ann"}
    assert filled(template, event) == {"ids": [7, 3], "keep": None, "say": "for Ann", "on": True}


#: a UI tool of the company's: its view in its result, bound to a stored table, with an action
TOOL_VIEW = {"trellis/view": {"view": {"rows": []}, "actions": {"review": REVIEW},
                              "bind": {"/rows": {"ref": "r2", "table": "regions"}}}}  # fmt: skip


@tool(side_effects="read")
def compose_board() -> Any:
    """Compose the plans board on the user's screen."""
    return copy.deepcopy(TOOL_VIEW)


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
