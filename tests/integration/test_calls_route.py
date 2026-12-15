"""The calls route: an event on what a UI tool's call put on the screen (its own arguments,
data references in them: ``POST {path}/runs/{run}/calls/{call}/actions/{tool}``) becomes one
call of the agent's tool with the arguments the front end gives, made by a turn of the run's
conversation with no model step, through the same decision point as every call: policy,
hooks, approval (a write asks first; a rejected one changes nothing), budgets. Only the run's
own user, a call that put stored rows on its screen, a tool the turn's agent has. The
stored-result readers are stood in for (``tests/support/shown.py``)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.planned import PlannedChat
from tests.support.shown import Stored
from tests.support.stored_results import PATH, RESULTS
from trellis import Harness, ReAct, Settings, tool
from trellis.harness.agui.sse import decode

done: list[tuple[str, Any]] = []
REFERENCE = {"trellis/rows": {"ref": "r2", "table": "regions"}}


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


@tool(side_effects="read")
def render_ui(payload: dict[str, Any]) -> str:
    """Render a payload of the UI service's own on the user's screen."""
    return "rendered"


class Front:
    """A chat front end of user ``u1``: the run that rendered, and its calls route."""

    def __init__(self, harness: Harness, model: PlannedChat) -> None:
        self.model = model
        app = FastAPI()
        tools = [render_ui, review_region, finalize_region, review_rows]
        agent = harness.wrap(ReAct("You plan.", model, tools=tools), id="planner")

        def user_of(request: Request) -> str:
            return request.headers.get("x-user", "")

        agent.serve_chat(app, path=PATH, identity=user_of)
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://a", headers={"x-user": "u1"}
        )

    async def run(self) -> tuple[str, str, str]:
        """The run, the id of its UI tool's call, and that of a call that rendered no rows."""
        body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "plan"}]}
        events = [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]
        ui, plain = [e["toolCallId"] for e in events if e["type"] == "TOOL_CALL_START"]
        return events[-1]["runId"], ui, plain

    async def call(self, run: str, call: str, tool: str, args: Any, **kw: Any) -> httpx.Response:
        route = f"{PATH}/runs/{run}/calls/{call}/actions/{tool}"
        return await self.http.post(route, json={"args": args}, **kw)

    async def resume(self, interrupt: str, payload: Any) -> list[dict[str, Any]]:
        body = {"threadId": "t1", "messages": [],
                "resume": [{"interruptId": interrupt, "payload": payload}]}  # fmt: skip
        return [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]


def events_of(response: httpx.Response) -> list[dict[str, Any]]:
    assert response.status_code == 200, response.text
    return [e for _, e in decode(response.text)]


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    Stored(None, RESULTS).install(monkeypatch)
    done.clear()


PLAN = [
    ("render_ui", {"payload": {"rows": REFERENCE}}),
    ("review_region", {"region": "US", "total": 1, "note": "n"}),
]
REVIEW = {"region": "EU", "total": 3600, "note": "checked"}


@pytest.fixture
async def front(tmp_path: Path) -> AsyncIterator[Front]:
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        made = Front(h, PlannedChat(PLAN))
        yield made
        await made.http.aclose()


async def test_an_event_is_one_governed_call_by_the_call_that_rendered_the_rows(
    front: Front,
) -> None:
    run, ui, plain = await front.run()
    done.clear()
    asked = len(front.model.requests)
    events = events_of(await front.call(run, ui, "review_region", REVIEW))
    refused = [
        await front.call(run, ui, "review_region", REVIEW, headers={"x-user": "u2"}),  # another's
        await front.call(run, plain, "review_region", REVIEW),  # a call that rendered no rows
        await front.call(run, "call_nope", "review_region", REVIEW),
    ]
    assert done == [("review", ("EU", 3600, "checked"))]
    assert len(front.model.requests) == asked  # no model step
    (start,) = [e for e in events if e["type"] == "TOOL_CALL_START"]
    assert start["toolCallName"] == "review_region" and events[-1]["result"] == "EU reviewed"
    assert events[-1]["outcome"]["type"] == "success" and events[-1]["runId"] != run
    assert [r.status_code for r in refused] == [404, 404, 404]


async def test_a_write_asks_first_and_a_rejected_one_changes_nothing(front: Front) -> None:
    run, ui, _ = await front.run()
    done.clear()
    paused = events_of(await front.call(run, ui, "finalize_region", {"region": "EU"}))
    (approval,) = paused[-1]["outcome"]["interrupts"]
    assert approval["reason"] == "approval"
    assert approval["metadata"]["tool_call"]["tool"] == "finalize_region"
    assert approval["metadata"]["tool_call"]["args"] == {"region": "EU"}
    assert done == []
    rejected = await front.resume(approval["id"], False)
    assert rejected[-1]["outcome"]["type"] == "success" and done == []
    paused = events_of(await front.call(run, ui, "finalize_region", {"region": "EU"}))
    (approval,) = paused[-1]["outcome"]["interrupts"]
    asked = len(front.model.requests)
    approved = await front.resume(approval["id"], True)
    assert len(front.model.requests) == asked  # still the call's turn: no model step
    assert done == [("finalize", "EU")] and approved[-1]["result"] == "EU finalized"


async def test_a_data_reference_in_its_arguments_is_decided_as_given_and_run_with_its_rows(
    front: Front,
) -> None:
    run, ui, _ = await front.run()
    done.clear()
    rows = {"trellis/rows": {"ref": "r2", "table": "regions", "where": [["region", "eq", "EU"]]}}
    events = events_of(await front.call(run, ui, "review_rows", {"rows": rows}))
    assert done == [("rows", [{"region": "EU", "total": 3600}])]
    assert events[-1]["outcome"]["type"] == "success" and events[-1]["result"] == "1 rows reviewed"


async def test_a_tool_the_agent_has_no_more_ends_the_turn_with_an_error_naming_it(
    front: Front, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.harness.tools import actions

    run, ui, _ = await front.run()
    done.clear()
    original = actions.turn

    async def gone(runtime: Any) -> Any:
        runtime.toolbox.pop("review_region")
        return await original(runtime)

    monkeypatch.setattr(actions, "turn", gone)
    events = events_of(await front.call(run, ui, "review_region", REVIEW))
    assert events[-1]["type"] == "RUN_ERROR"
    assert "action review_region: no tool review_region in this run" in events[-1]["message"]
    assert done == []
