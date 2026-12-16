"""The calls route: an event on what a UI tool's call put on the screen (its own arguments,
data references in them: ``POST {path}/runs/{run}/calls/{call}/actions/{tool}``) becomes one
call of the agent's tool with the arguments the front end gives, made by a turn of the run's
conversation with no model step, through the same decision point as every call: policy,
hooks, approval (a write asks first; a rejected one changes nothing), budgets. Only the run's
own user, a call that put stored rows on its screen, a tool the turn's agent has. The
stored-result readers are stood in for (``tests/support/shown.py``)."""

from __future__ import annotations

import asyncio
import json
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

    def __init__(
        self,
        harness: Harness,
        model: PlannedChat,
        more: list[Any] | None = None,
        window: int | None = None,
    ) -> None:
        self.model = model
        app = FastAPI()
        tools = [render_ui, review_region, finalize_region, review_rows, *(more or [])]
        react = ReAct("You plan.", model, tools=tools, context_window=window)
        agent = harness.wrap(react, id="planner")

        def user_of(request: Request) -> str:
            return request.headers.get("x-user", "")

        agent.serve_chat(app, path=PATH, identity=user_of)
        self.agent = agent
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


# --------------------------------------------------------------------------- double clicks
gate = asyncio.Event()
entered = asyncio.Event()


@tool(side_effects="write")
async def save_region(region: str) -> str:
    """Save a region's plan."""
    done.append(("save", region))
    entered.set()
    await gate.wait()  # held until the test lets it end: a call still running
    return f"{region} saved"


@pytest.fixture
async def clicks(tmp_path: Path) -> AsyncIterator[Front]:
    gate.clear()
    entered.clear()
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        made = Front(h, PlannedChat(PLAN), more=[save_region])
        yield made
        gate.set()
        await made.http.aclose()


async def raced(front: Front, run: str, ui: str, tool_name: str, args: Any, *, first: bool) -> Any:
    """The same click sent twice at once, in either order of arrival (``first``)."""
    one = front.call(run, ui, tool_name, args)
    two = front.call(run, ui, tool_name, args)
    got = await asyncio.gather(one, two) if first else (await asyncio.gather(two, one))[::-1]
    return sorted(got, key=lambda r: r.status_code)


@pytest.mark.parametrize("first", [True, False])
async def test_a_write_clicked_twice_at_once_asks_once_and_the_second_is_409(
    front: Front, first: bool
) -> None:
    """With no ``runId``, the same write by the same rendering call while the first waits for
    its approval is refused ``409`` naming that run: one approval, one write."""
    run, ui, _ = await front.run()
    done.clear()
    ok, refused = await raced(front, run, ui, "finalize_region", {"region": "EU"}, first=first)
    (asked,) = events_of(ok)[-1]["outcome"]["interrupts"]
    waiting = events_of(ok)[-1]["runId"]
    assert refused.status_code == 409 and waiting in refused.json()["detail"], refused.text
    await front.resume(asked["id"], True)
    assert done == [("finalize", "EU")]


async def test_a_write_allowed_for_the_conversation_and_clicked_twice_runs_once(
    clicks: Front,
) -> None:
    """Once a write is allowed for the conversation (``run``), its double click while the
    first still runs is refused ``409``: the write runs once, with no question."""
    run, ui, _ = await clicks.run()
    paused = events_of(await clicks.call(run, ui, "save_region", {"region": "EU"}))
    (asked,) = paused[-1]["outcome"]["interrupts"]
    gate.set()
    await clicks.resume(asked["id"], "run")
    gate.clear()
    done.clear()
    started = asyncio.create_task(clicks.call(run, ui, "save_region", {"region": "US"}))
    entered.clear()
    await entered.wait()
    again = await clicks.call(run, ui, "save_region", {"region": "US"})
    gate.set()
    ended = events_of(await started)
    assert again.status_code == 409 and ended[-1]["runId"] in again.json()["detail"], again.text
    assert ended[-1]["outcome"]["type"] == "success" and done == [("save", "US")]


@pytest.mark.parametrize("first", [True, False])
async def test_a_read_clicked_twice_at_once_runs_twice(front: Front, first: bool) -> None:
    run, ui, _ = await front.run()
    done.clear()
    both = await raced(front, run, ui, "review_region", REVIEW, first=first)
    assert [r.status_code for r in both] == [200, 200]
    assert done == [("review", ("EU", 3600, "checked"))] * 2


async def test_a_write_clicked_again_after_the_first_ended_is_a_new_call(front: Front) -> None:
    """The documented limit: with no ``runId``, a repeat after the first call ended is a new
    call (``docs/surfaces.md``: a front end sends a ``runId`` per click)."""
    run, ui, _ = await front.run()
    done.clear()
    for _ in range(2):
        paused = events_of(await front.call(run, ui, "finalize_region", {"region": "EU"}))
        (asked,) = paused[-1]["outcome"]["interrupts"]
        await front.resume(asked["id"], True)
    assert done == [("finalize", "EU")] * 2


async def test_a_click_with_a_run_id_runs_once_whatever_is_sent_again(front: Front) -> None:
    """A ``runId`` is the click's, as ``/run`` takes it: sent twice at once, one run and a
    ``422``; sent again after it ended, ``422``; the call runs once."""
    run, ui, _ = await front.run()
    done.clear()
    body = {"args": REVIEW, "runId": "click-1"}
    route = f"{PATH}/runs/{run}/calls/{ui}/actions/review_region"
    both = await asyncio.gather(
        front.http.post(route, json=body), front.http.post(route, json=body)
    )
    again = await front.http.post(route, json=body)
    assert sorted(r.status_code for r in both) == [200, 422] and again.status_code == 422
    (ran,) = [r for r in both if r.status_code == 200]
    assert events_of(ran)[-1]["runId"] == "click-1"
    assert done == [("review", ("EU", 3600, "checked"))]


async def test_a_click_that_starts_no_run_leaves_the_same_click_free(
    front: Front, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A click whose run is refused before it starts (agent-runs throttles it: ``429``) is no
    earlier click: the same write sent with it, at once or after, asks as a first one."""
    from trellis.harness.agent import Agent, Throttled

    run, ui, _ = await front.run()
    done.clear()
    opened, refused = Agent._opened, [True]

    async def throttled_once(self: Any, *args: Any, **kwargs: Any) -> Any:
        if refused.pop() if refused else False:
            await asyncio.sleep(0.01)  # the click sent with it waits on this one meanwhile
            raise Throttled("slow down", retry_after=1)
        return await opened(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "_opened", throttled_once)
    both = await raced(front, run, ui, "finalize_region", {"region": "EU"}, first=True)
    assert [r.status_code for r in both] == [200, 429], [r.text for r in both]
    assert events_of(both[0])[-1]["outcome"]["interrupts"][0]["reason"] == "approval"
    refused.append(True)
    later = await front.call(run, ui, "review_region", REVIEW)
    assert later.status_code == 429 and done == []


async def test_a_run_id_of_a_run_another_surface_served_is_refused(front: Front) -> None:
    """A ``runId`` the run store has already, though this surface never served it (another
    replica's), is ``422``: never started again under the caller's name."""
    run, ui, _ = await front.run()
    done.clear()
    app = FastAPI()
    front.agent.serve_chat(app, path=PATH, identity=lambda request: "u1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://b") as c:
        route = f"{PATH}/runs/{run}/calls/{ui}/actions/review_region"
        refused = await c.post(route, json={"args": REVIEW, "runId": run})
    assert refused.status_code == 422 and done == []


@pytest.mark.parametrize("window", [None, 128_000])
async def test_a_clicks_result_is_said_once_in_a_later_turns_replay(
    tmp_path: Path, window: int | None
) -> None:
    """HARNESS-1: a click's turn answers with its call's output (what the front end shows), and
    its steps hold that call and its result: a later turn's replay says the result once — in
    the steps list (no window known: questions and answers replayed), or in the call's result
    (a window known: the turns this process kept replayed whole) — never again as an answer
    that repeats it (a 63,159-character answer beside a tool message replayed cut to 2,000).
    The front end's answer is unchanged."""
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        front = Front(h, PlannedChat(PLAN), window=window)
        await _said_once(front)
        await front.http.aclose()


async def _said_once(front: Front) -> None:
    run, ui, _ = await front.run()
    events = events_of(await front.call(run, ui, "review_region", REVIEW))
    assert events[-1]["result"] == "EU reviewed"
    body = {"threadId": "t1", "messages": [{"id": "m2", "role": "user", "content": "and now?"}]}
    await front.http.post(f"{PATH}/run", json=body)
    sent = json.dumps(front.model.requests[-1]["messages"])
    assert sent.count("EU reviewed") == 1, sent
