"""A call's id on the run's stream (``TOOL_CALL_START``'s ``toolCallId``): its framework's,
else what the call is and which of its kind (``bridge._called``, ``Replay.stream_id``) — a
failed call counted too, so the same call made again after a failure is a call of its own
(H19), and a run with no failed call streams the ids it always did."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.adapters import ARMS, BUILDERS, options_of
from tests.support.arm import arm
from tests.support.shown import Stored
from tests.support.stored_results import RESULTS
from trellis import Harness, Settings, tool
from trellis.contracts import RunEventType, RunStatus
from trellis.harness.agui.sse import decode
from trellis.harness.identity import Identity as RunIdentity
from trellis.harness.tools import actions

PATH = "/chat"
#: The ids each arm streams for ``look(tides)``, ``look(tides)``, ``look(seas)`` that all
#: succeed, ``RUN`` for the run's id: as main streamed them before H19's fix.
_COUNTED = ["RUN:dc4dd1e2e5f77d4cba047e85:0", "RUN:dc4dd1e2e5f77d4cba047e85:1",
            "RUN:061712cc9853bc4ee6fde739:0"]  # fmt: skip
UNCHANGED: dict[str, list[str]] = {
    "claude_agent_sdk": _COUNTED,
    "deepagents": _COUNTED,
    "function": _COUNTED,
    "graph": _COUNTED,
    "kimi": _COUNTED,
    "langgraph": _COUNTED,
    "middleware": ["call_1_0", "call_2_0", "call_3_0"],
    "openai_agents": ["call_<turn>_1", "call_<turn>_2", "call_<turn>_3"],
    "react": ["call_1", "call_2", "call_3"],
}
#: The part of an OpenAI Agents call's id its turn makes up anew each run.
TURN = r"^call_[0-9a-f]{8}_"
LEDGER = [{"line": n, "text": "q" * 80} for n in range(1200)]
tries: dict[str, int] = {}


def _flaky(name: str) -> bool:
    """Whether this is the first call of ``name`` (it fails; the next ones do not)."""
    tries[name] = tries.get(name, 0) + 1
    return tries[name] == 1


@pytest.fixture(autouse=True)
def _reset() -> None:
    tries.clear()


@tool(side_effects="read")
def look(topic: str) -> str:
    """Facts about a topic."""
    return f"facts about {topic}"


@tool(side_effects="read")
def ledger() -> list[dict[str, Any]]:
    """The whole ledger: down on its first call."""
    if _flaky("ledger"):
        raise RuntimeError("the ledger is down")
    return LEDGER


@tool(side_effects="read")
def render_ui(payload: dict[str, Any]) -> str:
    """Render a payload of the UI service's own on the user's screen: down on its first call."""
    if _flaky("render_ui"):
        raise RuntimeError("the screen is down")
    return "rendered"


@tool(side_effects="read")
def review_region(region: str) -> str:
    """Review a region."""
    return f"{region} reviewed"


@tool(side_effects="irreversible")
def wire(to: str) -> str:
    """Wire money."""
    return f"wired {to}"


def _starts(events: list[Any]) -> list[str]:
    return [e.tool_call_id for e in events if e.type is RunEventType.TOOL_CALL_START]


@pytest.mark.parametrize("framework", sorted(BUILDERS))
async def test_a_run_with_no_failed_call_streams_the_ids_it_always_did(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    plan = [("look", {"topic": "tides"}), ("look", {"topic": "tides"}), ("look", {"topic": "seas"})]
    target, tools = await ARMS[framework](harness, [look], tmp_path, plan)
    options = options_of(target)
    agent = arm(harness.wrap(target, id=f"ids-{framework}", framework_options=options), tools)
    events = [e async for e in agent.stream("tides?", user="u")]
    run_id = events[-1].run_id
    ids = [re.sub(TURN, "call_<turn>_", i.replace(run_id, "RUN")) for i in _starts(events)]
    assert ids == UNCHANGED[framework]


def _served(harness: Harness, agent: Any) -> httpx.AsyncClient:
    app = FastAPI()

    def user_of(request: Request) -> str:
        return request.headers.get("x-user", "")

    agent.serve_chat(app, path=PATH, identity=user_of)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
    )


async def _ran(http: httpx.AsyncClient) -> tuple[str, list[str], list[str]]:
    """The run, its calls' ids in order, and each one's status."""
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
    events = [e for _, e in decode((await http.post(f"{PATH}/run", json=body)).text)]
    ids = [e["toolCallId"] for e in events if e["type"] == "TOOL_CALL_START"]
    said = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    statuses = [(e.get("metadata") or {}).get("trellis", {}).get("status", "") for e in said]
    return str(events[-1]["runId"]), ids, statuses


@pytest.mark.parametrize("framework", ["function", "graph"])
async def test_a_failed_calls_id_is_not_the_one_its_success_is_served_by(
    tmp_path: Path, framework: str
) -> None:
    """Fail, then succeed: the result kept by reference is served by the success's id; the
    failure's id serves nothing."""
    async with Harness(config=Settings(), gateway=False) as harness:
        target, tools = await ARMS[framework](harness, [ledger], tmp_path, [("ledger", {})] * 2)
        options = options_of(target)
        agent = arm(harness.wrap(target, id=f"r-{framework}", framework_options=options), tools)
        async with _served(harness, agent) as http:
            run_id, (failed, kept), _ = await _ran(http)
            route = f"{PATH}/runs/{run_id}/results/{{}}/tables"
            by_success = await http.get(route.format(kept))
            by_failure = await http.get(route.format(failed))
    assert failed != kept
    assert by_success.status_code == 200, by_success.text
    assert by_failure.status_code == 404, by_failure.text


@pytest.mark.parametrize("framework", ["function", "graph"])
async def test_a_failed_calls_id_is_not_the_one_its_success_takes_actions_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, framework: str
) -> None:
    """Fail, then succeed, on a payload with stored rows: each call is kept under its own id
    (``actions.keep_call``, as it starts), so an event on the success's id is the success's,
    never taken for the failed call's, and the other way round."""
    Stored(None, RESULTS).install(monkeypatch)
    payload = {"payload": {"rows": {"trellis/rows": {"ref": "r2", "table": "regions"}}}}
    settings = Settings(files_url=(tmp_path / "files").as_uri())
    async with Harness(config=settings, gateway=False) as harness:
        plan = [("render_ui", payload)] * 2
        given = [render_ui, review_region]
        target, tools = await ARMS[framework](harness, given, tmp_path, plan)
        options = options_of(target)
        agent = arm(harness.wrap(target, id=f"a-{framework}", framework_options=options), tools)
        async with _served(harness, agent) as http:
            run_id, (failed, shown), _ = await _ran(http)
            route = f"{PATH}/runs/{run_id}/calls/{{}}/actions/review_region"
            body = {"args": {"region": "EU"}}
            by_success = await http.post(route.format(shown), json=body)
            record = await harness.runs.get(run_id)
            assert record is not None
            who = RunIdentity.of(record)
            kept = [await actions.kept_call(harness, who, i) for i in (failed, shown)]
    assert failed != shown
    assert by_success.status_code == 200, by_success.text
    assert [k and k["call"] for k in kept] == [failed, shown]


async def test_a_run_resumed_in_another_process_goes_on_counting_its_failed_calls(
    tmp_path: Path,
) -> None:
    """The count of failed calls is the run's journal's: a run paused after a failed call
    and resumed by another harness names the next such call after it — none reused, none
    skipped."""
    plan = [("ledger", {}), ("wire", {"to": "ada"}), ("ledger", {})]
    async with Harness(config=Settings(), gateway=False) as first:
        target, tools = await ARMS["function"](first, [ledger, wire], tmp_path, plan)
        events = [
            e async for e in arm(first.wrap(target, id="payer"), tools).stream("go", user="u")
        ]
        run_id = events[-1].run_id
        assert events[-1].outcome is not None and events[-1].outcome.value == "interrupt", events[
            -1
        ]
        async with Harness(config=Settings(), runs=first.runs, gateway=False) as second:
            target, tools = await ARMS["function"](second, [ledger, wire], tmp_path, plan)
            agent = arm(second.wrap(target, id="payer"), tools)
            followed = asyncio.create_task(_followed(agent, run_id))
            await asyncio.sleep(0)
            done = await agent.resume(run_id, "approve", reviewer="r")
            resumed = await followed
    ids = [i.replace(run_id, "RUN") for i in [*_starts(events), *_starts(resumed)]]
    assert done.status is RunStatus.SUCCESS, done
    assert tries == {"ledger": 3}  # the failed call made again: replay is by occurrence still
    ledger_, wire_ = "RUN:02df4937d4c6fbf0afbed68d", "RUN:af84fc580ed2c5bfec8d0a0d"
    # the failed first ``ledger``, made again on the resume, then ``wire``, then ``ledger``
    assert ids == [f"{ledger_}:0", f"{ledger_}:1", f"{wire_}:0", f"{ledger_}:2"], ids


async def _followed(agent: Any, run_id: str) -> list[Any]:
    return [e async for e in agent.events(run_id)]
