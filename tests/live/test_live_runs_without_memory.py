"""A deployment with both services named (``MEMORY_URL`` and ``RUNS_URL``) whose run is
``without=["memory"]``: the memory service is the key's issuer alone. The model is offered none
of its tools, the turn asks nothing of its memory endpoints (governance still reads the tool
catalog the service keeps), and the run store does the rest:
the runs are recorded in agent-runs, a schedule the model makes is created and listed there,
and ``list_runs`` answers from it. No model is called: the model is scripted."""

from __future__ import annotations

import json
import uuid
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest

from tests.live.conftest import MEMORY_URL, live_harness, needs_memory, needs_runs
from tests.support.models import ScriptedChat
from trellis import ReAct
from trellis.contracts import RunStatus
from trellis.harness.own_runs import LIST_RUNS

pytestmark = [
    pytest.mark.live,
    needs_runs,
    needs_memory,  # the key is the memory service's
    pytest.mark.usefixtures("writes_unasked"),  # scheduling is a write: not what is tested
]

#: what a harness asks of the memory service that is not memory: who its key is, whether the
#: service is up, and the tenant's tool catalog governance decides by (each tool's risk and
#: rules, the approval suggestions it accepts: ``governance.catalog``), memory on or off
NOT_MEMORY = ("/v1/keys/self", "/health", "/v1/tools")


def _offered(request: dict[str, Any]) -> set[str]:
    """The tools a model request offered, by name."""
    return {t["function"]["name"] for t in request.get("tools") or []}


async def test_a_run_without_memory_asks_the_memory_service_nothing_and_the_run_store_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert MEMORY_URL is not None
    memory = urlsplit(MEMORY_URL).netloc
    asked: list[str] = []
    send = httpx.AsyncClient.send

    async def recorded(self: httpx.AsyncClient, request: httpx.Request, **kw: Any) -> Any:
        if request.url.netloc.decode() == memory:
            asked.append(request.url.path)
        return await send(self, request, **kw)

    user, thread = f"live-nomem-{uuid.uuid4().hex[:8]}", f"chat-{uuid.uuid4().hex[:8]}"
    task = f"stock check {uuid.uuid4().hex[:6]}"
    model = ScriptedChat(
        [
            "hello",
            ("schedule_task", {"task": task, "when": "0 8 * * *"}),
            ("list_schedules", {}),
            (LIST_RUNS, {}),
            "done",
        ]
    )
    async with live_harness() as h:
        pulled = {t.name for t in await h.memory_tools()}  # what memory would offer
        assert pulled, "the memory service offers its tools"
        agent = h.wrap(ReAct(system_prompt="You work.", model=model), id=f"nomem-{user}")
        monkeypatch.setattr(httpx.AsyncClient, "send", recorded)
        first = await agent.run("hi there", user=user, thread=thread, without=["memory"])
        done = await agent.run("schedule it", user=user, thread=thread, without=["memory"])
        monkeypatch.setattr(httpx.AsyncClient, "send", send)
        assert (first.status, done.status) == (RunStatus.SUCCESS, RunStatus.SUCCESS), done.error
        tenant = await h._tenant()
        recorded_runs = [await h.runs.get(r.run_id, tenant=tenant) for r in (first, done)]
        listed = await h.runs.schedules.list(agent_id=agent.id, on_behalf_of=user, tenant=tenant)
        mine = [s for s in listed.items if task in json.dumps(s.input, default=str)]
        for schedule in mine:  # the test's own: gone with it
            await h.runs.schedules.delete(schedule.schedule_id, tenant=tenant)
    # no memory tool offered, and nothing asked of memory: only who the key is
    offered = set().union(*(_offered(r) for r in model.requests))
    assert {"schedule_task", "list_schedules", LIST_RUNS} <= offered, offered
    assert not offered & pulled, offered & pulled
    memory_asked = [path for path in asked if not path.startswith(NOT_MEMORY)]
    assert memory_asked == [], memory_asked
    # the runs are agent-runs' records, the schedule its, and list_runs read them
    assert all(r is not None and r.status is RunStatus.SUCCESS for r in recorded_runs)
    assert len(mine) == 1, [s.schedule_id for s in listed.items]
    told = [
        str(m.get("content")) for m in model.requests[-1]["messages"] if m.get("role") == "tool"
    ]
    assert mine[0].schedule_id in told[-2], told[-2]  # list_schedules
    assert "hi there" in told[-1], told[-1]  # list_runs: the earlier run of the user
