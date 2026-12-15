"""The AG-UI surface over a real FastAPI app: run, pause, resume, reconnect, artifacts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from tests.support.runlog import LoggedRuns
from trellis import Ask, Harness, Hooks, Runtime, Settings, tool
from trellis.contracts import (
    AgentError,
    Interrupt,
    RunEvent,
    RunEventType,
    RunOutcome,
    RunStatus,
    ToolCall,
    new_id,
)
from trellis.harness.agui.events import AGUIEvent, AGUIEventType
from trellis.harness.agui.hub import Hub
from trellis.harness.agui.sse import decode
from trellis.harness.agui.translate import translate
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.identity import IDENTITY_HEADER, Identity, identity_headers
from trellis.harness.tools.convert import text_of

PATH = "/agui"
RELEASE = asyncio.Event()


@tool(side_effects="irreversible")
async def refund(order: str) -> str:
    """Refund an order."""
    return f"refunded {order}"


async def agent_fn(input: Any, agent: Runtime) -> Any:
    if input == "ask":
        return f"you said {await agent.ask('Proceed?', options=['yes', 'no'])}"
    if input == "refund":
        return await agent.tools.call("refund", order="o1")
    if input == "table":
        rows = [{"n": i, "text": "x" * 400} for i in range(60)]  # past the inline limit
        return await agent.ask("Check these rows", table=rows)
    if input == "wait":
        await RELEASE.wait()
    if input == "hold":
        await asyncio.sleep(60)  # until cancelled
    return f"echo {input}"


def user_of(request: Request) -> str:
    return request.headers.get("x-user", "")


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    harness = Harness(config=Settings())
    app = FastAPI()
    arm(harness.wrap(agent_fn, id="chat"), [refund]).serve_chat(app, identity=user_of)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        yield http
    await harness.aclose()


def body(text: str | None = None, **extra: Any) -> dict[str, Any]:
    messages = [{"id": "m1", "role": "user", "content": text}] if text else []
    return {"threadId": "t1", "messages": messages, **extra}


async def post(
    client: httpx.AsyncClient, payload: dict[str, Any]
) -> list[tuple[int, dict[str, Any]]]:
    response = await client.post(f"{PATH}/run", json=payload)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return decode(response.text)


def finished(events: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    return events[-1][1]


async def test_a_run_streams_numbered_events_ending_in_its_result(
    client: httpx.AsyncClient,
) -> None:
    events = await post(client, body("hello", runId="run-a"))
    assert [n for n, _ in events] == list(range(len(events)))
    assert events[0][1]["type"] == "RUN_STARTED"
    last = finished(events)
    assert last["type"] == "RUN_FINISHED"
    assert last["runId"] == "run-a"
    assert last["outcome"] == {"type": "success"}
    assert last["result"] == "echo hello"


async def test_a_runs_stream_ends_with_its_finish_though_an_event_comes_after_it() -> None:
    """The run's stream ends with its finish, as the protocol says (no event of a run after its
    ``RUN_FINISHED``), and as a client reads it (``events[-1]`` is the outcome): an event the
    run emits after its end — a warning from its end hooks, or from a write that failed after
    the answer (``write_failed``) — is not put after it, on the stream or on a reconnect.
    Under load (100 chats on 3 servers) a turn's stream ended with such a ``CUSTOM`` event,
    its outcome nowhere at its end (``test_s14::test_stress_many_chats_on_three_servers``)."""
    from trellis import Hooks
    from trellis.harness.result import Result

    class Late(Hooks):
        async def on_run_end(self, run: Runtime, result: Result) -> None:
            run.events.warning("write_failed", "memory.verify failed and is lost")

    harness = Harness(config=Settings())
    app = FastAPI()
    harness.wrap(agent_fn, id="chat", hooks=[Late()]).serve_chat(app, identity=user_of)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        events = await post(http, body("hello", runId="run-late"))
        assert finished(events)["type"] == "RUN_FINISHED", events[-2:]
        again = decode((await http.get(f"{PATH}/runs/run-late/events")).text)
        assert again and finished(again)["type"] == "RUN_FINISHED", again[-2:]
    await harness.aclose()


async def test_a_question_pauses_and_a_resume_entry_answers_it(client: httpx.AsyncClient) -> None:
    paused = finished(await post(client, body("ask")))
    assert paused["outcome"]["type"] == "interrupt"
    entry = paused["outcome"]["interrupts"][0]
    assert entry["reason"] == "choice"
    assert entry["message"] == "Proceed?"

    resumed = await post(client, body(resume=[{"interruptId": entry["id"], "payload": "yes"}]))
    first_number = resumed[0][0]
    assert first_number > 0  # the run keeps counting across attempts
    last = finished(resumed)
    assert last["outcome"] == {"type": "success"}
    assert last["result"] == "you said yes"


async def test_an_approval_is_answered_with_true(client: httpx.AsyncClient) -> None:
    paused = finished(await post(client, body("refund")))
    entry = paused["outcome"]["interrupts"][0]
    assert entry["reason"] == "approval"
    assert entry["metadata"]["tool_call"]["tool"] == "refund"
    # what an app renders: an irreversible tool's choices (allow once, deny)
    assert [o["value"] for o in entry["metadata"]["options"]] == ["once", "reject"]

    rejected = await client.post(
        f"{PATH}/run", json=body(resume=[{"interruptId": entry["id"], "payload": "maybe"}])
    )
    assert rejected.status_code == 409

    resumed = await post(client, body(resume=[{"interruptId": entry["id"], "payload": True}]))
    assert finished(resumed)["result"] == "refunded o1"


async def test_a_cancelled_resume_ends_the_run_as_cancelled(client: httpx.AsyncClient) -> None:
    entry = finished(await post(client, body("ask")))["outcome"]["interrupts"][0]
    events = await post(client, body(resume=[{"interruptId": entry["id"], "status": "cancelled"}]))
    assert finished(events)["outcome"] == {"type": "cancelled"}


async def test_an_unknown_interrupt_is_refused(client: httpx.AsyncClient) -> None:
    response = await client.post(
        f"{PATH}/run", json=body(resume=[{"interruptId": "run_nope.1.1", "payload": 1}])
    )
    assert response.status_code == 404


async def test_another_users_thread_named_alike_cannot_answer_its_interrupt(
    client: httpx.AsyncClient,
) -> None:
    entry = finished(await post(client, body("ask")))["outcome"]["interrupts"][0]
    resume = body(resume=[{"interruptId": entry["id"], "payload": "yes"}])
    response = await client.post(f"{PATH}/run", json=resume, headers={"x-user": "u2"})
    assert response.status_code == 404  # u2's "t1" is not u1's
    assert finished(await post(client, resume))["result"] == "you said yes"


class FinanceApproves(Hooks):
    async def before_tool(self, call: ToolCall) -> Ask:
        return Ask("A refund is finance's to approve", assignee="role:finance")


async def test_a_question_a_rule_assigned_to_someone_else_is_not_the_users_to_answer() -> None:
    """A hook's ``Ask`` naming someone else (finance) is theirs, answered through the inbox:
    the user whose action it is cannot approve it on the chat surface."""
    harness, http = serve(hooks=[FinanceApproves()])
    async with http:
        entry = finished(await post(http, body("refund")))["outcome"]["interrupts"][0]
        assert entry["metadata"]["assignee"] == "role:finance"
        approve = body(resume=[{"interruptId": entry["id"], "payload": True}])
        refused = await http.post(f"{PATH}/run", json=approve)
        assert refused.status_code == 409 and refused.json()["code"] == "CONFLICT"
        assert "role:finance's to answer" in refused.json()["detail"]
        record = await harness.runs.get(entry["id"].rsplit(".", 2)[0])
        assert record is not None and record.awaiting is not None  # still waits for finance
    await harness.aclose()


async def test_a_client_reconnects_after_the_last_event_it_saw(client: httpx.AsyncClient) -> None:
    events = await post(client, body("hello", runId="run-r"))
    replay = await client.get(f"{PATH}/runs/run-r/events", headers={"Last-Event-ID": "0"})
    assert decode(replay.text) == events[1:]
    by_query = await client.get(f"{PATH}/runs/run-r/events", params={"after": 0})
    assert decode(by_query.text) == events[1:]
    stranger = await client.get(f"{PATH}/runs/run-r/events", headers={"x-user": "u2"})
    assert stranger.status_code == 404


async def test_a_reconnect_follows_a_live_run_to_its_end(client: httpx.AsyncClient) -> None:
    RELEASE.clear()
    first = asyncio.create_task(client.post(f"{PATH}/run", json=body("wait", runId="run-live")))
    await asyncio.sleep(0.1)  # the run is open, waiting on RELEASE
    follower = asyncio.create_task(client.get(f"{PATH}/runs/run-live/events"))
    await asyncio.sleep(0.05)
    assert not follower.done()
    RELEASE.set()
    followed = decode((await follower).text)
    assert followed == decode((await first).text)
    assert finished(followed)["result"] == "echo wait"


async def test_the_runs_own_user_cancels_it_while_it_runs(client: httpx.AsyncClient) -> None:
    first = asyncio.create_task(client.post(f"{PATH}/run", json=body("hold", runId="run-c")))
    await asyncio.sleep(0.1)  # the run is open, holding
    stranger = await client.post(f"{PATH}/runs/run-c/cancel", headers={"x-user": "u2"})
    assert stranger.status_code == 404 and not first.done()
    stopped = await client.post(f"{PATH}/runs/run-c/cancel")
    assert stopped.status_code == 200
    assert stopped.json() == {"runId": "run-c", "status": "CANCELLED"}
    assert finished(decode((await first).text))["outcome"] == {"type": "cancelled"}
    again = await client.post(f"{PATH}/runs/run-c/cancel")
    assert again.status_code == 409 and again.json()["code"] == "CONFLICT"
    missing = await client.post(f"{PATH}/runs/run-nope/cancel")
    assert missing.status_code == 404


async def test_a_large_table_travels_as_an_artifact(client: httpx.AsyncClient) -> None:
    paused = finished(await post(client, body("table")))
    reference = paused["outcome"]["interrupts"][0]["metadata"]["payload_ref"]
    run_id = paused["runId"]
    content = await client.get(f"{PATH}/runs/{run_id}/artifacts/{reference['artifact_id']}")
    assert content.status_code == 200
    assert content.headers["content-type"] == "application/json"
    assert len(content.json()["table"]) == 60
    missing = await client.get(f"{PATH}/runs/{run_id}/artifacts/art_missing")
    assert missing.status_code == 404


async def test_another_users_artifact_is_not_found(client: httpx.AsyncClient) -> None:
    """The data a paused run's question carries is its user's, as the run is: another user
    of the tenant who has its run and artifact ids (a shared link) reads nothing."""
    paused = finished(await post(client, body("table")))
    reference = paused["outcome"]["interrupts"][0]["metadata"]["payload_ref"]
    route = f"{PATH}/runs/{paused['runId']}/artifacts/{reference['artifact_id']}"
    stranger = await client.get(route, headers={"x-user": "u2"})
    assert stranger.status_code == 404 and "table" not in stranger.text
    assert (await client.get(route)).status_code == 200


class Planner:
    """Schedules a weekly check in chat; each run it fires asks its user to check a table too
    large to travel inline (the question's data is an artifact)."""

    async def __call__(self, input: Any, agent: Runtime) -> Any:
        if isinstance(input, str) and input.startswith("Scheduled task:"):
            rows = [{"n": i, "text": "x" * 400} for i in range(60)]
            return f"checked: {await agent.ask('Check these rows', table=rows)}"
        made = await agent.tools.call("schedule_task", task="check rows", when="0 8 * * 1")
        return text_of(made)


async def test_a_scheduled_runs_user_replays_reads_cancels_and_answers_it_from_the_chat() -> None:
    """A run a schedule fired acts for the schedule's user (``on_behalf_of``; it has no
    ``user_id``: nobody was there when it fired), and on the chat surface it is theirs as
    any run of theirs is (``identity.run_user``): they replay its events, read the data its
    question carries, cancel it and answer it. Another user of the tenant gets 404 for each."""
    runs = LoggedRuns()
    harness = Harness(config=Settings(), runs=runs)
    app = FastAPI()
    agent = harness.wrap(Planner(), id="planner")
    agent.serve_chat(app, identity=user_of)
    transport = httpx.ASGITransport(app=app)
    stranger = {"x-user": "u2"}
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://agui", headers={"x-user": "u1"}
        ) as http:
            await agent.run("check the rows weekly", user="u1", thread="t1")
            [schedule] = (await runs.schedules.list(on_behalf_of="u1")).items

            async def fired() -> tuple[str, Interrupt]:
                run_id = (await runs.schedules.fire(schedule.schedule_id)).run_id
                assert await harness.worker([agent]).run_once() is True
                record = await runs.get(run_id)
                assert record is not None and record.status is RunStatus.PAUSED
                assert (record.user_id, record.on_behalf_of) == (None, "u1")
                assert record.awaiting is not None
                return run_id, record.awaiting

            first, waits = await fired()
            assert waits.payload_ref is not None
            route = f"{PATH}/runs/{first}/artifacts/{waits.payload_ref.artifact_id}"
            assert (await http.get(route, headers=stranger)).status_code == 404
            assert len((await http.get(route)).json()["table"]) == 60
            cancel = f"{PATH}/runs/{first}/cancel"
            assert (await http.post(cancel, headers=stranger)).status_code == 404
            assert (await http.post(cancel)).json() == {"runId": first, "status": "CANCELLED"}
            # its events, from the run store's log: it ended, so the replay ends too
            events = f"{PATH}/runs/{first}/events"
            assert (await http.get(events, headers=stranger)).status_code == 404
            replay = await http.get(events, params={"after": -1})
            assert replay.status_code == 200 and "Check these rows" in replay.text

            second, waits = await fired()
            answer = body(resume=[{"interruptId": waits.interrupt_id, "payload": "fine"}])
            refused = await http.post(f"{PATH}/run", json=answer, headers=stranger)
            assert refused.status_code == 404
            # answered, it goes back to the queue it came from: the answer's stream follows
            # the attempt a worker runs (from the run store's log: any replica's worker)
            streaming = asyncio.create_task(post(http, answer))
            await status_is(harness, second, RunStatus.QUEUED)
            assert await harness.worker([agent]).run_once() is True
            said = await streaming
            assert finished(said)["result"] == "checked: fine"
            assert [e["type"] for _, e in said].count("RUN_STARTED") == 1  # its new attempt's
            record = await runs.get(second)
            assert record is not None and record.status is RunStatus.SUCCESS
    finally:
        await harness.aclose()
        await runs.aclose()


async def status_is(harness: Harness, run_id: str, status: RunStatus) -> None:
    async def now() -> RunStatus | None:
        record = await harness.runs.get(run_id)
        return None if record is None else record.status

    async with asyncio.timeout(10):
        while await now() is not status:  # noqa: ASYNC110 - the run store's state, polled
            await asyncio.sleep(0.01)


async def test_an_answered_scheduled_run_streams_its_next_attempt_in_process_or_its_cancel() -> (
    None
):
    """Without agent-runs the queue is this process's: the answer's stream follows the attempt
    this process's worker runs; one cancelled while it waits for a worker ends cancelled."""
    harness = Harness(config=Settings())
    app = FastAPI()
    agent = harness.wrap(Planner(), id="planner")
    agent.serve_chat(app, identity=user_of)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
        ) as http:
            await agent.run("check the rows weekly", user="u1", thread="t1")
            [schedule] = (await harness.runs.schedules.list(on_behalf_of="u1")).items

            async def answering() -> tuple[str, asyncio.Task[list[tuple[int, dict[str, Any]]]]]:
                run_id = (await harness.runs.schedules.fire(schedule.schedule_id)).run_id
                assert await harness.worker([agent]).run_once() is True
                record = await harness.runs.get(run_id)
                assert record is not None and record.awaiting is not None
                said = {"interruptId": record.awaiting.interrupt_id, "payload": "fine"}
                streaming = asyncio.create_task(post(http, body(resume=[said])))
                await status_is(harness, run_id, RunStatus.QUEUED)
                return run_id, streaming

            run_id, streaming = await answering()
            assert await harness.worker([agent]).run_once() is True
            said = await streaming
            assert finished(said)["result"] == "checked: fine"
            assert said[0][1]["type"] == "RUN_STARTED"  # its attempt, heard as it ran
            await status_is(harness, run_id, RunStatus.SUCCESS)

            run_id, streaming = await answering()
            await agent.cancel(run_id, reason="not needed")
            ended = finished(await streaming)
            assert (ended["type"], ended["outcome"]["type"]) == ("RUN_FINISHED", "cancelled")
    finally:
        await harness.aclose()


class Twice:
    """Schedules a check in chat; each run it fires asks its user twice."""

    async def __call__(self, input: Any, agent: Runtime) -> Any:
        if isinstance(input, str) and input.startswith("Scheduled task:"):
            first = await agent.ask("First check?")
            return f"checked: {first}, {await agent.ask('Second check?')}"
        made = await agent.tools.call("schedule_task", task="check twice", when="0 8 * * 1")
        return text_of(made)


@pytest.mark.parametrize("logged", [True, False], ids=["agent-runs", "in-process"])
async def test_an_answered_scheduled_run_that_asks_again_is_answered_again_at_once(
    logged: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The attempt a worker runs after the user's answer asks again: the answer's stream ends
    with that question once the run store says the run waits on it (agent-runs' log takes an
    attempt's end before the store does: here the store writes the pause late), so answering
    it the moment the stream closes finds it; that answer's stream follows the next attempt
    to its result."""
    runs = LoggedRuns() if logged else None
    harness = Harness(config=Settings(), runs=runs) if runs else Harness(config=Settings())
    store = harness.runs
    app = FastAPI()
    agent = harness.wrap(Twice(), id="twice")
    agent.serve_chat(app, identity=user_of)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
        ) as http:
            await agent.run("check twice weekly", user="u1", thread="t1")
            [schedule] = (await store.schedules.list(on_behalf_of="u1")).items
            run_id = (await store.schedules.fire(schedule.schedule_id)).run_id
            assert await harness.worker([agent]).run_once() is True
            record = await store.get(run_id)
            assert record is not None and record.awaiting is not None
            paused = store.pause

            async def late(*args: Any, **kwargs: Any) -> Any:
                await asyncio.sleep(0.3)
                return await paused(*args, **kwargs)

            monkeypatch.setattr(store, "pause", late)

            async def answering(interrupt_id: str) -> asyncio.Task[list[Any]]:
                said = {"interruptId": interrupt_id, "payload": "fine"}
                streaming = asyncio.create_task(post(http, body(resume=[said])))
                await status_is(harness, run_id, RunStatus.QUEUED)
                return streaming

            streaming = await answering(record.awaiting.interrupt_id)
            first = asyncio.create_task(harness.worker([agent]).run_once())
            asked = finished(await streaming)
            assert asked["type"] == "RUN_FINISHED" and asked["outcome"]["type"] == "interrupt"
            [again] = asked["outcome"]["interrupts"]
            streaming = await answering(again["id"])  # at once: the worker may not be done
            assert await first is True
            assert await harness.worker([agent]).run_once() is True
            assert finished(await streaming)["result"] == "checked: fine, fine"
    finally:
        await harness.aclose()
        if runs is not None:
            await runs.aclose()


async def test_a_run_id_another_replica_used_is_refused() -> None:
    """A client's ``runId`` names a new run: one the run store has already — another user's
    run served by another replica, or one this replica's buffers forgot — is refused, not
    attempted again under the caller's name (its events, its record)."""
    first, replica = Harness(config=Settings()), Harness(config=Settings())
    replica.runs = first.runs  # two processes, one run store
    apps = [FastAPI(), FastAPI()]
    first.wrap(agent_fn, id="chat").serve_chat(apps[0], identity=user_of)
    replica.wrap(agent_fn, id="chat").serve_chat(apps[1], identity=user_of)
    owner, stranger = (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=a), base_url="http://agui", headers={"x-user": u}
        )
        for a, u in zip(apps, ("u1", "u2"), strict=True)
    )
    try:
        asked = finished(decode((await owner.post(f"{PATH}/run", json=body("ask"))).text))
        run_id = asked["runId"]
        reused = await stranger.post(f"{PATH}/run", json=body("hello", runId=run_id))
        assert reused.status_code == 422 and reused.json()["code"] == "VALIDATION"
        record = await first.runs.get(run_id)
        assert record is not None and record.user_id == "u1" and record.awaiting is not None
    finally:
        await owner.aclose()
        await stranger.aclose()
        await first.aclose()
        await replica.aclose()


async def test_a_large_table_is_served_by_another_replica_and_only_while_awaited() -> None:
    first, replica = Harness(config=Settings()), Harness(config=Settings())
    replica.runs = first.runs  # two processes, one run store
    apps = [FastAPI(), FastAPI()]
    first.wrap(agent_fn, id="chat").serve_chat(apps[0], identity=user_of)
    replica.wrap(agent_fn, id="chat").serve_chat(apps[1], identity=user_of)
    clients = [
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=a), base_url="http://agui", headers={"x-user": "u1"}
        )
        for a in apps
    ]
    try:
        paused = finished(decode((await clients[0].post(f"{PATH}/run", json=body("table"))).text))
        entry = paused["outcome"]["interrupts"][0]
        route = f"{PATH}/runs/{paused['runId']}/artifacts/"
        route += entry["metadata"]["payload_ref"]["artifact_id"]
        served = await clients[1].get(route)
        assert served.status_code == 200 and len(served.json()["table"]) == 60
        await clients[1].post(
            f"{PATH}/run", json=body(resume=[{"interruptId": entry["id"], "payload": "ok"}])
        )
        await asyncio.sleep(0.05)
        assert (await clients[1].get(route)).status_code == 404
    finally:
        for c in clients:
            await c.aclose()
        await first.aclose()
        await replica.aclose()


async def test_a_small_payload_travels_inline_and_the_checkpoint_stays_small(
    harness: Harness,
) -> None:
    async def reviewer(input: Any, agent: Runtime) -> Any:
        big = "line\n" * 5000
        return await agent.ask("Accept?", diff=(big, big + "more"), expects={"type": "string"})

    paused = await harness.wrap(reviewer, id="reviewer").run("go", user="u")
    assert paused.interrupt is not None and paused.interrupt.payload is None
    ref = paused.interrupt.payload_ref
    assert ref is not None and ref.size_bytes is not None and ref.size_bytes > 16 * 1024
    record = await harness.runs.get(paused.run_id)
    assert record is not None and len(str(record.checkpoint)) < 16 * 1024


# --------------------------------------------------------------------------- translate


def _context() -> Any:
    return Identity(
        tenant="t", user="u", agent_id="a", run_id=new_id("run_"), thread="th"
    ).context()


def test_run_error_is_folded_into_the_finish_event() -> None:
    context = _context()
    error = AgentError(code="Boom", message="it broke")
    assert translate(RunEvent.of(context, RunEventType.RUN_ERROR, 0, error=error)) is None
    finish = translate(RunEvent.finished(context, RunOutcome.ERROR, 1, error=error))
    assert finish is not None
    assert finish.type is AGUIEventType.RUN_ERROR
    assert (finish.message, finish.code) == ("it broke", "Boom")


def test_context_loaded_becomes_a_custom_event() -> None:
    event = translate(RunEvent.of(_context(), RunEventType.CONTEXT_LOADED, 0, data={"chars": 3}))
    assert event is not None
    assert (event.type, event.name, event.value) == (
        AGUIEventType.CUSTOM,
        "context_loaded",
        {"chars": 3},
    )


def test_a_file_event_says_where_its_file_is_fetched_below_the_surface() -> None:
    """A ``file`` event gives the path the surface serves its file at (``url``), escaped; none
    where no surface is named, and none for a ``file`` event that names no file (a hook's)."""
    context = _context()
    kept = {"name": "file", "file": "q3@v=2.png", "size": 3, "content_type": "image/png"}
    event = RunEvent.of(context, RunEventType.CUSTOM, 0, data=kept)
    found = translate(event, files="/chat")
    assert found is not None and found.name == "file"
    url = f"/chat/runs/{event.run_id}/files/q3%40v%3D2.png"
    assert found.value == {"file": "q3@v=2.png", "size": 3, "content_type": "image/png", "url": url}
    plain = translate(event)
    assert plain is not None and "url" not in plain.value
    own = RunEvent.of(context, RunEventType.CUSTOM, 0, data={"name": "file", "file": 7})
    mine = translate(own, files="/chat")
    assert mine is not None and mine.value == {"file": 7}


def test_tool_events_carry_their_call() -> None:
    context = _context()
    start = translate(RunEvent.tool(context, RunEventType.TOOL_CALL_START, "c1", 0, tool="refund"))
    result = translate(
        RunEvent.tool(context, RunEventType.TOOL_CALL_RESULT, "c1", 1, output={"ok": 1})
    )
    assert start is not None and result is not None
    assert (start.tool_call_id, start.tool_call_name) == ("c1", "refund")
    assert (result.role, result.content) == ("tool", '{"ok": 1}')


# --------------------------------------------------------------------------- hub


async def test_a_buffer_keeps_its_last_events_and_numbers_them() -> None:
    buffer = Hub().open("r", "u")
    for n in range(2048 + 5):
        buffer.publish(AGUIEvent(type=AGUIEventType.CUSTOM, value=n), n)
    buffer.publish(AGUIEvent(type=AGUIEventType.RUN_FINISHED), 2048 + 5, final=True)
    read = [(n, e.value) async for n, e in buffer.read(-1)]
    assert len(read) == 2048  # a run's last 2,048 events
    assert read[0][0] == 6
    assert read[-2] == (2048 + 4, 2048 + 4)


def test_the_hub_keeps_256_runs_before_it_forgets_a_finished_one() -> None:
    runs = Hub()
    first = runs.open("run-0", "u")
    first.publish(AGUIEvent(type=AGUIEventType.RUN_FINISHED), 0, final=True)
    for n in range(1, 256):
        runs.open(f"run-{n}", "u")
    assert runs.get("run-0") is first  # 256 runs: all kept
    runs.open("run-256", "u")
    assert runs.get("run-0") is None  # the 257th: the finished one goes, never a live one
    assert runs.get("run-1") is not None


async def test_a_derived_event_shares_the_number_of_the_event_before_it() -> None:
    buffer = Hub().open("r", "u")
    buffer.publish(AGUIEvent(type=AGUIEventType.TOOL_CALL_RESULT, value="result"), 0)
    buffer.publish(AGUIEvent(type=AGUIEventType.ACTIVITY_SNAPSHOT, value="line"), 0)
    buffer.publish(AGUIEvent(type=AGUIEventType.RUN_FINISHED, value="end"), 1, final=True)
    read = [(n, e.value) async for n, e in buffer.read(-1)]
    assert read == [(0, "result"), (0, "line"), (1, "end")]  # numbered as the log's events
    assert [(n, e.value) async for n, e in buffer.read(0)] == [(1, "end")]


def test_the_hub_forgets_finished_runs_first(monkeypatch: pytest.MonkeyPatch) -> None:
    from trellis.harness.agui import hub as module

    monkeypatch.setattr(module, "MAX_RUNS", 2)
    runs = Hub()
    live = runs.open("live", "u")
    done = runs.open("done", "u")
    done.publish(AGUIEvent(type=AGUIEventType.RUN_FINISHED), 0, final=True)
    runs.open("new", "u")
    assert runs.get("done") is None
    assert runs.get("live") is live


def test_every_harness_event_has_its_agui_members() -> None:
    context = _context()

    def one(kind: RunEventType, **fields: Any) -> AGUIEvent:
        found = translate(RunEvent.of(context, kind, 0, **fields))
        assert found is not None
        return found

    assert one(RunEventType.RUN_STARTED).type is AGUIEventType.RUN_STARTED
    assert one(RunEventType.STEP_STARTED, step="plan").step_name == "plan"
    finished = one(RunEventType.STEP_FINISHED, step="plan")
    assert (finished.type, finished.step_name) == (AGUIEventType.STEP_FINISHED, "plan")
    start = one(RunEventType.TEXT_MESSAGE_START, message_id="m1", data={})
    assert (start.message_id, start.role, start.delta) == ("m1", "assistant", None)
    content = one(RunEventType.TEXT_MESSAGE_CONTENT, message_id="m1", data={"delta": "hi"})
    assert (content.delta, content.role) == ("hi", None)
    end = one(RunEventType.TEXT_MESSAGE_END, message_id="m1")
    assert (end.message_id, end.delta) == ("m1", None)
    args = one(RunEventType.TOOL_CALL_ARGS, tool_call_id="c1", data={"args": {"order": "o1"}})
    assert args.delta == '{"order": "o1"}'
    assert one(RunEventType.TOOL_CALL_END, tool_call_id="c1").tool_call_id == "c1"
    assert one(RunEventType.STATE_SNAPSHOT, data={"step": 2}).snapshot == {"step": 2}
    assert one(RunEventType.STATE_SNAPSHOT, data={"snapshot": [1]}).snapshot == [1]
    patch = [{"op": "replace", "path": "/step", "value": 3}]
    assert one(RunEventType.STATE_DELTA, data={"delta": patch}).delta == patch
    messages = [{"role": "user", "content": "hi"}]
    assert one(RunEventType.MESSAGES_SNAPSHOT, data={"messages": messages}).messages == messages
    raw = one(RunEventType.RAW, data={"event": {"x": 1}, "source": "langgraph"})
    assert (raw.event, raw.source) == ({"x": 1}, "langgraph")
    custom = one(RunEventType.CUSTOM, data={"name": "tool_notice", "tool": "note"})
    assert (custom.name, custom.value) == ("tool_notice", {"tool": "note"})


def test_endings_that_are_not_errors_or_successes() -> None:
    context = _context()
    cancelled = translate(RunEvent.finished(context, RunOutcome.CANCELLED, 0))
    assert cancelled is not None and cancelled.wire()["outcome"] == {"type": "cancelled"}
    rejected = translate(RunEvent.finished(context, RunOutcome.REJECTED, 0))
    assert rejected is not None and rejected.type is AGUIEventType.RUN_ERROR
    assert (rejected.message, rejected.code) == ("rejected", "REJECTED")
    timed_out = translate(RunEvent.finished(context, RunOutcome.TIMEOUT, 0))
    assert timed_out is not None and timed_out.type is AGUIEventType.RUN_ERROR
    assert (timed_out.message, timed_out.code) == ("timeout", "TIMEOUT")
    partial = translate(RunEvent.finished(context, RunOutcome.PARTIAL, 0))
    assert partial is not None and partial.type is AGUIEventType.RUN_FINISHED  # an answer
    asked = RunEvent.of(context, RunEventType.INTERRUPT, 0, data={"question": "Which?"})
    assert translate(asked) is None  # RUN_FINISHED carries it


def test_a_run_cut_by_its_budget_says_so_on_its_success() -> None:
    """A ``PARTIAL`` run answered, as far as its budget let it: the protocol's ``success``,
    with the run's own ending beside it; every other success as it was."""
    context = _context()
    partial = translate(RunEvent.finished(context, RunOutcome.PARTIAL, 0))
    assert partial is not None and partial.wire()["outcome"] == {"type": "success"}
    assert partial.wire()["metadata"] == {"trellis": {"outcome": "partial"}}
    done = translate(RunEvent.finished(context, RunOutcome.SUCCESS, 0))
    assert done is not None and done.wire()["outcome"] == {"type": "success"}
    assert "metadata" not in done.wire()


def test_an_interrupt_entry_carries_what_a_client_renders_under_its_metadata() -> None:
    from trellis.harness.agui.translate import interrupt_entry

    shown = {
        "ui": "form",
        "options": ["a"],
        "multiple": True,
        "ui_schema": {"w": 1},
        "component": "Picker",
        "props": {"p": 1},
        "payload": {"rows": 2},
        "payload_ref": {"artifact_id": "art_1"},
        "tool_call": {"tool": "pay", "idempotency_key": "k1"},
        "assignee": "role:ops",
        "deadline": "2026-11-14T09:00:00Z",
    }
    raw = {**shown, "interrupt_id": "i1", "reason": "APPROVAL", "question": "Pay?", "run_id": "r"}
    entry = interrupt_entry({**raw, "expects": {"type": "string"}})
    assert entry.metadata == shown  # each documented field, and not the run's own
    assert (entry.id, entry.reason, entry.message, entry.tool_call_id) == (
        "i1",
        "approval",
        "Pay?",
        "k1",
    )
    assert entry.response_schema == {"type": "string"}


def test_an_event_the_protocol_has_no_type_for_is_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    module = importlib.import_module("trellis.harness.agui.translate")
    monkeypatch.setattr(module, "CUSTOM_EVENTS", {})
    loaded = RunEvent.of(_context(), RunEventType.CONTEXT_LOADED, 0, data={"chars": 1})
    assert translate(loaded) is None


def test_values_that_are_not_json_travel_as_their_text() -> None:
    from trellis.harness.agui.translate import _json
    from trellis.harness.tools.convert import text_of

    odd = {("a", "b"): 1}  # a key JSON cannot carry
    assert _json(odd) == str(odd) and text_of(odd) == str(odd)
    assert _json("as is") == "as is"


def test_an_sse_body_skips_lines_that_are_not_events() -> None:
    body = ': a comment\nid: 3\nevent: message\ndata: {"type": "RUN_STARTED"}\n\nretry: 10\n\n'
    assert decode(body) == [(3, {"type": "RUN_STARTED"})]


# --------------------------------------------------------------------------- serving edges


def serve(identity: Any = user_of, **wrap: Any) -> tuple[Harness, httpx.AsyncClient]:
    harness = Harness(config=Settings())
    app = FastAPI()
    arm(harness.wrap(agent_fn, id="chat", **wrap), [refund]).serve_chat(app, identity=identity)
    http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
    )
    return harness, http


async def test_without_an_identity_the_trusted_header_names_the_caller() -> None:
    harness, http = serve(identity=None)  # as serve_a2a: the platform's trusted header
    async with http:
        missing = await http.post(f"{PATH}/run", json=body("hello"))
        assert missing.status_code == 401 and IDENTITY_HEADER in missing.json()["detail"]
        elsewhere = identity_headers("another-tenant", "ada")
        refused = await http.post(f"{PATH}/run", json=body("hello"), headers=elsewhere)
        assert refused.status_code == 401 and "not served here" in refused.json()["detail"]
        ada = identity_headers(LOCAL_TENANT, "ada")
        sent = await http.post(f"{PATH}/run", json=body("hello", runId="run-ada"), headers=ada)
        assert finished(decode(sent.text))["result"] == "echo hello"
        record = await harness.runs.get("run-ada")
        assert record is not None and record.user_id == "ada"
    await harness.aclose()


# --------------------------------------------------------------------------- attachments
def attaching(document_id: str, source: str = "file") -> dict[str, Any]:
    """A user message that asks with a document attached (AG-UI 1.0 content parts)."""
    given = {"type": source, "value": document_id}
    if source == "data":
        given["mimeType"] = "text/plain"
    content = [{"type": "text", "text": "sum it up"}, {"type": "document", "source": given}]
    return {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": content}]}


async def test_an_attached_document_the_caller_may_read_is_the_runs_document_ids(
    memory_service: FakeMemoryService,
) -> None:
    async with Harness(config=Settings(), memory=memory_service.client()) as harness:
        app = FastAPI()
        harness.wrap(agent_fn, id="chat").serve_chat(app, identity=user_of)
        mine = await harness.add_document(b"Returns: 30 days.", user="u1", wait=None)
        theirs = await harness.add_document(b"Salaries.", user="u2", wait=None)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://agui", headers={"x-user": "u1"}
        ) as http:
            events = await post(http, {**attaching(mine.document_id), "runId": "run-doc"})
            assert finished(events)["result"] == "echo sum it up"  # the text parts are the input
            record = await harness.runs.get("run-doc", tenant="acme")
            assert record is not None
            assert record.metadata["document_ids"] == [mine.document_id]
            for foreign in (theirs.document_id, "doc_unknown"):
                refused = await http.post(f"{PATH}/run", json=attaching(foreign))
                assert refused.status_code == 404, refused.text
                assert f"no document {foreign}" in refused.json()["detail"]
            inline = await http.post(f"{PATH}/run", json=attaching("UmV0dXJucw==", "data"))
            assert inline.status_code == 422 and "upload the file" in inline.json()["detail"]
            plain = await post(http, body("hello", runId="run-plain"))
            assert finished(plain)["result"] == "echo hello"
            record = await harness.runs.get("run-plain", tenant="acme")
            assert record is not None and "document_ids" not in record.metadata


async def test_an_attachment_without_a_memory_service_is_refused(
    client: httpx.AsyncClient,
) -> None:
    refused = await client.post(f"{PATH}/run", json=attaching("doc_1"))
    assert refused.status_code == 422 and "MEMORY_URL" in refused.json()["detail"]


async def test_an_identity_may_be_async_and_must_name_someone() -> None:
    async def by_token(request: Request) -> str:
        return request.headers.get("authorization", "").removeprefix("Bearer ")

    harness, http = serve(identity=by_token)
    async with http:
        refused = await http.post(f"{PATH}/run", json=body("hi"))
        assert refused.status_code == 401
        http.headers["authorization"] = "Bearer ada"
        events = await post(http, body("hi", runId="run-ada"))
        assert finished(events)["result"] == "echo hi"
        record = await harness.runs.get("run-ada")
        assert record is not None and record.user_id == "ada"
    await harness.aclose()


async def test_a_run_id_must_be_new_and_well_formed(client: httpx.AsyncClient) -> None:
    await post(client, body("hello", runId="run-once"))
    again = await client.post(f"{PATH}/run", json=body("hello", runId="run-once"))
    assert again.status_code == 422
    odd = await client.post(f"{PATH}/run", json=body("hello", runId="run once/../x"))
    assert odd.status_code == 422


async def test_the_same_run_id_sent_twice_at_once_opens_one_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both requests ask the run store before either has opened the run (a store over HTTP
    answers after a moment): the second is refused all the same."""
    harness, http = serve()
    get = harness.runs.get

    async def slow(run_id: str, **scope: Any) -> Any:
        found = await get(run_id, **scope)
        await asyncio.sleep(0.05)
        return found

    start = harness.runs.start
    started: list[str] = []

    async def counted(run: Any, **scope: Any) -> Any:
        started.append(run.run_id)  # agent-runs answers a second start of a run_id with the run
        return await start(run, **scope)

    monkeypatch.setattr(harness.runs, "get", slow)
    monkeypatch.setattr(harness.runs, "start", counted)
    async with http:
        sent = body("hello", runId="run-twice")
        one, two = await asyncio.gather(
            http.post(f"{PATH}/run", json=sent), http.post(f"{PATH}/run", json=sent)
        )
        assert sorted([one.status_code, two.status_code]) == [200, 422]
    assert started == ["run-twice"]
    await harness.aclose()


async def test_a_blank_message_is_refused_before_a_run_opens(client: httpx.AsyncClient) -> None:
    refused = await client.post(f"{PATH}/run", json=body("  \n\t "))
    assert refused.status_code == 422 and "blank" in refused.json()["detail"]


async def test_without_a_user_message_the_agent_gets_the_state(client: httpx.AsyncClient) -> None:
    payload = {
        "threadId": "t1",
        "messages": [{"id": "m0", "role": "assistant", "content": "earlier"}],
        "state": "from state",
    }
    assert finished(await post(client, payload))["result"] == "echo from state"


@pytest.mark.parametrize(
    ("resume", "result"),
    [
        ({"payload": False}, "refund was not run: the approver rejected it"),
        ({"payload": {"order": "o2"}}, "refunded o2"),
        (
            {"payload": "too much", "decision": "reject"},
            "refund was not run: the approver rejected it (too much)",
        ),
        ({"payload": "reject"}, "refund was not run: the approver rejected it"),
        ({"payload": "once"}, "refunded o1"),
    ],
    ids=["false-rejects", "object-edits", "decision-named", "deny-picked", "once-picked"],
)
async def test_an_approval_is_rejected_edited_or_decided_outright(
    client: httpx.AsyncClient, resume: dict[str, Any], result: str
) -> None:
    entry = finished(await post(client, body("refund")))["outcome"]["interrupts"][0]
    events = await post(client, body(resume=[{"interruptId": entry["id"], **resume}]))
    assert finished(events)["result"] == result


async def test_a_run_the_harness_could_not_finish_is_aborted_for_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trellis.runs import RunsError

    harness, http = serve()

    async def refused(*args: Any, **kwargs: Any) -> Any:
        raise RunsError("agent-runs refused the finish")

    monkeypatch.setattr(harness.runs, "finish", refused)
    async with http:
        last = finished(await post(http, body("hello")))
    assert last["type"] == "RUN_ERROR" and last["code"] == "RUN_ABORTED"
    assert last["message"] == "agent-runs refused the finish"
    await harness.aclose()


async def test_an_artifact_the_store_no_longer_has_is_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, http = serve()

    async def gone(artifact_id: str, *, tenant: str | None = None) -> None:
        return None

    async with http:
        paused = finished(await post(http, body("table")))
        reference = paused["outcome"]["interrupts"][0]["metadata"]["payload_ref"]
        monkeypatch.setattr(harness.runs.artifacts, "download", gone)
        route = f"{PATH}/runs/{paused['runId']}/artifacts/{reference['artifact_id']}"
        assert (await http.get(route)).status_code == 404
        assert (await http.get(f"{PATH}/runs/run_unknown/artifacts/art_1")).status_code == 404
    await harness.aclose()


# --------------------------------------------------------------------------- the contract


async def test_a_refusal_is_a_problem_document(client: httpx.AsyncClient) -> None:
    entry = finished(await post(client, body("refund")))["outcome"]["interrupts"][0]
    refused = await client.post(
        f"{PATH}/run", json=body(resume=[{"interruptId": entry["id"], "payload": "maybe"}])
    )
    assert refused.status_code == 409
    assert refused.headers["content-type"] == "application/problem+json"
    problem = refused.json()
    assert problem["code"] == "CONFLICT" and problem["detail"].startswith("BAD_RESUME:")
    assert problem["instance"] == f"{PATH}/run" and problem["retryable"] is False
    missing = await client.get(f"{PATH}/runs/run_nope/events")
    assert (missing.status_code, missing.json()["code"]) == (404, "NOT_FOUND")
    gone = await client.get(f"{PATH}/runs/run_nope/artifacts/art_1")
    assert (gone.status_code, gone.json()["code"]) == (404, "NOT_FOUND")
    named = await client.post(f"{PATH}/run", json=body("hi", runId="not an id!"))
    assert (named.status_code, named.json()["code"]) == (422, "VALIDATION")
    assert named.headers["content-type"] == "application/problem+json"
    client.headers["x-user"] = ""
    nobody = await client.post(f"{PATH}/run", json=body("hi"))
    assert (nobody.status_code, nobody.json()["code"]) == (401, "AUTHENTICATION")


async def test_a_run_this_surface_did_not_serve_is_not_found_in_process() -> None:
    """Without agent-runs no event log is kept: a run the surface did not serve (here, run
    by code) has no events to replay, even for its own user."""
    harness = Harness(config=Settings())
    app = FastAPI()
    agent = harness.wrap(agent_fn, id="chat")
    agent.serve_chat(app, identity=user_of)
    ran = await agent.run("hi", user="u1")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        found = await http.get(f"{PATH}/runs/{ran.run_id}/events")
    await harness.aclose()
    assert (found.status_code, found.json()["code"]) == (404, "NOT_FOUND")
    assert found.json()["detail"] == f"no run {ran.run_id} here"


async def test_a_decision_or_a_role_outside_the_vocabulary_is_a_validation_error(
    client: httpx.AsyncClient,
) -> None:
    entry = finished(await post(client, body("refund")))["outcome"]["interrupts"][0]
    bad = await client.post(
        f"{PATH}/run",
        json=body(resume=[{"interruptId": entry["id"], "decision": "perhaps"}]),
    )
    assert bad.status_code == 422  # not a 409 BAD_RESUME: the request itself is invalid
    odd = await client.post(
        f"{PATH}/run", json={"threadId": "t1", "messages": [{"role": "robot", "content": "x"}]}
    )
    assert odd.status_code == 422
    approved = await post(
        client, body(resume=[{"interruptId": entry["id"], "decision": "approve"}])
    )  # any case
    assert finished(approved)["result"] == "refunded o1"


def test_the_routes_are_in_the_openapi_document() -> None:
    harness = Harness(config=Settings())
    app = FastAPI()
    agent = arm(harness.wrap(agent_fn, id="chat"), [refund])
    agent.serve_chat(app, identity=user_of)
    agent.serve_chat(app, path="/agui2", identity=user_of)  # a second mount: one tag
    doc = app.openapi()
    assert doc["info"]["title"] == "chat agent" and doc["info"]["version"] != "0.1.0"
    assert [t["name"] for t in doc["tags"]] == ["agui"]
    [tag] = doc["tags"]
    assert "sticky sessions" in tag["description"]  # what an operator must know of replicas
    assert tag["externalDocs"]["url"].rstrip("/") == "https://docs.ag-ui.com"
    run = doc["paths"][f"{PATH}/run"]["post"]
    assert list(run["responses"]["200"]["content"]) == ["text/event-stream"]
    streamed = run["responses"]["200"]
    assert "Last-Event-ID" in streamed["description"]
    assert streamed["content"]["text/event-stream"]["schema"] == {"type": "string"}
    for status in ("401", "404", "409"):
        assert list(run["responses"][status]["content"]) == ["application/problem+json"]
    assert set(run["responses"]["422"]["content"]) == {
        "application/problem+json",
        "application/json",
    }
    events = doc["paths"][f"{PATH}/runs/{{run_id}}/events"]["get"]
    assert list(events["responses"]["200"]["content"]) == ["text/event-stream"]
    cancel = doc["paths"][f"{PATH}/runs/{{run_id}}/cancel"]["post"]
    assert list(cancel["responses"]["409"]["content"]) == ["application/problem+json"]
    artifact = doc["paths"][f"{PATH}/runs/{{run_id}}/artifacts/{{artifact_id}}"]["get"]
    assert "application/octet-stream" in artifact["responses"]["200"]["content"]
    schemas = doc["components"]["schemas"]
    assert schemas["Resume"]["properties"]["decision"]["anyOf"][0] == {
        "$ref": "#/components/schemas/InterruptDecision"
    }
    assert "user" in schemas["Role"]["enum"]


def test_an_app_that_named_itself_keeps_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import metadata

    from trellis.harness import agui

    harness = Harness(config=Settings())
    named = FastAPI(title="Procurement", version="3.1")
    harness.wrap(agent_fn, id="chat").serve_chat(named, identity=user_of)
    assert (named.openapi()["info"]["title"], named.version) == ("Procurement", "3.1")
    versioned = FastAPI(version="2.0")  # titled by the surface, its own version kept
    harness.wrap(agent_fn, id="versioned").serve_chat(versioned, identity=user_of)
    assert (versioned.title, versioned.version) == ("versioned agent", "2.0")

    def missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(agui.metadata, "version", missing)
    unnamed = FastAPI()
    harness.wrap(agent_fn, id="other").serve_chat(unnamed, identity=user_of)
    assert unnamed.version == "0"


async def test_a_resume_entry_carries_a_comment_and_the_interrupt_what_to_render() -> None:
    @tool(side_effects="write")  # allowed for the conversation
    def deploy(region: str) -> str:
        """Deploy to a region."""
        return f"deployed to {region}"

    async def deployer(input: Any, agent: Runtime) -> Any:
        which = await agent.ask(
            "Where?",
            options=["eu", "us"],
            multiple=True,
            component="region-map",
            props={"zoom": 2},
        )
        return [await agent.tools.call("deploy", region=r) for r in which]

    harness = Harness(config=Settings())
    app = FastAPI()
    arm(harness.wrap(deployer, id="deployer"), [deploy]).serve_chat(app, identity=user_of)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        events = await post(http, body("go"))
        [entry] = finished(events)["outcome"]["interrupts"]
        assert {k: entry["metadata"][k] for k in ("ui", "options", "multiple", "component")} == {
            "ui": "choice",
            "options": ["eu", "us"],
            "multiple": True,
            "component": "region-map",
        }
        assert entry["metadata"]["props"] == {"zoom": 2}
        resume = {"interruptId": entry["id"], "payload": ["eu", "us"], "comment": "both"}
        events = await post(http, body(resume=[resume]))
        [approval] = finished(events)["outcome"]["interrupts"]
        resume = {"interruptId": approval["id"], "payload": True, "remember": "run"}
        done = finished(await post(http, body(resume=[resume])))
    assert done["result"] == ["deployed to eu", "deployed to us"]  # the second call not asked
    record = await harness.runs.get(entry["id"].rsplit(".", 2)[0])
    assert record is not None and record.last_resolution is not None
    assert record.last_resolution.remember == "run"
    await harness.aclose()


async def test_a_resume_entry_that_allows_always_is_kept_as_always(
    memory_harness: Harness, memory_service: Any
) -> None:
    """``remember: "always"`` (Always allow, with a memory service) reaches the resolution as
    itself, and the permission is kept for the user."""

    @tool(side_effects="write")
    def deploy(region: str) -> str:
        """Deploy to a region."""
        return f"deployed to {region}"

    async def deployer(input: Any, agent: Runtime) -> Any:
        return await agent.tools.call("deploy", region="eu")

    app = FastAPI()
    arm(memory_harness.wrap(deployer, id="deployer"), [deploy]).serve_chat(app, identity=user_of)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        [approval] = finished(await post(http, body("go")))["outcome"]["interrupts"]
        resume = {"interruptId": approval["id"], "payload": True, "remember": "always"}
        done = finished(await post(http, body(resume=[resume])))
    assert done["result"] == "deployed to eu"
    record = await memory_harness.runs.get(approval["id"].rsplit(".", 2)[0])
    assert record is not None and record.last_resolution is not None
    assert record.last_resolution.remember == "always"
    await memory_harness.writes.drain()
    assert [(p["user"], p["tool"]) for p in memory_service.permissions.values()] == [
        ("u1", "deploy")
    ]


async def test_a_stream_ends_when_its_attempt_returned_so_a_resume_finds_it_done() -> None:
    """A stream ends when its attempt returned — its end hooks, its turn written — not at the
    event announcing the end: the resume (or the next message) finds the attempt done; and an
    attempt answers for its own end only, never on the buffer its resume reopened."""
    from trellis import Hooks

    done: list[Any] = []

    class SlowEnd(Hooks):
        async def on_run_end(self, run: Runtime, result: Any) -> None:
            await asyncio.sleep(0.2)
            done.append(result.status.value)

    harness = Harness(config=Settings())
    app = FastAPI()
    harness.wrap(agent_fn, id="slow", hooks=[SlowEnd()]).serve_chat(app, identity=user_of)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        paused = finished(await post(http, body("ask")))
        assert done == ["PAUSED"]  # the stream closed after the attempt's tail
        entry = paused["outcome"]["interrupts"][0]
        answer = body(resume=[{"interruptId": entry["id"], "payload": "yes"}])
        resumed = await post(http, answer)
        assert "RUN_ERROR" not in [e["type"] for _, e in resumed], resumed
        assert finished(resumed)["outcome"] == {"type": "success"}, resumed
        assert finished(resumed)["result"] == "you said yes"
        assert done == ["PAUSED", "SUCCESS"]
    await harness.aclose()
