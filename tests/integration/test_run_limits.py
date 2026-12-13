"""A run's time, its version and its cancellation, through the public API: ``timeout=`` (working
time, across attempts and a crash) and ``deadline=`` end a run ``TIMEOUT``; ``ReAct``'s
``model_timeout`` bounds each model call; ``version=`` is recorded with every run, and a resume
on another version says so; ``agent.cancel`` stops a run in this process, ``CANCELLED`` with
the reason."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.planned import Call
from tests.support.runlog import LoggedRuns
from trellis import Harness, ReAct, Runtime, Settings, current, tool
from trellis.contracts import (
    ConfigurationError,
    ErrorCategory,
    RunEvent,
    RunEventType,
    RunOutcome,
    RunStatus,
    ToolError,
)
from trellis.harness import pipeline
from trellis.harness.a2a import RemoteAgent
from trellis.harness.events import RunEvents
from trellis.harness.identity import identity_headers
from trellis.harness.runs import LocalRuns
from trellis.harness.tools.bridge import CUT
from trellis.runs import ConflictError, Job, NotFoundError

#: These tests are about what a write does once it runs, not whether it asks.
pytestmark = pytest.mark.usefixtures("writes_unasked")


class Crash(BaseException):
    """The worker process dies: nothing is written, the lease lapses."""


def lapse(store: LocalRuns, run_id: str) -> None:
    worker, _ = store._leases[run_id]
    store._leases[run_id] = (worker, datetime.now(UTC) - timedelta(seconds=1))


async def slow(input: Any, agent: Runtime) -> str:
    await asyncio.sleep(float(input))
    return "done"


# --------------------------------------------------------------------------- run time


async def test_a_run_past_its_time_limit_ends_timeout(harness: Harness) -> None:
    agent = harness.wrap(slow, id="slow")
    result = await agent.run("5", user="u", run_timeout=0.05)
    assert result.status is RunStatus.TIMEOUT and result.error is not None
    assert result.error.code == "run_timeout" and not result.error.retryable
    assert result.error.message == "the run worked past its time limit of 0.05s"
    record = await harness.runs.get(result.run_id)
    assert record is not None and record.status is RunStatus.TIMEOUT
    assert record.timeout_seconds == 0.05
    assert (await agent.run("0", user="u", run_timeout=5)).answer == "done"


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_an_agents_time_limit_ends_its_runs_on_every_adapter(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    @tool(side_effects="read")
    async def wait(seconds: int) -> str:
        """Wait a while."""
        await asyncio.sleep(seconds)
        return "waited"

    plan: list[Call] = [("wait", {"seconds": 5})]
    target, tools = await ARMS[framework](harness, [wait], tmp_path, plan)
    agent = arm(
        harness.wrap(
            target, id=f"slow-{framework}", run_timeout=0.3, framework_options=options_of(target)
        ),
        tools,
    )
    result = await agent.run("wait", user="u")
    assert result.status is RunStatus.TIMEOUT and result.error is not None
    assert result.error.message == "the run worked past its time limit of 0.3s"
    record = await harness.runs.get(result.run_id)
    assert record is not None and record.timeout_seconds == 0.3  # agent-runs enforces it too


async def test_the_agents_time_limit_holds_on_every_entry(harness: Harness) -> None:
    """``serve_chat``, ``serve_a2a``, ``h.evaluate`` and a scheduled run start an attempt the
    one way ``agent.run`` does: the agent's limit applies to each; a run's own overrides it."""
    agent = harness.wrap(slow, id="slow", run_timeout=0.1)
    limit = "the run worked past its time limit of 0.1s"
    assert (await agent.run("0.2", user="u", run_timeout=5)).answer == "done"
    app = FastAPI()
    agent.serve_chat(app)
    agent.serve_a2a(app, "http://limits.test/a2a")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://limits.test"
    ) as http:
        chat = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "5"}]}
        trusted = identity_headers("default", "u")  # the edge's identity, as A2A's
        response = await http.post("/agui/run", json=chat, headers=trusted)
        assert limit in response.text
        async with RemoteAgent(
            "http://limits.test/a2a", tenant="default", user="u", client=http
        ) as a2a:
            with pytest.raises(ToolError, match="TASK_STATE_FAILED"):
                await a2a("5")
    report = await harness.evaluate(agent, [{"input": "5"}], [])
    assert [(i.status, i.error) for i in report.items] == [("error", limit)]
    schedule = await agent.schedule("0 7 * * *", user="ada", input="5")
    runs = harness.runs
    assert isinstance(runs, LocalRuns)
    runs._schedules[schedule.schedule_id] = schedule.model_copy(
        update={"next_fire_at": datetime.now(UTC) - timedelta(seconds=1)}
    )
    assert await harness.worker([agent]).run_once() is True
    [fired] = [r for r in runs._runs.values() if r.metadata.get("schedule_id")]
    assert fired.timeout_seconds == 0.1  # the schedule carries the agent's limit
    assert fired.status is RunStatus.TIMEOUT and fired.error is not None
    assert fired.error.code == "run_timeout" and fired.error.message == limit
    timed_out = [r for r in runs._runs.values() if r.status is RunStatus.TIMEOUT]
    assert len(timed_out) == 4  # the chat run, the A2A task, the item and the scheduled run


async def test_a_queued_run_past_its_time_limit_ends_timeout_with_its_events(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker's clock for the run's working time and the attempt's end together (the
    worker's armed first, at the claim): stopped by it, the attempt still ends the run
    TIMEOUT itself — its error, its call cut short and its RUN_FINISHED on its events."""
    events: list[RunEvent] = []
    original = RunEvents.__init__

    def listening(self: RunEvents, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        self.listen(events.append)

    monkeypatch.setattr(RunEvents, "__init__", listening)

    @tool(side_effects="read")
    async def wait(seconds: float) -> str:
        """Wait a while."""
        await asyncio.sleep(seconds)
        return "waited"

    async def waits(input: Any, agent: Runtime) -> Any:
        return await agent.tools.call("wait", seconds=5)

    agent = arm(harness.wrap(waits, id="queued", run_timeout=0.3), [wait])
    handle = await agent.start("x", user="u")
    assert await harness.worker([agent]).run_once() is True
    record = await handle.status()
    assert record.status is RunStatus.TIMEOUT and record.error is not None
    assert record.error.message == "the run worked past its time limit of 0.3s"
    kinds = [e.type for e in events]
    assert kinds[-1] is RunEventType.RUN_FINISHED and events[-1].outcome is RunOutcome.TIMEOUT
    [result] = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert result.data["status"] == "timeout"


def test_an_agents_time_limit_is_a_number_of_seconds_over_zero(harness: Harness) -> None:
    with pytest.raises(ConfigurationError, match="slow: run_timeout is a number of seconds over 0"):
        harness.wrap(slow, id="slow", run_timeout=0)


async def test_a_run_past_its_deadline_ends_timeout_on_the_stream(harness: Harness) -> None:
    deadline = datetime.now(UTC) - timedelta(seconds=1)
    agent = harness.wrap(slow, id="slow")
    events = [e async for e in agent.stream("5", user="u", run_timeout=60, deadline=deadline)]
    error, finished = events[-2:]
    assert error.type is RunEventType.RUN_ERROR and error.error is not None
    assert error.error.code == "run_deadline"
    assert finished.outcome is RunOutcome.TIMEOUT
    record = await harness.runs.get(finished.run_id)
    assert record is not None and record.deadline == deadline


async def test_working_time_counts_across_a_crash(harness: Harness) -> None:
    crashes = [Crash()]

    async def billing(input: str, agent: Runtime) -> str:
        await asyncio.sleep(0.3)
        if crashes:
            raise crashes.pop()
        return "billed"

    store = harness.runs
    assert isinstance(store, LocalRuns)
    agent = harness.wrap(billing, id="billing")
    handle = await agent.start("x", user="u", run_timeout=0.5)
    worker = harness.worker([agent])
    claimed = await store.claim(worker.worker_id, [agent.id])
    assert claimed is not None and claimed.run.timeout_seconds == 0.5
    with pytest.raises(Crash):
        await agent.execute(
            Job(record=claimed.run, worker_id=worker.worker_id, lease_seconds=60, store=store)
        )
    lapse(store, handle.id)
    assert await worker.run_once()  # the next attempt: 0.2 s left of the run's 0.5
    done = await handle.result(wait=5)
    assert done.status is RunStatus.TIMEOUT and done.error is not None
    assert done.error.code == "run_timeout"
    record = await handle.status()
    assert record.attempt == 2 and record.worked_seconds >= 0.5


async def test_a_call_may_take_what_is_left_of_its_own_time_and_the_runs(
    harness: Harness,
) -> None:
    seen: dict[str, float | None] = {}

    @tool(side_effects="read", call_timeout=30)
    def look(sku: str) -> str:
        """Look a SKU up."""
        from trellis import current

        runtime = current()
        assert runtime is not None
        seen["call"] = runtime.remaining()
        return sku

    async def looking(input: str, agent: Runtime) -> str:
        seen["run"] = agent.remaining()
        return await agent.tools.call("look", sku="A")

    agent = arm(harness.wrap(looking, id="looking"), [look])
    await agent.run("x", user="u", run_timeout=10)
    assert seen["call"] is not None and seen["call"] <= 10  # the run's time is the tighter
    await agent.run("x", user="u")
    assert seen["run"] is None and seen["call"] is not None and 29 < seen["call"] <= 30


# --------------------------------------------------------------------------- model calls


class Slow(ScriptedChatModel):
    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(5)
        raise AssertionError("never")


class GivesUp(ScriptedChatModel):
    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("the model's own client gave up")


async def test_a_model_call_past_its_timeout_fails_the_run_retryably(harness: Harness) -> None:
    agent = harness.wrap(
        ReAct(system_prompt="s", model=Slow(turns=[]), call_timeout=0.05), id="slow"
    )
    result = await agent.run("q", user="u")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert result.error.code == "MODEL_TIMEOUT" and result.error.retryable
    assert result.error.category is ErrorCategory.TIMEOUT
    assert result.error.message == "the model did not answer within 0.05s: the step stalled"
    gives_up = harness.wrap(ReAct(system_prompt="s", model=GivesUp(turns=[])), id="gives-up")
    failed = await gives_up.run("q", user="u")
    assert failed.error is not None
    assert failed.error.message == "the model did not answer: the step stalled"


# --------------------------------------------------------------------------- version


async def test_runs_carry_the_agents_version_and_a_resume_on_another_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def asks(input: str, agent: Runtime) -> str:
        return await agent.ask("Go on?")

    async with Harness(config=Settings()) as h:
        old = h.wrap(asks, id="asks", version="2026.10")
        paused = await old.run("x", user="u")
        record = await h.runs.get(paused.run_id)
        assert record is not None and record.agent_version == "2026.10"
        async with Harness(config=Settings()) as deployed:
            deployed.runs = h.runs
            new = deployed.wrap(asks, id="asks", version="2026.11")
            assert paused.interrupt is not None
            with caplog.at_level(logging.WARNING, logger="trellis.run"):
                done = await new.resume(
                    paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u"
                )
    assert done.answer == "yes"
    assert f"run {paused.run_id} was started by asks 2026.10 and continues on 2026.11" in (
        caplog.text
    )


# --------------------------------------------------------------------------- cancel


async def test_a_run_in_this_process_is_cancelled_with_its_reason(harness: Harness) -> None:
    started = asyncio.Event()
    runs: list[str] = []

    async def waits(input: str, agent: Runtime) -> str:
        runs.append(agent.run_id)
        started.set()
        await asyncio.sleep(30)
        return "never"

    agent = harness.wrap(waits, id="waits")
    running = asyncio.create_task(agent.run("x", user="u"))
    await started.wait()
    record = await agent.cancel(runs[0], reason="a duplicate of run 7")
    assert record.status is RunStatus.CANCELLED
    assert (await running).status is RunStatus.CANCELLED

    started.clear()
    events: list[Any] = []

    async def watch() -> None:
        async for event in agent.stream("x", user="u"):
            events.append(event)

    streaming = asyncio.create_task(watch())
    await started.wait()
    await agent.cancel(runs[1])
    await streaming
    assert events[-1].outcome is RunOutcome.CANCELLED
    assert events[-1].data["reason"] == "cancelled"
    assert events[-1].data["spent"]["model_calls"] == 0  # a function: no model


async def test_a_run_stopped_twice_ends_once_with_the_first_reason(harness: Harness) -> None:
    """Two stops of a run at work here before it has ended (a cancel, and its hold refused
    meanwhile): one cancellation of its attempt — the second waits on the same end — and the
    run ends ``CANCELLED`` with the first one's reason."""
    started = asyncio.Event()
    runs: list[str] = []

    async def waits(input: str, agent: Runtime) -> str:
        runs.append(agent.run_id)
        started.set()
        await asyncio.sleep(30)
        return "never"

    agent = harness.wrap(waits, id="waits")
    events: list[Any] = []

    async def watch() -> None:
        async for event in agent.stream("x", user="u"):
            events.append(event)

    streaming = asyncio.create_task(watch())
    await started.wait()
    first = agent.stop(runs[0], "the first reason")
    second = agent.stop(runs[0], "the second reason")
    assert first is not None and second is first  # the same end
    await streaming
    assert events[-1].outcome is RunOutcome.CANCELLED
    assert events[-1].data["reason"] == "the first reason"


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_run_cancelled_in_its_process_has_its_end_in_the_runs_log_on_every_adapter(
    framework: str, tmp_path: Path
) -> None:
    """RUN-CANCEL-LOG: ``agent.cancel`` of a run whose tool works in this process, against a
    run store that keeps runs' events as agent-runs does (appended only while the run runs):
    the run's log in the store ends as the caller's stream does — the call cut short
    (``TOOL_CALL_RESULT``, ``cancelled``) and ``RUN_FINISHED`` ``CANCELLED`` with the reason —
    and the store's cancel ended it, keeping that reason."""
    started = asyncio.Event()

    @tool(side_effects="read")
    async def wait(seconds: int) -> str:
        """Wait a while."""
        started.set()
        await asyncio.sleep(seconds)
        return "waited"

    runs = LoggedRuns()
    events: list[RunEvent] = []
    async with Harness(
        config=Settings(host_execution="allow") if framework == "openai-sandbox" else Settings(),
        runs=runs,
    ) as h:
        target, tools = await ARMS[framework](h, [wait], tmp_path, [("wait", {"seconds": 60})])
        agent = arm(
            h.wrap(target, id=f"cancel-{framework}", framework_options=options_of(target)), tools
        )

        async def watch() -> None:
            async for event in agent.stream("wait", user="u"):
                events.append(event)

        running = asyncio.all_tasks()
        streaming = asyncio.create_task(watch())
        await asyncio.wait_for(started.wait(), 30)
        record = await agent.cancel(events[0].run_id, reason="enough")
        await asyncio.wait_for(streaming, 30)
        left = asyncio.all_tasks() - running
        # sse_starlette keeps one exit watcher per event loop, started by the first stream served
        # on it (the harness's MCP server for an ACP agent): the loop's, not the run's
        left = {t for t in left if getattr(t.get_coro(), "__name__", "") != "_shutdown_watcher"}
        assert left == set()  # nothing of the run is left running
    run_id = record.run_id
    assert record.status is RunStatus.CANCELLED
    logged = runs.logged(run_id)
    assert [(e.type, e.sequence) for e in logged] == [(e.type, e.sequence) for e in events]
    [cut] = [e for e in logged if e.type is RunEventType.TOOL_CALL_RESULT]
    assert cut.data["status"] == "cancelled"
    assert logged[-1].type is RunEventType.RUN_FINISHED
    assert logged[-1].outcome is RunOutcome.CANCELLED and logged[-1].data["reason"] == "enough"
    assert runs.cancelled == {run_id: "enough"}


@pytest.mark.host_execution
async def test_a_sandbox_still_closing_when_its_cancelled_run_ends_is_said_and_left_to_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``SandboxAgent``'s run cancelled in its process waits for the SDK to close its sandbox
    a bounded while (``SANDBOX_CLOSE_SECONDS``): one still closing then is said in a warning,
    never cancelled, and closes after the run."""
    from agents import RunConfig
    from agents.sandbox import SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    from trellis.harness.adapters import openai_agents

    started, deleted = asyncio.Event(), asyncio.Event()

    class Slow(UnixLocalSandboxClient):
        async def delete(self, session: Any) -> Any:
            await asyncio.sleep(0.5)
            try:
                return await super().delete(session)
            finally:
                deleted.set()

    @tool(side_effects="read")
    async def wait(seconds: int) -> str:
        """Wait a while."""
        started.set()
        await asyncio.sleep(seconds)
        return "waited"

    monkeypatch.setattr(openai_agents, "SANDBOX_CLOSE_SECONDS", 0.01)
    events: list[RunEvent] = []
    async with Harness(config=Settings(host_execution="allow")) as h:
        target, tools = await ARMS["openai-sandbox"](
            h, [wait], tmp_path, [("wait", {"seconds": 60})]
        )
        options = {"run_config": RunConfig(sandbox=SandboxRunConfig(client=Slow()))}
        agent = arm(h.wrap(target, id="cancel-closing", framework_options=options), tools)

        async def watch() -> None:
            async for event in agent.stream("wait", user="u"):
                events.append(event)

        streaming = asyncio.create_task(watch())
        await asyncio.wait_for(started.wait(), 30)
        await agent.cancel(events[0].run_id, reason="enough")
        await asyncio.wait_for(streaming, 30)
        assert not deleted.is_set()
        await asyncio.wait_for(deleted.wait(), 30)  # left to finish: it does
    warned = [e.data["message"] for e in events if e.data.get("code") == "sandbox"]
    assert warned == ["the sandbox was still closing after 0.01s: left to finish"]
    assert events[-1].outcome is RunOutcome.CANCELLED


async def test_a_run_whose_open_children_cannot_be_listed_keeps_its_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run's end is final before its open children are ended with it: a run store that
    cannot list them then is said in the log, and the run's result stands."""
    from trellis.harness.runs import LocalRuns
    from trellis.runs import RunsError

    class Unlisted(LocalRuns):
        def iterate(self, **kwargs: Any) -> Any:
            if kwargs.get("parent_run_id") is not None:
                raise RunsError("the run store is down", code="UNAVAILABLE", status=503)
            return super().iterate(**kwargs)

    async def answers(input: str, agent: Runtime) -> str:
        return f"re: {input}"

    async with Harness(config=Settings(), runs=Unlisted()) as h:
        with caplog.at_level(logging.WARNING, logger="trellis.run"):
            result = await h.wrap(answers, id="answers").run("x", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "re: x"
    assert "its open children could not be ended" in caplog.text


async def test_a_cancelled_queued_run_ends_cancelled_and_its_caller_too(
    harness: Harness,
) -> None:
    started = asyncio.Event()

    async def waits(input: str, agent: Runtime) -> str:
        started.set()
        await asyncio.sleep(30)
        return "never"

    agent = harness.wrap(waits, id="waits")
    handle = await agent.start("x", user="u")
    working = asyncio.create_task(harness.worker([agent]).run_once())
    await started.wait()
    assert (await agent.cancel(handle.id, reason="not needed")).status is RunStatus.CANCELLED
    assert await working

    started.clear()
    runs: list[str] = []

    async def noted(input: str, agent: Runtime) -> str:
        runs.append(agent.run_id)
        return await waits(input, agent)

    other = harness.wrap(noted, id="noted")
    running = asyncio.create_task(other.run("x", user="u"))
    await started.wait()
    running.cancel()  # its caller goes away too: the caller's cancel wins
    record = await other.cancel(runs[0], reason="dup")
    assert record.status is RunStatus.CANCELLED
    with pytest.raises(asyncio.CancelledError):
        await running


async def test_a_waiting_run_is_cancelled_at_once_and_an_ended_one_is_not(
    harness: Harness,
) -> None:
    async def asks(input: str, agent: Runtime) -> str:
        return await agent.ask("Go on?")

    agent = harness.wrap(asks, id="asks")
    paused = await agent.run("x", user="u")
    assert (await agent.cancel(paused.run_id)).status is RunStatus.CANCELLED
    handle = await agent.start("x", user="u")
    assert (await agent.cancel(handle.id, reason="not needed")).status is RunStatus.CANCELLED
    assert not await harness.worker([agent]).run_once()  # nothing left to claim
    with pytest.raises(ConflictError, match="already ended CANCELLED"):
        await agent.cancel(paused.run_id)
    with pytest.raises(NotFoundError):
        await agent.cancel("run_elsewhere")


async def test_a_run_cancelled_elsewhere_is_stopped_by_its_worker(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.runs import worker as claim_loop

    monkeypatch.setattr(claim_loop, "_sleep", lambda seconds: asyncio.sleep(0.01))
    started = asyncio.Event()

    async def waits(input: str, agent: Runtime) -> str:
        started.set()
        await asyncio.sleep(30)
        return "never"

    agent = harness.wrap(waits, id="waits")
    handle = await agent.start("x", user="u", run_timeout=60)
    working = asyncio.create_task(harness.worker([agent]).run_once())
    await started.wait()
    # another process cancels it: only agent-runs (here, the store) is told
    await harness.runs.cancel(handle.id, reason="dup", tenant=await harness._tenant())
    assert await asyncio.wait_for(working, 5)
    assert (await handle.status()).status is RunStatus.CANCELLED


async def test_a_cancelled_run_keeps_its_transcript_and_says_nothing_of_the_agent(
    memory_harness: Harness, memory_service: Any
) -> None:
    started = asyncio.Event()
    runs: list[str] = []

    async def waits(input: str, agent: Runtime) -> str:
        runs.append(agent.run_id)
        started.set()
        await asyncio.sleep(30)
        return "never"

    agent = memory_harness.wrap(waits, id="waits")
    running = asyncio.create_task(agent.run("reconcile March", user="u"))
    await started.wait()
    await agent.cancel(runs[0], reason="dup")
    assert (await running).status is RunStatus.CANCELLED
    await memory_harness.writes.drain()
    [batch] = memory_service.named("messages")
    assert [m["content"] for m in batch.body["messages"]] == ["reconcile March"]
    assert memory_service.named("feedback") == []  # no outcome: a cancel says nothing


# --------------------------------------------------------------------------- a call cut short


async def test_a_call_cut_short_before_it_runs_still_ends_on_the_stream(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call that does more than read is saved as started before it runs: cut short while
    that save waits (or, after it ran, while its hooks or its own save do), it ends on the
    stream all the same."""
    saving = asyncio.Event()

    async def progress(self: Runtime, *, now: bool) -> None:
        if now:
            saving.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(Runtime, "progress", progress)

    @tool(side_effects="write")
    def note(text: str) -> str:
        """Note something."""
        return text

    async def notes(input: Any, agent: Runtime) -> Any:
        return await agent.tools.call("note", text="x")

    agent = arm(harness.wrap(notes, id="noting"), [note])
    events: list[Any] = []

    async def watch() -> None:
        async for event in agent.stream("x", user="u"):
            events.append(event)

    watching = asyncio.create_task(watch())
    await saving.wait()
    await agent.cancel(events[0].run_id)
    await watching
    kinds = [e.type for e in events if e.tool_call_id is not None]
    assert kinds == [
        RunEventType.TOOL_CALL_START,
        RunEventType.TOOL_CALL_ARGS,
        RunEventType.TOOL_CALL_END,
        RunEventType.TOOL_CALL_RESULT,
    ]
    assert events[-2].data["status"] == "cancelled" and events[-1].outcome is RunOutcome.CANCELLED


async def test_a_call_a_framework_leaves_running_ends_with_the_attempt(harness: Harness) -> None:
    """A framework may run a tool in a task of its own and stop it only after the attempt
    ended (Claude's MCP server does): the attempt's end ends the call on the stream, once."""
    started = asyncio.Event()
    left: list[asyncio.Task[Any]] = []

    @tool(side_effects="read")
    async def wait(seconds: int) -> str:
        """Wait a while."""
        started.set()
        await asyncio.sleep(seconds)
        return "waited"

    async def leaves(input: Any, agent: Runtime) -> Any:
        left.append(asyncio.create_task(agent.tools.call("wait", seconds=30)))
        await asyncio.sleep(30)

    agent = arm(harness.wrap(leaves, id="leaving", run_timeout=0.3), [wait])
    events = [e async for e in agent.stream("x", user="u")]
    assert started.is_set()
    left[0].cancel()  # the framework stops it at last: nothing more on the stream
    with pytest.raises(asyncio.CancelledError):
        await left[0]
    kinds = [e.type for e in events]
    assert kinds.count(RunEventType.TOOL_CALL_END) == 1 and kinds[-1] is RunEventType.RUN_FINISHED
    [result] = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert result.data["status"] == "timeout"


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
@pytest.mark.parametrize("cut", ["paused", "cancelled", "timeout"])
async def test_a_call_cut_short_still_ends_on_the_stream_on_every_adapter(
    harness: Harness, framework: str, cut: str, tmp_path: Path
) -> None:
    """A call the run's attempt ends inside — it asked a person, the run was cancelled, or ran
    out of time — ends on the stream before the run does: ``TOOL_CALL_END``, and a
    ``TOOL_CALL_RESULT`` whose ``status`` says why."""
    started = asyncio.Event()

    @tool(side_effects="read")
    async def wait(seconds: int) -> str:
        """Wait a while (asking first, when the run is to pause)."""
        started.set()
        runtime = current()
        if cut == "paused" and runtime is not None:
            return str(await runtime.ask("Wait that long?"))
        await asyncio.sleep(seconds)
        return "waited"

    plan: list[Call] = [("wait", {"seconds": 30})]
    target, tools = await ARMS[framework](harness, [wait], tmp_path, plan)
    agent = arm(
        harness.wrap(target, id=f"cut-{framework}", framework_options=options_of(target)), tools
    )
    events: list[Any] = []

    async def watch() -> None:
        async for event in agent.stream(
            # Kimi takes a second or two to start: its time limit leaves it room to call
            "wait",
            user="u",
            run_timeout=(5 if framework == "kimi" else 3) if cut == "timeout" else 30,
        ):
            events.append(event)

    watching = asyncio.create_task(watch())
    await asyncio.wait_for(started.wait(), 20)
    if cut == "cancelled":
        await agent.cancel(events[0].run_id, reason="not needed")
    await watching
    kinds = [e.type for e in events]
    ended = kinds.index(RunEventType.TOOL_CALL_END)
    assert kinds[ended - 2 : ended + 2] == [
        RunEventType.TOOL_CALL_START,
        RunEventType.TOOL_CALL_ARGS,
        RunEventType.TOOL_CALL_END,
        RunEventType.TOOL_CALL_RESULT,
    ], kinds
    result = events[ended + 1]
    assert result.data["status"] == cut and result.data["output"] == CUT[cut].format(tool="wait")
    assert len({e.tool_call_id for e in events[ended - 2 : ended + 2]}) == 1
    assert kinds[-1] is RunEventType.RUN_FINISHED


class SlowChatModel(ScriptedChatModel):
    """A model whose every answer takes ``delay`` seconds: the run's time runs out while a
    model call is in flight."""

    delay: float = 5.0

    async def _agenerate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> Any:
        await asyncio.sleep(self.delay)
        return self._generate(messages, stop, None, **kw)


def _slow_graph(kind: str) -> Any:
    model = SlowChatModel(turns=["too late"])
    if kind == "react":
        return ReAct(system_prompt="You answer.", model=model)
    from langchain.agents import create_agent

    from trellis.harness.middleware import ModelHooks

    return create_agent(model, tools=[], middleware=[ModelHooks()])


@pytest.mark.parametrize("kind", ["react", "langgraph"])
async def test_a_deadline_during_a_model_call_ends_the_run_timeout(
    harness: Harness, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model call is bounded by what is left of the run's time: when that bound fires, the
    run is out of time — ``TIMEOUT``, not the model's ``MODEL_ERROR``. A slow machine sets the
    run up slowly, after its time began: the model call's bound then fires before the attempt's
    own clock, and its error reaches the attempt first (here: 0.1s of setup)."""
    started = pipeline._started

    def slow_setup(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.1)
        return started(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_started", slow_setup)
    agent = harness.wrap(_slow_graph(kind), id=f"slow-model-{kind}")
    result = await agent.run("hi", user="u", run_timeout=0.3)
    assert result.status is RunStatus.TIMEOUT, result.error
    assert result.error is not None and result.error.code == "run_timeout"
