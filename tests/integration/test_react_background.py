"""``ReAct``'s own sub-agents in the background, with no server to host
(``trellis.harness.background``, ``bridges.background_tasks.BackgroundTasks``): a turn starts a task
and replies at once, the chat takes new messages while it works, and its outcome comes back to
the chat — at the conversation's next turn, or by a turn of the chat's own when it is idle.
The tools are Deep Agents' async sub-agent tools, by name and arguments; the task is a child run
of the turn, at work in this process and held in the run store.

A chat turn here is what ``serve_chat`` starts (:func:`chatted`: a front end's run, which a
person reads); no model is called (each is scripted), and the sub-agents are functions or
scripted graphs whose work waits on a gate the test opens.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Final

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from tests.integration.test_react_async_subagent import RISKS, Model
from tests.support.arm import arm
from tests.support.skills import SkillStore
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.contracts import (
    ConfigurationError,
    InterruptDecision,
    InterruptResolution,
    RunEvent,
    RunStart,
    RunStatus,
)
from trellis.harness import admission, background, holding, pipeline, schedules
from trellis.harness.adapters.langgraph import notified
from trellis.harness.agent import Agent
from trellis.harness.agui import threads as threads_module
from trellis.harness.agui.threads import Threads
from trellis.harness.budget import LIMIT
from trellis.harness.conversation import Live, Mode, Turns
from trellis.harness.frontend import Frontend
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.result import Result
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox import default_files
from trellis.harness.skills import combine
from trellis.harness.tools.base import max_age

USER: Final = "ada"
ROOT: Final = Path(__file__).resolve().parents[2]
THREAD: Final = "chat-1"
START: Final = (
    "start_async_task",
    {"description": "lighthouses", "subagent_type": "research"},
)
TOOLS: Final = (
    "start_async_task",
    "check_async_task",
    "update_async_task",
    "cancel_async_task",
    "list_async_tasks",
)


async def chatted(
    agent: Agent, text: str, *, mode: Mode = Mode.QUEUE, user: str = USER, thread: str = THREAD
) -> Result:
    """A chat turn as ``serve_chat`` starts one: a front end's run, which a person reads."""
    record = await agent._opened(
        text, user=user, thread=thread, tenant=None, mode=mode, app=Frontend()
    )
    return await pipeline.attempt(agent, record, text, mode=mode)


async def until(check: Callable[[], Any], seconds: float = 10.0) -> None:
    async with asyncio.timeout(seconds):
        while not await _value(check()):  # noqa: ASYNC110 - another task's progress
            await asyncio.sleep(0.02)


async def _value(found: Any) -> Any:
    return await found if asyncio.iscoroutine(found) else found


def told(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """The task updates among ``messages``: each notification's data (its ``TaskEvent``)."""
    return [
        (notified(m) or {}).get("data") or {}
        for m in messages
        if (notified(m) or {}).get("source") == "async_subagent"
    ]


def results(messages: list[BaseMessage]) -> list[str]:
    return [str(m.content) for m in messages if isinstance(m, ToolMessage)]


class Gate:
    """The sub-agent's work, held until the test opens it."""

    def __init__(self) -> None:
        self.opened = asyncio.Event()
        self.started: list[str] = []

    async def researcher(self, input: str, agent: Runtime) -> str:
        """Research a topic in depth."""
        self.started.append(input)
        await self.opened.wait()
        return f"FOUND: {input}"


@pytest.fixture
def gate() -> Gate:
    return Gate()


@pytest.fixture(autouse=True)
def a_machine_at_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    """How many unfinished tasks a chat may have is the admission limit, which falls while the
    machine is under pressure: each test has one of its own that reads no machine (4 at
    first), whatever else runs on this one."""
    monkeypatch.setattr(admission, "ADMISSION", admission.Admission())


def chat(harness: Harness, gate: Gate, model: Model, **more: Any) -> Agent:
    research = harness.wrap(gate.researcher, id="research")
    return harness.wrap(ReAct("You help.", model, subagents=[research], **more), id="chat")


async def task_run(harness: Harness, parent: str) -> Any:
    """The background task's run the turn ``parent`` started."""
    [child] = [c async for c in harness.runs.iterate(parent_run_id=parent)]
    found = await harness.runs.get(child.run_id)
    assert found is not None
    return found


# --------------------------------------------------------------------------- start, chat on
async def test_a_turn_starts_a_task_and_replies_at_once(harness: Harness, gate: Gate) -> None:
    model = Model(turns=[START, "I started the research."])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    assert first.status is RunStatus.SUCCESS and first.answer == "I started the research.", (
        first.error,
        first.interrupt,
    )
    assert set(TOOLS) <= set(model.requests[0]["tools"])  # Deep Agents' five, offered
    [said] = results(model.seen[1])
    task = await task_run(harness, first.run_id)
    assert said == f"Launched async subagent. task_id: {task.thread_id}"
    # the turn ended while its task could not (held): a child run of the turn, still at work
    assert task.status is RunStatus.RUNNING and task.parent_run_id == first.run_id
    assert task.metadata[background.BACKGROUND]["name"] == "research"
    await until(lambda: gate.started == ["lighthouses"])
    assert harness.holds.holds(task.run_id)  # held in the run store while it works
    gate.opened.set()
    await until(lambda: _final(harness, task.run_id))


async def _final(harness: Harness, run_id: str) -> bool:
    found = await harness.runs.get(run_id)
    return found is not None and found.final


async def test_a_second_message_is_answered_while_the_task_runs(
    harness: Harness, gate: Gate
) -> None:
    model = Model(turns=[START, "Started.", "4"])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    second = await chatted(agent, "what is 2+2?")
    assert second.status is RunStatus.SUCCESS and second.answer == "4", second.error
    task = await task_run(harness, first.run_id)
    assert task.status is RunStatus.RUNNING  # answered while the task could not end
    assert not told(model.seen[2])  # it works: nothing to tell
    gate.opened.set()


async def test_the_result_arrives_at_the_next_turn_before_its_model_call(
    memory_harness: Harness,
    memory_service: Any,
    gate: Gate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The task ended while the chat was busy (a turn at work on another server: no turn of
    the chat's own starts), so the next turn's model is given its result first: a message after
    the user's question that the user did not type (langchain-core's notification metadata,
    Deep Agents' shape). The user's question is still the turn's; the notification is recorded
    as one; the turn after is not told again."""
    monkeypatch.setattr(background, "idle", _busy)

    def answers(messages: list[BaseMessage]) -> str:
        [update] = told(messages)
        return f"Your research is back: {update['status']}"

    model = Model(turns=[START, "Started.", answers, "Nothing new."])
    agent = chat(memory_harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(memory_harness, first.run_id)
    gate.opened.set()
    await until(lambda: _final(memory_harness, task.run_id))
    second = await chatted(agent, "anything new?")
    assert second.answer == "Your research is back: success", second.error
    shown = model.seen[2]
    # the user's question (with memory's context, as its question carries it), then the update
    assert isinstance(shown[-2], HumanMessage) and shown[-2].text.endswith("anything new?")
    assert notified(shown[-1]) is not None and "FOUND: lighthouses" in str(shown[-1].content)
    assert told(shown) == [
        {
            "task_id": task.thread_id,
            "agent_name": "research",
            "status": "success",
            "run_id": task.run_id,
        }
    ]
    kept = [m for msgs in memory_service.threads.values() for m in msgs]
    noted = [m for m in kept if "notification" in (m["custom_metadata"].get("run_record") or {})]
    assert len(noted) == 1 and noted[0]["role"] == "USER"
    third = await chatted(agent, "and now?")
    assert third.answer == "Nothing new."
    # the earlier notification is in its history, as one; nothing new is told
    assert len(told(model.seen[3])) == 1


async def _busy(*args: Any, **kwargs: Any) -> bool:
    return False


# --------------------------------------------------------------------------- an idle chat
async def test_an_idle_chat_gets_the_result_by_a_turn_of_its_own_on_its_thread_stream(
    harness: Harness, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task ends while no turn works in the chat: a turn of the chat's own starts in its
    thread — a run of the agent whose input is the notification, which its model answers — and
    the thread's stream (``GET /agui/threads/{thread}/events``) delivers its reply as it
    delivers a scheduled run's. The next turn is not told again."""
    monkeypatch.setattr(threads_module, "POLL_SECONDS", 0.01)

    def reports(messages: list[BaseMessage]) -> str:
        [update] = told(messages)
        return f"The research on lighthouses is done ({update['status']})."

    model = Model(turns=[START, "Started.", reports, "Nothing else."])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    chunks: list[str] = []

    async def follow() -> None:
        async for chunk in Threads(agent).stream(LOCAL_TENANT, USER, THREAD, None):
            chunks.append(chunk)

    following = asyncio.create_task(follow())
    try:
        await until(lambda: chunks)  # the first turn, replayed
        gate.opened.set()
        await until(lambda: any("is done (success)" in c for c in chunks))
    finally:
        following.cancel()
        await asyncio.gather(following, return_exceptions=True)
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    assert len(runs) == 2
    own = await harness.runs.get(runs[0].run_id)
    assert own is not None and own.status is RunStatus.SUCCESS
    assert own.metadata[background.NOTIFIED]["task_id"] == task.thread_id
    assert notified(model.seen[2][-1]) is not None  # its question: the notification
    later = await chatted(agent, "anything else?")
    assert later.answer == "Nothing else." and len(told(model.seen[3])) == 1  # in its history


async def test_a_chat_with_a_turn_waiting_for_a_person_is_not_idle_however_many_turns_ended_since(
    harness: Harness, gate: Gate
) -> None:
    """An earlier turn of the chat waits for a person (its call of ``publish``), and six later
    turns ended since: the task's outcome starts no turn of the chat's own — the chat is not
    idle — and the conversation's next turn gives its model the outcome."""
    later = [f"Answer {n}." for n in range(6)]
    model = Model(turns=[("publish", {"topic": "tides"}), *later, START, "Started.", "Back."])
    research = harness.wrap(gate.researcher, id="research")
    agent = harness.wrap(
        ReAct("You help.", model, tools=[publish], subagents=[research]), id="chat"
    )
    waiting = await chatted(agent, "publish the tides report")
    assert waiting.status is RunStatus.PAUSED, waiting.error
    for n in range(6):
        assert (await chatted(agent, f"question {n}")).answer == f"Answer {n}."
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    gate.opened.set()
    await until(lambda: _final(harness, task.run_id))
    await until(lambda: not harness.background.at_work(task.run_id))  # its outcome handed on
    assert await _own_turns(harness) == 0
    assert (await chatted(agent, "anything new?")).answer == "Back."
    assert [u["status"] for u in told(model.seen[-1])] == ["success"]


def ends_in_the_tail(agent: Agent, gate: Gate, monkeypatch: pytest.MonkeyPatch) -> None:
    """The task the chat's first turn started ends after that turn's last look at it
    (``background.left`` finds it working) and before the turn has let go of the chat: the turn
    goes on only once the task's outcome has looked for a turn of the chat at work."""
    looked = asyncio.Event()
    live, left = Turns.live, background.left

    def looking(turns: Turns, key: str) -> Live | None:
        if turns is agent.turns:  # the chat's: the outcome's look (no turn starts meanwhile)
            looked.set()
        return live(turns, key)

    async def finishing(*args: Any) -> None:
        await left(*args)  # the turn's last look: its task works
        if not gate.opened.is_set():  # the turn that started it: the task ends now
            monkeypatch.setattr(Turns, "live", looking)
            gate.opened.set()
            await looked.wait()

    monkeypatch.setattr(background, "left", finishing)


async def test_an_outcome_reached_while_the_turn_is_finishing_is_told_once_the_turn_ends(
    harness: Harness, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task ends after its turn's last look and before the turn has let go of the chat —
    too late for the turn, too early for an idle chat (:func:`ends_in_the_tail`): a turn of the
    chat's own tells it once that turn has let go."""

    def reports(messages: list[BaseMessage]) -> str:
        [update] = told(messages)
        return f"The research on lighthouses is done ({update['status']})."

    model = Model(turns=[START, "Started.", reports])
    agent = chat(harness, gate, model)
    ends_in_the_tail(agent, gate, monkeypatch)
    first = await chatted(agent, "research lighthouses")
    assert first.answer == "Started." and len(model.seen) == 2, first.error
    task = await task_run(harness, first.run_id)
    await until(lambda: _told_once(harness))
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    own = await harness.runs.get(runs[0].run_id)
    assert own is not None and own.metadata[background.NOTIFIED]["task_id"] == task.thread_id
    assert own.output == "The research on lighthouses is done (success)."


async def test_an_outcome_that_cannot_be_told_once_the_turn_let_go_is_logged_not_raised(
    harness: Harness,
    gate: Gate,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The outcome held off by a finishing turn (:func:`ends_in_the_tail`) is told by that
    turn's own task once it let go: what fails then is said in the log, and the turn ends as it
    did."""

    async def refused(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the run store is out of reach")

    agent = chat(harness, gate, Model(turns=[START, "Started."]))
    ends_in_the_tail(agent, gate, monkeypatch)
    monkeypatch.setattr(background, "notify", refused)
    with caplog.at_level(logging.ERROR, logger="trellis.harness"):
        first = await chatted(agent, "research lighthouses")
    assert first.status is RunStatus.SUCCESS and first.answer == "Started.", first.error
    task = await task_run(harness, first.run_id)
    assert f"background task {task.run_id}: its outcome not delivered" in caplog.text
    assert "the run store is out of reach" in caplog.text
    assert await _own_turns(harness) == 0


async def test_an_outcome_a_turn_already_told_is_quiet_when_a_turn_of_its_own_tells_it(
    harness: Harness, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn of the chat's own for an outcome the conversation's model was told already (the
    task list it carries says so: a server that found the chat idle a moment late) calls no
    model and is not delivered — it answers as a scheduled run with nothing to report does;
    and one outcome starts one such turn, however often it is told."""
    monkeypatch.setattr(background, "idle", _busy)
    model = Model(turns=[START, "Started.", "Back: success."])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    gate.opened.set()
    await until(lambda: _final(harness, task.run_id))
    assert (await chatted(agent, "anything new?")).answer == "Back: success."  # told here
    ended = await harness.runs.get(task.run_id)
    assert ended is not None
    update = background.update_of({"task_id": task.thread_id, "agent_name": "research"}, ended)
    assert update is not None
    calls, origin = len(model.seen), ended.metadata[background.BACKGROUND]
    told = [
        background.notify(agent, ended, update, user=USER, thread=THREAD, origin=origin)
        for _ in range(2)
    ]
    read = harness.runs.get

    async def slow(*args: Any, **kwargs: Any) -> Any:  # a store across the network: both read
        found = await read(*args, **kwargs)
        await asyncio.sleep(0.01)  # before either starts it
        return found

    monkeypatch.setattr(harness.runs, "get", slow)
    await asyncio.gather(*told)  # at once: one starts it, the other finds it at work
    monkeypatch.setattr(harness.runs, "get", read)
    await background.notify(agent, ended, update, user=USER, thread=THREAD, origin=origin)
    await until(lambda: _all_final(harness))
    assert await _own_turns(harness) == 1
    [own] = [
        r
        async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)
        if r.run_id not in (first.run_id,)
    ][:1]
    found = await harness.runs.get(own.run_id)
    assert found is not None and background.NOTIFIED in found.metadata
    assert (found.status, found.output) == (RunStatus.SUCCESS, schedules.NO_REPORT)
    assert len(model.seen) == calls  # no model call


async def test_one_outcome_told_by_two_servers_at_once_is_one_turn_run_by_one(
    workers: tuple[Harness, Harness], gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two servers sharing the run store tell a task's outcome to the idle chat at the same
    moment: both find no turn for it and start one — the run store answers the second start
    with the first's run, which names the server that made it — so one server runs the turn
    and the other leaves it: one turn for the outcome."""
    monkeypatch.setattr(background, "idle", _busy)
    first_h, second_h = workers
    model = Model(turns=[START, "Started.", "Back: success."])
    here, there = (chat(h, gate, model) for h in workers)
    first = await chatted(here, "research lighthouses")
    task = await task_run(first_h, first.run_id)
    gate.opened.set()
    await until(lambda: _final(first_h, task.run_id))
    assert (await chatted(here, "anything new?")).answer == "Back: success."
    ended = await first_h.runs.get(task.run_id)
    assert ended is not None
    update = background.update_of({"task_id": task.thread_id, "agent_name": "research"}, ended)
    assert update is not None
    origin = ended.metadata[background.BACKGROUND]
    store = first_h.runs
    read = store.get

    async def slow(*args: Any, **kwargs: Any) -> Any:  # a store across the network: both read
        found = await read(*args, **kwargs)
        await asyncio.sleep(0.01)  # before either starts it
        return found

    monkeypatch.setattr(store, "get", slow)
    await asyncio.gather(
        background.notify(here, ended, update, user=USER, thread=THREAD, origin=origin),
        background.notify(there, ended, update, user=USER, thread=THREAD, origin=origin),
    )
    monkeypatch.setattr(store, "get", read)
    await until(lambda: _all_final(first_h))
    assert await _own_turns(first_h) == 1
    # nothing left at work on either server — an attempt's task is forgotten once it is done,
    # after its run's end is written (a loaded machine reads the store between the two)
    await until(lambda: not second_h.background._at_work and not first_h.background._at_work)


async def _own_turns(harness: Harness) -> int:
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    found = [await harness.runs.get(r.run_id) for r in runs]
    return sum(1 for r in found if r is not None and background.NOTIFIED in r.metadata)


async def _told_once(harness: Harness) -> bool:
    """Whether the chat's own turn for the outcome ran, and every turn of the chat ended."""
    return await _own_turns(harness) == 1 and await _all_final(harness)


async def _all_final(harness: Harness) -> bool:
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    return all(r.status.final for r in runs)


# --------------------------------------------------------------------------- the four other tools
_TASK_ID: Final = re.compile(r"task_[0-9a-f]{16,32}")


def with_task(name: str, **args: Any) -> Callable[[list[BaseMessage]], Any]:
    """A call of ``name`` with the last task id the model can read in what it is shown."""

    def turn(messages: list[BaseMessage]) -> Any:
        found = [i for m in messages for i in _TASK_ID.findall(str(m.content))]
        return (name, {"task_id": found[-1], **args}) if found else "No task id."

    return turn


def says_what_the_tool_said(messages: list[BaseMessage]) -> str:
    return str(messages[-1].content)


def reports_the_task(messages: list[BaseMessage]) -> str:
    """A start's answer as a model gives it: what it started, naming the task."""
    return f"Started the research: {str(messages[-1].content).rsplit(' ', 1)[-1]}"


async def test_check_list_and_cancel_reach_the_task(harness: Harness, gate: Gate) -> None:
    model = Model(
        turns=[
            START,
            reports_the_task,
            with_task("check_async_task"),
            says_what_the_tool_said,
            ("list_async_tasks", {}),
            says_what_the_tool_said,
            with_task("cancel_async_task"),
            says_what_the_tool_said,
            ("list_async_tasks", {"status_filter": "running"}),
            says_what_the_tool_said,
        ]
    )
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    checked = await chatted(agent, "how is it going?")
    assert checked.status is RunStatus.SUCCESS, (checked.error, checked.answer)
    assert json.loads(checked.answer) == {"status": "running", "thread_id": task.thread_id}
    listed = await chatted(agent, "which tasks are there?")
    assert listed.answer == (
        f"1 tracked task(s):\n- task_id: {task.thread_id}  agent: research  status: running"
    )
    cancelled = await chatted(agent, "stop it")  # a write, announced: nobody is asked
    assert cancelled.status is RunStatus.SUCCESS, cancelled.error
    assert cancelled.answer == f"Cancelled async subagent task: {task.thread_id}"
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.status is RunStatus.CANCELLED
    assert not harness.background.at_work(task.run_id)  # its attempt stopped here too
    none = await chatted(agent, "anything running?")
    assert none.answer == "No async subagent tasks tracked."


async def test_arch_14_the_five_tools_do_here_what_they_do_on_a_server(
    harness: Harness, gate: Gate
) -> None:
    """One interface, governed one way wherever the task runs (ARCH-14): the run's tool set
    has each of the five with the risk Deep Agents' own has on a server, and a write's result
    is the record of what was done — never out of date."""
    agent = chat(harness, gate, Model(turns=[]))
    own = {spec.name: spec for spec in await agent.adapter.native(agent.target)}
    assert {name: own[name].side_effects for name in TOOLS} == RISKS
    assert {name: max_age(own[name]) for name in TOOLS} == {
        "start_async_task": None,
        "update_async_task": None,
        "cancel_async_task": None,
        "check_async_task": 0.0,
        "list_async_tasks": 0.0,
    }


@pytest.mark.parametrize("name", TOOLS)
async def test_arch_14_a_read_runs_and_a_write_is_announced_and_none_asks_a_person(
    harness: Harness, gate: Gate, name: str
) -> None:
    """In a chat a person reads, as on a server: a check and the list run, a start, an update
    and a cancel are announced on the run's stream, and nobody is asked about any (the tool
    catalog may say more)."""
    args = {"description": "d", "subagent_type": "research", "task_id": "t", "message": "m"}
    agent = chat(harness, gate, Model(turns=[(name, args), "done"]))
    record = await agent._opened("go", user=USER, thread=THREAD, tenant=None, app=Frontend())
    events: list[RunEvent] = []
    done = await pipeline.attempt(agent, record, "go", listener=events.append)
    assert done.status is RunStatus.SUCCESS, done.error  # it ran: no pause for an approval
    notices = [e.data["tool"] for e in events if e.data.get("name") == "tool_notice"]
    assert notices == ([name] if RISKS[name] == "write" else [])
    gate.opened.set()


async def test_a_check_of_a_finished_task_has_its_result(harness: Harness, gate: Gate) -> None:
    model = Model(turns=[START, reports_the_task])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    gate.opened.set()
    await until(lambda: _final(harness, task.run_id))
    await until(lambda: _all_final(harness))  # the idle chat was told
    model.turns += [with_task("check_async_task"), says_what_the_tool_said]
    checked = await chatted(agent, "what did it find?")
    assert json.loads(checked.answer) == {
        "status": "success",
        "thread_id": task.thread_id,
        "result": "FOUND: lighthouses",
    }


async def test_a_cancel_of_a_task_that_had_ended_says_how_it_ended_and_cancels_nothing(
    harness: Harness, gate: Gate
) -> None:
    """The model cancels a task whose run ended first: nothing is stopped, and the cancel
    answers how the task ended, with its result, as a check does — never "Cancelled", which
    the model believes and the task's record then keeps, so no later read tells the outcome.
    Seen on a real model: a refund task that had finished was told cancelled, and the chat
    later said it never finished and had no code for it."""
    model = Model(turns=[START, reports_the_task])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    gate.opened.set()
    await until(lambda: _final(harness, task.run_id))
    await until(lambda: _all_final(harness))  # the idle chat was told
    model.turns += [
        with_task("cancel_async_task"),
        says_what_the_tool_said,
        ("list_async_tasks", {}),
        says_what_the_tool_said,
    ]
    stopped = await chatted(agent, "stop it")
    assert stopped.status is RunStatus.SUCCESS, stopped.error
    assert "FOUND: lighthouses" in str(stopped.answer)  # how it ended: not "Cancelled"
    state = {"status": "success", "thread_id": task.thread_id, "result": "FOUND: lighthouses"}
    assert stopped.answer == background.ENDED.format(
        task_id=task.thread_id, state=json.dumps(state)
    )
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.status is RunStatus.SUCCESS
    listed = await chatted(agent, "which tasks are there?")
    assert listed.answer == (
        f"1 tracked task(s):\n- task_id: {task.thread_id}  agent: research  status: success"
    )


@pytest.mark.parametrize("strategy", ["interrupt", "enqueue"])
async def test_an_update_sends_the_task_new_instructions_as_its_update_strategy_says(
    harness: Harness, strategy: str
) -> None:
    """``update_async_task`` follows Deep Agents' ``update_strategy``: a follow-up is a new run
    of the task's own conversation, under the same task id — ``interrupt`` (the default)
    cancels the run at work first (``conversation.Mode.INTERRUPT``), ``enqueue`` waits for it
    (``Mode.QUEUE``)."""
    release = asyncio.Event()
    heard: list[str] = []

    async def writer(input: str, agent: Runtime) -> str:
        """Write on a topic."""
        heard.append(input)
        if input == "lighthouses":
            await release.wait()
        return f"WROTE: {input}"

    model = Model(
        turns=[
            ("start_async_task", {"description": "lighthouses", "subagent_type": "writer"}),
            reports_the_task,
            with_task("update_async_task", message="shorter, please"),
            says_what_the_tool_said,
        ]
    )
    wrapped = harness.wrap(writer, id="writer")
    agent = harness.wrap(ReAct("You help.", model, subagents=[wrapped]), id="chat")
    if strategy == "enqueue":  # a wrapped agent's tasks: the strategy its ReAct gives them
        _found_in(agent.target).offered.strategies["writer"] = Mode.QUEUE
    first = await chatted(agent, "write about lighthouses")
    task = await task_run(harness, first.run_id)
    await until(lambda: heard == ["lighthouses"])
    updated = await chatted(agent, "make it shorter")
    assert updated.status is RunStatus.SUCCESS, updated.error
    [said] = results(model.seen[3])
    if strategy == "interrupt":
        assert said == f"Updated async subagent. task_id: {task.thread_id}"
        await until(lambda: heard == ["lighthouses", "shorter, please"])
        stopped = await harness.runs.get(task.run_id)
        assert stopped is not None and stopped.status is RunStatus.CANCELLED
    else:
        assert said == (
            "Queued follow-up to async subagent without interrupting its current run. "
            f"task_id: {task.thread_id}"
        )
        await asyncio.sleep(0.2)
        assert heard == ["lighthouses"]  # it waits for the run at work
        release.set()
        await until(lambda: heard == ["lighthouses", "shorter, please"])
        done = await harness.runs.get(task.run_id)
        assert done is not None and done.status is RunStatus.SUCCESS
    follow = [r async for r in harness.runs.iterate(agent_id="writer") if r.run_id != task.run_id]
    [later] = [await harness.runs.get(r.run_id) for r in follow]
    assert later is not None and later.thread_id == task.thread_id  # the task's conversation
    release.set()


def _found_in(graph: Any) -> Any:
    from trellis.harness.bridges.background_tasks import BackgroundTasks

    for node in graph.builder.nodes.values():
        runnable = getattr(node, "runnable", None)
        func = getattr(runnable, "afunc", None) or getattr(runnable, "func", None)
        owner = getattr(func, "__self__", None)
        if isinstance(owner, BackgroundTasks):
            return owner
    raise AssertionError("no BackgroundTasks in the graph")


# --------------------------------------------------------------------------- with the turn
async def test_cancelling_the_turn_cancels_its_tasks(harness: Harness, gate: Gate) -> None:
    model = Model(turns=[START, "never said"], hold_from=1)
    agent = chat(harness, gate, model)
    turn = asyncio.create_task(chatted(agent, "research lighthouses"))
    await until(lambda: gate.started)  # the task works; the turn's next model call hangs
    [run_id] = agent.running
    task = await task_run(harness, run_id)
    await agent.cancel(run_id, reason="the user stopped the turn")
    assert (await turn).status is RunStatus.CANCELLED
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.status is RunStatus.CANCELLED
    await until(lambda: not harness.background.at_work(task.run_id))  # stopped here too


async def test_two_tasks_at_once(harness: Harness, gate: Gate) -> None:
    both = [
        ("start_async_task", {"description": "lighthouses", "subagent_type": "research"}),
        ("start_async_task", {"description": "tides", "subagent_type": "research"}),
    ]
    model = Model(turns=[both, "Started both.", ("list_async_tasks", {}), says_what_the_tool_said])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses and tides")
    assert first.answer == "Started both.", first.error
    await until(lambda: sorted(gate.started) == ["lighthouses", "tides"])  # at once
    tasks = [c async for c in harness.runs.iterate(parent_run_id=first.run_id)]
    assert len(tasks) == 2 and all(t.status is RunStatus.RUNNING for t in tasks)
    listed = await chatted(agent, "which tasks?")
    assert listed.answer.startswith("2 tracked task(s):"), listed.answer
    gate.opened.set()
    await until(lambda: _all_ended(harness, [t.run_id for t in tasks]))


async def _all_ended(harness: Harness, run_ids: list[str]) -> bool:
    found = [await harness.runs.get(r) for r in run_ids]
    return all(r is not None and r.final for r in found)


async def test_a_run_nobody_reads_hands_its_sub_agents_work_in_the_foreground(
    harness: Harness, gate: Gate
) -> None:
    """The tools are offered where ``ask_user`` is: a chat a person reads. A run started from
    code (``agent.run``) has nobody to deliver an outcome to: its sub-agents are called in its
    turn (a wrapped agent's own tool), and no task is started."""
    model = Model(turns=[("research", {"message": "lighthouses"}), says_what_the_tool_said])
    agent = chat(harness, gate, model)
    gate.opened.set()
    done = await agent.run("research lighthouses", user=USER, thread=THREAD)
    assert done.answer == "FOUND: lighthouses", done.error
    assert not set(TOOLS) & set(model.requests[0]["tools"])


# --------------------------------------------------------------------------- limits
class Waits(Model):
    """A scripted model whose second call first waits for ``before_second`` (the task to end
    while the turn works: its outcome comes after the turn's final answer)."""

    before_second: Any = None

    async def _agenerate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        if len(self.seen) == 1 and self.before_second is not None:
            await self.before_second()
        return await super()._agenerate(messages, *args, **kwargs)


async def test_the_extra_model_turn_counts_against_max_steps(harness: Harness, gate: Gate) -> None:
    """An outcome after the final answer gives the model another turn — a model call as any:
    past ``max_steps`` it is not made, and the run ends with the answer it had — the step
    limit's own (the model told the limit is reached), so ``PARTIAL``."""

    async def ended() -> None:
        gate.opened.set()
        await until(lambda: not harness.background._at_work)

    model = Waits(turns=[START, "Started; I will tell you.", "never said"], before_second=ended)
    agent = chat(harness, gate, model, max_steps=1)
    first = await chatted(agent, "research lighthouses")
    assert LIMIT.format(limit=1) in str(model.seen[1][-1].content)
    assert first.status is RunStatus.PARTIAL, first.error
    assert first.answer == "Started; I will tell you."
    assert not told(model.seen[1])  # its last read before the answer: the task still worked
    assert model.turns == ["never said"]  # no turn was left for it
    # its outcome was not read into a turn the model never got: a turn of the chat's own
    # tells it once the turn ended
    model.turns = ["The research is done."]
    await until(lambda: _told_once(harness))
    assert len(told(model.seen[2])) == 1


async def test_the_extra_model_turn_tells_the_outcome_within_max_steps(
    harness: Harness, gate: Gate
) -> None:
    """Within ``max_steps``, an outcome after the final answer gives the model another turn,
    which tells it."""

    async def ended() -> None:
        gate.opened.set()
        await until(lambda: not harness.background._at_work)

    model = Waits(turns=[START, "Started.", says_what_the_tool_said], before_second=ended)
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    assert first.status is RunStatus.SUCCESS, first.error
    assert "FOUND: lighthouses" in first.answer and len(told(model.seen[2])) == 1


async def test_a_task_keeps_to_its_own_sub_agents_max_steps(harness: Harness) -> None:
    """The task is a run of its sub-agent, with its sub-agent's limits: a ``ReAct`` sub-agent
    with ``max_steps=1`` answers after one step, told it reached its limit, and that answer is
    the task's result — a run stopped at its limit (``PARTIAL``), not one that finished."""

    @tool(side_effects="read")
    def look(topic: str) -> str:
        """Look a topic up."""
        return f"seen {topic}"

    inner = Model(turns=[("look", {"topic": "a"}), "AT THE LIMIT", ("look", {"topic": "b"})])
    research = harness.wrap(ReAct("You research.", inner, tools=[look], max_steps=1), id="research")
    model = Model(turns=[START, "Started.", "told"])
    agent = harness.wrap(ReAct("You help.", model, subagents=[research]), id="chat")
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    await until(lambda: _final(harness, task.run_id))
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and (ended.status, ended.output) == (RunStatus.PARTIAL, "AT THE LIMIT")
    assert inner.turns == [("look", {"topic": "b"})]  # never a second step


# --------------------------------------------------------------------------- Deep Agents' own
async def test_a_deep_agents_sub_agent_runs_in_the_background_too(harness: Harness) -> None:
    """A ``SubAgent`` dict runs as its compiled graph — the graph Deep Agents' ``task`` tool
    runs — in a run of its own, a child of the turn (its agent: the parent's id and its
    name)."""
    notes = {
        "name": "notes",
        "description": "Takes notes on a topic.",
        "system_prompt": "You take notes.",
        "model": Model(turns=["NOTES: lighthouses"]),
        "tools": [],
    }
    model = Model(
        turns=[
            ("start_async_task", {"description": "lighthouses", "subagent_type": "notes"}),
            "Started.",
            "told",
        ]
    )
    agent = harness.wrap(ReAct("You help.", model, subagents=[notes]), id="chat")
    first = await chatted(agent, "take notes on lighthouses")
    assert first.status is RunStatus.SUCCESS, first.error
    task = await task_run(harness, first.run_id)
    assert task.agent_id == "chat.notes"
    await until(lambda: _final(harness, task.run_id))
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and (ended.status, ended.output) == (
        RunStatus.SUCCESS,
        "NOTES: lighthouses",
    )


def reviewing(name: str) -> Any:
    """A skill source with the one skill ``name``."""
    store = SkillStore()
    store.put(name, f"Follow {name}.", description=f"What {name} is for.")
    return combine(store)


@pytest.mark.parametrize("parents", [None, "tone"], ids=["parent-without", "parent-with"])
async def test_a_sub_agent_in_the_background_keeps_the_skills_it_carries(
    harness: Harness, parents: str | None
) -> None:
    """A compiled sub-agent with skills of its own (``ReAct(skills=)``) works in the background
    with them, listed and loaded, whatever its parent was given."""
    helper = Model(turns=[("load_skill", {"name": "sql-review"}), "reviewed"])
    reviewer = {
        "name": "reviewer",
        "description": "Reviews SQL.",
        "runnable": ReAct("You review.", helper, skills=reviewing("sql-review")),
    }
    start = ("start_async_task", {"description": "a query", "subagent_type": "reviewer"})
    given = reviewing(parents) if parents else None
    react = ReAct("You help.", Model(turns=[start, "ok"]), subagents=[reviewer], skills=given)
    agent = harness.wrap(react, id="chat")
    sources = list(agent.sources)
    first = await chatted(agent, "review it")
    assert first.status is RunStatus.SUCCESS, first.error
    task = await task_run(harness, first.run_id)
    await until(lambda: _final(harness, task.run_id))
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.status is RunStatus.SUCCESS, ended
    assert "- sql-review: What sql-review is for." in str(helper.seen[0])
    [loaded] = results(helper.seen[1])
    assert "Follow sql-review." in loaded
    assert agent.sources == sources  # the parent's own are as they were


async def test_a_sub_agent_in_the_background_has_its_parents_skills(harness: Harness) -> None:
    """``ReAct(skills=)`` gives its helpers the skills too: one that carries none of its own is
    told them and loads one in the background, as in the turn itself."""
    helper = Model(turns=[("load_skill", {"name": "tone"}), "noted"])
    notes = {
        "name": "notes",
        "description": "Takes notes.",
        "system_prompt": "You take notes.",
        "model": helper,
    }
    start = ("start_async_task", {"description": "tides", "subagent_type": "notes"})
    model = Model(turns=[start, "ok"])
    react = ReAct("You help.", model, subagents=[notes], skills=reviewing("tone"))
    first = await chatted(harness.wrap(react, id="chat"), "take notes")
    task = await task_run(harness, first.run_id)
    await until(lambda: _final(harness, task.run_id))
    assert "- tone: What tone is for." in str(helper.seen[0])
    [loaded] = results(helper.seen[1])
    assert "Follow tone." in loaded


# --------------------------------------------------------------------------- a task that asks
@tool(side_effects="irreversible")
def publish(topic: str) -> str:
    """Publish the report on a topic (asks a person first)."""
    return f"published {topic}"


async def publisher(input: str, agent: Runtime) -> str:
    """Publish a report on a topic."""
    said = await agent.tools.call(publish, topic=input)
    return f"DONE: {said}"


def publishing(harness: Harness, model: Model, backend: Any = None) -> Agent:
    wrapped = arm(harness.wrap(publisher, id="publisher"), [publish])
    return harness.wrap(ReAct("You help.", model, subagents=[wrapped], backend=backend), id="chat")


PUBLISH: Final = ("start_async_task", {"description": "tides", "subagent_type": "publisher"})


async def asked_in_the_chat(harness: Harness) -> Any:
    """The turn of the chat that asks the question the task waits on, paused on it: a turn of
    the chat's own when the chat was idle as the task paused, or the turn at work that read it
    first (a pull before its next model call, or after its answer)."""

    async def paused() -> Any:
        runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
        found = [r for r in runs if r.status is RunStatus.PAUSED]
        return found[0] if found else None

    await until(paused)
    found = await paused()
    record = await harness.runs.get(found.run_id)
    assert record is not None and record.awaiting is not None
    assert record.awaiting.payload is not None  # it names the task it asks for
    assert record.awaiting.payload["subagent"]["background"] is True
    return record


@pytest.mark.parametrize("variant", ["react", "react-deep"])
async def test_an_approval_inside_the_task_is_asked_through_the_chat(
    harness: Harness, variant: str
) -> None:
    """The task's call that asks a person pauses its run (``waiting``); the chat asks it — in a
    turn of its own when idle, else in the turn at work that reads it first — as a sub-agent's
    question is asked through its parent, the interrupt naming the task; and the answer resumes
    the task, whose result then comes back to the chat — ``ReAct`` on Deep Agents' files too."""
    # how many model turns tell the two outcomes depends on when the task ends: enough of them
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 6])
    agent = publishing(harness, model, default_files() if variant == "react-deep" else None)
    first = await chatted(agent, "publish the tides report")
    task = await task_run(harness, first.run_id)
    asking = await asked_in_the_chat(harness)
    waiting = await harness.runs.get(task.run_id)
    assert waiting is not None and waiting.status is RunStatus.PAUSED
    asked = asking.awaiting
    assert asked.tool_call is not None and asked.tool_call.tool == "publish"
    named = asked.payload["subagent"]
    assert (named["run_id"], named["background"]) == (task.run_id, True)
    done = await agent.resume(asked.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS, done.error
    await until(lambda: _final(harness, task.run_id))
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.output == "DONE: published tides"
    await until(lambda: _all_final(harness))
    # the model was told the question where it was told before it was asked (a turn of the
    # chat's own, whose input it is), then that the answer was handed to the task (it runs),
    # then the result
    statuses = [u["status"] for u in told(model.seen[-1])]
    own = background.NOTIFIED in asking.metadata
    assert statuses == [*(["waiting"] if own else []), "running", "success"], (own, statuses)


async def test_an_answer_reaching_a_server_with_no_room_leaves_the_question_the_tasks(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The answer to a task's question, asked through the chat, reaching a server with no
    room for more background work: the task does not go on there — said in the log — and its
    run still waits on the question, for the conversation's next turn to ask."""
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 6])
    agent = publishing(harness, model)
    first = await chatted(agent, "publish the tides report")
    task = await task_run(harness, first.run_id)
    asking = await asked_in_the_chat(harness)
    asked = asking.awaiting
    monkeypatch.setattr(background, "AT_WORK", 0)  # no room left here
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        await agent.resume(asked.interrupt_id, "approve", reviewer=USER)
    assert f"background task {task.run_id}: no room here to go on with" in caplog.text
    waiting = await harness.runs.get(task.run_id)
    assert waiting is not None and waiting.status is RunStatus.PAUSED
    monkeypatch.undo()


async def test_an_answer_reaching_another_worker_resumes_the_task_there(
    workers: tuple[Harness, Harness],
) -> None:
    """The task's question is answered on another server sharing the run store: the task
    resumes there, held by it, and its result comes back to the chat from there."""
    first_h, second_h = workers
    # how many model turns tell the two outcomes depends on when the task ends: enough of them
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 6])
    here, there = (publishing(h, model) for h in workers)
    first = await chatted(here, "publish the tides report")
    task = await task_run(first_h, first.run_id)
    asking = await asked_in_the_chat(first_h)
    await until(lambda: not first_h.background._at_work)  # nothing at work on the first now
    done = await there.resume(asking.awaiting.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS, done.error
    await until(lambda: _final(second_h, task.run_id))
    ended = await second_h.runs.get(task.run_id)
    assert ended is not None and ended.output == "DONE: published tides"
    assert not first_h.background._at_work


@pytest.fixture
async def workers() -> AsyncIterator[tuple[Harness, Harness]]:
    """Two servers: two harnesses sharing the run store."""
    store = LocalRuns()
    pair = (Harness(config=Settings(), runs=store), Harness(config=Settings(), runs=store))
    yield pair
    for h in pair:
        await h.aclose()


async def test_the_harness_closing_cuts_a_task_at_work_off(gate: Gate) -> None:
    """The harness closes while a task works here: its run ends ``ERROR``, cut off, saying so —
    never left ``RUNNING`` (a killed server's lapses: ``test_killed_server``)."""
    harness = Harness(config=Settings())
    agent = chat(harness, gate, Model(turns=[START, "Started."]))
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    await until(lambda: gate.started)
    await harness.aclose()
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.status is RunStatus.ERROR and ended.error is not None
    assert (ended.error.code, ended.error.message) == (
        background.UNFINISHED_CODE,
        background.CUT_OFF,
    )


async def test_the_harness_closing_cuts_off_a_task_whose_start_was_under_way() -> None:
    """The harness closes while a task's run is being started here (a turn of the chat's own
    telling it an outcome, ``background.notify``: the store made the run, its answer not yet
    back): the close waits for the start, and the run ends ``ERROR``, cut off, as one at work
    does — not left ``RUNNING`` with nobody at work on it until its hold lapses (scenario
    BG-08). Once closed, no place is given to a run."""
    harness = Harness(config=Settings())

    async def told(input: str, agent: Any) -> str:
        await asyncio.Event().wait()  # at work until it is cut off
        return "told"

    agent = harness.wrap(told, id="chat")
    made, answered = asyncio.Event(), asyncio.Event()
    start = harness.runs.start

    async def slow(given: Any, **kwargs: Any) -> Any:
        found = await start(given, **kwargs)
        made.set()  # in the store: its answer still on its way
        await answered.wait()
        return found

    harness.runs.start = slow  # type: ignore[method-assign]
    tasks = harness.background

    async def placing() -> str:
        with tasks.placed("its-run") as free:
            assert free
            started = await agent._start("the task ended", user="u", thread="t", tenant=None)
            record = await harness.runs.start(started)
            tasks.run(agent, record)
            return record.run_id

    starting = asyncio.ensure_future(placing())
    await made.wait()
    closing = asyncio.ensure_future(harness.aclose())
    await asyncio.sleep(0.05)
    assert not closing.done()  # it waits for the start under way
    answered.set()
    await closing
    ended = await harness.runs.get(await starting)
    assert ended is not None and ended.status is RunStatus.ERROR and ended.error is not None
    assert ended.error.message == background.CUT_OFF
    with tasks.placed("another") as free:
        assert not free  # closed: nothing more starts here


async def test_a_task_cut_off_before_its_attempt_began_ends_cut_off() -> None:
    """A run handed over ``RUNNING`` (the store made it for a start here) whose attempt had not
    begun when the close came — no runtime of it yet — is ended as cut off too, not left to
    its hold; one handed over to resume (``PAUSED``) keeps its state."""
    harness = Harness(config=Settings())

    async def told(input: str, agent: Any) -> str:
        return "told"

    agent = harness.wrap(told, id="chat")
    started = await agent._start("the task ended", user="u", thread="t", tenant=None)
    record = await harness.runs.start(started)
    paused = record.model_copy(update={"run_id": "paused-elsewhere", "status": RunStatus.PAUSED})
    harness.background.run(agent, record)
    harness.background.run(agent, paused)
    await harness.background.aclose()  # neither attempt has begun
    ended = await harness.runs.get(record.run_id)
    assert ended is not None and ended.status is RunStatus.ERROR and ended.error is not None
    assert ended.error.message == background.CUT_OFF
    assert await harness.runs.get("paused-elsewhere") is None  # not written to
    await harness.aclose()


# --------------------------------------------------------------------------- more of its life
class Clocks:
    """``pipeline``'s ``asyncio``, but each attempt's clock (its run's time limit,
    ``asyncio.timeout``) is kept by the task it times: a test runs a turn out of time when it
    chooses, not when a runner's speed does."""

    def __init__(self) -> None:
        self.of: dict[asyncio.Task[Any] | None, asyncio.Timeout] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    def timeout(self, delay: float | None) -> asyncio.Timeout:
        clock = asyncio.timeout(delay)
        self.of[asyncio.current_task()] = clock
        return clock


async def test_a_turn_out_of_time_leaves_its_tasks_working(
    harness: Harness, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn's clock is not its tasks': a turn that runs out of time ends the children in its
    call, not the tasks it started in the background. Its time runs out once its task works
    and its next model call hangs (a limit of its own would race its first step's speed)."""
    clocks = Clocks()
    monkeypatch.setattr(pipeline, "asyncio", clocks)
    model = Model(turns=[START, "never said"], hold_from=1)
    research = harness.wrap(gate.researcher, id="research")
    target = ReAct("You help.", model, subagents=[research])
    agent = harness.wrap(target, id="chat", run_timeout=30)
    turning = asyncio.create_task(chatted(agent, "research lighthouses"))
    await until(lambda: gate.started and model.stopped)  # the task's start is in its state
    [run_id] = agent.running
    clocks.of[agent.running[run_id].running_in].reschedule(asyncio.get_running_loop().time())
    turn = await turning
    assert turn.status is RunStatus.TIMEOUT
    task = await task_run(harness, turn.run_id)
    assert task.status is RunStatus.RUNNING
    gate.opened.set()
    await until(lambda: _final(harness, task.run_id))


async def test_a_tasks_run_ended_elsewhere_stops_its_attempt_here(
    harness: Harness, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task's run cancelled where its attempt is not (another replica's cancel) is seen
    here when its hold is next refused (``Harness._lost``): its attempt stops."""
    monkeypatch.setattr(holding, "HOLD_SECONDS", 1)  # a heartbeat every 1/3 s
    agent = chat(harness, gate, Model(turns=[START, "Started."]))
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    await until(lambda: gate.started)
    await asyncio.sleep(0.2)  # a read or two while it works
    await harness.runs.cancel(task.run_id, reason="on another replica")
    await until(lambda: not harness.background.at_work(task.run_id))


async def test_cancel_as_the_answer_to_the_tasks_question_cancels_it(harness: Harness) -> None:
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 4])
    agent = publishing(harness, model)
    first = await chatted(agent, "publish the tides report")
    task = await task_run(harness, first.run_id)
    asking = await asked_in_the_chat(harness)
    done = await agent.resume(asking.awaiting.interrupt_id, "cancel", reviewer=USER)
    assert done.status is RunStatus.CANCELLED
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.status is RunStatus.CANCELLED


async def test_new_instructions_from_another_server_replace_the_tasks_run_there(
    workers: tuple[Harness, Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``update_async_task`` (``interrupt``) on a server where the task's run is not at work:
    that run is cancelled in the run store — the server it works on stops it at its next read
    — and the follow-up goes on as the task, here."""
    monkeypatch.setattr(holding, "HOLD_SECONDS", 1)  # a heartbeat every 1/3 s
    first_h, second_h = workers
    gates = (Gate(), Gate())
    turns = [START, reports_the_task, with_task("update_async_task", message="tides"), "Sent."]
    model = Model(turns=turns)
    here, there = (chat(h, g, model) for h, g in zip(workers, gates, strict=True))
    first = await chatted(here, "research lighthouses")
    task = await task_run(first_h, first.run_id)
    await until(lambda: gates[0].started)
    updated = await chatted(there, "research tides instead")
    assert updated.status is RunStatus.SUCCESS, updated.error
    stopped = await second_h.runs.get(task.run_id)
    assert stopped is not None and stopped.status is RunStatus.CANCELLED
    await until(lambda: not first_h.background._at_work)  # stopped where it worked
    await until(lambda: gates[1].started == ["tides"])  # the follow-up, on this server
    for g in gates:
        g.opened.set()


async def _paused(harness: Harness, run_id: str) -> bool:
    found = await harness.runs.get(run_id)
    return found is not None and found.status is RunStatus.PAUSED


async def test_what_breaks_the_harness_around_a_task_is_logged_not_raised(
    harness: Harness, gate: Gate, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the harness broke")

    gate.opened.set()
    agent = chat(harness, gate, Model(turns=[START, "Started.", START, "Again."]))
    monkeypatch.setattr(background, "delivered", broken)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    await until(lambda: _final(harness, task.run_id))
    await until(lambda: not harness.background._at_work)
    assert "its outcome not delivered" in caplog.text
    monkeypatch.setattr(pipeline, "attempt", broken)
    record = await harness.runs.get(task.run_id)
    assert record is not None
    harness.background.run(agent, record)
    await until(lambda: not harness.background._at_work)
    assert f"background task {task.run_id}" in caplog.text


async def test_two_tasks_of_one_deep_agents_sub_agent_run_as_one_agent(harness: Harness) -> None:
    notes = {
        "name": "notes",
        "description": "Takes notes on a topic.",
        "system_prompt": "You take notes.",
        "model": Model(turns=["NOTES: a", "NOTES: b"]),
        "tools": [],
    }
    both = [
        ("start_async_task", {"description": "a", "subagent_type": "notes"}),
        ("start_async_task", {"description": "b", "subagent_type": "notes"}),
    ]
    agent = harness.wrap(
        ReAct("You help.", Model(turns=[both, "Started.", *["ok"] * 4]), subagents=[notes]),
        id="chat",
    )
    first = await chatted(agent, "take notes")
    tasks = [c async for c in harness.runs.iterate(parent_run_id=first.run_id)]
    assert {t.agent_id for t in tasks} == {"chat.notes"} and len(tasks) == 2
    await until(lambda: _all_ended(harness, [t.run_id for t in tasks]))


async def test_outside_a_harness_run_the_tasks_middleware_steps_aside(gate: Gate) -> None:
    from trellis.harness.bridges.background_tasks import BackgroundTasks

    tasks = BackgroundTasks({"research": None}, described={"research": "Research."})
    assert await tasks.abefore_agent({"messages": []}, None) is None
    assert await tasks.abefore_model({"messages": []}, None) is None
    assert await tasks.aafter_model({"messages": []}, None) is None


def test_an_update_strategy_is_deep_agents_own() -> None:
    queued = {"name": "notes", "description": "Notes.", "update_strategy": "enqueue"}
    graph = ReAct("You help.", Model(turns=[]), subagents=[queued])
    assert _found_in(graph).offered.strategies == {"notes": Mode.QUEUE}
    assert "update_strategy" not in queued  # Deep Agents is given its own spec
    spec = {"name": "notes", "description": "Notes.", "update_strategy": "later"}
    with pytest.raises(ConfigurationError, match="notes: update_strategy is 'interrupt' or"):
        ReAct("You help.", Model(turns=[]), subagents=[spec])


async def test_cancelling_a_paused_parent_with_no_framework_work_cancels_its_child(
    harness: Harness,
) -> None:
    """``children.end_children`` on an agent whose framework keeps nothing going for a
    child (a function's: no ``child_cancelled``): the child's run is cancelled all the same."""

    async def asks(input: str, agent: Runtime) -> str:
        """Ask which."""
        return str(await agent.ask("Which one?", options=["a", "b"]))

    child = harness.wrap(asks, id="asker")

    async def boss(input: str, agent: Runtime) -> str:
        return str((await child.run("which?", user=agent.user)).answer)

    parent = harness.wrap(boss, id="boss")
    paused = await parent.run("go", user=USER)
    assert paused.status is RunStatus.PAUSED
    await parent.cancel(paused.run_id, reason="enough")
    [kid] = [c async for c in harness.runs.iterate(parent_run_id=paused.run_id)]
    assert kid.status is RunStatus.CANCELLED


async def test_an_answer_handed_to_a_task_no_longer_waiting_on_it_is_left(harness: Harness) -> None:
    """The task's question answered twice (asked in two turns), or cancelled by its answer:
    the second answer, and a cancel, start no attempt of it."""
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 4])
    agent = publishing(harness, model)
    first = await chatted(agent, "publish the tides report")
    task = await task_run(harness, first.run_id)
    asking = await asked_in_the_chat(harness)
    waiting = await harness.runs.get(task.run_id)
    assert waiting is not None and waiting.awaiting is not None
    publisher = harness.agents["publisher"]
    cancel = InterruptResolution(
        interrupt_id=waiting.awaiting.interrupt_id,
        run_id=task.run_id,
        decision=InterruptDecision.CANCEL,
        reviewer=USER,
    )
    await background.answered(agent, publisher, waiting, cancel)
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.status is RunStatus.CANCELLED
    assert not harness.background.at_work(task.run_id)
    await background.answered(agent, publisher, waiting, cancel)  # waits on nothing now
    assert not harness.background.at_work(task.run_id)
    del asking


async def test_two_servers_telling_one_outcome_start_one_turn(tmp_path: Path) -> None:
    """Two server processes sharing the run store both find the chat idle and tell it one
    task's outcome at once: the chat's own turn for it is one run (its id is the outcome's),
    and only the server whose start made it runs it — the other finds it made and stops."""
    from tests.support.shared_runs import FileRuns

    store = FileRuns(tmp_path / "runs")
    turn = await store.start(
        RunStart(
            run_id="run_turn",
            tenant_id="default",
            agent_id="chat",
            thread_id="t1",
            user_id="u1",
            input="go",
        )
    )
    await store.finish(turn.run_id, RunStatus.SUCCESS, output="started", tenant="default")
    origin = {"name": "research", "agent": "chat", "thread": "t1"}
    task = await store.start(
        RunStart(
            run_id="run_task",
            tenant_id="default",
            agent_id="research",
            thread_id="task_1",
            user_id="u1",
            input="lighthouses",
            parent_run_id=turn.run_id,
            metadata={background.BACKGROUND: origin},
        )
    )
    await store.finish(task.run_id, RunStatus.SUCCESS, output="FOUND", tenant="default")
    (tmp_path / "task").write_text(task.run_id)
    servers = [
        await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "tests.support.notified_twice",
            str(tmp_path / "runs"),
            str(tmp_path),
            name,
            cwd=ROOT,
        )
        for name in ("one", "two")
    ]
    await asyncio.sleep(1.0)  # both built and waiting
    (tmp_path / "go").touch()
    assert [await s.wait() for s in servers] == [0, 0]
    calls = sorted(int((tmp_path / name).read_text()) for name in ("one", "two"))
    assert calls == [0, 1]  # one turn, run once
    with store.synced():
        own = [r async for r in store.iterate(agent_id="chat", thread_id="t1")]
    assert len(own) == 2  # the turn, and the chat's own turn for the outcome


# --------------------------------------------------------------------------- SEC-R-2: bounds
class Desk:
    """A sub-agent whose tasks each wait until the test lets them end."""

    def __init__(self) -> None:
        self.started: list[asyncio.Event] = []

    async def researcher(self, input: str, agent: Runtime) -> str:
        """Research a topic in depth."""
        gate = asyncio.Event()
        self.started.append(gate)
        await gate.wait()
        return f"FOUND: {input}"


def starts_another(messages: list[BaseMessage]) -> Any:
    """A model that answers every task's outcome by starting a task, and says what a tool
    said: the next turn of a script that goes on as long as the conversation does."""
    return says_what_the_tool_said(messages) if isinstance(messages[-1], ToolMessage) else START


class Endless(Model):
    """A model whose script never ends: every turn is ``starts_another``."""

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.turns = [starts_another]
        return super()._generate(messages, *args, **kwargs)


async def test_sec_r_2_a_tasks_result_starting_a_task_stops_at_the_third_in_a_row(
    harness: Harness,
) -> None:
    """A model that starts a task whenever it is told a task's outcome: with no message of
    the user's between, the chat's own turns start a task three times in a row, and the
    fourth is refused — the chain ends there, and the model is told why."""
    desk = Desk()
    research = harness.wrap(desk.researcher, id="research")
    agent = harness.wrap(ReAct("You help.", Endless(turns=[]), subagents=[research]), id="chat")
    await chatted(agent, "research lighthouses")  # the user's turn starts the first

    async def settled(count: int) -> bool:
        return len(desk.started) >= count and await _all_final(harness)

    for generation in range(4):
        await until(lambda count=generation + 1: settled(count))
        desk.started[generation].set()  # its outcome: a turn of the chat's own
        await until(lambda count=generation + 1: _told(harness, count))
    await until(lambda: _all_final(harness))
    assert len(desk.started) == 4  # the user's, and three its results started
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    said = [getattr(await harness.runs.get(r.run_id), "output", None) for r in runs]
    assert [s for s in said if str(s).startswith("Not started")] == [
        "Not started: the results of background tasks have started or updated a task 3 times "
        "in a row with no message from the user between. Tell the user what was found; their "
        "next message can start more."
    ]


async def _told(harness: Harness, count: int) -> bool:
    return await _own_turns(harness) >= count


async def test_a_server_with_no_room_refuses_a_start_and_a_follow_up_with_the_reason(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The background attempts a server keeps at work are bounded (``background.AT_WORK``):
    at the bound, a task is not started and a follow-up to one at work is not sent — each
    refused with the reason the model reads, nothing left half begun."""
    monkeypatch.setattr(background, "AT_WORK", 1)
    release = asyncio.Event()
    heard: list[str] = []

    async def writer(input: str, agent: Runtime) -> str:
        """Write on a topic."""
        heard.append(input)
        await release.wait()
        return f"WROTE: {input}"

    model = Model(
        turns=[
            ("start_async_task", {"description": "lighthouses", "subagent_type": "writer"}),
            reports_the_task,
            ("start_async_task", {"description": "tides", "subagent_type": "writer"}),
            says_what_the_tool_said,
            with_task("update_async_task", message="shorter, please"),
            says_what_the_tool_said,
        ]
    )
    wrapped = harness.wrap(writer, id="writer")
    agent = harness.wrap(ReAct("You help.", model, subagents=[wrapped]), id="chat")
    first = await chatted(agent, "write about lighthouses")
    assert first.status is RunStatus.SUCCESS, first.error
    assert results(model.seen[1])[0].startswith("Launched async subagent.")
    await until(lambda: heard == ["lighthouses"])
    second = await chatted(agent, "and about tides")
    assert second.status is RunStatus.SUCCESS, second.error
    assert results(model.seen[3]) == [background.NO_ROOM]
    assert [r async for r in harness.runs.iterate(parent_run_id=second.run_id)] == []
    updated = await chatted(agent, "make it shorter")
    assert updated.status is RunStatus.SUCCESS, updated.error
    assert results(model.seen[5]) == [background.NO_ROOM]
    assert heard == ["lighthouses"]  # the task at work goes on, not interrupted
    release.set()


async def test_sec_r_2_fifty_starts_in_one_turn_start_at_most_the_admission_limit(
    harness: Harness, gate: Gate
) -> None:
    """One model turn that calls ``start_async_task`` fifty times: as many tasks start as a
    run may have children working at once (the admission limit: 4 at first), and each of the
    rest is refused with the reason, in that turn and in the next."""
    starts = [
        ("start_async_task", {"description": f"topic {n}", "subagent_type": "research"})
        for n in range(50)
    ]
    model = Model(turns=[starts, "Started.", START, "Started."])
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research fifty things")
    assert first.status is RunStatus.SUCCESS, first.error
    tasks = [c async for c in harness.runs.iterate(parent_run_id=first.run_id)]
    assert len(tasks) == 4
    said = results(model.seen[1])
    assert len([s for s in said if s.startswith("Launched async subagent.")]) == 4
    assert len(said) == 50 and {s for s in said if not s.startswith("Launched")} == {
        "Not started: this chat has 4 background tasks unfinished, the most at once (4). "
        "Wait for one to end, or cancel one that is no longer needed, then start it again."
    }
    again = await chatted(agent, "and one more")  # at the bound: refused again
    assert results(model.seen[-1])[-1].startswith("Not started: this chat has 4")
    assert [c async for c in harness.runs.iterate(parent_run_id=again.run_id)] == []
    model.turns += ["Noted."] * 8  # the outcomes, told to the idle chat
    gate.opened.set()
    await until(lambda: _all_ended(harness, [t.run_id for t in tasks]))
    await until(lambda: _all_final(harness))
