"""A background task that waits on a person's question (``trellis.harness.background``,
``bridges.background_tasks``), and the chat around it — three faults a real-model run found
(Haiku, memory off, the ``freeconv`` background form, where a refund task paused on
``issue_credit``), on a scripted model:

* **B** — the harness asks a task's question itself, in a run a person reads, as soon as it
  knows the task waits: at a turn's start (its tasks' statuses read first) and before a model
  call whose pull finds a task newly waiting — once: not again while a turn of the chat
  already waits on it. A run nobody reads is not told the question is asked there.
* **A** — ``update_async_task`` on a task that waits for a person is refused (the person's
  question is never thrown away by the model); a follow-up to a task at work stays the task's
  run — a check in the same model step, or a turn that overlapped the update, never writes the
  run it replaced back — and a run it replaced is never told as cancelled "outside your
  tools".
* **C** — once a person answered a task's question, the check and the notification say what
  was asked, what was answered and when.

The task's sub-agent publishes once the test lets it (:class:`Publisher`): its call of the
irreversible ``publish`` asks a person, so the task waits after the turn that started it
ended, as the refund did in the run.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Final

import pytest
from langchain_core.messages import BaseMessage, HumanMessage

from tests.integration.test_react_async_subagent import Model
from tests.integration.test_react_background import (
    PUBLISH,
    START,
    THREAD,
    USER,
    Gate,
    _busy,
    _final,
    _found_in,
    _paused,
    asked_in_the_chat,
    chat,
    chatted,
    publish,
    reports_the_task,
    results,
    says_what_the_tool_said,
    task_run,
    told,
    until,
    with_task,
)
from tests.support.arm import arm
from trellis import Harness, ReAct, Runtime, tool
from trellis.contracts import RunStatus
from trellis.harness import background
from trellis.harness.agent import Agent
from trellis.harness.conversation import Mode

#: What the model sent the task in the run (its own words, the refund's tool renamed).
APPROVED: Final = (
    "The user approved publish once (Allow once). Continue the publishing run and report."
)
#: The question the task's run waits on.
QUESTION: Final = "Approve publish? publish is irreversible. Allow once, or deny."
#: New instructions to a task at work.
SHORTER: Final = "shorter, please"


@tool(side_effects="read")
def look(topic: str) -> str:
    """Look a topic up."""
    return f"seen {topic}"


class Publisher:
    """A sub-agent that publishes once the test lets it (``gate``); what it was sent, in
    ``heard``."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.heard: list[str] = []

    async def publisher(self, input: str, agent: Runtime) -> str:
        """Publish a report on a topic."""
        self.heard.append(input)
        await self.gate.wait()
        said = await agent.tools.call(publish, topic=input)
        return f"DONE: {said}"


def gated(harness: Harness, model: Model, publisher: Publisher) -> Agent:
    wrapped = arm(harness.wrap(publisher.publisher, id="publisher"), [publish])
    return harness.wrap(ReAct("You help.", model, subagents=[wrapped], tools=[look]), id="chat")


async def started(harness: Harness, agent: Agent) -> Any:
    """The first turn: it starts the task and ends while the task works (held)."""
    first = await chatted(agent, "publish the tides report")
    assert first.status is RunStatus.SUCCESS and first.answer == "Started.", first.error
    return await task_run(harness, first.run_id)


async def waits(harness: Harness, publisher: Publisher, task: Any) -> None:
    """The task goes on, and its run pauses on the approval of ``publish``."""
    publisher.gate.set()
    await until(lambda: _paused(harness, task.run_id))
    found = await harness.runs.get(task.run_id)
    assert found is not None and found.awaiting is not None
    assert found.awaiting.question == QUESTION


def both(*turns: Any) -> Any:
    """One model step that makes each of ``turns``' calls at once (each may read a task id)."""

    def turn(messages: list[BaseMessage]) -> Any:
        return [t(messages) if callable(t) else t for t in turns]

    return turn


def after_the_question(messages: list[BaseMessage], question: str) -> list[BaseMessage]:
    """What the model was given after the user's ``question`` in this turn."""
    at = max(
        i for i, m in enumerate(messages) if isinstance(m, HumanMessage) and question in m.text
    )
    return messages[at + 1 :]


def notification_text(messages: list[BaseMessage]) -> list[str]:
    """Each task notification among ``messages``, as the model reads it."""
    return [
        "".join(b["text"] for b in m.content if isinstance(b, dict))
        if isinstance(m.content, list)
        else str(m.content)
        for m in messages
        if told([m])
    ]


async def task_runs(harness: Harness, task: Any) -> list[Any]:
    """Every run of the task's conversation, oldest first."""
    found = [r async for r in harness.runs.iterate(thread_id=task.thread_id)]
    records = [await harness.runs.get(r.run_id) for r in found]
    return sorted((r for r in records if r is not None), key=lambda r: r.created_at)


async def paused_on(harness: Harness, task: Any) -> list[Any]:
    """The chat's runs paused on the question ``task``'s run waits on."""
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    records = [await harness.runs.get(r.run_id) for r in runs]
    return [
        r
        for r in records
        if r is not None
        and r.status is RunStatus.PAUSED
        and r.awaiting is not None
        and ((r.awaiting.payload or {}).get("subagent") or {}).get("run_id") == task.run_id
    ]


# --------------------------------------------------------------------------- B: asked by the harness
async def test_b_a_turn_starts_by_asking_the_question_a_task_went_waiting_on(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As in the run: the chat is not idle when the task goes ``waiting`` (a turn of it at
    work: no turn of the chat's own asks the question); the user's next message is a turn a
    person reads (a front end's), whose record of the task still says ``running``: it starts by
    asking the task's question — its statuses read first — paused on it, the interrupt naming
    the task; the answer resumes the task."""
    monkeypatch.setattr(background, "idle", _busy)  # a turn of the chat at work meanwhile
    model = Model(turns=[PUBLISH, "Started.", "It is publishing.", *["Noted."] * 3])
    publisher = Publisher()
    agent = gated(harness, model, publisher)
    task = await started(harness, agent)
    await waits(harness, publisher, task)
    assert not await paused_on(harness, task)  # nothing asked it yet
    status = await chatted(agent, "How are the background tasks going?")
    assert status.status is RunStatus.PAUSED, (status.answer, status.error)
    assert status.interrupt is not None and status.interrupt.question == QUESTION
    assert status.interrupt.payload is not None  # it names the task
    assert status.interrupt.payload["subagent"]["run_id"] == task.run_id
    done = await agent.resume(status.interrupt.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS, done.error
    await until(lambda: _final(harness, task.run_id))
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.output == "DONE: published tides"


async def test_b_a_task_going_waiting_mid_turn_is_asked_before_the_next_model_call(
    harness: Harness,
) -> None:
    """The corrected run's turns: the task goes ``waiting`` while a turn of the chat works; the
    pull before the next model call finds it newly waiting and the harness asks its question
    there — the turn pauses on it before its model can improvise one (``ask_user``)."""
    publisher = Publisher()
    model = Model(turns=[PUBLISH, "Started.", ("look", {"topic": "tides"}), *["It is done."] * 3])
    holds = model._agenerate
    task_id: list[str] = []

    async def the_task_waits_during_the_call(*args: Any, **kwargs: Any) -> Any:
        if len(model.seen) == 2:  # the turn's first call: the task goes on, and waits
            publisher.gate.set()
            await until(lambda: _paused(harness, task_id[0]))
        return await holds(*args, **kwargs)

    object.__setattr__(model, "_agenerate", the_task_waits_during_the_call)
    agent = gated(harness, model, publisher)
    task = await started(harness, agent)
    task_id.append(task.run_id)
    turn = await chatted(agent, "Look up the tides.")
    assert turn.status is RunStatus.PAUSED and turn.interrupt is not None, turn.answer
    assert turn.interrupt.payload is not None  # it names the task
    assert turn.interrupt.payload["subagent"]["run_id"] == task.run_id
    assert len(model.seen) == 3  # asked before the turn's second model call
    done = await agent.resume(turn.interrupt.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS and done.answer == "It is done.", done.error
    await until(lambda: _final(harness, task.run_id))
    # the model was never told the question waits: it was asked and answered first
    assert not any("<status>waiting</status>" in t for t in notification_text(model.seen[3]))


async def test_b_a_question_a_turn_of_the_chat_waits_on_is_asked_once(harness: Harness) -> None:
    """The chat is idle when the task goes ``waiting``: a turn of its own pauses on the task's
    question (``background.ask``). The user's next message, while that pause is unanswered, is
    a turn that does not ask it again; its model is told, truly, that the question is asked in
    this chat (and its context names the earlier turn that waits). Answering that pause resumes
    the task (``background.answered``)."""
    model = Model(turns=[PUBLISH, "Started.", "It is waiting.", *["Noted."] * 6])
    publisher = Publisher()
    agent = gated(harness, model, publisher)
    task = await started(harness, agent)
    await waits(harness, publisher, task)
    own = await asked_in_the_chat(harness)
    assert own.awaiting.payload["subagent"]["run_id"] == task.run_id
    status = await chatted(agent, "How are the background tasks going?")
    assert status.status is RunStatus.SUCCESS and status.answer == "It is waiting."
    assert [r.run_id for r in await paused_on(harness, task)] == [own.run_id]  # asked once
    given = model.seen[-1]
    context = str(given[-2].content)
    assert "An earlier turn of this conversation still waits for the user" in context
    assert QUESTION in context
    [note] = notification_text(given[-1:])
    assert "<status>waiting</status>" in note and "its question is asked in this chat" in note
    done = await agent.resume(own.awaiting.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS, done.error
    await until(lambda: _final(harness, task.run_id))
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and ended.output == "DONE: published tides"


async def test_b_a_turn_paused_on_its_models_own_question_does_not_ask_the_tasks(
    harness: Harness,
) -> None:
    """A turn of the chat waits for the user on its model's own question (``ask_user``) — so
    the chat is not idle, and no turn of its own asks the task's when the task goes
    ``waiting`` —: that pause is not the task's question, and the user's next message is a
    turn that asks it."""
    model = Model(
        turns=[
            PUBLISH,
            "Started.",
            ("ask_user", {"question": "Which format?", "options": ["PDF", "HTML"]}),
            *["Noted."] * 3,
        ]
    )
    publisher = Publisher()
    agent = gated(harness, model, publisher)
    task = await started(harness, agent)
    asking = await chatted(agent, "and the format?")
    assert asking.status is RunStatus.PAUSED and asking.interrupt is not None
    await waits(harness, publisher, task)
    assert not await paused_on(harness, task)
    status = await chatted(agent, "How are the background tasks going?")
    assert status.status is RunStatus.PAUSED and status.interrupt is not None, status.answer
    assert status.interrupt.payload is not None  # it names the task
    assert status.interrupt.payload["subagent"]["run_id"] == task.run_id


async def test_b_a_run_nobody_reads_is_not_told_the_question_is_asked_there(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of the chat nobody reads (``agent.run``: no front end) asks nothing; the
    notification of a task that waits says so, never that its question "is asked in this
    chat"."""
    monkeypatch.setattr(background, "idle", _busy)
    model = Model(turns=[PUBLISH, "Started.", "Noted."])
    publisher = Publisher()
    agent = gated(harness, model, publisher)
    task = await started(harness, agent)
    await waits(harness, publisher, task)
    done = await agent.run("anything new?", user=USER, thread=THREAD)
    assert done.status is RunStatus.SUCCESS, (done.error, done.interrupt)
    [note] = notification_text(model.seen[-1])
    assert "<status>waiting</status>" in note
    assert "asked in this chat" not in note
    assert background.UNATTENDED["waiting"] in note
    assert not await paused_on(harness, task)


# --------------------------------------------------------------------------- A: new instructions
@pytest.mark.parametrize("strategy", ["interrupt", "enqueue"])
async def test_a_an_update_to_a_task_waiting_for_the_user_is_refused(
    harness: Harness, strategy: str
) -> None:
    """``update_async_task`` on a task that waits for a person is refused, on both strategies:
    the answer names its question, says the user is asked in this chat, that it takes new
    instructions once that is answered, and that it can be cancelled instead. The task's run
    still waits on its question, and the person's answer still resumes it."""
    model = Model(
        turns=[
            PUBLISH,
            "Started.",
            with_task("update_async_task", message=APPROVED),
            says_what_the_tool_said,
            *["Noted."] * 4,
        ]
    )
    publisher = Publisher()
    agent = gated(harness, model, publisher)
    if strategy == "enqueue":
        _found_in(agent.target).offered.strategies["publisher"] = Mode.QUEUE
    task = await started(harness, agent)
    await waits(harness, publisher, task)
    own = await asked_in_the_chat(harness)  # the chat's own turn asks the question
    sent = await chatted(agent, "go ahead with the publish")
    assert sent.status is RunStatus.SUCCESS, (sent.error, sent.interrupt)
    assert sent.answer == background.WAITS.format(question=QUESTION, task_id=task.thread_id)
    for words in (QUESTION, "asked in this chat", "once that is answered", "cancel_async_task"):
        assert words in str(sent.answer)
    still = await harness.runs.get(task.run_id)
    assert still is not None and still.status is RunStatus.PAUSED
    assert (
        still.awaiting is not None
        and still.awaiting.interrupt_id == (own.awaiting.payload["subagent"]["interrupt_id"])
    )
    assert [r.run_id for r in await task_runs(harness, task)] == [task.run_id]  # no new run
    assert publisher.heard == ["tides"]
    done = await agent.resume(own.awaiting.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS, done.error
    await until(lambda: _final(harness, task.run_id))


async def test_a_an_update_and_a_check_in_one_step_leave_the_chat_on_the_follow_up(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model sends a task at work new instructions (``update_async_task``) and checks it in
    the same step — the check reads the state before the update, so the run the update
    replaced. The follow-up stays the task's run: it is not cancelled at the turn's end, and the
    next turn's check reads its result."""
    monkeypatch.setattr(background, "idle", _busy)  # no turn of the chat's own between
    gate = Gate()
    model = Model(
        turns=[
            START,
            reports_the_task,
            both(with_task("update_async_task", message=SHORTER), with_task("check_async_task")),
            "Sent it on.",
            with_task("check_async_task"),
            says_what_the_tool_said,
        ]
    )
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    await until(lambda: gate.started == ["lighthouses"])
    sent = await chatted(agent, "make it shorter")
    assert sent.status is RunStatus.SUCCESS, (sent.error, sent.interrupt)
    update_said, _ = results(model.seen[3])[-2:]
    assert update_said == f"Updated async subagent. task_id: {task.thread_id}"
    await until(lambda: gate.started == ["lighthouses", SHORTER])
    old, new = await task_runs(harness, task)
    assert old.status is RunStatus.CANCELLED
    follow_up = await harness.runs.get(new.run_id)
    assert follow_up is not None and follow_up.status is RunStatus.RUNNING  # not reaped
    gate.opened.set()
    await until(lambda: _final(harness, new.run_id))
    checked = await chatted(agent, "how is it going?")
    assert json.loads(str(checked.answer)) == {
        "status": "success",
        "thread_id": task.thread_id,
        "result": f"FOUND: {SHORTER}",
    }


async def overlapped(harness: Harness) -> tuple[Agent, Model, Any, list[Any]]:
    """A turn of the chat waits for the user (its model asked something) while the task works;
    the next turn's model sends the task new instructions (``interrupt``: its run at work
    cancelled, a follow-up started), which then ends; the paused turn is answered and ends:
    the agent, its model, the task, and what the model was shown since the answer."""
    gate = Gate()
    model = Model(
        turns=[
            START,
            reports_the_task,
            ("ask_user", {"question": "Which format?", "options": ["PDF", "HTML"]}),
            with_task("update_async_task", message=SHORTER),
            "Sent it on.",
            *["Noted."] * 3,
        ]
    )
    agent = chat(harness, gate, model)
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    asking = await chatted(agent, "and the format?")
    assert asking.status is RunStatus.PAUSED and asking.interrupt is not None
    await until(lambda: gate.started == ["lighthouses"])
    sent = await chatted(agent, "make it shorter")
    assert sent.status is RunStatus.SUCCESS, (sent.error, sent.interrupt)
    await until(lambda: gate.started == ["lighthouses", SHORTER])
    old, new = await task_runs(harness, task)
    assert old.run_id == task.run_id
    gate.opened.set()
    await until(lambda: _final(harness, new.run_id))
    seen = len(model.seen)
    answered = await agent.resume(
        asking.interrupt.interrupt_id, "answer", reviewer=USER, answer="PDF"
    )
    assert answered.status is RunStatus.SUCCESS, answered.error
    return agent, model, task, model.seen[seen:]


async def test_a_a_run_the_models_update_replaced_is_not_told_as_cancelled_outside_its_tools(
    harness: Harness,
) -> None:
    """The paused turn, answered, reads the run its own state names — the one the update
    replaced, cancelled — and is not told it was cancelled "outside your tools"."""
    _, _, _, seen = await overlapped(harness)
    said = [t for msgs in seen for t in notification_text(msgs)]
    assert not any("<status>cancelled</status>" in t for t in said), said
    assert not any("outside your tools" in t for t in said), said


async def test_a_a_turn_that_read_the_replaced_run_after_the_update_does_not_win_the_record(
    harness: Harness,
) -> None:
    """The margin task's path in the corrected run: the turn that overlapped the update ends
    after it; the task's follow-up is what the chat tracks — the next turn's check reads it."""
    agent, model, task, _ = await overlapped(harness)
    model.turns[:] = [with_task("check_async_task"), says_what_the_tool_said]
    checked = await chatted(agent, "how is it going?")
    assert json.loads(str(checked.answer)) == {
        "status": "success",
        "thread_id": task.thread_id,
        "result": f"FOUND: {SHORTER}",
    }


@pytest.mark.xfail(
    strict=True,
    reason="Fault A4: a follow-up (update_async_task) does not see what the task did so far, "
    "as background.py and the tool's description say: it is a child run, and a child run is "
    "given no earlier turns (conversation.ended_turns)",
)
async def test_a_a_follow_up_sees_what_the_task_did_so_far(harness: Harness) -> None:
    """The task's sub-agent (a ``ReAct``) researched lighthouses; the model sends it new
    instructions; the follow-up's model is given the task's earlier turn."""
    inner = Model(turns=["LIGHTHOUSES: 3 found", "SHORTER: 3"])
    research = harness.wrap(ReAct("You research.", inner), id="research")
    model = Model(
        turns=[
            START,
            reports_the_task,
            with_task("update_async_task", message=SHORTER),
            "Sent it on.",
            *["Noted."] * 4,
        ]
    )
    agent = harness.wrap(ReAct("You help.", model, subagents=[research]), id="chat")
    first = await chatted(agent, "research lighthouses")
    task = await task_run(harness, first.run_id)
    await until(lambda: _final(harness, task.run_id))
    await chatted(agent, "make it shorter")
    await until(lambda: len(inner.seen) == 2)
    follow_up = "\n".join(str(m.content) for m in inner.seen[1])
    assert "LIGHTHOUSES: 3 found" in follow_up, follow_up


# --------------------------------------------------------------------------- C: how it was answered
async def test_c_the_check_says_what_the_tasks_question_was_and_how_it_was_answered(
    harness: Harness,
) -> None:
    """The product's own path: the chat is idle when the task goes ``waiting``, so a turn of
    the chat's own pauses on the task's question; the person answers it ("approve"), which
    resumes the task; the task finishes. At the user's next message the model checks the task:
    the result says what was asked, what was answered and when — and not who."""
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 4])
    publisher = Publisher()
    agent = gated(harness, model, publisher)
    task = await started(harness, agent)
    await waits(harness, publisher, task)
    own = await asked_in_the_chat(harness)
    answered = await agent.resume(own.awaiting.interrupt_id, "approve", reviewer=USER)
    assert answered.status is RunStatus.SUCCESS, answered.error
    await until(lambda: _final(harness, task.run_id))
    entries = (await harness.runs.resolutions(task.run_id)).items
    assert [e.resolution.decision.value for e in entries] == ["APPROVE"]
    await until(lambda: _all_chat_final(harness))
    model.turns[:] = [with_task("check_async_task"), says_what_the_tool_said]
    done = await chatted(agent, "and now?")
    found = json.loads(str(done.answer))
    assert found["status"] == "success" and found["result"] == "DONE: published tides"
    [asked] = found["asked"]
    assert asked == {  # what was asked, what was answered, when: no reviewer identity
        "question": QUESTION,
        "answer": "approve",
        "answered_at": entries[0].resolution.resolved_at.isoformat(),
    }


async def _all_chat_final(harness: Harness) -> bool:
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    return all(r.status.final for r in runs)


async def test_c_the_notification_of_a_tasks_end_says_how_its_question_was_answered(
    harness: Harness,
) -> None:
    """The task's end, once its question was answered, is told with the answered question too
    (by whichever turn of the chat tells it)."""
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 6])
    publisher = Publisher()
    agent = gated(harness, model, publisher)
    task = await started(harness, agent)
    await waits(harness, publisher, task)
    own = await asked_in_the_chat(harness)
    seen = len(model.seen)
    await agent.resume(own.awaiting.interrupt_id, "approve", reviewer=USER)
    await until(lambda: _final(harness, task.run_id))
    await until(lambda: _all_chat_final(harness))
    await chatted(agent, "and now?")
    notes = [t for msgs in model.seen[seen:] for t in notification_text(msgs)]
    ended = [t for t in notes if "<status>success</status>" in t]
    assert ended, notes
    assert all(QUESTION in t and '"answer": "approve"' in t for t in ended), ended
    assert not any("reviewer" in t for t in ended)


# --------------------------------------------------------------------------- an answer, then an update
class Refund:
    """A sub-agent whose irreversible ``credit`` asks a person, then takes until the test lets
    it finish (``paid``): the approved call is in flight a while after the answer."""

    def __init__(self) -> None:
        self.go = asyncio.Event()
        self.paid = asyncio.Event()
        self.started = 0
        self.done = 0

        @tool(side_effects="irreversible")
        async def credit(order: str) -> str:
            """Credit an order (asks a person first)."""
            self.started += 1
            await self.paid.wait()
            self.done += 1
            return f"credited {order}"

        self.credit = credit

    async def refunder(self, input: str, agent: Runtime) -> str:
        """Refund an order."""
        await self.go.wait()
        said = await agent.tools.call(self.credit, order="ORD-1")
        return f"REFUNDED: {said}"


async def asked_in_chat_runs(harness: Harness) -> int:
    """How many times the chat paused on a background task's question, answered or not."""
    runs = [r async for r in harness.runs.iterate(agent_id="chat", thread_id=THREAD)]
    count = 0
    for summary in runs:
        asked = [e.interrupt for e in (await harness.runs.resolutions(summary.run_id)).items]
        asked += [summary.awaiting] if summary.awaiting is not None else []
        count += sum(
            1 for i in asked if ((i.payload or {}).get("subagent") or {}).get("background")
        )
    return count


async def test_b2_an_update_right_after_the_answer_loses_neither_the_approval_nor_the_call(
    harness: Harness,
) -> None:
    """The third real-model run: the task pauses for approval; the chat (idle) asks it in a
    turn of its own; the person approves; that same turn's model, told the user allowed it,
    calls ``update_async_task`` at once "to pass it on". The approved call runs exactly once,
    the person is not asked a second time, the task ends, and the chat's model is told it
    ended: that turn refuses the update (it handed the answer on and has no newer instruction
    from the user)."""
    refund = Refund()
    wrapped = arm(harness.wrap(refund.refunder, id="refunder"), [refund.credit])
    model = Model(
        turns=[
            ("start_async_task", {"description": "refund ORD-1", "subagent_type": "refunder"}),
            "Started.",
            with_task("update_async_task", message="The user allowed credit once. Continue."),
            "Passed it on.",
            *["Noted."] * 8,
        ]
    )
    agent = harness.wrap(ReAct("You help.", model, subagents=[wrapped]), id="chat")
    task = await started(harness, agent)
    refund.go.set()
    await until(lambda: _paused(harness, task.run_id))
    own = await asked_in_the_chat(harness)
    await agent.resume(own.awaiting.interrupt_id, "approve", reviewer=USER)
    refund.paid.set()
    await asyncio.sleep(1.5)  # whatever goes on settles
    runs = await task_runs(harness, task)
    latest = await harness.runs.get(runs[-1].run_id)
    told_success = [u for msgs in model.seen for u in told(msgs) if u.get("status") == "success"]
    outcome = {
        "credit done": refund.done,
        "asked in the chat": await asked_in_chat_runs(harness),
        "task": latest.status if latest is not None else None,
        "told success": len(told_success) > 0,
    }
    assert outcome == {
        "credit done": 1,
        "asked in the chat": 1,
        "task": RunStatus.SUCCESS,
        "told success": True,
    }, outcome


def refunding(harness: Harness, refund: Refund, *turns: Any) -> tuple[Agent, Model]:
    """A chat whose sub-agent refunds (:class:`Refund`), its model scripted with ``turns``
    after the start."""
    wrapped = arm(harness.wrap(refund.refunder, id="refunder"), [refund.credit])
    model = Model(
        turns=[
            ("start_async_task", {"description": "refund ORD-1", "subagent_type": "refunder"}),
            "Started.",
            *turns,
        ]
    )
    return harness.wrap(ReAct("You help.", model, subagents=[wrapped]), id="chat"), model


async def answered_in_the_chat(harness: Harness, agent: Agent, refund: Refund) -> Any:
    """The task pauses on the approval of ``credit``; the chat's own turn asks it; the person
    approves: the task, whose approved call is then in flight."""
    task = await started(harness, agent)
    refund.go.set()
    await until(lambda: _paused(harness, task.run_id))
    own = await asked_in_the_chat(harness)
    await agent.resume(own.awaiting.interrupt_id, "approve", reviewer=USER)
    await until(lambda: refund.started == 1)
    return task


async def test_b2_the_turn_that_handed_the_answer_on_tells_its_model_so(harness: Harness) -> None:
    """After the person's answer, the next request of the turn that handed it to the task says,
    once: which task, the question, the answer (no reviewer), that it was handed to the task,
    which goes on with it, and that nothing needs passing on."""
    refund = Refund()
    agent, model = refunding(harness, refund, *["Noted."] * 8)
    task = await answered_in_the_chat(harness, agent, refund)
    shown = model.seen[2]  # the own turn's first model call, after the answer
    notes = notification_text(shown)
    handed = [t for t in notes if background.NEXT[background.HANDED_STEP] in t]
    assert len(handed) == 1, notes
    [note] = handed
    assert task.thread_id in note
    assert "Approve credit? credit is irreversible." in note and '"answer": "approve"' in note
    assert "reviewer" not in note
    assert notes.index(note) == len(notes) - 1  # after the notification that it waited
    refund.paid.set()
    await until(lambda: _final(harness, task.run_id))


async def test_b2_the_next_turns_update_reaches_the_task(harness: Harness) -> None:
    """The refusal does not outlive the turn that handed the answer on: the user's next turn
    sends the task new instructions as today (``interrupt``: its run at work cancelled, a
    follow-up started)."""
    refund = Refund()
    agent, _ = refunding(
        harness,
        refund,
        "Noted.",
        with_task("update_async_task", message="Refund ORD-2 instead."),
        *["Noted."] * 4,
    )
    task = await answered_in_the_chat(harness, agent, refund)
    sent = await chatted(agent, "refund ORD-2 instead")
    await until(lambda: _two_runs(harness, task))
    old, new = await task_runs(harness, task)
    assert old.run_id == task.run_id and old.status is RunStatus.CANCELLED
    # the follow-up is a new run: its call is asked about again, in this turn (as today)
    assert sent.status is RunStatus.PAUSED and sent.interrupt is not None
    assert sent.interrupt.payload is not None  # it names the task
    assert sent.interrupt.payload["subagent"]["run_id"] == new.run_id
    refund.paid.set()


async def _two_runs(harness: Harness, task: Any) -> bool:
    return len(await task_runs(harness, task)) == 2
