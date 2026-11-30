"""What a later turn's model is sent of the earlier turns' steps with memory off, where the
target keeps no session of its own and the harness sends the conversation's earlier turns
(``chats``: the list under ``## This conversation``) — on ReAct, ReAct on Deep Agents, a Deep
Agents graph and OpenAI Agents, each with a scripted model, asserted on the request the model
was sent at the next turn:

* every step of a turn, within the list's budget (``chats.facts_budget``) — never a count of
  steps; past the budget the oldest turns' steps are shortened first, each saying how many
  were left out (F-28);
* a step a person approved, or rejected, says so (F-29);
* a turn that was cancelled, failed or ran out of time says its steps and how it ended, the
  step it cut short as not completed (F-37);
* a step is the call made, with the arguments given, and how it ended — never what it returned,
  and the list's first line says so (``chats.TURNS``)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, Final

import pytest
from agents import Agent as OpenAIAgent
from deepagents import create_deep_agent

from tests.support.arm import arm, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from tests.support.planned import PlannedChat, PlannedChatModel, PlannedModel
from trellis import Harness, ReAct, tool
from trellis.contracts import RunStatus
from trellis.harness import chats, conversation, frontend
from trellis.harness.automatic import JournalBackend

KINDS: Final = ["react", "react_deepagents", "deepagents", "openai_agents"]
THREAD: Final = "steps"
#: the step of an audit that never returns (the run is cancelled, or runs out of time, in it)
STUCK: Final = 3
BLOCKED: dict[str, asyncio.Event] = {}


@tool(side_effects="read")
def count(n: int) -> str:
    """Count item n (n: a number such as 3)."""
    return f"item {n} counted"


@tool(side_effects="read")
def note(n: int, text: str) -> str:
    """Note item n with a text (n: a number; text: what to note)."""
    return f"item {n} noted"


@tool(side_effects="write")
def post_count(n: int) -> str:
    """Post the count n to the ledger (n: a number such as 24)."""
    return f"posted {n}"


@tool(side_effects="read")
def close_count(ref: str) -> str:
    """Close the count filed under a reference (ref: such as K-5767)."""
    return "count closed: result code RC-7048"


@tool(side_effects="read")
async def audit(part: int) -> str:
    """Audit part n of the books (part: a number such as 1)."""
    if part == STUCK:
        BLOCKED["started"].set()
        await asyncio.Event().wait()  # never returns: the run ends in it
    return f"part {part} audited"


def _model(kind: str, *, turns: list[Any] | None = None, plan: list[Any] | None = None) -> Any:
    """A scripted model for ``kind`` answering ``turns`` in order, or a planned one making
    ``plan``'s calls (``tests.support.planned``: one that a resume asks again follows it)."""
    if kind == "openai_agents":
        return ScriptedModel(list(turns or [])) if plan is None else PlannedModel(plan)
    if kind == "deepagents":
        return (
            ScriptedChatModel(turns=list(turns or []))
            if plan is None
            else PlannedChatModel(plan=plan)
        )
    return ScriptedChat(list(turns or [])) if plan is None else PlannedChat(plan)


async def _agent(h: Harness, kind: str, model: Any, tools: list[Any]) -> Any:
    """An agent of ``kind`` on ``model``, memory off."""
    if kind == "openai_agents":
        target: Any = OpenAIAgent(name="worker", instructions="You work.", model=model)
    elif kind == "deepagents":
        built = await native_tools(h, *tools, framework="deepagents")
        target = create_deep_agent(model=model, tools=built, system_prompt="You work.")
    elif kind == "react_deepagents":
        target = ReAct(system_prompt="You work.", model=model, backend=JournalBackend())
    else:
        target = ReAct(system_prompt="You work.", model=model)
    return arm(h.wrap(target, id=f"steps-{kind}", without={"memory"}), tools)


def _strings(value: Any) -> Iterator[str]:
    """Every text in what a model was sent."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)
    elif hasattr(value, "content"):  # a LangChain message
        yield from _strings(value.content)


def _sent(kind: str, model: Any) -> list[str]:
    """Every text in the last request the model was sent."""
    if kind == "openai_agents":
        sent: Any = [model.system[-1], model.inputs[-1]]
    elif kind == "deepagents":
        sent = model.seen[-1]
    else:
        sent = model.requests[-1]["messages"]
    return list(_strings(sent))


def _listed(kind: str, model: Any) -> str:
    """The earlier turns' list (``chats.HEADING`` to the next heading) in the last request the
    model was sent."""
    found = next(t for t in _sent(kind, model) if chats.HEADING in t)
    listed = found[found.index(chats.HEADING) :]
    end = listed.find("\n## ", 1)
    return listed if end < 0 else listed[:end]


def _again(kind: str, model: Any, *turns: Any) -> None:
    """``model`` answers ``turns`` from now on (a planned one: makes no more calls)."""
    if isinstance(model, PlannedChat):
        model.script.plan = []
    elif isinstance(model, PlannedChatModel | PlannedModel):
        model.plan = []
    else:
        model.turns = list(turns)


async def _ran(agent: Any, text: str, status: RunStatus = RunStatus.SUCCESS, **given: Any) -> Any:
    done = await asyncio.wait_for(agent.run(text, user="ada", thread=THREAD, **given), 60)
    assert done.status is status, done.error
    return done


@pytest.mark.parametrize("kind", KINDS)
async def test_after_a_turn_of_24_tool_calls_the_next_request_names_all_24(
    harness: Harness, kind: str
) -> None:
    """F-28: "which tools did you call and how many steps?" after 24 steps was answered "12
    steps and 13 more that I can't see": a turn's steps were cut at 12, by count."""
    first = [("count", {"n": n}) for n in range(1, 13)]
    second = [("count", {"n": n}) for n in range(13, 25)]
    model = _model(kind, turns=[first, second, "Counted 24 items.", "24 steps, all count."])
    agent = await _agent(harness, kind, model, [count])
    await _ran(agent, "Count items 1 to 24.")
    await _ran(agent, "Which tools did you call and how many steps?")
    listed = _listed(kind, model)
    assert [n for n in range(1, 25) if f"count(n={n}) ok" not in listed] == [], listed
    # no step was decided: the list is as ever, its turns right under its first line
    assert chats.DECISIONS not in listed and listed.splitlines()[2].startswith("1. "), listed


@pytest.mark.parametrize("kind", KINDS)
async def test_the_next_request_says_which_step_a_person_approved_and_which_they_rejected(
    harness: Harness, kind: str
) -> None:
    """F-29: "at which step did you need my approval?" was answered "none": nothing the model
    was sent said a person approved a step."""
    plan = [("post_count", {"n": 24}), ("post_count", {"n": 25})]
    model = _model(kind, plan=plan)
    agent = await _agent(harness, kind, model, [post_count])
    paused = await _ran(agent, "Post the counts 24 and 25.", RunStatus.PAUSED)
    again = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
    assert again.status is RunStatus.PAUSED, again.error
    done = await agent.resume(again.interrupt.interrupt_id, "reject", reviewer="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    _again(kind, model, "At the first step.")
    await _ran(agent, "At which step did you need my approval?")
    listed = _listed(kind, model)
    assert f"post_count(n=24) ok ({chats.APPROVED})" in listed, listed
    assert f"post_count(n=25) rejected ({chats.REJECTED})" in listed, listed
    assert "ada" not in listed  # no person's name


@pytest.mark.parametrize("kind", KINDS)
async def test_the_list_says_its_steps_are_the_calls_made_not_what_they_returned(
    harness: Harness, kind: str
) -> None:
    """A real model on OpenAI Agents answered rightly that ``close_count`` returned RC-7048,
    then, asked which tools it had called, took that answer back: its steps said
    ``close_count(ref="K-5767") ok`` and no RC-7048, and it read the call's argument as what the
    step returned. Here, as there, the later turn holds no tool result of the earlier one (no
    session, no window known: its question and answer are replayed), only the list — which
    says, in the line that introduces it, that a call's result is not repeated in it."""
    first = [("close_count", {"ref": "K-5767"})]
    replies = ["close_count returned RC-7048.", "One step: close_count."]
    model = _model(kind, turns=[first, *replies])
    agent = await _agent(harness, kind, model, [close_count])
    await _ran(agent, "Please run the cycle-count workflow.")
    await _ran(agent, "Which tools did you call, and how many steps were there?")
    listed = _listed(kind, model)
    assert 'close_count(ref="K-5767") ok' in listed, listed  # the call, its arguments given
    # what it returned is in no part of the request: not in the list, not replayed
    assert not [t for t in _sent(kind, model) if "count closed: result code" in t]
    # and the line that introduces the list says what a step holds and what it does not
    first_line = listed.splitlines()[1]
    said = "each a call with the arguments you gave it and how it ended"
    assert first_line.endswith(f"{said}; what a call returned is not repeated here."), listed


#: Each decision a person makes of a call, and the step the list then says. OpenAI Agents'
#: ``edit`` is the SDK's rejection telling its model to call again with the edited arguments
#: (docs/frameworks/openai-agents.md): a planned model, which makes its plan's call, does not.
DECIDING: Final = [
    pytest.param(kind, decision, said, id=f"{kind}-{decision}")
    for kind in KINDS
    for decision, said in [
        ("approve", f"post_count(n=24) ok ({chats.APPROVED})"),
        ("reject", f"post_count(n=24) rejected ({chats.REJECTED})"),
        ("edit", f"post_count(n=26) ok ({chats.EDITED})"),
    ]
    if (kind, decision) != ("openai_agents", "edit")
]


@pytest.mark.parametrize(("kind", "decision", "said"), DECIDING)
async def test_a_decided_step_is_said_with_where_the_decision_comes_from(
    harness: Harness, kind: str, decision: str, said: str
) -> None:
    """A real model told a step was approved trusted its transcript instead, where the call
    and its result show no approval: the list says once, under its first line, that a
    person's decision is the system's record, asked outside the tool (``chats.DECISIONS``)."""
    model = _model(kind, plan=[("post_count", {"n": 24})])
    agent = await _agent(harness, kind, model, [post_count])
    paused = await _ran(agent, "Post the count 24.", RunStatus.PAUSED)
    edited = {"answer": {"n": 26}} if decision == "edit" else {}
    done = await agent.resume(paused.interrupt.interrupt_id, decision, reviewer="ada", **edited)
    assert done.status is RunStatus.SUCCESS, done.error
    _again(kind, model, "At the first step.")
    await _ran(agent, "At which step did you need my approval?")
    listed = _listed(kind, model)
    assert said in listed, listed
    assert listed.splitlines()[2] == chats.DECISIONS, listed  # once, under its first line
    assert listed.count(chats.DECISIONS) == 1


async def _cancelled(agent: Any) -> None:
    """A turn whose run is cancelled in its third step."""
    task = asyncio.ensure_future(agent.run("Audit the books.", user="ada", thread=THREAD))
    await asyncio.wait_for(BLOCKED["started"].wait(), 30)
    [run_id] = agent.running
    await agent.cancel(run_id, reason="enough")
    assert (await asyncio.wait_for(task, 30)).status is RunStatus.CANCELLED


@pytest.mark.parametrize("ending", [RunStatus.CANCELLED, RunStatus.TIMEOUT, RunStatus.ERROR])
@pytest.mark.parametrize("kind", KINDS)
async def test_an_unfinished_turn_is_sent_with_its_steps_and_how_it_ended(
    harness: Harness, kind: str, ending: RunStatus
) -> None:
    """F-37: after a cancelled audit, "did my audit finish?" was sent the cancelled turn's
    question alone — no step, no ending — and the model began the audit again."""
    BLOCKED["started"] = asyncio.Event()
    parts = [("audit", {"part": n}) for n in range(1, STUCK + 1)]
    # failing, the model answers two steps and no more (no reply is scripted after them)
    failing = ending is RunStatus.ERROR
    model = _model(kind, turns=parts[:2]) if failing else _model(kind, plan=parts)
    agent = await _agent(harness, kind, model, [audit])
    if ending is RunStatus.CANCELLED:
        await _cancelled(agent)
    else:
        await _ran(agent, "Audit the books.", ending, run_timeout=3)
    _again(kind, model, "No: it did not finish.")
    await _ran(agent, "Did my audit finish?")
    listed = _listed(kind, model)
    assert '"Audit the books."' in listed, listed
    assert "audit(part=1) ok" in listed and "audit(part=2) ok" in listed, listed
    assert chats.ENDINGS[ending] in listed, listed
    if ending is not RunStatus.ERROR:  # the step it was in when it ended
        assert f"audit(part={STUCK}) {chats.NOT_COMPLETED}" in listed, listed


@pytest.mark.parametrize("kind", KINDS)
async def test_a_long_chat_keeps_the_newest_steps_whole_and_shortens_the_oldest_first(
    harness: Harness, kind: str
) -> None:
    """Past its budget, the list shortens the oldest turns' steps first, each saying how many
    it left out, and keeps every turn and the newest turns' steps whole: the whole list within
    ``chats.facts_budget``."""
    turns: list[Any] = []
    long = 12
    for t in range(long):
        turns += [
            [("note", {"n": 100 * t + k, "text": "x" * 60}) for k in range(24)],
            f"Noted {t}.",
        ]
    model = _model(kind, turns=[*turns, "All noted."])
    agent = await _agent(harness, kind, model, [note])
    for t in range(long):
        await _ran(agent, f"Note batch {t}.")
    await _ran(agent, "What did you note?")
    listed = _listed(kind, model)
    whole = agent.context_budget  # the list's budget (``chats.facts_budget``)
    budget = whole - int(whole * frontend.SHARE)
    assert chats.tokens(listed) <= budget, (chats.tokens(listed), budget)
    lines = [line for line in listed.splitlines() if line[:1].isdigit()]
    assert [f'"Note batch {t}."' in line for t, line in enumerate(lines)] == [True] * long
    shown = [
        sum(f"note(n={100 * t + k}," in line for k in range(24)) for t, line in enumerate(lines)
    ]
    assert shown == sorted(shown) and shown[-1] == 24 and shown[0] < 24, shown  # oldest first
    for t, line in enumerate(lines):
        if shown[t] < 24:  # each shortened turn says how many it left out
            assert chats.LEFT_OUT.format(left=24 - shown[t]) in line, line


@pytest.mark.parametrize("ending", [RunStatus.ERROR, RunStatus.TIMEOUT])
@pytest.mark.parametrize("kind", ["react", "openai_agents"])
async def test_a_failed_turn_larger_than_the_replay_leaves_the_turns_before_it_replayed(
    harness: Harness, kind: str, ending: RunStatus
) -> None:
    """A failed or timed-out turn is never replayed: its question, however large (a pasted
    document), takes none of the replay's budget, so the answered turn before it is still
    replayed — and the list still names it, with how it ended."""
    model = _model(kind, turns=["Freight for order 7 to Lyon is 412 EUR."])
    agent = await _agent(harness, kind, model, [])
    await _ran(agent, "Quote freight for order 7 to Lyon.")
    pasted = "Audit this document: " + "lorem ipsum " * (conversation.EARLIER_TOKENS // 2)
    if ending is RunStatus.ERROR:  # no reply is scripted: the model call fails
        await _ran(agent, pasted, ending)
    else:  # past its deadline before it starts
        late = datetime.now(UTC) - timedelta(seconds=1)
        await _ran(agent, pasted, ending, run_timeout=60, deadline=late)
    _again(kind, model, "412 EUR.")
    await _ran(agent, "What freight did I get?")
    sent = "\n".join(
        _strings([model.system[-1], model.inputs[-1]])
        if kind == "openai_agents"
        else _strings(model.requests[-1]["messages"])
    )
    assert "Quote freight for order 7 to Lyon." in sent, sent[:2000]
    assert "Freight for order 7 to Lyon is 412 EUR." in sent, sent[:2000]
    listed = _listed(kind, model)
    assert '"Audit this document: lorem ipsum' in listed and chats.ENDINGS[ending] in listed, listed
