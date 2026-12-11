"""A conversation's earlier turns after a restart, memory off, where the framework keeps its own
thread in RAM (``Agent.recalled``, ``Adapter.held_runs``): a new process's checkpointer holds
none of the thread, so the run store's turns are replayed (each one's question and answer, as
``ReAct``'s replay gives them) and the list of earlier turns does not say the history above
holds their steps; a checkpointer that holds the thread (one saver both processes share, as a
persistent one is) is sent what it was before, and nothing replayed."""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from tests.support.chat_model import ScriptedChatModel
from trellis import Harness, Settings
from trellis.contracts import RunEventType, RunStatus
from trellis.harness import chats
from trellis.harness.adapters.langgraph import LangGraphAdapter
from trellis.harness.runs import LocalRuns

FIRST = "How many units of SKU-22 are in stock?"
ANSWER = "SKU-22: 140 units in Hartford."
SECOND = "Which carrier ships to Boston?"
CARRIER = "Northline ships to Boston."
HELD = chats.TIMES.format(which="earlier")


def _sent(model: ScriptedChatModel, call: int) -> str:
    return "\n".join(str(m.content) for m in model.seen[call])


def _agent(h: Harness, saver: InMemorySaver, model: ScriptedChatModel) -> Any:
    return h.wrap(create_agent(model, checkpointer=saver), id="restarted", without={"memory"})


async def _asked(agent: Any, text: str) -> None:
    result = await agent.run(text, user="ada", thread="t")
    assert result.status is RunStatus.SUCCESS, result.error


async def test_after_a_restart_the_run_store_turns_are_replayed_and_not_said_held() -> None:
    runs = LocalRuns()
    async with Harness(config=Settings(), runs=runs) as h:
        agent = _agent(h, InMemorySaver(), ScriptedChatModel(turns=[ANSWER, CARRIER]))
        await _asked(agent, FIRST)
        await _asked(agent, SECOND)
    # the service restarted: a new process, its checkpointer empty
    model = ScriptedChatModel(turns=["You asked about SKU-22.", "Twice."])
    async with Harness(config=Settings(), runs=runs) as h:
        agent = _agent(h, InMemorySaver(), model)
        await _asked(agent, "What did you answer to my first question?")
        sent = _sent(model, 0)
        assert FIRST in sent and ANSWER in sent and CARRIER in sent  # from the run store
        assert HELD not in sent  # its history holds their questions and answers, not steps
        # the next turn: the checkpointer holds the replay and that turn, not the steps of the
        # turns before the restart — nor is anything replayed twice
        await _asked(agent, "How many questions have I asked?")
        sent = _sent(model, 1)
        assert sent.count(ANSWER) == 1 and HELD not in sent


async def test_a_checkpointer_that_holds_the_thread_is_sent_what_it_was_before() -> None:
    runs, saver = LocalRuns(), InMemorySaver()  # one saver for both: as a persistent one
    async with Harness(config=Settings(), runs=runs) as h:
        await _asked(_agent(h, saver, ScriptedChatModel(turns=[ANSWER])), FIRST)
    model = ScriptedChatModel(turns=["You asked about SKU-22."])
    async with Harness(config=Settings(), runs=runs) as h:
        await _asked(_agent(h, saver, model), "What did you answer to my first question?")
    sent = _sent(model, 0)
    assert sent.count(ANSWER) == 1 and sent.count(FIRST) == 2  # its history, and the list
    assert HELD in sent


async def test_a_checkpointer_that_cannot_be_read_is_taken_to_hold_the_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(*_: Any) -> frozenset[str]:
        raise RuntimeError("the saver is down")

    runs = LocalRuns()
    async with Harness(config=Settings(), runs=runs) as h:
        await _asked(_agent(h, InMemorySaver(), ScriptedChatModel(turns=[ANSWER])), FIRST)
    monkeypatch.setattr(LangGraphAdapter, "held_runs", broken)
    model = ScriptedChatModel(turns=["I cannot say."])
    async with Harness(config=Settings(), runs=runs) as h:
        agent = _agent(h, InMemorySaver(), model)
        asked = "What did you answer to my first question?"
        events = [e async for e in agent.stream(asked, user="ada", thread="t")]
    assert events[-1].type is RunEventType.RUN_FINISHED
    warned = [e.data["message"] for e in events if e.data.get("code") == "earlier_turns"]
    assert warned == ["the turns the framework holds: the saver is down"]  # and as before:
    assert ANSWER not in _sent(model, 0) and HELD in _sent(model, 0)
