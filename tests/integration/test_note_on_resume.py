"""A run resumed after a person's answer is sent the note its model was sent before the pause:
the resumed attempt makes the run's note again (``Agent.push``), and a LangGraph graph whose
model calls the harness makes is sent it with each model call (``middleware.noted``), never
from its checkpoint. What the note says of the conversation — its earlier turns, what waits
on a person — is said of the run as it was asked, not of its own pause."""

from __future__ import annotations

from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from tests.support.chat_model import ScriptedChatModel
from trellis import Harness, middleware
from trellis.contracts import RunStatus
from trellis.harness.history import ASKED_WITH
from trellis.harness.tools.ask import ASK_USER

KINDS = ["create_agent", "create_agent-middleware", "deepagents"]
ASKS = (ASK_USER, {"question": "Which region?", "options": ["north", "south"]})
#: How the note's part begins.
TAG = ASKED_WITH.partition("\n")[0]


@tool
def stock(sku: str) -> str:
    """Units of a SKU in stock, by its SKU code."""
    return f"{sku}: 7"


stock.metadata = {"side_effects": "read"}


def built(kind: str, model: ScriptedChatModel, saver: Any) -> Any:
    if kind == "deepagents":
        return create_deep_agent(model=model, tools=[stock], checkpointer=saver)
    given = middleware() if kind.endswith("middleware") else ()
    return create_agent(model, tools=[stock], middleware=given, checkpointer=saver)


def notes(model: ScriptedChatModel) -> list[str]:
    """The note each model call was sent with its question, in call order."""
    found = []
    for request in model.seen:
        [asked] = [m for m in request if isinstance(m, HumanMessage)][-1:]
        parts = asked.content if isinstance(asked.content, list) else []
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict)]
        [note] = [t for t in texts if t.startswith(TAG)]
        found.append(note)
    return found


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("saver", [InMemorySaver, None], ids=["checkpointed", "re-run"])
async def test_a_resumed_run_is_sent_the_note_it_was_sent_before_its_pause(
    harness: Harness, kind: str, saver: Any
) -> None:
    """A second turn of a conversation (its note says the first), paused by its question and
    resumed: every model call of the turn is sent one note. (A graph with no checkpoint in the
    run — no checkpointer, no ``middleware()``, which keeps one in the run — is re-run: its
    model asks again and the journal answers.)"""
    first = [("stock", {"sku": "a"}), "7 of a."]
    rerun = saver is None and not kind.endswith("middleware")
    model = ScriptedChatModel(turns=[*first, ASKS, *([ASKS] if rerun else []), "north"])
    agent = harness.wrap(built(kind, model, saver and saver()), id="asker")
    assert (await agent.run("stock of a?", user="ada", thread="t1")).status is RunStatus.SUCCESS
    before = len(model.seen)
    paused = await agent.run("and where?", user="ada", thread="t1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="north", reviewer="ada"
    )
    assert done.status is RunStatus.SUCCESS and done.answer == "north", done.error
    said = notes(model)[before:]
    assert len(said) >= 2 and len(set(said)) == 1, said
