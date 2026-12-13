"""A deferred answer: "start the job", then "tell me when it is done, and what it found". The
second turn's model is offered ``schedule_task`` on every adapter, and its description, one
source (``schedules.SPECS``) for all of them, says that such an ask is answered by a check that
reports back (or a question asking when). A turn without the schedule tools is sent nothing of
it. A scripted model shows what each model is sent; only a real one shows that it schedules."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from agents import Agent

from tests.integration.test_claude import options, started_with
from tests.support.arm import arm
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import Harness, ReAct, tool
from trellis.contracts import RunStatus
from trellis.harness.automatic import JournalBackend
from trellis.harness.own_runs import LIST_RUNS, RUNS_TOOLS
from trellis.harness.schedules import LATER, SCHEDULE_TOOLS

THREAD = "jb"
START = "Start the stock reconciliation for the Dundee warehouse."
NOTIFY = "Tell me when it is done, and what it found."


@tool(side_effects="read")
def start_reconciliation(warehouse: str) -> str:
    """Start the stock reconciliation of a warehouse; answers at once with the job's id.

    Args:
        warehouse: the warehouse's town, e.g. Leeds
    """
    return json.dumps({"job_id": "J-3993", "state": "started", "warehouse": warehouse})


@tool(side_effects="read")
def reconciliation_state(job_id: str) -> str:
    """How far a reconciliation job is.

    Args:
        job_id: the job's id
    """
    return json.dumps({"job_id": job_id, "state": "running", "percent": 0})


TOOLS = [start_reconciliation, reconciliation_state]
#: The ``schedules`` feature's tools: the schedule tools and ``list_runs``, off with them.
FEATURE_TOOLS = (*SCHEDULE_TOOLS, *RUNS_TOOLS)


def test_the_sentence_is_the_harness_own_words_about_its_tool() -> None:
    """One declarative sentence about when the tool is for a deferred answer: no list of a
    user's phrases to match."""
    assert LATER == (
        "When the user asks to be told once something under way is done, or to be reminded, "
        "schedule a check that reports back. If the time to check is unclear, ask the user when."
    )


async def _chat(harness: Harness, *, deep: bool, without: set[str]) -> list[dict[str, Any]]:
    """The two turns on ``ReAct`` (on Deep Agents with ``deep``): every request turn 2 sent."""
    model = ScriptedChat(
        [
            ("start_reconciliation", {"warehouse": "Dundee"}),
            "Started: job J-3993.",
            ("reconciliation_state", {"job_id": "J-3993"}),
            "It is still running.",
        ]
    )
    target = ReAct(
        "You are the operations assistant.",
        model,
        tools=TOOLS,
        context_window=200_000,
        backend=JournalBackend() if deep else None,
    )
    agent = harness.wrap(target, id=f"deferred-{deep}-{sorted(without)}", without=without)
    first = await agent.run(START, user="maya", thread=THREAD)
    assert first.status is RunStatus.SUCCESS, first.error
    asked = len(model.requests)
    second = await agent.run(NOTIFY, user="maya", thread=THREAD)
    assert second.status is RunStatus.SUCCESS, second.error
    return model.requests[asked:]


def _described(body: dict[str, Any]) -> dict[str, str]:
    return {t["function"]["name"]: t["function"]["description"] for t in body["tools"]}


@pytest.mark.parametrize("deep", [False, True], ids=["react", "react-deep-agents"])
async def test_react_offers_schedule_task_saying_it_answers_a_deferred_ask(
    harness: Harness, deep: bool
) -> None:
    requests = await _chat(harness, deep=deep, without=set())
    assert requests
    for body in requests:  # every model call of the turn: the tool and its sentence
        described = _described(body)
        assert set(SCHEDULE_TOOLS) <= described.keys()
        assert LATER in described["schedule_task"]
        # said once, in the schedule tool's own description, nowhere else in the request
        assert json.dumps(body).count(LATER) == 1


@pytest.mark.parametrize("deep", [False, True], ids=["react", "react-deep-agents"])
async def test_a_turn_without_the_schedule_tools_is_sent_nothing_of_it(
    harness: Harness, deep: bool
) -> None:
    """Without the schedule tools the request is the same but for the feature's five tools (the
    four schedule tools and ``list_runs``) and the hour beside the day after the instructions
    (said where ``schedule_task`` is offered, never in its definition) and what a run offered
    them is told of schedules before it (``schedules.told``): the sentence lives in
    ``schedule_task``'s description alone."""
    offered = (await _chat(harness, deep=deep, without=set()))[0]
    bare = (await _chat(harness, deep=deep, without={"runs"}))[0]
    assert LATER not in json.dumps(bare)
    assert len(FEATURE_TOOLS) == 5 and set(FEATURE_TOOLS) <= _described(offered).keys()
    assert not set(FEATURE_TOOLS) & _described(bare).keys()
    assert LIST_RUNS not in _described(bare)
    kept = [t for t in offered["tools"] if t["function"]["name"] not in FEATURE_TOOLS]
    assert kept == bare["tools"]
    said, hour = _texts(offered), re.compile(r", HH:MM-HH:MM \(")
    assert sum(len(hour.findall(text)) for _, text in said) == 1
    told = re.compile(r"About schedules: [^\n]+\n\n")
    assert sum(len(told.findall(text)) for _, text in said) == 1
    assert [(role, told.sub("", hour.sub(" (", text))) for role, text in said] == _texts(bare)


def _texts(body: dict[str, Any]) -> list[Any]:
    """A request's messages without their call ids and times (each run its own)."""
    out = []
    for m in body["messages"]:
        content = m.get("content")
        text = content if isinstance(content, str) else json.dumps(content)
        out.append((m["role"], _undated(text or "")))
    return out


def _undated(text: str) -> str:
    return re.sub(r"\d{2}:\d{2}(:\d{2})?( UTC)?", "HH:MM", text)


async def test_openai_agents_is_offered_the_same_words(harness: Harness) -> None:
    model = ScriptedModel(["It is still running."])
    target = Agent(name="ops", instructions="You are the operations assistant.", model=model)
    agent = arm(harness.wrap(target, id="deferred-openai"), TOOLS)
    result = await agent.run(NOTIFY, user="maya", thread=THREAD)
    assert result.status is RunStatus.SUCCESS, result.error
    [described] = model.described
    assert LATER in described["schedule_task"]


@pytest.mark.host_execution
async def test_claude_code_is_listed_the_same_words(harness: Harness, tmp_path: Path) -> None:
    """Claude Code reads the harness's tools from its MCP server: ``schedule_task`` there says
    the same sentence."""
    target = options(tmp_path, [{"text": "It is still running."}], system_prompt="You help.")
    agent = arm(harness.wrap(target, id="deferred-claude"), TOOLS)
    result = await agent.run(NOTIFY, user="maya", thread=THREAD)
    assert result.status is RunStatus.SUCCESS, result.error
    described = started_with(tmp_path)["described"]
    assert LATER in described["schedule_task"]
