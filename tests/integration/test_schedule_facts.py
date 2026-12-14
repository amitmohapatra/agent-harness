"""What a model offered the schedule tools is told of schedules, whichever way it reaches them:
the facts a schedule question needs (where a run happens, where its reply goes) are in the
request every adapter sends — after the instructions where the harness says the day, in the
turn's note where the framework says the date itself (Claude Code, Kimi Code), whose tools'
descriptions it reads only once it searches for them."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from agents import Agent

from tests.integration.test_claude import options, started_with
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import Harness, ReAct, Runtime
from trellis.contracts import RunStatus
from trellis.harness import schedules
from trellis.harness.middleware import FIT_DESCRIPTION


async def _react(harness: Harness, _: Path) -> str:
    model = ScriptedChat(["ok"])
    agent = harness.wrap(ReAct(system_prompt="You answer.", model=model), id="facts-react")
    await agent.run("will my check run if my laptop is off?", user="u1")
    [system] = [m for m in model.requests[0]["messages"] if m["role"] == "system"]
    return str(system["content"])


async def _openai(harness: Harness, _: Path) -> str:
    model = ScriptedModel(["ok"])
    agent = harness.wrap(Agent(name="w", instructions="You answer.", model=model), id="facts-oa")
    await agent.run("will my check run if my laptop is off?", user="u1")
    return str(model.system[0])


async def _function(harness: Harness, _: Path) -> str:
    told: list[str] = []

    async def chat(input: str, agent: Runtime) -> str:
        told.append(schedules.dated(agent))
        return "ok"

    await harness.wrap(chat, id="facts-fn").run("will it run?", user="u1")
    return told[0]


async def _claude(harness: Harness, tmp_path: Path) -> str:
    agent = harness.wrap(options(tmp_path, [{"text": "ok"}]), id="facts-claude")
    await agent.run("will my check run if my laptop is off?", user="u1")
    return str(started_with(tmp_path)["context"])


SENT = {"react": _react, "openai-agents": _openai, "function": _function, "claude": _claude}


@pytest.fixture(params=list(SENT))
async def sent(request: pytest.FixtureRequest, harness: Harness, tmp_path: Path) -> str:
    """What the model is told beside its instructions on each adapter kind, the schedule tools
    offered (a function target: the text the harness hands it, ``schedules.dated``)."""
    return await SENT[request.param](harness, tmp_path)


pytestmark = pytest.mark.host_execution


def _has(text: str, *facts: str) -> None:
    missing = [f for f in facts if f.lower() not in text.lower()]
    assert not missing, (missing, text)


async def test_where_a_run_happens_and_where_its_reply_goes(sent: Any) -> None:
    _has(sent, "not on the user's device", "device off", "posted in the chat")


async def test_a_run_in_no_chat_is_told_its_schedules_post_in_none(harness: Harness) -> None:
    """What a run sets is posted in its chat (``thread_id`` in the schedule's metadata) only
    when it is a chat's: every run is told, in the one text that stays the same from run to run
    (a prompt cache keeps it), that one set outside a chat is posted in none."""
    told: list[str] = []

    async def chat(input: str, agent: Runtime) -> str:
        told.append(schedules.dated(agent))
        return "ok"

    agent = harness.wrap(chat, id="facts-thread")
    await agent.run("hi", user="u1", thread="t1")
    await agent.run("hi", user="u1")
    in_chat, in_none = told
    _has(in_chat, "posted in the chat")
    _has(in_none, "one set outside a chat posts in none")


async def test_the_facts_every_schedule_question_needs_and_the_users_limits(sent: Any) -> None:
    """Said once, whichever tool the model loads, only what no tool says: who sees them, what a
    run does unattended, times in words, and the user's limits — the least time between runs
    the one the tools keep to. How a run or a condition behaves is the tools' to say."""
    _has(
        sent,
        "only their own schedules",
        "not done unattended",
        "never as a cron",
        "at least 1 hour apart",
        "at most 5 schedules",
        "10 minutes and 30 tool calls",
        "3 failed runs in a row",
        "90 days",
    )


async def test_the_least_time_said_is_the_users_and_the_same_every_turn(harness: Harness) -> None:
    """The user's own limits (``Harness(schedule_limits=)``) are what the run is told, not the
    deployment's defaults — the same text every turn, whether or not the run store's floor was
    read within the last minute (a changed text restarts a prompt cache, and leaves two limits
    in a CLI's session): the user's least time is true as a least, and the tools say the
    store's larger floor when it is reached. Limits that cannot be read are not said, with a
    warning."""
    told: list[str] = []

    async def chat(input: str, agent: Runtime) -> str:
        told.append(schedules.dated(agent))
        return "ok"

    async def theirs(user: str, tenant: str) -> schedules.ScheduleLimits:
        if user == "broken":
            raise RuntimeError("no limits")
        return schedules.ScheduleLimits(min_interval=7200, max_per_user=2)

    harness.schedule_limits = theirs
    agent = harness.wrap(chat, id="facts-limits")
    await agent.run("hi", user="u1")
    _has(told[-1], "at least 2 hours apart", "at most 2 schedules")
    harness.schedule_floors["default"] = (3 * 3600.0, float("inf"))  # the run store's, read
    await agent.run("hi", user="u1")
    assert told[1] == told[0]
    events = [e async for e in agent.stream("hi", user="broken")]
    assert "limits:" not in told[-1] and "only their own schedules" in told[-1]
    said = [e.data["message"] for e in events if e.data.get("name") == "warning"]
    assert said == ["the schedule limits: RuntimeError"], said


async def test_list_schedules_says_when_to_read_the_users_schedules(harness: Harness) -> None:
    """The request never says the user has schedules: the tool that reads them says, in its
    first sentence, when to read them, then what a reference that fits several does and what
    each reads back; the rule to read them before one is made is said once, by schedule_task."""
    model = ScriptedChat(["ok"])
    agent = harness.wrap(ReAct(system_prompt="You answer.", model=model), id="facts-list")
    await agent.run("tell me every time the stock is under 5", user="u1")
    described = {
        t["function"]["name"]: t["function"]["description"] for t in model.requests[0]["tools"]
    }
    listing = described["list_schedules"]
    _has(
        listing.split(". ")[0],
        "scheduled tasks",
        "asks what is set",
        "refers to one",
    )
    _has(listing, "pass all their ids", "next run", "last run", "why it is paused or failing")
    assert "before mak" not in listing
    _has(described["schedule_task"], "Read list_schedules first in this turn")


def test_the_check_now_rule_is_where_a_model_fills_a_condition() -> None:
    """Said only in ``schedule_task``'s description, the rule to check a condition first was
    skipped live (list_schedules, then schedule_task, on four adapters): it is said once, in
    the ``condition`` property a model reads as it fills one; the description keeps the other
    condition rules."""
    [made] = [t.spec for t in schedules.schedule_tools() if t.name == "schedule_task"]
    assert made.input_schema is not None
    condition = made.input_schema["properties"]["condition"]["description"]
    assert condition == (
        "Report only when this holds. Check it once now with your tools and tell the user the "
        "value before scheduling."
    )
    assert "check it once now" not in made.description.lower()
    _has(made.description, "holds already: say so", "If no tool of yours can check it")


def test_each_schedule_tools_first_sentence_is_whole_in_a_fitted_window() -> None:
    """A window that compacts a tool's description keeps its first sentence, at most
    ``FIT_DESCRIPTION`` characters: each schedule tool's says what it is for whole."""
    for tool in schedules.schedule_tools():
        first = re.split(r"(?<=[.!?])\s", tool.spec.description, maxsplit=1)[0]
        assert len(first) <= FIT_DESCRIPTION, (tool.name, first)


async def test_a_run_offered_the_tools_asks_the_run_store_nothing_as_it_starts(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a run is told of the user's limits costs no call to the run store: its least time
    between runs is the store's floor where that is known without asking it (read lately by a
    schedule tool), else the user's own, still true as a least — never more than is true."""
    asked: list[str | None] = []

    async def policy(*, tenant: str | None = None) -> Any:
        asked.append(tenant)
        raise AssertionError("the run store was asked as the run started")

    monkeypatch.setattr(harness.runs.schedules, "policy", policy, raising=False)
    told: list[str] = []

    async def chat(input: str, agent: Runtime) -> str:
        told.append(schedules.dated(agent))
        return "ok"

    done = await harness.wrap(chat, id="facts-unasked").run("hi", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert asked == []
    assert "at least 1 hour apart" in told[-1] and "at most 5 schedules" in told[-1], told[-1]


async def test_a_cli_that_says_its_own_date_is_told_which_date_to_use(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code (and Kimi Code) say the date themselves, on the machine's clock, with no
    switch to turn it off; the turn's note says the day and the hour in the user's zone, and
    that it is the one to use when the two differ."""
    told = await _claude(harness, tmp_path)
    _has(told, "It is now", "the date and hour to use", "another date you are given")
