"""How much of a chat the harness replays where nothing else keeps it (memory off): what the
model's window leaves, the window known on the OpenAI Agents SDK as on the LangChain agents —
their one lookup — and said on the stream whenever the chat's oldest turns are left out."""

from __future__ import annotations

import json
from typing import Any

import pytest
from agents import Agent, RunConfig
from agents.sandbox import SandboxAgent

from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import Harness, ReAct, Runtime, Settings
from trellis.contracts import RunOutcome
from trellis.harness import conversation

WINDOW = 1_000_000
#: a question of about 9,000 tokens: two of them are over ``EARLIER_TOKENS``
LONG = "freight lane detail " * 1_800


class Named(ScriptedModel):
    """A model object that says its name, as the SDK's own do (``model``)."""

    def __init__(self, turns: list[Any], name: str) -> None:
        super().__init__(turns)
        self.model = name


@pytest.fixture
def anthropic_route(anthropic_models: Any) -> Settings:
    """A harness whose settings, given in code, send its models to Anthropic's API, which alone
    knows how large ``claude-newer``'s window is (LangChain's table is older)."""
    anthropic_models.records["claude-newer"] = {
        "id": "claude-newer",
        "type": "model",
        "display_name": "claude-newer",
        "created_at": "2026-12-01T00:00:00Z",
        "max_input_tokens": WINDOW,
        "max_tokens": 128_000,
    }
    return Settings(llm_base_url="https://api.anthropic.com/v1", llm_api_key="sk-ant")


@pytest.mark.parametrize("kind", ["name", "object", "run_config", "sandbox"])
async def test_an_openai_agents_window_is_asked_as_a_langchain_agents_is(
    anthropic_route: Settings, anthropic_models: Any, kind: str
) -> None:
    options: dict[str, Any] = {}
    if kind == "object":
        target: Any = Agent(name="a", model=Named([], "claude-newer"))
    elif kind == "run_config":
        target = Agent(name="a", model="another")
        options = {"run_config": RunConfig(model="claude-newer")}
    elif kind == "sandbox":
        target = SandboxAgent(name="a", model="claude-newer")
    else:
        target = Agent(name="a", model="claude-newer")
    async with Harness(config=anthropic_route) as h:
        agent = h.wrap(target, id=f"window-{kind}", framework_options=options)
        assert agent.model_window == WINDOW
        h.wrap(target, id=f"window-{kind}-again", framework_options=options)
    assert len(anthropic_models.asked) <= 1  # one question per route and model


async def test_an_openai_agents_window_unasked_where_it_is_known_or_cannot_be(
    harness: Harness, anthropic_models: Any
) -> None:
    from agents.models import get_default_model

    from trellis.harness.gateways import known_window

    # the SDK's default model, by LangChain's profile; a name nothing knows; an object of no name
    default = harness.wrap(Agent(name="a"), id="default").model_window
    assert default is not None and default == known_window(get_default_model())
    assert harness.wrap(Agent(name="a", model="nobodys"), id="nobody").model_window is None
    assert harness.wrap(Agent(name="a", model=ScriptedModel([])), id="noname").model_window is None
    said = Named([], "nobodys")
    said.context_window = 50_000  # type: ignore[attr-defined]
    assert harness.wrap(Agent(name="a", model=said), id="said").model_window == 50_000
    assert anthropic_models.asked == []


def _dropped(events: list[Any]) -> list[str]:
    return [e.data["message"] for e in events if e.data.get("code") == "earlier_turns"]


async def test_an_openai_chat_past_16_000_tokens_keeps_its_first_turn(
    anthropic_route: Settings,
) -> None:
    """The fault: on a model of 1,000,000 tokens the first turn was gone from the third on, the
    chat at 16,000 (``EARLIER_TOKENS``, the bound of a model whose window is not known)."""
    model = Named(["Noted."] * 3 + ["HARBOUR"], "claude-newer")
    async with Harness(config=anthropic_route) as h:
        agent = h.wrap(Agent(name="a", model=model), id="long", without={"memory"})
        for n in range(4):
            said = "The code word is HARBOUR. " if n == 0 else f"turn {n} "
            asked = agent.stream(said + LONG, user="ada", thread="t")
            events = [e async for e in asked]
            assert events[-1].outcome is RunOutcome.SUCCESS
            assert _dropped(events) == []
    assert "HARBOUR" in json.dumps(model.inputs[-1], default=str)


async def _echo(input: str, agent: Runtime) -> str:
    return f"re: {input[:20]}"


@pytest.mark.parametrize("kind", ["openai_agents", "react", "function"])
async def test_turns_left_out_of_the_replay_are_said_on_the_stream(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The oldest turns that do not fit are left out: the user is told on the stream, once a
    run, how many are kept — and nothing while the whole chat is replayed."""
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 200)
    answers: list[Any] = ["ok"] * 6
    target: Any = {
        "openai_agents": lambda: Agent(name="a", model=ScriptedModel(answers)),
        "react": lambda: ReAct(system_prompt="s", model=ScriptedChat(answers)),
        "function": lambda: _echo,
    }[kind]()
    agent = harness.wrap(target, id=f"drops-{kind}", without={"memory"})
    said = []
    for n in range(4):
        asked = agent.stream(f"turn {n} " + "word " * 70, user="ada", thread="t")
        events = [e async for e in asked]
        assert events[-1].outcome is RunOutcome.SUCCESS
        said.append(_dropped(events))
    assert said[:2] == [[], []]  # nothing before, then the one turn before: whole
    for warned in said[3:]:
        [message] = warned
        assert "left out" in message and "context_window" in message


async def test_a_framework_that_keeps_the_chat_is_told_of_no_turn_left_out(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A run whose framework keeps the conversation itself (a session of the SDK's) is replayed
    nothing by the harness: nothing is left out, and nothing is said to be."""
    from agents import SQLiteSession

    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 200)
    options = {"session": SQLiteSession("team", tmp_path / "s.db")}
    model = ScriptedModel(["ok"] * 4)
    agent = harness.wrap(
        Agent(name="a", model=model), id="keeps", without={"memory"}, framework_options=options
    )
    for n in range(4):
        asked = agent.stream(f"turn {n} " + "word " * 70, user="ada", thread="t")
        assert _dropped([e async for e in asked]) == []
    assert "turn 0" in json.dumps(model.inputs[-1], default=str)


async def test_one_earlier_turn_over_the_budget_is_replayed_and_nothing_is_said_left_out(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The newest turn is replayed whole however large: the chat's only earlier turn, over the
    budget by itself, leaves none out; a second one before it is left out, and said."""
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 50)
    agent = harness.wrap(_echo, id="huge")
    said = []
    for n in range(3):
        asked = agent.stream(f"turn {n} " + "word " * 70, user="ada", thread="t")
        said.append(_dropped([e async for e in asked]))
    assert said[:2] == [[], []]
    [message] = said[2]
    assert "its newest 1 fit" in message


async def test_failed_turns_past_the_budget_are_no_turns_left_out_of_the_replay(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed turn is never replayed: those past the budget are not said to be left out."""

    async def answer(input: str, agent: Runtime) -> str:
        if input.startswith("fail"):
            raise RuntimeError("it failed")
        return "ok"

    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 100)
    agent = harness.wrap(answer, id="failed")
    await agent.run("first", user="ada", thread="t")
    for _ in range(3):
        await agent.run("fail " + "word " * 90, user="ada", thread="t")
    asked = agent.stream("and now?", user="ada", thread="t")
    assert _dropped([e async for e in asked]) == []


async def test_a_run_that_reads_its_earlier_turns_twice_says_once_what_is_left_out(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 50)

    async def reads(input: str, agent: Runtime) -> str:
        await conversation.earlier(agent)
        return "ok"

    agent = harness.wrap(reads, id="twice")
    events: list[Any] = []
    for n in range(3):
        asked = agent.stream(f"turn {n} " + "word " * 70, user="ada", thread="t")
        events = [e async for e in asked]
    assert len(_dropped(events)) == 1
