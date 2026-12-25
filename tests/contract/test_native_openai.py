"""Contract: what the harness adds to an OpenAI Agents SDK agent changes nothing else of the
SDK's own behaviour ([frameworks/capabilities.md](../../docs/frameworks/capabilities.md), "What
the harness adds to each request").

The SDK's own ``Runner`` runs the same agents alone and wrapped (``h.wrap``): a ``shop`` agent
with its own tool that hands off to a ``billing`` agent with its own, each on a scripted model
(:class:`Recording`: its replies by its own call order, so both runs take the same path) that
keeps every argument the SDK gives it. Two teams: one that gives nothing of its own beyond its
agents, and one that gives its own of every option the harness adds to (:func:`team_options`:
a session, a ``run_config`` with its own input filter and its own word on a made-up tool, run
hooks, a turn limit; and a ``handoff()`` with its own input filter, its own model settings).
Alone, the bare team keeps its conversation the SDK's documented way (``to_input_list()``, its
own code: the SDK keeps none of its own without a session); the other team's session keeps
it. Two things are compared over four turns — a turn of the team's tool call, one of words, one
of a handoff and the other agent's tool call, and one more:

* what ``Runner.run`` is given each turn (:func:`runs`): an option, ``RunConfig`` field or
  agent field the harness changes must be on the allow-list below, which mirrors the doc's,
  and everything of the team's is kept;
* every model call: the same settings, handoffs, output schema, tracing and conversation ids;
  the agent's own tools word for word, beside the harness's listed tools; its instructions the
  alone run's with the day after them (and with the team's session, the run's context); and
  the input the alone run's — with the team's session, item for item; without it, the run's
  context said with the question, and the earlier turns as the harness keeps them (their
  words: **decide**).

Two tests mark what is to fix, red until then: a handoff's agent is offered the harness's
tools too; and the user's words stay their own part, the freshness note beside them.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agents import (
    Agent,
    Handoff,
    ModelResponse,
    ModelSettings,
    RunConfig,
    RunHooks,
    Runner,
    SQLiteSession,
    function_tool,
    handoff,
)
from agents.extensions.handoff_filters import remove_all_tools
from agents.models.multi_provider import MultiProvider
from agents.run_config import CallModelData, ModelInputData

from tests.support.arm import declaring
from tests.support.openai_model import ScriptedModel, Turn
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness import snapshots
from trellis.harness.adapters import openai_agents as openai_adapter
from trellis.harness.history import marked

SYSTEM = "You sell tea."
BILLING = "You refund orders."
TEAM_RULE = "Answer in one sentence."
TURNS = ("What is the price of tea?", "Thanks.", "Please refund it.", "And now?")
#: Each model's replies, by its own call order.
SHOP: list[Turn] = [
    ("price", {"item": "tea"}),
    "Tea is 3 EUR.",
    "You are welcome.",
    ("transfer_to_billing", {}),
    "Anything else?",
]
REFUNDS: list[Turn] = [("refund", {"item": "tea"}), "Refunded."]
#: The team's own model provider (its models are the agents' own, so it is never asked).
PROVIDER = MultiProvider()

# The allow-list, written out here (not the adapter's own names for it, which a change to the
# adapter changes too): what the doc lists, each with its reason.
#: ``Runner.run`` options the harness gives where the team gives none: its ``RunHooks`` (around
#: the team's: governance, the journal), its ``RunConfig`` (below) and its ``error_handlers``
#: (**decide**: a ``max_turns`` handler that asks the model once more, offered no tool, where the
#: team gives none of its own; the team's handlers each kept as they are).
ADDED_OPTIONS = {"hooks", "run_config", "error_handlers"}
#: Options the harness changes: those two, and the team's session as each conversation's own
#: (its class, its storage, a ``session_id`` of the conversation's).
CHANGED_OPTIONS = {*ADDED_OPTIONS, "session"}
#: ``RunConfig`` fields the harness sets: its input filter after the team's (the day, the run's
#: context), a made-up tool's call answered as an error the model reads where the team says
#: nothing of it (**decide**: the SDK's own default ends the run), its error formatter around
#: the team's (such a call on the run's record, in the team's words), and its model settings
#: asking a streamed reply for its usage where neither the run nor an agent says (H16).
CHANGED_CONFIG = {
    "call_model_input_filter",
    "tool_not_found_behavior",
    "tool_error_formatter",
    "model_settings",
}
#: The model setting the harness adds to every model call where the team says nothing of it.
USAGE = "include_usage"
TOLD_UNKNOWN_TOOLS = "return_error_to_model"
#: Agent fields the harness changes on its copy of each agent: the tools (the agent's own,
#: governed, and the harness's after them), its MCP servers (governed), its handoffs (to the
#: copies of their agents).
CHANGED_AGENT = {"tools", "mcp_servers", "handoffs"}
#: The harness's tools offered with the first agent's own (the SDK has no scheduling of its own).
#: A deployment's default sandbox adds its ``shell`` where the agent has none (the doc's list);
#: the tests' deployment gives none (``tests.conftest.no_code_sandbox_here``).
HARNESS_TOOLS = {
    "schedule_task",
    "list_schedules",
    "update_schedule",
    "cancel_schedule",
    "list_runs",
}
#: The day the harness says after the instructions (the SDK says none), and the hour where the
#: run is offered ``schedule_task`` (whose own definition says no time).
DAY = re.compile(
    r"It is now \w{3} \d{4}-\d{2}-\d{2}(, \d{2}:00-\d{2}:59)? \(UTC; the user's zone is not known\)\."
)


@function_tool
def price(item: str) -> str:
    """The price of an item."""
    return f"{item}: 3 EUR"


@function_tool
def refund(item: str) -> str:
    """Refund an item."""
    return f"{item} refunded"


class Recording(ScriptedModel):
    """A scripted model keeping every argument of each call the SDK makes, with the turn it was
    made in (``clock``: the test's)."""

    def __init__(self, name: str, turns: list[Turn], clock: list[int]) -> None:
        super().__init__(list(turns), ids=f"{name}_")
        self.name, self.clock = name, clock
        self.calls: list[dict[str, Any]] = []

    async def get_response(
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any = None,
        tools: Any = (),
        *args: Any,
        **kwargs: Any,
    ) -> ModelResponse:
        self.calls.append({
            "turn": self.clock[0],
            "system": system_instructions,
            "input": plainly(input),
            "settings": plainly(model_settings),
            "tools": {t.name: described(t) for t in tools},
            "handoffs": [
                {
                    "name": h.tool_name,
                    "description": h.tool_description,
                    "params": h.input_json_schema,
                    "strict": h.strict_json_schema,
                }
                for h in kwargs.get("handoffs") or ()
            ],
            "output_schema": repr(kwargs.get("output_schema")),
            "tracing": str(kwargs.get("tracing")),
            **{k: kwargs.get(k) for k in ("previous_response_id", "conversation_id", "prompt")},
            # what the SDK passes beyond these (a release may add an argument): kept, so a
            # difference between alone and wrapped shows
            "unnamed": {k: kept(v) for k, v in kwargs.items() if k not in NAMED},
            "positional": [kept(a) for a in args],
        })  # fmt: skip
        return await super().get_response(
            system_instructions, input, model_settings, tools, *args, **kwargs
        )


#: The keyword arguments of ``Model.get_response`` a call records by name.
NAMED = frozenset({
    "handoffs", "output_schema", "tracing", "previous_response_id", "conversation_id", "prompt",
})  # fmt: skip


def kept(value: Any) -> Any:
    """``value`` as JSON-able data, or its type's name when it has no plain form."""
    plain = plainly(value)
    try:
        json.dumps(plain)
    except (TypeError, ValueError):
        return type(value).__name__
    return plain


def offered(handoff: Any) -> str:
    """The tool name a handoff is offered to the model under."""
    return Handoff.default_tool_name(handoff) if isinstance(handoff, Agent) else handoff.tool_name


def described(tool: Any) -> dict[str, Any]:
    """What a model is told of a tool."""
    return {
        "kind": type(tool).__name__,
        "description": getattr(tool, "description", None),
        "params": getattr(tool, "params_json_schema", None),
        "strict": getattr(tool, "strict_json_schema", None),
    }


def plainly(value: Any) -> Any:
    """``value`` as JSON-able data (the SDK's models dumped as they are sent)."""
    if hasattr(value, "model_dump"):
        return plainly(value.model_dump(exclude_unset=True))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plainly(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: plainly(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plainly(v) for v in value]
    return value


def team(clock: list[int], *, own: bool) -> tuple[Agent[Any], Recording, Recording]:
    """The agents: ``shop``, its tool, handing off to ``billing`` and its tool — with ``own``,
    through ``handoff()`` with an input filter of the SDK's, ``shop`` with its own settings."""
    shop_model, billing_model = Recording("shop", SHOP, clock), Recording("billing", REFUNDS, clock)
    billing = Agent(name="billing", instructions=BILLING, model=billing_model, tools=[refund])
    to_billing = handoff(billing, input_filter=remove_all_tools) if own else billing
    shop = Agent(
        name="shop",
        instructions=SYSTEM,
        model=shop_model,
        tools=[price],
        handoffs=[to_billing],
        model_settings=ModelSettings(temperature=0.2) if own else ModelSettings(),
    )
    return shop, shop_model, billing_model


class TeamHooks(RunHooks[Any]):
    """The team's own run hooks: what they saw."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, ...]] = []

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        self.seen.append(("start", agent.name))

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        self.seen.append(("tool", agent.name, tool.name))

    async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        self.seen.append(("handoff", from_agent.name, to_agent.name))


def ruled(data: CallModelData[Any]) -> ModelInputData:
    """The team's own input filter: its rule after the instructions."""
    given = data.model_data
    return ModelInputData(input=given.input, instructions=f"{given.instructions}\n\n{TEAM_RULE}")


def team_options(tmp: Path, side: str) -> dict[str, Any]:
    """The team's own of every ``Runner.run`` option the harness adds to (a ``run_config`` as a
    dict, as ``Runner.run`` takes it: one that names ``tool_not_found_behavior`` says its own)."""
    return {
        "session": SQLiteSession("team", tmp / f"{side}.db"),
        "run_config": {
            "call_model_input_filter": ruled,
            "tool_not_found_behavior": "raise_error",
            "workflow_name": "shop",
            "model_provider": PROVIDER,
        },
        "hooks": TeamHooks(),
        "max_turns": 7,
        "error_handlers": {"model_refusal": refused},
    }


def refused(data: Any) -> str:
    """The team's own handler of a model's refusal (never reached here)."""
    return "refused"


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What every ``Runner.run`` is given, alone and wrapped: its agent, input and options."""
    seen: list[dict[str, Any]] = []
    made = Runner.run.__func__  # type: ignore[attr-defined]

    @functools.wraps(made)
    async def recorded(cls: Any, starting_agent: Any, input: Any, **options: Any) -> Any:
        seen.append({"agent": starting_agent, "input": input, "options": options})
        return await made(cls, starting_agent, input, **options)

    monkeypatch.setattr(Runner, "run", classmethod(recorded))
    return seen


@pytest.fixture
def contexts(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """The run's context the harness made for each run (``Runtime.pushed_context``)."""
    told: list[str | None] = []
    made = openai_adapter._options

    def recorded(runtime: Any, target: Any, native_input: Any) -> dict[str, Any]:
        told.append(runtime.pushed_context)
        return made(runtime, target, native_input)

    monkeypatch.setattr(openai_adapter, "_options", recorded)
    return told


@pytest.fixture(params=["bare", "team"])
def own(request: pytest.FixtureRequest) -> bool:
    return request.param == "team"


async def alone(shop: Agent[Any], clock: list[int], options: dict[str, Any]) -> None:
    """The agents alone, a ``Runner.run`` a turn: the conversation kept by the team's session,
    else by the SDK's ``to_input_list()``."""
    items: list[Any] = []
    for turn, said in enumerate(TURNS):
        clock[0] = turn
        given = said if "session" in options else [*items, {"role": "user", "content": said}]
        result = await Runner.run(shop, given, **options)
        items = result.to_input_list()


async def wrapped(
    harness: Harness, shop: Agent[Any], clock: list[int], options: dict[str, Any]
) -> list[Any]:
    """The same agents wrapped (their tools said to read only), a run a turn, one
    conversation."""
    governed = declaring(harness, price="read", refund="read")
    agent = governed.wrap(shop, id="shop", framework_options=options or None)
    done = []
    for turn, said in enumerate(TURNS):
        clock[0] = turn
        done.append(await agent.run(said, user="ada", thread="t1"))
    return done


@dataclasses.dataclass
class Both:
    """The two runs of one team: their models' calls and what ``Runner.run`` was given."""

    alone: list[dict[str, Any]]
    wrapped: list[dict[str, Any]]
    runs: list[dict[str, Any]]
    options: tuple[dict[str, Any], dict[str, Any]]
    done: list[Any]


async def both(harness: Harness, tmp: Path, runs: list[dict[str, Any]], *, own: bool) -> Both:
    clock = [0]
    theirs = team_options(tmp, "alone") if own else {}
    shop, *models = team(clock, own=own)
    await alone(shop, clock, theirs)
    mine = team_options(tmp, "wrapped") if own else {}
    shop, *wrapped_models = team(clock, own=own)
    done = await wrapped(harness, shop, clock, mine)
    calls = [[c | {"model": m.name} for m in found for c in m.calls] for found in (models, wrapped_models)]  # fmt: skip
    return Both(calls[0], calls[1], list(runs), (theirs, mine), done)


def text(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) for p in content)
    return str(content)


def question_at(items: list[Any]) -> int:
    """Where a call's input holds the turn's question: its last user message."""
    return max(n for n, i in enumerate(items) if i.get("role") == "user")


def as_words(items: list[Any]) -> list[dict[str, Any]]:
    """Earlier turns as the harness keeps them without a session of the team's: the user's
    words and the agents' answers, each a message; the SDK's own items of a turn (a call, its
    output, a handoff) not (**decide**)."""
    kept = []
    for item in items:
        if item.get("role") == "user":
            kept.append({"role": "user", "content": item["content"]})
        elif item.get("type") == "message" and item.get("role") == "assistant":
            kept.append({"role": "assistant", "content": text(item)})
    return kept


def asked(said: str, context: str | None) -> list[dict[str, Any]]:
    """The question as the harness gives it without a session of the team's: the run's context
    marked off first, its freshness note a part of its own after the user's words (**decide**:
    told before the question, a model answered follow-ups from earlier values five times as
    often)."""
    told, note = snapshots.parted(context or "")
    ahead = [{"type": "input_text", "text": marked(told, memory=False)}] if told else []
    noted = [{"type": "input_text", "text": note}] if note else []
    return [*ahead, {"type": "input_text", "text": said}, *noted]


def pairs(found: Both) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    assert [(c["model"], c["turn"]) for c in found.alone] == [
        (c["model"], c["turn"]) for c in found.wrapped
    ]
    yield from zip(found.alone, found.wrapped, strict=True)


def moved(config: RunConfig, told: RunConfig, named: dict[str, Any]) -> set[str]:
    """The ``RunConfig`` fields ``told`` (the harness's) has other than ``config`` (the team's,
    ``named`` its fields as given): a field whose default is made per ``RunConfig`` (its model
    provider) and the team did not name, by its kind."""
    found = set()
    for field in dataclasses.fields(RunConfig):
        mine, theirs = getattr(told, field.name), getattr(config, field.name)
        if field.default is dataclasses.MISSING and field.name not in named:
            same = type(mine) is type(theirs)
        else:
            same = mine is theirs or mine == theirs
        if not same:
            found.add(field.name)
    return found


async def test_options_change_only_listed(
    harness: Harness, tmp_path: Path, runs: list[dict[str, Any]], own: bool
) -> None:
    """What ``Runner.run`` is given each turn, alone and wrapped: only listed options, fields of
    its ``RunConfig`` and of the agent's copy differ, and the team's own are kept."""
    found = await both(harness, tmp_path, runs, own=own)
    assert [d.status for d in found.done] == [RunStatus.SUCCESS] * len(TURNS)
    assert len(found.runs) == 2 * len(TURNS)
    theirs, mine = found.options
    sessions = []
    for kept, given in zip(found.runs[: len(TURNS)], found.runs[len(TURNS) :], strict=True):
        before, after = kept["options"], given["options"]
        assert set(after) - set(before) <= ADDED_OPTIONS
        for name in set(before) - CHANGED_OPTIONS:
            assert after[name] == before[name], name
        assert after["hooks"] is not before.get("hooks")  # the harness's, around the team's
        handlers = before.get("error_handlers", {})  # the team's, each kept as it is
        assert all(after["error_handlers"][k] is h for k, h in handlers.items())
        assert "max_turns" in after["error_handlers"]  # the team's own, or the harness's
        named = before.get("run_config", {})
        config, told = RunConfig(**named), after["run_config"]
        assert moved(config, told, named) <= CHANGED_CONFIG
        assert told.tool_not_found_behavior == ("raise_error" if own else TOLD_UNKNOWN_TOOLS)
        assert told.model_provider is PROVIDER or not own
        if own:
            session = after["session"]
            assert type(session) is SQLiteSession and session.db_path == mine["session"].db_path
            assert session.session_id != mine["session"].session_id
            sessions.append(session.session_id)
        copy, agent = given["agent"], kept["agent"]
        for field in dataclasses.fields(Agent):
            if field.name in CHANGED_AGENT:
                continue
            if field.name == "model":
                assert type(copy.model) is type(agent.model)
            else:
                assert getattr(copy, field.name) == getattr(agent, field.name), field.name
        own_tools = [t.name for t in agent.tools]
        assert [t.name for t in copy.tools][: len(own_tools)] == own_tools
        assert [described(t) for t in copy.tools][: len(own_tools)] == [
            described(t) for t in agent.tools
        ]
        # each offered under the tool name the SDK gives it (an ``Agent`` is held on the copy
        # as the SDK makes it each turn, ``handoff(agent)``: decided as a call is)
        assert [offered(h) for h in copy.handoffs] == [offered(h) for h in agent.handoffs]
        for theirs_handoff, copied in zip(agent.handoffs, copy.handoffs, strict=True):
            if not isinstance(theirs_handoff, Agent):  # a ``handoff()``: kept with its filter
                assert copied.input_filter is theirs_handoff.input_filter
                assert copied.tool_description == theirs_handoff.tool_description
    assert len(set(sessions)) <= 1  # one conversation, one session
    if own:
        assert theirs["hooks"].seen and mine["hooks"].seen == theirs["hooks"].seen


async def test_requests_are_the_sdks_own_with_listed_additions(
    harness: Harness,
    tmp_path: Path,
    runs: list[dict[str, Any]],
    contexts: list[str | None],
    own: bool,
) -> None:
    """Every model call alone and wrapped: the same but for the listed additions."""
    found = await both(harness, tmp_path, runs, own=own)
    assert [d.status for d in found.done] == [RunStatus.SUCCESS] * len(TURNS)
    assert len(contexts) == len(TURNS)
    for kept, given in pairs(found):
        context = contexts[given["turn"]]
        for key in set(kept) - {"system", "input", "tools", "settings"}:
            assert given[key] == kept[key], key
        assert kept["settings"][USAGE] is None and given["settings"][USAGE] is True
        assert {**given["settings"], USAGE: None} == kept["settings"]
        added = set(given["tools"]) - set(kept["tools"])
        assert added <= HARNESS_TOOLS
        if kept["model"] == "shop":
            assert added == HARNESS_TOOLS
        assert {n: given["tools"][n] for n in kept["tools"]} == kept["tools"]
        assert given["system"].startswith(f"{kept['system']}\n\n")
        rest = given["system"].removeprefix(f"{kept['system']}\n\n")
        if "schedule_task" in given["tools"]:  # what it is told of schedules, before the day
            facts, _, rest = rest.partition("\n\n")
            assert facts.startswith("About schedules: "), facts
        day, _, note = rest.partition("\n\n")
        said = DAY.fullmatch(day)
        assert said is not None and bool(said.group(1)) == ("schedule_task" in given["tools"])
        assert note == (context if own else "")
        if own:
            assert given["input"] == kept["input"]
            continue
        theirs, mine = kept["input"], given["input"]
        at, here = question_at(theirs), question_at(mine)
        assert mine[here + 1 :] == theirs[at + 1 :]  # the turn's own items
        assert mine[here]["content"] == asked(TURNS[given["turn"]], context)
        assert mine[:here] == as_words(theirs[:at])


async def test_nothing_of_the_harness_is_stored(
    harness: Harness, tmp_path: Path, runs: list[dict[str, Any]]
) -> None:
    """The team's session keeps the conversation as it keeps it alone: the day and the run's
    context are said per model call, never stored."""
    found = await both(harness, tmp_path, runs, own=True)
    theirs, mine = found.options
    kept = await theirs["session"].get_items()
    stored = await found.runs[-1]["options"]["session"].get_items()
    assert kept and plainly(stored) == plainly(kept)
    assert await mine["session"].get_items() == []  # the team's own, as it gave it


async def test_a_handoffs_agent_is_offered_the_harness_tools(
    harness: Harness, tmp_path: Path, runs: list[dict[str, Any]]
) -> None:
    found = await both(harness, tmp_path, runs, own=False)
    offered = [set(c["tools"]) for c in found.wrapped if c["model"] == "billing"]
    assert offered and all(tools >= HARNESS_TOOLS for tools in offered)


async def test_the_users_words_are_their_own_part(
    harness: Harness, tmp_path: Path, runs: list[dict[str, Any]]
) -> None:
    found = await both(harness, tmp_path, runs, own=False)
    for call in found.wrapped:
        question = call["input"][question_at(call["input"])]
        assert {"type": "input_text", "text": TURNS[call["turn"]]} in question["content"]


def test_the_allow_list_is_the_docs() -> None:
    """Each listed name is one the doc's OpenAI section says."""
    doc = (Path(__file__).parents[2] / "docs" / "frameworks" / "capabilities.md").read_text()
    section = doc[doc.index("**OpenAI Agents**") : doc.index("**LangChain, Deep Agents")]
    for name in (*CHANGED_OPTIONS, *CHANGED_CONFIG, TOLD_UNKNOWN_TOOLS):
        assert f"`{name}`" in section or f"`RunConfig.{name}`" in section, name
