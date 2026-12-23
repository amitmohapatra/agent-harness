"""Memory in the pipeline, against the in-process memory service: who the key says the
deployment is, push (the context as a system message, the tool hints naming the tools that fit),
pull (the service's agent tools), the background records, the run's outcome, the sampled
grounding check and people's feedback."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from datetime import UTC, datetime
from typing import Any, cast

import httpx
import pytest
import respx
from agents import Agent as OpenAIAgent
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from tests.support.arm import arm, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.memory import MEMORY_TOOLS, FakeMemoryService
from tests.support.memory import pushed as with_note
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from tests.support.today import kept_dated
from tests.unit.test_toolbox import Def
from tests.unit.test_toolbox import Gateway as StubGateway
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.contracts import ConfigurationError, RunEventType, RunStatus
from trellis.harness import budget, chats, snapshots, telemetry
from trellis.harness.agent import (
    ABSTAIN_NOTES,
    ANSWERING,
    BACKGROUND,
    EARLIER_VALUES,
    FITTING,
    HINT_FLOOR,
    HOW_TO_ASK,
    PARTIAL,
    PARTIAL_SEARCH,
    REMEMBERED,
    SCRIPTED,
    WHEN_TO_ASK,
)
from trellis.harness.clients.bifrost import CODE_MODE_TOOLS, Gateway
from trellis.harness.clients.memory import recorded_output
from trellis.harness.conversation import answer_id, question_id
from trellis.harness.governance import catalog
from trellis.harness.governance.decision import CHOICES, SAID
from trellis.harness.history import ASKED_WITH
from trellis.harness.identity import Identity, conversation_key
from trellis.harness.own_runs import LIST_RUNS
from trellis.harness.schedules import SCHEDULE_TOOLS
from trellis.memory.models import ToolHints


@tool(side_effects="read")
def stock(sku: str) -> int:
    """Units in stock."""
    return 7


def many(n: int) -> list[Any]:
    """``n`` read tools: a toolbox large enough for tool hints."""

    def make(i: int) -> Any:
        def lookup(key: str) -> str:
            return f"t{i}:{key}"

        return tool(lookup, name=f"t{i}", side_effects="read", description=f"Tool {i}.")

    return [make(i) for i in range(n)]


def graph_tools(n: int) -> list[Any]:
    """``n`` LangChain tools of a graph's own (the framework's)."""
    from langchain_core.tools import StructuredTool

    def make(i: int) -> Any:
        def lookup(key: str) -> str:
            return f"t{i}:{key}"

        return StructuredTool.from_function(
            lookup, name=f"t{i}", description=f"Tool {i}.", metadata={"side_effects": "read"}
        )

    return [make(i) for i in range(n)]


def harness_with(service: FakeMemoryService, **settings: Any) -> Harness:
    return Harness(config=Settings(**settings), memory=service.client())


# --------------------------------------------------------------------------- who we are
async def test_the_tenant_is_the_keys_own(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    async def fn(input: str, agent: Runtime) -> str:
        return agent.tenant

    result = await memory_harness.wrap(fn, id="t").run("x", user="u")
    assert result.answer == "acme"
    assert len(memory_service.named("key")) == 1  # asked once
    await memory_harness.wrap(fn, id="t2").run("y", user="u")
    assert len(memory_service.named("key")) == 1
    with pytest.raises(ConfigurationError, match="speaks for 'acme'"):
        await memory_harness.wrap(fn, id="t3").run("x", user="u", tenant="globex")


async def test_a_platform_key_names_the_tenant_per_call(memory_service: FakeMemoryService) -> None:
    memory_service.tenant = None

    async def fn(input: str, agent: Runtime) -> str:
        return agent.tenant

    async with harness_with(memory_service) as h:
        agent = h.wrap(fn, id="p")
        with pytest.raises(ConfigurationError, match="platform key"):
            await agent.run("x", user="u")
        assert (await agent.run("x", user="u", tenant="globex")).answer == "globex"


def test_agent_runs_needs_the_memory_services_keys() -> None:
    with pytest.raises(ConfigurationError, match="MEMORY_URL"):
        Harness(config=Settings(runs_url="http://runs"))


#: What a conversation's first message is told of the user's chats, when they have no other.
FIRST_MESSAGE = "\n".join((chats.HEADING, chats.FIRST, chats.NONE_BEFORE))


def model_searches(service: FakeMemoryService) -> list[Any]:
    """The memory tool calls the model made: not the harness's own read of the user's newest
    messages for a conversation's first message (``chats``: by time)."""
    return service.agent_tool_calls()


# --------------------------------------------------------------------------- push
def pushed(request: dict[str, Any]) -> str:
    """The memory context as a request sends it: the first part of the question."""
    return request["messages"][1]["content"][0]["text"]


async def test_push_sends_the_context_with_the_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    model = ScriptedChat(["7 units"])
    agent = memory_harness.wrap(
        ReAct(system_prompt="You answer stock questions.", model=model), id="s"
    )
    result = await agent.run("how many a?", user="u1", thread="t1")
    assert result.answer == "7 units"
    instructions, question = model.requests[0]["messages"][:2]
    assert instructions == {"role": "system", "content": kept_dated("You answer stock questions.")}
    # after the history a prompt cache keeps: the question's first part (audit K1)
    assert question == {
        "role": "user",
        "content": [
            {
                "type": "text",
                # the conversation's first message, told so (``chats``)
                "text": ASKED_WITH.format(
                    context="\n\n".join((with_note(memory_service.context_text), FIRST_MESSAGE))
                ),
            },
            {"type": "text", "text": "how many a?"},
        ],
    }
    [call] = memory_service.named("context")
    assert call.scope["user_id"] == "u1"
    assert call.scope["thread_id"] == conversation_key("acme", "u1", "t1")  # u1's own "t1"
    assert call.body["query"] == "how many a?" and call.body["token_budget"] == 8000
    assert call.body["window"] is True  # ReAct keeps no conversation of its own
    assert "tools" not in call.body  # no tools of its own: nothing learned to offer
    assert memory_service.named("tool_hints") == []


@pytest.mark.parametrize("profile", [False, True])
async def test_the_note_on_remembered_values_comes_only_with_a_profile(
    memory_harness: Harness, memory_service: FakeMemoryService, profile: bool
) -> None:
    """When to ask comes with every memory context; how to use remembered rules, preferences
    and values (say them with their date, ask before a costly fill) only with the profile that
    holds them: no tokens, and no pull to act on an assumption, on a turn with none."""
    rules = "## Profile\n### standing_rules\n- Always send reports as CSV. (said 2026-10-15)"
    memory_service.context_text = rules if profile else "## Memory\n- facts"
    model = ScriptedChat(["done"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="notes")
    result = await agent.run("send the report", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    sent = pushed(model.requests[0])
    # when to ask, with every memory context; how to use ask_user only where it is offered
    assert WHEN_TO_ASK in sent and HOW_TO_ASK not in sent
    assert (REMEMBERED in sent) is profile
    assert with_note(memory_service.context_text) in sent  # the helper the tests share


async def test_values_of_an_earlier_request_are_asked_about_when_memory_entries_hold_them(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """What the user asked for in an earlier chat reaches a new one as a memory entry too, with
    no profile. Told nothing of it, the model wrote with the earlier values and said so only
    after the write ("Create a low-stock alert for SKU-00031 too": 0 of 4 asked, the approval
    shown without a word of what was filled in). The part of the note on values an earlier
    request had comes with memory entries; the rest of it (rules and preferences said with
    their date, a superseded rule) stays with the profile that holds them."""
    memory_service.context_text = (
        "## Memories\n- [m1] 2026-11-02 Monday alex: Set a low-stock alert for SKU-00012 at "
        "20 units in the north region, by email."
    )
    model = ScriptedChat(["done"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="earlier")
    result = await agent.run("Create a low-stock alert for SKU-00031 too.", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    sent = pushed(model.requests[0])
    assert EARLIER_VALUES in sent and EARLIER_VALUES in REMEMBERED
    assert REMEMBERED not in sent
    assert sent.index(WHEN_TO_ASK) < sent.index(EARLIER_VALUES)
    assert with_note(memory_service.context_text) in sent  # the helper the tests share


@pytest.mark.parametrize("memories", [False, True])
async def test_the_note_on_answering_from_memory_comes_only_with_memories(
    memory_harness: Harness, memory_service: FakeMemoryService, memories: bool
) -> None:
    """How to answer from memory entries (read them all, answer from what they say, a
    labelled inference before "I don't know", whose it is when it is someone else's) comes
    with a context that holds memories, before the note on asking: a context with only a
    profile or a tool's results has no entries to read, and gets no tokens for them."""
    held = "## Memories\n- [m1] 2026-10-15 Thursday ana: I moved to Lisbon in May."
    memory_service.context_text = held if memories else "## Profile\n### about\n- Ana"
    model = ScriptedChat(["done"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="answering")
    result = await agent.run("where does Ana live?", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    sent = pushed(model.requests[0])
    assert (ANSWERING in sent) is memories
    if memories:
        assert sent.index(held) < sent.index(ANSWERING) < sent.index(WHEN_TO_ASK)
    assert with_note(memory_service.context_text) in sent  # the helper the tests share


@pytest.mark.parametrize(
    ("context", "background"),
    [
        ("## Memories\n- [m1] 2026-10-15 Thursday ana: I moved to Lisbon in May.", True),
        ("## Profile\n### about\n- Ana", True),
        ("## Tools\n- lookup: next step", False),
    ],
)
async def test_memory_is_said_to_be_background_to_check_before_use(
    memory_harness: Harness, memory_service: FakeMemoryService, context: str, background: bool
) -> None:
    """What memory holds was true when it was said: the model is told to use only what bears
    on the request and to check with its tools what can have changed since, with any
    context that carries memory (its entries or the profile), before the note on answering
    from it; a context of tool hints alone carries no memory and gets no tokens for it."""
    memory_service.context_text = context
    model = ScriptedChat(["done"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="background")
    result = await agent.run("where does Ana live?", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    sent = pushed(model.requests[0])
    assert (BACKGROUND in sent) is background
    if background:
        assert sent.index(context) < sent.index(BACKGROUND) < sent.index(WHEN_TO_ASK)
    assert with_note(memory_service.context_text) in sent  # the helper the tests share


async def test_a_small_toolbox_gets_its_learned_skills_and_every_tool(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """Below five tools the context still carries what the agent learned for the task; no
    tool hints, so the model is offered every tool."""
    memory_service.learned_skills = "- refund-an-order: t0 -> t1 (worked 100% of 3 runs)"
    model = ScriptedChat(["done"])
    agent = arm(memory_harness.wrap(ReAct(system_prompt="s", model=model), id="refunds"), many(2))
    result = await agent.run("refund order O-1", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    [context] = memory_service.named("context")
    assert context.body["tools"] == {"available": ["t0", "t1"], "k": 8}
    sent = pushed(model.requests[0])
    assert "## Learned skills for this task\n- refund-an-order: t0 -> t1" in sent
    assert "## Tools" not in sent
    offered = [t["function"]["name"] for t in model.requests[0]["tools"]]
    assert {"t0", "t1"} <= set(offered), "no hints: every tool offered"


async def test_a_memory_outage_is_a_warning_not_a_failure(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    memory_service.fail = {"context", "messages"}

    async def fn(input: str, agent: Runtime) -> str:
        return "fine"

    events = [e async for e in memory_harness.wrap(fn, id="o").stream("x", user="u")]
    warnings = [
        e.data for e in events if e.type is RunEventType.CUSTOM and e.data["name"] == "warning"
    ]
    assert warnings[0]["code"] == "memory_unavailable"
    assert events[-1].type is RunEventType.RUN_FINISHED
    await memory_harness.writes.drain()
    assert memory_harness.writes.failed == 1  # the transcript write, reported and counted


@pytest.mark.parametrize(
    ("missing", "told"), [(["tools"], None), (["memories", "tools"], "memories")]
)
async def test_missing_tool_hints_are_not_told_to_the_model_and_are_warned_of(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    missing: list[str],
    told: str | None,
) -> None:
    """Tool hints narrow nothing when they are missing: the run has its whole toolbox, and
    memory_search does not reach them. The model is told only of the memory parts; the
    warning names every part the service named."""
    memory_service.missing_sections = missing
    seen: list[str | None] = []

    async def fn(input: str, agent: Runtime) -> str:
        seen.append(agent.context)
        return "fine"

    agent = memory_harness.wrap(fn, id="hints")
    events = [e async for e in agent.stream("x", user="u")]
    [context] = seen
    assert context is not None
    head = PARTIAL.split("{", 1)[0]
    if told is None:
        assert head not in context
    else:
        lines = [line for line in context.splitlines() if line.startswith(head)]
        assert lines == [PARTIAL.format(sections=told) + PARTIAL_SEARCH]
    warnings = [
        e.data for e in events if e.type is RunEventType.CUSTOM and e.data["name"] == "warning"
    ]
    assert [w["code"] for w in warnings] == ["memory_partial"]
    assert warnings[0]["message"] == f"memory context answered without: {', '.join(missing)}"


async def test_a_context_cut_before_its_ranking_is_never_said_to_hold_nothing(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The service answers a context whose ranking was cut INCOMPLETE, naming memories: the
    run is told what was not read and to fill no gap, never that memory holds nothing."""
    memory_service.missing_sections = ["memories"]
    memory_service.evidence_status = "INCOMPLETE"
    seen: list[str | None] = []

    async def fn(input: str, agent: Runtime) -> str:
        seen.append(agent.context)
        return "fine"

    await memory_harness.wrap(fn, id="cut").run("x", user="u")
    [context] = seen
    assert context is not None
    assert "Memory holds nothing" not in context
    assert PARTIAL.format(sections="memories") in context
    assert ABSTAIN_NOTES["INCOMPLETE"].split("\n", 1)[1] in context


@pytest.mark.parametrize("search", [True, False])
async def test_a_context_answered_at_its_deadline_says_once_what_was_not_read(
    memory_harness: Harness, memory_service: FakeMemoryService, search: bool
) -> None:
    """The service names the parts it answered without (``missing_sections``): the run is
    told so in one line beside the context, with memory_search where the run has it, and a
    warning names them. A context that names none says nothing of it."""
    memory_service.missing_sections = ["memories", "earlier_chats"]
    if not search:
        memory_service.agent_tools = [
            t for t in memory_service.agent_tools if t["name"] != "memory_search"
        ]
    seen: list[str | None] = []

    async def fn(input: str, agent: Runtime) -> str:
        seen.append(agent.context)
        return "fine"

    agent = memory_harness.wrap(fn, id="p")
    events = [e async for e in agent.stream("x", user="u")]
    line = PARTIAL.format(sections="memories, earlier_chats") + (PARTIAL_SEARCH if search else ".")
    [context] = seen
    assert context is not None and context.count(line) == 1
    assert context.index(memory_service.context_text) < context.index(line)
    warnings = [
        e.data for e in events if e.type is RunEventType.CUSTOM and e.data["name"] == "warning"
    ]
    assert [w["code"] for w in warnings] == ["memory_partial"]
    assert "memories, earlier_chats" in warnings[0]["message"]

    memory_service.missing_sections = []
    seen.clear()
    await agent.run("x", user="u")
    assert seen[0] is not None and PARTIAL.split("{", 1)[0] not in seen[0]


# --------------------------------------------------------------------------- tool hints
def fitting(names: str) -> str:
    """The line beside the context naming the hinted tools that fit (``agent.FITTING``)."""
    return FITTING.format(tools=names)


async def test_from_five_tools_the_hints_name_what_fits_and_react_is_offered_every_tool(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The hints are memory's context on top of the run's tools: the ones that fit, best first,
    named beside the context where its ``## Tools`` section does not name them, and every tool
    offered at every call, sorted by name — memory takes none away. ``tool_search`` still
    answers."""
    memory_service.candidates = ["t3", "t1"]
    memory_service.said_tools = ["t3"]  # the service has more to say of t3 alone
    memory_service.candidates_for = {"archive it": ["t5"]}
    model = ScriptedChat([("t3", {"key": "a"}), ("tool_search", {"task": "archive it"}), "done"])
    agent = arm(
        memory_harness.wrap(ReAct(system_prompt="s", model=model), id="n", without={"runs"}),
        many(6),
    )
    result = await agent.run("look up a", user="u")
    assert result.status is RunStatus.SUCCESS, result.error

    [context] = memory_service.named("context")
    assert context.body["tools"] == {"available": [f"t{i}" for i in range(6)], "k": 8}
    said = pushed(model.requests[0])
    assert "## Tools\n- t3" in said and fitting("t1") in said  # t3 is named there already
    everything = sorted([*(f"t{i}" for i in range(6)), *MEMORY_TOOLS])
    for request in model.requests:
        assert [t["function"]["name"] for t in request["tools"]] == everything
    found = model.requests[2]["messages"][-1]  # tool_search's answer: what fits the task
    assert found["role"] == "tool" and "t5" in str(found["content"]), found


async def test_on_a_small_window_tool_search_offers_a_tool_held_back_again(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """With memory on and a window too small for every schema, the instructions name each tool
    held back and say what finds one (``FIT_FOUND``): a ``tool_search`` that finds it offers it
    from the next call on — what the line promises the model."""
    from trellis.harness import middleware as fit

    described = "Looks something up in one of the many systems this company runs. " * 6

    def make(i: int) -> Any:
        def lookup(key: str) -> str:
            return f"t{i}:{key}"

        return tool(lookup, name=f"t{i}", side_effects="read", description=described)

    memory_service.candidates = []  # nothing fits the question: no tool is ranked first
    memory_service.candidates_for = {"archive it": ["t59"]}
    model = ScriptedChat([("tool_search", {"task": "archive it"}), ("t59", {"key": "a"}), "done"])
    target = ReAct(system_prompt="s", model=model, context_window=6000)
    agent = arm(memory_harness.wrap(target, id="n", without={"runs"}), [make(i) for i in range(60)])
    result = await agent.run("look up a", user="u")
    assert result.status is RunStatus.SUCCESS, result.error

    first, after = ({t["function"]["name"] for t in r["tools"]} for r in model.requests[:2])
    assert "t59" not in first and "tool_search" in first  # held back, and what finds it kept
    told = model.requests[0]["messages"][0]["content"]
    line = next(part for part in str(told).split("\n\n") if part.startswith(fit._HELD))
    assert "t59" in line and fit.FIT_FOUND in line
    assert "t59" in after  # found: offered again, and called
    assert result.answer == "done"


async def test_confident_hints_take_no_tool_away_from_a_large_tool_set(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """However many tools and however confident the hints, every tool is offered: a narrowing
    hid the tool a question needed (a needed tool narrowed away in 22-26% of turns, measured)."""
    memory_service.candidates = ["t3", "t1"]
    memory_service.said_tools = []
    model = ScriptedChat(["done"])
    agent = arm(memory_harness.wrap(ReAct(system_prompt="s", model=model), id="n"), many(30))
    result = await agent.run("look up a", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    offered = {t["function"]["name"] for t in model.requests[0]["tools"]}
    assert {f"t{i}" for i in range(30)} <= offered
    assert fitting("t3, t1") in pushed(model.requests[0])


async def test_hints_below_the_floor_name_no_tool(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """B13: hints that match nothing (an index not built yet: confidence about 0) name the
    toolbox's first names. Below ``HINT_FLOOR`` no tool is said to fit; every tool is offered,
    ``tool_search`` among the memory tools."""
    memory_service.candidates = ["t3"]
    memory_service.said_tools = []
    memory_service.top_confidence = 0.1
    model = ScriptedChat(["done"])
    agent = arm(
        memory_harness.wrap(ReAct(system_prompt="s", model=model), id="n", without={"runs"}),
        many(6),
    )
    result = await agent.run("look up a", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    offered = [t["function"]["name"] for t in model.requests[0]["tools"]]
    assert offered == sorted([f"t{i}" for i in range(6)] + list(MEMORY_TOOLS))
    assert "tool_search" in offered
    assert FITTING.split("{", 1)[0] not in pushed(model.requests[0])


@pytest.mark.parametrize(("top", "fits"), [(HINT_FLOOR, True), (HINT_FLOOR - 0.01, False)])
async def test_a_hint_exactly_at_the_floor_fits_and_one_just_below_does_not(
    memory_harness: Harness, memory_service: FakeMemoryService, top: float, fits: bool
) -> None:
    """B13 at ``HINT_FLOOR``: a best hint of exactly 0.5 is said to fit (and drops the abstain
    note: a tool answers); 0.49 is not and the note stays. Every tool is offered either way."""
    memory_service.candidates = ["t3"]
    memory_service.said_tools = []
    memory_service.top_confidence = top
    memory_service.evidence_status = "INSUFFICIENT"
    model = ScriptedChat(["done"])
    agent = arm(
        memory_harness.wrap(ReAct(system_prompt="s", model=model), id="n", without={"runs"}),
        many(6),
    )
    result = await agent.run("look up a", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    offered = [t["function"]["name"] for t in model.requests[0]["tools"]]
    assert offered == sorted([f"t{i}" for i in range(6)] + list(MEMORY_TOOLS))
    said = pushed(model.requests[0])
    assert (fitting("t3") in said) is fits
    assert ("## Memory" in said) is not fits


async def test_a_hint_behind_code_mode_is_asked_about_and_every_tool_stays_offered(
    memory_service: FakeMemoryService,
) -> None:
    """B16/B17: the hints are asked about the tools behind Code Mode too, and one hinted is
    said to fit; the meta-tools that reach it and every other tool stay offered."""
    stub = StubGateway([Def(f"wiki-t{i}", "wiki") for i in range(20)])
    memory_service.candidates = ["wiki-t4", "t3"]
    memory_service.said_tools = []
    model = ScriptedChat(["done"])
    async with Harness(
        config=Settings(), memory=memory_service.client(), gateway=cast("Gateway", stub)
    ) as h:
        agent = arm(h.wrap(ReAct(system_prompt="s", model=model), id="cm"), many(6))
        result = await agent.run("what do the docs say", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    [context] = memory_service.named("context")
    assert "wiki-t4" in context.body["tools"]["available"]
    offered = {t["function"]["name"] for t in model.requests[0]["tools"]}
    assert {s.name for s in CODE_MODE_TOOLS} | {f"t{i}" for i in range(6)} <= offered
    assert fitting("t3") in pushed(model.requests[0])  # wiki-t4 is reached by a script


async def test_a_tool_the_context_names_behind_code_mode_is_said_to_be_reached_by_a_script(
    memory_service: FakeMemoryService,
) -> None:
    """The context may name a tool behind Code Mode as the next step, by the name the model
    cannot call: it is told those the context names, and only those, are called in a script.
    A learned skill names its steps the same way, with the hints off too."""
    stub = StubGateway([Def(f"wiki-t{i}", "wiki") for i in range(20)])
    memory_service.candidates = ["wiki-t4", "t3"]
    memory_service.learned_skills = "- read docs: wiki-t7 -> t2 (worked 100% of 3 runs)"
    model = ScriptedChat(["done", "done", "done"])
    async with Harness(
        config=Settings(), memory=memory_service.client(), gateway=cast("Gateway", stub)
    ) as h:
        agent = arm(h.wrap(ReAct(system_prompt="s", model=model), id="cm"), many(6))
        for without in (set[str](), {"tool_search"}, {"code_mode"}):
            result = await agent.run("what do the docs say", user="u", without=without)
            assert result.status is RunStatus.SUCCESS, result.error
    hinted, unhinted, direct = (pushed(r) for r in model.requests)
    assert "## Tools\n- wiki-t4 " in hinted
    offered = {t["function"]["name"] for t in model.requests[0]["tools"]}
    assert "wiki-t4" not in offered and "execute_tool_code" in offered
    assert SCRIPTED.format(tools="wiki-t4, wiki-t7") in hinted
    assert "## Tools\n" not in unhinted
    assert SCRIPTED.format(tools="wiki-t7") in unhinted
    # without Code Mode each is a tool the model calls by its name
    assert "wiki-t4" in {t["function"]["name"] for t in model.requests[2]["tools"]}
    assert SCRIPTED.split("{", 1)[0] not in direct


async def test_a_create_agent_graph_is_offered_every_tool_with_the_hints(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """A graph's tools are bound when it is built: the harness runs a copy of a
    ``create_agent`` graph whose model calls offer the tools the run offers — every one of
    its tools, its own too, with the hints only said, and the harness's it was not built with
    after them (here the scheduling tools and ``list_runs``: bound without them, run with
    them) — and the graph itself, run outside the harness, still offers every tool it was
    built with."""
    from langchain_core.tools import tool as langchain_tool

    @langchain_tool
    def own(key: str) -> str:
        """The graph's own tool, not the harness's."""
        return key

    own.metadata = {"side_effects": "read"}

    memory_service.candidates = ["t3", "t1"]
    memory_service.said_tools = []
    model = ScriptedChatModel(turns=[("t3", {"key": "a"}), "done", "plain"])
    memory_tools = await native_tools(memory_harness, framework="langgraph", without={"runs"})
    tools = [*graph_tools(6), *memory_tools, own]
    graph = create_agent(model, tools=tools)
    agent = memory_harness.wrap(graph, id="graph-hinted")
    assert (agent.adapter.fixed_tools, agent.adapter.narrows) == (False, "turn")
    result = await agent.run("look up a", user="u")
    assert result.status is RunStatus.SUCCESS, result.error

    everything = sorted([*(f"t{i}" for i in range(6)), "own", *MEMORY_TOOLS])
    runs = sorted([*SCHEDULE_TOOLS, LIST_RUNS])  # the harness's after the graph's own, by name
    for request in model.requests:
        assert sorted(request["tools"][: -len(runs)]) == everything
        assert request["tools"][-len(runs) :] == runs
    [asked] = memory_service.named("context")[:1]
    assert "own" in asked.body["tools"]["available"]  # the graph's own is of the run's set
    await graph.ainvoke({"messages": [{"role": "user", "content": "x"}]})
    assert sorted(model.requests[-1]["tools"]) == everything  # as built


async def test_a_deep_agent_is_offered_every_tool_with_the_hints(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The run's tools, Deep Agents' state tools (its files) and its ``task`` are all offered:
    the hints take none of them away."""
    from deepagents import create_deep_agent

    memory_service.candidates = ["t2"]
    model = ScriptedChatModel(turns=[("t2", {"key": "b"}), "done"])
    tools = [*graph_tools(6), *await native_tools(memory_harness, framework="deepagents")]
    graph = create_deep_agent(model=model, tools=tools)
    result = await memory_harness.wrap(graph, id="deep-hinted").run("look up b", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    for names in (r["tools"] for r in model.requests):
        assert {f"t{i}" for i in range(6)} | {"write_file", "task"} <= set(names), names


def test_only_a_create_agent_model_node_is_narrowed() -> None:
    """A function named as ``create_agent``'s model node but not holding its handler (another
    LangChain release) leaves the graph as it is; a hand-built graph is run as it is."""
    from langgraph.graph import START, MessagesState, StateGraph

    from trellis.harness.adapters.langgraph import MODEL_NODE, LangGraphAdapter
    from trellis.harness.middleware import narrowing

    async def model(state: MessagesState) -> MessagesState:
        return state

    model.__qualname__ = MODEL_NODE
    builder = StateGraph(MessagesState)
    builder.add_node("model", model)
    builder.add_edge(START, "model")
    graph = builder.compile()
    assert narrowing(graph, model) is None
    adapter = LangGraphAdapter(graph)
    assert (adapter.narrowed, adapter.narrows) == (None, "none")


@pytest.mark.parametrize("omit", [True, False], ids=["no-candidates-field", "nothing-fits"])
async def test_without_candidates_every_tool_is_offered(
    memory_harness: Harness, memory_service: FakeMemoryService, omit: bool
) -> None:
    memory_service.omit_candidates = omit
    memory_service.candidates = []
    model = ScriptedChat(["done"])
    await arm(
        memory_harness.wrap(ReAct(system_prompt="s", model=model), id="n", without={"runs"}),
        many(6),
    ).run("x", user="u")
    # all the agent's, memory's (and ReAct's own)
    assert len(model.requests[0]["tools"]) == 6 + len(MEMORY_TOOLS)


async def test_tool_search_answers_among_the_runs_tools_and_offers_them(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    memory_service.candidates = ["t4"]

    async def fn(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("tool_search", task="reorder")

    agent = arm(memory_harness.wrap(fn, id="h"), many(6))
    result = await agent.run("x", user="u")
    # what the model reads: the choice, its confidence, how it has done, the arguments found
    # and missing, the plan — and nothing empty
    assert result.answer == {
        "tools": [
            {
                "name": "t4",
                "confidence": 0.9,
                "next": True,
                "success_rate": 0.8,
                "args": {"sku": "SKU-1"},
                "missing": [{"arg": "qty", "question": "How many?"}],
            }
        ],
        "plan": {
            "id": "proc_1",
            "name": "reorder",
            "steps": ["t4"],
            "success_rate": 0.75,
            "runs": 4,
        },
    }
    assert memory_service.named("tool_hints")[-1].body["available"] == [f"t{i}" for i in range(6)]
    assert memory_service.named("call_agent_tool") == []  # answered by the harness


async def test_tools_hints_inside_a_run(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    async def fn(input: str, agent: Runtime) -> Any:
        return await agent.tools.hints("reorder")

    result = await arm(memory_harness.wrap(fn, id="h"), [stock]).run("reorder a", user="u")
    assert isinstance(result.answer, ToolHints) and result.answer.tools[0].name == "stock"
    # the candidates are the run's own tools, never the memory service's pull tools
    assert memory_service.named("tool_hints")[0].body["available"] == ["stock"]


# --------------------------------------------------------------------------- pull
async def test_pull_adds_the_memory_tools_and_they_call_the_service(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    model = ScriptedChat([("memory_search", {"query": "preferences"}), "email"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="prefs", without={"runs"})
    result = await agent.run("how do I like to be contacted?", user="u1")
    assert result.answer == "email"
    offered = [t["function"]["name"] for t in model.requests[0]["tools"]]
    assert offered == sorted(MEMORY_TOOLS)
    [call] = memory_service.named("call_agent_tool")
    assert call.path["name"] == "memory_search" and call.body["args"] == {"query": "preferences"}
    await memory_harness.writes.drain()
    assert memory_service.named("record_tool") == []  # the service logs its own tools


async def test_an_agent_searches_what_was_said_as_the_service_offers_it(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """``kinds: ["message"]`` reads this conversation and the user's earlier ones (the memory
    service's behaviour, described in its own schema); the harness passes the call through as
    the model made it, in the run's scope, and adds nothing."""
    args = {"query": "order number", "kinds": ["message"]}
    model = ScriptedChat([("memory_search", args), "4471"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="recall")
    result = await agent.run("what was my order number?", user="u1", thread="t-new")
    assert result.answer == "4471"
    [search] = [t for t in model.requests[0]["tools"] if t["function"]["name"] == "memory_search"]
    kinds = search["function"]["parameters"]["properties"]["kinds"]["description"]
    assert "earlier conversations" in kinds
    [call] = model_searches(memory_service)
    assert call.body["args"] == args
    assert call.body["scope"]["user_id"] == "u1"
    assert call.body["scope"]["thread_id"] == conversation_key("acme", "u1", "t-new")


# --------------------------------------------------------------------------- records
async def test_the_transcript_tools_and_the_outcome_are_recorded_once(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshots, "now", lambda: datetime(2026, 10, 30, 9, 0, tzinfo=UTC))
    model = ScriptedChat([("stock", {"sku": "a"}), "7 units"])
    agent = arm(memory_harness.wrap(ReAct(system_prompt="s", model=model), id="stock"), [stock])
    result = await agent.run("how many a?", user="u1")
    await memory_harness.writes.drain()
    [batch] = memory_service.named("messages")
    # the question, the call with its result, the answer: as a checkpoint would replay them,
    # each under its harness id (the same on every attempt)
    sent = batch.body["messages"]
    assert [(m["role"], m["content"]) for m in sent] == [
        ("USER", "how many a?"),
        ("ASSISTANT", ""),
        ("TOOL", "7"),
        ("ASSISTANT", "7 units"),
    ]
    assert [m["source_message_id"] for m in sent] == [
        m["custom_metadata"]["message_id"] for m in sent
    ]
    assert sent[0]["source_message_id"] == question_id(result.run_id, result.run_id)
    assert sent[3]["source_message_id"] == answer_id(result.run_id, result.run_id)
    call, answered = batch.body["messages"][1:3]
    # when it was fetched is in its run record, the one place it is kept (``snapshots``)
    facts = answered["custom_metadata"]["run_record"]
    assert facts["fetched"] == "2026-10-30T09:00:00Z" and facts["max_age"] == 0.0
    [made] = call["tool_calls"]
    assert made["name"] == "stock" and made["arguments"] == {"sku": "a"}
    assert answered["tool_call_id"] == made["id"] and answered["kind"] == "INTERNAL"
    [recorded] = memory_service.named("record_tool")
    assert recorded.body["tool"] == "stock" and recorded.body["task"] == "how many a?"
    [outcome] = memory_service.named("feedback")
    assert outcome.body["target_kind"] == "run" and outcome.body["target_id"] == result.run_id
    assert outcome.body["verdict"] == "confirm" and outcome.body["source"] == "system"
    assert outcome.idempotency_key == f"{result.run_id}:outcome"


async def test_a_large_result_is_recorded_within_the_services_limit(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The service refuses a recorded output over 256 KiB (its ``TOOL_OUTPUT_MAX_BYTES``) with
    a 422, and the call's record was lost: a large result's call is recorded with its output
    cut to the limit, so the service still learns from the call."""

    @tool(side_effects="read")
    def sales_rows(region: str) -> list[dict[str, Any]]:
        """Every sales line of a region."""
        return [{"region": region, "line": n, "note": "x" * 80} for n in range(5000)]

    model = ScriptedChat([("sales_rows", {"region": "north"}), "5000 lines"])
    agent = arm(memory_harness.wrap(ReAct(system_prompt="s", model=model), id="rows"), [sales_rows])
    await agent.run("every north line?", user="u1")
    await memory_harness.writes.drain()
    [recorded] = memory_service.named("record_tool")
    output = recorded.body["output"]
    assert len(json.dumps(output).encode()) <= 256 * 1024
    assert isinstance(output, str) and output.startswith('[{"region": "north", "line": 0')
    assert output.endswith("bytes; cut to the service's limit)")


def test_an_output_is_recorded_whole_up_to_the_services_256_kib() -> None:
    exact = "x" * (256 * 1024 - 2)  # its JSON, quotes included: 262,144 bytes
    assert recorded_output(exact) == exact
    over = recorded_output(exact + "x")
    assert isinstance(over, str) and over.endswith("(262145 bytes; cut to the service's limit)")


async def test_a_failed_run_is_rejected_and_a_cancelled_one_says_nothing(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    async def fn(input: str, agent: Runtime) -> str:
        if input == "fail":
            raise RuntimeError("boom")
        return str(await agent.ask("Sure?"))

    agent = memory_harness.wrap(fn, id="t")
    failed = await agent.run("fail", user="u")
    paused = await agent.run("ask", user="u")
    assert paused.interrupt is not None
    await agent.resume(paused.interrupt.interrupt_id, "cancel", reviewer="u")
    await memory_harness.writes.drain()
    [outcome] = memory_service.named("feedback")
    assert outcome.body["target_id"] == failed.run_id and outcome.body["verdict"] == "reject"
    assert outcome.body["comment"] == "boom"


async def test_the_transcript_is_recorded_on_a_pause_and_on_a_failure(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    async def fn(input: str, agent: Runtime) -> str:
        if input == "fail":
            raise RuntimeError("boom")
        return str(await agent.ask("Sure?"))

    agent = memory_harness.wrap(fn, id="t")
    paused = await agent.run("ask", user="u")
    assert paused.interrupt is not None
    await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    failed = await agent.run("fail", user="u")
    assert failed.status is RunStatus.ERROR
    await memory_harness.writes.drain()
    batches = memory_service.named("messages")
    sent = [
        (m["role"], m["content"], m["source_message_id"])
        for b in batches
        for m in b.body["messages"]
    ]
    run = paused.run_id
    assert sent[:3] == [
        ("USER", "ask", question_id(run, run)),  # on the pause
        ("USER", "ask", question_id(run, run)),  # again on the resumed attempt: the service
        ("ASSISTANT", "yes", answer_id(run, run)),  # stores it once (the same source id)
    ]
    assert sent[3][:2] == ("USER", "fail")  # a failed run's question is kept too
    # a run with no thread is its own thread
    assert {b.scope["thread_id"] for b in batches} == {paused.run_id, failed.run_id}


async def test_a_resumed_graph_run_stores_each_message_of_its_transcript_once(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """A checkpointed graph run paused on an approval and resumed sends its whole transcript
    again on the second attempt: the question, and the first attempt's assistant call. Each
    message is stored once: the service de-duplicates by ``source_message_id``, which is the
    message's own stable id (``conversation.identified``), not its attempt (ADR 0005 §3)."""

    @tool(side_effects="irreversible")
    def wipe(disk: str) -> str:
        """Wipe a disk."""
        return "wiped"

    model = ScriptedChatModel(turns=[("wipe", {"disk": "d1"}), "wiped d1"])
    graph = create_agent(
        model,
        tools=await native_tools(memory_harness, wipe, framework="langgraph"),
        checkpointer=InMemorySaver(),
    )
    agent = memory_harness.wrap(graph, id="graph-ops")
    paused = await agent.run("wipe d1", user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused
    await memory_harness.writes.drain()
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="boss")
    assert done.status is RunStatus.SUCCESS, done.error
    await memory_harness.writes.drain()
    stored = memory_service.threads[paused.run_id]
    said = [(m["role"], m["content"], bool(m.get("tool_calls"))) for m in stored]
    assert said.count(("USER", "wipe d1", False)) == 1
    assert sum(1 for role, _, calls in said if role == "ASSISTANT" and calls) == 1, said
    assert [r for r, _, _ in said] == ["USER", "ASSISTANT", "TOOL", "ASSISTANT"], said
    ids = [m["custom_metadata"].get("message_id") for m in stored]
    assert len(ids) == len(set(ids)), ids


async def test_a_graphs_own_interrupt_after_a_draft_keeps_the_resumed_answer(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """A graph that pauses with its own ``interrupt()`` after the model wrote a draft: the
    paused attempt's draft is not the run's answer, so it does not take the answer's id; the
    resumed attempt's final answer is what memory keeps as the run's last message, and the
    draft it sends again is stored once (memory keeps the first message of an id it has
    seen: ``source_message_id``)."""
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.types import interrupt

    model = ScriptedChatModel(turns=["Done. 3"])

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await model.ainvoke(state["messages"])]}

    def confirm(state: MessagesState) -> dict[str, Any]:
        answer = interrupt({"question": "Send the stock report?"})
        said = state["messages"][-1].content
        return {"messages": [AIMessage(content=f"{said} (confirmed: {answer})")]}

    builder = StateGraph(MessagesState)
    builder.add_node("model", think)
    builder.add_node("confirm", confirm)
    builder.add_edge(START, "model")
    builder.add_edge("model", "confirm")
    builder.add_edge("confirm", END)
    agent = memory_harness.wrap(builder.compile(checkpointer=InMemorySaver()), id="reporter")
    paused = await agent.run("Is A-1 low?", user="u", thread="t-report")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    await memory_harness.writes.drain()
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    assert done.status is RunStatus.SUCCESS and done.answer == "Done. 3 (confirmed: yes)"
    await memory_harness.writes.drain()
    conversation = await memory_harness.conversation(user="u", thread="t-report")
    stored = memory_service.threads[conversation]
    said = [(m["role"], m["content"]) for m in stored]
    assert said == [
        ("USER", "Is A-1 low?"),
        ("ASSISTANT", "Done. 3"),
        ("ASSISTANT", "Done. 3 (confirmed: yes)"),
    ], said
    last = stored[-1]["custom_metadata"]["message_id"]
    assert last == answer_id(conversation, done.run_id)


async def test_an_approval_decision_is_feedback_on_the_tool_call(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    @tool(side_effects="irreversible")
    def wipe(disk: str) -> str:
        """Wipe a disk."""
        return "wiped"

    async def fn(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("wipe", disk="d1")

    agent = arm(memory_harness.wrap(fn, id="ops"), [wipe])
    paused = await agent.run("wipe d1", user="u")
    assert paused.interrupt is not None
    await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="boss")
    await memory_harness.writes.drain()
    decided = [f for f in memory_service.named("feedback") if f.body["target_kind"] == "tool_call"]
    [feedback] = decided
    assert feedback.body["reviewer"] == "boss" and feedback.body["verdict"] == "reject"
    # what approval patterns are learned from: the tool and the arguments it was asked about
    assert feedback.body["metadata"]["tool"] == "wipe"
    assert feedback.body["metadata"]["args"] == {"disk": "d1"}


ENDPOINT = "http://llm.test/v1"


async def ok(input: str, agent: Runtime) -> str:
    return "ok"


async def test_each_agent_tells_the_memory_service_its_model_endpoint_once(
    memory_service: FakeMemoryService,
) -> None:
    """The route's whole endpoint, its key in plain, once per process and agent; the agent's
    model and its profile when its builder names one (``ReAct``)."""
    settings = {"llm_base_url": ENDPOINT, "llm_api_key": "sk-agent"}
    async with harness_with(memory_service, **settings) as h:
        agent = h.wrap(ok, id="keyed")
        await agent.run("a", user="u")
        await agent.run("b", user="u")
        named = h.wrap(ReAct(system_prompt="s", model="openai/o3"), id="named")
        assert named.model == "openai/o3" and agent.model is None
        assert h.memory is not None
        whose = Identity(tenant="acme", user="u", agent_id="named", run_id="r1")
        await h._registered(h.memory, whose, named.model)
        await h.writes.drain()
    first, second = memory_service.named("model_key")
    assert first.body["endpoint"] == {
        "base_url": ENDPOINT,
        "gateway": "openai-compatible",
        "auth": "bearer",
        "model": None,
        "api_key": "sk-agent",
        "profile": {
            "reasoning_output": False,
            "temperature": True,
            "max_output_tokens": None,
            "tool_calling": True,
        },
    }
    assert first.idempotency_key is not None and first.idempotency_key.startswith(
        "model-key:keyed:"
    )
    assert first.scope["agent_id"] == "keyed" and "user_id" not in first.scope
    assert second.body["endpoint"]["model"] == "openai/o3"  # as the route names it
    profile = second.body["endpoint"]["profile"]
    assert profile["reasoning_output"] is True and profile["temperature"] is False


@pytest.mark.parametrize(
    ("settings", "told"),
    [
        ({"llm_base_url": ENDPOINT, "llm_auth": "google"}, {"auth": "google", "api_key": None}),
        (
            {"llm_base_url": ENDPOINT, "llm_gateway": "bifrost", "llm_api_key": "vk"},
            {"gateway": "bifrost", "api_key": "vk"},
        ),
        ({}, None),  # the providers' own SDKs: their keys are theirs, nothing is told
    ],
    ids=["login", "bifrost", "provider sdk"],
)
async def test_a_login_sends_no_secret_and_the_provider_sdks_nothing(
    memory_service: FakeMemoryService, settings: dict[str, Any], told: dict[str, Any] | None
) -> None:
    async with harness_with(memory_service, **settings) as h:
        await h.wrap(ok, id="a").run("x", user="u")
        await h.writes.drain()
    sent = [call.body["endpoint"] for call in memory_service.named("model_key")]
    assert sent == ([] if told is None else [sent[0] | told])


async def test_a_service_that_takes_no_endpoints_is_told_once(
    memory_service: FakeMemoryService, caplog: pytest.LogCaptureFixture
) -> None:
    """Credential encryption off in the memory service: the registration is logged once per
    process and never asked again, and no failed write is reported for it."""
    memory_service.model_keys = False
    async with harness_with(memory_service, llm_base_url=ENDPOINT, llm_api_key="sk") as h:
        with caplog.at_level("INFO", logger="trellis.harness"):
            await h.wrap(ok, id="a").run("x", user="u")
            await h.wrap(ok, id="b").run("x", user="u")  # both asked before either answer
            await h.writes.drain()
            await h.wrap(ok, id="c").run("x", user="u")  # after the answer: not asked
            await h.writes.drain()
        assert h.writes.failed == 0
    assert caplog.text.count("takes no model endpoints") == 1
    assert memory_service.named("model_key") == []  # refused each time it was asked: once


async def test_an_endpoint_the_service_refuses_is_said_once(
    memory_service: FakeMemoryService, caplog: pytest.LogCaptureFixture
) -> None:
    """One it cannot reach (a ``localhost`` only this machine reaches): a warning once, not a
    failed write, and not asked again; the service's own settings serve."""
    memory_service.failures["model_key"] = 422
    async with harness_with(memory_service, llm_base_url="http://localhost:11434/v1") as h:
        with caplog.at_level("WARNING", logger="trellis.harness"):
            await h.wrap(ok, id="a").run("x", user="u")
            await h.writes.drain()
            await h.wrap(ok, id="b").run("x", user="u")
            await h.writes.drain()
        assert h.writes.failed == 0
    assert caplog.text.count("refused http://localhost:11434/v1") == 1
    assert "(the fake memory service)" in caplog.text  # the service's reason, as it said it


async def called(input: str, agent: Runtime) -> str:
    """An agent whose framework calls its model itself: the harness learns the model's name
    from the reply it accounts."""
    budget.account(agent, model="claude-test-1", input_tokens=3, output_tokens=1)
    return "ok"


async def test_an_agent_whose_runs_name_its_model_tells_the_endpoint_again_with_it(
    memory_service: FakeMemoryService,
) -> None:
    """Only ``ReAct`` says its model as it is built; a graph of the team's own, the OpenAI
    Agents SDK, Claude Code and Kimi call theirs themselves, and their endpoint was told with
    no model — which an endpoint that lists no models (Anthropic's) is refused for, so the
    memory service did its own model work for ``ReAct`` agents alone. The model a run's first
    reply is accounted with is the agent's: the endpoint is told again, with it, once, as
    that run ends (before its turn is written)."""
    async with harness_with(memory_service, llm_base_url=ENDPOINT, llm_api_key="sk") as h:
        agent = h.wrap(called, id="own")
        await agent.run("a", user="u")
        await h.writes.drain()
        assert len(memory_service.named("model_key")) == 2
        for said in ("b", "c"):
            await agent.run(said, user="u")
            await h.writes.drain()
        assert agent.model is None and agent.called == "claude-test-1"
    assert [c.body["endpoint"]["model"] for c in memory_service.named("model_key")] == [
        None,
        "claude-test-1",
    ]


@pytest.mark.parametrize("down", [False, True])
async def test_the_service_has_the_agents_model_before_the_turn_it_reads_with_it(
    memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch, down: bool
) -> None:
    """A model known only once it replied is told before the run's turn is written, however long
    the service takes: it reads a message as it is stored, and one read with no model named is
    put off a minute. A service that cannot take it now is told by the queue, and the turn is
    written all the same."""
    from trellis.harness import agent as agent_module

    monkeypatch.setattr(agent_module, "TURN_WRITE_SECONDS", 0.5)
    async with harness_with(memory_service, llm_base_url=ENDPOINT, llm_api_key="sk") as h:
        memory_service.slow["model_key"] = 1.0 if down else 0.2
        await h.wrap(called, id="own").run("a", user="u")
        memory_service.slow.clear()
        written = [c.name for c in memory_service.calls if c.name in ("model_key", "messages")]
        assert written == (["messages"] if down else ["model_key", "model_key", "messages"])
        await h.writes.drain()
    told = [c.body["endpoint"]["model"] for c in memory_service.named("model_key")]
    assert "claude-test-1" in told


async def test_an_endpoint_refused_before_its_model_is_known_is_told_again_with_it(
    memory_service: FakeMemoryService, caplog: pytest.LogCaptureFixture
) -> None:
    """Refused with no model named, the endpoint is not given up for the process: the model
    its runs call may be what the service needs to check it. Refused with one, it is."""
    replies = False

    async def later(input: str, agent: Runtime) -> str:
        if replies:
            budget.account(agent, model="claude-test-1", input_tokens=3, output_tokens=1)
        return "ok"

    memory_service.failures["model_key"] = 422
    async with harness_with(memory_service, llm_base_url=ENDPOINT, llm_api_key="sk") as h:
        agent = h.wrap(later, id="own")
        with caplog.at_level("WARNING", logger="trellis.harness"):
            await agent.run("a", user="u")  # no reply of its model yet: told with none
            await h.writes.drain()
            assert not h._endpoints_off and memory_service.named("model_key") == []
            del memory_service.failures["model_key"]
            replies = True
            await agent.run("b", user="u")
            await h.writes.drain()
            assert [c.body["endpoint"]["model"] for c in memory_service.named("model_key")] == [
                "claude-test-1"
            ]
            memory_service.failures["model_key"] = 422
            other = h.wrap(called, id="own2")
            await other.run("c", user="u")  # refused with none, then with its model: given up
            await h.writes.drain()
            assert h._endpoints_off
    assert caplog.text.count("refused") == 1


async def test_a_registration_that_fails_otherwise_is_a_failed_write(
    memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.harness import writes as writes_module

    monkeypatch.setattr(writes_module, "WRITE_BACKOFF_SECONDS", 0.0)
    memory_service.fail.add("model_key")
    async with harness_with(memory_service, llm_base_url=ENDPOINT) as h:
        await h.wrap(ok, id="a").run("x", user="u")
        await h.writes.drain()
        assert h.writes.failed == 1 and not h._endpoints_off


def test_a_memory_service_needs_the_api_key() -> None:
    with pytest.raises(ConfigurationError, match="need TRELLIS_API_KEY"):
        Harness(config=Settings(memory_url="http://m"))
    with pytest.raises(ConfigurationError, match="need TRELLIS_API_KEY"):
        Harness(config=Settings(memory_url="http://m", runs_url="http://r"))


@pytest.mark.parametrize(("window", "budget"), [(128_000, 8000), (16_000, 4000)])
async def test_the_context_budget_is_the_whole_one_unless_the_window_is_small(
    memory_service: FakeMemoryService, window: int, budget: int
) -> None:
    """Memory is asked for the budget its accuracy is measured at (8,000 tokens; it packs
    what bears on the question, so most contexts are far smaller). At 5% of the window a
    128,000-token model got 6,400 and one whose window was not known 2,000, where a profile
    of ordinary size no longer fits beside the memories. Only a window too small to hold it
    gets less: a quarter of itself."""

    class Model:
        context_window = window

    async def fn(input: str, agent: Runtime) -> str:
        return "ok"

    fn.model = Model()  # type: ignore[attr-defined]
    async with harness_with(memory_service) as h:
        await h.wrap(fn, id="windowed").run("q", user="u")
    [asked] = memory_service.named("context")
    assert asked.body["token_budget"] == budget


# --------------------------------------------------------------------------- the catalog
async def test_the_catalog_decides_tiers_and_approvals(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    @tool(side_effects="write")
    def pay(amount: int) -> str:
        """Pay an invoice."""
        return f"paid {amount}"

    memory_service.catalog = {"pay": {"side_effects": "write", "approve_when": "amount > 100"}}

    async def fn(input: int, agent: Runtime) -> Any:
        return await agent.tools.call("pay", amount=input)

    agent = arm(memory_harness.wrap(fn, id="payer"), [pay])
    assert (await agent.run(50, user="u")).answer == "paid 50"
    paused = await agent.run(500, user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.question == f"Approve pay? amount > 100. {SAID[CHOICES]}"
    await memory_harness.writes.drain()
    [put] = memory_service.named("put_catalog")
    assert put.scope["tenant_id"] == "acme" and "user_id" not in put.scope
    assert put.body["tools"] == [
        {
            "name": "pay",
            "description": "Pay an invoice.",
            "input_schema": put.body["tools"][0]["input_schema"],
            "source": "local",
            "server": None,
            "side_effects": "write",
        }
    ]


# --------------------------------------------------------------------------- grounding
@pytest.mark.usefixtures("langfuse_env")
@respx.mock
async def test_a_sampled_run_is_verified_and_scored_on_its_trace(
    memory_service: FakeMemoryService,
    sampled: Any,
) -> None:
    scores = respx.post("https://lf.test/api/public/scores").mock(
        return_value=httpx.Response(200, json={"id": "x"})
    )
    sampled(1.0)
    async with harness_with(memory_service) as h:

        async def fn(input: str, agent: Runtime) -> str:
            return "you prefer email"

        result = await h.wrap(fn, id="judged").run("contact?", user="u")
        await h.writes.drain()
    [verified] = memory_service.named("verify")
    [context] = memory_service.named("context")
    assert verified.body["answer"] == "you prefer email"
    assert verified.body["bundle_id"].startswith("bnd_")
    [posted] = [c for c in scores.calls if b"grounding" in c.request.content]
    body = json.loads(posted.request.content)
    assert body == {
        "id": f"{result.run_id}:grounding",
        "traceId": telemetry.trace_hex(result.run_id),
        "name": "grounding",
        "value": 0.8,
        "dataType": "NUMERIC",
    }
    assert context.body["query"] == "contact?"


async def test_a_structured_answer_is_verified_as_its_json(
    memory_service: FakeMemoryService,
    sampled: Any,
) -> None:
    sampled(1.0)
    async with harness_with(memory_service) as h:

        async def fn(input: str, agent: Runtime) -> dict[str, str]:
            return {"contact": "email"}

        await h.wrap(fn, id="judged").run("contact?", user="u")
        await h.writes.drain()
    [verified] = memory_service.named("verify")
    assert verified.body["answer"] == '{"contact": "email"}'


async def test_an_unsampled_run_is_not_verified(
    memory_service: FakeMemoryService, sampled: Any
) -> None:
    async def fn(input: str, agent: Runtime) -> str:
        return "answer"

    sampled(0.0)
    async with harness_with(memory_service) as h:
        await h.wrap(fn, id="n").run("q", user="u")
        await h.writes.drain()
    assert memory_service.named("verify") == []


# --------------------------------------------------------------------------- feedback
@pytest.mark.usefixtures("langfuse_env")
@respx.mock
async def test_feedback_fans_out_to_langfuse_and_the_memory_service(
    memory_service: FakeMemoryService,
) -> None:
    scores = respx.post("https://lf.test/api/public/scores").mock(
        return_value=httpx.Response(200, json={"id": "x"})
    )
    async with harness_with(memory_service) as h:

        async def fn(input: str, agent: Runtime) -> str:
            return "12"

        result = await h.wrap(fn, id="f").run("stock?", user="u")
        await h.writes.drain()
        await h.feedback(result.run_id, "correct", "13")
    bodies = [json.loads(c.request.content) for c in scores.calls]
    [body] = [b for b in bodies if b["name"] == "feedback"]
    assert body["value"] == 0.0 and body["comment"] == "13"
    assert body["traceId"] == telemetry.trace_hex(result.run_id)
    human = [f for f in memory_service.named("feedback") if f.body["source"] == "human"]
    [sent] = human
    assert sent.body["target_kind"] == "run" and sent.body["target_id"] == result.run_id
    assert sent.body["verdict"] == "correct" and sent.body["correction"] == "13"
    assert sent.body["reviewer"] == "u"


async def test_feedback_without_langfuse_is_a_score_span_and_memory_feedback(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    async def fn(input: str, agent: Runtime) -> str:
        return "12"

    result = await memory_harness.wrap(fn, id="f").run("stock?", user="u")
    assert memory_harness.evals.langfuse is None
    await memory_harness.writes.drain()  # the run's own outcome is a queued write
    stored = await memory_harness.feedback(result.run_id, "confirm")
    assert [f.body["verdict"] for f in memory_service.named("feedback")][-1] == "confirm"
    # a person's verdict waits for the tenant administrator; the run's own status did not
    assert stored is not None and stored.review is not None
    assert stored.review.state == "pending"
    outcome = next(
        f for f in memory_service.stored_feedback.values() if f.get("source") == "system"
    )
    assert "review" not in outcome
    with pytest.raises(ConfigurationError, match="no run"):
        await memory_harness.feedback("run_missing", "confirm")


async def test_runtime_memory_is_the_sdk_in_the_runs_scope(memory_harness: Harness) -> None:
    async def fn(input: str, agent: Runtime) -> str:
        assert agent.context is not None
        remembered = await agent.memory.call_agent_tool("memory_search", {"query": input})
        return str(remembered)

    result = await memory_harness.wrap(fn, id="direct").run("x", user="u")
    assert result.status is RunStatus.SUCCESS and "the user prefers email" in result.answer


@pytest.mark.parametrize(
    ("status", "note"),
    [
        ("INSUFFICIENT", "Memory holds nothing about this question"),
        ("INCOMPLETE", "Memory covers only part of this question"),
        ("COMPLETE", None),
    ],
)
async def test_the_model_is_told_when_memory_has_nothing_to_go_on(
    memory_harness: Harness, memory_service: FakeMemoryService, status: str, note: str | None
) -> None:
    """Abstention: memory with no evidence for the question must turn into an honest "I don't
    know", not a confident guess; the harness says so to the model with the context — and
    what an honest answer does: it names the detail it does not have and offers to look it up
    or to be told it (a bare "I don't know" leaves the user nowhere)."""
    memory_service.evidence_status = status
    model = ScriptedChat(["I don't know your sister's name."])
    agent = memory_harness.wrap(ReAct(system_prompt="You help.", model=model), id="s")
    events = [e async for e in agent.stream("What is my sister's name?", user="u1")]
    system = pushed(model.requests[0])
    assert system.startswith(ASKED_WITH.split("{context}")[0] + memory_service.context_text)
    if note is None:
        assert "## Memory" not in system
    else:
        assert note in system
        assert "say which detail you do not have" in system
        assert "offer to look it up" in system and "ask the user for it" in system
    [loaded] = [e for e in events if e.type is RunEventType.CONTEXT_LOADED]
    assert loaded.data["evidence_status"] == status


async def test_no_abstain_note_when_a_hinted_tool_answers_the_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """S4: "Memory holds nothing ... do not guess" on a question a hinted tool answers drove a
    weak model into memory_search loops; a confident hint means a tool answers it."""
    memory_service.evidence_status = "INSUFFICIENT"
    memory_service.candidates = ["t3"]
    model = ScriptedChat(["done"])
    agent = arm(memory_harness.wrap(ReAct(system_prompt="s", model=model), id="n"), many(6))
    await agent.run("what is the daily meal allowance", user="u")
    assert "## Memory" not in pushed(model.requests[0])


async def test_nothing_in_memory_sends_the_model_to_the_users_earlier_conversations(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """What the user said or asked in an earlier conversation is not in memory's context for a
    later one ("the cardigan in that same colour, but in cotton", a new chat: bf3-mixed-05),
    and told only to offer to look it up, every adapter asked the user what it had been told.
    With ``memory_search`` offered, the note says to search the earlier conversations first."""
    memory_service.evidence_status = "INSUFFICIENT"
    said = 'search them first (memory_search with kinds ["message"])'
    model = ScriptedChat(["Which cardigan do you mean?"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="e")
    await agent.run("And the cardigan in that same colour, but in cotton?", user="u")
    assert "Memory holds nothing" in pushed(model.requests[0])
    assert said in pushed(model.requests[0])


async def test_the_note_names_no_search_the_run_does_not_offer(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """A memory service that offers no ``memory_search``: the note for nothing in memory says
    nothing of it."""
    memory_service.evidence_status = "INSUFFICIENT"
    memory_service.agent_tools = [
        t for t in memory_service.agent_tools if t["name"] != "memory_search"
    ]
    model = ScriptedChat(["Which cardigan do you mean?"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="f")
    await agent.run("And the cardigan in that same colour, but in cotton?", user="u")
    assert "Memory holds nothing" in pushed(model.requests[0])
    assert "memory_search" not in pushed(model.requests[0])


@pytest.mark.parametrize(
    ("status", "note"),
    [
        ("COMPLETE", "Memory holds more that bears on this request"),
        ("INCOMPLETE", "Memory holds more that bears on this request"),
        ("INSUFFICIENT", "Memory holds nothing about this question"),
    ],
)
async def test_without_recall_memory_is_asked_for_what_stands_and_the_model_searches(
    memory_harness: Harness, memory_service: FakeMemoryService, status: str, note: str
) -> None:
    """``without=["recall"]``: what memory ranks for the request is not attached. Memory is
    asked for the context that stands (``recall: false``) and the model is told there is
    something to search for - or, when memory holds nothing, exactly what it is told then."""
    memory_service.evidence_status = status
    model = ScriptedChat(["Let me look that up."])
    agent = memory_harness.wrap(
        ReAct(system_prompt="You help.", model=model), id="d", without=["recall"]
    )
    await agent.run("Which stores are short of the tote?", user="u1")
    [asked] = memory_service.named("context")
    assert asked.body["recall"] is False
    system = pushed(model.requests[0])
    assert note in system and system.count("## Memory\n") == 1
    if status == "INSUFFICIENT":
        assert "search them first (memory_search" in system
    else:
        assert "memory_search" in system and "Do not guess what a search can tell you" in system


async def test_an_agent_that_searches_on_demand_is_told_how_to_read_what_it_finds(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """What memory is and how to answer from its entries go to an agent that reads them from
    its own searches as to one they are attached for: an on-demand agent was never told to
    go through every entry it found first, or to decline a question that gives one person's
    words to another - its answers gave Melanie's concert to Caroline."""
    memory_service.evidence_status = "COMPLETE"
    model = ScriptedChat(["Let me look that up."])
    agent = memory_harness.wrap(
        ReAct(system_prompt="You help.", model=model), id="od", without=["recall"]
    )
    await agent.run("Which concerts has Caroline been to?", user="u1")
    system = pushed(model.requests[0])
    assert "## Memory is background" in system and "## Answering from memory" in system
    assert "without answering for them" in system


async def test_recall_is_attached_unless_a_run_or_its_agent_says_otherwise(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The default sends no ``recall`` (the context as it always was) and says nothing of a
    search; one run can leave it out for itself."""
    model = ScriptedChat(["Stores 12 and 40.", "Let me look."])
    agent = memory_harness.wrap(ReAct(system_prompt="You help.", model=model), id="r")
    await agent.run("Which stores are short of the tote?", user="u1")
    assert "recall" not in memory_service.named("context")[-1].body
    assert "## Memory" not in pushed(model.requests[0])
    await agent.run("And of the cardigan?", user="u1", without=["recall"])
    assert memory_service.named("context")[-1].body["recall"] is False
    assert "Memory holds more" in pushed(model.requests[-1])


async def test_recall_is_attached_where_the_run_has_no_search_of_its_own(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """Left to the model only where it can search: a memory service that offers no
    ``memory_search`` attaches what it ranks, as always, whatever the agent left out."""
    memory_service.agent_tools = [
        t for t in memory_service.agent_tools if t["name"] != "memory_search"
    ]
    model = ScriptedChat(["Stores 12 and 40."])
    agent = memory_harness.wrap(
        ReAct(system_prompt="You help.", model=model), id="n", without=["recall"]
    )
    await agent.run("Which stores are short of the tote?", user="u1")
    assert "recall" not in memory_service.named("context")[-1].body
    assert "Memory holds more" not in pushed(model.requests[0])


async def test_no_search_note_when_a_hinted_tool_answers_the_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """As for the abstain note: a question a confidently hinted tool answers is not one to
    search memory for."""
    memory_service.candidates = ["t3"]
    model = ScriptedChat(["done"])
    agent = arm(
        memory_harness.wrap(ReAct(system_prompt="s", model=model), id="h", without=["recall"]),
        many(6),
    )
    await agent.run("what is the daily meal allowance", user="u")
    assert memory_service.named("context")[-1].body["recall"] is False
    assert "## Memory" not in pushed(model.requests[0])


async def test_a_document_added_for_a_user_is_uploaded_in_their_scope_and_indexed(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    info = await memory_harness.add_document(
        ("terms.txt", b"Returns are accepted for 30 days.", "text/plain"),
        user="u",
        thread="thr_1",
        title="Return policy",
    )
    assert info.status == "READY"
    [upload] = memory_service.named("add_document")
    assert upload.scope["tenant_id"] == "acme" and upload.scope["user_id"] == "u"
    kept = memory_service.documents[info.document_id]["thread_id"]
    assert kept == conversation_key("acme", "u", "thr_1")  # u's conversation thr_1


async def test_a_document_is_staged_then_ready_or_failed_with_its_error(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``add_document`` waits through STAGED (the parse job queued or running) and returns the
    document as it ended: READY, or FAILED with the parse error for the caller to act on."""
    import asyncio as aio

    real_sleep = aio.sleep

    async def no_wait(seconds: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("trellis.memory.advanced.asyncio.sleep", no_wait)
    memory_service.document_reads_staged = 3
    ready = await memory_harness.add_document(b"returns: 30 days", user="u")
    assert ready.status == "READY" and len(memory_service.named("document")) == 4
    memory_service.document_outcome = "FAILED"
    failed = await memory_harness.add_document(b"\x00garbage", user="u")
    assert failed.status == "FAILED"
    assert getattr(failed, "last_error", None) == "the file could not be parsed"  # an extra
    staged = await memory_harness.add_document(b"later", user="u", wait=None)
    assert staged.status == "STAGED"


def rules_expire(monkeypatch: pytest.MonkeyPatch) -> None:
    """The catalog's rules as read so far are older than their TTL: the next check reads it."""
    monkeypatch.setattr(
        catalog, "_now", lambda: time.monotonic() + catalog.GOVERNANCE_TTL_SECONDS + 1
    )


async def test_an_approval_rule_set_after_a_graph_was_built_governs_its_calls(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compiled graph holds the tools ``h.tools`` built it with; the rule an administrator
    sets afterwards still decides its calls (governance looks each call up by name, as the
    catalog says within its TTL, not as it said when the graph was built)."""
    paid: list[int] = []

    @tool(side_effects="write")
    def pay(amount: int) -> str:
        """Pay an invoice."""
        paid.append(amount)
        return f"paid {amount}"

    model = ScriptedChatModel(turns=[("pay", {"amount": 500}), "paid"])
    graph = create_agent(
        model, tools=await native_tools(memory_harness, pay, framework="langgraph")
    )
    memory_service.catalog = {"pay": {"side_effects": "write", "approve_when": "amount > 100"}}
    rules_expire(monkeypatch)
    agent = memory_harness.wrap(graph, id="graph-payer")
    paused = await agent.run("pay the invoice", user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused
    assert paused.interrupt.question == f"Approve pay? amount > 100. {SAID[CHOICES]}"
    assert paid == []


async def test_a_handoffs_tools_built_by_h_tools_follow_the_catalog_too(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OpenAI Agents specialist reached by a handoff carries tools ``h.tools`` built: the
    run's toolbox does not hold them, and governance looks their calls up by name all the
    same."""
    paid: list[int] = []

    @tool(side_effects="write")
    def pay(amount: int) -> str:
        """Pay an invoice."""
        paid.append(amount)
        return f"paid {amount}"

    class Model(ScriptedModel):
        """Call ids of its own, as two real models' would be."""

        def __init__(self, prefix: str, turns: list[Any]) -> None:
            super().__init__(turns)
            self.prefix = prefix

        def _next(self, input: Any, system: str | None) -> list[Any]:
            items = super()._next(input, system)
            for item in items:
                if hasattr(item, "call_id"):
                    item.call_id = self.prefix + item.call_id
            return items

    billing = OpenAIAgent(
        name="billing",
        model=Model("b", [("pay", {"amount": 500}), ("pay", {"amount": 500}), "paid"]),
        tools=await native_tools(memory_harness, pay, framework="openai_agents"),
    )
    triage = OpenAIAgent(
        name="triage",
        model=Model("t", [("transfer_to_billing", {}), ("transfer_to_billing", {})]),
        handoffs=[billing],
    )
    memory_service.catalog = {"pay": {"side_effects": "write", "approve_when": "amount > 100"}}
    rules_expire(monkeypatch)
    agent = memory_harness.wrap(triage, id="triage")
    paused = await agent.run("pay the invoice", user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused
    assert paused.interrupt.question == f"Approve pay? amount > 100. {SAID[CHOICES]}"
    assert paid == []
    # the re-run hands off again; the approved call runs once
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS and done.answer == "paid" and paid == [500]


# --------------------------------------------------------------------------- publish at start
async def test_a_worker_publishes_the_agents_tools_before_its_first_claim(
    memory_service: FakeMemoryService, caplog: pytest.LogCaptureFixture
) -> None:
    """B13: the catalog was written on the first run's ``tools()`` call, and the index landed
    seconds later: the first runs' hints were zeros. A worker publishes each agent's tools to
    the key's tenant before it claims anything; a failure is a warning."""

    @tool(side_effects="read")
    def stock(sku: str) -> str:
        """Units in stock."""
        return sku

    async def fn(input: str, agent: Runtime) -> str:
        return input

    async with harness_with(memory_service) as h:
        agent = arm(h.wrap(fn, id="pub"), [stock])
        task = asyncio.create_task(h.worker([agent]).run())
        for _ in range(200):
            if memory_service.named("put_catalog"):
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        published = json.dumps([c.body for c in memory_service.named("put_catalog")])
        assert "stock" in published

        broken = h.wrap(fn, id="broken")

        class Failing:
            async def tools(self) -> list[Any]:
                raise ConnectionError("the gateway is down")

        broken._toolbox = lambda tenant: Failing()  # type: ignore[method-assign]
        with caplog.at_level("WARNING", logger="trellis.harness"):
            await h._published([broken])
        assert "broken: its tools were not published at start" in caplog.text

    platform = FakeMemoryService(tenant=None)  # a platform key knows no tenant
    async with harness_with(platform) as h:
        await h._published([arm(h.wrap(fn, id="p"), [stock])])
        assert platform.named("put_catalog") == []

    down = FakeMemoryService(fail={"key"})
    async with harness_with(down) as h:
        with caplog.at_level("WARNING", logger="trellis.harness"):
            await h._published([h.wrap(fn, id="d")])
        assert "the tools were not published at start" in caplog.text


async def test_a_past_result_an_earlier_chat_names_is_queried_in_a_new_chat(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """A new chat keeps no result, but its context names an earlier chat's (``result msg_``):
    ``query_result`` is offered, and loads it as ``t1`` through the memory service."""
    listed = "sku,units\n" + "\n".join(f"S{n},{100 - n}" for n in range(30))
    memory_service.threads["thr_old"] = [
        {"message_id": "msg_old", "thread_id": "thr_old", "session_id": "ses_1", "turn_id": "trn_1",
         "role": "TOOL", "kind": "INTERNAL", "sequence": 2, "content": listed, "user_id": "u",
         "author_principal": "agent:a", "archive_status": "STAGED", "attachments": [],
         "custom_metadata": {}, "occurred_at": "2026-10-26T10:00:00Z"}
    ]  # fmt: skip
    memory_service.context_text = (
        "## Earlier conversations\n- 2026-10-26 Monday, conversation thr_old, the assistant "
        'said: S0 sold the most.\n  Its steps: For "Top SKUs?" (1 call):\n'
        '  1. sales_summary(group_by="sku"): ok, result msg_old'
    )
    sql = "SELECT sku, units FROM t1 ORDER BY units DESC LIMIT 1 OFFSET 6"
    model = ScriptedChat([("query_result", {"results": ["msg_old"], "sql": sql}), "done"])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="past")
    result = await agent.run("number 7 on that list from our earlier chat?", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    offered = [t["function"]["name"] for t in model.requests[0]["tools"]]
    assert "query_result" in offered
    said = model.requests[1]["messages"][-1]["content"]
    assert said == "t1 is past result msg_old, said 2026-10-26.\nsku,units\nS6,94"


async def test_what_memory_holds_is_said_once_with_what_to_do(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The service's context ends with its status line; the harness's note says it in words
    with what to do, and the line is not said a second time."""
    memory_service.evidence_status = "INSUFFICIENT"
    memory_service.context_text = "## Profile\n- Priya plans Coach bags.\n\n## Evidence status (long-term memory)\nINSUFFICIENT"
    model = ScriptedChat(["I don't know your sister's name."])
    agent = memory_harness.wrap(ReAct(system_prompt="s", model=model), id="once")
    await agent.run("What is my sister's name?", user="u1")
    system = pushed(model.requests[0])
    assert "Memory holds nothing about this question" in system
    assert "Evidence status (long-term memory)" not in system
    assert "Priya plans Coach bags" in system
