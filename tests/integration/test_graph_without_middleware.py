"""A ``create_agent`` or Deep Agents graph wrapped without the harness's middleware
(``trellis.middleware()``) is run as a copy whose model calls are offered the run's harness tools
after the graph's own, as they are with it (``middleware._harness``), and whose tool node answers
their calls as ``HarnessTools`` does (``middleware.govern_tool_nodes``): through the bridge,
governed and journaled once, a question pausing the run until a person answers it, the step a
call is one of numbered as the middleware numbers it. A tool the run does not offer is not
answered so (a part it is without, a sub-agent's call), and a graph with no tool of its own has
no tool node: it is offered none."""

from __future__ import annotations

import logging
from typing import Any, cast

import pytest
from deepagents import SubAgent, create_deep_agent
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from tests.support.chat_model import ScriptedChatModel
from tests.support.memory import MEMORY_TOOLS, FakeMemoryService
from tests.support.skills import SkillStore
from tests.unit.test_toolbox import Def
from tests.unit.test_toolbox import Gateway as StubGateway
from trellis import Harness, Hooks, Runtime, Settings, middleware
from trellis.contracts import ConfigurationError, RunStatus
from trellis.harness.clients.bifrost import Gateway
from trellis.harness.own_runs import LIST_RUNS
from trellis.harness.schedules import SCHEDULE_TOOLS
from trellis.harness.skills import SkillSet, combine
from trellis.harness.tools.ask import ASK_USER

WATCH = {"task": "check stock of SKU-1", "when": "0 9 * * *"}
KINDS = ["create_agent", "deepagents"]


@tool
def stock(sku: str) -> str:
    """Units of a SKU in stock, by its SKU code."""
    return f"{sku}: 7"


stock.metadata = {"side_effects": "read"}


def built(kind: str, model: ScriptedChatModel, *, saver: Any = None, given: Any = ()) -> Any:
    """The team's graph, with ``stock`` and no middleware of the harness's (``given``: its
    middleware, where a test compares the two)."""
    if kind == "deepagents":
        return create_deep_agent(model=model, tools=[stock], middleware=given, checkpointer=saver)
    return create_agent(model, tools=[stock], middleware=given, checkpointer=saver)


def results(model: ScriptedChatModel) -> list[str]:
    """What the model read back from its tool calls, by its last call."""
    return [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]


class Ran(Hooks):
    """The calls each run's journal records as its trajectory, by tool and step, by run."""

    def __init__(self) -> None:
        self.steps: dict[str, list[tuple[str, int | None]]] = {}

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.steps[run.run_id] = [(c.tool, c.step) for c, _ in run.replay.journal.trajectory]

    def of(self, run_id: str) -> list[str]:
        return [tool for tool, _ in self.steps[run_id]]


@pytest.mark.parametrize("kind", KINDS)
async def test_its_model_is_offered_them_after_its_own(harness: Harness, kind: str) -> None:
    model = ScriptedChatModel(turns=["done"])
    agent = harness.wrap(built(kind, model), id="desk")
    assert not agent.adapter.fixed_tools
    assert (await agent.run("hi", user="ada")).status is RunStatus.SUCCESS
    [offered] = [request["tools"] for request in model.requests]
    harness_own = sorted([*SCHEDULE_TOOLS, LIST_RUNS])  # by name, whatever order they load in
    assert offered[-len(harness_own) :] == harness_own and "stock" in offered


@pytest.mark.parametrize("kind", KINDS)
async def test_a_harness_tool_call_runs_once_journaled(harness: Harness, kind: str) -> None:
    model, ran = ScriptedChatModel(turns=[("schedule_task", WATCH), "scheduled"]), Ran()
    agent = harness.wrap(built(kind, model), id="desk", hooks=[ran])
    done = await agent.run("check SKU-1 every day at 9", user="ada", thread="t1")
    assert done.status is RunStatus.SUCCESS and done.answer == "scheduled", done.error
    [made] = harness.runs._schedules.values()  # type: ignore[attr-defined]
    assert made.agent_id == "desk" and made.cadence == "0 9 * * *"
    assert ran.of(done.run_id) == ["schedule_task"]
    [said] = results(model)
    assert "not a valid tool" not in said


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("saver", [InMemorySaver, None], ids=["checkpointed", "re-run"])
async def test_ask_user_pauses_the_run_and_its_answer_is_the_result(
    harness: Harness, kind: str, saver: Any
) -> None:
    """Paused as the run's question (LangGraph's ``interrupt`` with a checkpointer, a re-run
    from the journal without one), and resumed with the person's answer as the call's
    result. (Re-run, the graph's model asks again: the journal answers.)"""
    asks = (ASK_USER, {"question": "Which region?", "options": ["north", "south"]})
    model, ran = ScriptedChatModel(turns=[asks, *([] if saver else [asks]), "north"]), Ran()
    agent = harness.wrap(built(kind, model, saver=saver and saver()), id="asker", hooks=[ran])
    paused = await agent.run("stock?", user="ada", thread="t1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.question.startswith("Which region?")
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="north", reviewer="ada"
    )
    assert done.status is RunStatus.SUCCESS and done.answer == "north", done.error
    assert results(model) == ["north"]
    assert ran.of(done.run_id) == [ASK_USER]


async def test_a_step_calling_its_own_tool_and_a_harness_one_runs_both_as_with_the_middleware(
    harness: Harness,
) -> None:
    """One model step calling a tool of the graph's and a harness tool: both answered, each
    journaled once and numbered in the model's order, as with ``middleware()``."""
    both = [("stock", {"sku": "a"}), ("schedule_task", WATCH)]
    found, ran = [], Ran()
    for given in ((), middleware()):
        model = ScriptedChatModel(turns=[both, "done"])
        graph = built("create_agent", model, given=given)
        agent = harness.wrap(graph, id=f"desk-{bool(given)}", hooks=[ran])
        done = await agent.run("stock of a, and watch it", user="ada")
        assert done.status is RunStatus.SUCCESS, done.error
        answered = results(model)
        assert answered[0] == "a: 7" and "not a valid tool" not in answered[1], answered
        found.append(ran.steps[done.run_id])
    assert [sorted(f, key=lambda s: s[1] or 0) for f in found] == [
        [("stock", 1), ("schedule_task", 2)]
    ] * 2  # numbered in the model's order, as with the middleware (test_step_numbers)


async def test_a_part_the_run_is_without_is_neither_offered_nor_run(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("schedule_task", WATCH), "done"])
    agent = harness.wrap(built("create_agent", model), id="desk")
    done = await agent.run("watch SKU-1", user="ada", without={"runs"})
    assert done.status is RunStatus.SUCCESS
    assert not set(SCHEDULE_TOOLS) & set(model.requests[0]["tools"])
    [said] = results(model)
    assert "not a valid tool" in said
    assert not harness.runs._schedules  # type: ignore[attr-defined]


async def test_a_graph_with_no_tool_of_its_own_is_offered_none(harness: Harness) -> None:
    """It has no tool node: a call of a tool it was offered would end the run unanswered."""
    model = ScriptedChatModel(turns=["done"])
    agent = harness.wrap(create_agent(model, tools=[]), id="plain")
    assert agent.adapter.fixed_tools
    assert (await agent.run("hi", user="ada")).status is RunStatus.SUCCESS
    assert model.requests[0].get("tools", []) == []


async def test_a_sub_agent_is_given_none(harness: Harness) -> None:
    """A Deep Agents sub-agent's graph is its own: its model is not offered the harness's tools,
    and a call of one is not answered by the harness."""
    sub = ScriptedChatModel(turns=[("schedule_task", WATCH), "checked"])
    task = ("task", {"description": "check SKU-1", "subagent_type": "checker"})
    main = ScriptedChatModel(turns=[task, "done"])
    checker = SubAgent(
        name="checker",
        description="Checks stock.",
        system_prompt="Check.",
        tools=[stock],
        model=sub,
    )
    graph = create_deep_agent(model=main, tools=[stock], subagents=[checker])
    done = await harness.wrap(graph, id="desk").run("check SKU-1", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "schedule_task" in main.requests[0]["tools"]
    assert "schedule_task" not in sub.requests[0]["tools"]
    assert "not a valid tool" in results(sub)[0]
    assert not harness.runs._schedules  # type: ignore[attr-defined]


async def test_memory_tools_are_offered_and_a_call_of_one_is_the_services(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """Memory on: the run's memory tools are offered after the graph's own, and a call of one
    is answered by the memory service in the run's scope, journaled once."""
    model, ran = ScriptedChatModel(turns=[("memory_search", {"query": "x"}), "found"]), Ran()
    agent = memory_harness.wrap(built("create_agent", model), id="mem", hooks=[ran])
    done = await agent.run("x", user="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "found", done.error
    offered = model.requests[0]["tools"]
    assert offered[0] == "stock" and set(MEMORY_TOOLS) <= set(offered[1:])
    [call] = memory_service.agent_tool_calls()
    assert call.path["name"] == "memory_search" and call.body["args"] == {"query": "x"}
    assert ran.of(done.run_id) == ["memory_search"]


async def test_the_gateways_mcp_tools_are_offered_and_a_call_of_one_goes_through_it() -> None:
    """The virtual key's MCP tools are offered after the graph's own, and a call of one is
    executed by the gateway, journaled once."""
    stub = StubGateway([Def("wiki-search", "wiki")])
    model, ran = ScriptedChatModel(turns=[("wiki-search", {}), "read"]), Ran()
    async with Harness(config=Settings(), gateway=cast("Gateway", stub)) as h:
        agent = h.wrap(built("create_agent", model), id="mcp", hooks=[ran])
        done = await agent.run("look it up", user="ada")
    assert done.status is RunStatus.SUCCESS and done.answer == "read", done.error
    offered = model.requests[0]["tools"]
    assert offered[0] == "stock" and "wiki-search" in offered[1:]
    assert [name for name, _, _ in stub.executed] == ["wiki-search"]
    assert ran.of(done.run_id) == ["wiki-search"]


def skills() -> SkillSet:
    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL.")
    return combine(store)


async def test_skills_for_a_graph_with_no_tool_of_its_own_are_refused_or_told_none(
    harness: Harness,
) -> None:
    """A graph with no tool node can run no tool call: skills given on ``h.wrap`` are refused
    (its model would be told to call ``load_skill``), and skills given on the harness, for
    every agent, are told it none."""
    with pytest.raises(ConfigurationError, match=r"Harness\(skills=.*h\.harness_tools\(\)"):
        harness.wrap(create_agent(ScriptedChatModel(turns=[]), tools=[]), id="p", skills=skills())
    model = ScriptedChatModel(turns=["ok"])
    async with Harness(skills=skills()) as h:
        agent = h.wrap(create_agent(model, tools=[]), id="plain")
        assert (await agent.run("review my SQL", user="ada")).answer == "ok"
    assert agent.skills is None and "sql-review" not in str(model.seen[0])


async def test_the_warning_says_whether_it_is_offered_the_harness_tools(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, "trellis.harness")
    tooled = create_agent(ScriptedChatModel(turns=[]), tools=[stock], name="tooled-said")
    plain = create_agent(ScriptedChatModel(turns=[]), tools=[], name="plain-said")
    harness.wrap(tooled, id="tooled")
    harness.wrap(plain, id="plain")
    said = {
        n: [r.getMessage() for r in caplog.records if n in r.getMessage()]
        for n in ("tooled-said", "plain-said")
    }
    [offered], [none] = said["tooled-said"], said["plain-said"]
    assert "the run's harness tools offered after its own" in offered
    assert "no harness tool offered (it has no tool node to run one)" in none


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("kind", KINDS)
async def test_a_graph_with_model_hooks_alone_is_sent_the_note_once(
    harness: Harness, kind: str
) -> None:
    """A graph built with ``ModelHooks`` and no other middleware of the harness's is sent the
    run's note once with each model call, before its question: ``ModelHooks`` and the copy the
    harness runs in the graph's place both send it with the question, and only the first does."""
    from langchain_core.messages import HumanMessage

    from trellis.harness.history import ASKED_WITH
    from trellis.harness.middleware import ModelHooks

    tag = ASKED_WITH.partition("\n")[0]
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7 of a."])
    agent = harness.wrap(built(kind, model, given=[ModelHooks()]), id="hooked")
    done = await agent.run("stock of a?", user="ada", thread="t1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert len(model.seen) == 2
    for request in model.seen:
        [asked] = [m for m in request if isinstance(m, HumanMessage)][-1:]
        parts = asked.content if isinstance(asked.content, list) else []
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict)]
        assert len([t for t in texts if t.startswith(tag)]) == 1, texts
