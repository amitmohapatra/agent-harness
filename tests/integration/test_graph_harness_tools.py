"""``h.harness_tools()``: the tools the harness gives an agent by itself — the memory tools,
the schedule tools with ``list_runs`` and ``ask_user`` — as LangChain tools for a graph built
by hand, bound to its model and put in its ``ToolNode`` when it is built. Each call is the run's that makes it:
``ask_user`` pauses the run and its answer is the call's result, ``schedule_task`` makes the
run's user a schedule, a part the run is without answers that it is off, a run a schedule fired
makes no schedule, a run nobody is known to read asks nothing, and outside a run a call is
refused."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool as langchain_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tests.support.chat_model import ScriptedChatModel
from tests.support.gateway import URL, FakeGateway
from tests.support.memory import MEMORY_TOOLS
from tests.support.skills import SkillStore
from trellis import Harness, Settings, deep_agent, sandbox, skills
from trellis.contracts import RunStatus, ToolError
from trellis.harness import pipeline
from trellis.harness.frontend import Frontend
from trellis.harness.own_runs import RUNS_TOOLS
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.schedules import SCHEDULE_TOOLS
from trellis.harness.skills import combine
from trellis.harness.tools.ask import APPS, ASK_USER
from trellis.harness.tools.bridge import FIRED, UNASKED

WATCH = {"task": "check stock of SKU-1", "when": "0 9 * * *"}


def by_hand(model: ScriptedChatModel, tools: list[Any], *, saver: Any = None) -> Any:
    """A ``StateGraph`` as a LangGraph team writes it: its model bound to ``tools`` in its own
    node, a ``ToolNode`` running them."""
    bound = model.bind_tools(tools)

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=saver)


def results(model: ScriptedChatModel) -> list[str]:
    """What the model read back from its tool calls, by its last call."""
    return [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]


async def test_they_are_the_memory_tools_the_schedule_tools_and_ask_user(
    harness: Harness, memory_harness: Harness
) -> None:
    # and the readers of a result too large to read
    named = [*SCHEDULE_TOOLS, *RUNS_TOOLS, ASK_USER, "read_file", "query_result"]
    assert [t.name for t in await harness.harness_tools()] == named
    assert [t.name for t in await memory_harness.harness_tools()] == [*MEMORY_TOOLS, *named]


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("saver", [InMemorySaver, None], ids=["checkpointed", "re-run"])
async def test_ask_user_in_a_tool_node_pauses_the_run_and_its_answer_is_the_result(
    harness: Harness, saver: Any
) -> None:
    """Paused as the run's question (LangGraph's ``interrupt`` with a checkpointer, a re-run
    from the journal without one), and resumed with the person's answer as the call's
    result. (Re-run, the graph's model asks again: the journal answers.)"""
    asks = (ASK_USER, {"question": "Which region?", "options": ["north", "south"]})
    model = ScriptedChatModel(turns=[asks, *([] if saver else [asks]), "north"])
    graph = by_hand(model, await harness.harness_tools(), saver=saver and saver())
    agent = harness.wrap(graph, id="asker")
    paused = await agent.run("stock?", user="ada", thread="t1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.question.startswith("Which region?")
    assert paused.interrupt.options == ["north", "south"]
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="north", reviewer="ada"
    )
    assert done.status is RunStatus.SUCCESS and done.answer == "north"
    assert results(model) == ["north"]


async def test_schedule_task_makes_the_runs_user_a_schedule(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("schedule_task", WATCH), "scheduled"])
    agent = harness.wrap(by_hand(model, await harness.harness_tools()), id="desk")
    done = await agent.run("check SKU-1 every day at 9", user="ada", thread="t1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert isinstance(harness.runs, LocalRuns)
    [made] = harness.runs._schedules.values()
    assert made.agent_id == "desk" and made.cadence == "0 9 * * *"
    assert "check stock of SKU-1" in str(made.input)


@pytest.mark.parametrize(
    ("without", "call"),
    [("runs", ("schedule_task", WATCH)), ("ask", (ASK_USER, {"question": "Which?"}))],
)
async def test_a_part_the_run_is_without_answers_that_it_is_off(
    harness: Harness, without: str, call: tuple[str, dict[str, Any]]
) -> None:
    model = ScriptedChatModel(turns=[call, "done"])
    agent = harness.wrap(by_hand(model, await harness.harness_tools()), id="off")
    done = await agent.run("go", user="ada", without={without})
    assert done.status is RunStatus.SUCCESS
    assert results(model) == [f"{call[0]} is off in this run (without {without})"]
    assert not harness.runs._schedules  # type: ignore[attr-defined]


async def test_a_run_a_schedule_fired_makes_no_schedule(harness: Harness) -> None:
    """A fired run does its task, no more: the graph's bound ``schedule_task`` is refused in
    it, as every other target is not offered it there."""
    model = ScriptedChatModel(
        turns=[("schedule_task", WATCH), "scheduled", ("schedule_task", WATCH), "checked"]
    )
    agent = harness.wrap(by_hand(model, await harness.harness_tools()), id="desk")
    await agent.run("check SKU-1 every day at 9", user="ada", thread="t1")
    [made] = harness.runs._schedules.values()  # type: ignore[attr-defined]
    fired = await harness.runs.schedules.fire(made.schedule_id)
    assert await harness.worker([agent]).run_once() is True
    record = await harness.runs.get(fired.run_id)
    assert record is not None and record.status is RunStatus.SUCCESS
    assert results(model) == [FIRED.format(tool="schedule_task")]
    assert len(harness.runs._schedules) == 1  # type: ignore[attr-defined]


async def test_a_create_agent_graph_is_offered_no_bound_schedule_tool_in_a_fired_run(
    harness: Harness,
) -> None:
    """What a ``create_agent`` graph's model is offered of the harness's tools it was built
    with is decided by the rule every other target is offered them by (``Runtime.fired``, as
    ``Agent.tools_for`` reads it): in a chat, the schedule tools and ``list_runs``; in a run
    its schedule fired, none of them — not offered tools it would be refused
    (``bridge.FIRED``)."""
    model = ScriptedChatModel(turns=[("schedule_task", WATCH), "scheduled", "checked"])
    agent = harness.wrap(create_agent(model, tools=await harness.harness_tools()), id="desk")
    await agent.run("check SKU-1 every day at 9", user="ada", thread="t1")
    assert {*SCHEDULE_TOOLS, *RUNS_TOOLS} <= set(model.described[0])
    [made] = harness.runs._schedules.values()  # type: ignore[attr-defined]
    fired = await harness.runs.schedules.fire(made.schedule_id)
    assert await harness.worker([agent]).run_once() is True
    record = await harness.runs.get(fired.run_id)
    assert record is not None and record.status is RunStatus.SUCCESS, record
    assert not {*SCHEDULE_TOOLS, *RUNS_TOOLS} & set(model.described[-1]), model.described[-1]


async def test_a_run_nobody_reads_is_refused_its_bound_ask_and_never_pauses(
    harness: Harness,
) -> None:
    """Bound when the graph was built, ``ask_user`` is decided at the call by the rule every
    other target is offered it by (``Runtime.may_ask``): a run nobody is known to read (here,
    one run from code) does not pause on it; the model reads why, and what to do instead."""
    model = ScriptedChatModel(turns=[(ASK_USER, {"question": "Which?"}), "done"])
    agent = harness.wrap(by_hand(model, await harness.harness_tools()), id="nobody")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert results(model) == [UNASKED.format(tool=ASK_USER)]


async def test_a_create_agent_graph_is_offered_its_bound_ask_only_where_the_run_may_ask(
    harness: Harness,
) -> None:
    """The same rule decides what a ``create_agent`` graph's model is offered of what it was
    built with: no ``ask_user`` in a run nobody is known to read, as ``Agent.tools_for`` offers
    every other target none there."""
    model = ScriptedChatModel(turns=["hi"])
    agent = harness.wrap(create_agent(model, tools=await harness.harness_tools()), id="unread")
    assert (await agent.run("hi", user="ada")).answer == "hi"
    assert ASK_USER not in model.described[-1] and "schedule_task" in model.described[-1]


@pytest.mark.parametrize("attended", [True, False])
async def test_a_graph_bound_ask_user_is_described_only_where_the_run_may_ask(
    harness: Harness, attended: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """How to use ``ask_user`` reaches a graph built with it bound where it is offered there —
    a run that may ask — and nowhere else, as its call is decided (``bridge._off``)."""
    from trellis.harness.agent import HOW_TO_ASK, WHEN_TO_ASK
    from trellis.harness.runtime import Runtime

    if attended:
        monkeypatch.setattr(Runtime, "attended", property(lambda r: r.scheduled is None))
    model = ScriptedChatModel(turns=["hi"])
    agent = harness.wrap(by_hand(model, await harness.harness_tools()), id=f"told-{attended}")
    told: list[str] = []
    real = type(agent).push

    async def push(self: Any, runtime: Any) -> Any:
        pushed = await real(self, runtime)
        told.append(runtime.context or "")
        return pushed

    monkeypatch.setattr(type(agent), "push", push)
    await agent.run("hi", user="ada")
    [context] = told
    assert (WHEN_TO_ASK in context) is attended and (HOW_TO_ASK in context) is attended, context


async def test_outside_a_run_a_call_is_refused(memory_harness: Harness) -> None:
    for found in await memory_harness.harness_tools():
        with pytest.raises(ToolError, match="runs inside a Harness run"):
            await found.ainvoke({"question": "Which?", **WATCH})


async def test_the_gateways_mcp_tools_come_first_and_are_off_without_mcp() -> None:
    fake = FakeGateway(tools=["crm-get"])
    settings = Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")
    async with Harness(config=settings, gateway=fake.gateway()) as h:
        tools = await h.harness_tools()
        assert [t.name for t in tools] == [
            "crm-get",
            *SCHEDULE_TOOLS,
            *RUNS_TOOLS,
            ASK_USER,
            "read_file",
            "query_result",
        ]
        model = ScriptedChatModel(turns=[("crm-get", {}), "done"])
        done = await h.wrap(by_hand(model, tools), id="crm").run("go", user="ada", without={"mcp"})
        assert done.status is RunStatus.SUCCESS
        assert results(model) == ["crm-get is off in this run (without mcp)"]


async def test_a_create_agent_graph_is_offered_them_in_the_runs_words(harness: Harness) -> None:
    """Bound when the graph was built, they say what they say to every other target at each
    model call: ``ask_user`` the app's own controls (the run's words, as ``Agent.tools_for``
    gives them); ``schedule_task`` says no time — the instructions say the day and the hour in
    the user's zone after them."""
    model = ScriptedChatModel(turns=["hi"])
    agent = harness.wrap(create_agent(model, tools=await harness.harness_tools()), id="said")
    picker = {"name": "pick_date", "description": "A date picker."}
    app = Frontend(tools=(picker,), timezone="Asia/Kolkata")
    record = await agent._opened("hi", user="ada", thread="t1", tenant=None, app=app)
    assert (await pipeline.attempt(agent, record, "hi")).answer == "hi"
    said = model.described[-1]
    assert "It is now" not in said["schedule_task"]
    [system] = [m for m in model.seen[-1] if isinstance(m, SystemMessage)]
    assert re.search(r", \d{2}:00-\d{2}:59 \(Asia/Kolkata, the user's zone\)\.$", system.text)
    assert said[ASK_USER].startswith(APPS.format(tools="pick_date"))


# --------------------------------------------------------------------------- Deep Agents
@langchain_tool
def stock_report() -> str:
    """The stock report: one line per SKU."""
    return "\n".join(f"ROW-{n} SKU-{n} 7 units" for n in range(1, 9001))


stock_report.metadata = {"side_effects": "read"}


#: What each Deep Agents graph writes, then reads: a file of its state, of its sandbox (under
#: the test's own folder: a local folder's absolute path is this machine's, as it is), of the
#: run's skills on the ``/skills/`` route (read only: nothing written), a large result saved.
OWN_FILES = {
    "state": ("/notes.md", "NOTE-42"),
    "sandbox": ("/work/notes.md", "NOTE-42"),
    "skills": ("/skills/report/references/format.md", "TOTAL <n> UNITS"),
    "large": ("/large_tool_results/call_1_0", "ROW-1 SKU-1 7 units"),  # the first call's
}


def own_files_graph(
    kind: str, model: ScriptedChatModel, tools: list[Any], root: Path, src: Any = None
) -> Any:
    backend = {
        "sandbox": sandbox(LocalFolders(root)).deep_agent(),
        "skills": deep_agent(skills=src),
    }
    return create_deep_agent(
        model=model,
        tools=[*tools, stock_report] if kind == "large" else tools,
        **backend.get(kind, {}),
    )


@pytest.mark.usefixtures("writes_unasked")  # a sandbox's write asks: not this test's subject
@pytest.mark.parametrize("kind", list(OWN_FILES))
async def test_a_deep_agent_binding_them_reads_its_files_as_it_does_alone(
    kind: str, tmp_path: Path
) -> None:
    """A Deep Agents graph built with ``h.harness_tools()`` (and the skill tools,
    ``skills.tools``) keeps its own ``read_file``: the harness's reader among them (for a graph
    built by hand, which has none) took its name in the graph's tool node, and every file of
    the graph's own read as not found — a file of its state, of its sandbox, a skill's file on
    the ``/skills/`` route (``deep_agent(skills=)``). Bound or not, each reads as the graph
    alone reads it, a large result saved too, and the model is offered the graph's own
    ``read_file``."""
    store = SkillStore()
    store.put(
        "report", "Read references/format.md.", files={"references/format.md": "TOTAL <n> UNITS"}
    )
    path, content = OWN_FILES[kind]
    path = f"{tmp_path}{path}" if kind == "sandbox" else path
    first = {
        "skills": [],
        "large": [("stock_report", {})],
    }.get(kind, [("write_file", {"file_path": path, "content": content})])
    said: dict[str, tuple[str, str]] = {}
    for bound in (False, True):
        model = ScriptedChatModel(turns=[*first, ("read_file", {"file_path": path}), "done"])
        src = combine(store)
        async with Harness() as h:
            tools = [*await h.harness_tools(), *skills.tools(src)] if bound else []
            graph = own_files_graph(kind, model, tools, tmp_path / str(bound), src)
            done = await h.wrap(graph, id=f"own-{kind}-{bound}").run("go", user="ada")
        assert done.status is RunStatus.SUCCESS, done.error
        read = model.seen[-1][-1]
        assert isinstance(read, ToolMessage) and read.name == "read_file"
        said[str(bound)] = (str(read.content), model.described[0]["read_file"])
    assert content in said["False"][0], said["False"][0]
    assert said["True"] == said["False"]


async def test_a_deep_agents_helper_binding_them_reads_its_files_as_it_does_alone() -> None:
    """A Deep Agents sub-agent is built with its parent's tools, the harness's reader among
    them: its own ``read_file`` is back too, run and offered to its model as the graph alone
    has it — whose model calls the harness does not hook."""
    said: dict[bool, tuple[str, list[str]]] = {}
    for bound in (False, True):
        model = ScriptedChatModel(
            turns=[
                ("task", {"description": "note it, read it", "subagent_type": "general-purpose"}),
                ("write_file", {"file_path": "/sub.md", "content": "NOTE-SUB"}),
                ("read_file", {"file_path": "/sub.md"}),
                "noted",
                "done",
            ]
        )
        async with Harness() as h:
            tools = await h.harness_tools() if bound else []
            graph = create_deep_agent(model=model, tools=tools)
            done = await h.wrap(graph, id=f"helper-{bound}").run("go", user="ada")
        assert done.status is RunStatus.SUCCESS, done.error
        read = model.seen[3][-1]
        assert isinstance(read, ToolMessage) and read.name == "read_file"
        said[bound] = (str(read.content), [d["read_file"] for d in model.described])
    assert "NOTE-SUB" in said[False][0]
    assert said[True] == said[False]


async def test_a_graph_given_a_sandbox_of_its_own_runs_the_bound_shell_there(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A hand-built graph binding ``h.harness_tools()`` (the harness's ``sandbox_exec``) whose
    run is given a sandbox of its own (``sandbox(provider).tools()``): the bound shell is a
    fallback, so the given sandbox runs its commands — never "not this agent's"."""
    from tests.support.arm import arm
    from tests.support.sandbox import FakeSandboxes
    from trellis.harness import sandbox as sandbox_module

    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(LocalFolders(tmp_path)))
    tools = await harness.harness_tools()
    assert "sandbox_exec" in [t.name for t in tools]
    model = ScriptedChatModel(turns=[("sandbox_exec", {"command": "echo hi"}), "done"])
    provider = FakeSandboxes()
    agent = arm(harness.wrap(by_hand(model, tools), id="boxed"), [sandbox(provider).tools()])
    result = await agent.run("go", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert provider.commands == ["echo hi"], results(model)
    assert not os.listdir(tmp_path)  # the harness's own folder was never made
