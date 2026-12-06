"""Every call of one model step is numbered with the step's other calls, in the model's order,
and the next step's after them — a tool of the graph's own, a harness tool, a Deep Agents file
tool, a reader of a result the run keeps alike; with the harness's middleware or without it, in
a graph built by hand too. A call's number (``ToolCall.step``) is where it is in the run, on its
trajectory, its stream and memory's record of its calls."""

from __future__ import annotations

from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tests.support.chat_model import ScriptedChatModel
from trellis import Harness, Hooks, Runtime, current, middleware

WATCH = {"task": "check stock of SKU-1", "when": "0 9 * * *"}


@tool
def stock(sku: str) -> str:
    """Units of a SKU in stock, by its SKU code."""
    return f"{sku}: 7"


stock.metadata = {"side_effects": "read"}


@tool
def big(n: int) -> str:
    """A long text."""
    return "word " * n


big.metadata = {"side_effects": "read"}


class Ran(Hooks):
    """Each run's trajectory as its calls' tools by number, in number order."""

    def __init__(self) -> None:
        self.steps: dict[str, list[tuple[int | None, str]]] = {}

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        found = [(c.step, c.tool) for c, _ in run.replay.journal.trajectory]
        self.steps[run.run_id] = sorted(found, key=lambda s: s[0] or 0)


async def numbered(harness: Harness, graph: Any, question: str = "go") -> list[Any]:
    ran = Ran()
    done = await harness.wrap(graph, id="numbered", hooks=[ran]).run(question, user="ada")
    assert done.error is None, done.error
    return ran.steps[done.run_id]


@pytest.mark.parametrize("given", [False, True], ids=["alone", "middleware"])
async def test_a_graphs_own_call_and_a_harness_call_are_numbered_in_the_models_order(
    harness: Harness, given: bool
) -> None:
    turns: list[Any] = [
        [("stock", {"sku": "a"}), ("schedule_task", WATCH)],
        ("stock", {"sku": "b"}),
    ]
    model = ScriptedChatModel(turns=[*turns, "done"])
    graph = create_agent(model, tools=[stock], middleware=middleware() if given else ())
    assert await numbered(harness, graph) == [(1, "stock"), (2, "schedule_task"), (3, "stock")]


async def test_a_deep_agents_file_call_and_a_harness_call_are_numbered_in_the_models_order(
    harness: Harness,
) -> None:
    write = ("write_file", {"file_path": "/notes.md", "content": "SKU-1"})
    model = ScriptedChatModel(
        turns=[[write, ("schedule_task", WATCH)], ("stock", {"sku": "b"}), "done"]
    )
    graph = create_deep_agent(model=model, tools=[stock], middleware=middleware())
    assert await numbered(harness, graph) == [(1, "write_file"), (2, "schedule_task"), (3, "stock")]


@pytest.mark.parametrize("given", [False, True], ids=["alone", "middleware"])
async def test_a_reader_call_and_a_harness_call_are_numbered_in_the_models_order(
    harness: Harness, given: bool
) -> None:
    read = ("read_file", {"file_path": "/large_tool_results/call_1_0", "limit": 5})
    turns: list[Any] = [("big", {"n": 20_000}), [read, ("schedule_task", WATCH)]]
    model = ScriptedChatModel(turns=[*turns, "done"])
    graph = create_agent(model, tools=[big], middleware=middleware() if given else ())
    assert await numbered(harness, graph) == [(1, "big"), (2, "read_file"), (3, "schedule_task")]


async def test_a_graph_built_by_hand_numbers_its_calls_in_the_models_order(
    harness: Harness,
) -> None:
    model = ScriptedChatModel(turns=[[("stock", {"sku": "a"}), ("schedule_task", WATCH)], "done"])
    tools = [stock, *await harness.harness_tools()]
    bound = model.bind_tools(tools)

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    assert await numbered(harness, graph.compile()) == [(1, "stock"), (2, "schedule_task")]


@tool
async def watch(sku: str) -> str:
    """Watch a SKU's stock every day at 9."""
    runtime = current()
    assert runtime is not None
    await runtime.tools.call("schedule_task", **{**WATCH, "task": f"check stock of {sku}"})
    return f"watching {sku}"


watch.metadata = {"side_effects": "read"}


@pytest.mark.parametrize("given", [False, True], ids=["alone", "middleware"])
async def test_a_call_a_tool_makes_itself_takes_the_runs_next_number(
    harness: Harness, given: bool
) -> None:
    """The number a step gave a call is the call's alone: a call its tool makes (here a tool of
    the graph's own scheduling) is numbered after the step's calls, as it comes."""
    model = ScriptedChatModel(turns=[[("watch", {"sku": "a"}), ("stock", {"sku": "a"})], "done"])
    graph = create_agent(model, tools=[watch, stock], middleware=middleware() if given else ())
    assert await numbered(harness, graph) == [(1, "watch"), (2, "stock"), (3, "schedule_task")]
