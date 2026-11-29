"""A graph built by hand binds its tools as it is built: the harness never adds its own to it
(``h.harness_tools()`` is the developer's to bind). Wrapped with none of them bound, the
developer is told once, naming the fix; bound, nothing is said."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tests.support.memory import FakeMemoryService
from tests.support.planned import PlannedChatModel
from trellis import Harness, Settings


@tool
def stock(sku: str) -> str:
    """The units of a SKU in stock (sku: a SKU, such as SKU-22)."""
    return f"{sku}: 140"


def _graph(tools: list[Any], name: str) -> Any:
    model = PlannedChatModel(plan=[])
    bound = model.bind_tools(tools)

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke([SystemMessage("s"), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(name=name)


@pytest.mark.parametrize("given", [False, True])
async def test_a_hand_built_graph_without_the_harness_tools_is_said_once(
    caplog: pytest.LogCaptureFixture, given: bool
) -> None:
    caplog.set_level(logging.WARNING)
    async with Harness(config=Settings(), memory=FakeMemoryService().client()) as h:
        tools: list[Any] = [stock]  # a LangChain tool of the developer's own
        if given:
            tools += await h.harness_tools()
        name = f"by-hand-{given}"
        for n in range(2):
            agent = h.wrap(_graph(tools, name), id=f"{name}-{n}")
            await agent.run("hi", user="ada", thread="t")
    said = [r.getMessage() for r in caplog.records if "harness_tools()" in r.getMessage()]
    assert len(said) == (0 if given else 1), said
    if not given:
        assert name in said[0] and "memory" in said[0]


@pytest.mark.parametrize("memory", [False, True])
async def test_only_what_this_harness_hands_out_and_the_graph_lacks_is_named(
    caplog: pytest.LogCaptureFixture, memory: bool
) -> None:
    """The warning names what this harness hands out (``h.harness_tools()``) that the graph
    binds none of: no memory tools of a harness without memory, nor the memory tools a graph
    already binds (here, with memory, it binds them and no schedule tool); no gateway tools of
    a harness without a gateway."""
    caplog.set_level(logging.WARNING)
    service = FakeMemoryService()
    async with Harness(config=Settings(), memory=service.client() if memory else None) as h:
        tools: list[Any] = [stock, *(await h.memory_tools() if memory else [])]
        name = f"named-{memory}"
        await h.wrap(_graph(tools, name), id=name).run("hi", user="ada", thread="t")
    [said] = [r.getMessage() for r in caplog.records if "harness_tools()" in r.getMessage()]
    assert name in said and "schedule" in said, said
    assert "memory" not in said and "gateway" not in said, said


async def test_a_hand_built_graph_given_the_harness_tools_reads_a_kept_result() -> None:
    """The readers of a kept result are among the tools the harness gives an agent by itself
    (``h.harness_tools()``): a hand-built graph that binds them queries a result too large to
    read, as every other adapter does."""
    from tests.integration.test_large_data import KEPT, QUESTIONS, inventory
    from tests.support.arm import arm, native_tools

    _, sql, answer = QUESTIONS[0]
    async with Harness(config=Settings()) as h:
        given = await h.harness_tools()
        assert {"read_file", "query_result"} <= {t.name for t in given}
        tools = await native_tools(h, inventory, framework="langgraph") + given
        model = PlannedChatModel(
            plan=[("inventory", {}), ("query_result", {"file_path": KEPT, "sql": sql})]
        )
        bound = model.bind_tools(tools)

        async def think(state: MessagesState) -> dict[str, Any]:
            return {"messages": [await bound.ainvoke(state["messages"])]}

        graph = StateGraph(MessagesState)
        graph.add_node("model", think)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", tools_condition)
        graph.add_edge("tools", "model")
        agent = arm(h.wrap(graph.compile(name="reads"), id="reads"), [inventory])
        result = await agent.run("q", user="u")
    assert result.answer == f"Done. {answer.format_map({'True': 'true', 'False': 'false'})}"
