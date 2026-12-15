"""A graph built by hand binds its tools as it is built: the harness never adds its own to it
(``h.harness_tools()`` is the developer's to bind). Wrapped with none of them bound, the
developer is told once, naming the fix; bound, nothing is said."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Final

import pytest
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tests.support.gateway import FakeGateway
from tests.support.memory import FakeMemoryService
from tests.support.planned import PlannedChatModel
from trellis import Harness, Hooks, Settings
from trellis.contracts import RunStatus


@tool
def stock(sku: str) -> str:
    """The units of a SKU in stock (sku: a SKU, such as SKU-22)."""
    return f"{sku}: 140"


def _graph(tools: list[Any], name: str, *, model: Any = None) -> Any:
    model = model or PlannedChatModel(plan=[])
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


def _warned(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "harness_tools()" in r.getMessage()]


async def _said(caplog: pytest.LogCaptureFixture, count: int) -> list[str]:
    """The warnings said, once ``count`` of them are (the check runs beside the run)."""
    for _ in range(200):
        if len(_warned(caplog)) >= count:
            break
        await asyncio.sleep(0.01)
    return _warned(caplog)


@pytest.mark.parametrize("down", ["memory", "gateway"])
async def test_a_listing_that_fails_says_nothing_fails_nothing_and_is_tried_again(
    caplog: pytest.LogCaptureFixture, down: str
) -> None:
    """What the harness hands out is listed beside the run: a memory service or a gateway that
    cannot list its tools then fails no run and says nothing, and the graph is checked again at
    its next run, said once that one lists. (The run's own gateway tools are the agent's, read
    before the gateway went down: a run with no tool list at all fails as it always did.)"""
    caplog.set_level(logging.WARNING)
    service, gateway = FakeMemoryService(), FakeGateway(tools=["lookup"])
    async with Harness(config=Settings(), memory=service.client(), gateway=gateway.gateway()) as h:
        name = f"down-{down}"
        agent = h.wrap(_graph([stock], name), id=name)
        await agent._toolbox(await h._tenant(None)).tools(code_mode=False)  # the run's, read
        if down == "memory":
            service.fail.add("agent_tools")
        else:
            gateway.down = ("/mcp",)
        first = await agent.run("hi", user="ada", thread="t")
        assert first.status is RunStatus.SUCCESS, first.error
        await asyncio.sleep(0.05)  # the listing beside it has failed by now
        assert _warned(caplog) == []
        service.fail.discard("agent_tools")
        gateway.down = ()
        again = await agent.run("hi", user="ada", thread="t2")
        assert again.answer == first.answer
        said = await _said(caplog, 1)
        await agent.run("hi", user="ada", thread="t3")
        await asyncio.sleep(0.05)
    assert len(said) == 1 and len(_warned(caplog)) == 1, _warned(caplog)
    assert name in said[0] and "memory" in said[0], said


async def test_a_slow_listing_does_not_hold_the_run(caplog: pytest.LogCaptureFixture) -> None:
    """The listing does not stand before the graph's first model call."""
    caplog.set_level(logging.WARNING)
    service = FakeMemoryService()
    async with Harness(config=Settings(), memory=service.client()) as h:
        service.slow["agent_tools"] = 3.0  # what the warning lists, from here on
        model = PlannedChatModel(plan=[])
        graph = _graph([stock], "slow-listing", model=model)
        began = time.monotonic()
        result = await h.wrap(graph, id="slow").run("hi", user="ada", thread="t")
        assert result.status is RunStatus.SUCCESS, result.error
        assert time.monotonic() - began < 1.5
        assert model.requests, "the model was asked"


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


#: A result of 3,000 rows (~255,000 characters): past what a model reads whole.
ROWS: Final = json.dumps(
    [{"sku": f"S{n:06d}", "units": n % 97, "note": "y" * 40} for n in range(3000)]
)


@tool
def rows() -> str:
    """Every row."""
    return ROWS


rows.metadata = {"side_effects": "read"}


@tool
def one_row() -> str:
    """One row."""
    return "S000001: 4"


one_row.metadata = {"side_effects": "read"}


class Kept(Hooks):
    """What the run kept (``Journal.results``), read as it ends."""

    def __init__(self) -> None:
        self.kept: dict[str, str] = {}

    async def on_run_end(self, run: Any, result: Any) -> None:
        self.kept = dict(run.replay.journal.results)


async def test_a_hand_built_graph_given_the_harness_tools_has_its_own_tools_large_result_kept() -> (
    None
):
    """A large result of the graph's own tool, through its ``ToolNode``, is kept in the run
    and previewed where the graph bound ``h.harness_tools()`` (its model reads it back with
    ``query_result`` and ``read_file``): as with ``create_agent`` and ``middleware()``."""
    from trellis.harness.journal import content_key
    from trellis.harness.tools import results

    kept = f"{results.PREFIX}/{content_key('result', ROWS)}"
    sql = "SELECT count(*) AS n FROM result"
    seen = Kept()
    async with Harness(config=Settings()) as h:
        tools = [rows, *await h.harness_tools()]
        model = PlannedChatModel(
            plan=[("rows", {}), ("query_result", {"file_path": kept, "sql": sql})]
        )
        agent = h.wrap(_graph(tools, "kept", model=model), id="kept", hooks=[seen])
        result = await agent.run("count", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    stub, counted = (str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage))
    assert stub.startswith(results.EVICTED) and kept in stub
    assert seen.kept == {kept: ROWS} and "3000" in counted


async def test_a_hand_built_graph_without_the_harness_tools_reads_its_large_result_whole() -> None:
    """A graph that bound no reader of a kept result reads its tool's large result whole, as
    without the harness: nothing is cut that its model cannot read back."""
    seen = Kept()
    async with Harness(config=Settings()) as h:
        model = PlannedChatModel(plan=[("rows", {})])
        agent = h.wrap(_graph([rows], "whole", model=model), id="whole", hooks=[seen])
        assert (await agent.run("count", user="u")).status is RunStatus.SUCCESS
    [read] = (str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage))
    assert read == ROWS and seen.kept == {}


async def test_a_hand_built_graph_given_the_harness_tools_reads_a_small_result_as_it_is() -> None:
    """A result under the limit, not a table, is what the tool returned: nothing kept."""
    seen = Kept()
    async with Harness(config=Settings()) as h:
        tools = [one_row, *await h.harness_tools()]
        model = PlannedChatModel(plan=[("one_row", {})])
        agent = h.wrap(_graph(tools, "small", model=model), id="small", hooks=[seen])
        assert (await agent.run("count", user="u")).status is RunStatus.SUCCESS
    [read] = (str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage))
    assert read == "S000001: 4" and seen.kept == {}
