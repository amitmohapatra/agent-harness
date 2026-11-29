"""A call reading a kept result (``read_file``, ``query_result``) is the run's tool call like
any harness tool: on the run's stream, on its trajectory (the steps a later turn is told) and
in memory's record of its calls — on every adapter family. Read-only: nothing asks first."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import pytest

from tests.integration.test_large_data import DISTINCT, LINES_KEPT, sales_lines
from tests.support.adapters import BUILDERS
from tests.support.arm import arm, native_tools
from tests.support.memory import FakeMemoryService
from tests.support.planned import PlannedChatModel
from trellis import Harness, Hooks, Runtime
from trellis.contracts import RunEventType, ToolStatus
from trellis.harness import chats
from trellis.harness.conversation import result_id
from trellis.harness.tools import bridge

#: The adapter families a model's call can reach a reader on: every one but a function target,
#: whose code calls its tools by name through ``agent.tools`` (the run's tools: the readers are
#: answered for a model that was offered them — ``tools.results.readers``) and has no model to
#: read a kept result for it.
FAMILIES: Final = sorted(set(BUILDERS) - {"function"})


class _Ran(Hooks):
    """Each run's trajectory, by run, and its conversation."""

    def __init__(self) -> None:
        self.steps: dict[str, list[str]] = {}
        self.outcomes: dict[str, list[Any]] = {}
        self.conversation = ""

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.steps[run.run_id] = [c.tool for c, _ in run.replay.journal.trajectory]
        self.outcomes[run.run_id] = [o for _, o in run.replay.journal.trajectory]
        self.conversation = run.conversation


async def _built(h: Harness, framework: str, tmp: Path, plan: list[Any]) -> tuple[Any, Any]:
    """``framework``'s agent following ``plan``: the hand-built graph (``graph``) binding
    ``h.harness_tools()``, the readers among them, as a graph built by hand does."""
    if framework != "graph":
        return await BUILDERS[framework](h, [sales_lines], tmp, plan)
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    model = PlannedChatModel(plan=plan)
    tools = [*await native_tools(h, sales_lines, framework="langgraph"), *await h.harness_tools()]
    bound = model.bind_tools(tools)

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(), []


def _of(events: list[Any], tool: str) -> dict[RunEventType, list[Any]]:
    """The stream's events of ``tool``'s calls, by type (``ARGS`` names no tool: by its id)."""
    ids = {
        e.tool_call_id
        for e in events
        if e.type is RunEventType.TOOL_CALL_START and e.data and e.data.get("tool") == tool
    }
    kinds = (
        RunEventType.TOOL_CALL_START,
        RunEventType.TOOL_CALL_ARGS,
        RunEventType.TOOL_CALL_END,
        RunEventType.TOOL_CALL_RESULT,
    )
    return {k: [e for e in events if e.type is k and e.tool_call_id in ids] for k in kinds}


@pytest.mark.parametrize("framework", FAMILIES)
async def test_a_query_result_call_is_the_runs_tool_call_once(
    harness: Harness, framework: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counted: list[tuple[str, str]] = []
    monkeypatch.setattr(bridge.metrics, "tool_called", lambda t, s: counted.append((t, s)))
    plan: list[Any] = [
        ("sales_lines", {}),
        ("query_result", {"file_path": LINES_KEPT, "sql": DISTINCT}),
    ]
    target, own = await _built(harness, framework, tmp_path, plan)
    ran = _Ran()
    agent = arm(harness.wrap(target, id=f"reads-{framework}", hooks=[ran]), own)
    events = [e async for e in agent.stream("q", user="u", thread="t")]
    # one start, its arguments, one end and one result, all of one call: not doubled by a
    # framework whose own stream reports the call too
    seen = _of(events, "query_result")
    assert [len(v) for v in seen.values()] == [1, 1, 1, 1], seen
    [ref] = {e.tool_call_id for v in seen.values() for e in v}
    [result] = seen[RunEventType.TOOL_CALL_RESULT]
    assert result.data["status"] == "ok"
    # its result's id in the transcript, as any tool's (``conversation.result_id``)
    assert result.message_id == result_id(ran.conversation, ref), result
    assert ("query_result", "ok") in counted, counted  # counted as any call
    [steps] = ran.steps.values()
    assert steps == ["sales_lines", "query_result"], steps
    # the next turn is told the step (memory off: the run store's earlier turns)
    noted = await chats.steps_of(_runtime(agent), next(iter(ran.steps)))
    assert noted is not None and any(s.startswith("query_result(") for s in noted), noted
    assert all(e.type is not RunEventType.INTERRUPT for e in events)  # nothing asked


@pytest.mark.parametrize("framework", FAMILIES)
async def test_a_reader_that_answers_an_error_failed(
    memory_harness: Harness, memory_service: FakeMemoryService, framework: str, tmp_path: Path
) -> None:
    """A query of a kept result that does not run answers an ``Error``: a failed call on the
    stream, on the trajectory and in memory's record of it."""
    wrong = {"file_path": LINES_KEPT, "sql": "SELECT no_such_column FROM result"}
    plan: list[Any] = [("sales_lines", {}), ("query_result", wrong)]
    target, own = await _built(memory_harness, framework, tmp_path, plan)
    ran = _Ran()
    agent = arm(memory_harness.wrap(target, id=f"fails-{framework}", hooks=[ran]), own)
    events = [e async for e in agent.stream("q", user="u1", thread="t")]
    [result] = _of(events, "query_result")[RunEventType.TOOL_CALL_RESULT]
    assert result.data["status"] == "error", result
    [outcomes] = ran.outcomes.values()
    assert [o.status for o in outcomes if o.tool == "query_result"] == [ToolStatus.ERROR]
    await memory_harness.writes.drain()
    recorded = [c.body for c in memory_service.named("record_tool")]
    assert [r["status"] for r in recorded if r["tool"] == "query_result"] == ["error"], recorded


@pytest.mark.parametrize("framework", FAMILIES)
async def test_the_same_read_twice_is_two_calls(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    page = {"file_path": LINES_KEPT}
    plan: list[Any] = [("sales_lines", {}), ("read_file", page), ("read_file", page)]
    target, own = await _built(harness, framework, tmp_path, plan)
    ran = _Ran()
    agent = arm(harness.wrap(target, id=f"twice-{framework}", hooks=[ran]), own)
    events = [e async for e in agent.stream("q", user="u", thread="t")]
    [steps] = ran.steps.values()
    assert steps == ["sales_lines", "read_file", "read_file"], steps
    started = _of(events, "read_file")[RunEventType.TOOL_CALL_START]
    assert len({e.tool_call_id for e in started}) == 2, started
    # each the model's own id of its call, as its framework gives it (not one the run made)
    assert not any(e.tool_call_id.startswith("run_") for e in started), started


async def test_a_graph_built_by_hand_reads_with_the_harness_reader_once(
    harness: Harness, tmp_path: Path
) -> None:
    """A graph built by hand binds the harness's ``read_file`` (``h.harness_tools()``): a read
    of a path the run does not keep is still the harness's call, answered once — not run again
    by the tool node as a tool of the graph's own, reported twice."""
    plan: list[Any] = [("sales_lines", {}), ("read_file", {"file_path": "/large_tool_results/x"})]
    target, own = await _built(harness, "graph", tmp_path, plan)
    ran = _Ran()
    agent = arm(harness.wrap(target, id="hand-read", hooks=[ran]), own)
    events = [e async for e in agent.stream("q", user="u", thread="t")]
    seen = _of(events, "read_file")
    assert [len(v) for v in seen.values()] == [1, 1, 1, 1], seen
    assert seen[RunEventType.TOOL_CALL_RESULT][0].data["status"] == "error"
    [steps] = ran.steps.values()
    assert steps == ["sales_lines", "read_file"], steps


def _runtime(agent: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(agent=agent, tenant="default")


async def test_a_reader_run_as_a_langchain_tool_inside_a_run_is_its_tool_call(
    harness: Harness,
) -> None:
    """A tool node holding the reader itself (``h.harness_tools()``) runs it inside a run: its
    answer, recorded as the run's step like any reader's — the same read made twice two calls,
    each with an id of its own though no framework names it."""
    from trellis.harness import middleware as ours

    async def reads(input: str, agent: Runtime) -> str:
        await ours.READERS["read_file"].ainvoke({"file_path": "/x"})
        return str(await ours.READERS["read_file"].ainvoke({"file_path": "/x"}))

    ran = _Ran()
    agent = harness.wrap(reads, id="reads-tool", hooks=[ran])
    events = [e async for e in agent.stream("q", user="u", thread="t")]
    [steps] = ran.steps.values()
    assert steps == ["read_file", "read_file"], steps
    [outcomes] = ran.outcomes.values()
    assert [o.status for o in outcomes] == [ToolStatus.ERROR] * 2  # "Error: File '/x' not found"
    seen = _of(events, "read_file")
    assert [len(v) for v in seen.values()] == [2, 2, 2, 2], seen
    assert len({e.tool_call_id for e in seen[RunEventType.TOOL_CALL_START]}) == 2
