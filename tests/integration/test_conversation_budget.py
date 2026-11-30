"""The conversation the memory service replays is sized for the request it goes into: a ReAct
agent with a known window asks the window with ``conversation_token_budget`` — what the window
leaves once the instructions, the offered tools, the question, the memory context and a reply's
room are in — and the turn under way never clears the replayed turn's results
(``middleware.ThisTurnsResults``)."""

from __future__ import annotations

import re
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from tests.support.models import ScriptedChat
from trellis import Harness, ReAct, tool
from trellis.harness.agent import CONVERSATION_TOKENS, REPLY_TOKENS, conversation_budget
from trellis.harness.clients.memory import context_budget
from trellis.harness.middleware import ThisTurnsResults, _cleared
from trellis.harness.react import CLEARED

SYSTEM = "You answer stock price questions."


@tool(side_effects="read")
def stock_quote(symbol: str) -> str:
    """The latest closing quote of a stock symbol.

    Args:
        symbol: the ticker, e.g. ACME
    """
    return "123.45"


@pytest.mark.asyncio
async def test_a_known_window_sizes_the_replayed_conversation(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    model = ScriptedChat(["Hello."])
    agent = arm(memory_harness.wrap(ReAct(SYSTEM, model, context_window=16_384), id="q"), [])
    await agent.run("What did ACME close at?", user="u1", thread="t1")
    [asked] = memory_service.named("context")
    budget = asked.body["conversation_token_budget"]
    room = int(16_384 * 0.95) - context_budget(16_384) - REPLY_TOKENS
    assert asked.body["window_format"] == "messages"
    assert room // 2 < budget < room  # less the instructions, the tools offered and the question


@pytest.mark.asyncio
async def test_an_unknown_window_leaves_the_budget_to_the_service(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    agent = arm(memory_harness.wrap(ReAct(SYSTEM, ScriptedChat(["Hi."])), id="q"), [])
    await agent.run("Hello?", user="u1", thread="t1")
    [asked] = memory_service.named("context")
    assert "conversation_token_budget" not in asked.body


def test_the_budget_is_what_the_window_leaves_within_the_services_bounds() -> None:
    assert conversation_budget(None, holds=10, context=2000) is None
    assert (
        conversation_budget(16_384, holds=500, context=2000)
        == int(16_384 * 0.95) - 500 - 2000 - REPLY_TOKENS
    )
    assert conversation_budget(2_000, holds=500, context=2000) == CONVERSATION_TOKENS[0]
    assert conversation_budget(10**8, holds=0, context=0) == CONVERSATION_TOKENS[1]


def test_where_a_react_graph_summarizes_is_read_from_its_metadata() -> None:
    from trellis.harness.adapters.base import summarized_at
    from trellis.harness.automatic import JournalBackend

    with_backend = ReAct(SYSTEM, ScriptedChat([]), context_window=32_000, backend=JournalBackend())
    assert summarized_at(with_backend) == 0.85  # Deep Agents' default trigger
    assert summarized_at(ReAct(SYSTEM, ScriptedChat([]), context_window=32_000)) is None
    small = ReAct(SYSTEM, ScriptedChat([]), context_window=8_000, backend=JournalBackend())
    assert summarized_at(small) is None  # too small for it: FitWindow owns the window
    # no window known (a model that says none): Deep Agents counts tokens, of no share
    assert summarized_at(ReAct(SYSTEM, ScriptedChat([]), backend=JournalBackend())) is None
    assert summarized_at(object()) is None  # not a graph ReAct built


@pytest.mark.asyncio
async def test_the_budget_counts_the_graphs_own_tools(harness: Harness) -> None:
    """Deep Agents' file, planning and helper tools are offered on every request, in no
    toolbox of the run: what the request holds counts them."""
    from types import SimpleNamespace

    from trellis.harness.automatic import JournalBackend

    plain = harness.wrap(ReAct(SYSTEM, ScriptedChat([]), context_window=200_000), id="plain")
    graph = ReAct(SYSTEM, ScriptedChat([]), context_window=200_000, backend=JournalBackend())
    files = harness.wrap(graph, id="files")
    runtime = SimpleNamespace(toolbox={}, native={}, task="Hi.", run_memory=None)
    room = plain.conversation_budget(runtime)  # type: ignore[arg-type]
    budget = files.conversation_budget(runtime)  # type: ignore[arg-type]
    assert room is not None and budget is not None
    assert room - budget > 3_000  # Deep Agents' file, planning and helper tools
    # a Deep Agents graph of the developer's own: no harness middleware holds them back either
    from deepagents import create_deep_agent
    from langchain.agents import create_agent

    model = ScriptedChat([])
    model.profile = {"max_input_tokens": 200_000}
    bare = harness.wrap(create_agent(model, tools=[]), id="bare")
    own = harness.wrap(create_deep_agent(model=model, tools=[]), id="own")
    room = bare.conversation_budget(runtime)  # type: ignore[arg-type]
    budget = own.conversation_budget(runtime)  # type: ignore[arg-type]
    assert room is not None and budget is not None and room - budget > 3_000


def _turns() -> list:
    earlier = [
        HumanMessage("What did ACME close at?"),
        AIMessage("", tool_calls=[{"id": "a1", "name": "stock_quote", "args": {"s": "A"}}]),
        ToolMessage("x" * 4000, tool_call_id="a1"),
        AIMessage("123.45"),
    ]
    now = [HumanMessage("And the tape?")]
    for n in range(4):
        now += [
            AIMessage("", tool_calls=[{"id": f"b{n}", "name": "tape", "args": {"p": n}}]),
            ToolMessage("y" * 400, tool_call_id=f"b{n}"),
        ]
    return earlier + now


def test_the_turn_under_way_clears_only_its_own_older_results() -> None:
    messages = _turns()
    ThisTurnsResults(trigger=500, keep=3, placeholder=CLEARED).apply(
        messages, count_tokens=count_tokens_approximately
    )
    results = [m.content for m in messages if isinstance(m, ToolMessage)]
    assert results[0] == "x" * 4000  # the replayed turn's result, kept
    assert results[2:] == ["y" * 400] * 3
    # the cleared one says where it is read again: a model is not shown its calls' ids
    assert results[1] == (
        "[result cleared to keep the context small: "
        'read_file(file_path="/large_tool_results/b0") reads it again]'
    )


def test_each_cleared_result_names_its_own_path() -> None:
    messages = _turns()
    ThisTurnsResults(trigger=100, keep=1, placeholder=CLEARED).apply(
        messages, count_tokens=count_tokens_approximately
    )
    cleared = [m.content for m in messages if isinstance(m, ToolMessage)][1:4]
    assert [re.findall(r'file_path="([^"]+)"', str(c)) for c in cleared] == [
        [f"/large_tool_results/b{n}"] for n in range(3)
    ]


def test_a_request_under_the_trigger_is_left_as_it_is() -> None:
    messages = _turns()
    ThisTurnsResults(trigger=100_000, keep=1).apply(
        messages, count_tokens=count_tokens_approximately
    )
    assert messages == _turns()


@pytest.mark.asyncio
async def test_with_a_summarization_after_it_a_turn_is_cleared_by_what_the_model_is_sent() -> None:
    """On ``ReAct`` with a backend, Deep Agents' summarization after the clearing keeps the turns
    it summarized in the graph's state and sends its summary in their place: the turn's older
    results are cleared past half the window of what the model is sent, not of the state's
    turns, every summarized message still where it was (the summarization cuts at its index)."""
    from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
    from langchain.agents.middleware import (
        AgentMiddleware,
        ContextEditingMiddleware,
        ModelRequest,
        ModelResponse,
    )
    from langchain_core.messages import add_notification_metadata

    from trellis.harness import react

    stack = react._middleware(
        max_steps=12,
        max_repeats=3,
        call_timeout=None,
        context_window=6_000,
        system_prompt=None,
        summarization=AgentMiddleware(),  # Deep Agents' in ReAct: after the clearing
    )
    [clearing] = [m for m in stack if isinstance(m, ContextEditingMiddleware)]
    older = [HumanMessage("an old question"), AIMessage("y" * 40_000)] * 2
    summary = add_notification_metadata(HumanMessage("SUMMARY"), source="summarization")
    summarized: Any = {"cutoff_index": len(older), "summary_message": summary, "file_path": None}

    async def cleared(size: int, event: Any = summarized) -> list[str]:
        now: list[Any] = [HumanMessage("And the tape?")]
        for n in range(5):
            call = {"id": f"b{n}", "name": "tape", "args": {}}
            now += [AIMessage("", tool_calls=[call]), ToolMessage("z" * size, tool_call_id=f"b{n}")]
        messages = [*older, *now]
        state: Any = {"messages": messages, SUMMARIZATION_EVENT_KEY: event}
        seen: list[ModelRequest[Any]] = []

        async def handler(r: ModelRequest[Any]) -> ModelResponse[Any]:
            seen.append(r)
            return ModelResponse(result=[AIMessage("ok")])

        given = ModelRequest(model=ScriptedChat([]), messages=messages, state=state)
        await clearing.awrap_model_call(given, handler)
        [out] = seen
        assert out.messages[: len(older)] == older
        return [m.tool_call_id for m in out.messages if _cleared(m)]

    assert await cleared(400) == []  # the summary and this turn: under half the window
    assert await cleared(4_000) == ["b0"]  # over it: the oldest, a tenth of the window freed
    assert await cleared(400, event=None) == ["b0", "b1"]  # no summary yet: the state is sent
