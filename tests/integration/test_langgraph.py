"""LangGraph: real graphs (``create_agent`` and a hand-built ``StateGraph``) driven by a
scripted chat model. Deep Agents has its own file."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import pytest
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from tests.support.arm import native_tools
from tests.support.chat_model import ScriptedChatModel, StreamingChatModel
from tests.support.memory import MEMORY_TOOLS, FakeMemoryService, pushed
from trellis import Harness, current, middleware, tool
from trellis.contracts import ConfigurationError, Option, RunEventType, RunOutcome, RunStatus
from trellis.harness.adapters.langgraph import CONTEXT_MESSAGE_ID, PauseNotHeld
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.history import ASKED_WITH
from trellis.harness.identity import conversation_key

executed: list[str] = []


@tool(side_effects="read")
def stock(sku: str) -> int:
    """Units of a SKU in stock."""
    executed.append(f"stock:{sku}")
    return 7


@tool(side_effects="irreversible")
def order(sku: str, qty: int) -> str:
    """Order more of a SKU."""
    executed.append(f"order:{sku}:{qty}")
    return f"ordered {qty} {sku}"


@pytest.fixture(autouse=True)
def _reset() -> None:
    executed.clear()


async def agent_graph(harness: Harness, model: ScriptedChatModel, **kwargs: Any) -> Any:
    tools = await native_tools(harness, stock, order, framework="langgraph")
    return create_agent(model, tools=tools, system_prompt="You manage stock.", **kwargs)


async def test_a_create_agent_graph_runs_with_harness_tools(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7 units of a"])
    agent = harness.wrap(await agent_graph(harness, model), id="stock")
    result = await agent.run("how many a?", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "7 units of a"
    assert executed == ["stock:a"]


async def test_streaming_carries_text_and_tool_events(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7 units of a"])
    agent = harness.wrap(await agent_graph(harness, model), id="stock")
    events = [e async for e in agent.stream("how many a?", user="u1")]
    kinds = [e.type for e in events]
    assert kinds[0] is RunEventType.RUN_STARTED and kinds[-1] is RunEventType.RUN_FINISHED
    assert RunEventType.TOOL_CALL_RESULT in kinds
    text = "".join(
        e.data.get("delta", "") for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT
    )
    assert text == "7 units of a"


@pytest.mark.parametrize("blocks", [True, False], ids=["content-blocks", "strings"])
async def test_the_answer_streams_as_its_text_blocks_and_not_the_models_thinking(
    harness: Harness, blocks: bool
) -> None:
    """A model streaming content blocks (ChatAnthropic with tools or thinking, OpenAI's
    Responses API) streams its answer as plainly as one streaming strings: each text block's
    text is a text delta as it comes; the thinking it reasons in first is not the answer."""
    model = StreamingChatModel(
        turns=[("stock", {"sku": "a"}), "7 units of a"],
        blocks=blocks,
        thinking="They want stock." if blocks else "",
    )
    agent = harness.wrap(await agent_graph(harness, model), id="stock")
    events = [e async for e in agent.stream("how many a?", user="u1")]
    deltas = [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert deltas == ["7 unit", "s of a"]
    assert events[-1].data["result"] == "7 units of a" and executed == ["stock:a"]


async def test_with_a_checkpointer_an_approval_is_a_langgraph_interrupt(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("order", {"sku": "a", "qty": 5}), "ordered"])
    graph = await agent_graph(harness, model, checkpointer=InMemorySaver())
    agent = harness.wrap(graph, id="buyer")
    paused = await agent.run("order 5 a", user="u1", thread="t1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.args == {
        "sku": "a",
        "qty": 5,
    }
    thread = await harness.conversation(user="u1", thread="t1")
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread}})
    assert snapshot.interrupts  # LangGraph holds the pause itself
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "ordered"
    assert executed == ["order:a:5"]
    assert len(model.seen) == 2  # resumed in place: the model was not asked again


async def test_without_a_checkpointer_the_run_is_replayed_from_the_journal(
    harness: Harness,
) -> None:
    model = ScriptedChatModel(
        turns=[
            ("stock", {"sku": "a"}),
            ("order", {"sku": "a", "qty": 5}),
            ("stock", {"sku": "a"}),
            ("order", {"sku": "a", "qty": 5}),
            "ordered",
        ]
    )
    agent = harness.wrap(await agent_graph(harness, model), id="buyer")
    paused = await agent.run("top a up", user="u1")
    assert paused.interrupt is not None and executed == ["stock:a"]
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS
    assert executed == ["stock:a", "order:a:5"]  # the read was replayed, not re-run


class Draft(TypedDict):
    topic: str
    draft: NotRequired[str]
    verdict: NotRequired[str]


def write(state: Draft) -> Draft:
    return {"topic": state["topic"], "draft": f"about {state['topic']}"}


def own_question(state: Draft) -> Draft:
    return {"topic": state["topic"], "verdict": interrupt({"question": "Title?"})}


def bare_question(state: Draft) -> Draft:
    return {"topic": state["topic"], "verdict": interrupt("Title?")}


async def review(state: Draft) -> Draft:
    runtime = current()
    assert runtime is not None
    verdict = await runtime.ask(
        f"Publish the draft about {state['topic']}?",
        diff=("", state["topic"]),
        expects={"type": "string"},
    )
    return {"topic": state["topic"], "verdict": verdict}


def review_graph(checkpointer: Any = None) -> Any:
    graph = StateGraph(Draft)
    graph.add_node("write", write)
    graph.add_node("review", review)
    graph.add_edge(START, "write")
    graph.add_edge("write", "review")
    graph.add_edge("review", END)
    return graph.compile(checkpointer=checkpointer)


@pytest.mark.parametrize("checkpointer", [None, InMemorySaver()], ids=["replayed", "checkpointed"])
async def test_ask_inside_a_node_pauses_either_way(harness: Harness, checkpointer: Any) -> None:
    agent = harness.wrap(review_graph(checkpointer), id="editor")
    paused = await agent.run({"topic": "tides"}, user="u1", thread="t9")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.reason.value == "REVIEW" and paused.interrupt.ui == "diff"
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="ship it", reviewer="u1"
    )
    assert done.status is RunStatus.SUCCESS


async def test_a_graphs_own_interrupt_is_resumed_with_the_raw_answer(harness: Harness) -> None:
    graph = StateGraph(Draft)
    graph.add_node("ask", own_question)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    agent = harness.wrap(graph.compile(checkpointer=InMemorySaver()), id="titler")
    paused = await agent.run({"topic": "x"}, user="u1", thread="t2")
    assert paused.interrupt is not None and paused.interrupt.question == "Title?"
    await agent.resume(paused.interrupt.interrupt_id, "answer", answer="Tides", reviewer="u1")
    record = await harness.runs.get(paused.run_id)
    assert record is not None and record.status is RunStatus.SUCCESS


async def test_a_graphs_own_interrupt_needs_a_checkpointer(harness: Harness) -> None:
    graph = StateGraph(Draft)
    graph.add_node("ask", bare_question)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    result = await harness.wrap(graph.compile(), id="t").run({"topic": "x"}, user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert "checkpointer" in result.error.message


async def test_the_memory_context_comes_with_the_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    model = ScriptedChatModel(turns=["you prefer email"])
    graph = create_agent(model, tools=[], system_prompt="You help.")
    await memory_harness.wrap(graph, id="helper").run("how to reach me?", user="u1")
    sent = model.seen[0]
    # after the history a prompt cache keeps (audit K1): the question's first part
    assert [m.type for m in sent] == ["system", "human"]
    assert sent[1].content == [
        {"type": "text", "text": ASKED_WITH.format(context=pushed(memory_service.context_text))},
        {"type": "text", "text": "how to reach me?"},
    ]


async def test_a_checkpointed_thread_keeps_the_conversation_and_no_note(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The graph's checkpointer keeps what it keeps alone, the conversation: the run's note is
    sent with each model call, with the question it is the note of, and never stored — the
    earlier question is sent as it was asked, and memory is asked for no conversation the
    checkpointer already holds."""
    from trellis.harness import history

    monkeypatch.setattr(history, "IN_RAM", {})  # the checkpointer taken as durable
    model = ScriptedChatModel(turns=["first", "second"])
    graph = create_agent(model, tools=[], system_prompt="You help.", checkpointer=InMemorySaver())
    agent = memory_harness.wrap(graph, id="helper")
    for question in ("one?", "two?"):
        assert (await agent.run(question, user="u1", thread="th")).status is RunStatus.SUCCESS
    thread = await memory_harness.conversation(user="u1", thread="th")
    state = await graph.aget_state({"configurable": {"thread_id": thread}})
    kept = [(m.type, m.content) for m in state.values["messages"]]
    assert kept == [("human", "one?"), ("ai", "first"), ("human", "two?"), ("ai", "second")]
    told = {"type": "text", "text": ASKED_WITH.format(context=pushed(memory_service.context_text))}
    assert [(m.type, m.content) for m in model.seen[1][1:]] == [
        ("human", "one?"),
        ("ai", "first"),
        ("human", [told, {"type": "text", "text": "two?"}]),
    ]
    assert [c.body["window"] for c in memory_service.named("context")] == [False, False]


async def test_a_note_an_older_checkpoint_kept_is_never_sent(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread checkpointed by an older harness keeps the note it was given in its input (a
    system message of id ``CONTEXT_MESSAGE_ID``): left out of every later request, the run's
    own sent with its question instead."""
    from langchain_core.messages import SystemMessage

    from trellis.harness import history

    monkeypatch.setattr(history, "IN_RAM", {})  # the checkpointer taken as durable
    model = ScriptedChatModel(turns=["first", "second"])
    graph = create_agent(model, tools=[], system_prompt="You help.", checkpointer=InMemorySaver())
    agent = memory_harness.wrap(graph, id="helper")
    assert (await agent.run("one?", user="u1", thread="th")).status is RunStatus.SUCCESS
    thread = await memory_harness.conversation(user="u1", thread="th")
    config: Any = {"configurable": {"thread_id": thread}}
    older = SystemMessage(content="an older note", id=CONTEXT_MESSAGE_ID)
    await graph.aupdate_state(config, {"messages": [older]})
    assert (await agent.run("two?", user="u1", thread="th")).status is RunStatus.SUCCESS
    told = {"type": "text", "text": ASKED_WITH.format(context=pushed(memory_service.context_text))}
    assert [(m.type, m.content) for m in model.seen[1][1:]] == [
        ("human", "one?"),
        ("ai", "first"),
        ("human", [told, {"type": "text", "text": "two?"}]),
    ]


async def test_memory_tools_are_built_in_with_h_tools(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    tools = await native_tools(memory_harness, stock, framework="langgraph", without={"runs"})
    assert [t.name for t in tools] == ["stock", *MEMORY_TOOLS]
    model = ScriptedChatModel(
        turns=[("memory_search", {"query": "x"}), ("stock", {"sku": "a"}), "found"]
    )
    graph = create_agent(model, tools=tools)
    result = await memory_harness.wrap(graph, id="m").run("x", user="u1")
    assert result.answer == "found"
    [call] = memory_service.named("call_agent_tool")  # no thread: the agent's search only
    assert call.path["name"] == "memory_search" and call.body["args"] == {"query": "x"}
    await memory_harness.writes.drain()
    # the graph's harness tools are recorded like any agent's
    assert [c.body["tool"] for c in memory_service.named("record_tool")] == ["stock"]


async def test_a_graph_built_by_hand_pulls_from_memory_with_memory_tools(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """``h.memory_tools()`` is the memory block of a graph you build yourself: its tools in
    the graph's ``ToolNode`` call the service in the run's scope, next to the graph's own
    tools, which the harness governs and records as it finds them."""
    from langchain_core.tools import tool as langchain_tool
    from langgraph.graph import MessagesState
    from langgraph.prebuilt import ToolNode, tools_condition

    @langchain_tool
    def shelf(sku: str) -> str:
        """Where a SKU is shelved."""
        return f"{sku}: aisle 4"

    shelf.metadata = {"side_effects": "read"}

    tools = [shelf, *await memory_harness.memory_tools()]
    assert [t.name for t in tools] == ["shelf", *MEMORY_TOOLS]
    model = ScriptedChatModel(
        turns=[("memory_search", {"query": "x"}), ("shelf", {"sku": "a"}), "aisle 4"]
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
    agent = memory_harness.wrap(graph.compile(), id="by-hand")
    result = await agent.run("where is a?", user="u1", thread="t1")
    assert result.answer == "aisle 4"
    # the model's own search (the harness reads the user's newest messages by time first)
    [pulled] = memory_service.agent_tool_calls()
    assert pulled.path["name"] == "memory_search"
    assert pulled.scope["user_id"] == "u1" and pulled.scope["agent_run_id"] == result.run_id
    await memory_harness.writes.drain()
    assert [c.body["tool"] for c in memory_service.named("record_tool")] == ["shelf"]


async def test_two_graphs_may_each_have_a_tool_of_the_same_name(harness: Harness) -> None:
    """A graph's agent knows only the tools its graph was built with, so a second graph with
    another ``lookup`` is no clash."""

    @tool(side_effects="read", name="lookup")
    def lookup_stock(sku: str) -> str:
        """Look a SKU up in stock."""
        executed.append(f"stock:{sku}")
        return "7 in stock"

    @tool(side_effects="read", name="lookup")
    def lookup_price(sku: str) -> str:
        """Look a SKU's price up."""
        executed.append(f"price:{sku}")
        return "$3"

    graphs = []
    for fn, answer in ((lookup_stock, "7"), (lookup_price, "$3")):
        model = ScriptedChatModel(turns=[("lookup", {"sku": "a"}), answer])
        graphs.append(
            create_agent(model, tools=await native_tools(harness, fn, framework="langgraph"))
        )
    stock_agent = harness.wrap(graphs[0], id="stock-lookup")
    price_agent = harness.wrap(graphs[1], id="price-lookup")
    assert (await stock_agent.run("a?", user="u1")).answer == "7"
    assert (await price_agent.run("a?", user="u1")).answer == "$3"
    assert executed == ["stock:a", "price:a"]


# --------------------------------------------------------------------------- another process
def elsewhere(harness: Harness) -> Harness:
    """Another process on the same run store: a worker, a replica (its own InMemorySaver)."""
    other = Harness()
    other.runs = harness.runs
    return other


async def test_a_lost_checkpoint_answers_a_harness_approval_from_the_journal(
    harness: Harness,
) -> None:
    """Paused with an InMemorySaver, resumed by another process: the pause is not in its
    checkpointer, so the graph runs again from its input and the journal holds the approval —
    the call runs once, not asked about again."""
    turns = [("order", {"sku": "A", "qty": 2}), "ordered"]
    first = harness.wrap(
        await agent_graph(
            harness, ScriptedChatModel(turns=list(turns)), checkpointer=InMemorySaver()
        ),
        id="buyer",
    )
    paused = await first.run("order 2 A", user="u1", thread="t-lost")
    assert paused.interrupt is not None and executed == []
    other = elsewhere(harness)
    second = other.wrap(
        await agent_graph(
            other, ScriptedChatModel(turns=list(turns)), checkpointer=InMemorySaver()
        ),
        id="buyer",
    )
    done = await second.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS and done.answer == "ordered", done.interrupt
    assert executed == ["order:A:2"]


async def test_a_lost_checkpoint_fails_a_graphs_own_pause(harness: Harness) -> None:
    def titled() -> Any:
        graph = StateGraph(Draft)
        graph.add_node("ask", own_question)
        graph.add_edge(START, "ask")
        graph.add_edge("ask", END)
        return graph.compile(checkpointer=InMemorySaver())

    paused = await harness.wrap(titled(), id="titler").run({"topic": "x"}, user="u1", thread="t3")
    assert paused.interrupt is not None
    other = elsewhere(harness)
    failed = await other.wrap(titled(), id="titler").resume(
        paused.interrupt.interrupt_id, "answer", answer="Tides", reviewer="u1"
    )
    assert failed.status is RunStatus.ERROR and failed.error is not None
    assert "no longer holds the pause" in failed.error.message


@pytest.mark.parametrize("deep", [False, True], ids=["create_agent", "deep_agent"])
async def test_a_frameworks_approval_held_in_memory_fails_its_resume_elsewhere_saying_how(
    harness: Harness, deep: bool
) -> None:
    """LangChain's approval middleware (Deep Agents' ``interrupt_on``) on an ``InMemorySaver``:
    its pending approval is the saver's, in the process that paused. Resumed by another
    process, the run fails with a typed error (``PauseNotHeld``) saying the framework held it
    in memory and how to make it durable."""
    from deepagents import create_deep_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware

    async def gated(h: Harness) -> Any:
        model = ScriptedChatModel(turns=[("order", {"sku": "A", "qty": 2}), "ordered"])
        tools = await native_tools(h, order, framework="deepagents" if deep else "langgraph")
        if deep:
            return create_deep_agent(
                model=model, tools=tools, interrupt_on={"order": True}, checkpointer=InMemorySaver()
            )
        gate = HumanInTheLoopMiddleware(interrupt_on={"order": True})
        return create_agent(model, tools=tools, middleware=[gate], checkpointer=InMemorySaver())

    paused = await harness.wrap(await gated(harness), id="buyer").run("order", user="u", thread="t")
    assert paused.interrupt is not None
    other = elsewhere(harness)
    failed = await other.wrap(await gated(other), id="buyer").resume(
        paused.interrupt.interrupt_id, "approve", reviewer="lead"
    )
    assert failed.status is RunStatus.ERROR and failed.error is not None
    assert failed.error.code == PauseNotHeld.code
    said = failed.error.message
    assert "held in memory" in said and "shared durable checkpointer" in said, said


# --------------------------------------------------------------------------- a graph's own interrupt


class Picked(TypedDict):
    topic: str
    picked: NotRequired[Any]


def asking_graph(value: Any) -> Any:
    """A hand-built graph whose node asks with ``interrupt(value)``, checkpointed."""

    def ask(state: Picked) -> Picked:
        return {"topic": state["topic"], "picked": interrupt(value)}

    graph = StateGraph(Picked)
    graph.add_node("ask", ask)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    return graph.compile(checkpointer=InMemorySaver())


def picked(graph: Any, thread: str) -> Any:
    """What the node got, on user ``u1``'s conversation ``thread`` (the default tenant's)."""
    key = conversation_key(LOCAL_TENANT, "u1", thread)
    return graph.get_state({"configurable": {"thread_id": key}}).values["picked"]


async def test_a_graphs_interrupt_offers_labelled_options_and_several_picks(
    harness: Harness,
) -> None:
    value = {
        "question": "Which plans?",
        "options": [{"value": "a", "label": "Plan A", "description": "small"}, "b"],
        "multiple": True,
        "assignee": "role:sales",
    }
    graph = asking_graph(value)
    agent = harness.wrap(graph, id="plans")
    paused = await agent.run({"topic": "x"}, user="u1", thread="g1")
    asked = paused.interrupt
    assert asked is not None and asked.reason.value == "CHOICE" and asked.ui == "choice"
    assert asked.option_values == ["a", "b"] and asked.multiple
    assert asked.options[0] == Option(value="a", label="Plan A", description="small")
    assert asked.assignee == "role:sales" and asked.payload == value
    with pytest.raises(ConfigurationError, match="not among the options"):
        await agent.resume(asked.interrupt_id, "answer", answer=["a", "z"], reviewer="u1")
    done = await agent.resume(asked.interrupt_id, "answer", answer=["a", "b"], reviewer="u1")
    assert done.status is RunStatus.SUCCESS
    # Command(resume=answer): the node got the answer as given
    assert picked(graph, "g1") == ["a", "b"]


async def test_a_graphs_interrupt_asks_for_a_form_its_expects_describes(harness: Harness) -> None:
    form = {
        "type": "object",
        "properties": {"street": {"type": "string"}, "zip": {"type": "integer"}},
        "required": ["street", "zip"],
    }
    value = {
        "question": "Where to?",
        "expects": form,
        "ui_schema": {"street": {"ui:widget": "textarea"}},
    }
    graph = asking_graph(value)
    agent = harness.wrap(graph, id="shipping")
    paused = await agent.run({"topic": "x"}, user="u1", thread="g2")
    asked = paused.interrupt
    assert asked is not None and asked.ui == "form" and asked.expects == form
    assert asked.ui_schema == {"street": {"ui:widget": "textarea"}}
    with pytest.raises(ConfigurationError, match="does not fit"):
        await agent.resume(asked.interrupt_id, "answer", answer={"street": "x"}, reviewer="u1")
    address = {"street": "Main 1", "zip": 10115}
    done = await agent.resume(asked.interrupt_id, "answer", answer=address, reviewer="u1")
    assert done.status is RunStatus.SUCCESS and picked(graph, "g2") == address


async def test_a_graphs_interrupt_names_its_own_screen(harness: Harness) -> None:
    value = {"question": "Review?", "component": "draft-review", "props": {"draft": 3}}
    graph = asking_graph(value)
    agent = harness.wrap(graph, id="screens")
    paused = await agent.run({"topic": "x"}, user="u1", thread="g3")
    asked = paused.interrupt
    assert asked is not None
    assert (asked.component, asked.props) == ("draft-review", {"draft": 3})
    done = await agent.resume(asked.interrupt_id, "answer", answer={"ok": True}, reviewer="u1")
    assert done.status is RunStatus.SUCCESS and picked(graph, "g3") == {"ok": True}


@pytest.mark.parametrize(
    ("value", "why"),
    [
        ({"question": "Which?", "props": {"a": 1}}, "props are a component's"),
        ({"question": "Which?", "options": "a,b"}, "options are not a list"),
        ({"question": "Which?", "options": [{"label": "no value"}]}, "an option that is not one"),
        ({"question": "Which?", "expects": {"type": 3}}, "not a valid JSON Schema"),
    ],
)
async def test_a_graphs_interrupt_that_cannot_be_asked_fails_the_run_saying_why(
    harness: Harness, value: dict[str, Any], why: str
) -> None:
    result = await harness.wrap(asking_graph(value), id="bad").run({"topic": "x"}, user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert re.search(why, result.error.message), result.error.message


@pytest.mark.parametrize("durable", [False, True], ids=["in_ram", "durable"])
async def test_a_checkpointer_kept_in_ram_leaves_memorys_window_on(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    monkeypatch: pytest.MonkeyPatch,
    durable: bool,
) -> None:
    """An ``InMemorySaver`` loses the thread on a restart: memory's window keeps it. A durable
    checkpointer (here: the RAM-only registry emptied) keeps the thread itself: no window."""
    from trellis.harness import history

    if durable:
        monkeypatch.setattr(history, "IN_RAM", {})
    model = ScriptedChatModel(turns=["hello"])
    graph = await agent_graph(memory_harness, model, checkpointer=InMemorySaver())
    agent = memory_harness.wrap(graph, id=f"saver_{durable}")
    await agent.run("hi", user="u1")
    assert memory_service.named("context")[-1].body.get("window") is not durable


def _said_in(seen: list[Any], text: str) -> int:
    """How many times ``text`` reaches the model in one request (``seen``: its messages)."""
    return sum(str(m.content).count(text) for m in seen)


async def _two_turns(harness: Harness, *, lost: bool = False, id: str) -> list[Any]:
    """Two turns of one thread on a graph with the harness's middleware and an
    ``InMemorySaver`` (``lost``: emptied between them, as a restarted worker's is); what the
    second turn's model call was sent."""
    saver = InMemorySaver()
    model = ScriptedChatModel(turns=["Ada's locker is 4242.", "Still 4242."])
    agent = harness.wrap(create_agent(model, middleware=middleware(), checkpointer=saver), id=id)
    await agent.run("Ada's locker?", user="u1", thread=id)
    await harness.writes.drain()
    if lost:
        for kept in (saver.storage, saver.writes, saver.blobs):
            kept.clear()
    result = await agent.run("And now?", user="u1", thread=id)
    assert result.status is RunStatus.SUCCESS, result.error
    return model.seen[-1]


async def test_an_in_ram_checkpointer_holding_the_thread_is_sent_the_conversation_once(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """An ``InMemorySaver`` that holds the thread up to its newest turn replays it: memory's
    rendered window would say the same turns again. It is left out — the request is smaller —
    and the turns are sent once, as the checkpointer replays them."""
    seen = await _two_turns(memory_harness, id="held")
    assert memory_service.named("context")[-1].body.get("window") is False
    assert _said_in(seen, "Ada's locker is 4242.") == 1


async def test_an_in_ram_checkpointer_behind_the_thread_keeps_memorys_window(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """A saver that lacks the thread's newest turn — a worker restarted (its saver empty) —
    gets memory's window as before (another replica's turn: the test after)."""
    seen = await _two_turns(memory_harness, lost=True, id="lost")
    assert memory_service.named("context")[-1].body.get("window") is not False
    assert _said_in(seen, "Ada's locker is 4242.") == 1  # memory's copy, alone


async def test_an_in_ram_checkpointer_missing_a_turn_answered_elsewhere_keeps_memorys_window(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another replica answered the thread's first turn: this process's saver holds the later
    ones, its newest among them, but not that one — memory's window stays on."""
    from trellis.harness.adapters.langgraph import LangGraphAdapter

    model = ScriptedChatModel(turns=["Ada's locker is 4242.", "Noted.", "Still 4242."])
    agent = memory_harness.wrap(
        create_agent(model, middleware=middleware(), checkpointer=InMemorySaver()), id="gap"
    )
    first = await agent.run("Ada's locker?", user="u1", thread="gap")
    await agent.run("Thanks.", user="u1", thread="gap")
    await memory_harness.writes.drain()
    holds = LangGraphAdapter.held_runs

    async def elsewhere(self: Any, target: Any, runtime: Any) -> frozenset[str]:
        return await holds(self, target, runtime) - {first.run_id}

    monkeypatch.setattr(LangGraphAdapter, "held_runs", elsewhere)
    await agent.run("And now?", user="u1", thread="gap")
    assert memory_service.named("context")[-1].body.get("window") is not False


async def test_a_checkpointer_that_cannot_be_read_keeps_memorys_window_and_says_so(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the saver holds could not be read: memory's window stays on (the model reads the
    conversation, at worst twice), and the run says why in a warning."""
    from trellis.harness.adapters.langgraph import LangGraphAdapter

    model = ScriptedChatModel(turns=["Ada's locker is 4242.", "Still 4242."])
    graph = create_agent(model, middleware=middleware(), checkpointer=InMemorySaver())
    agent = memory_harness.wrap(graph, id="unread")
    await agent.run("Ada's locker?", user="u1", thread="unread")
    await memory_harness.writes.drain()

    async def broken(self: Any, target: Any, runtime: Any) -> frozenset[str]:
        raise OSError("the saver is closed")

    monkeypatch.setattr(LangGraphAdapter, "held_runs", broken)
    events = [e async for e in agent.stream("And now?", user="u1", thread="unread")]
    assert memory_service.named("context")[-1].body.get("window") is not False
    warned = [e.data["message"] for e in events if e.data.get("code") == "earlier_turns"]
    assert warned and "the saver is closed" in warned[0]


async def test_a_graph_with_no_checkpointer_of_its_own_holds_no_run() -> None:
    from trellis.harness.adapters.langgraph import LangGraphAdapter

    graph = create_agent(ScriptedChatModel(turns=["hi"]), middleware=middleware())
    assert await LangGraphAdapter(graph).held_runs(graph, None) == frozenset()


async def test_leaving_out_the_window_a_checkpointer_replays_makes_the_request_smaller(
    memory_harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request of a turn whose saver holds the thread, against the same turn with
    memory's window given as well (the saver taken as holding nothing)."""
    from langchain_core.messages.utils import count_tokens_approximately

    from trellis.harness.adapters.langgraph import LangGraphAdapter

    once = await _two_turns(memory_harness, id="once")

    async def nothing(self: Any, target: Any, runtime: Any) -> frozenset[str]:
        return frozenset()

    monkeypatch.setattr(LangGraphAdapter, "held_runs", nothing)
    twice = await _two_turns(memory_harness, id="twice")
    assert _said_in(twice, "Ada's locker is 4242.") == 2
    assert count_tokens_approximately(once) < count_tokens_approximately(twice)


async def test_the_graphs_context_and_durability_pass_through(harness: Harness) -> None:
    from dataclasses import dataclass

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.runtime import Runtime as GraphRuntime

    @dataclass
    class Ctx:
        tier: str

    class State(TypedDict):
        seen: NotRequired[str]

    async def look(state: State, runtime: GraphRuntime[Ctx]) -> dict[str, Any]:
        return {"seen": runtime.context.tier}

    graph = StateGraph(State, context_schema=Ctx)
    graph.add_node("look", look)
    graph.add_edge(START, "look")
    graph.add_edge("look", END)
    saver = InMemorySaver()
    agent = harness.wrap(graph.compile(checkpointer=saver), id="ctx")
    options = {"context": Ctx(tier="gold"), "durability": "exit", "recursion_limit": 5}
    result = await agent.run({}, user="u1", thread="t1", framework_options=options)
    assert result.status is RunStatus.SUCCESS, result.error
    thread = await harness.conversation(user="u1", thread="t1")
    state = await agent.target.aget_state({"configurable": {"thread_id": thread}})
    assert state.values == {"seen": "gold"}


def test_a_workers_run_of_a_run_checkpointed_graph_saves_each_step_before_the_next() -> None:
    """LangGraph saves a step's checkpoint beside the next step by default; a worker's run of
    a graph checkpointing into its run saves it first (``durability="sync"``), so a write is
    never made from a step no save holds. A run that names its own durability keeps it; a run
    in its caller's process, or a graph with a checkpointer of its own, is left as it is."""
    from types import SimpleNamespace

    from trellis.harness.adapters.langgraph import _run_arguments, checkpointing

    graph = checkpointing(create_agent(ScriptedChatModel(turns=["hi"]), middleware=middleware()))
    own = create_agent(ScriptedChatModel(turns=["hi"]), checkpointer=InMemorySaver())

    def runtime(worker: str | None, **options: Any) -> Any:
        return SimpleNamespace(worker_id=worker, framework_options=options)

    assert _run_arguments(runtime("w1"), graph) == {"durability": "sync"}  # type: ignore[arg-type]
    assert _run_arguments(runtime("w1", durability="exit"), graph) == {"durability": "exit"}  # type: ignore[arg-type]
    assert _run_arguments(runtime(None), graph) == {}  # type: ignore[arg-type]
    assert _run_arguments(runtime("w1"), own) == {}  # type: ignore[arg-type]


def _unanswered(messages: list[Any]) -> list[str]:
    """The tool calls of ``messages`` with no result straight after their message, as a
    provider checks them (Anthropic refuses such a request, OpenAI too)."""
    missing: list[str] = []
    for n, message in enumerate(messages):
        if message.type != "ai" or not message.tool_calls:
            continue
        after = {m.tool_call_id for m in messages[n + 1 : n + 1 + len(message.tool_calls)]
                 if m.type == "tool"}  # fmt: skip
        missing += [c["id"] for c in message.tool_calls if c["id"] not in after]
    return missing


@pytest.mark.parametrize("built", ["plain", "middleware", "deep"])
async def test_a_call_a_newer_message_stopped_is_answered_in_the_kept_thread(
    harness: Harness, built: str
) -> None:
    """A graph keeping its own thread (a checkpointer), its run stopped mid-call by a newer
    message (``mode="interrupt"``): the thread holds the model's call with no result, which a
    provider refuses — the next turn, and every turn after it, would fail. The next turn's
    request answers the stopped call, saying it did not finish; a Deep Agent answers it itself
    (its ``PatchToolCallsMiddleware``), and only it does."""
    import asyncio

    from deepagents import create_deep_agent
    from langchain_core.messages import ToolMessage

    from trellis.harness import snapshots
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE
    from trellis.harness.adapters.langgraph import STOPPED_CALL

    started = asyncio.Event()

    @tool(side_effects="read")
    async def slow_count(sku: str) -> int:
        """Units of a SKU, counted slowly."""
        started.set()
        await asyncio.sleep(5)
        return 7

    model = ScriptedChatModel(
        turns=[("slow_count", {"sku": "a"}), "10 stores", "I was counting a."]
    )
    if built == "plain":
        tools = await native_tools(harness, slow_count, framework="langgraph")
        graph = create_agent(model, tools=tools, checkpointer=InMemorySaver())
    else:
        build = create_agent if built == "middleware" else create_deep_agent
        graph = build(model, tools=[], middleware=middleware(), checkpointer=InMemorySaver())
        setattr(graph, TOOLS_ATTRIBUTE, [slow_count])
    agent = harness.wrap(graph, id="stopped")
    first = asyncio.create_task(agent.run("count a", user="u1", thread="th"))
    await asyncio.wait_for(started.wait(), 10)
    later = await agent.run("stop, how many stores?", user="u1", thread="th", mode="interrupt")
    assert (await first).status is RunStatus.CANCELLED
    assert later.status is RunStatus.SUCCESS, later.error
    after = await agent.run("what were you doing?", user="u1", thread="th")
    assert after.status is RunStatus.SUCCESS, after.error
    for sent in model.seen[1:]:
        assert not _unanswered(sent), [(m.type, m.content) for m in sent]
    [stopped] = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert stopped.status == "error" and "slow_count" in str(stopped.content), stopped
    ours = str(stopped.content) == STOPPED_CALL.format(tool="slow_count")
    assert ours is (built != "deep"), stopped.content
    # a call with no result has no value to be out of date: no turn is told to call it again
    mark = snapshots.EARLIER.format(tool="slow_count")
    for sent in model.seen[1:]:
        [told] = [str(m.content) for m in sent if isinstance(m, ToolMessage)]
        assert mark not in told, told


async def test_a_call_left_waiting_for_an_approval_is_answered_when_the_user_moves_on(
    harness: Harness,
) -> None:
    """A run paused on a call that asks for an approval, and the user writes again instead of
    answering: the kept thread's call gets its result in the new turn's request."""
    from trellis.harness.adapters.langgraph import STOPPED_CALL

    model = ScriptedChatModel(turns=[("order", {"sku": "a", "qty": 5}), "7 units of a"])
    graph = await agent_graph(harness, model, checkpointer=InMemorySaver())
    agent = harness.wrap(graph, id="buyer")
    assert (await agent.run("order 5 a", user="u1", thread="t1")).status is RunStatus.PAUSED
    later = await agent.run("no, how many a?", user="u1", thread="t1")
    assert later.status is RunStatus.SUCCESS, later.error
    assert not _unanswered(model.seen[1]), [(m.type, m.content) for m in model.seen[1]]
    assert STOPPED_CALL.format(tool="order") in [m.content for m in model.seen[1]]
    assert executed == []


async def test_a_graphs_own_tool_named_execute_is_its_tool_not_deep_agents_idle_one(
    harness: Harness,
) -> None:
    """A tool of the graph's own named ``execute`` (here a ``BaseTool`` subclass: no function
    to read a Deep Agents backend from) runs commands: it is one of the run's tools, governed
    as any other, not left out as Deep Agents' ``execute`` on a backend that runs none."""
    from langchain_core.tools import ArgsSchema, BaseTool
    from pydantic import BaseModel

    class Command(BaseModel):
        command: str

    class Shell(BaseTool):
        name: str = "execute"
        description: str = "Run a shell command."
        args_schema: ArgsSchema | None = Command

        def _run(self, command: str) -> str:
            executed.append(f"execute:{command}")
            return f"ran {command}"

    run = ("execute", {"command": "ls"})
    model = ScriptedChatModel(turns=[run, run, "listed"])  # replayed from the journal
    graph = create_agent(model, tools=[Shell()])
    agent = harness.wrap(graph, id="shell")
    assert "execute" in {s.name for s in await agent.adapter.native(graph)}
    paused = await agent.run("list the files", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    assert executed == []
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "listed", done.error
    assert executed == ["execute:ls"]


#: A fresh interpreter, as a worker that resumes an old checkpoint is: the graph it runs is
#: built there by the app's code, never read back from the checkpoint.
FRESH_PROCESS = """
import sys
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware
from tests.support.chat_model import ScriptedChatModel
from trellis.harness.adapters.langgraph import checkpointing

AUTOMATIC = "trellis.harness.automatic"
model = ScriptedChatModel(turns=["hi"])
# a team's own planning alone: no planning of the harness's, nothing to step aside
theirs = create_agent(model, middleware=[TodoListMiddleware()])
print("plain", AUTOMATIC in sys.modules, checkpointing(theirs) is theirs)

from trellis import middleware

team = TodoListMiddleware()
harness = middleware()
ours = [m for m in harness if type(m).__name__ == "Planning"]
both = create_agent(model, middleware=[*harness, team])
print("built", AUTOMATIC in sys.modules, [m.aside for m in ours])
checkpointing(both)
print("aside", [m.aside for m in ours])
"""


def test_a_fresh_process_steps_the_harness_planning_aside_beside_a_teams_own() -> None:
    """``checkpointing`` reads ``trellis.harness.automatic`` from ``sys.modules`` only: a graph
    with the harness's planning (``middleware()``) holds a ``Planning``, whose class is that
    module's, so building it loaded the module — in a fresh process too. A graph without it
    has nothing to step aside, the module loaded or not."""
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, "-c", FRESH_PROCESS], cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True, timeout=120,
        check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    lines = dict(line.split(" ", 1) for line in done.stdout.splitlines())
    # the module never imported (a fresh worker, a graph of no planning of ours): read as
    # absent, and the graph runs as it is
    assert lines["plain"] == "False True", lines
    assert lines["built"] == "True [False]", lines  # middleware() loaded the module
    assert lines["aside"] == "[True]", lines  # and its planning stepped aside for the team's


@pytest.mark.parametrize("said", [True, False], ids=["text", "no-text"])
async def test_a_graph_stopped_at_its_recursion_limit_ends_partial_with_what_it_said(
    harness: Harness, said: bool
) -> None:
    """A graph without the harness's middleware that reaches LangGraph's recursion limit
    (``GraphRecursionError``) ends as a run its framework's own limit stopped ends on every
    adapter: ``PARTIAL``, its answer the last text its model wrote in the turn (none: no
    answer), the limit said as a ``step_limit`` warning and the budget's — never LangGraph's
    bare error."""
    from langchain_core.messages import AIMessage

    looking = AIMessage(
        content="Checking the stock." if said else "",
        tool_calls=[{"name": "stock", "args": {"sku": "a"}, "id": "c"}],
    )
    model = ScriptedChatModel(turns=[looking] * 10)
    tools = await native_tools(harness, stock, framework="langgraph")
    agent = harness.wrap(
        create_agent(model, tools=tools), id="looping", framework_options={"recursion_limit": 4}
    )
    events = [e async for e in agent.stream("how many a?", user="u")]
    stopped = "the graph's recursion limit (4) was reached"
    warned = {e.data["code"]: e.data["message"] for e in events if e.data.get("code")}
    assert warned.get("step_limit") == f"stopped: {stopped}", warned
    assert stopped in warned.get("budget", ""), warned
    ended = events[-1]
    assert ended.outcome is RunOutcome.PARTIAL, ended
    assert ended.data.get("result") == ("Checking the stock." if said else None), ended.data
