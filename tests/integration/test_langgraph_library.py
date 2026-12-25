"""LangGraph's own features, each run through the harness as the library gives it: a node's
``Command`` (``goto``, ``update``) and a ``Command`` as the run's input, ``Send`` branches,
sub-graphs, two interrupts in one step, a static breakpoint, retry, cache and timeout policies,
the recursion limit, the functional API, time travel, a store of the graph's own — and the tool
node's: what a tool is handed (``InjectedState``, ``InjectedStore``, ``ToolRuntime``), a tool
that returns a ``Command``, arguments that do not fit. Each test says what the library does and
what the harness still does around it: the calls recorded and governed, the run's events and
end, a pause, a cancel. (A tool's ``Command`` across a pause: ``test_tool_updates``; a tool
that raises: ``test_tool_errors_library``.)"""

from __future__ import annotations

import asyncio
import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, TypedDict, cast

import pytest
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool as lc_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph, add_messages
from langgraph.prebuilt import InjectedState, InjectedStore, ToolNode, ToolRuntime, tools_condition
from langgraph.store.memory import InMemoryStore
from langgraph.types import CachePolicy, Command, RetryPolicy, Send, TimeoutPolicy, interrupt
from pydantic import BaseModel, TypeAdapter, field_validator

from tests.support.chat_model import ScriptedChatModel, StreamingChatModel
from tests.support.memory import FakeMemoryService
from trellis import Harness, Hooks, current, tool
from trellis.contracts import ConfigurationError, Interrupt, RunEventType, RunStatus, ToolCall
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.middleware import RunCheckpointer
from trellis.harness.tools.bridge import MAX_REPEATS, STALLED

ran: list[str] = []


@pytest.fixture(autouse=True)
def _reset() -> None:
    ran.clear()


@tool(side_effects="read")
async def count(sku: str) -> int:
    """Count a SKU."""
    ran.append(f"count {sku}")
    await asyncio.sleep(0)
    return len(sku)


def results(events: list[Any]) -> list[tuple[str, str]]:
    """The tool calls a stream reported, in order: each tool's name and how it ended."""
    return [
        (e.data["tool"], e.data["status"])
        for e in events
        if e.type is RunEventType.TOOL_CALL_RESULT
    ]


def by_hand(model: Any, tools: list[Any], *, state: Any = MessagesState, **compile: Any) -> Any:
    """A graph built by hand: a model node, ``ToolNode(tools)``, ``tools_condition``."""
    bound = model.bind_tools(tools)

    async def think(state: Any) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke(state["messages"])]}

    graph = StateGraph(state)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(**compile)


async def state_of(harness: Harness, graph: Any, thread: str) -> dict[str, Any]:
    key = await harness.conversation(user="u", thread=thread)
    return (await graph.aget_state({"configurable": {"thread_id": key}})).values


def one_node(state: Any, node: Any, **compiled: Any) -> Any:
    """A graph of ``state`` whose one node is ``node``, compiled (``compiled``: its options)."""
    graph = StateGraph(state)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    return graph.compile(**compiled)


# ------------------------------------------------------------------ a node's Command, Send
class Route(TypedDict):
    topic: str
    path: NotRequired[Annotated[list[str], operator.add]]
    done: NotRequired[str]


def routed() -> Any:
    def triage(state: Route) -> Command[Any]:
        where = "urgent" if "fire" in state["topic"] else "routine"
        return Command(update={"path": ["triage"]}, goto=where)

    def urgent(state: Route) -> dict[str, Any]:
        return {"path": ["urgent"], "done": "paged"}

    def routine(state: Route) -> dict[str, Any]:
        return {"path": ["routine"], "done": "filed"}

    graph = StateGraph(Route)
    graph.add_node("triage", triage, destinations=("urgent", "routine"))
    graph.add_node("urgent", urgent)
    graph.add_node("routine", routine)
    graph.add_edge(START, "triage")
    return graph.compile(checkpointer=InMemorySaver())


async def test_a_nodes_command_updates_the_state_and_goes_where_it_says(harness: Harness) -> None:
    graph = routed()
    agent = harness.wrap(graph, id="triage")
    fire = await agent.run({"topic": "fire in bay 2"}, user="u", thread="fire")
    calm = await agent.run({"topic": "a new label"}, user="u", thread="calm")
    assert fire.status is RunStatus.SUCCESS and calm.status is RunStatus.SUCCESS
    assert (await state_of(harness, graph, "fire"))["path"] == ["triage", "urgent"]
    assert (await state_of(harness, graph, "calm"))["path"] == ["triage", "routine"]


async def test_a_command_as_the_runs_input_is_the_graphs_as_ainvoke_takes_it(
    harness: Harness,
) -> None:
    """A run's input may be LangGraph's ``Command`` (an ``update``, a ``goto``): the graph is
    given it as it is, and the thread ends as ``graph.ainvoke(Command(...))`` leaves one."""

    def given() -> Command[Any]:
        return Command(update={"topic": "a drill", "path": ["by hand"]}, goto="urgent")

    alone = routed()
    expected = await alone.ainvoke(given(), {"configurable": {"thread_id": "alone"}})
    assert "urgent" in expected["path"] and "by hand" in expected["path"]
    graph = routed()
    result = await harness.wrap(graph, id="triage").run(given(), user="u", thread="t")
    assert result.status is RunStatus.SUCCESS
    assert await state_of(harness, graph, "t") == expected


class Fan(TypedDict):
    skus: list[str]
    counted: Annotated[list[str], operator.add]
    answer: NotRequired[str]


def fan(state: Fan) -> list[Send]:
    return [Send("one", {"sku": sku}) for sku in state["skus"]]


async def test_send_branches_run_side_by_side_and_their_calls_are_the_runs(
    harness: Harness,
) -> None:
    """``Send`` runs one branch per item, at once; each branch's harness call is the run's own:
    governed, on its events, counted once."""

    async def one(state: Any) -> dict[str, Any]:
        runtime = current()
        assert runtime is not None
        await runtime.tools.use(count)
        found = await runtime.tools.call("count", sku=state["sku"])
        return {"counted": [f"{state['sku']}={found}"]}

    def gather(state: Fan) -> dict[str, Any]:
        return {"answer": ", ".join(sorted(state["counted"]))}

    graph = StateGraph(Fan)
    graph.add_node("one", one)
    graph.add_node("gather", gather)
    graph.add_conditional_edges(START, fan, ["one"])
    graph.add_edge("one", "gather")
    graph.add_edge("gather", END)
    compiled = graph.compile(checkpointer=InMemorySaver())
    agent = harness.wrap(compiled, id="fan")
    given = {"skus": ["a", "bb", "ccc"], "counted": []}
    events = [e async for e in agent.stream(given, user="u", thread="t")]
    assert sorted(ran) == ["count a", "count bb", "count ccc"]
    assert results(events) == [("count", "ok")] * 3
    assert events[-1].type is RunEventType.RUN_FINISHED and events[-1].error is None
    assert events[-1].data["spent"]["tool_calls"] == 3
    assert (await state_of(harness, compiled, "t"))["answer"] == "a=1, bb=2, ccc=3"


async def test_a_run_cancelled_inside_send_branches_stops_every_branch(harness: Harness) -> None:
    started = asyncio.Event()
    stopped: list[str] = []

    async def one(state: Any) -> None:
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            stopped.append(state["sku"])

    graph = StateGraph(Fan)
    graph.add_node("one", one)
    graph.add_conditional_edges(START, fan, ["one"])
    graph.add_edge("one", END)
    agent = harness.wrap(graph.compile(), id="fan")
    running = asyncio.ensure_future(agent.run({"skus": ["a", "b"], "counted": []}, user="u"))
    await asyncio.wait_for(started.wait(), 5)
    [record] = [r async for r in harness.runs.iterate(agent_id="fan")]
    await agent.cancel(record.run_id, reason="enough")
    result = await running
    assert result.status is RunStatus.CANCELLED
    assert sorted(stopped) == ["a", "b"]


# ------------------------------------------------------------------------------ sub-graphs
class Inner(TypedDict):
    topic: str
    title: NotRequired[str]


async def test_a_sub_graphs_interrupt_pauses_the_run_and_its_answer_reaches_the_sub_graph(
    harness: Harness,
) -> None:
    def ask(state: Inner) -> dict[str, Any]:
        return {"title": interrupt({"question": f"Title for {state['topic']}?"})}

    inner = StateGraph(Inner)
    inner.add_node("ask", ask)
    inner.add_edge(START, "ask")
    inner.add_edge("ask", END)

    def close(state: Inner) -> dict[str, Any]:
        return {"title": f"{state.get('title')}!"}

    outer = StateGraph(Inner)
    outer.add_node("inner", inner.compile())
    outer.add_node("close", close)
    outer.add_edge(START, "inner")
    outer.add_edge("inner", "close")
    outer.add_edge("close", END)
    graph = outer.compile(checkpointer=InMemorySaver())
    agent = harness.wrap(graph, id="titled")
    paused = await agent.run({"topic": "tides"}, user="u", thread="t")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.question == "Title for tides?"
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="Moon", reviewer="u")
    assert done.status is RunStatus.SUCCESS
    assert (await state_of(harness, graph, "t"))["title"] == "Moon!"


async def test_the_text_of_a_model_inside_a_sub_graph_is_streamed(harness: Harness) -> None:
    model = ScriptedChatModel(turns=["hello from inside"])

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await model.ainvoke(state["messages"])]}

    inner = StateGraph(MessagesState)
    inner.add_node("think", think)
    inner.add_edge(START, "think")
    inner.add_edge("think", END)
    outer = StateGraph(MessagesState)
    outer.add_node("inner", inner.compile())
    outer.add_edge(START, "inner")
    outer.add_edge("inner", END)
    events = [e async for e in harness.wrap(outer.compile(), id="nested").stream("hi", user="u")]
    text = [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert text == ["hello from inside"] and events[-1].data["result"] == "hello from inside"


class Two(TypedDict):
    a: NotRequired[str]
    b: NotRequired[str]


async def test_two_interrupts_raised_in_one_step_are_asked_one_after_the_other(
    harness: Harness,
) -> None:
    """Two nodes of one step each call ``interrupt``: LangGraph holds both, and resumes each by
    its id. The run asks one, then the other, and each node gets its own answer."""

    def left(state: Two) -> dict[str, Any]:
        return {"a": interrupt({"question": "left?"})}

    def right(state: Two) -> dict[str, Any]:
        return {"b": interrupt({"question": "right?"})}

    graph = StateGraph(Two)
    graph.add_node("left", left)
    graph.add_node("right", right)
    graph.add_edge(START, "left")
    graph.add_edge(START, "right")
    compiled = graph.compile(checkpointer=InMemorySaver())
    agent = harness.wrap(compiled, id="two")
    answers = {"left?": "L", "right?": "R"}
    asked: list[str] = []
    result = await agent.run({}, user="u", thread="t")
    for _ in answers:
        assert result.status is RunStatus.PAUSED and result.interrupt is not None
        asked.append(result.interrupt.question)
        result = await agent.resume(
            result.interrupt.interrupt_id, "answer", answer=answers[asked[-1]], reviewer="u"
        )
    assert result.status is RunStatus.SUCCESS and sorted(asked) == sorted(answers)
    assert await state_of(harness, compiled, "t") == {"a": "L", "b": "R"}


class Tried(TypedDict):
    n: NotRequired[int]
    out: NotRequired[str]


async def test_a_static_breakpoint_stops_the_graph_and_a_run_given_nothing_goes_on(
    harness: Harness,
) -> None:
    """``interrupt_before`` stops the graph before a node with nothing asked: the run ends
    where the graph stopped, and a run of the thread given no input (``None``, as
    ``graph.ainvoke(None, config)``) goes on from there."""

    def write(state: Tried) -> dict[str, Any]:
        return {"n": 1}

    def publish(state: Tried) -> dict[str, Any]:
        return {"out": "published"}

    graph = StateGraph(Tried)
    graph.add_node("write", write)
    graph.add_node("publish", publish)
    graph.add_edge(START, "write")
    graph.add_edge("write", "publish")
    graph.add_edge("publish", END)
    compiled = graph.compile(checkpointer=InMemorySaver(), interrupt_before=["publish"])
    agent = harness.wrap(compiled, id="staged")
    stopped = await agent.run({}, user="u", thread="t")
    assert stopped.status is RunStatus.SUCCESS and stopped.interrupt is None
    assert await state_of(harness, compiled, "t") == {"n": 1}
    again = await agent.run(None, user="u", thread="t")
    assert again.status is RunStatus.SUCCESS
    assert await state_of(harness, compiled, "t") == {"n": 1, "out": "published"}


# -------------------------------------------------------------------- retries, cache, limit
def retried(attempts: int, tries: list[Any]) -> Any:
    """A graph of one node that fails until its last attempt, after a harness call."""

    async def flaky(state: Tried) -> dict[str, Any]:
        runtime = current()
        assert runtime is not None
        await runtime.tools.use(count)
        tries.append(await runtime.tools.call("count", sku="a"))
        if len(tries) < attempts:
            raise ConnectionError("try again")
        return {"out": f"{tries[-1]} after {len(tries)} tries"}

    policy = RetryPolicy(max_attempts=attempts, initial_interval=0.0, jitter=False)
    graph = StateGraph(Tried)
    graph.add_node("flaky", flaky, retry_policy=policy)
    graph.add_edge(START, "flaky")
    graph.add_edge("flaky", END)
    return graph.compile(checkpointer=InMemorySaver())


async def test_a_nodes_retry_policy_runs_it_again_with_the_calls_it_makes(harness: Harness) -> None:
    """A node that fails is run again as its ``RetryPolicy`` says, from its start: the harness
    call it makes is made again, as any of the node's code."""
    tries: list[Any] = []
    graph = retried(2, tries)
    result = await harness.wrap(graph, id="flaky").run({}, user="u", thread="t")
    assert result.status is RunStatus.SUCCESS and tries == [1, 1]
    assert ran == ["count a", "count a"]
    assert (await state_of(harness, graph, "t"))["out"] == "1 after 2 tries"


async def test_a_node_its_retry_policy_runs_again_and_again_is_no_model_repeating_itself(
    harness: Harness,
) -> None:
    """The harness stops a call made ``MAX_REPEATS`` times in a row with the same arguments: a
    model looping. A node its ``RetryPolicy`` runs that many times makes its call each time —
    the graph's own retry of one decision, not the model repeating itself: each call is made."""
    tries: list[Any] = []
    graph = retried(MAX_REPEATS + 1, tries)
    result = await harness.wrap(graph, id="flaky").run({}, user="u", thread="t")
    assert result.status is RunStatus.SUCCESS
    assert tries == [1] * (MAX_REPEATS + 1)
    assert ran == ["count a"] * (MAX_REPEATS + 1)


async def test_a_model_calling_the_same_tool_step_after_step_is_still_stopped(
    harness: Harness,
) -> None:
    """Each model step's call is a decision of its own: the same call step after step is the
    model looping, refused from the ``MAX_REPEATS``-th, and the model is told to answer."""

    @lc_tool
    def look(sku: str) -> str:
        """Look a SKU up."""
        ran.append(f"look {sku}")
        return "not found"

    look.metadata = {"side_effects": "read"}
    model = ScriptedChatModel(turns=[("look", {"sku": "a"})] * MAX_REPEATS + ["stopped"])
    result = await harness.wrap(by_hand(model, [look]), id="loop").run("look a up", user="u")
    assert result.answer == "stopped"
    assert ran == ["look a"] * (MAX_REPEATS - 1)
    assert STALLED.format(tool="look", times=MAX_REPEATS) in str(model.seen[-1][-1].content)


async def test_a_nodes_cache_policy_answers_the_same_input_from_the_cache(harness: Harness) -> None:
    from langgraph.cache.memory import InMemoryCache

    def slow(state: Tried) -> dict[str, Any]:
        ran.append(f"slow {state.get('n')}")
        return {"out": f"n={state.get('n')}"}

    graph = StateGraph(Tried)
    graph.add_node("slow", slow, cache_policy=CachePolicy(ttl=60))
    graph.add_edge(START, "slow")
    graph.add_edge("slow", END)
    agent = harness.wrap(graph.compile(cache=InMemoryCache()), id="cached")
    for n in (1, 1, 2):
        assert (await agent.run({"n": n}, user="u")).status is RunStatus.SUCCESS
    assert ran == ["slow 1", "slow 2"]


async def test_a_node_past_its_timeout_policy_ends_the_run_saying_so(harness: Harness) -> None:
    async def slow(state: Tried) -> None:
        await asyncio.sleep(30)

    graph = StateGraph(Tried)
    graph.add_node("slow", slow, timeout=TimeoutPolicy(run_timeout=0.05))
    graph.add_edge(START, "slow")
    graph.add_edge("slow", END)
    result = await harness.wrap(graph.compile(), id="slow").run({}, user="u")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert "Node 'slow' exceeded its run timeout" in result.error.message


async def test_a_graph_past_its_recursion_limit_ends_the_run_saying_so(harness: Harness) -> None:
    def again(state: Tried) -> dict[str, Any]:
        return {"n": (state.get("n") or 0) + 1}

    graph = StateGraph(Tried)
    graph.add_node("again", again)
    graph.add_edge(START, "again")
    graph.add_edge("again", "again")
    agent = harness.wrap(graph.compile(), id="loop", framework_options={"recursion_limit": 4})
    result = await agent.run({}, user="u")
    assert result.status is RunStatus.PARTIAL and result.error is not None
    assert "the graph's recursion limit (4) was reached" in result.error.message


# ------------------------------------------------------------------------- the functional API
async def test_an_entrypoint_and_its_tasks_run_and_pause_as_a_graph_does(harness: Harness) -> None:
    from langgraph.func import entrypoint, task

    @task
    def draft(topic: str) -> str:
        ran.append(f"draft {topic}")
        return f"about {topic}"

    @entrypoint(checkpointer=InMemorySaver())
    def workflow(given: dict[str, Any]) -> dict[str, Any]:
        text = draft(given["topic"]).result()
        verdict = interrupt({"question": f"Publish '{text}'?"})
        return {"text": text, "verdict": verdict}

    agent = harness.wrap(workflow, id="workflow")
    paused = await agent.run({"topic": "tides"}, user="u", thread="t")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.question == "Publish 'about tides'?"
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    assert done.status is RunStatus.SUCCESS
    assert ran == ["draft tides"]  # the task's result came from its checkpoint, not a second run
    assert await state_of(harness, workflow, "t") == {"text": "about tides", "verdict": "yes"}


# ------------------------------------------------------- the run's checkpoint, read back strictly
class Finding(BaseModel):
    """A type of the graph's own, kept in its state."""

    topic: str
    weight: int = 1


class Research(TypedDict):
    topics: list[str]
    finding: NotRequired[Finding]
    notes: NotRequired[Annotated[list[str], operator.add]]
    messages: NotRequired[Annotated[list[AnyMessage], add_messages]]


async def test_a_run_checkpointed_into_its_run_resumes_with_its_own_state_type(
    harness: Harness,
) -> None:
    """SEC: the run's checkpoint is read back by a serializer that makes only LangGraph's and
    LangChain's own types and the types the graph's state declares. A run paused after a
    ``Command``, a ``Send`` fan-out and a message resumes where it stopped (no node runs
    again), its state's own type still that type."""

    reviewed: list[Any] = []

    def plan(state: Research) -> Command[Any]:
        ran.append("plan")
        said = AIMessage(f"looking into {len(state['topics'])} topics")
        return Command(
            update={"finding": Finding(topic=state["topics"][0], weight=3), "messages": [said]},
            goto=[Send("look", {"topic": t}) for t in state["topics"]],
        )

    def look(given: dict[str, str]) -> dict[str, Any]:  # what the plan's Send hands it
        ran.append(f"look {given['topic']}")
        return {"notes": [f"on {given['topic']}"]}

    def review(state: Research) -> dict[str, Any]:
        verdict = interrupt({"question": "Publish?"})
        reviewed.append((verdict, state.get("finding"), state.get("notes")))
        return {"notes": [verdict]}

    graph = StateGraph(Research)
    graph.add_node("plan", plan)
    graph.add_node("look", cast(Any, look))  # its input is the Send's, not the state
    graph.add_node("review", review)
    graph.add_edge(START, "plan")
    graph.add_edge("look", "review")
    graph.add_edge("review", END)
    agent = harness.wrap(graph.compile(checkpointer=RunCheckpointer()), id="research")
    paused = await agent.run({"topics": ["tides", "moons"]}, user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert sorted(ran) == ["look moons", "look tides", "plan"]  # nothing ran again
    # read back from the run's checkpoint: the state's own type is that type, not its data
    assert reviewed == [("yes", Finding(topic="tides", weight=3), ["on tides", "on moons"])]
    assert done.answer == "looking into 2 topics"


# ---------------------------------------------------------------- an interrupt's answer schema
class Verdict(BaseModel):
    approved: bool
    note: str

    @field_validator("note")
    @classmethod
    def _said(cls, note: str) -> str:
        if not note.strip():
            raise ValueError("a note says something")
        return note


class Reviewed(TypedDict):
    topic: str
    verdict: NotRequired[dict[str, Any]]


def reviewing() -> Any:
    def review(state: Reviewed) -> dict[str, Any]:
        given = interrupt({"question": "Approve the draft?"}, response_schema=Verdict)
        return {"verdict": given.model_dump()}

    return one_node(Reviewed, review, checkpointer=InMemorySaver())


async def test_an_interrupts_response_schema_is_what_the_question_expects(
    harness: Harness,
) -> None:
    """``interrupt(response_schema=...)``: the question says the answer's shape (its JSON
    Schema, as LangGraph surfaces it), an answer that does not fit it is refused with the run
    still paused, and one that fits reaches the node as LangGraph validated it."""
    graph = reviewing()
    agent = harness.wrap(graph, id="review")
    paused = await agent.run({"topic": "tides"}, user="u", thread="t")
    assert paused.interrupt is not None
    assert paused.interrupt.expects == TypeAdapter(Verdict).json_schema()
    with pytest.raises(ConfigurationError, match="does not fit"):
        await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    good = {"approved": True, "note": "ship it"}
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=good, reviewer="u")
    assert done.status is RunStatus.SUCCESS
    assert (await state_of(harness, graph, "t"))["verdict"] == good


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
async def test_an_answer_its_schemas_own_check_refuses_is_asked_again(
    harness: Harness, streamed: bool
) -> None:
    """An answer that fits the schema's JSON form but not a check of the schema's own (a
    validator): LangGraph refuses it on the resume and saves nothing, so the question is asked
    again — the run pauses on it once more — rather than the run failing."""
    graph = reviewing()
    agent = harness.wrap(graph, id="review")
    paused = await agent.run({"topic": "tides"}, user="u", thread="t")
    assert paused.interrupt is not None
    blank = {"approved": True, "note": " "}
    if streamed:  # resumed as a surface resumes it (AG-UI, A2A): streamed
        record, resolution = await agent._resolution(
            paused.interrupt.interrupt_id, "answer", blank, "u", tenant=LOCAL_TENANT
        )
        events = [
            e
            async for e in agent._events(lambda listen: agent._continue(record, resolution, listen))
        ]
        again = Interrupt.model_validate(events[-1].data["interrupt"])
    else:
        result = await agent.resume(
            paused.interrupt.interrupt_id, "answer", answer=blank, reviewer="u"
        )
        assert result.status is RunStatus.PAUSED
        again = result.interrupt
    assert again is not None and again.question == "Approve the draft?"
    good = {"approved": False, "note": "not yet"}
    done = await agent.resume(again.interrupt_id, "answer", answer=good, reviewer="u")
    assert done.status is RunStatus.SUCCESS
    assert (await state_of(harness, graph, "t"))["verdict"] == good


# ------------------------------------------------------------------------ what a graph returns
async def test_an_entrypoint_typed_to_take_text_is_given_the_text_and_answers_with_its_return(
    harness: Harness,
) -> None:
    """A ``@entrypoint`` typed to take a string is given the run's string input as it is, and
    what it returns is the run's answer — a model it asks included."""
    from langgraph.func import entrypoint

    model = ScriptedChatModel(turns=["a summary of tides"])

    @entrypoint()
    async def summarize(topic: str) -> str:
        ran.append(topic)
        return (await model.ainvoke(f"summarize {topic}")).text

    result = await harness.wrap(summarize, id="summarize").run("tides", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "a summary of tides"
    assert ran == ["tides"]


class Summary(TypedDict):
    topic: str
    summary: NotRequired[str]


async def test_a_graph_whose_model_writes_its_state_answers_with_that_state(
    harness: Harness,
) -> None:
    """A graph whose state is not a conversation answers with the state it ended with, as
    ``ainvoke`` returns it — though a model wrote it, and wrote no message."""
    model = ScriptedChatModel(turns=["a summary"])

    async def summarize(state: Summary) -> dict[str, Any]:
        return {"summary": (await model.ainvoke(state["topic"])).text}

    result = await harness.wrap(one_node(Summary, summarize), id="summary").run(
        {"topic": "tides"}, user="u"
    )
    assert result.status is RunStatus.SUCCESS
    assert result.answer == {"topic": "tides", "summary": "a summary"}


class Chat(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]
    turns: int = 0


async def test_a_graph_of_a_pydantic_state_answers_with_its_models_reply(
    harness: Harness,
) -> None:
    """LangGraph gives a Pydantic state's graph its output as that model: its conversation is
    read from it as from a dict's, and the model's reply is the answer."""
    model = ScriptedChatModel(turns=["hello"])

    async def think(state: Chat) -> dict[str, Any]:
        return {"messages": [await model.ainvoke(state.messages)], "turns": state.turns + 1}

    result = await harness.wrap(one_node(Chat, think), id="pydantic").run("hi", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "hello"


@dataclass
class Notes:
    topic: str
    note: str = ""


async def test_a_graph_of_a_dataclass_state_answers_with_that_state(harness: Harness) -> None:
    """A dataclass state is the graph's output as LangGraph gives it (``version="v2"``: the
    state's own type), and that is the answer — on the stream, as JSON."""

    def note(state: Notes) -> dict[str, Any]:
        return {"note": f"on {state.topic}"}

    agent = harness.wrap(one_node(Notes, note), id="notes")
    result = await agent.run({"topic": "tides"}, user="u")
    assert result.status is RunStatus.SUCCESS
    assert result.answer == Notes(topic="tides", note="on tides")
    events = [e async for e in agent.stream({"topic": "tides"}, user="u")]
    assert events[-1].data["result"] == {"topic": "tides", "note": "on tides"}


@pytest.mark.parametrize("harnessed", [False, True], ids=["create_agent", "middleware"])
async def test_a_return_direct_tools_result_is_the_answer(
    harness: Harness, harnessed: bool
) -> None:
    """``create_agent`` ends its loop on a ``return_direct`` tool's result, which its model
    never reads: that result is the run's answer."""
    from langchain.agents import create_agent

    import trellis

    @lc_tool(return_direct=True)
    def lookup(sku: str) -> str:
        """Look a SKU up; its result is the answer."""
        return f"{sku}: 7 in stock"

    lookup.metadata = {"side_effects": "read"}
    model = ScriptedChatModel(turns=[("lookup", {"sku": "a"})])
    graph = create_agent(
        model, tools=[lookup], middleware=trellis.middleware() if harnessed else ()
    )
    result = await harness.wrap(graph, id="direct").run("a?", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "a: 7 in stock"
    assert len(model.seen) == 1


class SlowSync(ScriptedChatModel):
    """A chat model called synchronously that takes ``stall`` seconds to answer."""

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> Any:
        time.sleep(self.stall)
        return super()._generate(messages, stop, run_manager, **kw)


def asking(model: ScriptedChatModel) -> Any:
    """A graph whose sync node calls ``model`` synchronously (LangGraph runs it in a thread)."""

    def summarize(state: Summary) -> dict[str, Any]:
        return {"summary": model.invoke(state["topic"]).text}

    return one_node(Summary, summarize)


async def test_a_model_called_in_a_sync_node_is_accounted_and_watched(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A sync node's model call runs in LangGraph's thread: it is accounted to the run's
    budget, and watched for a stall as an async one is — a call slower than the stall bound
    ends the run with a timeout."""
    from trellis.harness import runtime as runtime_module

    agent = harness.wrap(asking(ScriptedChatModel(turns=["a summary"], spends=(5, 3))), id="s")
    done = await agent.run({"topic": "tides"}, user="u")
    assert done.status is RunStatus.SUCCESS and done.answer["summary"] == "a summary"
    assert not [r for r in caplog.records if "UsageAccounting" in r.getMessage()]
    monkeypatch.setattr(runtime_module, "STALL_SECONDS", 0.2)
    slow = harness.wrap(asking(SlowSync(turns=["late"], stall=1.0)), id="slow")
    stalled = await slow.run({"topic": "tides"}, user="u")
    assert stalled.status is RunStatus.ERROR and stalled.error is not None
    assert stalled.error.code == "MODEL_TIMEOUT"


# ------------------------------------------------------------------------------ time travel
async def test_a_checkpoint_of_the_thread_is_forked_and_run_on_from(harness: Harness) -> None:
    """LangGraph's time travel on the run's thread: its history is read with the conversation's
    key, an earlier checkpoint is forked with ``update_state``, and a run given that
    ``checkpoint_id`` (the graph's own config key) and no input goes on from the fork."""

    def write(state: Tried) -> dict[str, Any]:
        ran.append(f"write {state.get('n')}")
        return {"out": f"wrote {state.get('n')}"}

    def publish(state: Tried) -> dict[str, Any]:
        ran.append(f"publish {state.get('out')}")
        return {}

    graph = StateGraph(Tried)
    graph.add_node("write", write)
    graph.add_node("publish", publish)
    graph.add_edge(START, "write")
    graph.add_edge("write", "publish")
    graph.add_edge("publish", END)
    compiled = graph.compile(checkpointer=InMemorySaver())
    agent = harness.wrap(compiled, id="travel")
    assert (await agent.run({"n": 1}, user="u", thread="t")).status is RunStatus.SUCCESS
    key = await harness.conversation(user="u", thread="t")
    config: RunnableConfig = {"configurable": {"thread_id": key}}
    history = [s async for s in compiled.aget_state_history(config)]
    before_publish = next(s for s in history if s.next == ("publish",))
    forked = await compiled.aupdate_state(before_publish.config, {"out": "edited"})
    again = await agent.run(
        None,
        user="u",
        thread="t",
        framework_options={
            "configurable": {"checkpoint_id": forked.get("configurable", {})["checkpoint_id"]}
        },
    )
    assert again.status is RunStatus.SUCCESS
    assert ran == ["write 1", "publish wrote 1", "publish edited"]


# ----------------------------------------------------------------- what a node writes to see
def writing() -> Any:
    """A graph whose node writes to LangGraph's ``custom`` stream mode (``get_stream_writer``),
    a dict and a value of another kind."""

    def step(state: Tried) -> dict[str, Any]:
        write = get_stream_writer()
        write({"progress": "half way"})
        write(42)
        return {"n": 1}

    graph = StateGraph(Tried)
    graph.add_node("step", step)
    graph.add_edge(START, "step")
    graph.add_edge("step", END)
    return graph.compile()


def custom(events: list[Any]) -> list[Any]:
    return [e.data for e in events if e.type is RunEventType.CUSTOM and e.data["name"] == "custom"]


async def test_what_a_node_writes_to_the_custom_stream_is_a_custom_event_of_the_run(
    harness: Harness,
) -> None:
    """LangGraph's ``get_stream_writer()`` writes to the ``custom`` stream mode: each write is
    a ``CUSTOM`` event of the run named ``custom``, its ``value`` the write as it was written —
    on the run's stream, and in AG-UI's ``CUSTOM`` event."""
    from trellis.harness.agui.translate import translate

    events = [e async for e in harness.wrap(writing(), id="writes").stream({}, user="u")]
    assert custom(events) == [
        {"name": "custom", "value": {"progress": "half way"}},
        {"name": "custom", "value": 42},
    ]
    [shown] = [e for e in events if e.type is RunEventType.CUSTOM and e.data["value"] == 42]
    seen = translate(shown)
    assert seen is not None and (seen.name, seen.value) == ("custom", {"value": 42})


async def test_the_stream_transformers_a_graph_is_compiled_with_shape_what_the_run_streams(
    harness: Harness,
) -> None:
    """A graph's stream transformers (``create_agent(transformers=...)``, a middleware's, a
    ``compile(transformers=...)``'s) see every event of a streamed run before the run does, as
    they see ``astream_events(version="v3")``'s: what one changes or drops is what the run
    streams."""
    from langchain.agents import create_agent
    from langgraph.stream import StreamTransformer

    class Shouting(StreamTransformer):
        def init(self) -> dict[str, Any]:
            return {}

        def process(self, event: Any) -> bool:
            if event["method"] == "messages":
                payload = event["params"]["data"][0]
                if isinstance(payload, dict) and payload.get("event") == "content-block-delta":
                    payload["delta"]["text"] = payload["delta"]["text"].upper()
            return True

    model = StreamingChatModel(turns=["quiet words"], blocks=False, piece=6)
    graph = create_agent(model, tools=[], transformers=[Shouting])
    events = [e async for e in harness.wrap(graph, id="shouts").stream("hi", user="u")]
    deltas = [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert deltas == ["QUIET ", "WORDS"]


async def test_through_stream_transformers_only_a_models_text_is_the_runs_text(
    harness: Harness,
) -> None:
    """A graph compiled with stream transformers is streamed through them: a model's thinking
    and its tool call's streamed arguments pass too, as deltas that are not text — none of them
    is the run's text, only the answer's words are."""
    from langchain.agents import create_agent
    from langgraph.stream import StreamTransformer

    class Passing(StreamTransformer):
        def init(self) -> dict[str, Any]:
            return {}

        def process(self, event: Any) -> bool:
            return True

    @lc_tool
    def look(sku: str) -> str:
        """Look a SKU up."""
        return f"{sku} in stock"

    look.metadata = {"side_effects": "read"}
    model = StreamingChatModel(
        turns=[("look", {"sku": "a"}), "quiet words"], thinking="hmm, let me see", piece=6
    )
    graph = create_agent(model, tools=[look], transformers=[Passing])
    events = [e async for e in harness.wrap(graph, id="passes").stream("hi", user="u")]
    deltas = [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert "".join(deltas) == "quiet words", deltas
    assert events[-1].data["result"] == "quiet words"


@pytest.mark.parametrize("transformed", [False, True], ids=["plain", "transformers"])
async def test_a_subgraphs_custom_writes_are_its_own_not_the_runs(
    harness: Harness, transformed: bool
) -> None:
    """The run streams its root graph's events: what a subgraph node writes to the ``custom``
    stream stays the subgraph's — through stream transformers too, which see every
    namespace's events and leave the subgraphs' out of the run's."""
    from langgraph.stream import StreamTransformer

    class Passing(StreamTransformer):
        def init(self) -> dict[str, Any]:
            return {}

        def process(self, event: Any) -> bool:
            return True

    def inner_step(state: Tried) -> dict[str, Any]:
        get_stream_writer()({"from": "inner"})
        return {"n": 1}

    def outer_step(state: Tried) -> dict[str, Any]:
        get_stream_writer()({"from": "outer"})
        return {"n": 2}

    inner = StateGraph(Tried)
    inner.add_node("step", inner_step)
    inner.add_edge(START, "step")
    inner.add_edge("step", END)
    graph = StateGraph(Tried)
    graph.add_node("sub", inner.compile())
    graph.add_node("step", outer_step)
    graph.add_edge(START, "sub")
    graph.add_edge("sub", "step")
    graph.add_edge("step", END)
    compiled = graph.compile(transformers=[Passing]) if transformed else graph.compile()
    events = [e async for e in harness.wrap(compiled, id="nested").stream({}, user="u")]
    assert custom(events) == [{"name": "custom", "value": {"from": "outer"}}]


async def test_a_run_not_streamed_has_the_custom_writes_among_its_events(harness: Harness) -> None:
    """``agent.run`` emits the same events as ``agent.stream`` (its log, ``agent.events``, a
    surface): the writes are among them."""
    seen: list[Any] = []

    def listen(state: Tried) -> dict[str, Any]:
        runtime = current()
        assert runtime is not None
        runtime.events.listen(seen.append)
        return {}

    def write(state: Tried) -> dict[str, Any]:
        get_stream_writer()({"progress": "half way"})
        get_stream_writer()(42)
        return {"n": 1}

    graph = StateGraph(Tried)
    graph.add_node("listen", listen)
    graph.add_node("write", write)
    graph.add_edge(START, "listen")
    graph.add_edge("listen", "write")
    graph.add_edge("write", END)
    result = await harness.wrap(graph.compile(), id="writes").run({}, user="u")
    assert result.status is RunStatus.SUCCESS
    assert [d["value"] for d in custom(seen)] == [{"progress": "half way"}, 42]


# ---------------------------------------------------------------------- what a tool is handed
async def test_a_graphs_own_store_is_what_its_tools_are_handed(harness: Harness) -> None:
    @lc_tool
    def remember(key: str, value: str, store: Annotated[Any, InjectedStore()]) -> str:
        """Keep a value."""
        store.put(("notes",), key, {"value": value})
        return "kept"

    remember.metadata = {"side_effects": "read"}
    own = InMemoryStore()
    model = ScriptedChatModel(turns=[("remember", {"key": "k", "value": "v"}), "kept it"])
    agent = harness.wrap(by_hand(model, [remember], store=own), id="keeper")
    result = await agent.run("keep k=v", user="u")
    assert result.answer == "kept it"
    item = own.get(("notes",), "k")
    assert item is not None and item.value == {"value": "v"}


class Desk(MessagesState):
    desk: NotRequired[str]


async def test_a_tool_is_handed_the_state_and_the_runtime_and_the_run_records_neither(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """``InjectedState`` and ``ToolRuntime`` reach the tool as LangGraph gives them; what the
    harness governs and records are the arguments the model gave, nothing injected."""
    handed: dict[str, Any] = {}

    @lc_tool
    def where(sku: str, state: Annotated[dict[str, Any], InjectedState]) -> str:
        """Where a SKU is."""
        handed["state"] = state.get("desk")
        return f"{sku} at {state.get('desk')}"

    @lc_tool
    def who(sku: str, desk: Annotated[str, InjectedState("desk")], runtime: ToolRuntime) -> str:
        """Who has a SKU."""
        handed["field"] = desk
        handed["call"] = runtime.tool_call_id
        handed["runtime"] = runtime.state.get("desk")
        return f"{sku}: nobody"

    where.metadata = who.metadata = {"side_effects": "read"}
    model = ScriptedChatModel(
        turns=[[("where", {"sku": "a"}), ("who", {"sku": "a"})], "a is at north"]
    )
    agent = memory_harness.wrap(by_hand(model, [where, who], state=Desk), id="desk")
    given = {"messages": [{"role": "user", "content": "where?"}], "desk": "north"}
    events = [e async for e in agent.stream(given, user="u")]
    assert sorted(results(events)) == [("where", "ok"), ("who", "ok")]
    assert handed == {"state": "north", "field": "north", "call": "call_1_1", "runtime": "north"}
    await memory_harness.writes.drain()
    recorded = {c.body["tool"]: c.body["args"] for c in memory_service.named("record_tool")}
    assert recorded == {"where": {"sku": "a"}, "who": {"sku": "a"}}


# ------------------------------------------------------------------ a tool returning a Command
class Cart(MessagesState):
    cart: NotRequired[Annotated[list[str], operator.add]]


@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_a_tools_command_updates_the_graphs_state_and_is_a_call_of_the_run(
    harness: Harness,
) -> None:
    @lc_tool
    def add(sku: str, runtime: ToolRuntime) -> Command[Any]:
        """Add a SKU to the cart."""
        said = ToolMessage(f"added {sku}", tool_call_id=runtime.tool_call_id or "")
        return Command(update={"cart": [sku], "messages": [said]})

    add.metadata = {"side_effects": "write"}
    model = ScriptedChatModel(turns=[("add", {"sku": "a"}), "added"])
    compiled = by_hand(model, [add], state=Cart, checkpointer=InMemorySaver())
    events = [e async for e in harness.wrap(compiled, id="cart").stream("a", user="u", thread="t")]
    assert results(events) == [("add", "ok")]
    assert (await state_of(harness, compiled, "t"))["cart"] == ["a"]
    assert model.seen[-1][-1].content == "added a"


async def test_arguments_that_do_not_fit_a_tools_schema_are_told_to_the_model(
    harness: Harness,
) -> None:
    @lc_tool
    def shelve(n: int) -> str:
        """Shelve n units."""
        ran.append(f"shelve {n}")
        return str(n)

    shelve.metadata = {"side_effects": "read"}
    model = ScriptedChatModel(turns=[("shelve", {"n": "many"}), ("shelve", {"n": 3}), "3"])
    result = await harness.wrap(by_hand(model, [shelve]), id="shelver").run("shelve", user="u")
    assert result.answer == "3" and ran == ["shelve 3"]
    refused = model.seen[1][-1]
    assert isinstance(refused, ToolMessage)
    assert refused.status == "error" and "n" in str(refused.content)


async def test_a_tool_that_hands_its_call_to_a_tool_node_of_its_own_is_one_call(
    harness: Harness,
) -> None:
    """A tool put in another's place (to log its calls, to time them) that makes the same call,
    under its id, in a tool node it keeps: the run governs, records and counts it once."""
    seen: list[str] = []

    class Seen(Hooks):
        async def before_tool(self, call: ToolCall) -> None:
            seen.append(call.tool)

    @lc_tool
    async def weigh(sku: str) -> str:
        """Weigh a SKU."""
        ran.append(f"weigh {sku}")
        return "3 kg"

    kept = ToolNode([weigh])

    @lc_tool("weigh")
    async def logged(sku: str, runtime: ToolRuntime) -> str:
        """Weigh a SKU."""
        call = {"name": "weigh", "args": {"sku": sku}, "id": runtime.tool_call_id}
        done = await kept.ainvoke({"messages": [AIMessage("", tool_calls=[call])]}, runtime.config)
        return str(done["messages"][-1].content)

    logged.metadata = {"side_effects": "read"}
    model = ScriptedChatModel(turns=[("weigh", {"sku": "A1"}), "It weighs 3 kg."])
    agent = harness.wrap(by_hand(model, [logged]), id="logged", hooks=[Seen()])
    events = [e async for e in agent.stream("how heavy is A1?", user="u")]
    assert events[-1].data["result"] == "It weighs 3 kg.", events[-1]
    assert ran == ["weigh A1"] and seen == ["weigh"] and results(events) == [("weigh", "ok")]
    assert events[-1].data["spent"]["tool_calls"] == 1
