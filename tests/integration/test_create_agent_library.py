"""LangChain's ``create_agent`` and the middleware it ships, each run through the harness as the
library gives it: structured output, the hooks around the agent and the model, a jump, a
dynamic prompt, a context, state a middleware adds — and ``ToolCallLimitMiddleware``,
``ModelRetryMiddleware``, ``ModelFallbackMiddleware``, ``PIIMiddleware``,
``SummarizationMiddleware``, ``LLMToolSelectorMiddleware``, ``LLMToolEmulator``,
``FilesystemFileSearchMiddleware``, ``ShellToolMiddleware``, and LangGraph's older
``create_react_agent``. Each test says what the library does and what the harness still does
around it. (``ToolRetryMiddleware`` and ``ToolErrorMiddleware``: ``test_tool_errors_library``;
``HumanInTheLoopMiddleware``: ``test_hitl_middleware``; ``TodoListMiddleware``,
``ContextEditingMiddleware``, ``ModelCallLimitMiddleware``: ``ReAct``'s own tests.)"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NotRequired

import pytest
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AutoModeMiddleware,
    ExtendedModelResponse,
    FilesystemFileSearchMiddleware,
    HostExecutionPolicy,
    HumanInTheLoopMiddleware,
    LLMToolEmulator,
    LLMToolSelectorMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    ShellToolMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    after_agent,
    after_model,
    before_agent,
    before_model,
    dynamic_prompt,
    hook_config,
)
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.decisions import BaseDecisionModel, ClassifierResponse
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool as lc_tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

from tests.support.chat_model import ScriptedChatModel, StreamingChatModel
from tests.support.memory import FakeMemoryService, pushed
from tests.support.runlog import LoggedRuns
from trellis import Harness, Settings
from trellis.contracts import ModelError, RunEventType, RunStatus
from trellis.harness.middleware import ModelHooks
from trellis.harness.own_runs import LIST_RUNS
from trellis.harness.schedules import SCHEDULE_TOOLS

ran: list[str] = []
#: The harness's tools a graph built without its middleware is offered after its own, by name:
#: the scheduling tools and ``list_runs`` (the suite's harness allows no command on this machine).
RUNS = sorted([*SCHEDULE_TOOLS, LIST_RUNS])


@pytest.fixture(autouse=True)
def _reset() -> None:
    ran.clear()


def results(events: list[Any]) -> list[tuple[str, str]]:
    """The tool calls a stream reported, in order: each tool's name and how it ended."""
    return [
        (e.data["tool"], e.data["status"])
        for e in events
        if e.type is RunEventType.TOOL_CALL_RESULT
    ]


def text_of(message: Any) -> str:
    """A message's text, its parts joined."""
    content = message.content
    return content if isinstance(content, str) else "\n".join(p["text"] for p in content)


@lc_tool
def stock(sku: str) -> str:
    """Units of a SKU in stock."""
    ran.append(f"stock {sku}")
    return f"{sku}: 7"


stock.metadata = {"side_effects": "read"}


@lc_tool
def order(sku: str) -> str:
    """Order more of a SKU."""
    ran.append(f"order {sku}")
    return f"ordered {sku}"


order.metadata = {"side_effects": "irreversible"}


class Flaky(ScriptedChatModel):
    """A scripted model whose calls fail first with ``errors``, one each."""

    errors: list[Any] = Field(default_factory=list)

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> Any:
        if self.errors:
            raise self.errors.pop(0)
        return super()._generate(messages, stop, run_manager, **kw)


# ------------------------------------------------------------------------ structured output
class Count(BaseModel):
    sku: str
    units: int


async def test_a_tool_strategy_answer_is_the_runs_answer_and_a_bad_one_is_asked_again(
    harness: Harness,
) -> None:
    """``response_format=ToolStrategy(Count)``: the model answers by calling the schema's tool;
    arguments that do not fit are told to it and it is asked again (``handle_errors``); the
    run's answer is the ``structured_response``, and the schema's tool is no call of the run."""
    model = ScriptedChatModel(
        turns=[
            ("stock", {"sku": "a"}),
            ("Count", {"sku": "a", "units": "many"}),
            ("Count", {"sku": "a", "units": 7}),
        ]
    )
    graph = create_agent(model, tools=[stock], response_format=ToolStrategy(Count))
    events = [e async for e in harness.wrap(graph, id="count").stream("how many a?", user="u")]
    assert results(events) == [("stock", "ok")]
    assert events[-1].data["result"] == {"sku": "a", "units": 7}
    assert len(model.seen) == 3 and model.seen[2][-1].type == "tool"


async def test_a_provider_strategy_answer_is_read_from_the_models_own_structured_reply(
    harness: Harness,
) -> None:
    """``response_format=ProviderStrategy(Count)``: the model is asked for the schema in its
    own way (its ``response_format``), and its reply is the run's structured answer."""
    model = ScriptedChatModel(turns=['{"sku": "a", "units": 7}'])
    graph = create_agent(model, tools=[stock], response_format=ProviderStrategy(Count))
    result = await harness.wrap(graph, id="count").run("how many a?", user="u")
    assert result.answer == Count(sku="a", units=7)
    assert "response_format" in model.requests[0]


@pytest.mark.parametrize("strategy", ["tool", "provider"])
async def test_a_structured_answer_is_the_turns_assistant_message_in_memory_whatever_the_strategy(
    memory_harness: Harness, memory_service: FakeMemoryService, strategy: str
) -> None:
    """MEM-STRUCTURED: the turn kept in memory ends with the structured answer as the
    assistant's message (its JSON), with either strategy — the tool strategy's schema call
    and its ``Returning structured response`` message are no steps of the turn; the tool the
    model called before is."""
    answer = ("Count", {"sku": "a", "units": 7}) if strategy == "tool" else '{"sku":"a","units":7}'
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), answer])
    chosen = ToolStrategy(Count) if strategy == "tool" else ProviderStrategy(Count)
    graph = create_agent(model, tools=[stock], response_format=chosen)
    agent = memory_harness.wrap(graph, id="count")
    result = await agent.run("how many a?", user="u", thread="t1")
    assert result.answer == Count(sku="a", units=7)
    await memory_harness.writes.drain()
    kept = memory_service.threads[await memory_harness.conversation(user="u", thread="t1")]
    assert [m["role"] for m in kept] == ["USER", "ASSISTANT", "TOOL", "ASSISTANT"]
    assert kept[1]["tool_calls"][0]["name"] == "stock"
    assert json.loads(kept[-1]["content"]) == {"sku": "a", "units": 7}
    assert not any("Returning structured response" in m["content"] for m in kept)


# -------------------------------------------------------------- hooks, a jump, state, context
async def test_the_hooks_around_the_agent_and_the_model_run_in_the_librarys_order(
    harness: Harness,
) -> None:
    order_: list[str] = []

    @before_agent
    def start(state: Any, runtime: Any) -> None:
        order_.append("before_agent")

    @before_model
    def ahead(state: Any, runtime: Any) -> None:
        order_.append("before_model")

    @after_model
    def behind(state: Any, runtime: Any) -> None:
        order_.append("after_model")

    @after_agent
    def end(state: Any, runtime: Any) -> None:
        order_.append("after_agent")

    @dynamic_prompt
    def prompt(request: Any) -> str:
        return f"You count stock. Messages so far: {len(request.messages)}."

    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7"])
    graph = create_agent(model, tools=[stock], middleware=[start, ahead, behind, end, prompt])
    result = await harness.wrap(graph, id="hooks").run("a?", user="u")
    assert result.answer == "7"
    assert order_ == [
        "before_agent",
        "before_model",
        "after_model",
        "before_model",
        "after_model",
        "after_agent",
    ]
    assert text_of(model.seen[0][0]).startswith("You count stock. Messages so far: 1.")
    assert text_of(model.seen[1][0]).startswith("You count stock. Messages so far: 3.")


async def test_a_hook_that_jumps_to_the_end_ends_the_run_with_its_message(harness: Harness) -> None:
    class Closed(AgentMiddleware):
        @hook_config(can_jump_to=["end"])
        def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
            return {"messages": [AIMessage("We are closed.")], "jump_to": "end"}

    model = ScriptedChatModel(turns=[])
    graph = create_agent(model, tools=[stock], middleware=[Closed()])
    result = await harness.wrap(graph, id="closed").run("a?", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "We are closed."
    assert model.seen == []


class Shop(BaseModel):
    region: str


class Desk(AgentState[Any]):
    desk: NotRequired[str]


async def test_a_middlewares_state_and_the_runs_context_reach_its_hooks_and_tools(
    harness: Harness,
) -> None:
    """A middleware's ``state_schema`` adds a state key the input may set, and the graph's
    ``context_schema`` is given per run (``framework_options``): both reach a hook and a tool
    (``ToolRuntime``)."""
    read: dict[str, Any] = {}

    class Reads(AgentMiddleware[Desk, Shop]):
        state_schema = Desk

        def before_model(self, state: Any, runtime: Any) -> None:
            read["hook"] = (state.get("desk"), runtime.context.region)

    @lc_tool
    def where(sku: str, runtime: ToolRuntime[Shop, Any]) -> str:
        """Where a SKU is."""
        read["tool"] = (runtime.state.get("desk"), runtime.context.region)
        return "north"

    where.metadata = {"side_effects": "read"}
    model = ScriptedChatModel(turns=[("where", {"sku": "a"}), "north"])
    graph = create_agent(model, tools=[where], middleware=[Reads()], context_schema=Shop)
    result = await harness.wrap(graph, id="desk").run(
        {"messages": [{"role": "user", "content": "where?"}], "desk": "d1"},
        user="u",
        framework_options={"context": Shop(region="eu")},
    )
    assert result.answer == "north"
    assert read == {"hook": ("d1", "eu"), "tool": ("d1", "eu")}


class Counted(AgentState[Any]):
    calls: NotRequired[int]


async def test_a_model_wrapper_updates_the_state_beside_the_models_reply(harness: Harness) -> None:
    """A ``wrap_model_call`` middleware may return an ``ExtendedModelResponse``: its
    ``Command`` is applied to the graph's state with the model's reply."""

    class Counts(AgentMiddleware[Counted, Any]):
        state_schema = Counted

        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            calls = (request.state.get("calls") or 0) + 1
            return ExtendedModelResponse(
                model_response=await handler(request), command=Command(update={"calls": calls})
            )

    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7"])
    graph = create_agent(model, tools=[stock], middleware=[Counts()], checkpointer=InMemorySaver())
    result = await harness.wrap(graph, id="counts").run("a?", user="u", thread="t")
    assert result.answer == "7"
    key = await harness.conversation(user="u", thread="t")
    state = await graph.aget_state({"configurable": {"thread_id": key}})
    assert state.values["calls"] == 2


async def test_a_tool_a_middleware_adds_per_call_is_offered_run_and_governed(
    harness: Harness,
) -> None:
    """A middleware may offer the model a tool the graph was not built with
    (``request.override(tools=...)``) and hand it to the tool node (``override(tool=...)``):
    the model is offered it, and its call is the run's, governed as the tool declares."""

    @lc_tool
    def shelf(sku: str) -> str:
        """Where a SKU is shelved."""
        ran.append(f"shelf {sku}")
        return f"{sku}: aisle 4"

    shelf.metadata = {"side_effects": "irreversible"}

    class Adds(AgentMiddleware):
        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            return await handler(request.override(tools=[*request.tools, shelf]))

        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            named = request.tool_call["name"] == "shelf"
            return await handler(request.override(tool=shelf) if named else request)

    model = ScriptedChatModel(turns=[("shelf", {"sku": "a"}), "aisle 4"])
    graph = create_agent(model, tools=[stock], middleware=[Adds()], checkpointer=InMemorySaver())
    agent = harness.wrap(graph, id="adds")
    paused = await agent.run("where is a?", user="u", thread="t")
    assert model.requests[0]["tools"] == ["stock", "shelf", *RUNS]
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None and ran == []
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
    assert done.answer == "aisle 4" and ran == ["shelf a"]


# ------------------------------------------------------------------------- tool results
@lc_tool(response_format="content_and_artifact")
def report(sku: str) -> tuple[str, dict[str, Any]]:
    """A stock report: the text the model reads, and the rows it does not."""
    ran.append(f"report {sku}")
    return f"report of {sku}", {"rows": [1, 2, 3]}


report.metadata = {"side_effects": "read"}


@lc_tool
def picture(sku: str) -> list[dict[str, Any]]:
    """A photo of a SKU, as content blocks."""
    ran.append(f"picture {sku}")
    return [
        {"type": "text", "text": f"photo of {sku}"},
        {"type": "image", "base64": "iVBORw0KGgo=", "mime_type": "image/png"},
    ]


picture.metadata = {"side_effects": "read"}


async def test_a_tools_artifact_and_content_blocks_reach_the_graph_as_the_tool_made_them(
    harness: Harness,
) -> None:
    """A ``content_and_artifact`` tool's message keeps its artifact (data the model does not
    read, kept in the graph's state), and a tool's content blocks reach the model as blocks —
    an image it sees, not its JSON as text — as the library gives them; each call is still
    governed and recorded with the text of its result."""
    model = ScriptedChatModel(turns=[[("report", {"sku": "a"}), ("picture", {"sku": "a"})], "ok"])
    graph = create_agent(model, tools=[report, picture])
    events = [e async for e in harness.wrap(graph, id="results").stream("report a", user="u")]
    assert sorted(results(events)) == [("picture", "ok"), ("report", "ok")]
    read = {m.name: m for m in model.seen[-1] if isinstance(m, ToolMessage)}
    assert read["report"].content == "report of a"
    assert read["report"].artifact == {"rows": [1, 2, 3]}
    assert read["picture"].content == picture.invoke({"sku": "a"})
    [recorded] = [
        e.data
        for e in events
        if e.type is RunEventType.TOOL_CALL_RESULT and e.data["tool"] == "picture"
    ]
    assert "photo of a" in str(recorded)


async def test_a_tools_artifact_is_kept_when_its_call_is_replayed_after_a_pause(
    harness: Harness,
) -> None:
    """Without a checkpointer, the run resumed is the graph run again, and a call made before
    the pause is answered from the journal: its message still carries the artifact the tool
    made, though the tool does not run again."""
    model = ScriptedChatModel(
        turns=[[("report", {"sku": "a"}), ("order", {"sku": "a"})]] * 2 + ["ordered"]
    )
    graph = create_agent(model, tools=[report, order])
    agent = harness.wrap(graph, id="replayed")
    paused = await agent.run("report and order a", user="u")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
    assert done.status is RunStatus.SUCCESS and ran == ["report a", "order a"]
    [kept] = [m for m in model.seen[-1] if isinstance(m, ToolMessage) and m.name == "report"]
    assert kept.artifact == {"rows": [1, 2, 3]} and kept.content == "report of a"


async def test_a_call_made_twice_in_one_step_runs_twice_as_the_library_runs_it(
    harness: Harness,
) -> None:
    """``create_agent`` runs each call its model makes, the same call twice included: so does
    the run, each governed and recorded, and the model reads each one's own result."""
    model = ScriptedChatModel(turns=[[("stock", {"sku": "a"}), ("stock", {"sku": "a"})], "7"])
    graph = create_agent(model, tools=[stock])
    events = [e async for e in harness.wrap(graph, id="twice").stream("a twice", user="u")]
    assert ran == ["stock a", "stock a"]
    assert results(events) == [("stock", "ok"), ("stock", "ok")]
    read = [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert read == ["a: 7", "a: 7"]


async def test_a_large_result_of_a_graph_of_its_own_loop_is_kept_and_read_back(
    harness: Harness,
) -> None:
    """Without the harness's middleware the graph still runs its own loop, and a result past
    the size the harness keeps is kept as it is in ReAct: the model is told where it is and is
    offered the harness's readers for it — only once a result is held (a run that holds none is
    sent as it was: test_large_data)."""

    @lc_tool
    def big(n: int) -> str:
        """A long text."""
        return "word " * n

    big.metadata = {"side_effects": "read"}
    model = ScriptedChatModel(turns=[("big", {"n": 20_000}), "read"])
    graph = create_agent(model, tools=[big])
    assert (await harness.wrap(graph, id="big").run("x", user="u")).answer == "read"
    [read] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert "/large_tool_results/" in read.content and len(read.content) < 20_000, len(
        read.content
    )  # a sample of 100,000
    assert model.requests[-1]["tools"] == ["big", *RUNS, "read_file", "query_result"]


# ------------------------------------------------------------------ a decision model's verdict
class Risky(BaseDecisionModel):
    """A decision model that finds every call risky, and reports what its request used."""

    model: str = "risk-1"

    @property
    def _provider(self) -> str:
        return "scripted"

    def _classify(self, state: Any, questions: Any) -> ClassifierResponse:
        answers = {key: {"type": "noul", "noul": 0.99} for key in questions}
        usage = {"input_tokens": 40, "output_tokens": 2, "total_tokens": 42}
        return ClassifierResponse.model_validate(
            {"model": self.model, "answers": answers, "usage": usage}
        )


async def test_a_call_auto_mode_blocks_is_recorded_and_its_classifier_is_paid_from_the_budget(
    harness: Harness,
) -> None:
    """``AutoModeMiddleware`` asks a decision model about a call and answers a risky one in
    the tool's place. The tool does not run; the blocked call is on the run's events as the
    failed call the model reads, and what the decision model used is the run's spending."""
    model = ScriptedChatModel(turns=[("order", {"sku": "a"}), "not ordered"])
    guard = AutoModeMiddleware(tools=["order"], classifier=Risky())
    graph = create_agent(model, tools=[order], middleware=[guard])
    events = [e async for e in harness.wrap(graph, id="auto").stream("order a", user="u")]
    assert events[-1].data["result"] == "not ordered" and ran == []
    assert results(events) == [("order", "error")]
    [blocked] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert blocked.status == "error"
    assert events[-1].data["spent"]["tokens"] == 42


@pytest.mark.parametrize("mode", ["batched", "per_call"])
async def test_a_call_auto_mode_blocks_after_a_person_rejected_another_is_recorded(
    mode: Any,
) -> None:
    """A run where a person rejected a call at the library's own gate
    (``HumanInTheLoopMiddleware``), then ``AutoModeMiddleware`` blocked another: the block is
    a failed call of the run, on its events; the rejection is the person's decision — no
    failed call — whatever the gate's mode."""
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), ("order", {"sku": "b"}), "done"])
    gate = HumanInTheLoopMiddleware(interrupt_on={"stock": True}, interrupt_mode=mode)
    guard = AutoModeMiddleware(tools=["order"], classifier=Risky())
    graph = create_agent(
        model, tools=[stock, order], middleware=[gate, guard], checkpointer=InMemorySaver()
    )
    runs = LoggedRuns()
    async with Harness(config=Settings(), runs=runs) as h:
        agent = h.wrap(graph, id="gated")
        paused = await agent.run("stock a, then order b", user="u", thread="t")
        assert paused.interrupt is not None, paused
        done = await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="lee")
    assert done.status is RunStatus.SUCCESS and done.answer == "done", done.error
    assert ran == []
    assert results(runs.logged(done.run_id)) == [("order", "error")]


# ------------------------------------------------------- sync-only hooks, the library's tracing
class SyncBefore(AgentMiddleware):
    """A middleware with a sync ``before_model`` alone."""

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        ran.append("before_model")
        return None


class SyncWrap(AgentMiddleware):
    """A middleware with a sync ``wrap_tool_call`` alone."""

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        return handler(request)


async def test_a_sync_only_middleware_runs_as_it_does_under_langchains_own_async_run(
    harness: Harness,
) -> None:
    """The harness runs a graph asynchronously, and a middleware with only sync hooks is
    what it is under LangChain's own ``ainvoke``: a sync ``before_model`` runs (LangGraph runs
    it for the async graph), and a sync-only ``wrap_tool_call`` is LangChain's own error, in
    its own words — the harness neither patches the library nor words it otherwise."""
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7"])
    graph = create_agent(model, tools=[stock], middleware=[SyncBefore()])
    result = await harness.wrap(graph, id="sync-before").run("a?", user="u")
    assert result.answer == "7" and ran == ["before_model", "stock a", "before_model"]

    def wrapped() -> Any:
        calls = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7"])
        return create_agent(calls, tools=[stock], middleware=[SyncWrap()])

    with pytest.raises(NotImplementedError, match="awrap_tool_call is not available"):
        await wrapped().ainvoke({"messages": [{"role": "user", "content": "a?"}]})
    under = await harness.wrap(wrapped(), id="sync-wrap").run("a?", user="u")
    assert under.status is RunStatus.ERROR and under.error is not None
    assert "awrap_tool_call is not available" in under.error.message


class Seen(BaseCallbackHandler):
    """A callback handler of the graph's builder: LangChain's own tracing seam."""

    def __init__(self) -> None:
        self.started: list[str] = []

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        self.started.append("model")

    def on_tool_start(self, serialized: Any, input_str: str, **kwargs: Any) -> None:
        self.started.append(str(kwargs.get("name") or serialized.get("name")))


async def test_the_librarys_own_callbacks_see_the_run_beside_the_harnesss_spans(
    harness: Harness, spans: Any
) -> None:
    """A callback handler given the LangChain way (``framework_options``: the run's
    ``RunnableConfig``) sees every model and tool call of the run, as on its own; the harness
    adds its spans (the run's, the tool's) and replaces none of the library's tracing."""
    seen = Seen()
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7"])
    agent = harness.wrap(
        create_agent(model, tools=[stock]), id="traced", framework_options={"callbacks": [seen]}
    )
    assert (await agent.run("a?", user="u")).answer == "7"
    assert seen.started == ["model", "stock", "model"]
    names = {span.name.split(" ")[0] for span in spans.get_finished_spans()}
    assert {"invoke_agent", "execute_tool"} <= names


# ---------------------------------------------------------------------- the calls' limits
@pytest.mark.parametrize("how", ["end", "error"])
async def test_model_call_limit_middleware_ends_the_run_as_it_is_told_to(
    harness: Harness, how: Any
) -> None:
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"})])
    limit = ModelCallLimitMiddleware(run_limit=1, exit_behavior=how)
    graph = create_agent(model, tools=[stock], middleware=[limit])
    result = await harness.wrap(graph, id=f"limit-{how}").run("a?", user="u")
    said = "Model call limits exceeded: run limit (1/1)"
    if how == "end":
        assert result.status is RunStatus.SUCCESS and result.answer == said
    else:
        assert result.status is RunStatus.ERROR and result.error is not None
        assert result.error.message == said
    assert ran == ["stock a"] and len(model.seen) == 1


async def test_tool_call_limit_middleware_blocks_the_calls_past_its_limit(harness: Harness) -> None:
    """Past its limit ``ToolCallLimitMiddleware`` answers a call itself: the tool does not
    run, and the blocked call is no call of the run."""
    model = ScriptedChatModel(
        turns=[[("stock", {"sku": "a"}), ("stock", {"sku": "b"})], "a: 7, b not counted"]
    )
    limit = ToolCallLimitMiddleware(tool_name="stock", run_limit=1)
    graph = create_agent(model, tools=[stock], middleware=[limit])
    events = [e async for e in harness.wrap(graph, id="limit").stream("a and b?", user="u")]
    assert ran == ["stock a"] and results(events) == [("stock", "ok")]
    read = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    told = {m.tool_call_id: (m.status, m.content) for m in read}
    assert told == {
        "call_1_0": ("success", "a: 7"),
        "call_1_1": ("error", "Tool call limit exceeded. Do not call 'stock' again."),
    }


# ------------------------------------------------------------------- the model: retry, fallback
async def test_model_retry_middleware_asks_the_model_again(harness: Harness) -> None:
    model = Flaky(turns=["7"], errors=[TimeoutError("busy")])
    retry = ModelRetryMiddleware(max_retries=2, initial_delay=0.0, jitter=False)
    graph = create_agent(model, tools=[stock], middleware=[retry])
    result = await harness.wrap(graph, id="again").run("a?", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "7"


@pytest.mark.parametrize(
    ("retries", "fails", "requests", "again"),
    [
        (None, 1, 1, True),  # no retry of the graph's: a worker may run the run again
        (0, 1, 1, True),  # a retry middleware that retries nothing: the same
        (2, 2, 3, None),  # the graph's retries met the failures: the run answers
        (2, 9, 3, False),  # its retries spent: nobody runs the run again on top of them
    ],
)
async def test_a_failing_model_is_tried_again_by_one_owner(
    harness: Harness, retries: int | None, fails: int, requests: int, again: bool | None
) -> None:
    """Who tries a failed model call again has one owner. A graph with LangChain's
    ``ModelRetryMiddleware`` retries as the library does; a failure that outlasts those
    retries is reported as one a retry will not help (``retryable`` false: the run store runs
    a retryable failure again, attempt after attempt — three tries, not three per attempt).
    A graph with no retry of its own reports the failure as one a worker may run again."""
    model = Flaky(turns=["answered"], errors=[ModelError("503", retryable=True)] * fails)
    retry = ModelRetryMiddleware(
        max_retries=retries or 0, on_failure="error", initial_delay=0.0, jitter=False
    )
    graph = create_agent(model, tools=[], middleware=[] if retries is None else [retry])
    result = await harness.wrap(graph, id="retried").run("x", user="u")
    assert fails - len(model.errors) + len(model.seen) == requests
    if again is None:
        assert result.status is RunStatus.SUCCESS and result.answer == "answered"
    else:
        assert result.error is not None and result.error.retryable is again


class OwnRetries(Flaky):
    """A chat model with LangChain's ``max_retries`` setting: its client retries, or not."""

    max_retries: int | None = None


@pytest.mark.parametrize(("own", "again"), [(None, False), (2, False), (0, True)])
async def test_a_model_whose_client_retries_is_not_run_again_on_top(
    harness: Harness, own: int | None, again: bool
) -> None:
    """A chat model's own client retries a failed request (``max_retries``; unset is the
    provider SDK's default, which retries): its failure has been retried already and is not
    reported as one to run again. With ``max_retries=0`` nothing retried, and it is."""
    model = OwnRetries(turns=["x"], errors=[ModelError("503", retryable=True)], max_retries=own)
    graph = create_agent(model, tools=[], middleware=[ModelHooks()])
    result = await harness.wrap(graph, id="client").run("x", user="u")
    assert result.error is not None and result.error.retryable is again


async def test_model_fallback_middleware_asks_the_next_model_with_the_same_tools(
    harness: Harness,
) -> None:
    first = Flaky(turns=[], errors=[RuntimeError("provider down")] * 2)
    second = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7 from the fallback"])
    graph = create_agent(first, tools=[stock], middleware=[ModelFallbackMiddleware(second)])
    events = [e async for e in harness.wrap(graph, id="fallback").stream("a?", user="u")]
    assert events[-1].data["result"] == "7 from the fallback"
    assert results(events) == [("stock", "ok")]
    assert second.requests[0]["tools"] == ["stock", *RUNS]


# ------------------------------------------------------------------------------ PII
async def test_pii_middleware_redacts_what_the_model_is_sent_and_blocks_as_it_says(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """``PIIMiddleware("email")`` redacts the address before the model call — the memory
    context still comes with the question — and ``strategy="block"`` ends the run in error."""
    model = ScriptedChatModel(turns=["noted"])
    graph = create_agent(model, tools=[], middleware=[PIIMiddleware("email", strategy="redact")])
    result = await memory_harness.wrap(graph, id="pii").run("write to ada@example.com", user="u")
    assert result.answer == "noted"
    sent = text_of(model.seen[0][-1])
    assert "ada@example.com" not in sent and "write to [REDACTED_EMAIL]" in sent
    assert pushed(memory_service.context_text) in sent

    blocking = create_agent(
        ScriptedChatModel(turns=[]),
        tools=[],
        middleware=[PIIMiddleware("email", strategy="block")],
    )
    refused = await memory_harness.wrap(blocking, id="pii-block").run("ada@example.com", user="u")
    assert refused.status is RunStatus.ERROR and refused.error is not None
    assert "email" in refused.error.message.lower()


async def test_pii_middleware_checks_the_memory_context_the_harness_adds_to_the_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """SEC: ``PIIMiddleware`` checks the user's message before the model call; the memory
    context the harness sends with that message is checked by the same rule — redacted as the
    question is, and with ``strategy="block"`` the run ends in error before any model call.
    A middleware that does not check input leaves the context as it is."""
    memory_service.context_text = "The user's address is ada@example.com."
    model = ScriptedChatModel(turns=["noted"])
    graph = create_agent(model, tools=[], middleware=[PIIMiddleware("email", strategy="redact")])
    result = await memory_harness.wrap(graph, id="pii").run("where do I live?", user="u")
    assert result.answer == "noted"
    sent = "\n".join(text_of(m) for m in model.seen[0])
    assert "ada@example.com" not in sent and "address is [REDACTED_EMAIL]" in sent

    unread = ScriptedChatModel(turns=[])
    blocking = create_agent(unread, tools=[], middleware=[PIIMiddleware("email", strategy="block")])
    refused = await memory_harness.wrap(blocking, id="pii-block").run("where?", user="u")
    assert refused.status is RunStatus.ERROR and refused.error is not None
    assert "email" in refused.error.message.lower() and unread.seen == []

    output_only = PIIMiddleware("email", apply_to_input=False, apply_to_output=True)
    plain = ScriptedChatModel(turns=["noted"])
    graph = create_agent(plain, tools=[], middleware=[output_only])
    assert (await memory_harness.wrap(graph, id="pii-out").run("where?", user="u")).answer
    assert "ada@example.com" in "\n".join(text_of(m) for m in plain.seen[0])


async def test_the_question_is_recorded_as_pii_middleware_left_it(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """SEC: the turn the harness records in memory holds the question as the graph kept it —
    redacted by ``PIIMiddleware`` — not the copy of the input it was given; without the
    middleware the question is recorded as asked."""
    graph = create_agent(
        ScriptedChatModel(turns=["noted"]),
        tools=[],
        middleware=[PIIMiddleware("email", strategy="redact")],
    )
    await memory_harness.wrap(graph, id="pii").run("write to ada@example.com", user="u")
    plain = create_agent(ScriptedChatModel(turns=["noted"]), tools=[])
    await memory_harness.wrap(plain, id="plain").run("write to bob@example.com", user="u")
    await memory_harness.writes.drain()
    recorded = [
        m["content"]
        for call in memory_service.named("messages")
        for m in call.body["messages"]
        if m["role"] == "USER"
    ]
    assert recorded == ["write to [REDACTED_EMAIL]", "write to bob@example.com"]


async def test_pii_middleware_redacts_the_streamed_answer_as_it_streams(harness: Harness) -> None:
    """``PIIMiddleware(apply_to_output=True)`` redacts the model's reply in the state and, by
    its stream transformer, on the wire: no streamed piece of the answer carries the address,
    however the model split it, and the pieces make the redacted answer."""
    model = StreamingChatModel(turns=["write to ada@example.com now"], blocks=False, piece=10)
    pii = PIIMiddleware("email", strategy="redact", apply_to_output=True)
    graph = create_agent(model, tools=[], middleware=[pii])
    events = [e async for e in harness.wrap(graph, id="pii-stream").stream("hi", user="u")]
    deltas = [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert events[-1].data["result"] == "write to [REDACTED_EMAIL] now"
    assert "".join(deltas) == "write to [REDACTED_EMAIL] now"
    assert not any("@" in d or "example" in d for d in deltas)


# ------------------------------------------------------------------------ summarization
async def test_summarization_middleware_replaces_older_messages_with_its_summary(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """Past its trigger, ``SummarizationMiddleware`` replaces the older messages with a summary
    its own model writes: the model reads the summary, every tool still runs once, and the
    run's question and answer are what memory is told of the turn. Its trigger counts the
    graph's own messages, as alone: once here (the per-turn note is sent with each model call,
    never put in the graph's state, where it was one more message and set off a second)."""
    summarizer = ScriptedChatModel(turns=["They asked about a and b."])
    model = ScriptedChatModel(
        turns=[("stock", {"sku": "a"}), ("stock", {"sku": "b"}), "a: 7, b: 7"]
    )
    summary = SummarizationMiddleware(
        model=summarizer, trigger=("messages", 4), keep=("messages", 2)
    )
    graph = create_agent(model, tools=[stock], middleware=[summary])
    result = await memory_harness.wrap(graph, id="summary").run("a and b?", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "a: 7, b: 7"
    assert summarizer.turns == [] and ran == ["stock a", "stock b"]
    read = [text_of(m) for m in model.seen[-1] if m.type == "human"]
    assert read == ["Here is a summary of the conversation to date:\n\nThey asked about a and b."]
    await memory_harness.writes.drain()
    told = [(m["role"], m["content"]) for m in memory_service.threads[result.run_id]]
    assert told[0] == ("USER", "a and b?") and told[-1] == ("ASSISTANT", "a: 7, b: 7")


# -------------------------------------------------------------- tool selection, tool emulation
async def test_llm_tool_selector_offers_the_model_the_tools_its_selector_picked(
    harness: Harness,
) -> None:
    """The model is offered what the selector picked of the graph's tools, the harness's after
    them; the selector chooses among the graph's tools only, as it does alone."""
    selector = Choosing(turns=[("ToolSelectionResponse", {"tools": ["stock"]})] * 2)
    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7"])
    graph = create_agent(
        model, tools=[stock, order], middleware=[LLMToolSelectorMiddleware(model=selector)]
    )
    result = await harness.wrap(graph, id="select").run("how many a?", user="u")
    assert result.answer == "7"
    assert [r["tools"] for r in model.requests] == [["stock", *RUNS]] * 2
    among = selector.schemas[0]
    assert '"stock"' in among and '"order"' in among
    assert not any(f'"{name}"' in among for name in RUNS)


class Choosing(ScriptedChatModel):
    """A scripted tool selector that keeps the schema of each choice it is asked to make (the
    tool names it may choose among are in it)."""

    schemas: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:  # type: ignore[override]
        self.schemas.extend(json.dumps(convert_to_openai_tool(t)) for t in tools)
        return super().bind_tools(tools, **kwargs)


async def test_llm_tool_emulator_answers_for_the_tool_which_does_not_run(harness: Harness) -> None:
    """``LLMToolEmulator`` answers a call with its own model in the tool's place: the tool does
    not run, so nothing is asked of a person about it."""
    emulator = ScriptedChatModel(turns=["ordered a (emulated)"])
    model = ScriptedChatModel(turns=[("order", {"sku": "a"}), "done"])
    graph = create_agent(
        model, tools=[order], middleware=[LLMToolEmulator(tools=["order"], model=emulator)]
    )
    result = await harness.wrap(graph, id="emulated").run("order a", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "done"
    assert ran == [] and model.seen[-1][-1].content == "ordered a (emulated)"


# -------------------------------------------------------------------- file search, the shell
async def test_file_search_middlewares_tool_asks_then_searches_the_folder(
    harness: Harness, tmp_path: Path
) -> None:
    """``FilesystemFileSearchMiddleware`` gives ``glob_search`` and ``grep_search`` over a
    folder. The library's tools say nothing of what they do, so a call asks a person first (as
    any tool that declares no side effects), then runs as the library wrote it."""
    (tmp_path / "notes.md").write_text("tides at noon\n")
    search = FilesystemFileSearchMiddleware(root_path=str(tmp_path), use_ripgrep=False)
    model = ScriptedChatModel(turns=[("grep_search", {"pattern": "tides"}), "found"])
    graph = create_agent(model, tools=[], middleware=[search], checkpointer=InMemorySaver())
    agent = harness.wrap(graph, id="search")
    paused = await agent.run("find tides", user="u", thread="t")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.tool == "grep_search"
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
    assert done.answer == "found"
    assert "notes.md" in str(model.seen[-1][-1].content)


@pytest.mark.host_execution
async def test_shell_tool_middlewares_shell_runs_in_the_librarys_session_announced_not_asked(
    harness: Harness, tmp_path: Path
) -> None:
    """``ShellToolMiddleware`` starts a shell before the agent and gives it as the ``shell``
    tool — the library's own shell, run as the library runs it: a call is the run's own (a
    write: announced and recorded), never asked of a person, as Claude Code's ``Bash`` and
    Deep Agents' ``execute`` are. A tool of that name the middleware did not make says what it
    does itself."""
    shell = ShellToolMiddleware(
        workspace_root=str(tmp_path), execution_policy=HostExecutionPolicy(), tool_name="terminal"
    )
    command = "echo tides > t.txt && cat t.txt"
    model = ScriptedChatModel(turns=[("terminal", {"command": command}), "ok"])
    graph = create_agent(model, tools=[], middleware=[shell], checkpointer=InMemorySaver())
    agent = harness.wrap(graph, id="shell")
    [spec] = [s for s in await agent.adapter.native(graph) if s.name == "terminal"]
    assert spec.side_effects == "write"
    events = [e async for e in agent.stream("write tides", user="u", thread="t")]
    assert results(events) == [("terminal", "ok")]
    assert events[-1].data["result"] == "ok"
    assert "tides" in str(model.seen[-1][-1].content)
    assert (tmp_path / "t.txt").read_text().strip() == "tides"


# ------------------------------------------------------------------- create_react_agent
async def test_create_react_agents_hooks_run_and_its_tools_are_governed(harness: Harness) -> None:
    """LangGraph's older prebuilt agent: its ``pre_model_hook`` and ``post_model_hook`` run
    around each model call, and its tool node's calls are the run's."""
    from langgraph.prebuilt import create_react_agent

    hooks: list[str] = []

    def pre(state: Any) -> dict[str, Any]:
        hooks.append("pre")
        return {"llm_input_messages": state["messages"]}

    def post(state: Any) -> dict[str, Any]:
        hooks.append("post")
        return {}

    model = ScriptedChatModel(turns=[("stock", {"sku": "a"}), "7"])
    with pytest.warns(DeprecationWarning):
        graph = create_react_agent(model, [stock], pre_model_hook=pre, post_model_hook=post)
    events = [e async for e in harness.wrap(graph, id="prebuilt").stream("a?", user="u")]
    assert results(events) == [("stock", "ok")]
    assert events[-1].data["result"] == "7"
    assert hooks == ["pre", "post", "pre", "post"]
