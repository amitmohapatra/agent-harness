"""The harness's LangChain middleware, each on a plain ``create_agent`` graph and a scripted
chat model: the run's tools per model call and their order, the model call's hooks, span,
limit and errors, the step limit, the stall guard, the bounded results, the summary that keeps
the task, and the checkpoint kept in the run."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import httpx2
import openai
import pytest
from bifrost_sdk import RETRYABLE
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.today import dated
from trellis import Harness, Hooks, Settings, current, tool
from trellis.contracts import ConfigurationError, ModelError, RunStatus
from trellis.harness import middleware as ours
from trellis.harness.adapters.langgraph import HARNESS_TOOLS, LangGraphAdapter
from trellis.harness.middleware import (
    FAILING,
    READ_FILE,
    HarnessTools,
    ModelHooks,
    RunCheckpointer,
    StallGuard,
    _HarnessToolsState,
    model_error,
    step_limit,
)
from trellis.harness.prompts import ResolvedPrompt, stored
from trellis.harness.tools.bridge import STALLED
from trellis.harness.tools.query import NOT_KEPT
from trellis.harness.tools.results import PREFIX as READ_PREFIX

#: These tests are about what a write does once it runs, not whether it asks.
pytestmark = pytest.mark.usefixtures("writes_unasked")


@tool(side_effects="read")
def look(item: str) -> str:
    """Look an item up."""
    return f"{item} found"


@tool(side_effects="write")
def note(text: str) -> str:
    """Write a note."""
    return f"noted {text}"


def graph(model: Any, *middleware: Any, **kwargs: Any) -> Any:
    return create_agent(model, middleware=list(middleware), **kwargs)


def tool_messages(model: ScriptedChatModel, call: int) -> list[tuple[str, Any]]:
    return [(m.tool_call_id, m.content) for m in model.seen[call] if isinstance(m, ToolMessage)]


# --------------------------------------------------------------------------- HarnessTools
async def test_a_graph_with_harness_tools_takes_the_runs_tools_sorted_per_call(
    harness: Harness,
) -> None:
    zeta = tool(lambda: "z", name="zeta", side_effects="read")
    alpha = tool(lambda: "a", name="alpha", side_effects="read")
    model = ScriptedChatModel(turns=[("zeta", {}), "done"])
    target = graph(model, HarnessTools(), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="sorted", without={"runs"}), [zeta, alpha])
    assert isinstance(agent.adapter, LangGraphAdapter)
    assert (agent.adapter.fixed_tools, agent.adapter.narrows) == (False, "turn")
    assert HARNESS_TOOLS in _HarnessToolsState.__annotations__  # how the harness tells
    result = await agent.run("x", user="u")
    assert result.answer == "done"
    assert [r["tools"] for r in model.requests] == [["alpha", "zeta"], ["alpha", "zeta"]]
    assert tool_messages(model, 1) == [("call_1_0", "z")]


async def test_a_graphs_own_tools_stay_beside_the_runs(harness: Harness) -> None:
    @tool(side_effects="read")
    def own(x: str) -> str:
        """The graph's own tool, not the harness's."""
        return x

    from langchain_core.tools import tool as lc_tool

    @lc_tool
    def mine(x: str) -> str:
        """Bound when the graph is built."""
        return f"mine {x}"

    mine.metadata = {"side_effects": "read"}

    model = ScriptedChatModel(turns=[("mine", {"x": "1"}), "done"])
    target = graph(model, HarnessTools(), tools=[mine])
    agent = arm(harness.wrap(target, id="own", without={"runs"}), [look])
    assert (await agent.run("x", user="u")).answer == "done"
    assert model.requests[0]["tools"] == ["mine", "look"]  # the graph's own first, the run's after
    assert tool_messages(model, 1) == [("call_1_0", "mine 1")]


async def test_outside_a_run_harness_tools_step_aside() -> None:
    model = ScriptedChatModel(turns=["hello"])
    target = graph(model, HarnessTools(), ModelHooks())
    state = await target.ainvoke({"messages": [HumanMessage("hi")]})
    assert state["messages"][-1].content == "hello"
    assert model.requests[0] == {}  # no tools: the model is bound with nothing


async def test_writes_run_one_at_a_time_in_the_models_order_beside_the_reads(
    harness: Harness,
) -> None:
    happened: list[str] = []
    together = asyncio.Barrier(2)

    @tool(side_effects="read")
    async def price(sku: str) -> str:
        """A price."""
        happened.append(f"price {sku}")
        await asyncio.wait_for(together.wait(), 1)
        return f"{sku}: 7"

    @tool(side_effects="write")
    async def order(sku: str) -> str:
        """Order a SKU."""
        happened.append(f"order {sku}")
        await asyncio.sleep(0.01 if sku == "b" else 0)
        happened.append(f"ordered {sku}")
        return f"ordered {sku}"

    batch = [("order", {"sku": "b"}), ("price", {"sku": "a"}), ("order", {"sku": "c"})]
    model = ScriptedChatModel(turns=[[*batch, ("price", {"sku": "b"})], "done"])
    target = graph(model, HarnessTools(), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="shop"), [price, order])
    result = await agent.run("x", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    ordered = [h for h in happened if h.startswith("order")]
    assert ordered == ["order b", "ordered b", "order c", "ordered c"]
    assert tool_messages(model, 1) == [
        ("call_1_0", "ordered b"),
        ("call_1_1", "a: 7"),
        ("call_1_2", "ordered c"),
        ("call_1_3", "b: 7"),
    ]


async def test_a_pause_in_a_step_keeps_what_finished_and_the_later_writes_wait(
    harness: Harness,
) -> None:
    ran: list[str] = []

    @tool(side_effects="read")
    async def confirm(item: str) -> str:
        """Ask a person whether an item is right."""
        answer = await current().ask(f"Is {item} right?")  # type: ignore[union-attr]
        ran.append(f"confirmed {item}")
        return str(answer)

    @tool(side_effects="read")
    async def slow(item: str) -> str:
        """Look an item up, slowly."""
        await asyncio.sleep(0.05)
        ran.append(f"looked {item}")
        return f"{item} found"

    @tool(side_effects="irreversible")
    def ship(item: str) -> str:
        """Ship an item."""
        ran.append(f"shipped {item}")
        return f"shipped {item}"

    @tool(side_effects="irreversible")
    def bill(item: str) -> str:
        """Bill an item."""
        ran.append(f"billed {item}")
        return f"billed {item}"

    batch = [
        ("ship", {"item": "c"}),
        ("confirm", {"item": "a"}),
        ("slow", {"item": "b"}),
        ("bill", {"item": "d"}),
    ]
    model = ScriptedChatModel(turns=[batch, "done"])
    target = graph(model, HarnessTools(), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="batch"), [confirm, slow, ship, bill])
    result = await agent.run("x", user="u")
    asked: list[tuple[str, int | None]] = []
    while result.status is RunStatus.PAUSED:
        interrupt = result.interrupt
        assert interrupt is not None
        call = interrupt.tool_call
        asked.append((interrupt.question, call.step if call else None))
        if call is None:
            result = await agent.resume(
                interrupt.interrupt_id, "answer", answer="yes", reviewer="r"
            )
        else:
            assert ran.index("looked b") >= 0  # the read beside the pause finished
            result = await agent.resume(interrupt.interrupt_id, "approve", reviewer="r")
    assert result.status is RunStatus.SUCCESS and result.answer == "done", result.error
    # every question once; the calls numbered in the model's order
    assert sorted(asked, key=str) == sorted(
        [
            ("Is a right?", None),
            ("Approve ship? ship is irreversible. Allow once, or deny.", 1),
            ("Approve bill? bill is irreversible. Allow once, or deny.", 4),
        ],
        key=str,
    )
    assert ran.count("looked b") == 1 and ran.count("shipped c") == 1
    assert ran.index("shipped c") < ran.index("billed d")  # the writes in the model's order
    assert len(model.seen) == 2  # resumed in place: the model was not asked again
    assert tool_messages(model, 1) == [
        ("call_1_0", "shipped c"),
        ("call_1_1", "yes"),
        ("call_1_2", "b found"),
        ("call_1_3", "billed d"),
    ]


async def test_without_a_checkpointer_a_pause_stops_the_later_writes_and_replays(
    harness: Harness,
) -> None:
    ran: list[str] = []

    @tool(side_effects="irreversible")
    def ship(item: str) -> str:
        """Ship an item."""
        ran.append(f"shipped {item}")
        return f"shipped {item}"

    script = ScriptedChatModel(turns=[[("ship", {"item": "a"}), ("ship", {"item": "b"})], "done"])
    # compiled with none, explicitly: a graph compiled with no word on it is given the run's
    target = graph(script, HarnessTools(), checkpointer=False)
    agent = arm(harness.wrap(target, id="replayed"), [ship])
    first = await agent.run("x", user="u")
    assert first.status is RunStatus.PAUSED and first.interrupt is not None
    assert ran == []
    script.turns = [[("ship", {"item": "a"}), ("ship", {"item": "b"})], "done"]
    second = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer="r")
    assert second.status is RunStatus.PAUSED and second.interrupt is not None
    assert ran == ["shipped a"]
    script.turns = [[("ship", {"item": "a"}), ("ship", {"item": "b"})], "done"]
    done = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="r")
    assert done.answer == "done" and ran == ["shipped a", "shipped b"]


# --------------------------------------------------------------------------- ModelHooks
class Recording(Hooks):
    def __init__(self) -> None:
        self.errors: list[Exception] = []

    async def on_error(self, stage: str, error: Exception) -> None:  # type: ignore[override]
        self.errors.append(error)


class Brief(AgentMiddleware):
    """A model call changed in LangChain's own slot, before the harness's ``ModelHooks``."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self.calls += 1
        return await handler(
            request.override(messages=[*request.messages, HumanMessage("be brief")])
        )


async def test_a_call_changed_before_model_hooks_is_the_one_made_and_the_span_carries_it_redacted(
    harness: Harness, spans: InMemorySpanExporter
) -> None:
    @tool(side_effects="read")
    def echo(text: str, api_key: str = "") -> str:
        """Say it back."""
        return text

    brief = Brief()
    secret = "sk-abcdefghijklmnopqrstu"
    model = ScriptedChatModel(
        turns=[("echo", {"text": "hi", "api_key": "k1"}), ("echo", {"text": secret}), "done"]
    )
    target = graph(model, HarnessTools(), brief, ModelHooks(), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="hooked"), [echo])
    await agent.run({"messages": [{"role": "user", "content": "go"}], "password": "pw"}, user="u")
    assert brief.calls == 3
    assert model.seen[0][-1].content == "be brief"  # the changed call was the one made
    chats = [s for s in spans.get_finished_spans() if s.name.startswith("chat ")]
    assert [s.name for s in chats] == ["chat model"] * 3
    text = str([dict(s.attributes or {}) for s in chats])
    # a call's arguments are kept structured, so the redactor sees each: a secret's name, a
    # credential's value, as the model sent them and as the next call carries them
    assert secret not in text and "k1" not in text
    assert "be brief" in text


async def test_a_chat_span_has_the_models_name_and_usage(spans: InMemorySpanExporter) -> None:
    class Counted(ScriptedChatModel):
        model_name: str = "provider/small"

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            result = super()._generate(messages, *args, **kwargs)
            message = cast(AIMessage, result.generations[0].message)
            message.usage_metadata = {"input_tokens": 9, "output_tokens": 2, "total_tokens": 11}
            message.response_metadata = {"model_name": "small", "finish_reason": "stop"}
            return result

    target = graph(Counted(turns=["hi"]), ModelHooks())
    await target.ainvoke({"messages": [HumanMessage("hello")]})
    [chat] = [s for s in spans.get_finished_spans() if s.name.startswith("chat ")]
    attributes = dict(chat.attributes or {})
    assert chat.name == "chat provider/small"
    assert attributes["gen_ai.usage.input_tokens"] == 9
    assert attributes["gen_ai.usage.output_tokens"] == 2
    assert attributes["gen_ai.response.model"] == "small"
    assert attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert attributes["langfuse.observation.output"] == "hi"


class Slow(ScriptedChatModel):
    async def _agenerate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(5)
        raise AssertionError("never")


async def test_a_model_call_past_its_time_is_a_retryable_model_error(harness: Harness) -> None:
    hooks = Recording()
    target = graph(Slow(turns=[]), ModelHooks(timeout=0.05))
    agent = harness.wrap(target, id="slow", hooks=[hooks])
    result = await agent.run("x", user="u")
    assert result.error is not None
    assert result.error.message == "the model did not answer within 0.05s: the step stalled"
    assert result.error.retryable and result.error.code == "MODEL_TIMEOUT"
    assert isinstance(hooks.errors[0], ModelError)
    with pytest.raises(ModelError, match="did not answer"):
        await graph(Slow(turns=[]), ModelHooks(timeout=0.05)).ainvoke(
            {"messages": [HumanMessage("x")]}
        )


async def test_the_run_time_left_bounds_a_model_call(harness: Harness) -> None:
    target = graph(Slow(turns=[]), ModelHooks())
    result = await harness.wrap(target, id="late").run("x", user="u", run_timeout=0.1)
    assert result.status is RunStatus.TIMEOUT


def test_the_model_clients_errors_say_whether_a_retry_may_pass() -> None:
    request = httpx2.Request("POST", "http://gateway/v1/chat/completions")

    def status(code: int) -> Exception:
        response = httpx2.Response(code, request=request, json={"error": {"message": "no"}})
        return openai.APIStatusError("no", response=response, body=None)

    late = model_error(openai.APITimeoutError(request))
    assert isinstance(late, ModelError) and late.retryable
    gone = model_error(openai.APIConnectionError(request=request))
    assert isinstance(gone, ModelError) and gone.retryable
    for code, retryable in ((429, True), (500, True), (503, True), (408, True), (400, False)):
        error = model_error(status(code))
        assert isinstance(error, ModelError)
        assert (error.retryable, error.details["status"]) == (retryable, code)
        assert f"({code})" in error.message
    other = ValueError("x")
    assert model_error(other) is other


def test_a_model_status_is_retryable_exactly_where_the_gateway_client_says() -> None:
    """One set of retryable statuses for every model call: bifrost-sdk's ``RETRYABLE``, the one
    the gateway client and the memory service retry on (duplication audit C1)."""
    request = httpx2.Request("POST", "http://gateway/v1/chat/completions")
    differ = []
    for code in range(400, 600):
        response = httpx2.Response(code, request=request, json={"error": {"message": "no"}})
        error = model_error(openai.APIStatusError("no", response=response, body=None))
        assert isinstance(error, ModelError)
        if error.retryable != (code in RETRYABLE):
            differ.append(code)
    assert differ == []


async def test_a_model_client_error_reaches_the_run_as_a_model_error(harness: Harness) -> None:
    class Limited(ScriptedChatModel):
        async def _agenerate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            request = httpx2.Request("POST", "http://gateway/v1/chat/completions")
            response = httpx2.Response(429, request=request, json={})
            raise openai.RateLimitError("slow down", response=response, body=None)

    result = await harness.wrap(graph(Limited(turns=[]), ModelHooks()), id="limited").run(
        "x", user="u"
    )
    assert result.error is not None and result.error.retryable
    assert result.error.code == "MODEL_ERROR" and "(429)" in result.error.message


class Repository:
    """The gateway's prompt repository, as the harness reads it: a prompt with no variables and
    one with."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def resolve(self, name: str, version: str | None) -> ResolvedPrompt:
        self.asked.append(name)
        if name == "triage":
            return ResolvedPrompt(
                name="triage", version=str(len(self.asked) + 2), source="bifrost", selection="p-1"
            )
        return ResolvedPrompt(
            name=name,
            version="1",
            source="test",
            chat=(
                {"role": "system", "content": "Answer as {{who}}."},
                {"role": "user", "content": "An example."},
            ),
        )


async def test_a_stored_prompt_is_pinned_for_the_run_and_journaled(
    harness: Harness, spans: InMemorySpanExporter
) -> None:
    source = Repository()
    harness.prompts._resolve = source.resolve  # type: ignore[method-assign]

    @tool(side_effects="read")
    async def confirm(item: str) -> str:
        """Ask a person."""
        return str(await current().ask(f"{item}?"))  # type: ignore[union-attr]

    model = ScriptedChatModel(turns=[("confirm", {"item": "a"}), "done"])
    target = graph(
        model, HarnessTools(), ModelHooks(prompt=stored("triage")), checkpointer=RunCheckpointer()
    )
    agent = arm(harness.wrap(target, id="pinned"), [confirm])
    paused = await agent.run("x", user="u")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="r")
    assert done.answer == "done"
    assert source.asked == ["triage"]  # resolved once: the resume read the journal
    chats = [dict(s.attributes or {}) for s in spans.get_finished_spans() if "chat" in s.name]
    assert {c["trellis.prompt.version"] for c in chats} == {3}


async def test_any_other_prompt_is_rendered_into_the_instructions(harness: Harness) -> None:
    harness.prompts._resolve = Repository().resolve  # type: ignore[method-assign]
    model = ScriptedChatModel(turns=["done"])
    hooks = ModelHooks(prompt=stored("persona", who="a pirate"))
    agent = harness.wrap(graph(model, hooks, system_prompt="You sell."), id="persona")
    assert (await agent.run("x", user="u")).answer == "done"
    sent = model.seen[0]
    assert sent[0].content == dated("Answer as a pirate.\n\nYou sell.", hour=False)
    assert [m.content for m in sent[1:]] == ["An example.", "x"]
    unfilled = ModelHooks(prompt=stored("persona"))
    agent = harness.wrap(graph(ScriptedChatModel(turns=["x"]), unfilled), id="vars")
    failed = await agent.run("x", user="u")
    assert failed.error is not None and "needs who: pass them" in failed.error.message


async def test_a_prompt_needs_a_run_and_the_gateway(harness: Harness) -> None:
    hooks = ModelHooks(prompt=stored("triage"))
    with pytest.raises(ConfigurationError, match="pinned for a harness run"):
        await graph(ScriptedChatModel(turns=["x"]), hooks).ainvoke(
            {"messages": [HumanMessage("x")]}
        )
    agent = harness.wrap(graph(ScriptedChatModel(turns=["x"]), hooks), id="np")
    result = await agent.run("x", user="u")
    assert result.error is not None and "set LLM_GATEWAY=bifrost" in result.error.message
    with pytest.raises(ConfigurationError, match="seconds"):
        ModelHooks(timeout=0)


# --------------------------------------------------------------------------- the step limit
async def test_the_step_limit_is_langchains_model_call_limit_and_one_layer(
    harness: Harness,
) -> None:
    """``max_steps`` is counted by LangChain's ``ModelCallLimitMiddleware`` (duplication audit
    A7), and at the limit the model is called once more, told so and offered no tool: the run
    ends with its answer, one call past ``max_steps`` at most — ``PARTIAL``, as every other
    framework's own limit ends a run."""
    model = ScriptedChatModel(turns=[("look", {"item": "a"}), ("look", {"item": "b"}), "partial"])
    target = graph(
        model, HarnessTools(), step_limit(2, scoped=True), checkpointer=RunCheckpointer()
    )
    result = await arm(harness.wrap(target, id="limit"), [look]).run("x", user="u")
    assert result.status is RunStatus.PARTIAL, result.error
    assert result.answer == "partial"
    assert len(model.requests) == 3 and model.requests[-1]["tool_choice"] == "none"
    assert not hasattr(ours, "StepLimit") and not hasattr(ours, "LAST_STEP")


def test_the_step_limit_counts_the_run_or_the_invocation() -> None:
    per_run, per_invocation = step_limit(3, scoped=True), step_limit(3)
    assert isinstance(per_run, ModelCallLimitMiddleware)
    assert isinstance(per_invocation, ModelCallLimitMiddleware)
    assert per_run.name == per_invocation.name == "ModelCallLimitMiddleware"
    # LangChain's own limit one call past max_steps: the backstop after the last answer
    assert (per_run.thread_limit, per_run.run_limit) == (4, None)
    assert (per_invocation.thread_limit, per_invocation.run_limit) == (None, 4)
    for wrong in (0, True):
        with pytest.raises(ConfigurationError, match="max_steps is a number of model calls"):
            step_limit(wrong)


async def test_the_step_limit_given_no_number_is_twelve_steps(harness: Harness) -> None:
    """``step_limit()`` with no argument is the documented default: 12 model calls that may
    call tools, then the one that answers (as ``middleware()`` and ``ReAct`` have it)."""
    default, twelve = step_limit(), step_limit(12)
    assert isinstance(default, ModelCallLimitMiddleware)
    assert isinstance(twelve, ModelCallLimitMiddleware)
    assert default.run_limit == twelve.run_limit == 13
    calls = [("look", {"item": str(n)}) for n in range(12)]
    model = ScriptedChatModel(turns=[*calls, "partial"])
    target = graph(model, HarnessTools(), step_limit(), checkpointer=RunCheckpointer())
    result = await arm(harness.wrap(target, id="default-limit"), [look]).run("x", user="u")
    assert result.status is RunStatus.PARTIAL, result.error
    assert len(model.requests) == 13 and model.requests[-1]["tool_choice"] == "none"


# --------------------------------------------------------------------------- StallGuard
async def test_the_same_call_repeated_ends_with_one_answer_and_no_tool(harness: Harness) -> None:
    """A stall is not run again: the model is told so and answers with what it has, offered
    no tool (``tool_choice="none"``) — the user gets an answer saying what went wrong."""
    look_a: Any = ("look", {"item": "a"})
    model = ScriptedChatModel(turns=[look_a, look_a, look_a, "the lookup keeps failing: no answer"])
    target = graph(model, HarnessTools(), StallGuard(3), checkpointer=RunCheckpointer())
    result = await arm(harness.wrap(target, id="stall"), [look]).run("x", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == "the lookup keeps failing: no answer"
    told = model.seen[-1]
    assert told[-1].content == STALLED.format(tool="look", times=3)
    # the stalled call itself is not replayed: the step before it is the last one run
    assert [type(m).__name__ for m in told[-3:]] == ["AIMessage", "ToolMessage", "HumanMessage"]
    assert model.requests[-1]["tool_choice"] == "none"
    with pytest.raises(ConfigurationError):
        StallGuard(1)


async def test_a_call_that_failed_each_time_stalls_with_the_other_tools_still_offered(
    harness: Harness,
) -> None:
    """A stall on a call that failed every time (a source down, a scan timing out) holds back
    that tool alone: the model is told not to call it again and may get what it needs from
    another tool, else answer (advdata-09: two bin scans timed out, the third was a stall, and
    with every tool held back the stock it could read in one call was never read). Called again
    all the same, the held-back tool stops the run, as a stall answered with a call does."""

    @tool(side_effects="read")
    def scan(item: str) -> str:
        """Scan the bins for an item."""
        raise TimeoutError("scan timed out")

    scan_a: Any = ("scan", {"item": "a"})
    model = ScriptedChatModel(turns=[scan_a, scan_a, scan_a, ("look", {"item": "a"}), "a found"])
    target = graph(model, HarnessTools(), StallGuard(3), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="elsewhere", without={"runs"}), [scan, look])
    result = await agent.run("x", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == "a found"
    stalled = model.seen[3][-1].content
    assert stalled == ours.STALLED_ELSEWHERE.format(tool="scan", times=3)
    assert "scan" not in model.requests[3]["tools"] and "look" in model.requests[3]["tools"]
    assert model.requests[3].get("tool_choice") != "none"
    assert tool_messages(model, 4)[-1][1] == "a found"  # the other tool ran

    again = ScriptedChatModel(turns=[scan_a, scan_a, scan_a, scan_a])
    target = graph(again, HarnessTools(), StallGuard(3), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="elsewhere-2", without={"runs"}), [scan, look])
    result = await agent.run("x", user="u")
    assert result.error is not None and "3 times in a row (a stall)" in result.error.message


async def test_a_stall_outside_a_run_ends_with_one_answer_too() -> None:
    def step(n: int) -> list[Any]:
        call = {"name": "nothing", "args": {}, "id": f"c{n}", "type": "tool_call"}
        return [AIMessage(content="", tool_calls=[call]), ToolMessage("no", tool_call_id=f"c{n}")]

    model = ScriptedChatModel(turns=[("nothing", {}), "gave up"])
    state = await graph(model, StallGuard(3)).ainvoke(
        {"messages": [HumanMessage("x"), *step(1), *step(2)]}
    )
    assert state["messages"][-1].content == "gave up"


async def test_a_stall_with_no_answer_then_stops_the_run(harness: Harness) -> None:
    look_a: Any = ("look", {"item": "a"})
    model = ScriptedChatModel(turns=[look_a, look_a, look_a, look_a])
    target = graph(model, HarnessTools(), StallGuard(3), checkpointer=RunCheckpointer())
    result = await arm(harness.wrap(target, id="stall-none"), [look]).run("x", user="u")
    assert result.error is not None
    assert result.error.message == (
        "stopped: the model called 'look' with the same arguments 3 times in a row (a stall)"
    )


async def test_steps_in_which_every_call_failed_end_with_one_answer(harness: Harness) -> None:
    @tool(side_effects="read")
    def flaky(n: int) -> str:
        """Fails for odd numbers."""
        if n % 2:
            raise ValueError("odd")
        return "even"

    model = ScriptedChatModel(
        turns=[
            ("flaky", {"n": 1}),
            ("flaky", {"n": 2}),  # one success resets the streak
            [("flaky", {"n": 3}), ("nope", {})],
            ("flaky", {"n": 5}),
            ("flaky", {"x": "bad"}),
            "every call failed",
            "never",
        ]
    )
    target = graph(model, HarnessTools(), StallGuard(), checkpointer=RunCheckpointer())
    result = await arm(harness.wrap(target, id="flaky"), [flaky]).run("x", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == "every call failed"
    assert model.seen[-1][-1].content == FAILING.format(steps=3)
    assert model.requests[-1]["tool_choice"] == "none"
    assert model.turns == ["never"]


# --------------------------------------------------------------------------- read back
async def test_read_file_pages_a_result_of_the_conversation_by_its_calls_id(
    harness: Harness,
) -> None:
    """A result the request no longer shows (cleared) is read back with ``read_file`` by Deep
    Agents' path for its call, paged as a kept result is (``tools.results``: one paging)."""

    @tool(side_effects="read")
    def dump() -> str:
        """A long result."""
        return "\n".join(f"row {n}" for n in range(100))

    path = f"{READ_PREFIX}/call_1_0"
    model = ScriptedChatModel(
        turns=[
            ("dump", {}),
            (READ_FILE, {"file_path": path, "offset": 10, "limit": 3}),
            (READ_FILE, {"file_path": path, "offset": 98}),
            (READ_FILE, {"file_path": f"{READ_PREFIX}/nope"}),
            "done",
        ]
    )
    target = graph(model, HarnessTools(), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="reader"), [dump])
    assert (await agent.run("x", user="u")).answer == "done"
    assert tool_messages(model, 2)[-1][1] == (
        f'11  row 10\n12  row 11\n13  row 12\n…[87 more lines: read_file(file_path="{path}", '
        "offset=13)]"
    )
    assert tool_messages(model, 3)[-1][1] == " 99  row 98\n100  row 99"  # what is left
    # a path no result of the conversation was at: not kept here, never "call it again"
    assert tool_messages(model, 4)[-1][1] == NOT_KEPT.format(path=f"{READ_PREFIX}/nope")


# --------------------------------------------------------------------------- RunCheckpointer
async def test_every_checkpoint_is_kept_and_lives_in_memory_outside_a_run() -> None:
    saver = RunCheckpointer()
    model = ScriptedChatModel(turns=["one", "two"])
    target = graph(model, checkpointer=saver)
    config: Any = {"configurable": {"thread_id": "t"}}
    await target.ainvoke({"messages": [HumanMessage("a")]}, config)
    await target.ainvoke({"messages": [HumanMessage("b")]}, config)
    assert list(saver._threads["t"]) == [""]  # one namespace
    state = await target.aget_state(config)
    assert [m.content for m in state.values["messages"]] == ["a", "one", "b", "two"]
    found = [c async for c in saver.alist(config)]
    assert len(found) > 2 and found[0].parent_config is not None
    latest = found[0].config
    assert await saver.aget_tuple(latest) is not None
    assert await saver.aget_tuple(found[0].parent_config) is not None  # kept: time travel
    assert [c async for c in saver.alist(None, filter={"source": "nope"})] == []
    assert len([c async for c in saver.alist(None, before=latest)]) == len(found) - 1
    assert len([c async for c in saver.alist(None, limit=1)]) == 1
    await saver.adelete_thread("t")
    assert await saver.aget_tuple(config) is None


async def test_a_deep_agents_delta_channels_come_back_whole_from_the_latest_checkpoint() -> None:
    """Deep Agents keeps ``messages`` and ``files`` as deltas (a snapshot every 50 updates): from
    the latest checkpoint only, a fresh graph — another worker — rebuilds both whole, pauses
    and continues."""
    from deepagents import create_deep_agent
    from langchain_core.tools import tool as lc_tool
    from langgraph.types import Command, interrupt

    @lc_tool
    def ask(question: str) -> str:
        """Ask a person."""
        return str(interrupt({"question": question}))

    turns: list[Any] = [
        ("write_file", {"file_path": f"/n{n}.txt", "content": f"note {n}"}) for n in range(60)
    ]
    saver = RunCheckpointer()
    first = ScriptedChatModel(turns=[*turns, ("ask", {"question": "ok?"})])
    config: Any = {"configurable": {"thread_id": "t"}, "recursion_limit": 1000}
    paused = await create_deep_agent(first, tools=[ask], checkpointer=saver).ainvoke(
        {"messages": [HumanMessage("go")]}, config
    )
    assert paused["__interrupt__"] and len(paused["files"]) == 60
    deltas = saver._threads["t"][""]["deltas"]
    assert set(deltas) == {"files", "messages"}
    assert all(d["seed"] is not None for d in deltas.values())  # a snapshot was taken
    assert all(len(d["writes"]) < 60 for d in deltas.values())  # and the writes since only
    other = create_deep_agent(ScriptedChatModel(turns=["done"]), tools=[ask], checkpointer=saver)
    state = await other.aget_state(config)
    assert len(state.values["messages"]) == len(paused["messages"]) == 122
    assert len(state.values["files"]) == 60
    done = await other.ainvoke(Command(resume="yes"), config)
    assert done["messages"][-1].content == "done" and len(done["files"]) == 60
    assert [m.content for m in done["messages"]][-2] == "yes"


def test_the_delta_history_of_a_checkpoint_not_kept_is_empty() -> None:
    saver = RunCheckpointer()
    config: Any = {"configurable": {"thread_id": "t", "checkpoint_ns": "", "checkpoint_id": "x"}}
    assert saver.get_delta_channel_history(config=config, channels=["messages"]) == {
        "messages": {"writes": []}
    }
    assert saver.get_delta_channel_history(config=config, channels=[]) == {}


def test_writes_are_kept_once_per_task_and_index_and_the_special_ones_replaced() -> None:
    saver = RunCheckpointer()
    config: Any = {"configurable": {"thread_id": "t", "checkpoint_ns": "", "checkpoint_id": "1"}}
    saver.put_writes(config, [("messages", "a")], "task")
    saver.put_writes(config, [("messages", "b")], "task")  # the same index: kept once
    saver.put_writes(config, [("__error__", "x")], "task")
    saver.put_writes(config, [("__error__", "y")], "task")  # a special one: replaced
    writes = saver._threads["t"][""]["writes"]
    assert [(w[3], saver._loaded(w[4])) for w in writes] == [("messages", "a"), ("__error__", "y")]


async def test_a_pause_resumes_in_place_in_another_process(harness: Harness) -> None:
    @tool(side_effects="irreversible")
    def ship(item: str) -> str:
        """Ship an item."""
        return f"shipped {item}"

    store = harness.runs
    first_model = ScriptedChatModel(turns=[("ship", {"item": "a"})])
    first = arm(
        harness.wrap(graph(first_model, HarnessTools(), checkpointer=RunCheckpointer()), id="ship"),
        [ship],
    )
    paused = await first.run("x", user="u")
    assert paused.interrupt is not None
    # another process: its own graph, its own (empty) checkpointer, the same run store
    async with Harness(config=Settings(), runs=store) as other:
        second_model = ScriptedChatModel(turns=["done"])
        second = arm(
            other.wrap(
                graph(second_model, HarnessTools(), checkpointer=RunCheckpointer()),
                id="ship",
            ),
            [ship],
        )
        done = await second.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert done.answer == "done", done.error
    assert len(second_model.seen) == 1  # the step that paused was not asked again
    assert tool_messages(second_model, 0) == [("call_1_0", "shipped a")]


def test_a_middleware_state_never_reaches_the_graphs_input_or_output() -> None:
    target = graph(ScriptedChatModel(turns=[]), HarnessTools(), StallGuard())
    schema = target.get_input_jsonschema()
    assert set(schema["properties"]) == {"messages"}


async def test_a_tool_that_asks_twice_is_answered_once_each(harness: Harness) -> None:
    @tool(side_effects="read")
    async def interview(name: str) -> str:
        """Ask two questions."""
        runtime = current()
        assert runtime is not None
        first = await runtime.ask("First?")
        second = await runtime.ask("Second?")
        return f"{first} then {second}"

    model = ScriptedChatModel(turns=[("interview", {"name": "a"}), "done"])
    target = graph(model, HarnessTools(), checkpointer=RunCheckpointer())
    agent = arm(harness.wrap(target, id="twice"), [interview])
    paused = await agent.run("x", user="u")
    assert paused.interrupt is not None and paused.interrupt.question == "First?"
    again = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="one", reviewer="r")
    # LangGraph hands the first answer back to the second question: it is passed over
    assert again.interrupt is not None and again.interrupt.question == "Second?"
    done = await agent.resume(again.interrupt.interrupt_id, "answer", answer="two", reviewer="r")
    assert done.answer == "done"
    assert tool_messages(model, 1) == [("call_1_0", "one then two")]


def test_the_helpers_read_what_they_are_given() -> None:
    from langchain.agents.middleware import ModelRequest, ModelResponse

    from trellis.harness.middleware import _named, _replied, _with_task

    assert _named({"type": "function", "function": {"name": "x"}}) == "x"
    assert _named({"name": "y"}) == "y"
    summary = HumanMessage("the summary", additional_kwargs={"lc_source": "summarization"})

    def request(messages: list[Any], state: list[Any]) -> Any:
        return ModelRequest(
            model=ScriptedChatModel(turns=[]), messages=messages, state={"messages": state}
        )

    # no user message to keep: nothing is put back; a summary in the state ends the head
    bare = request([summary], [SystemMessage("context", id="c")])
    assert _with_task(bare, None) is bare
    earlier = request([summary], [summary, HumanMessage("task", id="t")])
    assert _with_task(earlier, None) is earlier
    kept = request([summary], [SystemMessage("context", id="c"), HumanMessage("task", id="t")])
    assert [m.content for m in _with_task(kept, None).messages] == [
        "context",
        "task",
        "the summary",
    ]
    _replied(None, ModelResponse(result=[]))  # nothing the model said: nothing on the span


def test_the_task_kept_ahead_of_a_summary_is_the_runs_own_question() -> None:
    """Earlier turns replayed before the run's question (memory's window, or the run store's
    turns with memory off) are the summary's: what is put back before it is the run's question
    — not the oldest replayed one, which the model then answered again in its place (Deep
    Agents on a 6,000-token window: the first turn's figure given for each later question) —
    and not a message steered into the run."""
    from langchain.agents.middleware import ModelRequest

    from trellis.harness.middleware import STEERED, _with_task

    summary = HumanMessage("the summary", additional_kwargs={"lc_source": "summarization"})
    state = [
        SystemMessage("context", id="c"),
        HumanMessage("the first question", id="q0"),
        AIMessage("its answer", id="a0"),
        HumanMessage("the run's question", id="q1"),
        AIMessage("", id="a1"),
        HumanMessage("steered in", id="s", response_metadata={STEERED: "run-2"}),
    ]
    given = ModelRequest(
        model=ScriptedChatModel(turns=[]), messages=[summary], state={"messages": state}
    )
    said = [m.content for m in _with_task(given, None).messages]
    assert said == ["context", "the run's question", "the summary"]


class _CallsLost(AgentMiddleware):
    """Sends the model the conversation without its assistant messages' calls: as a stack
    that parts a call from its result would."""

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        kept = [m for m in request.messages if not (isinstance(m, AIMessage) and m.tool_calls)]
        return await handler(request.override(messages=kept))


async def test_a_result_without_its_call_fails_typed_and_is_never_sent(harness: Harness) -> None:
    """The last line before a model call: a tool result whose call is not in the assistant
    message before it is a request a provider refuses (400). The run fails with a typed error
    naming the step and the call, and the model is never sent it."""
    model = ScriptedChatModel(turns=[("look", {"item": "q"}), "done"])
    target = graph(model, HarnessTools(), _CallsLost(), ModelHooks())
    agent = arm(harness.wrap(target, id="lost", without={"runs"}), [look])
    result = await agent.run("x", user="u")
    assert result.error is not None and result.error.code == "MODEL_ERROR", result.error
    assert "call_1_0" in result.error.message and "step 2" in result.error.message
    assert len(model.seen) == 1  # the broken request was never sent
