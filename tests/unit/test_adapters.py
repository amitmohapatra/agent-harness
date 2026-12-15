"""Each adapter's four functions on their own: what the framework is given, what is read back
from it, and what a resume continues with — the shapes the integration tests do not reach."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import GraphOutput

from trellis.contracts import (
    ConfigurationError,
    Interrupt,
    InterruptDecision,
    InterruptReason,
    InterruptResolution,
    ToolCall,
)
from trellis.harness import budget
from trellis.harness.adapters import claude as claude_adapter
from trellis.harness.adapters import convert, detect
from trellis.harness.adapters.base import Invocation, Output, query_of
from trellis.harness.adapters.claude import (
    AUTO_MEMORY_ENV,
    CLI_MESSAGE_BYTES,
    CONFIG_ENV,
    MCP_OUTPUT_ENV,
    MCP_OUTPUT_TOKENS,
    OUTLIVES_THE_QUERY,
    QUESTION_TOOL,
    UNHELD_AGENTS,
    ClaudeAdapter,
    ClaudeRunError,
    config_folder,
    configured_servers,
)
from trellis.harness.adapters.function import FunctionAdapter
from trellis.harness.adapters.langgraph import (
    CONTEXT_MESSAGE_ID,
    LangGraphAdapter,
    bound_tools,
    hitl_response,
    is_hitl,
)
from trellis.harness.adapters.openai_agents import (
    EDITED,
    OpenAIAgentsAdapter,
    _arguments,
    _asked_with,
    _Continue,
)
from trellis.harness.bridges.claude import JournalSessions
from trellis.harness.evals import _unfenced
from trellis.harness.gateways import ProviderSDK
from trellis.harness.history import ASKED_WITH, Called, Said, Speaker
from trellis.harness.journal import Journal, Pending

# --------------------------------------------------------------------------- the query


def test_the_query_is_the_text_the_user_asked() -> None:
    assert query_of("plain") == "plain"
    assert query_of({"messages": [{"role": "user", "content": "in a state"}]}) == "in a state"
    assert query_of({"question": "  ", "prompt": "the first text field"}) == "the first text field"
    assert query_of({"count": 3}) == ""
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "latest"},
    ]
    assert query_of(messages) == "latest"
    assert query_of([HumanMessage(content="a LangChain message"), AIMessage(content="x")]) == (
        "a LangChain message"
    )
    assert query_of([{"role": "user", "content": [{"type": "image"}]}]) == ""
    assert query_of(42) == ""


# --------------------------------------------------------------------------- detection


@pytest.mark.parametrize("module", ["langgraph.fake", "agents.fake", "claude_agent_sdk.fake"])
def test_a_lookalike_from_a_framework_module_is_not_wrapped(module: str) -> None:
    lookalike = type("Graph", (), {"__module__": module})()
    with pytest.raises(ConfigurationError, match="cannot wrap Graph"):
        detect(lookalike)


def test_an_object_with_an_async_call_is_a_function_target() -> None:
    class Callable_:
        async def __call__(self, input: Any, agent: Any) -> Any:
            return input

    assert isinstance(detect(Callable_()), FunctionAdapter)


def test_no_tools_or_no_format_converts_to_nothing() -> None:
    assert convert("langchain", []) is None
    assert convert("none", [object()]) is None  # type: ignore[list-item]


# --------------------------------------------------------------------------- function


def test_a_function_gets_the_context_before_a_message_list() -> None:
    adapter = FunctionAdapter()
    messages = [{"role": "user", "content": "hi"}]
    assert adapter.prepare_input(None, messages, "ctx") == [
        {"role": "system", "content": "ctx"},
        *messages,
    ]
    assert adapter.prepare_input(None, "hi", "ctx") == "hi"  # read from agent.context instead
    assert adapter.extract(None, {"a": 1}).transcript == []


# --------------------------------------------------------------------------- Claude


def test_a_structured_input_is_the_prompt_as_json() -> None:
    prepared = ClaudeAdapter().prepare_input(None, {"order": 7}, None)
    assert (prepared.prompt, prepared.context) == ('{"order": 7}', None)


def _result(**fields: Any) -> ResultMessage:
    base: dict[str, Any] = {
        "subtype": "success",
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": False,
        "num_turns": 1,
        "session_id": "s",
    }
    return ResultMessage(**{**base, **fields})


def test_a_failed_cli_run_raises_with_its_errors() -> None:
    adapter = ClaudeAdapter()
    with pytest.raises(ClaudeRunError, match="rate limited; retry later"):
        adapter.extract(None, [_result(is_error=True, errors=["rate limited", "retry later"])])
    with pytest.raises(ClaudeRunError, match="error_max_budget_usd"):
        adapter.extract(None, [_result(is_error=True, subtype="error_max_budget_usd")])


def test_at_the_turn_limit_the_answer_is_what_claude_said_in_the_turn() -> None:
    """``error_max_turns`` is no failure: the run ends ``PARTIAL`` with the turn's last text
    of the main agent (a subagent's is not; an earlier turn's is not)."""
    earlier = AssistantMessage(content=[TextBlock(text="an injected turn's")], model="m")
    said = AssistantMessage(content=[TextBlock(text="half done")], model="m")
    inner = AssistantMessage(
        content=[TextBlock(text="a subagent's")], model="m", parent_tool_use_id="t1"
    )
    limited = _result(is_error=True, subtype="error_max_turns")
    adapter = ClaudeAdapter()
    assert adapter.extract(None, [said, inner, limited]).answer == "half done"
    injected = _result(result="x", origin={"kind": "task-notification"})
    assert adapter.extract(None, [earlier, injected, limited]).answer is None


def test_structured_output_outranks_the_result_text() -> None:
    said = AssistantMessage(
        content=[TextBlock(text="thinking"), ToolUseBlock("t", "x", {})], model="m"
    )
    empty = AssistantMessage(content=[TextBlock(text="")], model="m")  # says nothing: left out
    extracted = ClaudeAdapter().extract(
        None, [said, empty, _result(result="text", structured_output={"n": 1})]
    )
    assert extracted.answer == {"n": 1}
    assert extracted.transcript == [Said(Speaker.ASSISTANT, "thinking", (Called("t", "x"),))]


async def test_the_stream_yields_only_the_assistant_text(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = [
        AssistantMessage(content=[ToolUseBlock("t1", "mcp__trellis__x", {})], model="m"),
        AssistantMessage(content=[TextBlock(text=""), TextBlock(text="done")], model="m"),
        _result(
            result="done",
            total_cost_usd=0.25,
            usage={
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 4,
                "cache_creation_input_tokens": 3,
            },
        ),
    ]
    seen: list[ClaudeAgentOptions] = []

    async def query(prompt: str, options: ClaudeAgentOptions) -> Any:
        seen.append(options)
        for message in messages:
            yield message

    monkeypatch.setattr(claude_adapter, "_queried", query)
    spent: list[dict[str, Any]] = []
    monkeypatch.setattr(budget, "account", lambda runtime, **given: spent.append(given))
    replay = SimpleNamespace(journal=Journal())
    watched: list[tuple[str, str]] = []
    runtime = SimpleNamespace(
        pending=None,
        replay=replay,
        framework_options={},
        agent_id="a",
        attempt=1,
        parent=None,  # a run with no conversation of its own: a process of its own
        notification=None,  # no turn of the chat's own
        run_id="run_1",
        conversation="run_1",
        model_started=lambda key: watched.append(("started", key)),
        model_ended=lambda key: watched.append(("ended", key)),
        raise_stopped=lambda: None,  # no call stopped by the process's end
        offered=None,
        attended=False,
        may_ask=False,  # nobody reads it, its agent declares no ask_user (Runtime.may_ask)
        asks_natively=False,  # no own question tool offered (Runtime.asks_natively)
        tenant="default",
        user="u1",
        run_memory=None,  # memory off
        awaited=None,  # no wait on a person listed
        toolbox={},  # no ``schedule_task``: no hour said with the note
    )
    options = ClaudeAgentOptions(system_prompt="Mine.")

    async def rules(names: list[str], *, agent_id: str | None = None) -> dict[str, None]:
        return dict.fromkeys(names)  # no tool catalog: nothing set for any tool

    catalog = SimpleNamespace(rules=rules)
    gateway = SimpleNamespace(model_gateway=ProviderSDK(), _governance=lambda tenant: catalog)
    # given no skills (an agent's ``skills``): Claude Code's own listing budget
    runtime.agent = SimpleNamespace(
        harness=gateway, target=options, framework_options={}, skills=None
    )
    run = Invocation(runtime=runtime, tools=[])  # type: ignore[arg-type]
    adapter = ClaudeAdapter()
    native = adapter.prepare_input(None, "go", None)
    items = [i async for i in adapter.stream(options, native, run)]
    assert items[:-1] == ["done"]
    assert isinstance(items[-1], Output) and items[-1].value == messages
    # the query's usage and cost, read from its ResultMessage (cache reads and writes are input)
    assert spent == [
        {"model": None, "input_tokens": 17, "output_tokens": 5, "cached": 4, "written": 3}
        | {"written_1h": 0, "cost": 0.25}
    ]
    # the query watched for a stall from its start, anew at each message, until it ended
    assert watched[0] == ("started", "claude_agent_sdk") and watched[-1][0] == "ended"
    assert watched.count(("started", "claude_agent_sdk")) == 1 + len(messages)
    # no context and no harness tools: the options as they were, the permission check and
    # the room for a large tool result and the run's journal as the session store added
    [sent] = seen
    assert callable(sent.can_use_tool) and sent.resume is None  # what Claude Code asks
    assert sent.hooks is not None and len(sent.hooks["PreToolUse"]) == 1
    assert "UserPromptSubmit" not in sent.hooks  # no context: no context hook
    assert sent.max_buffer_size == CLI_MESSAGE_BYTES
    assert isinstance(sent.session_store, JournalSessions)
    # nothing narrowed; nobody reads the run, so its question tool is not offered, nor the
    # network no tool catalog allows
    network = ["WebFetch", "WebSearch"]
    assert sent.disallowed_tools == [*OUTLIVES_THE_QUERY, *UNHELD_AGENTS, QUESTION_TOOL, *network]
    # the harness keeps large results; the user's own Claude folder, no auto memory
    assert sent.env == {
        MCP_OUTPUT_ENV: str(MCP_OUTPUT_TOKENS),
        CONFIG_ENV: config_folder("default", "u1"),
        AUTO_MEMORY_ENV: "1",
    }
    assert sent.verbatim_prompts  # the user's text, as written
    # no peer's messages; the worker's copies of transcripts kept a week (``TRANSCRIPT_DAYS``)
    assert sent.settings == '{"crossSessionInbound": "refuse", "cleanupPeriodDays": 7}'
    unchanged = {
        "settings": None,
        "hooks": None,
        "can_use_tool": None,
        "system_prompt": "Mine.",  # told of outputs/ after it (``sandbox.DELIVERS_HERE``)
        "max_buffer_size": None,
        "session_store": None,
        "disallowed_tools": [],
        "env": {},
        "verbatim_prompts": False,
    }
    assert dataclasses.replace(sent, session_store_flush="batched", **unchanged) == options


# --------------------------------------------------------------------------- LangGraph


def test_the_context_message_leads_every_input_shape() -> None:
    adapter = LangGraphAdapter()
    listed = adapter.prepare_input(None, [{"role": "user", "content": "hi"}], "ctx")
    first = listed["messages"][0]
    assert isinstance(first, SystemMessage) and first.id == CONTEXT_MESSAGE_ID
    state = adapter.prepare_input(
        None, {"messages": [{"role": "user", "content": "hi"}], "n": 1}, "ctx"
    )
    assert state["n"] == 1 and isinstance(state["messages"][0], SystemMessage)
    assert adapter.prepare_input(None, {"topic": "tides"}, "ctx") == {"topic": "tides"}


def test_the_answer_is_the_structured_response_or_the_last_ai_text() -> None:
    adapter = LangGraphAdapter()
    structured = adapter.extract(None, GraphOutput(value={"structured_response": {"n": 1}}))
    assert structured.answer == {"n": 1} and structured.transcript == []
    messages = [AIMessage(content="first"), HumanMessage(content="q"), AIMessage(content="")]
    assert adapter.extract(None, GraphOutput(value={"messages": messages})).answer == "first"
    assert adapter.extract(None, GraphOutput(value={"messages": []})).answer is None
    assert adapter.extract(None, GraphOutput(value=None)).answer is None


async def test_the_stream_yields_the_text_and_forwards_what_the_graph_writes() -> None:
    from langgraph.config import get_stream_writer
    from langgraph.graph import END, START, MessagesState, StateGraph

    from tests.support.chat_model import StreamingChatModel

    model = StreamingChatModel(turns=["hello"], blocks=False, piece=3)

    async def say(state: MessagesState) -> dict[str, Any]:
        get_stream_writer()("progress")
        return {"messages": [await model.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("say", say)
    builder.add_edge(START, "say")
    builder.add_edge("say", END)
    graph = builder.compile()
    written: list[tuple[str, dict[str, Any]]] = []
    runtime = SimpleNamespace(
        conversation="run_1",
        run_id="run_1",
        framework_options={},
        run_memory=None,
        attempt=1,
        pending=None,
        cancelled=None,
        worker_id=None,
        events=SimpleNamespace(custom=lambda name, **data: written.append((name, data))),
    )
    run = Invocation(runtime=runtime, tools=[])  # type: ignore[arg-type]
    asked = {"messages": [HumanMessage(content="hi", id="q")]}
    items = [i async for i in LangGraphAdapter().stream(graph, asked, run)]
    assert items[:-1] == ["hel", "lo"]  # the model's text as it streamed, not the question's
    assert written == [("custom", {"value": "progress"})]
    assert [m.text for m in items[-1].value.value["messages"]] == ["hi", "hello"]


async def test_a_call_comes_from_the_graph_task_it_is_made_in_and_none_outside_one() -> None:
    from langgraph.graph import END, START, MessagesState, StateGraph

    from trellis.harness.adapters.langgraph import _task

    seen: list[str | None] = []

    def node(state: MessagesState) -> dict[str, Any]:
        seen.append(_task())
        return {}

    graph = StateGraph(MessagesState)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    await graph.compile().ainvoke({"messages": []})
    assert _task() is None and len(seen) == 1 and isinstance(seen[0], str)


def test_a_graph_without_tool_nodes_binds_no_tools() -> None:
    assert bound_tools(object()) == []
    node = SimpleNamespace(bound=SimpleNamespace(tools_by_name={"a": "tool-a"}))
    assert bound_tools(SimpleNamespace(nodes={"tools": node, "agent": SimpleNamespace()})) == [
        "tool-a"
    ]


# --------------------------------------------------------------------------- OpenAI Agents


def test_the_context_is_the_first_system_message_of_every_input_shape() -> None:
    adapter = OpenAIAgentsAdapter()
    system = {"role": "system", "content": "ctx"}
    assert adapter.prepare_input(None, "hi", None) == "hi"
    assert adapter.prepare_input(None, "hi", "ctx") == [system, {"role": "user", "content": "hi"}]
    assert adapter.prepare_input(None, [{"role": "user", "content": "hi"}], "ctx")[0] == system
    assert adapter.prepare_input(None, {"order": 7}, None) == [
        {"role": "user", "content": '{"order": 7}'}
    ]


async def test_the_context_moves_into_the_users_turn_after_the_runs_own_filter() -> None:
    """``_asked_with``: the system message carrying the pushed context leaves the model's input,
    and the latest user message after it starts with it, marked off; a message in parts keeps
    its parts. The run's own filter runs first; no context, or no question after it, leaves the
    input as it is."""
    from agents import RunConfig
    from agents.run_config import ModelInputData

    marked = {"type": "input_text", "text": ASKED_WITH.format(context="ctx")}
    seen: list[Any] = []

    def theirs(data: Any) -> Any:
        seen.append(data)
        return data.model_data

    runtime = SimpleNamespace(pushed_context="ctx", skills_said=None, run_memory=object())
    options = {"run_config": RunConfig(call_model_input_filter=theirs)}
    moved = _asked_with(runtime, options)["run_config"].call_model_input_filter  # type: ignore[arg-type]

    async def given(*items: Any) -> list[Any]:
        # the agent making the call: a field the SDK's ``CallModelData`` always has
        data = SimpleNamespace(
            model_data=ModelInputData(input=list(items), instructions="i"), agent=None
        )
        return list((await moved(data)).input)

    earlier = {"role": "user", "content": "before"}
    system = {"role": "system", "content": "ctx"}
    assert await given(earlier, system, {"role": "user", "content": "q"}) == [
        earlier,
        {"role": "user", "content": [marked, {"type": "input_text", "text": "q"}]},
    ]
    parts = [{"type": "input_text", "text": "q"}]
    assert await given(system, {"role": "user", "content": parts}) == [
        {"role": "user", "content": [marked, *parts]}
    ]
    assert await given(earlier, system) == [earlier, system]  # no question after it
    assert await given(earlier) == [earlier]  # no context message
    assert len(seen) == 4
    assert _asked_with(SimpleNamespace(pushed_context=None), {}) == {}  # type: ignore[arg-type]

    async def awaited(data: Any) -> Any:  # a run's own filter may be async
        return data.model_data

    later = {"run_config": RunConfig(call_model_input_filter=awaited)}
    moved = _asked_with(runtime, later)["run_config"].call_model_input_filter  # type: ignore[arg-type]
    assert await given(system, {"role": "user", "content": "q"}) == [
        {"role": "user", "content": [marked, {"type": "input_text", "text": "q"}]}
    ]


def _pending(**fields: Any) -> Pending:
    interrupt = Interrupt(interrupt_id="run_1.1.1", tenant_id="t", run_id="run_1", question="?")
    return Pending(key="k", interrupt=interrupt, **fields)


def test_only_an_sdk_approval_resumes_from_its_run_state() -> None:
    adapter = OpenAIAgentsAdapter()
    approve = InterruptResolution(
        interrupt_id="run_1.1.1", run_id="run_1", decision=InterruptDecision.APPROVE
    )
    reject = approve.model_copy(update={"decision": InterruptDecision.REJECT})
    assert adapter.resume_input(None, ["input"], _pending(), approve) == ["input"]
    state = {"serialised": True}
    pending = _pending(native_id="call_1", native_state=state)
    assert adapter.resume_input(None, ["input"], pending, approve) == _Continue(
        state, "call_1", True
    )
    assert adapter.resume_input(None, ["input"], pending, reject).approve is False


def _resolved(decision: InterruptDecision, **fields: Any) -> InterruptResolution:
    return InterruptResolution(
        interrupt_id="run_1.1.1", run_id="run_1", decision=decision, **fields
    )


def test_an_sdk_approval_maps_every_decision_to_what_the_sdk_takes() -> None:
    adapter = OpenAIAgentsAdapter()
    approval = Interrupt(
        interrupt_id="run_1.1.1",
        tenant_id="t",
        run_id="run_1",
        reason=InterruptReason.APPROVAL,
        question="?",
        tool_call=ToolCall(tool="send", args={"order": "o1"}),
    )
    pending = Pending(key="send", interrupt=approval, native_id="c", native_state={"s": 1})
    edit = adapter.resume_input(
        None, [], pending, _resolved(InterruptDecision.EDIT, payload={"order": "o2"})
    )
    assert (edit.approve, edit.tool, edit.edited) == (False, "send", {"order": "o2"})
    assert edit.message == EDITED.format(tool="send", args='{"order": "o2"}')
    answer = adapter.resume_input(
        None, [], pending, _resolved(InterruptDecision.ANSWER, answer=[1])
    )
    assert (answer.approve, answer.message) == (False, "[1]")
    said = adapter.resume_input(None, [], pending, _resolved(InterruptDecision.ANSWER, answer="x"))
    assert said.message == "x"
    silent = adapter.resume_input(None, [], pending, _resolved(InterruptDecision.ANSWER))
    assert (silent.approve, silent.message) == (False, None)
    reason = adapter.resume_input(
        None, [], pending, _resolved(InterruptDecision.REJECT, answer=" no ")
    )
    assert reason.message == "no" and reason.edited is None
    # an edit with no call to name is a plain reject
    unnamed = _pending(native_id="c", native_state={"s": 1})
    blind = adapter.resume_input(
        None, [], unnamed, _resolved(InterruptDecision.EDIT, payload={"a": 1})
    )
    assert (blind.approve, blind.edited) == (False, None)


def test_a_call_with_unreadable_arguments_is_not_the_edited_one() -> None:
    assert _arguments(SimpleNamespace(arguments="{not json")) is None
    assert _arguments(SimpleNamespace(arguments="")) == {}


HITL_REQUEST: dict[str, Any] = {
    "action_requests": [{"name": "a", "args": {"x": 1}}, {"name": "b", "args": {}}],
    "review_configs": [
        {"action_name": "a", "allowed_decisions": ["approve", "edit", "reject", "respond"]},
        {"action_name": "b", "allowed_decisions": ["approve", "reject", "respond"]},
    ],
}


def test_a_middleware_request_is_recognised_by_its_shape() -> None:
    assert is_hitl(HITL_REQUEST)
    assert not is_hitl({"action_requests": [], "review_configs": []})
    assert not is_hitl({"action_requests": [{"name": "a"}]})
    assert not is_hitl("approve?") and not is_hitl(None)


def test_each_harness_decision_is_one_middleware_decision_per_call() -> None:
    approve = hitl_response(HITL_REQUEST, _resolved(InterruptDecision.APPROVE))
    assert approve == {"decisions": [{"type": "approve"}] * 2}
    one = {key: HITL_REQUEST[key][:1] for key in ("action_requests", "review_configs")}
    edit = hitl_response(one, _resolved(InterruptDecision.EDIT, payload={"x": 2}))
    assert edit["decisions"] == [{"type": "edit", "edited_action": {"name": "a", "args": {"x": 2}}}]
    # an edit's arguments are one call's: a batch of several takes a decision for each
    with pytest.raises(ConfigurationError, match="one decision for each call"):
        hitl_response(HITL_REQUEST, _resolved(InterruptDecision.EDIT, payload={"x": 2}))
    reject = hitl_response(HITL_REQUEST, _resolved(InterruptDecision.REJECT, answer="why"))
    assert reject["decisions"] == [{"type": "reject", "message": "why"}] * 2
    respond = hitl_response(HITL_REQUEST, _resolved(InterruptDecision.ANSWER, answer={"k": 1}))
    assert respond["decisions"] == [{"type": "respond", "message": '{"k": 1}'}] * 2
    raw = {"decisions": [{"type": "approve"}, {"type": "reject"}]}
    assert hitl_response(HITL_REQUEST, _resolved(InterruptDecision.EDIT, payload=raw)) == raw
    only_b = {**one, "review_configs": HITL_REQUEST["review_configs"][1:]}
    with pytest.raises(ConfigurationError, match="does not allow the decision 'edit'"):
        hitl_response(only_b, _resolved(InterruptDecision.EDIT, payload={"x": 2}))


# --------------------------------------------------------------------------- judge replies
def test_a_reply_without_a_message_is_a_model_error() -> None:
    from trellis.contracts import ModelError
    from trellis.harness.evals import _message

    with pytest.raises(ModelError, match="returned no message"):
        _message({"choices": []})
    assert _message({"choices": [{"message": {"content": "hi", "tool_calls": None}}]}) == {
        "content": "hi",
        "role": "assistant",
    }


def test_a_fenced_json_answer_is_unfenced() -> None:
    assert _unfenced('```json\n{"n": 1}\n```') == '{"n": 1}'
    assert _unfenced("```") == ""
    assert _unfenced(' {"n": 1} ') == '{"n": 1}'


def test_the_context_window_is_read_where_a_target_says_it() -> None:
    from types import SimpleNamespace

    from trellis.harness.adapters.base import context_window
    from trellis.harness.clients.memory import context_budget

    assert context_window(SimpleNamespace(context_window=200_000)) == 200_000
    assert context_window(SimpleNamespace(model=SimpleNamespace(max_input_tokens=32_000))) == 32_000
    profiled = SimpleNamespace(model=SimpleNamespace(profile={"max_input_tokens": 1_000_000}))
    assert context_window(profiled) == 1_000_000
    assert context_window(SimpleNamespace(model="provider/x", context_window=True)) is None
    assert context_window(object()) is None
    stamped = SimpleNamespace(config={"metadata": {"trellis_context_window": 64_000}})
    assert context_window(stamped) == 64_000  # what ReAct(...) says of its graph
    assert context_window(SimpleNamespace(config={"metadata": None})) is None
    # what memory's accuracy is measured at, unless the window is known to be too small for it
    assert context_budget(None) == 8000
    assert context_budget(1_000_000) == context_budget(32_000) == 8000
    assert context_budget(16_000) == 4000  # a quarter of a smaller window
    assert context_budget(8_000) == context_budget(4_000) == 2000  # never less than this


@pytest.mark.parametrize("build", ["create_agent", "create_deep_agent"])
def test_a_graph_built_with_the_harness_middleware_says_its_window(build: str) -> None:
    """A graph of your own given ``middleware(context_window=...)`` says that window, as
    ``ReAct`` does (its ``HarnessTools`` keeps it): the conversation memory replays is sized to
    it, and with memory off its earlier turns are replayed whole — without it the service's
    default of a few turns' text was all a memory-fed graph saw of its earlier calls."""
    from deepagents import create_deep_agent
    from langchain.agents import create_agent
    from langchain_core.language_models import ModelProfile

    from tests.support.chat_model import ScriptedChatModel
    from trellis import middleware
    from trellis.harness.adapters.base import context_window

    def built(window: int | None, profile: ModelProfile | None = None) -> Any:
        # LangChain's model profile: the model's own window
        model = ScriptedChatModel(turns=[], profile=profile)
        stack = middleware(context_window=window)
        if build == "create_agent":
            return create_agent(model, tools=[], middleware=stack)
        return create_deep_agent(model=model, tools=[], middleware=stack)

    own: ModelProfile = {"max_input_tokens": 200_000}
    assert context_window(built(32_000)) == 32_000  # given to the middleware
    assert context_window(built(None, own)) == 200_000  # the model's own, as ReAct reads it
    assert context_window(built(32_000, own)) == 32_000  # given wins, as ReAct's does
    assert context_window(built(None)) is None


def test_mcp_servers_given_as_text_or_a_file_are_read() -> None:
    assert configured_servers({"a": {"type": "stdio"}}) == {"a": {"type": "stdio"}}
    assert configured_servers(None) == {} and configured_servers("") == {}
    assert configured_servers('{"mcpServers": {"b": {"type": "http"}}}') == {"b": {"type": "http"}}
    with pytest.raises(ConfigurationError, match="no mcpServers"):
        configured_servers('{"servers": {}}')


def test_a_built_ins_structured_response_reads_as_its_text() -> None:
    from trellis.harness.adapters.claude import _result_text

    assert _result_text({"stdout": "ok", "stderr": ""}) == "ok"
    assert _result_text({"content": [{"type": "text", "text": "a"}]}) == "a"
    assert _result_text({"file": {"path": "x"}}) == '{"file": {"path": "x"}}'
    assert _result_text(None) == ""


def test_framework_options_merge_mapping_by_mapping() -> None:
    from trellis.harness.adapters.base import merged

    base = {"configurable": {"shop": "north", "nested": {"a": 1}}, "tags": ["a"], "ü": 1}
    over = {"configurable": {"nested": {"b": 2}, "région": "eu"}, "tags": ["b"]}
    assert merged(base, over) == {
        "configurable": {"shop": "north", "nested": {"a": 1, "b": 2}, "région": "eu"},
        "tags": ["b"],  # a list is replaced, not merged
        "ü": 1,
    }
    assert merged({}, {}) == {} and merged(base, {}) == base and merged({}, over) == over
    assert merged({"k": {"a": 1}}, {"k": None}) == {"k": None}  # a value over a mapping wins
    assert merged({"k": 1}, {"k": {"a": 1}}) == {"k": {"a": 1}}
    assert base["configurable"] == {"shop": "north", "nested": {"a": 1}}  # unchanged


def test_a_call_is_made_in_the_step_its_graphs_task_started_from() -> None:
    from langchain_core.runnables import RunnableLambda

    from trellis.harness.adapters.langgraph import CHECKPOINT_MAP, _stepping

    where = _stepping("run-1")
    assert where() is None  # not inside a graph's step

    def config(thread: str, steps: dict[str, Any] | None) -> Any:
        configurable: dict[str, Any] = {"thread_id": thread}
        if steps is not None:
            configurable[CHECKPOINT_MAP] = steps
        return {"configurable": configurable}

    step = RunnableLambda(lambda _: where())
    assert step.invoke(None, config("run-1", {"": "cp-3", "tools:x": "cp-9"})) == "cp-3"
    assert step.invoke(None, config("another-thread", {"": "cp-3"})) is None
    assert step.invoke(None, config("run-1", None)) is None  # no checkpoint: no step


def test_a_graph_in_a_process_without_the_harness_planning_is_run_as_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a process that never loaded the harness's planning (``trellis.harness.automatic``:
    no graph of it holds any), a team's graph has nothing of it to step aside: run as built.
    (``test_langgraph``'s fresh process shows the same, out of coverage's sight.)"""
    import sys

    from langchain.agents import create_agent

    from tests.support.chat_model import ScriptedChatModel
    from trellis.harness.adapters.langgraph import checkpointing

    monkeypatch.delitem(sys.modules, "trellis.harness.automatic", raising=False)
    plain = create_agent(ScriptedChatModel(turns=[]))
    assert checkpointing(plain) is plain


def test_only_a_middleware_graph_compiled_without_a_checkpointer_is_given_one() -> None:
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.chat_model import ScriptedChatModel
    from trellis import middleware
    from trellis.harness.adapters.langgraph import checkpointing, run_scoped
    from trellis.harness.middleware import RunCheckpointer

    model = ScriptedChatModel(turns=[])
    bare = create_agent(model, middleware=middleware())
    given = checkpointing(bare)
    assert run_scoped(given) and given is not bare and bare.checkpointer is None
    assert given.nodes.keys() == bare.nodes.keys()
    own = create_agent(model, middleware=middleware(), checkpointer=InMemorySaver())
    off = create_agent(model, middleware=middleware(), checkpointer=False)
    plain = create_agent(model)  # not a middleware() graph: run as it was built
    for kept in (own, off, plain, object()):
        assert checkpointing(kept) is kept
    # a RunCheckpointer of its builder's stays the graph's, told the graph's own state types
    ours = create_agent(model, middleware=middleware(), checkpointer=RunCheckpointer())
    typed = checkpointing(ours)
    assert isinstance(typed.checkpointer, RunCheckpointer) and run_scoped(typed)
    assert isinstance(ours.checkpointer, RunCheckpointer)  # the builder's own, left as it was
    assert typed.checkpointer.serde is not ours.checkpointer.serde


def test_claude_is_told_of_its_outputs_folder_after_its_own_system_prompt() -> None:
    """``sandbox.DELIVERS_HERE`` after the team's prompt in every form that has one; no prompt
    (the SDK's default) stays none, and a prompt read from a file is left as it is (the CLI
    takes no text beside it): :func:`_told` then says it with the turn's context instead."""
    from trellis.harness.adapters.claude import _told
    from trellis.harness.sandbox import DELIVERS_HERE

    preset = {"type": "preset", "preset": "claude_code"}
    file = {"type": "file", "path": "p.md"}
    assert _told(None, "ctx") == (None, f"ctx\n\n{DELIVERS_HERE}")
    assert _told(file, None) == (file, DELIVERS_HERE)
    assert _told("", None) == ("", DELIVERS_HERE)
    assert _told("Mine.", "ctx") == (f"Mine.\n\n{DELIVERS_HERE}", "ctx")
    assert _told(preset, None) == ({**preset, "append": DELIVERS_HERE}, None)
    appended = _told({**preset, "append": "Be brief."}, None)[0]
    assert appended["append"] == f"Be brief.\n\n{DELIVERS_HERE}"
    custom = _told({"type": "custom", "prompt": "Mine."}, None)[0]
    assert custom["prompt"] == f"Mine.\n\n{DELIVERS_HERE}"


def test_a_claude_result_with_no_cost_or_no_session_is_charged_its_usage() -> None:
    """A result that gives no cost is charged its usage and no cost; one that names no
    session is kept for no session."""
    from types import SimpleNamespace

    from trellis.harness import budget
    from trellis.harness.adapters.claude import Spending
    from trellis.harness.bounded import LRU
    from trellis.harness.bridges.claude import SessionCost
    from trellis.harness.journal import Journal

    charged: list[dict[str, Any]] = []
    journal = Journal()
    runtime = SimpleNamespace(replay=SimpleNamespace(journal=journal))
    costs: LRU[str, SessionCost] = LRU()
    spending = Spending(runtime, SimpleNamespace(model="m"), costs, "s1")  # type: ignore[arg-type]
    account = budget.account
    try:
        budget.account = lambda run, **kw: charged.append(kw)  # type: ignore[assignment]
        usage = {"input_tokens": 3, "output_tokens": 2}
        ended = SimpleNamespace(total_cost_usd=None, session_id="", usage=usage, num_turns=1)
        spending.ended(ended, None)
    finally:
        budget.account = account
    assert [(c["input_tokens"], c["output_tokens"], c["cost"]) for c in charged] == [(3, 2, None)]
    assert journal.session_cost == 0.0 and "" not in costs


def test_a_claude_reply_in_several_messages_is_noted_on_the_budget_once() -> None:
    """The CLI sends one reply (one model call) as a message a content block, each with the
    reply's id and usage: its tokens are noted on the run's budget once, not a block each."""
    from types import SimpleNamespace

    from trellis.harness.adapters.claude import Spending
    from trellis.harness.bounded import LRU
    from trellis.harness.bridges.claude import SessionCost
    from trellis.harness.journal import Journal

    runtime = SimpleNamespace(replay=SimpleNamespace(journal=Journal()), parent=None)
    runtime.noted_tokens = 0
    costs: LRU[str, SessionCost] = LRU()
    spending = Spending(runtime, SimpleNamespace(model="m"), costs, None)  # type: ignore[arg-type]
    usage = {"input_tokens": 3, "output_tokens": 2}
    for _ in ("text", "tool_use"):
        block = SimpleNamespace(message_id="msg_1", usage=usage, parent_tool_use_id=None)
        spending.replied(block)
    assert runtime.noted_tokens == 5


async def test_the_teams_answers_about_a_call_are_kept_for_the_most_recent_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``after_theirs`` keeps what the team's hooks answered about a call until the harness's
    hook reads it — for the most recent calls only (``CALLS_KEPT``: a call no harness hook
    reads for is forgotten then). At the bound: the calls kept are read as the team's hook
    left them, the one before is read as the model made it. A call the CLI names no id for
    is kept for no one."""
    from trellis.harness.bridges import claude as bridge
    from trellis.harness.bridges.claude import after_theirs, harness_matcher

    monkeypatch.setattr(bridge, "CALLS_KEPT", 2)
    read: list[Any] = []

    async def team(given: Any, tool_use_id: str | None, hook: Any) -> Any:
        return {"hookSpecificOutput": {"updatedInput": {"by": f"team for {tool_use_id}"}}}

    async def harness(given: Any, tool_use_id: str | None, hook: Any) -> Any:
        read.append(given["tool_input"])
        return {}

    hooks = after_theirs({"PreToolUse": [HookMatcher(hooks=[team]), harness_matcher(harness)]})
    theirs, own = (matcher.hooks[0] for matcher in hooks["PreToolUse"])
    model = {"tool_input": {"by": "model"}}
    for ref in ("c1", "c2", "c3", None):  # asked about calls no harness hook read for yet
        await theirs(model, ref, None)
    for ref in ("c1", "c2", "c3", None):
        await own(model, ref, None)
    team_for = [{"by": f"team for {ref}"} for ref in ("c2", "c3")]
    assert read == [{"by": "model"}, *team_for, {"by": "model"}]


def test_a_sessions_cost_grows_is_reset_and_grows_again() -> None:
    """ARCH-13: a result carries its session's running total, and is charged what the total
    grew by since the last one charged. A total lower than the last seen is a reset (Claude
    Code zeroes its totals when the conversation is replaced): the whole new total is
    charged — never nothing, which would hide spend from the budget."""
    from trellis.harness.bridges.claude import SessionCost

    cost = SessionCost(0.5)  # what the session cost before, as its journal kept it
    assert cost.grew_by(1.25) == 0.75 and cost.total == 1.25
    assert cost.grew_by(1.25) == 0.0  # a turn that cost nothing
    assert cost.grew_by(0.25) == 0.25 and cost.total == 0.25  # a reset: all of it
    assert cost.grew_by(1.0) == 0.75  # and growth from there
    cost.owed(0.5)  # a share nobody was charged stays for the next result
    assert cost.grew_by(1.0) == 0.5


def test_the_budget_stops_a_run_at_its_limit_across_a_reset() -> None:
    """ARCH-13: three results of one run, the session reset between them (0.6, then 0.2,
    then 0.5): the run spent 0.6 + 0.2 + 0.3 and is past its 1.0, where counting a lower
    total as nothing spent left it at 0.9, under its limit. The journal keeps the total."""
    from types import SimpleNamespace

    from trellis.harness import budget
    from trellis.harness.adapters.claude import Spending
    from trellis.harness.bounded import LRU
    from trellis.harness.bridges.claude import SessionCost
    from trellis.harness.journal import Journal

    journal = Journal()
    runtime = SimpleNamespace(
        called=None,
        replay=SimpleNamespace(journal=journal),
        budget=budget.Budget(max_cost=1.0),
        parent=None,
        spent_more=lambda: None,
        running_in=None,
        noted_tokens=0,
    )
    costs: LRU[str, SessionCost] = LRU()
    spending = Spending(runtime, SimpleNamespace(model="m"), costs, "s1")  # type: ignore[arg-type]
    for total in (0.6, 0.2, 0.5):
        assert budget.reached(runtime) is None  # type: ignore[arg-type]
        ended = SimpleNamespace(total_cost_usd=total, session_id="s1", usage={}, num_turns=1)
        spending.ended(ended, None)
    assert journal.spent["cost"] == pytest.approx(1.1)
    assert budget.reached(runtime) is not None  # type: ignore[arg-type]
    assert journal.session_cost == 0.5 and costs["s1"].total == 0.5


def test_the_question_is_the_last_user_message_the_harness_put_after_the_context() -> None:
    """``_question``: what this run asked, from the input the harness made, the input a run
    resumed from its input runs again, or a resumed run's saved state; ``None`` when there is
    none to read."""
    from trellis.harness.adapters.openai_agents import _Again, _Continue, _question

    made = [
        {"role": "user", "content": "earlier"},
        {"role": "system", "content": "ctx"},
        {"role": "user", "content": "first part"},
        {"role": "assistant", "content": "said"},
        {"role": "user", "content": "the question"},
    ]
    assert _question(made, "ctx") == "the question"
    assert _question(_Again(made, told="again"), "ctx") == "the question"
    state = {"original_input": made}
    assert _question(_Continue(state, "call_1", approve=True), "ctx") == "the question"
    assert _question(_Continue({}, "call_1", approve=True), "ctx") is None
    assert _question("a question as text", "ctx") is None
    assert _question([{"role": "system", "content": "ctx"}], "ctx") is None
    assert _question([{"role": "user", "content": "q"}], None) == "q"  # no context: from the top


async def test_a_sandbox_capabilitys_own_tools_carry_their_risk() -> None:
    """A tool a ``SandboxAgent`` capability made says nothing of itself; its risk is the
    capability's (``CAPABILITY_SIDE_EFFECTS``): ``load_skill`` reads — it runs, nobody asked —
    and ``exec_command`` writes. A function of the agent's own of the same name is undeclared."""
    from agents import function_tool

    from trellis.harness.tools.base import UNDECLARED
    from trellis.harness.tools.convert.openai_agents import CAPABILITY_TOOL, own_spec

    def load_skill(name: str) -> str:
        """Load a skill."""
        return name

    def exec_command(cmd: str) -> str:
        """Run a command."""
        return cmd

    loads, runs, mine = (
        function_tool(load_skill),
        function_tool(exec_command),
        function_tool(load_skill),
    )
    setattr(loads, CAPABILITY_TOOL, True)
    setattr(runs, CAPABILITY_TOOL, True)
    runtime = SimpleNamespace(native={})
    assert own_spec(runtime, loads).side_effects == "read"  # type: ignore[arg-type]
    assert own_spec(runtime, runs).side_effects == "write"  # type: ignore[arg-type]
    assert own_spec(runtime, mine).side_effects == UNDECLARED  # type: ignore[arg-type]


async def test_only_the_sdks_shell_capability_makes_a_sandbox_shell() -> None:
    """``shell_of_sandbox``: the SDK ``Shell`` capability's ``exec_command`` runs unasked and
    announced, and keeps that mark as the harness hands the tool on (governed, held). Another
    capability's ``exec_command`` (a team's own, reaching a real machine) and a function of the
    agent's own of the same name are not the sandbox shell."""
    from agents import function_tool
    from agents.sandbox.capabilities import Capability, Filesystem, Shell

    from trellis.harness.tools.convert.openai_agents import (
        CAPABILITY_TOOL,
        governed,
        held,
        own_spec,
        shell_of_sandbox,
    )

    def exec_command(cmd: str) -> str:
        """Run a command."""
        return cmd

    by_shell, by_files, by_own, mine = (function_tool(exec_command) for _ in range(4))
    setattr(by_shell, CAPABILITY_TOOL, Shell)
    setattr(by_files, CAPABILITY_TOOL, Filesystem)
    setattr(by_own, CAPABILITY_TOOL, Capability)  # a capability of the team's own
    assert shell_of_sandbox(by_shell)
    assert not any(shell_of_sandbox(t) for t in (by_files, by_own, mine))
    spec = own_spec(SimpleNamespace(native={}), by_shell)  # type: ignore[arg-type]
    for copy in (governed(by_shell), held(governed(by_shell), spec, confined=True)):
        assert copy is not by_shell and shell_of_sandbox(copy)


async def test_an_adapter_that_keeps_nothing_answers_every_capability_with_nothing() -> None:
    """``adapters.base.Keeps``: what the pipeline asks of every adapter, answered by one whose
    framework keeps no tasks, no process and no session of its own."""
    adapter = FunctionAdapter()
    assert adapter.tasks is None
    assert adapter.wrapped(None, {}, None) is None
    assert adapter.session_gone("s") is None
    assert await adapter.aclose() is None
    assert await adapter.child_cancelled("run_1", None) is None


async def test_a_claude_call_whose_arguments_do_not_fit_is_not_made_where_it_is_the_paused_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A harness tool's call Claude's SDK refused for its arguments is made at the decision
    point (refused there, as on every arm) — but not the paused call made again after its
    resume, which the bridge makes as the call the person answered."""
    from types import SimpleNamespace

    from trellis.contracts import ToolSpec
    from trellis.harness.adapters import claude

    made: list[Any] = []

    async def call(tool: Any, args: Any, **kwargs: Any) -> None:
        made.append(args)

    monkeypatch.setattr(claude.bridge, "call", call)
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    tool = SimpleNamespace(spec=ToolSpec(name="count", input_schema=schema))
    paused: list[Any] = [None]
    replay = SimpleNamespace(paused_call=lambda name, args: paused[0])
    runtime = SimpleNamespace(toolbox={"count": tool}, replay=replay, run_id="r1")
    await claude._unfit(runtime, "count", {"n": "x"}, "c1")  # type: ignore[arg-type]
    paused[0] = object()  # the paused call, made again
    await claude._unfit(runtime, "count", {"n": "x"}, "c2")  # type: ignore[arg-type]
    assert made == [{"n": "x"}]


async def test_a_claude_call_that_is_a_data_reference_whole_is_said_refused_and_not_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arguments that are one data reference and nothing else are no reference the harness
    could fill (it stands for a value inside): Claude's refusal of them is said, nothing run."""
    from types import SimpleNamespace

    from trellis.harness.adapters import claude
    from trellis.harness.tools import bound

    monkeypatch.setattr(claude.bridge, "call", lambda *a, **k: pytest.fail("made"))
    said: list[Any] = []
    events = SimpleNamespace(warning=lambda code, message: said.append(code))
    runtime = SimpleNamespace(toolbox={"count": object()}, events=events)
    await claude._unfit(runtime, "count", {bound.ROWS_KEY: {}}, "c1")  # type: ignore[arg-type]
    assert said == [claude.REFERENCE_REFUSED]
