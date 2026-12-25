"""Each framework's own options reach the framework unaltered through the harness: the free proof
behind ``docs/research/native-features.md``'s "option" rows (``benchmark.cost.native_surface``).

A team sets every public option of its framework to a value of its own (not the default), wraps
the agent and runs it; what the framework is handed is compared with what the team set. Each
option is either kept as the team set it, or on the table of what the harness changes (with
why: the core layers it adds), or refused (with why). A field of an installed version on no
table fails the test, so a new option is seen. "Reaches the framework unaltered" is all these
prove: what the framework then does with the option is its own.

* Claude Code: the options the SDK hands the CLI (``SubprocessCLITransport``), stopped there:
  no CLI is started.
* OpenAI Agents: the agent copy, the ``RunConfig`` and ``Runner.run``'s arguments, stopped at
  ``Runner.run``: no model is called.
* ``ReAct``: what it gives ``create_deep_agent``.
* ``create_agent`` / ``create_deep_agent`` / a hand-built graph: their parameters are spent
  before the harness sees the graph: the graph the harness runs is the team's (its nodes,
  breakpoints, schemas, cache, debug flag, name), a copy only for the run's checkpointer.
* Kimi Code: what the scripted ACP agent was started and asked with (``FAKE_ACP_RECORD``).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest

from benchmark.cost import run as runner
from tests.support.adapters import CLI
from trellis import ReAct, Settings
from trellis.contracts import RunStatus
from trellis.harness.adapters import claude as claude_adapter

SUPPORT: Final = Path(__file__).resolve().parents[1] / "support"
FAKE_ACP: Final = str(SUPPORT / "fake_acp_agent.py")


class Stop(Exception):
    """Raised where the framework is handed its options: nothing further runs."""


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))
    return runner.harness


# --------------------------------------------------------------------------- Claude Code
#: What the harness changes of a team's Claude options, each a superset of the team's (their
#: value kept within it): the core layers (governance, runs) and the outputs/ delivery.
CLAUDE_CHANGED: Final = {
    "system_prompt": "the outputs/ note after the team's text",
    "mcp_servers": "the harness's own server beside the team's",
    "disallowed_tools": "Claude's cron, agent-team and (unattended) question tools turned off",
    "permission_prompt_tool_name": "set by the SDK itself wherever can_use_tool is",
    "settings": "other sessions' messages refused, transcripts kept a bounded time",
    "env": "its config folder, its auto memory off, the MCP result limit",
    "can_use_tool": "Claude's permission requests answered by governance, the team's after",
    "hooks": "governance, steering and the per-turn note around the team's hooks",
    "sandbox": "refuse to start rather than run unsandboxed (failIfUnavailable)",
}
#: Refused as a run's ``framework_options`` (the harness resumes the run's own session):
#: ``adapters/claude.py`` ``OWNED``; on the agent's options they reach the CLI as set.
CLAUDE_REFUSED_AS_RUN_OPTION: Final = frozenset(claude_adapter.OWNED)


def claude_samples(tmp: Path) -> dict[str, Any]:
    from claude_agent_sdk import AgentDefinition, HookMatcher, PermissionResultAllow

    async def noop(*_: Any) -> Any:
        return {}

    async def allow(*_: Any) -> Any:
        return PermissionResultAllow()

    events = ("PreToolUse", "PostToolUse", "PostToolUseFailure", "UserPromptSubmit", "Stop",
              "SubagentStop", "PreCompact", "Notification", "SubagentStart", "PermissionRequest")  # fmt: skip
    return {
        "tools": ["Bash", "Read"], "allowed_tools": ["Read"], "system_prompt": "Team text.",
        "mcp_servers": {"own": {"type": "stdio", "command": "/bin/true"}},
        "strict_mcp_config": True, "permission_mode": "acceptEdits",
        "continue_conversation": True, "resume": "team-session",
        "session_id": "11111111-2222-3333-4444-555555555555", "max_turns": 7,
        "max_budget_usd": 0.5, "disallowed_tools": ["WebSearch"], "model": "claude-team",
        "fallback_model": "claude-fallback", "betas": ["context-1m-2025-08-07"],
        "permission_prompt_tool_name": None, "cwd": str(tmp), "cli_path": CLI,
        "settings": json.dumps({"team": 1}), "add_dirs": [str(tmp / "extra")],
        "env": {"TEAM_VAR": "1"}, "extra_args": {"--team-flag": None},
        "max_buffer_size": 123456, "debug_stderr": sys.stdout, "stderr": print,
        "can_use_tool": allow, "hooks": {e: [HookMatcher(hooks=[noop])] for e in events},
        "user": "team-user", "include_partial_messages": True, "include_hook_events": True,
        "forward_subagent_text": True, "verbatim_prompts": True, "fork_session": True,
        "resume_session_at": "m-1", "resume_drops_turn": "t-1",
        "agents": {"helper": AgentDefinition(description="d", prompt="p")},
        "setting_sources": ["project"], "skills": ["x"],
        "sandbox": {"enabled": True, "allowUnsandboxedCommands": False}, "plugins": [],
        "max_thinking_tokens": 1000, "thinking": {"type": "enabled", "budget_tokens": 1000},
        "effort": "low", "output_format": {"type": "json_schema", "schema": {"type": "object"}},
        "enable_file_checkpointing": True, "session_store": None,
        "session_store_flush": "eager", "load_timeout_ms": 1234, "task_budget": {"total": 1000},
        "client_app": "team-app",
    }  # fmt: skip


def _kept_within(team: Any, given: Any) -> bool:
    """``given`` holds the team's ``team`` (a text it starts, a mapping or list it includes)."""
    if isinstance(team, str):
        if team.lstrip().startswith("{"):
            return json.loads(team).items() <= json.loads(given).items()
        return given.startswith(team)
    if isinstance(team, dict):
        return all(k in given for k in team) and all(
            given[k] == v for k, v in team.items() if not isinstance(v, list)
        )
    if isinstance(team, list):
        return all(x in given for x in team)
    return team is None or given is not None


async def test_every_claude_option_reaches_the_cli_as_the_team_set_it(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_agent_sdk import ClaudeAgentOptions
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

    fields = [f.name for f in dataclasses.fields(ClaudeAgentOptions)]
    samples = claude_samples(tmp_path)
    assert set(samples) == set(fields)  # every installed field set (or listed): a new one fails
    handed: list[Any] = []

    def init(self: Any, prompt: Any, options: Any) -> None:
        handed.append(options)
        raise Stop

    monkeypatch.setattr(SubprocessCLITransport, "__init__", init)
    team = ClaudeAgentOptions(**samples)
    h = harness()
    try:
        await h.wrap(team, id="options").run("hello", user="u")
    finally:
        await h.aclose()
    [given] = handed[:1]
    for name in fields:
        mine, theirs = getattr(given, name), getattr(team, name)
        if name in CLAUDE_CHANGED:
            if name == "hooks":
                assert set(theirs) <= set(mine), name
            elif name not in ("can_use_tool", "permission_prompt_tool_name"):
                assert _kept_within(theirs, mine), (name, theirs, mine)
        else:
            assert mine == theirs, (name, theirs, mine)
    # Claude's duplicates of the harness's core layers stay off (the owner's rule A)
    assert {"CronCreate", "CronDelete", "CronList", "ScheduleWakeup", "RemoteTrigger"} <= set(
        given.disallowed_tools
    )


async def test_claude_run_options_the_harness_owns_are_refused(harness: Any) -> None:
    from claude_agent_sdk import ClaudeAgentOptions

    h = harness()
    try:
        for name in sorted(CLAUDE_REFUSED_AS_RUN_OPTION):
            with pytest.raises(Exception, match=name):
                h.wrap(ClaudeAgentOptions(cli_path=CLI), id=f"o-{name}",
                       framework_options={name: "x"})  # fmt: skip
    finally:
        await h.aclose()


# --------------------------------------------------------------------------- OpenAI Agents
#: Agent fields the harness changes on its copy: the tools (the agent's own, governed, and the
#: harness's after them), its MCP servers (governed), its handoffs (to copies of their agents).
OPENAI_CHANGED_AGENT: Final = {"tools", "mcp_servers", "handoffs"}
#: RunConfig fields the harness sets: its input filter after the team's; a made-up tool's call
#: answered as an error the model reads where the team says nothing (and recorded, in the words
#: of the team's error formatter, which is called for every call); its model settings, a
#: streamed reply asked for its usage where the team says nothing of it (H16).
OPENAI_CHANGED_CONFIG: Final = {"call_model_input_filter", "model_settings"}
#: ``Runner.run`` arguments the harness gives itself (refused as options): the agent, its input.
OPENAI_OWN: Final = {"starting_agent", "input"}
#: ``Runner.run`` arguments the harness adds to: its ``RunHooks`` around the team's.
OPENAI_WRAPPED: Final = {"hooks"}


#: What the harness's copy of the team's model object, and of its model provider, does itself.
#: The SDK calls the object ``Agent.model`` holds with nothing between, and raises for some calls
#: of a tool the model was not given before anything of the harness's reads the reply
#: (``openai_sdk.answering``): the reply is read in the model's own two methods, or not at all.
ANSWERED: Final = {"get_response", "stream_response"}
GIVEN: Final = {"get_model"}


def is_theirs_but(copy: Any, theirs: Any, done_here: set[str]) -> None:
    """``copy`` is the team's object ``theirs`` in all but the methods ``done_here``: its class,
    each attribute the same object, every other method run on ``theirs`` itself — which is as the
    team made it."""
    assert type(copy) is type(theirs)
    now, own = vars(copy), vars(theirs)
    assert not done_here & own.keys()  # the team's object is not changed
    for name, value in own.items():
        assert now[name] is value, name
    assert done_here <= now.keys()
    for name in now.keys() - own.keys() - done_here:
        assert now[name] == getattr(theirs, name), name  # bound to the team's object


def openai_samples() -> tuple[Any, dict[str, Any]]:
    from agents import (
        Agent,
        AgentHooks,
        GuardrailFunctionOutput,
        ModelRetrySettings,
        ModelSettings,
        RunConfig,
        RunHooks,
        SessionSettings,
        ToolExecutionConfig,
        function_tool,
        input_guardrail,
        output_guardrail,
    )
    from pydantic import BaseModel

    from tests.support.planned import PlannedModel

    @function_tool
    def stock(sku: str) -> str:
        """Units on hand of a SKU."""
        return "3"

    @input_guardrail
    async def calm(ctx: Any, agent: Any, given: Any) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    @output_guardrail
    async def fine(ctx: Any, agent: Any, output: Any) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    class Count(BaseModel):
        units: int

    def mapper(items: Any) -> Any:
        return items

    agent = Agent(
        name="team", handoff_description="the team's", tools=[stock], mcp_servers=[],
        mcp_config={"convert_schemas_to_strict": True}, instructions="Team text.",
        prompt={"id": "pmpt_team"}, handoffs=[], model=PlannedModel([]),
        model_settings=ModelSettings(temperature=0.3), input_guardrails=[calm],
        output_guardrails=[fine], output_type=Count, hooks=AgentHooks(),
        tool_use_behavior="stop_on_first_tool", reset_tool_choice=False,
    )  # fmt: skip
    config = RunConfig(
        model="team-model",
        model_settings=ModelSettings(top_p=0.5, retry=ModelRetrySettings(max_retries=2)),
        handoff_input_filter=mapper, nest_handoff_history=True, handoff_history_mapper=mapper,
        input_guardrails=[calm], output_guardrails=[fine], tracing_disabled=True,
        tracing={"api_key": "dummy"}, trace_include_sensitive_data=False,
        workflow_name="team-flow", trace_id="trace_team", group_id="g-team",
        trace_metadata={"team": "1"}, session_input_callback=lambda a, b: a + b,
        tool_error_formatter=lambda args: "team error", session_settings=SessionSettings(limit=5),
        reasoning_item_id_policy="omit", tool_execution=ToolExecutionConfig(),
        tool_not_found_behavior="return_error_to_model", tool_name_collision_policy="error",
        output_guardrail_blocked_message="blocked by the team",
    )  # fmt: skip
    options = {
        "context": {"team": 1}, "max_turns": 9, "hooks": RunHooks(), "run_config": config,
        "error_handlers": {"max_turns": lambda data: None},
    }  # fmt: skip
    return agent, options


async def test_every_openai_option_reaches_the_runner_as_the_team_set_it(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    import agents

    agent, options = openai_samples()
    handed: list[tuple[Any, dict[str, Any]]] = []

    async def run(starting: Any, given: Any, **kw: Any) -> Any:
        handed.append((starting, kw))
        raise Stop

    h = harness()
    try:
        wrapped = h.wrap(agent, id="options", framework_options=options)
        monkeypatch.setattr(agents.Runner, "run", run)  # after h.wrap checked the options
        await wrapped.run("hi", user="u")
    finally:
        await h.aclose()
    [(copy, kw)] = handed[:1]
    for field in dataclasses.fields(agents.Agent):
        if field.name in OPENAI_CHANGED_AGENT:
            continue
        if field.name == "model":
            is_theirs_but(copy.model, agent.model, ANSWERED)
            continue
        assert getattr(copy, field.name) == getattr(agent, field.name), field.name
    assert [t.name for t in copy.tools][:1] == ["stock"]  # the team's tool first
    config, team = kw["run_config"], options["run_config"]
    for field in dataclasses.fields(agents.RunConfig):
        if field.name == "model_provider":
            is_theirs_but(config.model_provider, team.model_provider, GIVEN)
        elif field.name == "tool_error_formatter":  # called for every kind of failed call
            for kind in ("approval_rejected", "tool_exception"):
                assert config.tool_error_formatter(SimpleNamespace(kind=kind)) == "team error"
        elif field.name not in OPENAI_CHANGED_CONFIG:
            assert getattr(config, field.name) == getattr(team, field.name), field.name
    # the team's model settings, a streamed reply asked for its usage besides (H16)
    assert config.model_settings.include_usage is True
    assert dataclasses.replace(config.model_settings, include_usage=None) == team.model_settings
    # the model's retries, as the team set them (``export:ModelRetry*``, ``RetryPolicy``)
    assert config.model_settings.retry == team.model_settings.retry
    assert config.model_settings.retry.max_retries == 2
    taken = set(inspect.signature(agents.Runner.run).parameters)
    for name in taken - OPENAI_OWN - OPENAI_WRAPPED - {"run_config", "session"}:
        if name in options:
            assert kw[name] is options[name] or kw[name] == options[name], name
    assert kw["hooks"] is not options["hooks"]  # the harness's, around the team's


@pytest.mark.parametrize("own", [None, "team-model", "object"])
@pytest.mark.parametrize("over", [None, "run-model", "object"])
async def test_an_openai_model_reaches_the_runner_as_the_team_gave_it(
    harness: Any, monkeypatch: pytest.MonkeyPatch, own: str | None, over: str | None
) -> None:
    """The model of an agent, of one it hands off to and of the run's config: a name, or none,
    stays what it is, for the SDK to resolve with the team's provider, asked for that name; an
    object is the team's in all but what it answers, and every call reaches the team's object."""
    import agents
    from agents import ModelSettings, ModelTracing

    from tests.support.planned import PlannedModel

    objects = {"own": PlannedModel([]), "over": PlannedModel([]), "named": PlannedModel([])}
    asked: list[str | None] = []

    class Provider(agents.ModelProvider):
        def get_model(self, model_name: str | None) -> Any:
            asked.append(model_name)
            return objects["named"]

    mine: Any = objects["own"] if own == "object" else own
    runs: Any = objects["over"] if over == "object" else over
    provider = Provider()
    second = agents.Agent(name="second", model=mine)
    agent = agents.Agent(name="first", model=mine, handoffs=[second])
    config = agents.RunConfig(model=runs, model_provider=provider)
    handed: list[tuple[Any, dict[str, Any]]] = []

    async def run(starting: Any, given: Any, **kw: Any) -> Any:
        handed.append((starting, kw))
        raise Stop

    h = harness()
    try:
        wrapped = h.wrap(agent, id="models", framework_options={"run_config": config})
        monkeypatch.setattr(agents.Runner, "run", run)
        await wrapped.run("hi", user="u")
    finally:
        await h.aclose()
    [(copy, kw)] = handed[:1]
    onward = copy.handoffs[0]._agent_ref()
    told = kw["run_config"]
    is_theirs_but(told.model_provider, provider, GIVEN)
    found = [(copy.model, mine), (onward.model, mine), (told.model, runs)]
    asked.clear()
    found.append((told.model_provider.get_model("a-name"), objects["named"]))
    assert asked == ["a-name"]  # the team's provider, asked for the name as it is
    for model, theirs in found:
        if not isinstance(theirs, PlannedModel):
            assert model is theirs
        else:
            is_theirs_but(model, theirs, ANSWERED)
    for model, theirs in ((m, t) for m, t in found if isinstance(t, PlannedModel)):
        before = len(theirs.inputs)
        call: Any = (None, "q", ModelSettings(), [], None, [], ModelTracing.DISABLED)
        ids: Any = {"previous_response_id": None, "conversation_id": None, "prompt": None}
        reply = await model.get_response(*call, **ids)
        assert reply.output[0].type == "message"
        events = [e async for e in model.stream_response(*call, **ids)]
        assert events[-1].type == "response.completed"
        assert theirs.inputs[before:] == ["q", "q"]  # each call made once, by the team's object


async def test_openai_arguments_the_harness_gives_itself_are_refused(harness: Any) -> None:
    from agents import Agent

    from tests.support.planned import PlannedModel

    h = harness()
    try:
        for name in sorted(OPENAI_OWN):
            with pytest.raises(Exception, match=name):
                h.wrap(Agent(name="a", model=PlannedModel([])), id=f"o-{name}",
                       framework_options={name: "x"})  # fmt: skip
    finally:
        await h.aclose()


# --------------------------------------------------------------------------- ReAct
async def test_reacts_deep_agents_options_reach_create_deep_agent_as_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import deepagents
    from deepagents import FilesystemPermission
    from langgraph.cache.memory import InMemoryCache
    from pydantic import BaseModel

    from tests.support.chat_model import ScriptedChatModel

    class Count(BaseModel):
        units: int

    from deepagents.graph import DeepAgentState

    class State(DeepAgentState):  # type: ignore[misc]
        notes: str

    given: dict[str, Any] = {}
    real = deepagents.create_deep_agent

    def capture(*args: Any, **kw: Any) -> Any:
        given.update(kw)
        return real(*args, **kw)

    monkeypatch.setattr(deepagents, "create_deep_agent", capture)
    permissions = [FilesystemPermission(operations=["read"], paths=["/**"])]
    cache = InMemoryCache()
    ReAct(
        system_prompt="s", model=ScriptedChatModel(turns=[]), permissions=permissions,
        response_format=Count, context_schema=dict, cache=cache, max_repeats=4,
        state_schema=State,
    )  # fmt: skip
    # ``effort`` is sent with a model name's calls: on a team's own chat model it is refused
    with pytest.raises(Exception, match="effort is for a model name"):
        ReAct(system_prompt="s", model=ScriptedChatModel(turns=[]), effort="low")
    assert given["permissions"] == permissions and given["response_format"] is Count
    assert given["context_schema"] is dict and given["cache"] is cache
    assert given["state_schema"] is State
    stall = [m for m in given["middleware"] if type(m).__name__ == "StallGuard"]
    assert stall and getattr(stall[0], "limit", 4) == 4


# --------------------------------------------------------------------------- graphs
GRAPH_KEPT: Final = (
    "nodes", "interrupt_before_nodes", "interrupt_after_nodes", "debug", "cache", "name",
    "context_schema", "builder", "stream_transformers",
)  # fmt: skip


@pytest.mark.parametrize("framework", ["create_agent", "create_deep_agent"])
async def test_a_graphs_own_parameters_are_the_graph_the_harness_runs(
    framework: str, harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their parameters are spent building the graph: the harness runs that graph (or a copy
    holding the run's checkpointer), its nodes, breakpoints, schemas, cache, debug and name
    the team's."""
    from langchain.agents import create_agent
    from langgraph.cache.memory import InMemoryCache
    from langgraph.pregel import Pregel
    from pydantic import BaseModel

    from tests.support.chat_model import ScriptedChatModel

    class Count(BaseModel):
        units: int

    common = {"response_format": Count, "context_schema": dict, "debug": True,
              "cache": InMemoryCache(), "name": "team-graph"}  # fmt: skip
    if framework == "create_agent":
        from langchain.agents import AgentState
        from langgraph.stream import StreamTransformer

        class Seen(StreamTransformer):  # type: ignore[misc]
            pass

        class Kept(AgentState):  # type: ignore[type-arg]
            notes: str

        graph = create_agent(ScriptedChatModel(turns=[]), tools=[], interrupt_before=["model"],
                             interrupt_after=["model"], state_schema=Kept,
                             transformers=[Seen], **common)  # fmt: skip
        assert Seen in graph.stream_transformers and "notes" in graph.builder.channels
    else:
        from deepagents import create_deep_agent
        from deepagents.graph import DeepAgentState

        class DeepKept(DeepAgentState):  # type: ignore[misc]
            notes: str

        graph = create_deep_agent(model=ScriptedChatModel(turns=[]), state_schema=DeepKept,
                                  **common)  # fmt: skip
        assert "notes" in graph.builder.channels
    ran: list[Any] = []

    async def astream(self: Any, *a: Any, **kw: Any) -> Any:
        ran.append(self)
        raise Stop
        yield  # pragma: no cover

    monkeypatch.setattr(Pregel, "astream", astream)
    h = harness()
    try:
        await h.wrap(graph, id="graph").run("hi", user="u")
    finally:
        await h.aclose()
    [run] = ran[:1]
    for name in GRAPH_KEPT:
        assert getattr(run, name) == getattr(graph, name) or (
            name == "nodes" and set(run.nodes) == set(graph.nodes)
        ), name


# --------------------------------------------------------------------------- Kimi Code
async def test_kimis_own_options_reach_its_session(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``mcp_servers`` beside the harness's, ``mode``, ``env`` and ``cwd`` reach Kimi's session
    as given (``FAKE_ACP_RECORD``); Kimi's cron (the duplicate of the harness's schedules) is
    turned off in its environment."""
    from trellis.harness.adapters.acp import kimi

    record = tmp_path / "record.json"
    cwd = tmp_path / "work"
    cwd.mkdir()
    own = {"name": "own", "command": "/bin/true", "args": [], "env": []}
    agent = kimi(
        model="scripted", cwd=str(cwd), mode="plan", mcp_servers=[own],
        reads=[str(tmp_path / "shared")], command=sys.executable,
        env={"KIMI_TEAM_VAR": "1", "FAKE_ACP_SCRIPT": json.dumps([{"text": "done"}]),
             "FAKE_ACP_RECORD": str(record)},
    )  # fmt: skip
    agent = dataclasses.replace(agent, command=(sys.executable, FAKE_ACP))
    h = harness()
    h.settings = h.settings.model_copy(update={"host_execution": "allow"})
    try:
        done = await h.wrap(agent, id="kimi").run("hi", user="u")
    finally:
        await h.aclose()
    assert done.status is RunStatus.SUCCESS, done.error
    seen = json.loads(record.read_text())
    [started] = seen["started"]
    assert started["cwd"] == str(cwd) and started["env"]["KIMI_TEAM_VAR"] == "1"
    assert started["env"]["KIMI_DISABLE_CRON"] == "1"
    servers = {s["name"] for s in seen["sessions"][0]["servers"]}
    assert {"own", "trellis"} <= servers
    assert "plan" in seen["modes"]


async def test_openai_usage_the_team_says_is_kept(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose ``RunConfig`` says whether a streamed reply carries its usage keeps its word
    (H16 asks only where nothing says it)."""
    import agents
    from agents import ModelSettings, RunConfig

    agent, _ = openai_samples()
    said = RunConfig(model_settings=ModelSettings(include_usage=False))
    handed: list[dict[str, Any]] = []

    async def run(starting: Any, given: Any, **kw: Any) -> Any:
        handed.append(kw)
        raise Stop

    h = harness()
    try:
        wrapped = h.wrap(agent, id="usage", framework_options={"run_config": said})
        monkeypatch.setattr(agents.Runner, "run", run)
        await wrapped.run("hi", user="u")
    finally:
        await h.aclose()
    assert handed[0]["run_config"].model_settings.include_usage is False
