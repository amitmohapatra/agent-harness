"""The inventory behind ``docs/research/native-features.md``: each framework's public surface,
enumerated from the installed packages (and, for the two CLIs, from the adapter's own tables of
their tools), each item mapped to how a run through the harness is known to handle it.

    python -m benchmark.cost.native_surface > docs/research/native-features.md

Buckets (:data:`BUCKETS`): ``case`` (a case of ``benchmark.cost.native`` runs it, scripted free
and live in the paid round), ``matrix`` (the matrix's cells of that feature id prove it per
adapter with a scripted model: ``tests/matrix/features.py``), ``test`` (an existing test file
proves it), ``design`` (not reachable through a run of the harness, by design: why), ``memory``
(only with memory on: not applicable here), ``type`` (a data type, an error or a helper the
other items use: no behaviour of its own), and ``gap`` (NOT COVERED: nothing here proves how a
run handles it). An item no specific rule names falls to its family's last rule (``type``;
the harness's: ``design``): the page lists each item with its bucket, so a new version's new
names are seen there (and the page test fails until it is rendered again).
"""

from __future__ import annotations

import dataclasses
import inspect
import re
import typing
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

BUCKETS: Final = ("case", "matrix", "test", "design", "replaced", "memory", "type", "gap")
#: The round's arms each family's items are the surface of.
ARMS: Final = {
    "claude": ("claude",),
    "kimi": ("kimi",),
    "openai": ("openai",),
    "langchain": ("langgraph", "graph"),
    "deepagents": ("deepagents", "react-deep"),
    "react": ("react", "react-deep"),
    "harness": ("react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude",
                "kimi"),
}  # fmt: skip


@dataclass(frozen=True)
class Rule:
    """Items of a family (``pattern``: a regular expression over ``kind:name``, whole) and the
    bucket they are in, with its reference (a case id, a matrix feature id, a test file, why)."""

    pattern: str
    bucket: str
    ref: str


# --------------------------------------------------------------------------- the surface
def _fields(cls: type) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]  # type: ignore[arg-type]


def _params(fn: object) -> list[str]:
    return [p for p in inspect.signature(fn).parameters if p != "self"]  # type: ignore[arg-type]


def surface() -> dict[str, list[str]]:
    """Every family's items, ``kind:name``, from the installed packages."""
    import agents
    import claude_agent_sdk as claude
    import deepagents
    import langchain.agents.middleware as lm
    import langgraph.types as lt
    from deepagents import create_deep_agent
    from langchain.agents import create_agent

    import trellis
    from trellis import Agent, Harness, Hooks, ReAct
    from trellis.harness.adapters import acp
    from trellis.harness.adapters import claude as ours

    hooks = [n.removesuffix("HookInput") for n in claude.__all__ if n.endswith("HookInput")]
    out = {
        "claude": [
            *(f"option:{n}" for n in _fields(claude.ClaudeAgentOptions)),
            *(f"tool:{n}" for n in sorted({*ours.BUILTIN_SIDE_EFFECTS, *ours.OUTLIVES_THE_QUERY,
                                           *ours.UNHELD_AGENTS})),
            *(f"mode:{n}" for n in typing.get_args(claude.PermissionMode)),
            *(f"hook:{n}" for n in hooks if n and n != "Base"),
            *(f"export:{n}" for n in claude.__all__),
        ],
        "kimi": [
            *(f"tool:{n}" for n in sorted({*acp.KIMI_BUILTINS, "CronCreate", "CronList",
                                           "CronDelete"})),
            *(f"option:{n}" for n in _params(acp.kimi)),
        ],
        "openai": [
            *(f"agent:{n}" for n in _fields(agents.Agent)),
            *(f"run_config:{n}" for n in _fields(agents.RunConfig)),
            *(f"runner:{n}" for n in _params(agents.Runner.run)),
            *(f"export:{n}" for n in agents.__all__),
        ],
        "langchain": [
            *(f"create_agent:{n}" for n in _params(create_agent)),
            *(f"middleware:{n}" for n in lm.__all__),
            *(f"langgraph:{n}" for n in lt.__all__),
        ],
        "deepagents": [
            *(f"create_deep_agent:{n}" for n in _params(create_deep_agent)),
            *(f"export:{n}" for n in deepagents.__all__),
            *(f"tool:{n}" for n in ("ls", "read_file", "write_file", "edit_file", "delete",
                                    "glob", "grep", "execute", "task", "compact_conversation")),
        ],
        "react": [f"option:{n}" for n in _params(ReAct)],
        "harness": [
            *(f"export:{n}" for n in trellis.__all__),
            *(f"agent:{n}" for n in _public(Agent)),
            *(f"harness:{n}" for n in _public(Harness)),
            *(f"hooks:{n}" for n in _public(Hooks)),
            *(f"tool:{n}" for n in HARNESS_TOOLS),
        ],
    }  # fmt: skip
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def _public(cls: type) -> list[str]:
    return [n for n, _ in inspect.getmembers(cls) if not n.startswith("_")]


#: The tools the harness itself gives a run's model (memory off unless said), as its code names
#: them: ``schedules.SCHEDULE_TOOLS``, ``own_runs.RUNS_TOOLS``, ``ask_user``, the result readers,
#: the sandbox's, the skills', the window's tool search, Code Mode's (gateway), memory's.
HARNESS_TOOLS: Final = (
    "schedule_task", "list_schedules", "update_schedule", "cancel_schedule", "list_runs",
    "ask_user", "read_file", "query_result", "sandbox_exec", "sandbox_read", "sandbox_write",
    "list_skills", "load_skill", "tool_search", "get_tool_docs", "execute_tool_code",
    "list_tool_files", "read_tool_file", "memory_remember", "memory_forget", "memory_search",
)  # fmt: skip


# --------------------------------------------------------------------------- the mapping
def _r(pattern: str, bucket: str, ref: str) -> Rule:
    return Rule(pattern, bucket, ref)


_TYPE: Final = "a data type, an error or a helper: no behaviour of its own"
_CONTRACT_CLAUDE: Final = "tests/contract/test_native_claude.py"
_CONTRACT_KIMI: Final = "tests/contract/test_native_kimi.py"
_CONTRACT_OPENAI: Final = "tests/contract/test_native_openai.py"
_CONTRACT_LG: Final = "tests/contract/test_native_langgraph.py"
_OPTIONS: Final = "tests/unit/test_native_options.py"
_BUILTINS: Final = "tests/unit/test_native_builtins.py"
_LAYERS: Final = "tests/unit/test_native_layers.py"

RULES: Final[dict[str, tuple[Rule, ...]]] = {
    "claude": (
        _r("tool:TodoWrite|tool:Task(Create|Get|List|Update)", "case", "native-plan"),
        _r("tool:(Agent|Task|SubagentHandback)", "case", "native-subagent"),
        _r("tool:(Write|Read|Edit|MultiEdit)", "case", "native-files-cli"),
        _r("tool:Bash", "case", "native-shell, hitl-cli-approve"),
        _r("tool:(EnterPlanMode|ExitPlanMode)|mode:plan", "case", "native-plan-mode"),
        _r(
            "tool:AskUserQuestion",
            "replaced",
            "by the harness's ask_user (hitl-ask): disallowed in a run nobody attends "
            "(adapters/claude.py:1902; " + _BUILTINS + "); offered only in a run a person "
            "reads (a chat front end: matrix F36a)",
        ),
        _r(
            "tool:(CronCreate|CronDelete|CronList|ScheduleWakeup|RemoteTrigger)",
            "replaced",
            "by the harness's schedules (matrix F95): disallowed, as it dies with the query "
            "(adapters/claude.py:320; " + _OPTIONS + ")",
        ),
        _r(
            "tool:(SendMessage|ListAgents|TeamCreate|TeamDelete)",
            "design",
            "disallowed: agents no run can hold (adapters/claude.py:339)",
        ),
        _r(
            "tool:(WebSearch|WebFetch)",
            "design",
            "decided by the tool catalog alone: refused until an "
            "administrator gives it a risk (adapters/claude.py:298, CLAUDE_NETWORK; "
            + _BUILTINS
            + "): not cased (an external host)",
        ),
        _r(
            "tool:Skill|option:(skills|plugins)",
            "test",
            "the skills suite (benchmark/cost/skills.py) and tests/unit/test_bench_skills.py",
        ),
        _r(
            "tool:ToolSearch",
            "test",
            _BUILTINS + " (runs unasked; Claude Code's own: the harness's tool_search is not "
            "offered, rule B)",
        ),
        _r(
            "tool:.*",
            "test",
            _BUILTINS + " (the harness's decision on it, from BUILTIN_SIDE_EFFECTS: run, a "
            "person asked, or refused)",
        ),
        _r("option:(permission_mode)", "case", "native-plan-mode (plan); hitl-* (default)"),
        _r("option:(cli_path)", "test", "tests/unit/test_bench_complex.py (the scripted CLI)"),
        _r(
            "option:.*",
            "test",
            _OPTIONS + " (every option reaches the CLI as the team set it; what the harness "
            "adds to system_prompt, mcp_servers, disallowed_tools, settings, env, hooks, "
            "can_use_tool, sandbox and permission_prompt_tool_name is listed there; resume, "
            "continue_conversation and permission_prompt_tool_name as a run's own options are "
            "refused)",
        ),
        _r("mode:default", "case", "hitl-approve (the harness's can_use_tool answers)"),
        _r(
            "mode:.*",
            "test",
            _BUILTINS + " (the harness's hook decides in every mode; Claude Code's own "
            "question is the mode's, rule C); " + _OPTIONS,
        ),
        _r(
            "hook:.*",
            "test",
            _OPTIONS + " (a team's hooks kept, the harness's own beside them)",
        ),
        _r(
            "export:(query|ClaudeSDKClient|ClaudeAgentOptions|tool|create_sdk_mcp_server)",
            "test",
            "tests/integration/test_claude.py (the scripted CLI)",
        ),
        _r(
            "export:(list_sessions|get_session_info|get_session_messages|list_subagents|"
            "get_subagent_messages|rename_session|tag_session|delete_session|fork_session|"
            "import_session_to_store|.*_from_store|.*_via_store|project_key_for_directory|"
            "fold_session_summary)",
            "design",
            "the SDK's session helpers: a team's own calls "
            "outside a run; the harness keeps the session in the run's journal",
        ),
        _r("export:AgentDefinition", "test", _OPTIONS + " (agents=, as the team set it)"),
        _r("export:.*", "type", _TYPE),
    ),
    "kimi": (
        _r("tool:TodoList", "case", "native-plan"),
        _r("tool:(Agent|AgentSwarm)", "case", "native-subagent"),
        _r("tool:(Write|Read|Edit|ReadMediaFile)", "case", "native-files-cli"),
        _r("tool:Bash", "case", "native-shell, hitl-cli-approve"),
        _r(
            "tool:(EnterPlanMode|ExitPlanMode)",
            "test",
            "tests/integration/test_acp.py (a plan reviewed by a person); no case: Kimi Code's "
            "model has no tool to enter plan mode (only its user turns it on)",
        ),
        _r(
            "tool:AskUserQuestion",
            "design",
            "asked over ACP forms as the run's question in a run a person reads (matrix "
            "F36a); the harness offers no ask_user of its own beside it (adapters/acp.py:1096) "
            "unless a team declares one: duplicate D2; " + _BUILTINS,
        ),
        _r(
            "tool:(CronCreate|CronList|CronDelete)",
            "replaced",
            "by the harness's schedules (matrix F95): turned off, KIMI_DISABLE_CRON and "
            "[tools] disabled (adapters/acp.py:315; " + _OPTIONS + ")",
        ),
        _r(
            "tool:(FetchURL|WebSearch)",
            "design",
            "decided by the tool catalog alone (KIMI_NETWORK): "
            "refused until an administrator gives it a risk; not cased (an external host)",
        ),
        _r("tool:Skill", "test", "the skills suite and tests/unit/test_bench_skills.py"),
        _r(
            "tool:(TaskList|TaskOutput|TaskStop|WaitFor)",
            "test",
            "tests/integration/test_acp_background.py (background work)",
        ),
        _r(
            "tool:.*",
            "test",
            _BUILTINS + " (the harness's answer to its permission request, from KIMI_BUILTINS)",
        ),
        _r(
            "option:sandbox",
            "gap",
            "kimi(sandbox=) is proven only against the real Kimi CLI "
            "(tests/integration/test_skill_files_in_sandbox.py, KIMI_BIN): no free double runs "
            "the ACP agent inside a sandbox",
        ),
        _r(
            "option:skills",
            "test",
            "tests/integration/test_acp.py (the run's skills in Kimi's skills folder, scripted "
            "ACP agent)",
        ),
        _r("option:.*", "test", _OPTIONS + " (the session's cwd, env, mode and MCP servers)"),
    ),
    "openai": (
        _r(
            "agent:handoffs|export:(handoff|Handoff|HandoffInputData|HandoffInputFilter)",
            "case",
            "native-handoff",
        ),
        _r("agent:(handoff_description)", "case", "native-handoff"),
        _r(
            "agent:(tools|name|instructions|model|model_settings)|export:(Agent|Runner|"
            "function_tool|FunctionTool|ModelSettings|OpenAIChatCompletionsModel)",
            "case",
            "every case (the arm as built)",
        ),
        _r(
            "agent:(input_guardrails)|export:(input_guardrail|InputGuardrail|"
            "InputGuardrailTripwireTriggered|GuardrailFunctionOutput)",
            "case",
            "hitl-guardrail",
        ),
        _r(
            "export:(ToolApprovalItem|RunState)",
            "case",
            "hitl-native-approve, hitl-native-reject, hitl-native-restart (needs_approval)",
        ),
        _r(
            "agent:(output_guardrails)|export:(output_guardrail|OutputGuardrail|"
            "ToolInputGuardrail|ToolOutputGuardrail|tool_input_guardrail|tool_output_guardrail)",
            "test",
            "tests/integration/test_openai_agents_features.py (an output guardrail trips; tool "
            "guardrails decide what runs); " + _OPTIONS,
        ),
        _r(
            "export:(Session|SessionABC|SQLiteSession|SessionSettings)|runner:session",
            "test",
            _CONTRACT_OPENAI + " (the team's own session)",
        ),
        _r(
            "export:(OpenAIConversationsSession|OpenAIResponsesCompaction.*|"
            "is_openai_responses_compaction_aware_session|CompactionItem|"
            "ResponsesWebSocketSession|responses_websocket_session|OpenAIResponses.*|"
            "previous_response_id|conversation_id)|runner:(previous_response_id|"
            "auto_previous_response_id|conversation_id)",
            "design",
            "OpenAI's own server state "
            "(the Responses API): the arm runs on a chat completions endpoint (Anthropic's)",
        ),
        _r(
            "export:(WebSearchTool|FileSearchTool|CodeInterpreterTool|ImageGenerationTool.*|"
            "HostedMCPTool|ComputerTool|ToolSearchTool|LocalShellTool|ShellTool|ApplyPatchTool|"
            "ProgrammaticToolCallingTool|CustomTool)",
            "design",
            "a hosted or Responses-API tool: "
            "not offered on a chat completions endpoint (the arm's shell is the harness's "
            "sandbox_exec: native-shell)",
        ),
        _r(
            "export:sandbox|run_config:sandbox",
            "test",
            "tests/integration/test_framework_options.py, test_openai_agents_as_is.py (a "
            "SandboxAgent, its shell, outputs and memory)",
        ),
        _r("agent:mcp_servers|agent:mcp_config", "matrix", "F18s"),
        _r("agent:hooks|runner:hooks|export:(RunHooks|AgentHooks)", "test", _CONTRACT_OPENAI),
        _r("runner:(max_turns)", "matrix", "F70"),
        _r("runner:(starting_agent|input|context|run_config)", "test", _CONTRACT_OPENAI),
        _r(
            "run_config:(call_model_input_filter|tool_not_found_behavior|model_provider|"
            "model_settings|model|tracing_disabled|session_input_callback)",
            "test",
            _CONTRACT_OPENAI,
        ),
        _r(
            "run_config:(tracing|trace_.*|workflow_name|group_id)|export:(trace|.*_span|Span.*|"
            ".*SpanData|Trace|TracingProcessor|add_trace_processor|set_trace_.*|"
            "set_tracing_.*|flush_traces|get_current_.*|gen_.*_id)",
            "design",
            "the SDK's tracing "
            "(turned off in the arm: it would send to OpenAI); the harness's own spans: matrix F57",
        ),
        _r(
            "agent:(output_type|tool_use_behavior|reset_tool_choice|prompt)|"
            "run_config:(handoff_input_filter|nest_handoff_history|handoff_history_mapper|"
            "input_guardrails|output_guardrails|tool_error_formatter|session_settings|"
            "reasoning_item_id_policy|tool_execution|tool_name_collision_policy|"
            "output_guardrail_blocked_message)|runner:error_handlers",
            "test",
            _OPTIONS + " (each reaches the Runner as the team set it); "
            "tests/integration/test_openai_agents_features.py, test_openai_agents_as_is.py "
            "(their behaviour)",
        ),
        _r(
            "export:(Runner|run_demo_loop|set_default_openai_.*|enable_verbose_stdout_logging|"
            "MultiProvider|OpenAIProvider|OpenAIAgentRegistrationConfig)",
            "design",
            "process-wide set-up or a demo loop: no part of a run",
        ),
        _r(
            "export:(retry_policies|RetryPolicy|ModelRetry.*|RetryDecision)",
            "test",
            _OPTIONS + " (model_settings, its retry with them, reach the Runner as set; the "
            "harness's own retries: matrix F21)",
        ),
        _r(
            "export:(StopAtTools|ToolsToFinalOutput.*|Prompt|DynamicPromptFunction|"
            "GenerateDynamicPromptData|nest_handoff_history|default_handoff_history_mapper)",
            "test",
            _OPTIONS + "; tests/integration/test_openai_agents_features.py "
            "(tool_use_behavior), test_openai_agents_as_is.py (the handoff history)",
        ),
        _r(
            "export:(apply_diff|ApplyPatch.*|Shell.*|LocalShell.*|ComputerTool.*|"
            "ComputerProvider|CustomTool.*|MCPToolApproval.*|MCPApproval.*|WebSearchToolImage.*)",
            "design",
            "a hosted or Responses-API tool's: not offered on a chat completions endpoint",
        ),
        _r("export:(RunResultStreaming|.*StreamEvent)", "matrix", "F02"),
        _r(
            "export:(Computer|AsyncComputer|Environment|Button|resolve_computer|"
            "dispose_resolved_computers)",
            "design",
            "computer use: a hosted tool (Responses API)",
        ),
        _r("export:.*", "type", _TYPE),
    ),
    "langchain": (
        _r(
            "middleware:(TodoListMiddleware)",
            "case",
            "native-plan (deepagents: the team's; langgraph: the harness's own, held: finding "
            "N1; graph: a hand-built StateGraph has no middleware)",
        ),
        _r(
            "middleware:(HumanInTheLoopMiddleware|InterruptOnConfig)",
            "case",
            "hitl-native-approve, hitl-native-reject, hitl-native-edit, hitl-native-restart",
        ),
        _r(
            "langgraph:(interrupt|Interrupt|Command)",
            "case",
            "hitl-native-approve, hitl-native-reject, hitl-native-edit (the approval middleware "
            "interrupts; resumed with Command)",
        ),
        _r(
            "create_agent:(model|tools|system_prompt|middleware|checkpointer|name)",
            "case",
            "every case (the arm as built)",
        ),
        _r(
            "langgraph:(Checkpointer|ensure_valid_checkpointer|Durability|StateSnapshot)",
            "case",
            "hitl-native-restart (the run's RunCheckpointer: an InMemorySaver dies, N3)",
        ),
        _r("langgraph:(StreamMode|StreamWriter|.*StreamPart|.*Payload)", "matrix", "F02"),
        _r(
            "langgraph:(RetryPolicy)|middleware:(ModelRetryMiddleware|ToolRetryMiddleware)",
            "matrix",
            "F21 (the harness's retries; the framework's own: gap)",
        ),
        _r(
            "langgraph:(Send|PregelTask|PregelExecutableTask|CheckpointTask)",
            "matrix",
            "F25r (parallel calls); a team's own Send fan-out: gap",
        ),
        _r(
            "middleware:(SummarizationMiddleware|ContextEditingMiddleware|ClearToolUsesEdit)",
            "matrix",
            "F65 / F65f (the harness's window fitting); the framework's own, opt-in: gap",
        ),
        _r(
            "middleware:CodexSandboxExecutionPolicy",
            "gap",
            "the policy runs commands in the Codex CLI's sandbox, which no free test can start; "
            "a team's policy reaches ShellToolMiddleware as a Docker one does "
            "(tests/unit/test_host_execution.py), but no test names this one",
        ),
        _r(
            "middleware:(ShellToolMiddleware|HostExecutionPolicy|DockerExecutionPolicy)",
            "test",
            "tests/integration/test_create_agent_library.py (its shell runs, announced); "
            "tests/unit/test_host_execution.py (a Docker policy); a graph with it is given no "
            "sandbox_exec (adapters/langgraph.py:253, rule B)",
        ),
        _r(
            "middleware:(LLMToolSelectorMiddleware|ProviderToolSearchMiddleware)",
            "test",
            "docs/frameworks/capabilities.md (opt-in, left as is); tests/unit/test_fit_finder.py",
        ),
        _r(
            "middleware:(ModelCallLimitMiddleware|ToolCallLimitMiddleware)",
            "matrix",
            "F70 (the harness's step limit); the framework's own: gap",
        ),
        _r(
            "create_agent:(interrupt_before|interrupt_after)",
            "test",
            "tests/integration/test_langgraph_library.py (a static breakpoint); " + _OPTIONS,
        ),
        _r("create_agent:(store)", "memory", "the store is memory's place with memory on"),
        _r(
            "create_agent:.*",
            "test",
            _OPTIONS + " (the graph the harness runs is the team's: its schemas, cache, debug, "
            "transformers); tests/integration/test_create_agent_library.py (response_format)",
        ),
        _r(
            "middleware:(AutoModeMiddleware|FilesystemFileSearchMiddleware|LLMToolEmulator|"
            "ModelFallbackMiddleware|PIIMiddleware|PIIDetectionError|PIIMatch|RedactionRule|"
            "ToolErrorMiddleware)",
            "test",
            "tests/integration/test_create_agent_library.py (each run as the library runs it)",
        ),
        _r(
            "middleware:ModelRouterMiddleware",
            "test",
            "tests/integration/test_react_routed_fallback.py",
        ),
        _r(
            "middleware:ModelRefusalMiddleware",
            "gap",
            "a team's middleware is a node of the graph the harness runs (" + _OPTIONS + "), "
            "but no free test drives a model refusal through it",
        ),
        _r(
            "middleware:(TracePolicy|TriggerClause|configure_trace_policy|omit_payload)",
            "design",
            "LangSmith's tracing policy, process-wide: no part of a run (the harness's own "
            "spans: matrix F57)",
        ),
        _r(
            "middleware:(AgentMiddleware|after_agent|after_model|before_agent|before_model|"
            "dynamic_prompt|hook_config|wrap_model_call|wrap_tool_call)",
            "test",
            _CONTRACT_LG + " (a team's own middleware sees each request as alone)",
        ),
        _r(
            "langgraph:(TimeoutPolicy|CachePolicy)",
            "test",
            "tests/integration/test_langgraph_library.py (a node's timeout and cache policies)",
        ),
        _r(
            "langgraph:(TracePolicy|omit_payload)",
            "design",
            "LangSmith's tracing policy, process-wide: no part of a run (matrix F57)",
        ),
        _r(".*", "type", _TYPE),
    ),
    "deepagents": (
        _r("tool:(write_file|read_file|edit_file|ls|glob|grep|delete)", "case", "native-files"),
        _r(
            "tool:task|create_deep_agent:subagents|export:(SubAgent|SubAgentMiddleware|"
            "CompiledSubAgent|GeneralPurposeSubagentProfile)",
            "case",
            "native-subagent",
        ),
        _r("tool:execute", "case", "native-shell"),
        _r(
            "create_deep_agent:interrupt_on",
            "case",
            "hitl-native-approve, hitl-native-reject, hitl-native-edit (finding N2), "
            "hitl-native-restart",
        ),
        _r(
            "create_deep_agent:(model|tools|system_prompt|middleware|checkpointer|name)",
            "case",
            "every case (the arm as built)",
        ),
        _r("create_deep_agent:skills", "test", "the skills suite (deep_agent(skills=))"),
        _r(
            "export:(AsyncSubAgent|AsyncSubAgentMiddleware)",
            "design",
            "a sub-agent on a LangGraph server of the team's (graph_id, url): no server here",
        ),
        _r(
            "create_deep_agent:(memory|store)|export:MemoryMiddleware",
            "memory",
            "Deep Agents' memory files and store: memory work, off here",
        ),
        _r(
            "tool:compact_conversation",
            "test",
            "tests/integration/test_deepagents_library.py (the graph's own, asks nobody)",
        ),
        _r(
            "create_deep_agent:(backend|permissions)|export:(FilesystemMiddleware|"
            "FilesystemPermission|FsToolName)",
            "test",
            "tests/unit/test_bench_complex.py (the react variants' backends and permissions)",
        ),
        _r(
            "create_deep_agent:.*",
            "test",
            _OPTIONS + " (the graph the harness runs is the team's); "
            "tests/integration/test_deepagents_library.py (a structured answer and context)",
        ),
        _r(
            "export:(RubricMiddleware|HarnessProfile|HarnessProfileConfig|"
            "register_harness_profile)",
            "test",
            "tests/integration/test_deepagents_library.py (a rubric; a harness profile)",
        ),
        _r(
            "export:(ProviderProfile|register_provider_profile)",
            "design",
            "a provider's settings registered process-wide, before any graph is built: no part "
            "of a run (the graph it shapes runs as built: " + _OPTIONS + ")",
        ),
        _r(".*", "type", _TYPE),
    ),
    "react": (
        _r(
            "option:(system_prompt|model|tools|max_steps|context_window|skills)",
            "case",
            "every case (the arm as built)",
        ),
        _r("option:(backend)", "case", "native-plan, native-subagent, native-files (react-deep)"),
        _r("option:(subagents)", "case", "native-subagent (Deep Agents' general-purpose helper)"),
        _r("option:(memory_files)", "memory", "memory files: memory work, off here"),
        _r("option:(middleware)", "test", "docs/frameworks/react.md; the matrix's react cells"),
        _r("option:(call_timeout)", "matrix", "F20"),
        _r(
            "option:.*",
            "test",
            _OPTIONS + " (permissions, response_format, state_schema, context_schema, cache, "
            "max_repeats reach create_deep_agent; effort with a team's own chat model refused)",
        ),
    ),
    "harness": (
        _r("agent:(run|start|stream)", "case", "every case"),
        _r("agent:resume", "case", "hitl-approve, hitl-reject, hitl-edit, hitl-ask"),
        _r("agent:cancel|agent:stop", "case", "hitl-cancel (cancel while waiting); matrix F05"),
        _r(
            "agent:execute|harness:worker",
            "case",
            "layers-durable (a worker dies, another finishes)",
        ),
        _r("agent:(checkpoints|rewind)", "test", "tests/integration/test_agent_rewind.py"),
        _r("agent:events", "matrix", "F60"),
        _r(
            "agent:schedule|harness:schedule_tools|tool:(schedule_task|list_schedules|"
            "update_schedule|cancel_schedule)",
            "matrix",
            "F95, F06; the schedules suite",
        ),
        _r("tool:list_runs", "matrix", "F96"),
        _r("tool:ask_user|export:ask_user", "case", "hitl-ask"),
        _r("tool:(read_file|query_result)", "case", "layers-large; matrix F26, F26q"),
        _r("tool:sandbox_exec", "case", "native-shell (langgraph, graph, openai); matrix F97"),
        _r("tool:(sandbox_read|sandbox_write)|export:sandbox", "matrix", "F97"),
        _r("tool:(list_skills|load_skill)", "test", "the skills suite"),
        _r("tool:tool_search", "matrix", "F65f (a window that holds a tool back)"),
        _r(
            "tool:(get_tool_docs|execute_tool_code|list_tool_files|read_tool_file)",
            "matrix",
            "F19 (Code Mode, the gateway's: off in the round)",
        ),
        _r(
            "tool:memory_.*|harness:memory_tools|agent:(run_memory|remembered|recalled|push|"
            "unused_context)",
            "memory",
            "memory's: off here",
        ),
        _r(
            "export:(Deny|Ask|Rewrite|Hooks)|hooks:before_tool",
            "case",
            "layers-policy (Deny); matrix F32, F33",
        ),
        _r("hooks:.*", "matrix", "F60 (the run's hooks and events)"),
        _r(
            "export:(Harness|Agent|ReAct|Settings|Result|RunHandle|Runtime|current|tool|"
            "middleware|deep_agent|kimi)",
            "case",
            "every case",
        ),
        _r("export:(Budget)", "matrix", "F09, F70"),
        _r("export:(mcp|stdio)", "matrix", "F18s"),
        _r("export:(a2a)", "matrix", "F16, F63"),
        _r("export:(openapi)", "test", "tests/contract/test_openapi.py"),
        _r("export:(stored)", "matrix", "F49"),
        _r("export:(llm_judge)", "matrix", "F55"),
        _r("export:(Output|OutputKind|Citation)", "type", _TYPE),
        _r("agent:(serve_chat)", "matrix", "F62"),
        _r("agent:(serve_a2a)", "matrix", "F63"),
        _r("harness:(wrap|aclose|harness_tools)|agent:aclose", "case", "every case"),
        _r("harness:(feedback|evaluate)|agent:(evals|judged|grounded)", "matrix", "F54, F55"),
        _r("harness:(notify|inbox)", "test", "the schedules suite (notifications)"),
        _r("harness:add_document", "memory", "a document for memory: off here"),
        _r("harness:prompt", "matrix", "F49"),
        _r("harness:conversation", "test", "tests/integration/test_conversation.py"),
        _r(
            "agent:native_tools",
            "test",
            _LAYERS + " (every arm; graph: never the harness's readers)",
        ),
        _r(
            ".*",
            "design",
            "an attribute the harness's own code reads during a run (not an API a case "
            "drives): exercised by every case and cell",
        ),
    ),
}


def mapped(family: str, item: str) -> Rule | None:
    """The rule an item of ``family`` falls under, the first that names it."""
    return next((r for r in RULES[family] if re.fullmatch(r.pattern, item)), None)


def inventory() -> dict[str, list[tuple[str, Rule]]]:
    return {
        f: [(i, mapped(f, i) or Rule(".*", "gap", "no rule names it")) for i in items]
        for f, items in surface().items()
    }


# --------------------------------------------------------------------------- the layers
_ALL: Final = ARMS["harness"]
#: The matrix's adapters, as its cells name them, each arm's.
MATRIX_ADAPTER: Final = {
    "react": "react", "react-deep": "react", "langgraph": "middleware", "graph": "langgraph",
    "deepagents": "deepagents", "openai": "openai_agents", "claude": "claude", "kimi": "kimi",
}  # fmt: skip


@dataclass(frozen=True)
class Layer:
    """One item of a harness layer (``layer``: runs, governance, tools), the arms it applies to,
    and per arm its bucket and reference: ``covered`` (the arms a case or a matrix cell covers),
    the rest ``gap`` (or ``design``, with ``why``)."""

    layer: str
    item: str
    bucket: str
    ref: str
    arms: tuple[str, ...] = _ALL
    elsewhere: str = "gap"
    why: str = ""
    #: an arm's own bucket and why, over the rest
    per: tuple[tuple[str, str, str], ...] = ()


def _m(feature: str) -> tuple[str, ...]:
    """The arms the matrix's runnable cells of ``feature`` cover."""
    from tests.matrix.generate import RUNNABLE

    adapters = {c.id.split("-")[1] for c in RUNNABLE if c.id.split("-")[0] == feature}
    return tuple(a for a in _ALL if MATRIX_ADAPTER[a] in adapters)


def layers() -> list[tuple[Layer, str, str, str]]:
    """Each layer item per arm: (item, arm, bucket, reference)."""
    out: list[tuple[Layer, str, str, str]] = []
    for item in LAYERS:
        covered = _m(item.ref) if item.bucket == "matrix" else item.arms
        own = {arm: (bucket, why) for arm, bucket, why in item.per}
        for arm in _ALL:
            if arm in own:
                out.append((item, arm, *own[arm]))
            elif arm in covered:
                out.append((item, arm, item.bucket, item.ref))
            else:
                out.append((item, arm, item.elsewhere, item.why or "no case, cell or test here"))
    return out


_TOOLS_WHY: Final = (
    "Claude Code and Kimi Code run commands with their own shell (Bash: native-shell)"
)
LAYERS: Final = (
    # the runs lifecycle
    Layer("runs", "start (a run in the background, its handle)", "case", "every case"),
    Layer("runs", "stream (the answer as it comes)", "matrix", "F02"),
    Layer("runs", "cancel a running run (mid-turn)", "matrix", "F05"),
    Layer("runs", "cancel while waiting for a person", "case", "hitl-cancel"),
    Layer("runs", "cancel while a tool runs (mid-tool)", "test",
          "tests/integration/test_run_limits.py (every adapter; claude scripted, kimi's entry "
          "the real CLI), test_acp.py (kimi scripted: the harness call under way cancelled)"),
    Layer("runs", "pause and resume (an approval, a question)", "case",
          "hitl-approve, hitl-ask; matrix F36, F04"),
    Layer("runs", "interrupt and continue in the same conversation", "test",
          "tests/integration/test_conversation.py::test_a_message_to_a_busy_conversation "
          "(every mode on every adapter; kimi's entry the real CLI)",
          per=(("kimi", "test", _LAYERS + " (scripted ACP agent; the next turn a new session, "
                "finding N7)"),)),
    Layer("runs", "steer (a message taken at the run's next step)", "test",
          "tests/integration/test_conversation.py::test_a_message_to_a_busy_conversation",
          per=(("graph", "design", "a graph without the harness's middleware has no step the "
                "harness sees: the message waits its turn (adapters/langgraph.py:326-330)"),
               ("kimi", "design", "ACP takes no message inside a turn: it waits its turn "
                "(adapters/acp.py:1080-1084; " + _LAYERS + ")"))),
    Layer("runs", "queue (a message to a busy conversation, its turn after)", "test",
          "tests/integration/test_conversation.py::test_a_message_to_a_busy_conversation",
          per=(("kimi", "test", _LAYERS + " (scripted ACP agent)"),)),
    Layer("runs", "queue order (priority, concurrency key)", "matrix", "F09q"),
    Layer("runs", "run time limit (TIMEOUT)", "matrix", "F09"),
    Layer("runs", "a run's own time limit", "matrix", "F09r"),
    Layer("runs", "tool time limit (a read says so; a write is never run again)", "matrix", "F20"),
    Layer("runs", "retry (a read after an error that may pass)", "matrix", "F21"),
    Layer("runs", "background runs (queued, claimed by a worker, their result)", "matrix", "F03"),
    Layer("runs", "a run's status and result read back (list_runs)", "matrix", "F96"),
    Layer("runs", "restart durability (a worker dies, another finishes)", "case",
          "layers-durable"),
    Layer("runs", "a pending approval across a process restart", "case",
          "hitl-restart (the harness's); hitl-native-restart (the framework's: finding N3)"),
    Layer("runs", "journal complete and replayed, not run again", "matrix", "F23"),
    Layer("runs", "journal larger than a checkpoint", "matrix", "F12"),
    Layer("runs", "per user apart (a user's runs and schedules their own)", "matrix", "F96"),
    Layer("runs", "per thread apart (one conversation's history not another's)", "test",
          "tests/integration/test_two_threads.py (every adapter, memory off)",
          per=(("kimi", "test", _LAYERS + " (two threads, two ACP sessions; the real CLI's "
                "entry in test_two_threads.py)"),)),
    Layer("runs", "runs service off (in process)", "case", "every case (the round's harness)"),
    Layer("runs", "runs service on (agent-runs)", "design", "", arms=(), elsewhere="design",
          why="no free double of agent-runs: tests/features/test_har_adapters.py runs against "
          "the real service (not run here); tests/contract/test_runs_wire.py the wire"),
    # governance
    Layer("governance", "allow / ask / deny per tool and side-effect class", "matrix", "F32"),
    Layer("governance", "a tool refused by policy (Deny in before_tool)", "case", "layers-policy"),
    Layer("governance", "approve", "case", "hitl-approve"),
    Layer("governance", "deny", "case", "hitl-reject; matrix F04"),
    Layer("governance", "edit (the call's arguments changed)", "case", "hitl-edit"),
    Layer("governance", "approval rules from the catalog", "matrix", "F33"),
    Layer("governance", "declared side effects (read, write, irreversible)", "case",
          "hitl-* (retire_sku irreversible), layers-durable (warehouse_count read)"),
    Layer("governance", "budget: steps", "matrix", "F70"),
    Layer("governance", "budget: time", "matrix", "F09"),
    Layer("governance", "budget: tool calls (max_tool_calls)", "test",
          "tests/features/test_har_adapters.py HAR-BUDGET (the real services: not run here)"),
    Layer("governance", "budget: tokens (max_tokens)", "test",
          _LAYERS + " (every in-process arm); tests/integration/test_react_spending.py, "
          "test_hot_paths.py (a graph), test_openai_agents.py, test_acp.py (kimi)",
          per=(("claude", "test", "finding N9 (rule A): each reply's tokens are noted as it "
                "comes, the query's next call past the cap refused; a background subagent "
                "stopped (test_claude_background_session.py); " + _LAYERS),)),
    Layer("governance", "budget: cost (max_cost)", "test",
          _LAYERS + " (a gateway's cost on every LangChain arm); "
          "tests/integration/test_react_spending.py",
          per=(("openai", "test", "finding N8 (rule A): its usage carries no cost, so no cap "
                "stops it; " + _LAYERS),
               ("kimi", "test", "finding N8 (rule A): its usage carries no cost; " + _LAYERS),
               ("claude", "test", "finding N9 (rule A): charged at the query's end, never "
                "stopped; " + _LAYERS))),
    Layer("governance", "TRELLIS_HOST_EXECUTION=deny", "test",
          "tests/unit/test_host_execution.py, tests/integration/test_host_default.py, "
          "test_code_default.py (the harness's own shell not given)"),
    Layer("governance", "an audit trail of every decision (events, the decision's reviewer)",
          "matrix", "F60"),
    Layer("governance", "the harness's tools governed alike", "matrix", "F95"),
    Layer("governance", "a developer's tools governed alike", "case", "hitl-*, layers-policy"),
    Layer("governance", "MCP tools governed alike", "matrix", "F18s"),
    Layer("governance", "the framework's own tools governed alike", "case",
          "native-shell, hitl-cli-approve", arms=("react", "react-deep", "claude", "kimi"),
          per=(("deepagents", "gap", "finding N4 (pending wt-deepfix): its state tools are not "
                "governed; execute and task are (native-shell, native-subagent)"),
               ("langgraph", "gap", "finding N4 (pending wt-deepfix): write_todos (the "
                "harness's Planning) is a state tool, not governed"),
               ("graph", "design", "a hand-built StateGraph: its ToolNode runs the team's "
                "and the harness's tools, no tool of the framework's own"),
               ("openai", "design", "no tool of its own on chat completions: its hosted tools "
                "are the Responses API's"))),
    # the harness's tools, each on each arm
    Layer("tools", "schedule_task, list_schedules, update_schedule, cancel_schedule", "matrix",
          "F95"),
    Layer("tools", "list_runs", "matrix", "F96"),
    Layer("tools", "ask_user", "case", "hitl-ask; matrix F36u"),
    Layer("tools", "read_file (a large result)", "matrix", "F26"),
    Layer("tools", "query_result", "case", "layers-large; matrix F26q"),
    Layer("tools", "sandbox_exec, sandbox_read, sandbox_write", "matrix", "F97",
          elsewhere="replaced", why=_TOOLS_WHY),
    Layer("tools", "tool_search (a window holding a tool back)", "matrix", "F65f",
          per=(("graph", "design", "FitWindow's own (middleware.py:3439): a graph built "
                "without the harness's middleware has none"),
               ("deepagents", "design", "FitWindow's own (middleware.py:3439): the arm's graph "
                "is built without the harness's middleware"),
               ("openai", "design", "no FitWindow on the OpenAI Agents SDK's loop"),
               ("kimi", "design", "Kimi Code fits its own context; no FitWindow"),
               ("claude", "replaced", "by Claude Code's own ToolSearch (rule B; "
                + _BUILTINS + ")"))),
    Layer("tools", "Code Mode (get_tool_docs, execute_tool_code, list_tool_files, "
          "read_tool_file)", "matrix", "F19"),
    Layer("tools", "list_skills, load_skill", "test", "the skills suite (benchmark/cost/skills.py)"),  # noqa: E501
    Layer("tools", "memory tools", "memory", "memory off", elsewhere="memory", why="memory off"),
)  # fmt: skip


# --------------------------------------------------------------------------- the page
#: Per arm, each feature of the category: whether its framework offers it as the arm is built,
#: the case, and what the free proof showed (``tests/unit/test_bench_native.py``).
SUMMARY: Final = (
    ("planning list", {
        "react": "held until a long task (ReAct's own design)",
        "react-deep": "native-plan: proof used",
        "langgraph": "native-plan: BLOCKED (N1): held, and a team's own refused",
        "graph": "not offered: a hand-built StateGraph has no middleware for LangChain's",
        "deepagents": "native-plan (team's TodoListMiddleware): proof used",
        "openai": "not offered", "claude": "native-plan (TodoWrite): proof used",
        "kimi": "native-plan (TodoList): proof used"}),
    ("sub-agent", {
        "react": "held until a long task", "react-deep": "native-subagent (task): proof used",
        "langgraph": "not offered", "graph": "not offered",
        "deepagents": "native-subagent (task): proof used",
        "openai": "native-handoff, native-agent-tool: proof used",
        "claude": "native-subagent (Agent): proof used",
        "kimi": "native-subagent (Agent): proof used"}),
    ("own file tools", {
        "react": "held until a long task", "react-deep": "native-files: proof used",
        "langgraph": "not offered", "graph": "not offered",
        "deepagents": "native-files: proof used", "openai": "not offered (SandboxAgent only)",
        "claude": "native-files-cli (Write/Read): proof used",
        "kimi": "native-files-cli (Write/Read): proof used"}),
    ("shell", {
        "react": "native-shell (execute)", "react-deep": "native-shell (execute)",
        "langgraph": "native-shell (ours: sandbox_exec)", "graph": "native-shell (ours)",
        "deepagents": "native-shell (execute)", "openai": "native-shell (ours: sandbox_exec)",
        "claude": "native-shell (Bash)", "kimi": "native-shell (Bash)"}),
    ("plan mode", {
        **dict.fromkeys(("react", "react-deep", "langgraph", "graph", "deepagents", "openai"),
                        "not offered"),
        "claude": "native-plan-mode: proof used",
        "kimi": "not offered as a case: only its user turns it on (no tool to enter it)"}),
)  # fmt: skip


#: What the harness does to a framework's own feature (file:line in ``src/trellis/harness``),
#: each seen in the free proof unless said.
FINDINGS: Final = (
    ("N1", "langgraph arm (`create_agent` + `middleware()`): the harness's `Planning` is named "
     "`TodoListMiddleware` (automatic.py:162-164), so a team's own `TodoListMiddleware` is "
     "refused by LangChain as a duplicate; `write_todos` is held until a long task "
     "(automatic.py:166-171): `feature_offered` off on that arm."),
    ("N2", "Deep Agents' `interrupt_on` edit: the edited call is asked again by governance "
     "(a second approval) before it runs."),
    ("N3", "A framework's own pending interrupt (LangChain's and Deep Agents' approval "
     "middleware) on the arm's `InMemorySaver` (memory off) is lost with its process: resuming "
     "it elsewhere ends ERROR (pipeline.py:1610, 'give every process a shared checkpointer'). "
     "OpenAI's pending approval (its `RunState`) survives. `hitl-native-restart` gives these "
     "arms the run's `RunCheckpointer`, a durable one (native.py `durable_approval`)."),
    ("N4", "Deep Agents' state tools (`write_todos`, `ls`, `read_file`, `write_file`, "
     "`edit_file`, `delete`, `glob`, `grep`; middleware.py:248) on a state backend change only "
     "the graph's state: neither governed nor passed to the hooks (middleware.py:675), traced "
     "as scratch, so they are absent from a row's calls (the detector reads the requests)."),
    ("N5", "Claude Code: `AskUserQuestion` disallowed in an unattended run "
     "(adapters/claude.py:1902); Cron/ScheduleWakeup/RemoteTrigger (adapters/claude.py:320) and "
     "agent teams (adapters/claude.py:339) always disallowed; `WebFetch`/`WebSearch` and Kimi's "
     "`FetchURL`/`WebSearch` not offered until the catalog gives them a risk or an "
     "`approve_when` (tools/bridge.py `offline`)."),
    ("N6", "Claude Code and Kimi Code: a write in the working folder and the host shell run "
     "unasked (announced), so their own permission request reaches a person only for a write "
     "outside the folder (hitl-cli-approve): the harness answers it, it does not pass it "
     "through (scripted CLIs only)."),
    ("N7", "Kimi Code: a turn cancelled while it waits is not resumed: the next turn is a new "
     "ACP session told the run was cancelled (scripted ACP agent)."),
    ("N8", "Rule A: a cost budget never stops an OpenAI or a Kimi run: their usage is accounted "
     "without a cost (hooks/openai_agents.py `counted`; adapters/acp.py:2019 `_answered_usage`; "
     "bridges/acp_live.py `accounted`), so `max_cost` is never reached (tests/unit/"
     "test_native_layers.py)."),
    ("N9", "Rule A: a cost budget never stops a Claude Code query: its cost is known only at its "
     "result (adapters/claude.py `ended`) and is never handed to the CLI as `max_budget_usd`, so "
     "a run of one query ends SUCCESS past a `max_cost`. A token cap stops it: each reply's "
     "tokens are noted on the budget as it comes (adapters/claude.py `replied`, "
     "`budget.noted`), and the query's next call is refused (`BUDGET_EXCEEDED`; tests/unit/"
     "test_native_layers.py). A background subagent is stopped (bridges/claude_live.py "
     "`_charge`)."),
    ("N10", "Closed: the graph arm (a graph built by hand binding `h.harness_tools()`) listed "
     "the harness's readers (`read_file`, `query_result`) as the graph's own; they are known "
     "by identity now (middleware.py `own_reader`), never listed or published as native "
     "(tests/unit/test_native_layers.py)."),
    ("D1", "Narrowed (rule B): on Claude Code and Kimi Code (in a folder of this machine) a "
     "kept result and the chat's kept files are files there, and the stub, the notes and the "
     "files note name them for their own Read, never `read_file`. `read_file` is still offered "
     "beside Read for what Read cannot open (tools/results.py `READ_FILE_OWN_DESCRIPTION`): an "
     "earlier run's addresses (`/runs/...`), the `/files` listing and other chats' files, a "
     "result or file not placed in the folder, a workbook as rows; the CLIs list a server's "
     "tools once a session, and `list_runs` can give a run's address in any run. "
     "`query_result` stays (no CLI computes over rows). Claude Code's own MCP result limit "
     "stays raised (adapters/claude.py:349-350) and Kimi's set (adapters/acp.py:444) so the "
     "harness keeps a large result first (every arm's offered tools scanned: "
     "tests/unit/test_native_offered.py; tests/integration/test_cli_own_read.py)."),
    ("D2", "Closed: a team's declared `ask_user` on Claude Code and Kimi Code asks with their "
     "own AskUserQuestion, never offered beside it (agent.py `_one_ask`): one ask tool on every "
     "arm (tests/unit/test_native_offered.py, tests/integration/test_one_ask.py)."),
    ("O1", "ReAct `main` (automatic.py): a held long-task tool (`task`, the scratch files) is "
     "held from the request only (automatic.py:245-252); a model calling it unoffered runs it "
     "(observed: `task` ran as a child run on a short task)."),
    ("O2", "ReAct (`main`, `deep`) with the window narrowed: FitWindow's line naming the held "
     "tools is in the instructions (middleware.py:3436 `FIT_HELD`), so they change as the held "
     "set changes (a provider's cached prefix is rewritten)."),
)  # fmt: skip

#: Each family's items per bucket in the first commit of this inventory (bb625948).
BEFORE: Final = {
    "claude": {"test": 31, "case": 18, "design": 33, "type": 132, "gap": 80},
    "kimi": {"case": 10, "design": 6, "test": 10, "gap": 10},
    "openai": {"case": 24, "matrix": 9, "test": 20, "design": 132, "type": 79, "gap": 41},
    "langchain": {"case": 16, "memory": 1, "test": 11, "type": 12, "matrix": 26, "gap": 33},
    "deepagents": {"case": 21, "test": 6, "memory": 3, "design": 2, "type": 3, "gap": 12},
    "react": {"case": 8, "memory": 1, "matrix": 1, "test": 1, "gap": 7},
    "harness": {"case": 34, "matrix": 35, "type": 3, "test": 8, "design": 24, "memory": 10,
                "gap": 1},
}  # fmt: skip
_OWN: Final = "tests/unit/test_native_own_agents.py::"
#: The harness's own agents (``ReAct``: ``main`` on ``create_agent``, its ``automatic.py``
#: long-task tools, ``deep`` on Deep Agents), each area's proof per variant.
OWN_AGENTS: Final = (
    ("tools", "a team's tools, MCP tools and the helpers reach the model once each, with their "
     "schemas; helpers only where rule B says (schedules, list_runs; no sandbox_exec beside "
     "Deep Agents' execute: tests/unit/test_native_offered.py, as the test conftest gives no "
     "shell here; the shell given by default: tests/integration/test_code_default.py)",
     _OWN + "test_a_teams_tools_its_mcp_tools_and_the_helpers_reach_the_model_once_each",
     _OWN + "test_the_automatic_long_task_tools_join_once_each_and_the_instructions_stay",
     _OWN + "test_a_teams_tools_its_mcp_tools_and_the_helpers_reach_the_model_once_each"),
    ("tools", "a large result kept, paged with one read_file, queried with query_result",
     _OWN + "test_a_large_result_is_kept_its_readers_offered_once_paged_and_queried; "
     "tests/integration/test_held_results.py",
     "layers-large (react: the long task's state files are Deep Agents')",
     _OWN + "test_a_large_result_is_kept_its_readers_offered_once_paged_and_queried "
     "(Deep Agents' own read_file)"),
    ("tools", "ask_user pauses the run and its answer resumes it",
     _OWN + "test_ask_user_pauses_the_run_and_its_answer_resumes_it; "
     "tests/integration/test_ask_user.py", "hitl-ask",
     _OWN + "test_ask_user_pauses_the_run_and_its_answer_resumes_it"),
    ("tools", "schedules, list_runs, the default shell", "matrix F95, F96; "
     "tests/integration/test_code_default.py", "matrix F95, F96",
     "matrix F95, F96; native-shell (Deep Agents' execute)"),
    ("skills", "listed once in the instructions, each skill tool once, its files load, a plain "
     "question loads none (both variants: the harness's list_skills/load_skill, react.py:320; "
     "Deep Agents' own SkillsMiddleware is deep_agent(skills=)'s)",
     _OWN + "test_skills_are_listed_once_loaded_with_their_files_and_a_plain_question_loads_none"
     "; tests/integration/test_skills_beside_questions.py",
     "tests/integration/test_skills_given_once.py",
     _OWN + "test_skills_are_listed_once_loaded_with_their_files_and_a_plain_question_loads_none"
     ),
    ("skills", "a skill's script runs",
     "tests/integration/test_skill_files_in_sandbox.py::"
     "test_react_runs_a_skills_script_where_load_skill_says_it_is", "as main",
     "tests/integration/test_skill_files_in_sandbox.py::"
     "test_react_runs_a_skills_script_where_load_skill_says_it_is (backend=sandbox())"),
    ("FitWindow", "many tools narrowed, tool_search offered once, the tool found called next "
     "(memory off); nothing hidden for good; off beside a provider's own tool search",
     _OWN + "test_a_narrowed_window_offers_tool_search_and_the_tool_found_is_called_next; "
     "tests/integration/test_react_many_tools.py, test_fit_window.py, test_fit_window_edges.py",
     "as main",
     _OWN + "test_a_narrowed_window_offers_tool_search_and_the_tool_found_is_called_next"),
    ("Deep Agents", "write_todos, the task helper (sync), async sub-agents, the virtual files, "
     "summarization, interrupt_on", "held until a long task (automatic.py): "
     "tests/integration/test_react_long_tasks.py",
     "tests/integration/test_react_long_tasks.py",
     "native-plan, native-subagent, native-files (react-deep); tests/integration/"
     "test_react_async_subagent.py, test_react_deep_agents.py, test_react_context.py"),
    ("Deep Agents", "the layers on those calls, inside a sub-agent too: governed, approved, "
     "recorded as a child run, its step limit", "n/a",
     "known N4 (the state tools, pending wt-deepfix)",
     _OWN + "test_the_deep_variants_task_helper_is_a_child_run_whose_irreversible_call_is_"
     "approved; tests/unit/test_bench_complex.py (the helper's step limit); known N4 for the "
     "state tools (pending wt-deepfix)"),
    ("context", "one system message, the same each turn; each turn adds only what is new",
     _OWN + "test_the_instructions_are_one_system_message_the_same_every_turn",
     _OWN + "test_the_automatic_long_task_tools_join_once_each_and_the_instructions_stay",
     _OWN + "test_the_instructions_are_one_system_message_the_same_every_turn"),
    ("context", "step and output limits as the benchmark's parity settings say (--max-steps; "
     "the routed model's own output limit, benchmark/cost/complex.py reply_limit)",
     _OWN + "test_the_step_limit_is_max_steps_model_calls_on_either_variant; "
     "tests/unit/test_bench_complex.py", "as main",
     _OWN + "test_the_step_limit_is_max_steps_model_calls_on_either_variant"),
)  # fmt: skip
#: Where the harness's own feature replaces a framework's (rule B's other side and the owner's
#: "replaced" state): per pair, the native one not offered (a) and the harness's offered,
#: working and recorded (b), per adapter; ``dup``: both offered at once (a finding).
#: Every arm's offered tools are scanned for these pairs in tests/unit/test_native_offered.py.
REPLACED: Final = (
    ("scheduling", "claude: Cron*/ScheduleWakeup/RemoteTrigger disallowed (a: "
     "tests/unit/test_native_options.py; b: matrix F95); kimi: Cron* off (a: "
     "tests/unit/test_native_options.py, KIMI_DISABLE_CRON; b: F95); other arms: no native "
     "scheduler (b: F95)", "none"),
    ("asking the user", "claude: AskUserQuestion disallowed unattended (a: "
     "tests/unit/test_native_builtins.py; b: hitl-ask); kimi: its own AskUserQuestion kept, "
     "the harness's held back (adapters/acp.py:1096); other arms: ask_user (hitl-ask)",
     "D2 (kimi, a declared ask_user)"),
    ("planning", "Deep Agents' write_todos, Claude's TodoWrite, Kimi's TodoList are theirs "
     "(native-plan); the harness has no planning tool of its own to offer beside them; "
     "LangChain arm: the harness's Planning is LangChain's TodoListMiddleware (N1)", "none"),
    ("memory tools (memory off)", "no memory tool offered on any arm (memory off: the "
     "offered tools of every arm in tests/unit/test_native_offered.py)", "none"),
    ("large results", "the harness keeps a large result on every arm (layers-large); on "
     "react-deep and deepagents Deep Agents' own read_file reads it (no second read_file)",
     "D1 (claude, kimi: their own Read opens it; read_file kept for earlier runs and other "
     "chats' files, query_result beside Read)"),
    ("sandbox / shell", "claude and kimi: their own shell, no sandbox_exec; react, react-deep, "
     "deepagents: Deep Agents' execute, no sandbox_exec; a graph with LangChain's "
     "ShellToolMiddleware: no sandbox_exec (adapters/langgraph.py:253)", "none"),
    ("skills", "claude: its plugin; kimi: its skills folder; deep_agent(skills=): Deep Agents' "
     "own; else list_skills/load_skill (tests/integration/test_skills_given_once.py)", "none"),
    ("sub-agents / background tasks", "every framework's own (Agent, task, handoffs); agent "
     "teams off on claude (owner's call, adapters/claude.py:339)", "none"),
    ("compaction / summarisation", "Deep Agents' and LangChain's own where the team gives "
     "them; FitWindow elsewhere (react main); Claude Code and Kimi Code their own", "none"),
    ("tool search", "claude: its own ToolSearch, no tool_search (rule B); FitWindow's "
     "tool_search only with the harness's middleware (middleware.py:3439)", "none"),
)  # fmt: skip
#: Rules A (the harness's core layers always apply), B (its helpers only where the framework
#: has none) and C (every other framework feature unchanged), per arm.
ABC: Final = (
    ("react", "held: governance, runs, budgets (tests/unit/test_native_layers.py); hooks: H1",
     "held", "H5 (its middleware= sees no toolbox call); its other options pass: "
     "tests/unit/test_native_options.py"),
    ("react-deep", "held, but N4 (pending wt-deepfix); hooks: H1", "held (Deep Agents' read_file, "
     "execute, task; no harness duplicate: tests/unit/test_native_offered.py)", "H5"),
    ("langgraph", "held, but N4 (pending wt-deepfix); hooks: H1", "held", "N1 (a team's "
     "TodoListMiddleware refused as a duplicate)"),
    ("graph", "held (a hand-built StateGraph: no state tool of its own); hooks: H1",
     "held (N10 closed)",
     "held (tests/unit/test_native_options.py)"),
    ("deepagents", "held, but N4 (pending wt-deepfix), N3; hooks: H1", "held", "N2"),
    ("openai", "N8 (a cost budget never stops it); hooks: H1, H2, H4", "held", "held (tests/unit/"
     "test_native_options.py)"),
    ("claude", "N9 (a cost budget never stops a query); hooks: H1, H2; its permission mode is "
     "its own question (tests/unit/test_native_builtins.py)", "D1",
     "N5, N6 (the options the harness adds to: tests/unit/test_native_options.py)"),
    ("kimi", "N8 (a cost budget never stops it); hooks: H1, H2, H3", "D1, D2", "N5, N6, N7"),
)  # fmt: skip
_HK: Final = "tests/unit/test_native_hooks.py"
#: The harness's hooks (``trellis.Hooks``: ``on_run_start``/``on_run_end`` each attempt,
#: ``before_tool`` (deny, ask, rewrite), ``after_tool`` (the outcome changed), ``on_error``,
#: ``on_output``) per arm and kind of tool, and a team's own hooks of its framework. A cell
#: says whether ``before_tool``/``after_tool`` fire (once each, in order) or which finding
#: says why not; "N4" is pending wt-deepfix.
HOOKS: Final = (
    ("react", "yes (" + _HK + ")", "yes (" + _HK + ", own agents)",
     "yes: list_runs, schedule_task, ask_user (" + _HK + ")", "H1",
     "execute: yes", "the automatic task helper: yes (tests/unit/test_native_own_agents.py)",
     "H5: its middleware= is inside the harness's (" + _HK + ")"),
    ("react-deep", "yes", "yes (" + _HK + ", own agents)", "yes: list_runs, schedule_task, "
     "ask_user (" + _HK + ")", "H1",
     "execute, task: yes; the state tools: N4", "yes: the task helper's calls (" + _HK + ")",
     "H5 (" + _HK + ")"),
    ("langgraph", "yes", "the same bridge as react's; not run separately", "yes: ask_user",
     "H1",
     "write_todos: N4", "n/a",
     "outside middleware(): yes (" + _HK + "); inside: H5; its callbacks: "
     "tests/integration/test_create_agent_library.py, test_framework_options.py"),
    ("graph", "yes", "the same bridge as react's; not run separately", "yes: ask_user", "H1",
     "n/a: a hand-built StateGraph has no tool of its own", "n/a",
     "none: a hand-built StateGraph has no middleware"),
    ("deepagents", "yes", "the same bridge as react's; not run separately", "yes: ask_user",
     "H1",
     "execute, task: yes; the state tools: N4", "yes: the task helper's calls",
     "outside middleware(): yes (" + _HK + ")"),
    ("openai", "yes", "its own servers governed (tests/integration/test_openai_agents_mcp.py); "
     "hooks not run separately", "yes: ask_user", "H1",
     "an agent tool: yes; a handoff: H4; a hosted tool: H2 (by code, not run)",
     "the agent handed to: governed by code (adapters/openai_agents.py:686), its calls not run",
     "RunHooks/AgentHooks beside the harness's: tests/integration/"
     "test_openai_agents_features.py, test_hooks.py; tests/unit/test_native_options.py"),
    ("claude", "yes (over MCP)", "yes (the team's tools are served over MCP)",
     "yes: ask_user", "H1", "before only: H2", "a subagent's harness calls: yes",
     "its own hooks (PreToolUse, PostToolUse, Stop, ...) beside the harness's: "
     "tests/integration/test_claude_sdk_features.py, test_claude.py, "
     "test_claude_background_session.py"),
    ("kimi", "yes (over MCP)", "yes (the team's tools are served over MCP)", "yes: ask_user",
     "H1", "asked: before only (H2); not asked: none (H3)",
     "none (H3: its sub-agent's own calls are not shown over ACP, by code; the scripted one "
     "makes none)",
     "not covered: Kimi Code's own hooks, if any, are its config's; no free double runs them"),
)  # fmt: skip
#: The holes in the harness's hooks (findings, not fixed here).
HOOK_FINDINGS: Final = (
    ("H1", "The harness's readers (`query_result`, its `read_file` of a kept result) never "
     "reach `before_tool`/`after_tool` on any arm: in-process they are answered in "
     "`HarnessTools` before the bridge (middleware.py:1935 `_kept_read`), elsewhere by "
     "tools/results.py `_recording`, recorded by `recorded` without the hooks "
     "(" + _HK + ")."),
    ("H2", "A call its framework runs itself fires `before_tool` (when it is asked: Claude "
     "Code's PreToolUse, Kimi's permission request: tools/bridge.py `permitted`) but never "
     "`after_tool`: tools/bridge.py `observed` records it without the hooks, so a hook "
     "cannot see or change a built-in's outcome; a provider's hosted tool (OpenAI) fires "
     "neither (" + _HK + ")."),
    ("H3", "Kimi Code: a built-in it does not ask about (its reads: Read, Glob, Grep, "
     "TodoList; anything it runs unasked) and every call of its sub-agent fire no tool hook: "
     "they are only observed (adapters/acp.py:1677 `_observed`); `permitted` runs only on a "
     "permission request (adapters/acp.py:2244) (" + _HK + ")."),
    ("H4", "OpenAI Agents: a handoff (`transfer_to_...`) is listed as the agent's tool "
     "(adapters/openai_agents.py:442) but goes to the SDK as a handoff "
     "(adapters/openai_agents.py:686), so no tool hook sees it; the agent handed to is governed "
     "(" + _HK + ")."),
    ("H5", "A team's own middleware placed inside the harness's (`ReAct(middleware=)` always: "
     "react.py:861 `stacked`; `[*middleware(), team]` on a graph) never sees a call of the "
     "run's toolbox: `HarnessTools` runs it through the bridge without calling on "
     "(middleware.py:1928); on ReAct that is every team tool as well as the helpers (rule C) "
     "(" + _HK + ")."),
)  # fmt: skip
#: The items the first commit could not verify, and how each is now.
UNVERIFIED: Final = (
    ("feature_used off", "every feature on every arm, scripted without it: "
     "tests/unit/test_native_detector.py (the LARGE detector also counts an ordinary "
     "read_file/Read: the case's own query check scores it)"),
    ("the output file on scripted coding arms", "not checked by design: on a variant that "
     "codes, only code makes the file (no save_as), and the scripted model's shell is a fake "
     "that runs no command (benchmark/cost/variants.py give_code), so `run_case` passes "
     "`files=None if coding and scripted` (benchmark/cost/complex.py); the CLIs' file is the "
     "ends check"),
    ("accept.py on scripted output", "a private copy pointed at a scratch folder (the launch "
     "tools untouched): native,hitl,layers ACCEPT on react (10 rows) and react-deep (13); "
     "hitl_end REJECT on both, by design (its hitl-cancel turn ends CANCELLED)"),
)  # fmt: skip


def render() -> str:
    inv = inventory()
    arms = ARMS["harness"]
    lines = [
        "# Native features per adapter: the inventory",
        "",
        "Generated by `python -m benchmark.cost.native_surface` from the installed packages "
        "(`benchmark/cost/native_surface.py`); `tests/unit/test_bench_native.py` fails when "
        "this page or the surface changes. The cases are `benchmark/cost/native.py` "
        "(`--cases native,hitl,hitl_end,layers` of the `complex` suite, memory off); a case "
        "names the tool calls that say its feature was used (`feature_used`, apart from the "
        "score). Matrix references are feature ids of `tests/matrix/features.py`: the cells "
        "`<id>-<adapter>-way1-<mode>-all` (the matrix calls `langgraph` the arm `graph`, "
        "`middleware` the arm `langgraph`, `openai_agents` the arm `openai`).",
        "",
        "## The harness's own agents: ReAct main, automatic and deep",
        "",
        "| area | item | main | automatic | deep |",
        "|---|---|---|---|---|",
        *(f"| {a} | {i} | {m} | {au} | {d} |" for a, i, m, au, d in OWN_AGENTS),
        "",
        "## Each arm's own features",
        "",
        "| feature | " + " | ".join(arms) + " |",
        "|---|" + "---|" * len(arms),
    ]
    for name, cells in SUMMARY:
        lines.append(f"| {name} | " + " | ".join(cells.get(a, "") for a in arms) + " |")
    lines += [
        "",
        "Human in the loop, every arm: `hitl-approve`, `hitl-reject`, `hitl-edit`, `hitl-ask`, "
        "`hitl-restart` (the harness's approval and question), `hitl-cancel` (`hitl_end`). The "
        "framework's own approval: `hitl-native-approve`, `-reject`, `-edit` (LangChain's and "
        "Deep Agents' middleware), `-restart` (on the run's checkpointer) on langgraph, graph, "
        "deepagents and "
        "openai (`needs_approval`); `hitl-cli-approve` (Claude's and Kimi's shell write); "
        "`native-plan-mode` (Claude's plan approval); `hitl-guardrail` (openai, `hitl_end`). "
        "Harness layers, every arm: `layers-policy`, `layers-large`, `layers-output`, "
        "`layers-durable`.",
        "",
        "## Counts",
        "",
        "| family | arms | items | " + " | ".join(BUCKETS) + " |",
        "|---|---|---|" + "---|" * len(BUCKETS),
    ]
    for family, rows in inv.items():
        counts = [sum(r.bucket == b for _, r in rows) for b in BUCKETS]
        lines.append(
            f"| {family} | {', '.join(ARMS[family])} | {len(rows)} | "
            + " | ".join(map(str, counts))
            + " |"
        )
    lines += [
        "",
        "## Counts before (bb625948) and now",
        "",
        "| family | " + " | ".join(BUCKETS) + " |",
        "|---|" + "---|" * len(BUCKETS),
    ]
    for family, rows in inv.items():
        was = BEFORE[family]
        now = [sum(r.bucket == b for _, r in rows) for b in BUCKETS]
        lines.append(
            f"| {family} | "
            + " | ".join(f"{was.get(b, 0)} -> {n}" for b, n in zip(BUCKETS, now, strict=True))
            + " |"
        )
    lines += ["", "## Findings: where the harness blocks or alters a native feature", ""]
    lines += [f"- **{k}** {v}" for k, v in FINDINGS]
    lines += [
        "",
        "## Replaced by the harness's own, and duplicates",
        "",
        "Every arm's offered tools (a case declaring its own ask_user) are scanned for a "
        "framework tool beside the harness helper doing its job: the duplicates found are "
        "exactly D1 and D2 (tests/unit/test_native_offered.py).",
        "",
        "| pair | per adapter | duplicate |",
        "|---|---|---|",
    ]
    lines += [f"| {pair} | {how} | {dup} |" for pair, how, dup in REPLACED]
    lines += [
        "",
        "## Rules A, B and C per arm",
        "",
        "A: the harness's core layers always apply; B: its helpers only where the "
        "framework has no tool of its own for the job; C: every other framework feature "
        "unchanged.",
        "",
        "B on every arm: tests/unit/test_native_offered.py.",
        "",
        "| arm | A | B | C |",
        "|---|---|---|---|",
    ]
    lines += [f"| {arm} | {a} | {b} | {c} |" for arm, a, b, c in ABC]
    lines += [
        "",
        "## Hooks",
        "",
        "The harness's hooks: `on_run_start`/`on_run_end` fire once per attempt on every arm "
        "and `on_output` for what leaves for the user ("
        + _HK
        + "; failures reaching `on_error`: tests/integration/test_hooks.py). Per kind of tool, "
        "whether `before_tool` and `after_tool` fire, once each and in order; and a team's own "
        "hooks of its framework.",
        "",
        "What the hooks may do: deny, rewrite, ask (journaled) and change the outcome on every "
        "adapter: tests/integration/test_hooks.py (react, create_agent, middleware, graph, "
        "deepagents, openai, the scripted Claude Code; its Kimi row needs the real CLI, the free "
        "one: tests/integration/test_acp.py, a rejected call and an edited one); in order: "
        "test_hooks.py; a failure reaching `on_error`: test_hooks.py (a model call, a run); "
        "`on_output` masking: tests/integration/test_outbound_redaction.py. Not covered: the "
        "payload of every kind of tool (only the name is checked per kind here), `on_error` per "
        "arm, the automatic variant's long-task tools, MCP tools on langgraph, graph, "
        "deepagents and openai, and Kimi Code's own hooks.",
        "",
        "| arm | team tool | MCP tool | harness helper | harness reader | framework's own "
        "| inside a sub-agent | the framework's own hooks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in HOOKS]
    lines += [""]
    lines += [f"- **{k}** {v}" for k, v in HOOK_FINDINGS]
    lines += ["", "## Items the first commit could not verify", ""]
    lines += [f"- {k}: {v}" for k, v in UNVERIFIED]
    lines += _layers_page()
    lines += ["", "## NOT COVERED: the frameworks' own surface", ""]
    lines += [f"- {family} `{item}`: {ref}" for family, item, ref in gaps()]
    for family, rows in inv.items():
        lines += ["", f"## {family}", "", "| item | bucket | reference |", "|---|---|---|"]
        for item, rule in rows:
            lines.append(f"| `{item}` | {rule.bucket} | {rule.ref} |")
    return "\n".join(lines) + "\n"


def _layers_page() -> list[str]:
    rows = layers()
    lines = ["", "## Harness layers per arm", "",
             "Each item of the runs lifecycle, governance and the harness's tools, per arm: `c` a "
             "case, `m` matrix cells (of that arm's adapter), `t` a test, `d` not reachable by "
             "design, `r` replaced by the framework's own (rule B), `-` memory off, `GAP` NOT "
             "COVERED.", "",
             "| layer | item | " + " | ".join(_ALL) + " | reference |",
             "|---|---|" + "---|" * len(_ALL) + "---|"]  # fmt: skip
    mark = {
        "case": "c",
        "matrix": "m",
        "test": "t",
        "design": "d",
        "replaced": "r",
        "memory": "-",
        "gap": "GAP",
    }
    for item in LAYERS:
        per = {arm: b for it, arm, b, _ in rows if it is item}
        lines.append(
            f"| {item.layer} | {item.item} | "
            + " | ".join(mark[per[a]] for a in _ALL)
            + f" | {item.ref or item.why} |"
        )
    for layer in ("runs", "governance", "tools"):
        lines += ["", f"NOT COVERED ({layer}):", ""]
        missing = [(it, arm, ref) for it, arm, b, ref in rows if it.layer == layer and b == "gap"]
        lines += [f"- {it.item} on {arm}: {ref}" for it, arm, ref in missing] or ["- none"]
    return lines


def gaps() -> Iterable[tuple[str, str, str]]:
    for family, rows in inventory().items():
        for item, rule in rows:
            if rule.bucket == "gap":
                yield family, item, rule.ref


if __name__ == "__main__":
    import sys

    sys.stdout.write(render())
