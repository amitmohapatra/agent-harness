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

BUCKETS: Final = ("case", "matrix", "test", "design", "memory", "type", "gap")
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

RULES: Final[dict[str, tuple[Rule, ...]]] = {
    "claude": (
        _r("tool:TodoWrite|tool:Task(Create|Get|List|Update)", "case", "native-plan"),
        _r("tool:(Agent|Task|SubagentHandback)", "case", "native-subagent"),
        _r("tool:(Write|Read|Edit|MultiEdit)", "case", "native-files"),
        _r("tool:Bash", "case", "native-shell, hitl-cli-approve"),
        _r("tool:(EnterPlanMode|ExitPlanMode)|mode:plan", "case", "native-plan-mode"),
        _r(
            "tool:AskUserQuestion",
            "design",
            "offered only in a run a person reads (a chat front end: "
            "Runtime.attended); disallowed otherwise (adapters/claude.py:1902); the harness's "
            "ask_user stands in (hitl-ask); matrix F36a covers the front end's run",
        ),
        _r(
            "tool:(CronCreate|CronDelete|CronList|ScheduleWakeup|RemoteTrigger)",
            "design",
            "disallowed: dies with the query (adapters/claude.py:320); the harness's schedule "
            "tools "
            "instead (matrix F95)",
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
            "administrator gives it a risk (adapters/claude.py CLAUDE_NETWORK); no catalog risk "
            "with "
            "memory off here, so each call waits for a person: not cased (an external host)",
        ),
        _r(
            "tool:Skill|option:(skills|plugins)",
            "test",
            "the skills suite (benchmark/cost/skills.py) and tests/unit/test_bench_skills.py",
        ),
        _r("tool:ToolSearch", "test", _CONTRACT_CLAUDE + " (on by default, recorded)"),
        _r(
            "tool:(Glob|Grep|LSP|NotebookEdit|PowerShell|REPL|Monitor|Workflow|TaskStop)",
            "gap",
            "a built-in of Claude Code's no case calls: governed by BUILTIN_SIDE_EFFECTS, not run",
        ),
        _r(
            "tool:.*",
            "gap",
            "a built-in of Claude Code's no case calls (a card, a connector, a "
            "worktree, a notification, an MCP resource, a structured output)",
        ),
        _r(
            "option:(env|hooks|system_prompt|can_use_tool|settings|sandbox|verbatim_prompts|"
            "mcp_servers|disallowed_tools|session_store|resume|max_buffer_size|"
            "permission_prompt_tool_name|cwd|setting_sources|model|max_turns)",
            "test",
            _CONTRACT_CLAUDE,
        ),
        _r("option:(permission_mode)", "case", "native-plan-mode (plan); hitl-* (default)"),
        _r("option:(cli_path)", "test", "tests/unit/test_bench_complex.py (the scripted CLI)"),
        _r("option:(agents)", "gap", "a team's own agent definitions: no case gives one"),
        _r("option:.*", "gap", "an option of Claude Code's no case or test here sets"),
        _r("mode:default", "case", "hitl-approve (the harness's can_use_tool answers)"),
        _r(
            "mode:.*",
            "gap",
            "a permission mode no case sets (acceptEdits, bypassPermissions, "
            "dontAsk, auto): the harness's governance hook still runs (PreToolUse)",
        ),
        _r(
            "hook:(PreToolUse|PostToolUse|PostToolUseFailure|UserPromptSubmit)",
            "test",
            _CONTRACT_CLAUDE + " (the harness's own hooks after the team's)",
        ),
        _r("hook:.*", "gap", "a hook event the harness registers none of and no test sets"),
        _r(
            "export:(query|ClaudeSDKClient|ClaudeAgentOptions|tool|create_sdk_mcp_server)",
            "test",
            _CONTRACT_CLAUDE,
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
        _r("export:AgentDefinition", "gap", "a team's own agent definitions: no case gives one"),
        _r("export:.*", "type", _TYPE),
    ),
    "kimi": (
        _r("tool:TodoList", "case", "native-plan"),
        _r("tool:(Agent|AgentSwarm)", "case", "native-subagent"),
        _r("tool:(Write|Read|Edit|ReadMediaFile)", "case", "native-files"),
        _r("tool:Bash", "case", "native-shell, hitl-cli-approve"),
        _r("tool:(EnterPlanMode|ExitPlanMode)", "case", "native-plan-mode"),
        _r(
            "tool:AskUserQuestion",
            "design",
            "asked over ACP forms as the run's question in a run a "
            "person reads; the harness's ask_user in hitl-ask; matrix F36a",
        ),
        _r(
            "tool:(CronCreate|CronList|CronDelete)",
            "design",
            "turned off: KIMI_DISABLE_CRON and "
            "[tools] disabled (adapters/acp.py, docs/frameworks/kimi.md); matrix F95 instead",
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
        _r("tool:.*", "gap", "a built-in of Kimi Code's no case calls (its goal mode)"),
        _r("option:(model|cwd|env|command|skills)", "test", _CONTRACT_KIMI),
        _r("option:.*", "gap", "an option of kimi() no case sets"),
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
            "gap",
            "an output or tool guardrail: no case trips one",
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
            "gap",
            "the SDK's SandboxAgent: not built by the arm and no case gives one",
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
            "gap",
            "an option no case sets",
        ),
        _r(
            "export:(Runner|run_demo_loop|set_default_openai_.*|enable_verbose_stdout_logging|"
            "MultiProvider|OpenAIProvider|OpenAIAgentRegistrationConfig)",
            "design",
            "process-wide set-up or a demo loop: no part of a run",
        ),
        _r(
            "export:(retry_policies|RetryPolicy|ModelRetry.*|RetryDecision)",
            "gap",
            "the SDK's own model retries: no case sets them (the harness's: matrix F21)",
        ),
        _r(
            "export:(StopAtTools|ToolsToFinalOutput.*|Prompt|DynamicPromptFunction|"
            "GenerateDynamicPromptData|nest_handoff_history|default_handoff_history_mapper)",
            "gap",
            "an option no case sets",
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
            "native-plan (graph: the team's; langgraph: the harness's own, held: finding N1)",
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
            "hitl-native-restart (an InMemorySaver dies with its process: finding N3)",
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
            "middleware:(ShellToolMiddleware|HostExecutionPolicy|DockerExecutionPolicy|"
            "CodexSandboxExecutionPolicy)",
            "gap",
            "LangChain's own shell middleware: no case gives "
            "it (the arm's shell is the harness's sandbox_exec, native-shell)",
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
            "gap",
            "a static breakpoint: no case sets one",
        ),
        _r("create_agent:(store)", "memory", "the store is memory's place with memory on"),
        _r(
            "create_agent:.*|middleware:(AutoModeMiddleware|FilesystemFileSearchMiddleware|"
            "LLMToolEmulator|ModelFallbackMiddleware|ModelRefusalMiddleware|ModelRouterMiddleware|"
            "PIIMiddleware|PIIDetectionError|PIIMatch|RedactionRule|ToolErrorMiddleware|"
            "TracePolicy|TriggerClause|configure_trace_policy|omit_payload)",
            "gap",
            "an option or middleware no case gives",
        ),
        _r(
            "middleware:(AgentMiddleware|after_agent|after_model|before_agent|before_model|"
            "dynamic_prompt|hook_config|wrap_model_call|wrap_tool_call)",
            "test",
            _CONTRACT_LG + " (a team's own middleware sees each request as alone)",
        ),
        _r(
            "langgraph:(TimeoutPolicy|CachePolicy|TracePolicy|omit_payload|Overwrite|All)",
            "gap",
            "a graph option no case sets",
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
            "gap",
            "Deep Agents' compaction on request: no case (a long conversation costs)",
        ),
        _r(
            "create_deep_agent:(backend|permissions)|export:(FilesystemMiddleware|"
            "FilesystemPermission|FsToolName)",
            "test",
            "tests/unit/test_bench_complex.py (the react variants' backends and permissions)",
        ),
        _r(
            "create_deep_agent:.*|export:(RubricMiddleware|HarnessProfile|HarnessProfileConfig|"
            "ProviderProfile|register_harness_profile|register_provider_profile)",
            "gap",
            "an option or profile no case sets",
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
        _r("option:.*", "gap", "an option of ReAct no case sets"),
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
            "gap",
            "the agent's own tools as the harness lists them: no case reads the list",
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
    Layer("runs", "cancel while a tool runs (mid-tool)", "gap", "F05 cancels a run, not one "
          "proven inside a tool call", arms=()),
    Layer("runs", "pause and resume (an approval, a question)", "case",
          "hitl-approve, hitl-ask; matrix F36, F04"),
    Layer("runs", "interrupt and continue in the same conversation", "test",
          "tests/integration/test_conversation.py::test_a_message_to_a_busy_conversation "
          "(every mode on every adapter)"),
    Layer("runs", "steer (a message taken at the run's next step)", "test",
          "tests/integration/test_conversation.py::test_a_message_to_a_busy_conversation",
          per=(("graph", "design", "a graph without the harness's middleware has no step the "
                "harness sees: the message waits its turn (adapters/langgraph.py:326-330)"),
               ("kimi", "design", "ACP takes no message inside a turn: it waits its turn "
                "(adapters/acp.py:1080-1084)"))),
    Layer("runs", "queue (a message to a busy conversation, its turn after)", "test",
          "tests/integration/test_conversation.py::test_a_message_to_a_busy_conversation"),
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
    Layer("runs", "per thread apart (one conversation's history not another's)", "gap", "",
          arms=(), why="no case or cell here runs two threads of one user side by side"),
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
          "tests/integration/test_react_spending.py, test_hot_paths.py (a graph), "
          "test_openai_agents.py, test_claude_background_session.py, test_acp.py",
          arms=("react", "react-deep", "graph", "openai", "claude", "kimi")),
    Layer("governance", "budget: cost (max_cost)", "test",
          "tests/integration/test_react_spending.py", arms=("react", "react-deep")),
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
          per=(("deepagents", "gap", "finding N4: its state tools are not governed"),
               ("langgraph", "gap", "finding N4: write_todos (the harness's Planning) is a "
                "state tool, not governed"),
               ("graph", "gap", "the team's write_todos on a graph without the harness's "
                "middleware: not shown governed"),
               ("openai", "design", "no tool of its own on chat completions: its hosted tools "
                "are the Responses API's"))),
    # the harness's tools, each on each arm
    Layer("tools", "schedule_task, list_schedules, update_schedule, cancel_schedule", "matrix",
          "F95"),
    Layer("tools", "list_runs", "matrix", "F96"),
    Layer("tools", "ask_user", "case", "hitl-ask; matrix F36u"),
    Layer("tools", "read_file (a large result)", "matrix", "F26"),
    Layer("tools", "query_result", "case", "layers-large; matrix F26q"),
    Layer("tools", "sandbox_exec, sandbox_read, sandbox_write", "matrix", "F97", elsewhere="design",
          why=_TOOLS_WHY),
    Layer("tools", "tool_search (a window holding a tool back)", "matrix", "F65f"),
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
        "graph": "native-plan (team's TodoListMiddleware): proof used",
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
        "claude": "native-files (Write/Read): proof used",
        "kimi": "native-files (Write/Read): proof used"}),
    ("shell", {
        "react": "native-shell (execute)", "react-deep": "native-shell (execute)",
        "langgraph": "native-shell (ours: sandbox_exec)", "graph": "native-shell (ours)",
        "deepagents": "native-shell (execute)", "openai": "native-shell (ours: sandbox_exec)",
        "claude": "native-shell (Bash)", "kimi": "native-shell (Bash)"}),
    ("plan mode", {
        **dict.fromkeys(("react", "react-deep", "langgraph", "graph", "deepagents", "openai"),
                        "not offered"),
        "claude": "native-plan-mode: proof used", "kimi": "native-plan-mode: proof used"}),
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
     "OpenAI's pending approval (its `RunState`) survives."),
    ("N4", "Deep Agents' state tools (`write_todos`, `ls`, `read_file`, `write_file`, "
     "`edit_file`, `delete`, `glob`, `grep`; middleware.py:248) on a state backend change only "
     "the graph's state: neither governed nor passed to the hooks (middleware.py:675), traced "
     "as scratch, so they are absent from a row's calls (the detector reads the requests)."),
    ("N5", "Claude Code: `AskUserQuestion` disallowed in an unattended run "
     "(adapters/claude.py:1902); Cron/ScheduleWakeup/RemoteTrigger (adapters/claude.py:320) and "
     "agent teams (adapters/claude.py:339) always disallowed; `WebFetch`/`WebSearch` and Kimi's "
     "`FetchURL`/`WebSearch` wait for a person until the catalog gives them a risk."),
    ("N6", "Claude Code and Kimi Code: a write in the working folder and the host shell run "
     "unasked (announced), so their own permission request reaches a person only for a write "
     "outside the folder (hitl-cli-approve): the harness answers it, it does not pass it "
     "through (scripted CLIs only)."),
    ("N7", "Kimi Code: a turn cancelled while it waits is not resumed: the next turn is a new "
     "ACP session told the run was cancelled (scripted ACP agent)."),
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
        "Deep Agents' middleware), `-restart` (`hitl_end`) on langgraph, graph, deepagents and "
        "openai (`needs_approval`); `hitl-cli-approve` (Claude's and Kimi's shell write); "
        "`native-plan-mode` (their plan approval); `hitl-guardrail` (openai, `hitl_end`). "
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
    lines += ["", "## Findings: where the harness blocks or alters a native feature", ""]
    lines += [f"- **{k}** {v}" for k, v in FINDINGS]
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
             "design, `-` memory off, `GAP` NOT COVERED.", "",
             "| layer | item | " + " | ".join(_ALL) + " | reference |",
             "|---|---|" + "---|" * len(_ALL) + "---|"]  # fmt: skip
    mark = {"case": "c", "matrix": "m", "test": "t", "design": "d", "memory": "-", "gap": "GAP"}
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
