"""The harness as LangChain middleware: what a ``create_agent`` graph (Deep Agents' too) gets
from the harness, added where LangChain and Deep Agents have no native piece. ``ReAct(...)``
is a ``create_agent`` graph built with all of them, beside the native middleware it turns on;
any ``create_agent`` or Deep Agents graph may take any of them:

    graph = create_agent(model, tools=[refund], middleware=[ModelHooks()],
                         checkpointer=RunCheckpointer())
    agent = h.wrap(graph, id="support")

(A graph built with ``middleware()`` — :class:`HarnessTools` among it — and no checkpointer is
run with a :class:`RunCheckpointer` without being given one: ``adapters.langgraph.checkpointing``.)

* :class:`HarnessTools` — the run's harness tools offered per model call (every one but those
  of a part the run is without and one held back at its stall), sorted by name so the cached prompt
  holds; every call goes through the bridge (``tools.bridge``: governance, journal, record),
  numbered in the model's order, and a call that does more than read waits for the earlier
  ones of the same model step (the model's order); a call repeating an earlier one of its step
  (the same tool, the same arguments) runs once (``bridge.same``) — ``ReAct``'s ``tools=``;
* :class:`ModelHooks` — around every model call: the run's ``on_error`` hooks for a call that
  failed, a ``chat`` span with the usage (redacted, as every span), the most the
  call may take (``timeout``, and what is left of the run's time), the gateway's stored prompt
  pinned for the run (``prompt``: journaled, sent as headers, on the span), and the model
  client's errors as a :class:`~trellis.contracts.ModelError` saying whether it may pass;
* :func:`step_limit` — ``max_steps`` model calls: LangChain's own ``ModelCallLimitMiddleware``
  (:class:`AnswerAtLimit`), then one more that answers, offered no tool;
* :class:`StallGuard` — the same call with the same arguments in ``max_repeats`` consecutive
  steps, or :data:`ERROR_STREAK` steps in which every call failed and a failure repeated, stop
  the run (a repeat within one step runs once: :class:`HarnessTools`, :func:`governed_call`);
* :class:`ReadTools` — ``read_file`` offered once there is something to read back: a large
  result kept, a file in the graph's state, or a result LangChain's ``ClearToolUsesEdit``
  cleared (paged from the graph's state by its call's id, which keeps it whole);
* :class:`RunCheckpointer` — a LangGraph checkpointer that keeps only the latest checkpoint,
  in the run's journal (``thread_id`` is the run): a resume — in any worker, after a pause or
  a crash — continues where the graph stopped, without asking the model again;
* :class:`PromptCache` — Anthropic's prompt cache (LangChain's
  ``AnthropicPromptCachingMiddleware``) for an Anthropic chat model however it is given, a
  model name the harness routes too, and the answer that ends a replayed history marked with it;
* :func:`narrowing` — not given by anyone: the harness runs a ``create_agent`` graph built
  without :class:`HarnessTools` as a copy whose model calls are offered only the tools the run
  offers (not the parts it is without, a tool held back at its stall, nor a ``sandbox_exec``
  bound beside the framework's own shell), as :class:`ModelHooks` does.

The harness's middleware run inside a harness run (``trellis.current()``); outside one they
step aside (:class:`RunCheckpointer` keeps the checkpoint in memory). They are asynchronous: a
graph is run with ``ainvoke``/``astream``.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import copy
import functools
import itertools
import json
import logging
import operator
import posixpath
import re
import sys
import time
import types
import weakref
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Final, NoReturn, NotRequired, TypeGuard, cast, get_args

from bifrost_sdk import RETRYABLE
from langchain.agents.factory import _chain_async_model_call_handlers
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain.agents.middleware.context_editing import ContextEdit, TokenCounter
from langchain.agents.middleware.types import (
    ModelCallResult,
    PrivateStateAttr,
    hook_config,
)
from langchain_core.exceptions import ModelRefusalError
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.serde.types import _DeltaSnapshot
from langgraph.prebuilt.tool_node import ToolCallRequest, ToolNode
from langgraph.types import Command

from trellis.contracts import (
    ConfigurationError,
    HarnessError,
    ModelError,
    ToolCall,
    ToolError,
    ToolOutcome,
    ToolSpec,
    ToolStatus,
    is_pause_signal,
)
from trellis.harness import (
    accounting,  # every model call accounted, and a reply cut at the output limit noted,
    budget,
    compat,
    figures,
    schedules,
    snapshots,
    task_tools,
)
from trellis.harness.adapters.base import DEFAULT_CODE, FIT_SHARE, helper
from trellis.harness.adapters.langgraph import (
    ASKED,
    CONTEXT_MESSAGE_ID,
    TASK_TOOL,
    TOOL_NODE,
    carried_plain,
    files_backend,
    notified,
    screened,
)
from trellis.harness.bounded import LRU, SAID_ONCE, Attached, LRUSet
from trellis.harness.bridges import resumed
from trellis.harness.bridges.helpers import Kind, inside
from trellis.harness.budget import causes, refused_size
from trellis.harness.clients.memory import TOOL_SEARCH
from trellis.harness.conversation import question_id
from trellis.harness.gateways import Capability, route_now, routed
from trellis.harness.history import MARKED_HEADS, marked
from trellis.harness.hooks import running
from trellis.harness.host import shell_middleware
from trellis.harness.journal import call_key, content_key
from trellis.harness.outbound import TargetRefused
from trellis.harness.prompts import ResolvedPrompt, Stored, message_text
from trellis.harness.removed import removed
from trellis.harness.runtime import DEFERRED, ModelTimeout, Runtime, current
from trellis.harness.sandbox import gives_exec, left_out
from trellis.harness.schedules import schedule_tools
from trellis.harness.skills import FOR_COMMANDS, SKILLS_ROOT, apart, relevance, serves_skills
from trellis.harness.telemetry import failed, gateway_headers, model_span, tool_span, usage
from trellis.harness.telemetry import output as span_output
from trellis.harness.tools import ask, bridge, export, query, results, stored
from trellis.harness.tools.base import (
    CUT_SHORT,
    FAILED,
    FRESHNESS,
    STATIC,
    UNDECLARED,
    SideEffects,
    Sourced,
    Tool,
    arguments_of,
    backoff,
    citations,
    cut_short,
    data_of,
    failed_output,
    not_run,
)
from trellis.harness.tools.bridge import MAX_REPEATS
from trellis.harness.tools.convert import langchain as converted
from trellis.harness.tools.convert import text_of
from trellis.harness.tools.mcp import side_effects_of as annotated
from trellis.harness.tools.results import READ_FILE

log = logging.getLogger("trellis.run")

#: Model calls one run may make (:func:`step_limit`: LangChain's ``ModelCallLimitMiddleware``).
MAX_STEPS: Final = 12
#: Consecutive steps in which every call failed (no such tool, arguments that do not fit, an
#: error or a timeout), one failure among them met again, that stop the run.
ERROR_STREAK: Final = 3
#: What a model whose every call failed in a row is told, for its one answer without tools.
FAILING: Final = (
    "Every tool call failed in the last {steps} steps. Do not call tools: answer now with what "
    "you have, and say what failed."
)
#: The free variable of ``create_agent``'s model node holding its composed ``awrap_model_call``
#: handler (:func:`narrowing`).
HANDLER: Final = "awrap_model_call_handler"


# --------------------------------------------------------------------------- tools
class _HarnessToolsState(AgentState[Any]):
    # the key is ``adapters.langgraph.HARNESS_TOOLS``: the harness reads it on the graph
    trellis_harness_tools: NotRequired[Annotated[bool, PrivateStateAttr]]


@dataclass(eq=False)
class _Step:
    """One model step's calls as they run: which step (its place in the conversation), the
    number of its first call, its harness calls that do more than read in the model's order
    (a repeat left out: it does not run), the ones that finished (in this attempt, or in an
    earlier one: a resume runs only the calls that had not), the exception one of them stopped
    on (a pause: the later ones wait for the resume), and the calls repeating an earlier one of
    the step (``bridge.firsts``)."""

    key: str
    first: int
    writes: list[str]
    finished: set[str]
    stopped: BaseException | None = None
    turn: asyncio.Condition = field(default_factory=asyncio.Condition)
    repeats: dict[str, str] = field(default_factory=dict)


#: The tool sets whose LangChain tools a :class:`HarnessTools` keeps converted, at most.
TOOLSETS: Final = 64
#: The tools that only change the graph's own state (no effect outside the run, kept by its
#: checkpoint): a ``GovernTools`` lets them through. Deep Agents' file tools are among them
#: on its default ``StateBackend``; on a backend that writes to a real disk, its file tools are
#: governed as any other (give them their risk in the catalog).
STATE_TOOLS: Final = frozenset(
    {
        "write_todos",
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "delete",
        "glob",
        "grep",
    }
)
#: The state tools that write a file, and what their result then says of it: the run's own
#: scratch copy, which reaches the user only as the answer names it (``sandbox.delivered``).
SCRATCH_WRITES: Final = frozenset({"write_file", "edit_file"})
#: The runs whose model was told :data:`SCRATCH_NOTE` (once a run, however many it writes).
_SCRATCH_SAID: LRUSet[str] = LRUSet(maxsize=SAID_ONCE)
SCRATCH_NOTE: Final = (
    "This file is in this run's own scratch space: the user is given a copy only if your answer "
    "names it."
)
#: What :data:`SCRATCH_NOTE` goes on to say, by what else the run has to give the user a file
#: (:func:`_scratch_to_user`): ``query_result``'s ``save_as`` over a result it keeps; code of
#: its own; or nothing — said, so the model tells the user why (told nothing of it, a Deep
#: Agents model answered "I can't produce a native Excel file" with no reason).
SCRATCH_TO_USER: Final = {
    "save": " It is text; query_result's save_as saves a workbook too.",
    "code": " Your commands cannot open it: a file they make for the user goes in outputs/.",
    "none": " It is text: no tool of this run makes another kind of file, so say it if asked.",
}
#: The metadata key marking a file tool whose backend is outside the graph's state (a disk, a
#: store, a sandbox: ``ReAct(backend=)``): governed as any other tool, its risk as declared.
OUTSIDE_STATE: Final = "trellis_outside_state"
#: Deep Agents' file tools that read, and those that change files: on a backend outside the
#: graph's state they are governed as any tool, with these risks (:func:`outside_state`).
FILE_READS: Final = frozenset({"ls", "read_file", "glob", "grep"})
FILE_WRITES: Final = frozenset({"write_file", "edit_file", "delete"})
FILE_TOOLS: Final = FILE_READS | FILE_WRITES
#: The metadata key holding the backend of a Deep Agents file tool that keeps some paths in
#: the graph's state and others outside it (a ``CompositeBackend``: a state route beside a
#: disk, a store or a sandbox — the run's skills beside a sandbox): each call is the graph's
#: scratch or a governed call of the run by where its path lands (:func:`in_state`).
ROUTED: Final = "trellis_routed_backend"


#: Deep Agents' shell tool, a command in its backend's sandbox: a write, as the harness's own
#: sandbox tool is (``sandbox().tools()``).
EXECUTE: Final = "execute"
#: Deep Agents' tool that compacts the conversation on request (its
#: ``SummarizationToolMiddleware``): the graph's own state — a summary in the history's place,
#: the history kept in its backend as its automatic summarization keeps it —, so a read.
COMPACT: Final = "compact_conversation"
#: Where the code of a tool the framework made lives: Deep Agents', LangChain's agent middleware's.
FRAMEWORK_CODE: Final = ("deepagents.", "langchain.agents.middleware.")
#: Where the code of a tool the harness made for a graph lives: its background-task tools.
HARNESS_CODE: Final = ("trellis.harness.bridges.background_tasks",)


def framework_made(tool: Any) -> bool:
    """Whether the framework made ``tool`` (its code is the framework's): only then is it one
    of the built-ins the harness knows by name — the graph's state tools, Deep Agents' file
    tools and ``execute``. A tool of the agent's own with a built-in's name says what it does
    itself, as any other does."""
    return _code_of(tool).startswith(FRAMEWORK_CODE)


def confined(tool: Any) -> bool:
    """Whether a write of the graph's own ``tool`` keeps to what the run owns, so it is
    announced rather than asked (``Tool.confined``): a framework's own tool, under its own
    permission flow, or one the harness made for the graph (:data:`HARNESS_CODE`: a
    sub-agent's task, whose own calls are governed in its run) — never a tool of the agent's,
    and never a Deep Agents file tool that changes real files (:data:`FILE_WRITES` on a disk, a
    store or a sandbox: :data:`OUTSIDE_STATE`): a write is a write, and asks as any does. One
    that only changes the graph's state is its scratch, not governed at all (:func:`scratch`).
    One on the run's own sandbox (:func:`in_sandbox`) changes only what the run owns: its
    scratch work, governed and recorded, announced rather than asked — as the sandbox's
    commands are."""
    marked = (tool.metadata or {}).get(OUTSIDE_STATE)
    if getattr(tool, "name", None) in FILE_WRITES and marked and not in_sandbox(tool):
        return False
    return framework_made(tool) or _code_of(tool).startswith(HARNESS_CODE)


def in_sandbox(tool: Any) -> bool:
    """Whether Deep Agents' file ``tool`` works in the run's own sandbox: its backend is the
    sandbox's (``sandbox.backend.SandboxBackend``, marked ``trellis_sandbox``; read with no
    import of it) — all its paths there, or each routed there, to the graph's state or to the
    run's skills (read-only): the harness's working folder beside the state
    (``CodeBackend.routed``)."""
    return _sandboxed(files_backend(tool))


def _sandboxed(backend: Any) -> bool:
    routes = getattr(backend, "routes", None)  # a ``CompositeBackend``'s, read with no import
    if not isinstance(routes, dict):
        return bool(getattr(backend, "trellis_sandbox", False))
    parts = [backend.default, *routes.values()]
    kept = all(_sandboxed(b) or _state(b) or serves_skills(b) for b in parts)
    return kept and any(_sandboxed(b) for b in parts)


def _code_of(tool: Any) -> str:
    code = getattr(tool, "coroutine", None) or getattr(tool, "func", None)
    return getattr(code, "__module__", None) or ""


def outside_state(name: str) -> dict[str, Any]:
    """The marks of a Deep Agents file tool ``name`` on a backend outside the graph's state:
    governed (:data:`OUTSIDE_STATE`), a read or a write."""
    return {OUTSIDE_STATE: True, "side_effects": "read" if name in FILE_READS else "write"}


def _state(backend: Any) -> bool:
    """Whether ``backend`` keeps its files in the graph's state: a ``StateBackend`` — not the
    run's skills (``skills.serves_skills``), which it reads as one, from their store: reading
    a skill is a call of the run."""
    from deepagents.backends import StateBackend  # noqa: PLC0415 - an extra

    return isinstance(backend, StateBackend) and not serves_skills(backend)


def _all_state(backend: Any) -> bool:
    """Whether every file of ``backend`` is kept in the graph's state (:func:`_state`), or a
    composite of nothing else."""
    from deepagents.backends import CompositeBackend  # noqa: PLC0415 - an extra

    if isinstance(backend, CompositeBackend):
        return all(_all_state(b) for b in (backend.default, *backend.routes.values()))
    return _state(backend)


def in_state(backend: Any, args: Mapping[str, Any]) -> bool:
    """Whether a Deep Agents file call with ``args`` only touches the graph's state on
    ``backend``: its path (``file_path``, else ``path``, else the root, as the tools default)
    is routed to a state backend as Deep Agents routes it, and no route outside the state lies
    under it — a listing or a search from a folder reads the routes below it too. A path
    Deep Agents would refuse, or anything that cannot be decided, is not: the call is then
    governed (it fails closed)."""
    from deepagents.backends import CompositeBackend  # noqa: PLC0415 - an extra
    from deepagents.backends.composite import _route_for_path  # noqa: PLC0415
    from deepagents.backends.utils import validate_path  # noqa: PLC0415

    given = args.get("file_path") or args.get("path") or "/"
    try:
        path = validate_path(given)
    except (ValueError, TypeError, AttributeError):
        return False
    if not isinstance(backend, CompositeBackend):
        return _all_state(backend)
    under = path if path.endswith("/") else f"{path}/"
    below = [b for prefix, b in backend.sorted_routes if prefix.startswith(under)]
    if not all(_all_state(b) for b in below):
        return False
    routed, routed_path, _ = _route_for_path(
        default=backend.default, sorted_routes=backend.sorted_routes, path=path
    )
    return in_state(routed, {"path": routed_path})


def _file_marks(tool: Any, name: str) -> dict[str, Any]:
    """What a Deep Agents file tool ``name`` is marked with, by where its backend keeps files
    (:func:`files_backend`): nothing when all of them are the graph's state (its calls only
    change the state, which the checkpoint keeps); :func:`outside_state` when none is, or when
    the backend cannot be read (governed: it fails closed); and with the backend to decide
    each call by (:data:`ROUTED`) when some are."""
    backend = files_backend(tool)
    if backend is not None and _all_state(backend):
        return {}
    routed = backend is not None and _routes_some_to_state(backend)
    return {**outside_state(name), **({ROUTED: backend} if routed else {})}


def _routes_some_to_state(backend: Any) -> bool:
    from deepagents.backends import CompositeBackend  # noqa: PLC0415 - an extra

    if isinstance(backend, CompositeBackend):
        return any(_routes_some_to_state(b) for b in (backend.default, *backend.routes.values()))
    return _state(backend)


def scratch(tool: Any, call: Mapping[str, Any]) -> bool:
    """Whether ``call`` of a state tool (:data:`STATE_TOOLS`, the framework's) only changes
    the graph's own state: its tool is not marked :data:`OUTSIDE_STATE`, or — a backend that
    routes some paths to the state (:data:`ROUTED`) — this call's path is one of them."""
    marks = tool.metadata or {}
    if not marks.get(OUTSIDE_STATE):
        return True
    backend = marks.get(ROUTED)
    return backend is not None and in_state(backend, call.get("args") or {})


def declare_files(graph: Any) -> None:
    """Deep Agents' file tools of ``graph`` and of its ``task`` sub-agents' graphs, marked
    :func:`outside_state` wherever their backend keeps files outside the graph's state (a
    disk, a store, a sandbox — alone, or a route of a composite beside a state route:
    :func:`_file_marks`), so those calls are governed as any tool's — as ``ReAct(backend=)``
    marks its own. A tool whose files are all the graph's state is left as it is: its calls
    only change the state, which the checkpoint keeps. Deep Agents'
    :data:`EXECUTE` and LangChain's shell (``ShellToolMiddleware``'s tool, whatever it is
    named) are declared writes — a framework's own shell, run as the framework runs it:
    announced and recorded, never asked (:func:`confined`), as Claude Code's ``Bash`` is —,
    and its async sub-agents' task tools what each does
    and what its result is (``task_tools``), its :data:`COMPACT` a read — a tool that says so
    itself keeps its word. Only the framework's own (:func:`framework_made`). A graph that
    bound the harness's reader beside its own file tools has its own ``read_file`` back
    (:func:`_own_reader_back`)."""
    from trellis.harness.adapters.langgraph import (  # noqa: PLC0415 - the adapter's, circular
        TASK_TOOL,
        bound_tools,
        files_middleware,
        subagent_graphs,
    )

    pending = [graph]
    seen: set[int] = set()  # a sub-agent that forks its parent's conversation runs its graphs too
    while pending:
        found = pending.pop()
        if id(found) in seen:
            continue
        seen.add(id(found))
        _own_reader_back(found, files_middleware)
        for tool in bound_tools(found):
            name = getattr(tool, "name", None)
            said = tool.metadata or {}
            if name == TASK_TOOL:
                pending.extend(subagent_graphs(tool))
            elif not framework_made(tool):
                continue
            elif name in FILE_TOOLS and not said.get(OUTSIDE_STATE):
                tool.metadata = {**said, **_file_marks(tool, name)}
            elif (name == EXECUTE or shell_middleware(tool)) and "side_effects" not in said:
                tool.metadata = {**said, "side_effects": "write"}
            elif (risk := task_tools.TOOLS.get(str(name))) and "side_effects" not in said:
                given = {} if data_of(said, strict=False) else task_tools.result_of(str(name))
                tool.metadata = {**said, **given, "side_effects": risk}
            elif name == COMPACT and "side_effects" not in said:
                tool.metadata = {**said, "side_effects": "read"}


def _own_reader_back(graph: Any, made_by: Callable[[Any], Any]) -> None:
    """``graph``'s own ``read_file`` back where the harness's reader took its name
    (``Harness.harness_tools``, for a graph built by hand, which has none of its own):
    ``create_agent`` puts a graph's tools after its middleware's and keeps the last tool of each
    name, so a Deep Agents graph built with ``h.harness_tools()`` read every file of its own — of
    its state, its sandbox, the run's skills — as not found, and its model was told the reader
    reads only a large result. Its tool node runs its own again, and its model node offers it
    (the tools ``create_agent`` binds every call, sub-agents' too): the graph reads as it does
    alone, a result the run keeps still read first, as ``ReAct``'s is (:func:`_kept_read`). A
    release whose tool node does not keep what it injects into each tool keeps the harness's.
    ``made_by``: the Deep Agents middleware that made a tool (``langgraph.files_middleware``)."""
    from langgraph.prebuilt.tool_node import _get_all_injected_args  # noqa: PLC0415

    ours = READERS[READ_FILE]
    for node in (getattr(graph, "nodes", None) or {}).values():
        bound = getattr(node, "bound", None)
        tools = getattr(bound, "tools_by_name", None)
        # what the node injects into each tool's call (Deep Agents' reader takes its runtime),
        # by name, worked out as it was built
        injected = getattr(bound, "_injected_args", None)
        if not (isinstance(tools, dict) and isinstance(injected, dict)):
            continue
        own = _own_reader(tools.values(), made_by) if tools.get(READ_FILE) is ours else None
        if own is None:
            continue
        tools[READ_FILE] = own
        injected[READ_FILE] = _get_all_injected_args(own)
        for offered in _model_tools(graph):
            offered[:] = [own if t is ours else t for t in offered]


def _own_reader(tools: Iterable[Any], made_by: Callable[[Any], Any]) -> BaseTool | None:
    """The ``read_file`` of the Deep Agents ``FilesystemMiddleware`` that made one of ``tools``
    (``made_by`` finds it: its file tools' code closes over it); ``None``: no tool of one, or
    one without a reader."""
    for tool in tools:
        made = made_by(tool)
        for own in getattr(made, "tools", None) or ():
            if getattr(own, "name", None) == READ_FILE:
                return own
    return None


#: The tools a ``create_agent`` graph's model node binds at every call, as its functions hold
#: them: the graph's tool node's, as it was built.
MODEL_TOOLS: Final = "default_tools"


def _model_tools(graph: Any) -> list[list[Any]]:
    """The lists of tools ``graph``'s model node (``create_agent``'s) binds at every call, as its
    functions close over them; none where it is not of that shape."""
    model = getattr((getattr(graph, "nodes", None) or {}).get("model"), "bound", None)
    found: dict[int, list[Any]] = {}
    for code in (getattr(model, "func", None), getattr(model, "afunc", None)):
        names = getattr(getattr(code, "__code__", None), "co_freevars", ())
        for name, cell in zip(names, getattr(code, "__closure__", None) or (), strict=False):
            held = cell.cell_contents if name == MODEL_TOOLS else None
            if isinstance(held, list):
                found[id(held)] = held
    return list(found.values())


#: The metadata key marking a tool of the graph's own machinery, not of the agent's tool set
#: (``ReAct``'s: Deep Agents' ``execute`` on a backend that runs nothing, its general-purpose
#: ``task`` helper, offered on a long task only): it is left out of the run's tool set.
MACHINERY: Final = "trellis_machinery"
#: Deep Agents' ``read_file`` in a graph no Deep Agents capability was asked for (``ReAct``
#: alone): a large result is kept by the run, as on any graph without file tools of its own
#: (:func:`_paged`), not saved by Deep Agents in the graph's state.
KEPT_BY_RUN: Final = "trellis_kept_by_run"


class GovernTools(AgentMiddleware):
    """The framework's own tools of a ``create_agent`` or Deep Agents graph run as the
    harness's are (:func:`~trellis.harness.react.middleware` and ``ReAct`` have it):
    :func:`governed_call`, where the call runs — every tool node of a harness run is governed
    (:func:`govern_tool_nodes`), after every wrapper of the graph's, so a wrapper's place
    among the middleware never changes what is decided. Here, the harness's rule for the
    call's error: nothing of the graph handles it, the model reads it."""

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        _under_way().owned = True  # the harness's rule for its error (:func:`govern_tool_nodes`)
        # decided where it runs, after every wrapper of the graph's — a per-call approval gate
        # after this one asks first, an edit there is the call decided: the tool node governs
        # it (``govern_tool_nodes``, installed by the adapter that wrapped the graph)
        return await handler(request)


#: Where LangChain's ``HumanInTheLoopMiddleware`` (Deep Agents' ``interrupt_on``) keeps a
#: reviewer's edit of a call, in the graph's state, by the call's id: it leaves the model's
#: call in the message and puts the edited one in its place as the call runs (its own
#: ``wrap_tool_call``). A gate after the harness's middleware — Deep Agents places its
#: ``interrupt_on`` after the middleware it is given — does that inside the harness's tool
#: wrappers, so they read the edit here first (:func:`gate_edited`).
GATE_EDITS: Final = "hitl_edited_tool_calls"


def gate_edited(request: ToolCallRequest) -> ToolCallRequest:
    """``request`` as a framework's own approval gate left its call: a reviewer's edit of its
    arguments (:data:`GATE_EDITS`) in the model's call's place — what the gate runs, so what
    governance decides, the hooks see and the harness runs, whatever order the gate and the
    harness's middleware are in. An edit naming another tool is the gate's to resolve, as is
    a call nobody edited: the request as it is."""
    call = request.tool_call
    state = request.state if isinstance(request.state, Mapping) else {}
    edited = (state.get(GATE_EDITS) or {}).get(call.get("id"))
    if not isinstance(edited, Mapping) or edited.get("name", call["name"]) != call["name"]:
        return request
    return request.override(tool_call={**call, "args": dict(edited.get("args") or {})})


#: The call a governed run of a framework's own tool is executing (:func:`governed_call`): the
#: layers under it (a tool node its tool hands it on to) let it through, governed once.
#: By the tool's name and the call's id: a call id is unique in one conversation only, and a
#: sub-agent's calls are another's.
_GOVERNING: ContextVar[tuple[str, str] | None] = ContextVar("trellis_governing", default=None)


def _scratch_said(
    runtime: Runtime, call: Mapping[str, Any], done: ToolMessage | Command[Any], state: Any = None
) -> ToolMessage | Command[Any]:
    """A state tool's result: the run's first scratch write that worked says
    :data:`SCRATCH_NOTE` and what gives the user a file (:func:`_scratch_to_user`) — once a
    run: its history keeps saying it. Each file it wrote is noted for the run's end, which gives
    one its answer names (``sandbox.left_out``)."""
    if call["name"] not in SCRATCH_WRITES:
        return done
    noted = _scratch_noted(done, SCRATCH_NOTE + _scratch_to_user(runtime, state))
    if noted is not done:
        # by its path from the state's root, as the state holds it (``reports/a.csv`` too)
        path = str(call["args"].get("file_path")).lstrip("/")
        left_out(runtime, [posixpath.normpath(f"/{path}")])
        if runtime.run_id in _SCRATCH_SAID:
            return done
        _SCRATCH_SAID.add(runtime.run_id)
    return noted


def _scratch_to_user(runtime: Runtime, state: Any) -> str:
    """What gives the run's user a file (:data:`SCRATCH_TO_USER`), from what the run has: code
    of its own (``tools.export.runs_code``), else ``query_result``'s ``save_as`` once a result
    is held for it to save (:func:`_saved`: it is offered then), else nothing."""
    if export.runs_code(runtime) is not None:
        return SCRATCH_TO_USER["code"]
    return SCRATCH_TO_USER["save" if _saved(state) else "none"]


def _scratch_noted(
    done: ToolMessage | Command[Any], note: str = SCRATCH_NOTE
) -> ToolMessage | Command[Any]:
    """A scratch write's result with ``note`` after it: on its message, or on the message of
    the ``Command`` that also updates the graph's files (Deep Agents' state backend). A failed
    write is left as it is."""

    def noted(m: Any) -> Any:
        if not isinstance(m, ToolMessage) or m.status == "error" or not isinstance(m.content, str):
            return m
        return m.model_copy(update={"content": f"{m.content}\n{note}"})

    if isinstance(done, ToolMessage):
        return noted(done)
    update = done.update
    if not isinstance(update, dict) or not isinstance(update.get("messages"), list):
        return done
    said = [noted(m) for m in update["messages"]]
    if all(a is b for a, b in zip(said, update["messages"], strict=True)):
        return done
    return Command(
        graph=done.graph, update={**update, "messages": said}, resume=done.resume, goto=done.goto
    )


async def _remote_tasks(runtime: Runtime, call: Any, own: Any, args: Mapping[str, Any]) -> Any:
    """The adapter's record of Deep Agents' tasks on a server (``bridges.async_tasks``), when
    ``call`` is of one of Deep Agents' own task tools (``own``) — a start checked first: past
    the chain of outcomes, or a webhook that leads somewhere private, fails the call, and its
    server is sent nothing.
    ``None`` for any other call."""
    tasks = runtime.agent.adapter.tasks
    if tasks is None or call["name"] not in task_tools.TOOLS or not framework_made(own):
        return None
    try:
        await tasks.starting(runtime, own, args)
    except TargetRefused as exc:
        refused = f"{call['name']} was not run: its webhook: {exc}"
        raise ToolError(refused, source="tools") from exc
    return tasks


async def governed_call(
    runtime: Runtime,
    own: BaseTool,
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
) -> ToolMessage | Command[Any]:
    """A framework's own tool call (of ``own``), in ``runtime``'s run, run as the harness's are:
    governance decides it (the catalog's risk, else the tool's declared one in its
    ``metadata["side_effects"]``, else its MCP-style annotations, else none: it asks), a
    person approves when it asks, and it is journaled (a resume does not run it again), timed,
    traced and recorded (``tools.bridge``). What the tool returned is returned as it is — a
    ``Command`` (a Deep Agent's ``task`` updating the graph's state), or the list of them and
    messages a tool may return, included — and, replayed from the journal, the same: the
    message the model read, or the ``Command`` as the tool made it (:func:`_kept_update`), so
    the state update of a call that ran before a pause is not lost with the step run again.
    An error the tool raised is recorded as the call's failure and raised again as it was
    (:func:`_failed`), tried once: a read whose error may pass is tried again around the
    graph's own handling of the error, where the graph did not try it again itself
    (``Tool.deferring``, :func:`govern_tool_nodes`).
    The graph's own handling of the error — LangChain's ``ToolRetryMiddleware`` and
    ``ToolErrorMiddleware``, a wrapper of the builder's, the tool node's ``handle_tool_errors``
    — sees what the library gives it, and the failed message the graph made of it (the tool
    node's, a wrapper's) is the one the model reads, as the graph worded it, unless the run's
    ``after_tool`` hooks changed what the call says: then the model reads theirs (a result, or
    their words in place of the graph's).
    The harness's tools, the graph's state tools (:data:`STATE_TOOLS`, the framework's:
    :func:`framework_made`) and a call already governed (its tool hands it to a tool node of its
    own) are let through as they are — a file tool of a backend outside the graph's state
    (:data:`OUTSIDE_STATE`) is governed. A call of the graph's own tools runs however often
    its model step makes it, as the library runs it (a write is still made once: its
    idempotency key); a harness tool's call repeating an earlier one of its step (the same
    tool, the same arguments) does not run, and points the model to the earlier one's result
    (``bridge.same``). The message the call ends with is its tool's, as the library made it
    (:func:`_answered`)."""
    request = gate_edited(request)  # the call as a gate inside this one will run it
    call = request.tool_call
    if _GOVERNING.get() == (call["name"], str(call["id"])):  # a tool node inside its tool
        return await handler(request)
    if call["name"] in STATE_TOOLS and framework_made(own) and scratch(own, call):
        return await _scratch_call(runtime, own, request, handler)
    if converted.made(own) or call["name"] in runtime.toolbox:
        # the harness's own: its call goes through the bridge, a repeat of its step's too
        first = _repeats(_step_of(request)[1]).get(str(call["id"]))
        if first is not None:
            repeat = bridge.same(
                runtime, call["name"], call["args"], call_id=str(call["id"]), first=first
            )
            return _message(repeat, request, kept=_paged(runtime, request))
        return _kept_own(runtime, request, await handler(request))
    produced: list[Any] = []
    raised: list[Exception] = []
    #: the failed message the graph made of the tool's error, and what the call raised for it
    reported: list[tuple[ToolMessage, ToolError]] = []

    async def run(args: dict[str, Any]) -> Any:
        tasks = await _remote_tasks(runtime, call, own, args)
        token = _GOVERNING.set((call["name"], str(call["id"])))
        try:
            done = await _helped(runtime, call["name"], str(call["id"]), args, ran)
        finally:
            _GOVERNING.reset(token)
        if isinstance(done, ToolMessage) and done.status == "error":
            failure = ToolError(text_of(done.content), source="tools")
            reported[:] = [(done, failure)]
            raise failure
        if call["name"] in SCRATCH_WRITES and framework_made(own) and not in_sandbox(own):
            # on a disk or a store of yours: never given, said should the answer name it
            left_out(runtime, [str(args.get("file_path", ""))])
        if tasks is not None:
            # a task started is a child run; one Deep Agents found ended, ends (``async_tasks``)
            try:
                await tasks.said(runtime, own, args=args, done=done, told=text_of(_told(done)))
            except Exception as exc:  # the task's run is a record: the call's result stands
                log.warning(
                    "run %s: the run of a task of %s not kept: %s", runtime.run_id, own.name, exc
                )
        produced.append(done)
        # a content_and_artifact tool's artifact: the sources of its result, when it names any
        cited = citations(getattr(done, "artifact", None))
        return Sourced(text_of(_told(done)), cited) if cited else text_of(_told(done))

    async def ran(args: dict[str, Any]) -> ToolMessage | Command[Any]:
        raised.clear()
        reported.clear()
        try:
            return await handler(request.override(tool_call={**call, "args": args}))
        except Exception as exc:
            raised.append(exc)
            raise

    spec = runtime.native.get(call["name"]) or spec_of(own)  # as the run's tool set has it
    # Deep Agents' files, a task handed on: the run's own. In a tool node, tried again around
    # the graph's handling
    made = Tool(spec, run, confined=confined(own), deferring=_CALLING.get())
    outcome = await bridge.call(made, dict(call["args"]), call_id=str(call["id"]))
    update = await _update(runtime, call, outcome, produced)
    if update is not None:
        return update  # the graph's state update, as the tool made it
    own_message = await _made(runtime, call, outcome, produced)
    return _answered(runtime, request, outcome, reported, raised, made=own_message)


def _answered(
    runtime: Runtime,
    request: ToolCallRequest,
    outcome: ToolOutcome,
    reported: Sequence[tuple[ToolMessage, ToolError]],
    raised: Sequence[Exception],
    *,
    made: ToolMessage | None = None,
) -> ToolMessage:
    """The message a governed call that gave the graph no update ends with: the failed message
    the graph made of the tool's error (``reported``: the tool node's, a wrapper's), as the
    graph worded it — unless the run's ``after_tool`` hooks changed what the call says — else
    the harness's of the call's outcome; an error the tool raised (``raised``) is raised again
    (:func:`_failed`), for the graph to handle as it does — unless the hooks made the call a
    result: then it is that result. A failure the hooks worded otherwise is raised all the same
    (the graph's retry, its wrappers and its tool node act on it as ever), and the failed
    message the graph makes of it is the hooks' (``_Calling.said``). A result the tool's own
    message carries more of than its text (``made``: :func:`_made`) is that message, as the
    library made it, unless the hooks changed it: its content blocks (an image, a file) as
    they are, and its artifact beside the text, which the harness gives as any result's."""
    calling = _under_way()
    calling.said = None  # this try's: what an earlier one's hooks said is not this one's
    if reported and outcome.output == failed_output(outcome.tool, reported[0][1]):
        return reported[0][0]
    if made is not None and not bridge.hooked(outcome):
        if runtime not in _PAGED or not isinstance(made.content, str):
            return made
        said = _message(outcome, request, kept=_paged(runtime, request)).content
        return made.model_copy(update={"content": said})
    message = _message(outcome, request, kept=_paged(runtime, request))
    if raised and not outcome.ok:
        if bridge.hooked(outcome):
            # a failure the run's after_tool hooks worded: the graph's own handling of the
            # error still runs, and the failed message it makes of it says the hooks' words
            calling.said = message
        _failed(raised[-1], message)
    return message


#: The journal's mark, in a call's record, of what a framework's own tool returned in a
#: message's place (:func:`_kept_update`): a ``Command``, or a list of them and messages.
UPDATE: Final = "trellis_update"
#: LangGraph's own serializer for what a run keeps of its graph — its checkpoint
#: (:class:`RunCheckpointer`) and what a tool returned in a message's place
#: (:func:`_kept_update`) — in LangGraph's strict mode: read back, stored data is made only
#: into the types LangGraph itself lists as safe (its messages, ``Command``, ``Send``,
#: ``Interrupt``...), and anything else is left as the data it holds, never imported or
#: called. A run's journal and checkpoint are written by whoever holds a key of the run
#: store: no trust to construct with. A graph's own state types are added by LangGraph's own
#: means, per graph (``adapters.langgraph.checkpointing``: ``with_allowlist``).
STRICT_SERDE: Final = JsonPlusSerializer(allowed_msgpack_modules=None)


async def _update(
    runtime: Runtime, call: Mapping[str, Any], outcome: ToolOutcome, produced: Sequence[Any]
) -> Any | None:
    """What a governed call that ended well gives the graph in a message's place: what its
    tool returned now (``produced``: its last try's result) when that is no message — kept for
    a replay (:func:`_kept_update`) — or, the call replayed from the journal, what was kept of
    it (:func:`_update_of`); ``None``: its message."""
    if not outcome.ok:
        return None
    if produced and not isinstance(produced[-1], ToolMessage):
        await _kept_update(runtime, call, outcome, produced[-1])
        return produced[-1]
    if outcome.cached and UPDATE in outcome.metadata:
        kept = _kept(runtime, outcome, call)
        return None if isinstance(kept, ToolMessage) else kept  # a message: :func:`_made`
    return None


async def _made(
    runtime: Runtime, call: Mapping[str, Any], outcome: ToolOutcome, produced: Sequence[Any]
) -> ToolMessage | None:
    """The tool's own message for a governed call that ended well, where it carries more than
    the text the run records of it: content blocks (an image, a file: a multimodal result the
    model reads as such) or an artifact (``response_format="content_and_artifact"``: data the
    model does not read, which the graph's state keeps) — the message its tool returned now
    (kept for a replay: :func:`_kept_update`), or, the call replayed from the journal, the one
    kept; else ``None``: the harness's message of the outcome says all of it."""
    if not outcome.ok:
        return None
    if produced and isinstance(done := produced[-1], ToolMessage):
        if done.artifact is not None or not isinstance(done.content, str):
            await _kept_update(runtime, call, outcome, done)  # its text alone is recorded
        return done
    if outcome.cached and UPDATE in outcome.metadata:  # a message (:func:`_update`: no other)
        return _kept(runtime, outcome, call)
    return None


def _kept(runtime: Runtime, outcome: ToolOutcome, call: Mapping[str, Any]) -> Any:
    """What was kept of a call replayed from the journal (:func:`_update_of`), read back as
    the run's graph may be: strictly, its own state types allowed."""
    serde = STRICT_SERDE.with_msgpack_allowlist(state_types(runtime.agent.target))
    return _update_of(outcome.metadata[UPDATE], str(call["id"]), serde)


async def _kept_update(
    runtime: Runtime, call: Mapping[str, Any], outcome: ToolOutcome, made: Any
) -> None:
    """What a framework's own tool returned in a message's place (``made``: a ``Command``
    updating the graph's state, a list of them and messages), kept in the journal with the
    record of its call (``Journal.calls``, the bridge's: the call as the model made it): a
    later attempt that replays the call gives the graph the same update, where the bridge's
    record alone gives the message the model read. Serialized as LangGraph serializes a step's
    writes; an update that cannot be (a value its serializer does not take) is left out, said
    in the log — the call's replay is then its message."""
    recorded = runtime.replay.journal.calls.get(call_key(call["name"], call["args"]))
    if not recorded or bridge.journal_outcome(call["name"], recorded[-1]).output != outcome.output:
        return  # not journaled as this call's (the paused call made again in other words)
    try:
        kind, data = STRICT_SERDE.dumps_typed(made)
    except Exception as exc:
        log.warning(
            "run %s: what %s returned in a message's place cannot be kept for a replay (%s: %s)",
            runtime.run_id,
            call["name"],
            type(exc).__name__,
            exc,
        )
        return
    kept = [kind, base64.b64encode(data).decode(), str(call["id"])]
    recorded[-1] = bridge.journal_record(outcome.model_copy(update={"metadata": {UPDATE: kept}}))
    await runtime.progress(now=True)  # saved with the call it is the result of


def state_types(graph: Any) -> set[tuple[str, ...]]:
    """The types ``graph``'s own state declares (its schemas' and channels': a Pydantic model,
    a dataclass, an enum a state key holds), as LangGraph itself lists them for its strict
    serializer (``build_serde_allowlist``, what a graph compiled under
    ``LANGGRAPH_STRICT_MSGPACK`` is given): what :data:`STRICT_SERDE` may also make of the
    run's stored data for this graph."""
    from langgraph._internal._serde import build_serde_allowlist  # noqa: PLC0415 - LangGraph's own

    schemas: list[type[Any]] = list(getattr(getattr(graph, "builder", None), "schemas", ()))
    return build_serde_allowlist(schemas=schemas, channels=getattr(graph, "channels", None))


def _update_of(kept: Sequence[str], call_id: str, serde: SerializerProtocol) -> Any:
    """What :func:`_kept_update` kept, read back with ``serde`` (:data:`STRICT_SERDE`, told
    the graph's own :func:`state_types`), for the call ``call_id`` now: the messages answering
    the call it was made for answer this one (a model asked again gives its call another
    id)."""
    kind, data, was = kept
    made = serde.loads_typed((kind, base64.b64decode(data)))

    def answering(found: Any) -> None:
        for message in found if isinstance(found, list) else ():
            if isinstance(message, ToolMessage) and message.tool_call_id == was:
                message.tool_call_id = call_id

    for item in made if isinstance(made, list) else [made]:
        answering([item])
        update = getattr(item, "update", None)
        answering(update.get("messages") if isinstance(update, dict) else update)
    return made


@dataclass(slots=True, eq=False)
class _Calling:
    """One call of a tool node, from its first wrapper to its tool: the latest governed try
    of it that failed — the error its tool raised, and the message the model reads for it
    where the harness's rule holds; whether the harness's middleware governs it (``owned``:
    ``GovernTools``, which ``ReAct`` and ``middleware()`` have); whether it is ``waiting`` (it
    paused, and waits for the node's other calls) or has ``ended``."""

    failed: tuple[BaseException, ToolMessage] | None = None
    #: the message the run's after_tool hooks made of its latest governed try, which failed:
    #: the failed message the graph makes of that error is this one (:func:`govern_tool_nodes`)
    said: ToolMessage | None = None
    #: the error of its latest try that the harness would try it again after, how many times,
    #: and what ends that try on the run's stream and records it, when no try follows
    #: (``tools.base.Deferring``); how often the graph ran the call in that try — a second time
    #: is the graph trying it again itself (a wrapper calling its handler again); and the
    #: harness's tries of it before this one
    owed: tuple[Exception, int, Callable[[], Awaitable[None]]] | None = None
    entries: int = 0
    tried: int = 0
    owned: bool = False
    waiting: bool = False
    ended: asyncio.Event = field(default_factory=asyncio.Event)

    async def owe(
        self, error: Exception, times: int, finish: Callable[[], Awaitable[None]]
    ) -> None:
        await self.ended_try()  # the graph's own try before this one: a call of its own
        self.owed = (error, times, finish)

    async def ended_try(self) -> None:
        """The latest failed try that was to be tried again, ended and recorded as it was:
        none follows it (the graph tried the call again itself, or the harness will not)."""
        owed, self.owed = self.owed, None
        if owed is not None:
            await owed[2]()

    def trying(self) -> None:
        """A try of the call begins: what an earlier one left is not this one's (a failed
        try the harness tries again is an attempt of the call, not ended on its own)."""
        self.failed, self.said, self.owed, self.entries = None, None, None, 0


#: The ``HarnessTools`` that handed the harness tool's call under way down its graph's
#: tool-call wrappers, for the tool node to answer (:meth:`HarnessTools.answer`).
_HANDED: ContextVar[HarnessTools | None] = ContextVar("trellis_handed", default=None)
#: The tool node's call under way (:func:`govern_tool_nodes`), where its tries meet.
_CALLING: ContextVar[_Calling | None] = ContextVar("trellis_calling", default=None)


def _step_key(state: Any, call_id: str) -> Hashable:
    """The model step a tool call is of, as the calls made beside it share it — the model
    message that made it (its id, else its calls' ids), in the run — whichever task LangGraph
    runs each call in and whatever state object each is handed; the state object itself where
    its messages do not hold the call."""
    runtime = current()
    messages = state.get("messages", []) if isinstance(state, dict) else []
    found = _calling(messages, call_id)
    if runtime is None or found is None:
        return ("state", id(state))
    made = found[1]
    return (runtime.run_id, made.id or tuple(str(c["id"]) for c in made.tool_calls))


async def _others_ended(calling: _Calling, beside: Collection[_Calling]) -> None:
    """A tool node's call paused (it asks a person): it leaves the node once the other calls
    under way of its model step have ended (``beside``: :func:`_step_key`), or wait as it does.
    A ``ToolNode`` runs its step's calls together and stops at the first that raises, and
    ``create_agent`` runs each call as a task of its own (a ``Send``), which LangGraph cancels
    when another task of the step raises: either way a write beside the call would end after
    the run's pause was recorded, or never, and the resumed run, finding it started and never
    ended, could only tell the model its effect is unknown. LangGraph itself waits so for the
    other tasks of a step in which one interrupts."""
    calling.waiting = True
    for other in [c for c in beside if c is not calling and not c.waiting]:
        await other.ended.wait()


def _under_way() -> _Calling:
    """The tool node's call under way — or, where a wrapper of the graph's ran the call
    outside the node's context (a thread, a context of its own), one nothing else reads."""
    return _CALLING.get() or _Calling()


def _failed(error: Exception, message: ToolMessage) -> NoReturn:
    """A governed call's tool raised ``error`` (recorded: the call failed): raised again as it
    was, so what the graph does with a tool's error is the library's — a wrapper that retries,
    rewords or answers in its place gets the error, the tool node's ``handle_tool_errors``
    decides, as without the harness. An error nothing of the graph handles fails the graph, as
    LangGraph has it — unless the harness's middleware governs the call: it ends as
    ``message``, which the model reads (:func:`govern_tool_nodes`)."""
    _under_way().failed = (error, message)
    raise error


def _message(outcome: ToolOutcome, request: ToolCallRequest, *, kept: bool = False) -> ToolMessage:
    """A harness call's outcome as the tool message the model reads — ``kept``: a large one
    kept in the run and previewed, ``read_file`` paging it (``tools.results``); where the
    harness runs the loop (:data:`_PAGED`), a table of many rows read whole is kept too, for
    ``query_result`` (``results.tabled``) — its table named by what the call asked
    (:func:`_table`). Elsewhere the result's text, as it is."""
    call = request.tool_call
    text = text_of(outcome.output)
    if kept:
        content = results.readable(outcome.output, _table(_step_of(request)[1], call))
    elif current() in _PAGED:
        content = results.tabled(text, _table(_step_of(request)[1], call))
    else:
        content = text
    return ToolMessage(
        content=content,
        tool_call_id=str(call["id"]),
        name=call["name"],
        status="error" if outcome.status in FAILED else "success",
    )


#: The most characters of a call's arguments a kept result's table is named with.
TABLE_SAID: Final = 40


def _table(reply: AIMessage, call: Mapping[str, Any]) -> str:
    """What a kept result of ``call`` is named as a table (``tools.query.tables``): its tool —
    and, where the model's ``reply`` calls that tool more than once, the values of the
    arguments that differ between those calls (``sales_summary_revenue``,
    ``sales_summary_units``). Calls made side by side answer in any order: numbered by which
    answered first, the model took ``sales_summary_2`` for its second call and joined revenue
    as units. Values that are not plain (a list, an object), or longer than :data:`TABLE_SAID`
    together, leave the tool's name: numbered as the results arrive."""
    name, args = str(call["name"]), call.get("args") or {}
    others = [
        c.get("args") or {} for c in reply.tool_calls if c["name"] == name and c["id"] != call["id"]
    ]
    apart = [
        str(args[key])
        for key in sorted(args)
        if isinstance(args[key], str | int | float)
        and any(other.get(key) != args[key] for other in others)
    ]
    said = "_".join(apart)
    return f"{name}_{said}" if said and len(said) <= TABLE_SAID else name


def _paged(runtime: Runtime, request: ToolCallRequest) -> bool:
    """Whether a large result of this call is kept in the run and previewed, ``read_file``
    paging it (``tools.results``, the convention every adapter's model reads): in a graph that
    is offered the harness's tools per model call (:class:`HarnessTools`, which offers and
    serves that ``read_file``) and has no ``read_file`` of its own keeping files in the
    graph's state — there Deep Agents saves a large result itself, where the harness reads it
    (:func:`_graph_results`), its saved results' path routed to the state when other paths are
    routed elsewhere (:data:`ROUTED`: ``CodeBackend.routed``'s working folder). On a backend
    outside the state (a sandbox, a disk, a store: :data:`OUTSIDE_STATE`) the run keeps it, as
    without a backend: the harness cannot read a file there, so no table was named and
    ``query_result`` was never offered; a sandbox gets the kept result as a file for code all
    the same (``SandboxSource.with_results``)."""
    if runtime not in _PAGED:
        return False
    tools = getattr(request.runtime, "tools", None) or ()
    return not any(
        getattr(t, "name", None) == READ_FILE
        and t is not READERS[READ_FILE]  # the harness's own (``Harness.harness_tools``)
        and not (marks := getattr(t, "metadata", None) or {}).get(KEPT_BY_RUN)
        and (
            not marks.get(OUTSIDE_STATE)
            or (ROUTED in marks and in_state(marks[ROUTED], {"path": f"{results.PREFIX}/"}))
        )
        for t in tools
    )


def _asked_at(messages: Sequence[AnyMessage]) -> int:
    """Where the run's question is in ``messages``: its last user message not steered into it
    (a message steered in joins the run under way: what the run fetched before it is this
    turn's, not an earlier one's); ``-1``: none."""
    return max(
        (n for n, m in enumerate(messages) if typed(m) and STEERED not in m.response_metadata),
        default=-1,
    )


def _earlier(
    runtime: Runtime, messages: Sequence[AnyMessage], tools: Sequence[Any] = ()
) -> tuple[list[AnyMessage], set[str]]:
    """``messages`` (a thread the framework keeps, as the model is sent it) with each result
    from before the run's question (:func:`_asked_at`) of a live tool of the run (``max_age``
    0: its values change) marked ``snapshots.EARLIER``, and those tools. A result already
    stamped (a memory window's replay), or of a tool whose value stays current a while (its
    age is not known here) or for good, is left as it is; and so is the result of a call that
    failed or was stopped before it came back: it returned no value. A run whose earlier turns
    the harness replayed itself (``Runtime.history``: memory's window, the run store's turns)
    is left whole: the replay marked and named them where it knew when each was fetched
    (``snapshots.out_of_date``) — marked here again, a replayed result it left (a failed call,
    whose message no longer says so) was named in a second note."""
    if runtime.history:
        return list(messages), set()
    asked = _asked_at(messages)
    called = {
        c["id"]: c["name"]
        for m in messages[:asked]
        if isinstance(m, AIMessage)
        for c in m.tool_calls
    }
    known = runtime.toolbox.keys() | runtime.native.keys()
    runtime.bound.update(
        (t.name, spec_of(t)) for t in tools if isinstance(t, BaseTool) and t.name not in known
    )
    out = list(messages)
    stale: set[str] = set()
    for n, m in enumerate(messages[:asked]):
        if not isinstance(m, ToolMessage) or not isinstance(m.content, str) or m.status == "error":
            continue
        tool = called.get(m.tool_call_id) or m.name or ""
        marked = m.content.startswith(snapshots.STALE.format(tool=tool))  # memory's replay
        # a tool the graph binds itself is its request's (a harness tool it converted is in
        # neither the toolbox nor the graph's own: ``LangGraphAdapter.native``), recorded above
        if marked or snapshots.declared_max_age(runtime, tool) != 0:
            continue
        stale.add(tool)
        # the request's copy is marked, never the graph's state: each call marks it anew
        mark = snapshots.EARLIER.format(tool=tool)
        out[n] = m.model_copy(update={"content": f"{mark}\n{m.content}"})
    return out, stale


def _with_readers(runtime: Runtime, request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request offering the harness's readers too, once a result is held (:func:`_readers`)
    — as schemas: ``create_agent`` refuses a tool it was not built with, and the governed tool
    node answers a reader's call before it looks for the tool (:func:`_kept_read`)."""
    present = {_named(t) for t in request.tools}
    held = [convert_to_openai_tool(t) for t in _readers(runtime, request.state, present)]
    return request.override(tools=[*request.tools, *held]) if held else request


def _stale_marked(runtime: Runtime, request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with each earlier turn's live result marked as one (:func:`_earlier`) and
    its latest question saying which tools (:func:`_stale_noted`)."""
    messages, stale = _earlier(runtime, request.messages, request.tools)
    if not stale:
        return request
    return request.override(messages=_stale_noted(messages, stale, runtime.kept_from.values()))


def _stale_noted(
    messages: list[AnyMessage], stale: Collection[str], kept: Collection[str] = ()
) -> list[AnyMessage]:
    """``messages`` with the latest user message saying which tools' earlier values can have
    changed (``snapshots.note``, as a memory window's replay says it in the run's context; the
    tools of the results the run keeps ``kept``), after its text: the request's copy, the
    earlier messages untouched (one cached prefix)."""
    asked = _asked_at(messages)
    note = snapshots.note(sorted(stale), kept=kept)
    if asked < 0 or note is None:
        return messages
    said = messages[asked]
    more = noted_after(said.content, note)
    return [*messages[:asked], said.model_copy(update={"content": more}), *messages[asked + 1 :]]


def after(content: str | list[Any], text: str) -> str | list[Any]:
    """``content`` (a message's: a text, or its parts) with ``text`` after it, set apart by a
    blank line: after its text, or a part of its own after its parts, as Deep Agents adds one
    (``append_to_system_message``) — a provider joins the parts as they are, so a bare one is
    read glued to the line before it."""
    if isinstance(content, list):
        return [*content, {"type": "text", "text": f"\n\n{text}" if content else text}]
    return "\n\n".join(part for part in (content, text) if part)


#: How the freshness note starts (``snapshots.NOTE``), whatever tools it names.
_NOTE_START: Final = snapshots.NOTE.split("{", 1)[0]


def noted_after(content: str | list[Any], note: str) -> str | list[Any]:
    """A question's ``content`` with the freshness ``note`` after its text: a part of its own
    after its parts, or after its text — one note, where it carries one already: that one
    naming the tools of both (``snapshots.with_note``)."""
    if not isinstance(content, list):
        return snapshots.with_note(content, note)
    for n, part in enumerate(content):
        text = part.get("text") if isinstance(part, dict) else None
        if isinstance(text, str) and text.startswith(_NOTE_START):
            merged = {**part, "text": snapshots.with_note(text, note)}
            return [*content[:n], merged, *content[n + 1 :]]
    return [*content, {"type": "text", "text": note}]


def _no_own_reader(request: ToolCallRequest) -> bool:
    """Whether no tool of the graph's own answers the call: it has none of that name, or the
    one it has is the harness's own reader a graph built by hand binds (``Harness.harness_tools``)
    — answered by :func:`_kept_read`, once, under the model's id of the call."""
    return request.tool is None or own_reader(request.tool)


def own_reader(tool: Any) -> bool:
    """Whether ``tool`` is one of the harness's own readers (:data:`_OWN_READERS`), known by
    identity: a framework's own ``read_file`` (Deep Agents') has the name, never the object."""
    return any(tool is t for t in _OWN_READERS)


async def _kept_read(runtime: Runtime, request: ToolCallRequest) -> ToolMessage | None:
    """A call reading a result the run keeps, answered: ``read_file`` with its page (the graph
    has no ``read_file`` of its own, or the path is one the run keeps: a result cut to fit the
    window, in a Deep Agents graph); ``query_result`` with what it computes (``tools.query``)
    — over a result the run keeps, or one Deep Agents saved in the graph's state; in a run
    without ``results`` (``results.used``), only a call of the harness's own reader the graph
    binds, refused there (``results.decided``). Any other call: ``None`` — the graph's own
    tool, or its refusal of one it does not have."""
    if not results.used() and not own_reader(request.tool):
        return None
    call = request.tool_call
    args = dict(call["args"])
    path = "/" + str(args.get("file_path", "")).lstrip("/")
    named = _stub_names(request.state, path)
    if named is not None:  # the call's result is a stub: the file it names is the result
        path = args["file_path"] = named
    await query.load(runtime, path)  # an earlier turn's known by reference: read now, if so
    # a result the run can read (its own, its conversation's earlier turns'), or a file kept
    # for its user (``tools.stored``): the harness's
    kept = path in query.saved(runtime) or stored.is_stored(path)
    cleared = None if kept else _cleared_result(request.state, path)
    ours = _no_own_reader(request) or kept
    name = call["name"]
    if not (name == READ_FILE and (ours or cleared is not None)) and not (
        name == query.QUERY_RESULT and ours
    ):
        return None  # another tool, or the graph's own read_file of its own files

    async def answer(given: dict[str, Any]) -> str:
        if name == READ_FILE:
            if cleared is not None:
                return results.read(given, text=cleared)
            return await results.aread(given)
        with query.graph_results(*_graph_results(request.state, runtime)):
            # a file Deep Agents saved in the state, else a result still in its messages —
            # either as the table the run already keeps of it (:func:`_kept_copy`)
            saved = None if kept else _state_file(request.state, path, runtime)
            return await query.query(given, saved)

    said = await results.decided(name, args, answer, ref=str(call["id"]))
    return ToolMessage(content=said, tool_call_id=str(call["id"]), name=name)


#: Where a stub says its result was saved (``results.STUB``'s wording, Deep Agents' own).
_STUB_AT: Final = re.compile(
    re.escape(results.STUB.split("{file_path}")[0].rsplit("{tool_call_id}", 1)[1]) + r"(\S+)"
)


def _result_of(state: Any, path: str) -> str | None:
    """The text of the tool result a call's path names (``/large_tool_results/<call id>``: what
    a cleared result's mark gives, and Deep Agents' stubs), as the graph's state keeps it — the
    latest of that call's id; ``None`` for any other path."""
    prefix = results.PREFIX + "/"
    if not path.startswith(prefix) or not isinstance(state, Mapping):
        return None
    ident = path[len(prefix) :]
    for message in reversed(state.get("messages") or ()):
        if isinstance(message, ToolMessage) and message.tool_call_id == ident:
            return message.text
    return None


def _stub_names(state: Any, path: str) -> str | None:
    """The file a call's result was saved at, when its result in the graph's state is a stub
    naming another path than the call's own (the run keeps a large result under a path of its
    own): a model given the call's path — by a cleared result's mark — reads or queries the
    result itself. ``None`` otherwise."""
    text = _result_of(state, path)
    found = _STUB_AT.search(text) if text is not None and text.startswith(results.EVICTED) else None
    return found.group(1) if found is not None and found.group(1) != path else None


def _cleared_result(state: Any, path: str) -> str | None:
    """The whole text of a tool result the request no longer shows (LangChain's
    ``ClearToolUsesEdit`` cleared it: the graph's state keeps it), named by Deep Agents' path
    for its call (``/large_tool_results/<call id>``) — ``None`` for any other path, and for a
    result Deep Agents evicted to its backend (its own ``read_file`` reads that file)."""
    text = _result_of(state, path)
    gone = text is None or text.startswith(results.EVICTED) or _marked(text)
    return None if gone else text


def _state_file(state: Any, path: str, runtime: Runtime | None = None) -> str | None:
    """The text of a file Deep Agents keeps in the graph's state (a large result it saved),
    else of a result still in the graph's messages, by its call's path (:func:`_cleared_result`:
    what a cleared result's mark names), or ``None`` — a copy of a result the run keeps
    (:func:`_kept_copy`: the message of a table read whole carries its note after the rows) as
    that result."""
    found = (state.get("files") if isinstance(state, Mapping) else None) or {}
    content = (found.get(path) or {}).get("content")
    text = "\n".join(content) if isinstance(content, list) else content
    if text is None or _marked(text):  # a mark saved as a file is no result
        text = _cleared_result(state, path)
    if text is None or runtime is None:
        return text
    copied = _kept_copy(runtime, text)
    return text if copied is None else runtime.replay.journal.results[copied]


def _kept_copy(runtime: Runtime, text: str) -> str | None:
    """The path of the result the run keeps that ``text`` — a file Deep Agents saved — is a
    copy of: a table read whole is kept and sent with its note after it (``results.tabled``),
    and Deep Agents saves that whole message when it is too large for the window. The file
    then starts with the kept result, and what follows is the note: no table of its own (read
    as one, a JSON result was "CSV" of thousands of columns)."""
    kept: Mapping[str, str] = runtime.replay.journal.results
    return next((p for p, k in kept.items() if _copy_of(text, k)), None)


#: How the note a table read whole carries starts, after its rows (``results.tabled``).
_NOTED: Final = "\n\n" + results.TABLED.split("{", 1)[0]


def _copy_of(text: str, kept: str) -> bool:
    """Whether ``text`` is the ``kept`` result as its message carries it: its rows, then the
    note. A result that only begins with another's rows (a longer page, a later date range)
    is itself: taken for a copy, a count over its 20 rows answered the other's 10."""
    return len(kept) < len(text) and text.startswith(kept) and text.startswith(_NOTED, len(kept))


def _shown(text: str, path: str) -> tuple[str, str | None]:
    """The result a tool message's whole ``text`` shows (``path``: its call's), as the run
    holds it — where it is read, and its rows: the result the run keeps, at its own path,
    when the text is a copy of one (its rows, then the note: :func:`_copy_of`) or a stub
    naming one; the text itself at the call's path, when it is neither; no rows for a stub of
    a file the run does not keep (Deep Agents' own). A kept result's own path stays readable
    whatever the graph does with its messages: a summarization writes the cleared request
    back as the state, and the call's path then led to the mark."""
    runtime = current()
    kept: Mapping[str, str] = runtime.replay.journal.results if runtime is not None else {}
    if text.startswith(results.EVICTED):
        return next(((p, kept[p]) for p in _STUB_AT.findall(text) if p in kept), (path, None))
    return next(((p, k) for p, k in kept.items() if _copy_of(text, k)), (path, text))


def _marked(text: str) -> bool:
    """Whether ``text`` is a cleared result's mark: no result, wherever it was written (Deep
    Agents saves a request's large messages as files, and a summarization writes the cleared
    request back as the graph's state: a query of that path read the mark's one line)."""
    from trellis.harness.react import CLEARED  # noqa: PLC0415 - it builds this module's stack

    return text.startswith(CLEARED.split("{path}", 1)[0])


def _graph_results(
    state: Any, runtime: Runtime | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """The results Deep Agents saved in the graph's state (``/large_tool_results/<call id>``),
    by path, and the tool whose call returned each (named in the state's messages) — less the
    copies of results ``runtime``'s run keeps itself (:func:`_kept_copy`): tables already."""
    files, tools, _ = _graph_saved(state, runtime)
    return files, tools


def _graph_saved(
    state: Any, runtime: Runtime | None = None
) -> tuple[dict[str, str], dict[str, str], dict[str, tuple[str, dict[str, Any]]]]:
    """:func:`_graph_results`, and the call that returned each — its tool and arguments, as
    the state's messages hold it — kept as the run's (``Runtime.kept_calls``): its table's
    name in the conversation's later turns (``pipeline._carry_calls``)."""
    held: Mapping[str, Any] = state if isinstance(state, Mapping) else {}
    prefix = results.PREFIX + "/"
    files = _saved_files(held, prefix, runtime)
    if not files:  # none saved: no message is read (every tool call asks, ``_for_commands``)
        return {}, {}, {}
    ids = {p[len(prefix) :] for p in files}
    calls = {
        str(c["id"]): (m, c)
        for m in held.get("messages") or ()
        if isinstance(m, AIMessage)
        for c in m.tool_calls
        if str(c["id"]) in ids
    }
    found = {p: calls[p[len(prefix) :]] for p in files if p[len(prefix) :] in calls}
    tools = {p: _table(m, c) for p, (m, c) in found.items()}
    made = {p: (str(c["name"]), dict(c.get("args") or {})) for p, (_, c) in found.items()}
    calls: dict[str, Any] | None = getattr(runtime, "kept_calls", None)
    if calls is not None:  # the run's: its conversation's later turns read them
        for path, call in made.items():
            calls.setdefault(path, call)
    return files, tools, made


def _saved_files(held: Mapping[str, Any], prefix: str, runtime: Runtime | None) -> dict[str, str]:
    """The results Deep Agents saved in the graph's state (``held``) under ``prefix``, by path,
    less the copies of results ``runtime``'s run keeps itself (:func:`_kept_copy`)."""
    return {
        str(p): text
        for p in held.get("files") or {}
        if str(p).startswith(prefix)
        and posixpath.normpath(str(p)) == str(p)  # a path as it is: none that leaves it
        and (text := _state_file(held, str(p))) is not None
        and (runtime is None or _kept_copy(runtime, text) is None)
    }


@contextlib.contextmanager
def _for_commands(runtime: Runtime, request: ToolCallRequest) -> Iterator[None]:
    """While a tool node's call runs (:func:`govern_tool_nodes`), the results Deep Agents
    saved in the graph's state (:func:`_graph_results`) are results of the run's
    (``query.graph_results``), so whatever runs code or reads a file in the sandbox — Deep
    Agents' ``execute``, ``sandbox_exec``, ``sandbox_read``: the tool a stub names
    (:func:`_coded`) among them — is given each at the path its stub names
    (``SandboxSource.with_results``), as the run's own are: it reads the file the model was
    told of."""
    with query.graph_results(*_graph_results(request.state, runtime)):
        yield


def _saved(state: Any) -> bool:
    """Whether the run keeps a result, or the graph's state holds one Deep Agents saved, for
    the harness's readers: never in a run without ``results`` (``results.used``)."""
    files = (state.get("files") if isinstance(state, Mapping) else None) or {}
    held = results.kept() or any(str(p).startswith(results.PREFIX) for p in files)
    return held and results.used()


def _kept_own(
    runtime: Runtime, request: ToolCallRequest, done: ToolMessage | Command[Any]
) -> ToolMessage | Command[Any]:
    """A harness tool's result in a graph that was built with it and is offered the harness's
    readers (:func:`_narrow`): a large one kept and previewed, a table read whole kept too, as
    ``HarnessTools`` keeps them (:func:`_message`); elsewhere as it is."""
    if runtime not in _PAGED or not isinstance(done, ToolMessage) or done.status == "error":
        return done
    call, said = request.tool_call, text_of(done.content)
    name = _table(_step_of(request)[1], call)
    read = results.readable if _paged(runtime, request) else results.tabled
    kept = read(said, name)
    return done.model_copy(update={"content": kept})


def _readers(
    runtime: Runtime | None,
    state: Any,
    present: Collection[str | None],
    *,
    held: bool | None = None,
) -> list[BaseTool]:
    """The harness's readers of a held result (``read_file``; ``query_result`` too, saving its
    result as a file where the run runs no code: :data:`SAVING`) the model is offered beside
    ``present``, once a result is held anywhere: the run keeps one, the graph's state holds
    one Deep Agents saved (:func:`_saved`), or the caller knows one is held — ``held``: the
    request shows one cleared from the window (:class:`ReadTools`, after the clearing), or one
    is being cut to fit (:func:`_cut`); ``True`` when it holds rows, ``False`` when it is
    text only, which ``read_file`` alone reads (a query has nothing to compute over). Their
    calls are answered by the harness (:func:`_kept_read`), from wherever the result is."""
    if held is None and not _saved(state):
        return []
    readers = _OFFERED[id(results.readers())]  # the run's: saving, with a sandbox, or plain
    only = {READ_FILE} if held is False and not _saved(state) else set(readers)
    return [t for name, t in readers.items() if name in only and name not in present]


def _reader(name: str, description: str, schema: dict[str, Any], answer: Any) -> BaseTool:
    """A tool reading a kept result (``tools.results.READERS``) as a LangChain tool, offered
    once there is one, its calls answered by :class:`HarnessTools` (no tool node runs it)."""

    async def run(**args: Any) -> str:
        if current() is None:  # as every harness tool (``bridge.call``): a run's own
            raise ToolError(
                f"{name} is a trellis tool: it runs inside a Harness run (agent.run/stream)"
            )
        return str(await answer(args))

    # a read, as a graph that binds it itself (``Harness.harness_tools``) is governed by it;
    # of a kept result, which does not change: static (never a value to fetch again); a part
    # of ``results``, not offered in a run without it (:func:`_offers`)
    return StructuredTool.from_function(
        coroutine=run,
        name=name,
        description=description,
        args_schema=schema,
        metadata={"side_effects": "read", FRESHNESS: STATIC, converted.FEATURE: "results"},
    )


#: The harness's ``read_file`` and ``query_result`` as LangChain tools; and as a run that saves a
#: query's result as a file is offered them (``results.SAVING``), made once each.
READERS: Final = {r[0]: _reader(*r) for r in results.READERS}
READ_FILE_TOOL: Final = READERS[READ_FILE]
SAVING: Final = {**READERS, query.QUERY_RESULT: _reader(*results.SAVING[1])}
#: And as a run with a sandbox is offered them (``results.CODING``).
CODING: Final = {**READERS, query.QUERY_RESULT: _reader(*results.CODING[1])}
#: Every reader of the harness's own as a LangChain tool (:func:`_kept_read` answers them).
_OWN_READERS: Final = (*READERS.values(), SAVING[query.QUERY_RESULT], CODING[query.QUERY_RESULT])
#: Each set of ``results.readers()`` as LangChain tools.
_OFFERED: Final = {
    id(results.READERS): READERS,
    id(results.SAVING): SAVING,
    id(results.CODING): CODING,
    id(results.NONE): {},
}
#: The runs a :class:`HarnessTools` offers the harness's tools to (:func:`_paged`).
_PAGED: Final[weakref.WeakSet[Runtime]] = weakref.WeakSet()


#: What a run whose results the harness keeps (:data:`_PAGED`) is told before any result is
#: there: ``read_file`` and ``query_result`` are offered only once one is kept
#: (``results.kept``), and a model told nothing of them declined a question over more rows
#: than it thought it could read, never calling the tool that returns them. A fact, as each of
#: Claude Code's tools states its own limits: worded as an order ("never decline"), it also
#: fetched every match of an ambiguous request instead of asking which one. It names no tool:
#: a model is never told of one its request does not offer (a sub-agent told ``query_result``
#: by name before it had it answered "it was not in my toolset" and summed in Python).
KEPT_SAID: Final = (
    "A tool result too large to read is kept whole, and a tool that ranks, sums or counts all "
    "its rows exactly is offered once one is."
)
#: What a request that offers ``query_result`` is told in :data:`KEPT_SAID`'s place.
READ_SAID: Final = (
    "A tool result too large to read is kept whole: query_result ranks, sums or counts all "
    "its rows exactly."
)


def _kept_said(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with :data:`KEPT_SAID` after its instructions, said once, where it offers
    a tool — :data:`READ_SAID` where one of them is ``query_result``: the line follows the
    tools the request offers (``_readers``), so it changes at the request whose tools change
    and is the same for every call in between (one cached prefix). Nothing in a run without
    ``results`` (``results.used``): it keeps no result."""
    system = request.system_message
    if not request.tools or not results.used():
        return request
    said = READ_SAID if query.QUERY_RESULT in {_named(t) for t in request.tools} else KEPT_SAID
    if system is not None and said in system.text:
        return request
    given = system.content if system is not None else ""
    return request.override(system_message=SystemMessage(content=after(given, said)))


async def _helped(
    runtime: Runtime,
    name: str,
    key: str,
    args: dict[str, Any],
    ran: Callable[[dict[str, Any]], Awaitable[ToolMessage | Command[Any]]],
) -> ToolMessage | Command[Any]:
    """A Deep Agents ``task`` call (:data:`TASK_TOOL`, with its arguments) as a helper of the
    run (``bridges.helpers``): its child run started, the sub-agent given the memory context
    for its task before the task, its tool calls recorded under its run while it works, and
    ended with its answer or its error (a pause leaves it to the next attempt). Any other call
    runs as it is."""
    helpers = runtime.helpers
    if helpers is None or name != TASK_TOOL or not set(args) >= TASK_ARGUMENTS:
        return await ran(args)
    task = str(args["description"])
    helper = await helpers.start(key, kind=Kind.TASK, name=str(args["subagent_type"]), task=task)
    try:
        with helpers.working(helper):
            done = await ran({**args, "description": helpers.briefed(helper, task)})
    except BaseException as exc:
        if not is_pause_signal(exc):  # a pause: the next attempt ends it
            await helpers.end(key, error=f"{type(exc).__name__}: {exc}")
        raise
    if isinstance(done, ToolMessage) and done.status == "error":
        await helpers.end(key, error=text_of(done.content))
    else:
        await helpers.end(key, output=text_of(_told(done)))
    return done


#: The arguments Deep Agents' sub-agent tool (:data:`TASK_TOOL`) takes (``SubAgentMiddleware``).
TASK_ARGUMENTS: Final = frozenset({"description", "subagent_type"})


async def _scratch_traced(
    runtime: Runtime,
    own: BaseTool,
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
) -> ToolMessage | Command[Any]:
    """A state tool's call (the graph's own state: not governed), still a step of the run:
    traced as every call is, its governance action ``run``."""
    call = request.tool_call
    spec = runtime.native.get(call["name"]) or spec_of(own)
    with tool_span(
        call["name"], str(call["id"]), call["args"], source=spec.source, action="run"
    ) as span:
        done = await handler(request)
        told = text_of(_told(done))
        span_output(span, told, key="gen_ai.tool.call.result")
        if _errored(done):
            failed(span, ToolOutcome(tool=call["name"], status=ToolStatus.ERROR, output=told))
    return done


async def _scratch_call(
    runtime: Runtime,
    own: BaseTool,
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
) -> ToolMessage | Command[Any]:
    """A state tool's call: decided first by the run's ``before_tool`` hooks, as every call
    is (``bridge.hooked_only``: denied, it does not run and the model reads why; rewritten, it
    runs as rewritten; a hook's ``Ask``, a person decides) — governance's risk leaves the
    run's own state to it —, then run its own way (traced: :func:`_scratch_traced`), recorded
    (:func:`_scratch_recorded`), and what it says (:func:`_scratch_said`)."""
    call = request.tool_call
    started = time.time()
    allowed = await bridge.hooked_only(spec_of(own), dict(call["args"]), call_id=str(call["id"]))
    if isinstance(allowed, ToolOutcome):  # a hook denied it, or a person rejected it: not run
        refused = _message(allowed, request)
        await _scratch_recorded(runtime, call, refused, started)
        return refused
    if allowed.args != call["args"]:  # a hook's arguments
        request = request.override(tool_call={**call, "args": allowed.args})
        call = request.tool_call
    token = _GOVERNING.set((call["name"], str(call["id"])))  # a node within: let through
    try:
        traced = await _scratch_traced(runtime, own, request, handler)
    finally:
        _GOVERNING.reset(token)
    await _scratch_recorded(runtime, call, traced, started, after=True)
    return _scratch_said(runtime, call, traced, request.state)


async def _scratch_recorded(
    runtime: Runtime, call: Mapping[str, Any], done: Any, started: float, *, after: bool = False
) -> None:
    """A state tool's call, run its own way, recorded as the run's call as every framework's
    own tool is (``bridge.answered``: on the stream, a step, counted, in memory's record),
    under the model's id of it — failed where its result is (a failed message, or an ``Error``
    it answered: ``results.failed``). It only observes: nothing is governed, and no result is
    journaled for a resume to replay — the tool always runs (the graph's checkpoint keeps the
    state; a graph with none makes its calls again from its input). The journal keeps only
    that the call was recorded, so a call made again in a later attempt is not recorded twice.
    ``after``: it ran, and the run's ``after_tool`` hooks see it as they see a built-in its
    framework ran (``bridge.answered``): what they return is recorded; the graph has its own
    result."""
    name, told = str(call["name"]), text_of(_told(done))
    key = f"state:{call_key(name, dict(call['args']))}"
    if runtime.replay.call(key)[0]:
        return  # made again by a graph that starts over: recorded by the attempt that made it
    runtime.replay.record_call(key, {"recorded": True})
    failed = _errored(done) or results.failed(name, told)
    outcome = ToolOutcome(
        tool=name,
        status=ToolStatus.ERROR if failed else ToolStatus.OK,
        output=told,
        latency_ms=round(max(0.0, time.time() - started) * 1000, 3),
    )
    called = ToolCall(tool=name, args=dict(call["args"]), step=bridge.next_number(runtime))
    await bridge.answered(runtime, str(call["id"]), called, outcome, after=after)


def _errored(done: Any) -> bool:
    """Whether a tool's result is a failed message: its own, or a ``Command``'s last one."""
    if isinstance(done, Command):
        update = done.update if isinstance(done.update, Mapping) else {}
        done = (update.get("messages") or [None])[-1]
    return isinstance(done, ToolMessage) and done.status == "error"


def _told(done: Any) -> Any:
    """What a tool's result says to the model: a message's content, a ``Command``'s last
    message's (its state update's), or — a list of them — the last that says anything."""
    if isinstance(done, list):
        said = [told for told in map(_told, done) if told != ""]
        return said[-1] if said else ""
    if isinstance(done, Command):
        update = done.update if isinstance(done.update, Mapping) else {}
        messages = update.get("messages") or []
        return getattr(messages[-1], "content", messages[-1]) if messages else ""
    return getattr(done, "content", done)


def govern_tool_nodes() -> None:
    """Every LangGraph tool node, inside a harness run, governed (:func:`governed_call`): a
    ``create_agent`` or Deep Agents graph's (its ``task`` sub-agents' graphs too), a hand-built
    graph's ``ToolNode`` — whoever built them, with no middleware of the harness's. A call
    reading a result the run keeps is answered first (:func:`_kept_read`), the harness's
    readers among them where the graph was not built with them: ``ToolNode`` defers checking
    a call's tool to this execution so that a wrapper may answer a tool it lacks. Installed
    once per process, on the tool node's one execution of a call (after its own wrappers);
    outside a harness run it changes nothing.

    The node's one call (before its wrappers) is installed on too: the error of a governed
    call's tool that nothing of the graph handled — the node's own ``handle_tool_errors``, a
    wrapper — fails the graph there as LangGraph has it, or, where the harness's middleware
    governs the call (``GovernTools``: ``ReAct``, ``middleware()``), ends as the failed result
    the model reads (:func:`_failed`); and a call that pauses (it asks a person) leaves the
    node once the node's other calls have ended (:func:`_others_ended`)."""
    execute = ToolNode._execute_tool_async
    if getattr(execute, _INSTALLED, False):
        return

    async def governed(
        self: ToolNode, request: ToolCallRequest, input_type: Any, config: RunnableConfig
    ) -> Any:
        runtime = current()
        if runtime is None:
            return await execute(self, request, input_type, config)
        if self.tools_by_name.get(READ_FILE) is READERS[READ_FILE]:
            # a graph built with the harness's readers (``Harness.harness_tools``): its run's
            # results are kept for them, as the middleware keeps them
            _PAGED.add(runtime)
        # a reader of a kept result the graph was not built with (:func:`_narrow` offers it):
        # the tool node validates a call only here, so a tool it lacks can be answered
        page = await _kept_read(runtime, request) if runtime in _PAGED else None
        if page is not None:
            return page

        async def handler(given: ToolCallRequest) -> Any:
            return await execute(self, given, input_type, config)

        return await _node_call(runtime, request, handler)

    run_one = ToolNode._arun_one

    async def called(self: ToolNode, call: Any, input_type: Any, tool_runtime: Any) -> Any:
        runtime = current()
        if runtime is None:
            return await run_one(self, call, input_type, tool_runtime)
        calling = _Calling()
        token = _CALLING.set(calling)
        # the calls of one model step, gathered by one tool node or each a task of its own
        step = _step_key(tool_runtime.state, str(call["id"]))
        beside = runtime.beside.setdefault(step, set())
        beside.add(calling)
        # the call numbered with its step's other calls, in the model's order, whatever answers
        # it (``HarnessTools``, the graph's own tool, a reader, the graph's refusal)
        made, n = _step_called(runtime, tool_runtime.state, call)
        try:
            with bridge.numbered(made.first + n):
                return await _until_ended(
                    calling,
                    beside,
                    lambda: run_one(self, call, input_type, tool_runtime),
                    lambda done: _refused_by_graph(runtime, self, call, calling, done),
                    tool_runtime.config,
                )
        finally:
            _CALLING.reset(token)
            calling.ended.set()
            beside.discard(calling)
            if not beside:
                runtime.beside.pop(step, None)

    setattr(governed, _INSTALLED, True)
    ToolNode._execute_tool_async = governed  # type: ignore[method-assign]
    ToolNode._arun_one = called  # type: ignore[method-assign]


async def _node_call(
    runtime: Runtime,
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[Any]],
) -> Any:
    """A tool node's call inside a harness run, past the readers (:func:`govern_tool_nodes`):
    answered by the harness's tools where they are its, else governed (:func:`governed_call`)."""
    name = str(request.tool_call["name"])
    # a harness tool's call ``HarnessTools`` handed down its graph's wrappers, decided and
    # run here as they left it (a gate's edit); or one offered to a graph built without
    # the middleware (:func:`_harness`): run as ``HarnessTools`` runs it, through the bridge
    handed = _HANDED.get() or (GIVEN if _given(runtime, name) else None)
    with _for_commands(runtime, request):
        if request.tool is None and handed is not None and name in runtime.toolbox:
            return await handed.answer(runtime, runtime.toolbox[name], request)
        own = request.tool
        if own is None:  # one its graph does not have: refused in the graph's words
            told = await handler(request)
            call = request.tool_call
            refused = bridge.unoffered(
                runtime,
                name,
                dict(call["args"]),
                call_id=str(call["id"]),
                said=text_of(told.content),
            )
            return told.model_copy(update={"content": refused.output})
        calling = _under_way()
        calling.entries += 1  # the graph running the call: again, its own retry
        if calling.entries > 1:
            await calling.ended_try()  # its earlier try a call of its own, ended first
        return await governed_call(runtime, own, request, handler)


async def _until_ended(
    calling: _Calling,
    beside: Collection[_Calling],
    run: Callable[[], Awaitable[Any]],
    refused: Callable[[Any], Awaitable[None]],
    config: RunnableConfig,
) -> Any:
    """A tool node's call (``run``) tried until it ended: again where the harness tries it again
    (:func:`_again`), its error raised once it is not, a call the graph refused recorded
    (``refused``: :func:`_refused_by_graph`)."""
    while True:
        calling.trying()
        done: Any = None
        error: Exception | None = None
        try:
            done = await _tried(calling, beside, run())
        except Exception as exc:
            error = exc
        if not await _again(calling, error, config):
            await calling.ended_try()
            if error is not None:
                raise error
            await refused(done)
            return done
        calling.tried += 1


async def _refused_by_graph(
    runtime: Runtime, node: ToolNode, call: Mapping[str, Any], calling: _Calling, done: Any
) -> None:
    """A call of the graph's own tool that a wrapper of the graph refused in the tool's place
    — LangChain's ``AutoModeMiddleware`` blocking a call its decision model finds risky, a
    per-call approval rejected: the tool never ran and the call never reached the harness
    (``_Calling.entries``), so it would be on no record of the run. It is recorded as the
    failed call the model reads: on the run's stream, traced and in the memory service
    (``bridge.observed``; nothing is run, journaled or counted against the budget). A call
    the wrapper answered well (a cache, an emulator) is the wrapper's answer, not a refusal;
    the harness's own tools are the bridge's. A call a person rejected at the library's own
    approval gate is their decision, recorded as such, never as a failed call
    (``Journal.rejected_by_person``: by what the call is)."""
    name = str(call["name"])
    tool = node.tools_by_name.get(name)
    refused = isinstance(done, ToolMessage) and done.status == "error" and not calling.entries
    if not refused or tool is None or converted.made(tool) or name in runtime.toolbox:
        return
    if runtime.replay.journal.rejected_by_person(name, dict(call["args"])):
        return
    outcome = ToolOutcome(tool=name, status=ToolStatus.ERROR, output=text_of(done.content))
    spec = runtime.native.get(name) or spec_of(tool)
    await bridge.observed(
        runtime, spec, dict(call["args"]), outcome, ref=str(call["id"]), started=time.time()
    )


async def _tried(calling: _Calling, beside: Collection[_Calling], running: Awaitable[Any]) -> Any:
    """One try of a tool node's call (``running``: the node's own, its wrappers and all), as
    the graph ends it — or a pause, once the step's other calls have ended
    (:func:`_others_ended`); an error nothing of the graph handled, as the harness's
    middleware's rule has it where it governs the call (:func:`_failed`); a failed message the
    graph made of an error the run's hooks worded, theirs."""
    try:
        done = await running
    except Exception as exc:
        if is_pause_signal(exc):
            await _others_ended(calling, beside)
        if not calling.owned or calling.failed is None or calling.failed[0] is not exc:
            raise
        return calling.failed[1]
    said = calling.said
    failed = isinstance(done, ToolMessage) and done.status == "error"
    return said if said is not None and failed else done


async def _again(calling: _Calling, error: Exception | None, config: RunnableConfig) -> bool:
    """Whether a tool node's call is tried again (after a wait, when so), as the harness tries
    any read whose error may pass (``tools.base.retried``): its try failed with such an error
    (``_Calling.owed``), it has tries again left, and the graph did not — and will not — try it
    again itself: a wrapper of the graph's ran it again within the try (``ToolRetryMiddleware``
    calling its handler again), or the error leaves the node for the node's own
    ``RetryPolicy`` to run it again (:func:`graph_retries`). A wrapper that only handles the
    error (``ToolErrorMiddleware``, Deep Agents' file middleware, ``GovernTools``) leaves the
    harness's tries standing: each try runs through it, as the graph runs a call."""
    owed = calling.owed
    if owed is None or calling.tried >= owed[1] or calling.entries > 1:
        return False
    if error is not None and graph_retries(config, error):
        return False
    await asyncio.sleep(backoff(calling.tried + 1, owed[0]))
    return True


#: The prefix of the keys LangGraph gives the config of a node it runs.
PREGEL_KEYS: Final = "__pregel"


def graph_retries(config: RunnableConfig, error: Exception) -> bool:
    """Whether the graph runs the node again on ``error``: a retry policy of its task's (else
    the graph's) that retries it, as LangGraph reads them (its task, from the call it hands the
    node's config: ``CONFIG_KEY_CALL``). These are LangGraph's internals: where they are not
    as the harness reads them (:func:`_internals_moved`) it says so — taken for "no policy",
    the harness would try the call again on top of the graph's own tries. A tool node no
    graph runs (its config has none of LangGraph's keys) has no node policy."""
    try:
        from langgraph._internal._constants import CONFIG_KEY_CALL  # noqa: PLC0415
        from langgraph.pregel._retry import _should_retry_on  # noqa: PLC0415
    except ImportError as exc:
        raise _internals_moved(str(exc)) from exc
    configurable: Mapping[str, Any] = config.get("configurable") or {}
    call = configurable.get(CONFIG_KEY_CALL)
    if call is None and not any(key.startswith(PREGEL_KEYS) for key in configurable):
        return False
    referred = next(iter(getattr(call, "args", ())), None)  # a weak reference to the task
    task: Any = referred() if isinstance(referred, weakref.ref) else None
    graphs = getattr(call, "keywords", None)
    if task is None or not hasattr(task, "retry_policy") or not isinstance(graphs, Mapping):
        raise _internals_moved(f"the call a node's config holds is {type(call).__name__}")
    policies = task.retry_policy or graphs.get("retry_policy") or ()
    return any(_should_retry_on(policy, error) for policy in policies)


def _internals_moved(found: str) -> ConfigurationError:
    """The error of a LangGraph whose internals are not where the harness reads whether the
    graph retries a node itself: named, with the releases the harness is tested with."""
    low, high = compat.TESTED["langgraph"]
    return ConfigurationError(
        "this langgraph does not hand a tool node its task as the harness reads it "
        f"({found}), so whether the graph tries a failed call again itself cannot be told and "
        "the harness will not try it again on top: use a langgraph release trellis-harness is "
        f"tested with (>={low},<{high}: docs/versioning.md)"
    )


#: The mark of the tool node's execution :func:`govern_tool_nodes` installed.
_INSTALLED: Final = "_trellis_governed"


def side_effects_of(metadata: Mapping[str, Any] | None) -> str:
    """A framework tool's risk as it declares it: ``side_effects`` (``read``, ``write``,
    ``irreversible``), else MCP-style annotations — ``annotations``, or as ``langchain.mcp``
    keeps a server's (``mcp.tool.annotations``) — read as an MCP tool's
    (``tools.mcp.side_effects_of``), else none (``UNDECLARED``: a person approves its calls —
    and may allow it for the conversation or always — until the tool, or the catalog, says what
    it does). A ``langchain.mcp`` tool whose server gave no annotations says nothing too."""
    found = dict(metadata or {})
    declared = found.get("side_effects")
    if declared in get_args(SideEffects):
        return str(declared)
    hints = found.get("annotations")
    if hints is None:  # ``langchain.mcp``'s place for them: the server's tool, under ``mcp``
        listed = (found.get("mcp") or {}).get("tool") or {}
        hints = listed.get("annotations")
    return UNDECLARED if hints is None else annotated(hints)


def spec_of(tool: BaseTool) -> ToolSpec:
    """A framework's own LangChain tool as the harness governs, records and publishes it: its
    name, description and schema, its risk as it declares it (:func:`side_effects_of`) — a
    hand-over to another agent of the graph a helper's (:func:`_hands_off`)."""
    spec = ToolSpec(
        name=tool.name,
        description=tool.description or tool.name,
        input_schema=_schema_of(tool),
        side_effects=side_effects_of(tool.metadata),
        **data_of(tool.metadata, name=tool.name),
    )
    return helper(spec) if _hands_off(tool) else spec


def _hands_off(tool: BaseTool) -> bool:
    """Whether ``tool`` is a langgraph-swarm handoff (``create_handoff_tool``: its own mark in
    the tool's metadata): the call only passes the conversation to another agent of the graph,
    whose own calls are governed — a hand-over, as Deep Agents' ``task`` is
    (``adapters.base.helper``). Only a process that built one has the library loaded."""
    swarm = sys.modules.get("langgraph_swarm.handoff")
    return swarm is not None and swarm.METADATA_KEY_HANDOFF_DESTINATION in (tool.metadata or {})


def _schema_of(tool: Any) -> dict[str, Any]:
    return dict(convert_to_openai_tool(tool)["function"].get("parameters") or {})


#: The ``response_metadata`` key of a user message steered into a run (``mode="steer"``):
#: the run it was sent as (its transcript keeps it as said, not as the run's question).
STEERED: Final = "trellis_steered"


class HarnessTools(AgentMiddleware):
    """The run's harness tools, offered per model call and run through the bridge — and,
    before each model call, the messages sent to the run's conversation with
    ``mode="steer"`` since the last one (``Runtime.steered``), added to the graph's messages
    as the user's, each with its id (``conversation.question_id``)."""

    state_schema = _HarnessToolsState

    def __init__(self, *, context_window: int | None = None, skills: Any = None) -> None:
        super().__init__()
        #: the model's context window the stack was given (``middleware(context_window=)``):
        #: what the harness reads of a graph of your own, as of ``ReAct``'s (``base.WINDOW_KEPT``)
        self.trellis_context_window = context_window
        #: the skills the graph is given (``ReAct(skills=)``, ``middleware(skills=)``): where
        #: the harness finds them when it wraps the graph (``skills.CARRIED``)
        self.trellis_skills = skills
        self._tools: weakref.WeakKeyDictionary[Runtime, dict[str, BaseTool]] = (
            weakref.WeakKeyDictionary()
        )
        #: each tool set's LangChain tools, by its tools (kept: the toolbox gives a tenant's
        #: runs the same ``Tool``s, so a run converts none), the most recent :data:`TOOLSETS`
        self._toolsets: LRU[tuple[int, ...], tuple[tuple[Tool, ...], dict[str, BaseTool]]] = LRU(
            TOOLSETS
        )

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        run = current()
        steered = run.steered() if run is not None else []
        if not steered:
            return None
        assert run is not None
        said = [
            HumanMessage(
                content=s.text,
                id=question_id(run.conversation, s.run_id),
                response_metadata={STEERED: s.run_id},
            )
            for s in steered
        ]
        return {"messages": said}

    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        runtime = current()
        if runtime is None:
            return await handler(request)
        harness = self.offered(runtime)
        _PAGED.add(runtime)
        # the run's note ahead of what the stack after it counts and fits (``FitWindow``)
        request = noted(request, runtime)
        # a thread the framework keeps: an earlier turn's live value is said to be one (the
        # memory window's replay is stamped where it is read)
        request = _stale_marked(runtime, request)
        request = _stubs_tabled(runtime, request)
        own = [t for t in request.tools if _named(t) not in runtime.toolbox]
        offered = [t for name, t in harness.items() if runtime.offers(name)]
        offered.extend(_readers(runtime, request.state, {_named(t) for t in own}))
        # the graph's own first, in its order (Deep Agents' among them), as it has them alone;
        # the harness's after them by name, whatever order the run's sources loaded in
        tools = [*own, *sorted(offered, key=_named)]
        return await handler(_kept_said(request.override(tools=tools)))

    def offered(self, runtime: Runtime) -> dict[str, BaseTool]:
        """The run's harness tools as LangChain's, by name (:meth:`_converted`), kept for the
        run: those its model calls may be offered (``runtime.offers`` says which are)."""
        harness = self._tools.get(runtime)
        if harness is None:
            harness = self._tools[runtime] = self._converted(runtime)
        return harness

    def _converted(self, runtime: Runtime) -> dict[str, BaseTool]:
        """The run's tools as LangChain's, by name: its tool set's, converted once."""
        # the window's own ``tool_search`` is ``FitWindow``'s to offer, where it holds a tool back
        tools = tuple(t for t in runtime.toolbox.values() if t.feature != "tool_finder")
        # by the tools' identity (a ``Tool`` holds its schema, a dict: not hashable); the
        # entry keeps them, so no id is reused while it is kept
        _, made = self._toolsets.setdefault(
            tuple(map(id, tools)),
            lambda: (tools, {t.name: t for t in converted.convert(list(tools))}),
        )
        return made

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        runtime = current()
        request = gate_edited(request)  # the call as a gate inside this one would run it
        call = request.tool_call
        page = await _kept_read(runtime, request) if runtime is not None else None
        if page is not None:
            return _cut_said(request, page)
        tool = runtime.toolbox.get(call["name"]) if runtime is not None else None
        if runtime is None or tool is None:
            return await handler(request)
        # decided where it runs, after every wrapper of the graph's — a per-call approval gate
        # after this one asks first, an edit there is the call decided: the tool node answers
        # it with :meth:`answer` (``govern_tool_nodes``, installed by the adapter that wrapped
        # the graph)
        token = _HANDED.set(self)
        try:
            return await handler(request)
        finally:
            _HANDED.reset(token)

    async def answer(
        self, runtime: Runtime, tool: Tool, request: ToolCallRequest
    ) -> ToolMessage | Command[Any]:
        """A harness tool's call, run through the bridge, which decides it: a repeat of an
        earlier call of its model step points to that one's result, a write waits its turn."""
        call = request.tool_call
        step, n = self._step(runtime, request)
        call_id = str(call["id"])
        first = step.repeats.get(call_id)
        if first is not None:
            outcome = bridge.same(runtime, tool.name, call["args"], call_id=call_id, first=first)
        elif call_id in step.writes:
            async with _turn(runtime, step, call_id):
                outcome = await bridge.call(
                    tool, call["args"], call_id=call_id, step=step.first + n
                )
        else:
            outcome = await bridge.call(tool, call["args"], call_id=call_id, step=step.first + n)
        return _cut_said(request, _message(outcome, request, kept=_paged(runtime, request)))

    def _step(self, runtime: Runtime, request: ToolCallRequest) -> tuple[_Step, int]:
        """The model step the call is one of, and the call's place in it (:func:`_step_called`)."""
        return _step_called(runtime, request.state, request.tool_call)


def _cut_said(request: ToolCallRequest, done: ToolMessage) -> ToolMessage:
    """``done``, saying its call was cut where it was refused for its arguments and the reply
    that made the call reached the model's output limit (``accounting.at_output_limit``): the
    arguments stop where the reply did (``tools.base.CUT_SHORT``). Any other answer as it is.
    The reply was a model call either way, and counts as a step: a limit that did not count
    it would never end a run whose every reply is cut."""
    name = str(request.tool_call["name"])
    cut = cut_short(name, done.text) if accounting.at_output_limit(_step_of(request)[1]) else None
    return done if cut is None else done.model_copy(update={"content": cut})


def _step_of(request: ToolCallRequest) -> tuple[int, AIMessage]:
    """The model message making a tool call's request, and where it is in the conversation the
    request carries (its graph's state): :func:`_made_in`."""
    return _made_in(request.state, request.tool_call)


def _made_in(state: Any, call: Mapping[str, Any]) -> tuple[int, AIMessage]:
    """The model message making ``call``, and where it is in the conversation ``state`` holds (a
    graph's state); one of the call alone, at the end, when the conversation does not hold it."""
    messages = state.get("messages", []) if isinstance(state, dict) else []
    return _calling(messages, call["id"]) or (
        len(messages),
        AIMessage(content="", tool_calls=[call]),
    )


#: Each run's model steps as their calls run (:func:`_step_called`), by the step's key: every
#: caller numbering a call of a step — ``HarnessTools``, a tool node's (:func:`govern_tool_nodes`)
#: — reads the one block of numbers it was given. Kept on the run's attempt: a step holds the
#: exception a call stopped on, whose traceback reaches the attempt (:class:`Attached`).
_STEPS: Attached[Runtime, dict[str, _Step]] = Attached("steps")


def _step_called(runtime: Runtime, state: Any, call: Mapping[str, Any]) -> tuple[_Step, int]:
    """The model step ``call`` is one of, and the call's place in it: numbered on its first
    call's arrival, a number for each of its calls in the model's order — a harness tool's, a
    tool of the graph's own, a Deep Agents file tool's, a reader's alike, whichever arrives
    first."""
    at, message = _made_in(state, call)
    calls = message.tool_calls
    # where the step is in the conversation, and what it is: a model may reuse call ids
    key = content_key("step", at, message.id, [c["id"] for c in calls])
    steps = _STEPS.setdefault(runtime, {})
    step = steps.get(key)
    if step is None:
        repeats = _repeats(message)
        writes = [
            str(c["id"])
            for c in calls
            if _writes(runtime.toolbox.get(c["name"])) and str(c["id"]) not in repeats
        ]
        ran = {w for w in writes if runtime.replay.journal.calls.get(_ran(key, w))}
        step = steps[key] = _Step(key, runtime.next_step(len(calls)), writes, ran, repeats=repeats)
    return step, next(n for n, c in enumerate(calls) if c["id"] == call["id"])


def _repeats(message: AIMessage) -> dict[str, str]:
    """The calls of a model step repeating an earlier one of it, by id: the earlier one's
    (``bridge.firsts``)."""
    return bridge.firsts((str(c["id"]), c["name"], c["args"]) for c in message.tool_calls)


def _calling(messages: Sequence[AnyMessage], call_id: str | None) -> tuple[int, AIMessage] | None:
    """The latest model message making the call ``call_id``, and where it is: read from the
    end (it is the latest step's, but for a resume's)."""
    for n in range(len(messages) - 1, -1, -1):
        message = messages[n]
        if isinstance(message, AIMessage) and any(c["id"] == call_id for c in message.tool_calls):
            return n, message
    return None


def _writes(tool: Tool | None) -> bool:
    """A harness tool that does more than read, and is not idempotent: it runs in its turn."""
    return tool is not None and tool.spec.side_effects != "read" and not tool.spec.idempotent


@contextlib.asynccontextmanager
async def _turn(runtime: Runtime, step: _Step, call_id: str) -> AsyncIterator[None]:
    """The call runs once the step's earlier writes finished (journaled, so a resume knows);
    when one of them stopped (it paused), the call waits for the resume instead: a LangGraph
    interrupt that asks nothing (:data:`~trellis.harness.runtime.DEFERRED`), or the run's own
    pause without a checkpointer."""
    earlier = step.writes[: step.writes.index(call_id)]
    async with step.turn:
        await step.turn.wait_for(
            lambda: step.stopped is not None or all(w in step.finished for w in earlier)
        )
    if step.stopped is not None:
        if runtime.suspend is not None and runtime.pending is not None:
            runtime.suspend({DEFERRED: True})
        raise step.stopped
    try:
        yield
    except BaseException as exc:
        step.stopped = exc
        raise
    else:
        runtime.replay.record_call(_ran(step.key, call_id), True, stepped=True)
        step.finished.add(call_id)
    finally:
        async with step.turn:
            step.turn.notify_all()


def _ran(step: str, call_id: str) -> str:
    """The journal key saying a call of a model step finished."""
    return content_key("ran", step, call_id)


def _malformed(call: Any) -> str:
    """What is wrong with the arguments of a call the chat model could not parse."""
    problem = arguments_of(call.get("args"))
    return problem if isinstance(problem, str) else str(call.get("error") or "they are invalid")


def _unbroken(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with the arguments of the conversation's malformed calls sent as ``{}``: a
    strict server refuses a history that holds them (the model reads what was wrong in the
    call's answer)."""
    if not any(isinstance(m, AIMessage) and m.invalid_tool_calls for m in request.messages):
        return request
    messages = [
        m.model_copy(
            update={"invalid_tool_calls": [{**c, "args": "{}"} for c in m.invalid_tool_calls]}
        )
        if isinstance(m, AIMessage) and m.invalid_tool_calls
        else m
        for m in request.messages
    ]
    return request.override(messages=messages)


def _paired(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request as it is sent, checked as a provider checks it: each tool result answers a
    call of the assistant message before it. One that does not is never sent (a provider
    refuses the request: Anthropic's "unexpected tool_use_id"): a :class:`ModelError` names the
    step (the model call of the graph's state about to be made) and the call."""
    called: set[str] = set()
    for message in request.messages:
        if isinstance(message, AIMessage):
            calls = [*message.tool_calls, *message.invalid_tool_calls]
            called = {str(c.get("id")) for c in calls if c.get("id")}
        elif not isinstance(message, ToolMessage):
            called = set()
        elif message.tool_call_id not in called:
            made = request.state.get("messages", [])
            step = 1 + sum(isinstance(m, AIMessage) for m in made)
            raise ModelError(
                f"the request of step {step} sends the result of call "
                f"{message.tool_call_id} ({message.name}) without the call: not sent",
                source="langgraph",
                details={"step": step, "tool_call_id": message.tool_call_id},
            )
    return request


def _offered(request: ModelRequest[Any], runtime: Runtime | None) -> ModelRequest[Any]:
    """The request with only the tools the run offers now: a graph's are bound when it is
    built, so a part turned off afterwards (``h.wrap(without=)``, a run's
    ``without=``) would still be offered (a call of it is refused: it is off), and so would a
    tool held back at its stall (``Runtime.offers``), a ``sandbox_exec`` bound beside the
    framework's own shell (``sandbox.gives_exec``), ``ask_user`` in a run that may not ask
    (``Runtime.may_ask``) and the schedule tools and ``list_runs`` in a run working for a
    fired one (``Runtime.fired``, as ``Agent.tools_for`` reads it) — the harness's and the
    graph's own tools of
    the run's set alike; a tool outside the set (the graph's state tools) stays."""
    if runtime is None:
        return request
    now = {**_said_now(runtime, request.tools), **_read_now(request.tools)}
    kept = [now.get(_named(t), t) for t in request.tools if _offers(runtime, t)]
    unchanged = len(kept) == len(request.tools) and not now
    return request if unchanged else request.override(tools=kept)


#: The features of the harness's own tools whose words are the run's (:func:`_said_now`).
BUILT_IN: Final = frozenset({"runs", "ask"})


def _said_now(
    runtime: Runtime, tools: Sequence[BaseTool | dict[str, Any]]
) -> dict[str, BaseTool | dict[str, Any]]:
    """The harness's own tools a graph was built with (``h.harness_tools()``) as the run offers
    them now, by name, where they say more than when they were bound: ``schedule_task`` the
    deployment's default time and shortest repeat, ``ask_user`` the app's own controls — each
    as ``Agent.tools_for`` gives it to every other target (``schedules.schedule_tools``,
    ``ask.for_run``)."""
    bound = {
        t.name: t
        for t in tools
        if isinstance(t, BaseTool) and (t.metadata or {}).get(converted.FEATURE) in BUILT_IN
    }
    if not bound:
        return {}
    run = {t.name: t.spec for t in (*schedule_tools(runtime), ask.for_run(runtime))}
    return {
        name: tool.model_copy(
            update={"description": spec.description, "args_schema": spec.input_schema}
        )
        for name, tool in bound.items()
        if (spec := run.get(name)) is not None and spec.description != tool.description
    }


def _read_now(tools: Sequence[BaseTool | dict[str, Any]]) -> dict[str, BaseTool]:
    """The harness's readers a graph was built with (``h.harness_tools()``: the plain ones) as
    the run offers them now, by name, where they differ: the run's (``results.readers()``,
    as :func:`_readers` offers them), ``query_result`` saving its result as a file in a run
    with no tool that runs code."""
    run = _OFFERED[id(results.readers())]  # none in a run without ``results`` (:func:`_offers`)
    bound = [r for r in _OWN_READERS if any(t is r for t in tools)]
    return {r.name: run[r.name] for r in bound if run.get(r.name, r) is not r}


def _offers(runtime: Runtime, tool: BaseTool | dict[str, Any]) -> bool:
    feature = (getattr(tool, "metadata", None) or {}).get(converted.FEATURE)
    if feature is not None and not runtime.uses(feature):
        return False
    if feature == "ask" and not runtime.asks_with_ask_user:  # as ``Agent.tools_for`` offers it
        return False
    if feature == "runs" and runtime.fired is not None:  # a fired run does its task, no more
        return False
    if feature == "code" and not gives_exec(runtime):  # bound by hand beside a shell of its own
        return False
    return runtime.offers(_named(tool))  # the graph's own tools too: held back at a stall


async def _narrow(
    request: ModelRequest[Any],
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
) -> ModelResponse[Any]:
    """A model call offered only the tools the run offers (:func:`_offered`), the run's note
    (:func:`noted`) sent with the question (:func:`with_question`), the end of the history
    marked when a caching middleware marks the request (:func:`history_marked`), and the day
    it is after the instructions (:func:`_dated`). The run's results are kept as
    ``HarnessTools`` keeps them (:data:`_PAGED`: a table read whole kept for ``query_result``,
    its calls answered by the governed tool node), and the harness's readers offered once one
    is held (:func:`_readers`: a run that holds none is sent nothing more); an earlier turn's
    live result is marked as one, and the question says which (:func:`_stale_noted`)."""
    runtime = current()
    if runtime is not None:
        _PAGED.add(runtime)
        request = _with_readers(runtime, _stale_marked(runtime, noted(request, runtime)))
    skills = runtime.skills_said if runtime is not None else None
    asked = history_marked(
        with_question(_offered(request, runtime), skills, memory=_remembers(runtime))
    )
    return await handler(_skills_in_shell(_dated(_skills_after(asked, skills), runtime), runtime))


#: What the stub of each result Deep Agents saved says of its table (``results.table_said``),
#: by run, path and the table's name: a saved file does not change, so it is parsed once.
_STUB_TABLES: LRU[tuple[str, str, str], str] = LRU(SAID_ONCE)


def _stubs_tabled(runtime: Runtime, request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with Deep Agents' stub of each result it saved in the graph's state saying
    which table its rows are in a query, and its columns, as the harness's own stubs do
    (``results.readable``): ``query_result`` reads it as that table (:func:`_kept_read`), and a
    model not told its name took ``result`` for it in another file's query (the priced pilot's
    ``long-data-02`` on ``ReAct`` with a backend: a failed query, one step more over 80,000
    tokens of results). The request's copy says it, once, never the graph's state — and not
    in a run without ``results`` (``results.used``): Deep Agents' stub is its own."""
    if not results.used():
        return request
    files, tools = _graph_results(request.state, runtime)
    # a copy of a result the run keeps (:func:`_kept_copy`) is that result's table
    whole = _graph_results(request.state)[0]
    copies = {p: k for p in whole.keys() - files.keys() if (k := _kept_copy(runtime, whole[p]))}
    if not files and not copies:
        return request
    with query.graph_results(files, tools):
        named = query.tables(runtime)
    kept: Mapping[str, str] = runtime.replay.journal.results
    messages = list(request.messages)
    for n, m in enumerate(messages):
        if not isinstance(m, ToolMessage) or not isinstance(m.content, str):
            continue
        path = f"{results.PREFIX}/{m.tool_call_id}"
        text = files.get(path) or kept.get(copies.get(path, ""))
        if text is None or not m.content.startswith(results.EVICTED):
            continue
        table = named[copies.get(path, path)]
        said = _STUB_TABLES.setdefault(
            (runtime.run_id, path, table),
            lambda path=path, text=text, table=table: results.table_said(path, text, table),
        )
        coded = _coded(copies.get(path, path), text, m.content)
        if said not in m.content:
            messages[n] = m.model_copy(
                update={"content": results.stub_tabled(m.content, said, coded)}
            )
    return request.override(messages=messages)


def _coded(path: str, text: str, stub: str) -> str | None:
    """What a saved result's ``stub`` says of the file for a run with a shell, as the
    harness's own stubs say it (``results.CODE``: ``path`` there too, :func:`_for_commands`);
    ``None`` for a run without one, a document's text (none of it a table to run code over),
    or a stub that says it already."""
    tool = results.coding_tool()
    if tool is None or query.document(text) not in (None, query.MARKUP):
        return None
    said = results.CODE.format(path=path, tool=tool)
    return None if said in stub else said


#: The harness's tools of a graph built without the harness's middleware (:func:`_harness`), as
#: ``HarnessTools`` offers and runs them.
GIVEN: Final = HarnessTools()


async def _harness(
    request: ModelRequest[Any],
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
) -> ModelResponse[Any]:
    """A model call of a graph built without the harness's middleware offered the run's harness
    tools after the graph's own, by name (:func:`_given`: as ``HarnessTools`` offers them),
    whatever order the run's sources loaded in — as schemas, as the readers are after them once
    a result is held (:func:`_with_readers`: offered later, so at the end): ``create_agent``
    refuses a tool it was not built with, and the governed tool node answers their calls
    (``govern_tool_nodes``). The graph's own middleware sees the request as it would alone."""
    runtime = current()
    if runtime is not None:
        present = {_named(t) for t in request.tools}
        offered = [t for name, t in GIVEN.offered(runtime).items() if name not in present]
        given = sorted((t for t in offered if _given(runtime, t.name)), key=_named)
        if given:
            tools = [convert_to_openai_tool(t) for t in given]
            request = request.override(tools=[*request.tools, *tools])
    return await handler(request)


def _given(runtime: Runtime, name: str) -> bool:
    """Whether the run's graph, built without the harness's middleware (a narrowing copy:
    ``LangGraphAdapter.narrowed``), is given the harness tool ``name`` (:func:`_harness`): one
    the run offers — not a shell beside the graph's own (:func:`_offers`) —, outside a helper's
    work (a Deep Agents sub-agent's graph is its own)."""
    adapter = getattr(getattr(runtime, "agent", None), "adapter", None)
    if getattr(adapter, "narrowed", None) is None or getattr(adapter, "fixed_tools", True):
        return False
    if inside(runtime) is not None:
        return False
    tool = GIVEN.offered(runtime).get(name)
    return tool is not None and _offers(runtime, tool)


def narrowing(graph: Any, node: Callable[..., Any]) -> Any | None:
    """A copy of a ``create_agent`` graph (Deep Agents' too) — ``node`` is its model node's
    async function — whose every model call is offered only the tools the run offers
    (:func:`_offers`: not the parts the run is without, a tool held back at its stall, nor a
    ``sandbox_exec`` bound beside the framework's own shell), or ``None`` when ``node`` is not
    of the shape this LangChain release builds.

    ``create_agent`` composes its middleware's ``awrap_model_call`` into one handler when the
    graph is built; the copy's model node composes the same handlers with :func:`_narrow`
    innermost — what the model is finally offered — as a middleware given to ``create_agent``
    would be, and before it, where the graph has a tool node, the run's harness tools after the
    graph's own (:func:`_harness`), after its own middleware (which sees the request as it
    would alone), its calls of them answered as ``HarnessTools`` answers them. The graph itself
    is left as it is (run outside the harness, it offers every tool); the harness runs graphs
    asynchronously, so only the async model node is changed."""
    code = node.__code__
    if HANDLER not in code.co_freevars:
        _unnarrowed(node.__qualname__)
        return None
    cells = dict(zip(code.co_freevars, node.__closure__ or (), strict=True))
    given = cells[HANDLER].cell_contents
    # the harness's tools where a tool node runs the model's calls: a graph with no tool of its
    # own has none, and a call of a tool it offered would end the run unanswered
    offering = [_harness] if TOOL_NODE in graph.nodes else []
    handler = _chain_async_model_call_handlers(
        [*([given] if given else []), answered_in_full, *offering, _narrow]
    )
    closure = tuple(
        types.CellType(handler) if name == HANDLER else cell for name, cell in cells.items()
    )
    narrowed = types.FunctionType(code, node.__globals__, node.__name__, node.__defaults__, closure)
    narrowed.__kwdefaults__ = node.__kwdefaults__
    narrowed.__qualname__ = node.__qualname__
    model = graph.nodes["model"]
    runnable = copy.copy(model.bound)
    runnable.afunc = narrowed
    return graph.copy({"nodes": {**graph.nodes, "model": model.copy({"bound": runnable})}})


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per node, of the most recent
def _unnarrowed(node: str) -> None:
    """Said when a graph's model node, named as ``create_agent``'s, is not of the shape this
    harness reads (a LangChain release it was not tested with): its tools are not narrowed."""
    log.warning(
        "the graph's model node %s is not of the shape the harness reads (no %s): the run's "
        "tool narrowing is off for it; use the LangChain release trellis-harness pins",
        node,
        HANDLER,
    )


def _named(tool: BaseTool | dict[str, Any]) -> str:
    if isinstance(tool, dict):  # a schema, or a provider's own tool: by its name, else its type
        found = tool.get("function") or tool
        return str(found.get("name") or ("" if "function" in tool else tool.get("type", "")))
    return tool.name


# --------------------------------------------------------------------------- the model call
class ModelHooks(AgentMiddleware):
    """Around every model call: the task kept ahead of a summary (the conversation's leading system
    messages, the pushed memory context among them, and the run's question), the run's
    ``on_error`` hooks for a call that failed, a ``chat`` span with the usage, at most ``timeout``
    seconds (and what is left of the run's time), and the stored ``prompt`` of the gateway
    (``stored("name", **vars)``), pinned for the run: with no variables to fill, on a routed
    model through Bifrost, selected by every call (headers the gateway reads: it prepends it);
    otherwise rendered into the instructions, its other messages before the conversation."""

    def __init__(self, *, timeout: float | None = None, prompt: Stored | None = None) -> None:
        super().__init__()
        if timeout is not None and timeout <= 0:
            raise ConfigurationError("a model timeout is a number of seconds over 0")
        self.timeout = timeout
        self.prompt = prompt
        #: each run's tools in the order they were first offered (:meth:`_in_order`)
        self._order: weakref.WeakKeyDictionary[Runtime, dict[str, int]] = (
            weakref.WeakKeyDictionary()
        )

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """A call whose arguments the chat model could not parse (``invalid_tool_calls``: not
        JSON, not an object) is answered with what was wrong, as a call of the harness's is;
        a step of such calls only asks the model again (LangChain would end the run)."""
        last = state["messages"][-1] if state.get("messages") else None
        if not isinstance(last, AIMessage) or not last.invalid_tool_calls:
            return None
        cut = accounting.at_output_limit(last)  # arguments that stop where the reply did
        told = [
            ToolMessage(
                (CUT_SHORT.format(tool=c.get("name") or "unknown", problem=_malformed(c)))
                if cut
                else not_run(c.get("name") or "unknown", _malformed(c)),
                name=c.get("name") or "unknown",
                tool_call_id=c["id"],
                status="error",
            )
            for c in last.invalid_tool_calls
            if c.get("id")
        ]
        return {"messages": told} | ({} if last.tool_calls else {"jump_to": "model"})

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        runtime = current()
        request = _task_fitted(noted(_unbroken(_offered(request, runtime)), runtime), runtime)
        skills = runtime.skills_said if runtime is not None else None
        request = self._in_order(
            with_question(request, skills, memory=_remembers(runtime)), runtime
        )
        prompt = await self._pinned(runtime)
        if prompt is not None:
            request = self._prompted(request, prompt)
        request = _held_named(runtime, _dated(_skills_after(request, skills), runtime))
        request = _paired(_skills_in_shell(_shell_unsaid(request), runtime))
        name = _model_name(request.model)
        extra = prompt.attributes() if prompt is not None else None
        with model_span(name or "model", lambda: _said(request), extra=extra) as span:
            # in the model's span: the gateway's span of the call joins it. A model name the
            # harness routes (``gateways.routed_chat_model``), on a route that attributes
            # (Bifrost): every call carries the run's dimensions and its ``traceparent``
            if routed(request.model) and route_now().has(Capability.ATTRIBUTION):
                sent = request.model_settings.get("extra_headers") or {}
                headers = {**sent, **gateway_headers()}
                request = request.override(
                    model_settings={**request.model_settings, "extra_headers": headers}
                )
            try:
                async with _limited(runtime, self.timeout):
                    reply = await handler(request)
            except Exception as exc:
                error = model_error(exc, self.timeout)
                if runtime is not None and _retries_itself(request.model):
                    runtime.model_failures += 1  # its client tried again before it failed
                await running().failed("model", error)
                if error is exc:
                    raise
                raise error from exc
            _replied(span, reply)
        # what the model counted of the request it was sent, as sent: a summarization between
        # ``FitWindow`` and here made it smaller than what ``FitWindow`` counted
        _calibrated(name or "", _size(request), reply)
        return reply

    def _in_order(self, request: ModelRequest[Any], runtime: Runtime | None) -> ModelRequest[Any]:
        """The tools in the order the run first offered them — the first call's as it gives
        them (the graph's own first, in its order, the harness's after them by name:
        ``HarnessTools``), each tool offered later (a ``tool_search`` find, a long task's tools)
        after them, in the order given — so a provider's prompt cache, whose prefix the tools
        open, keeps it while the set only grows: a tool offered again returns to its place,
        never moving the others."""
        if runtime is None or len(request.tools) < 2:
            return request
        order = self._order.setdefault(runtime, {})
        for name in (_named(t) for t in request.tools):
            order.setdefault(name, len(order))
        tools = sorted(request.tools, key=lambda t: order[_named(t)])
        same = all(a is b for a, b in zip(tools, request.tools, strict=True))
        return request if same else request.override(tools=tools)

    async def _pinned(self, runtime: Runtime | None) -> ResolvedPrompt | None:
        """The stored prompt's version this run uses: the journal's (a resumed run uses the
        same), else the one the gateway serves now (journaled)."""
        if self.prompt is None:
            return None
        if runtime is None:
            raise ConfigurationError(
                "a stored system_prompt is pinned for a harness run: outside one, render it "
                "yourself (await h.prompt(...))"
            )
        return await runtime.agent.harness.prompts.pin(self.prompt.ref, runtime)

    def _prompted(self, request: ModelRequest[Any], prompt: ResolvedPrompt) -> ModelRequest[Any]:
        assert self.prompt is not None
        pin = prompt.pin()
        if (
            pin is not None
            and not prompt.variables
            and routed(request.model)
            and route_now().has(Capability.PROMPTS)
        ):
            sent = request.model_settings.get("extra_headers", {})
            headers = {**sent, **pin.options().headers()}
            return request.override(
                model_settings={**request.model_settings, "extra_headers": headers}
            )
        rendered = prompt.messages(**self.prompt.values)
        own = [message_text(m.get("content")) for m in rendered if m.get("role") == "system"]
        rest = [m for m in rendered if m.get("role") != "system"]
        system = request.system_message
        text = "\n\n".join(part for part in [*own, system.text if system else ""] if part)
        return request.override(
            system_message=SystemMessage(content=text),
            messages=[*cast(list[AnyMessage], convert_to_messages(rest)), *request.messages],
        )


def _skills_after(request: ModelRequest[Any], skills: str | None) -> ModelRequest[Any]:
    """The request with the run's skills listing (``skills.told``: ``Runtime.skills_said``)
    after its instructions, before the day (:func:`_dated`) — where Deep Agents' own skills
    middleware and Claude Code put theirs, not with the question (:func:`with_question` leaves
    it out of the context it moves there): the user's message is theirs alone, and a plain
    question is not read beside a list of skills. While every skill fits the listing it is the
    same call after call, so a prompt cache keeps it, whatever the question
    (``SkillSet.listed``). Said once; outside a run, or with no skill, as it is."""
    if not skills:
        return request
    system = request.system_message
    if system is not None and skills in system.text:
        return request
    given = system.content if system is not None else ""
    return request.override(system_message=SystemMessage(content=after(given, skills)))


def _dated(request: ModelRequest[Any], runtime: Runtime | None) -> ModelRequest[Any]:
    """The request with the day it is said after its instructions (``schedules.dated``: what
    it is told of schedules, then the day of the run's start, the same for every call of the
    run), so the instructions before it are
    the same from day to day, as a prompt cache keeps them — instructions given as content
    blocks keep their blocks, the day one more after them, set apart (:func:`after`).
    Said once (a graph given ``ModelHooks`` alone is run through :func:`_narrow` too). Outside
    a run, as it is."""
    if runtime is None:
        return request
    system, day = request.system_message, schedules.dated(runtime)
    if system is not None and system.text.endswith(day):
        return request
    given = system.content if system is not None else ""
    return request.override(system_message=SystemMessage(content=after(given, day)))


#: Deep Agents' heading, in the instructions of a graph whose ``execute`` is active, of the
#: routes of its ``CompositeBackend`` it says the shell cannot reach, one ``- `<prefix>``` line
#: each after it (its ``FilesystemMiddleware``: every route, unless the shell is its own
#: ``LocalShellBackend`` and the route a ``FilesystemBackend``); the line naming the run's
#: skills route there (:func:`_skills_in_shell`); and the title of the section it ends.
UNREACHABLE: Final = "Virtual mounts without a host path mapping (not accessible from the shell):"
SKILLS_UNREACHABLE: Final = f"- `{SKILLS_ROOT}`"
SHELL_PATHS: Final = "## Shell paths vs. virtual paths"
#: Deep Agents' whole section on shell paths, the blank lines before it: from its title to its
#: text's last line, and the lists of its routes after it (each a line ending in ``:`` and its
#: ``- `` lines).
SHELL_SECTION: Final = re.compile(
    rf"\n*{re.escape(SHELL_PATHS)}\n.*?"
    + re.escape(
        "Do not assume that a path returned by a file tool can be used directly in a shell command."
    )
    + r"(?:\n\n[^\n]*:(?:\n- `[^\n]*)+)*",
    re.DOTALL,
)


def _shell_unsaid(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request of a Deep Agents graph that offers no ``execute`` without Deep Agents'
    section on shell paths (:data:`SHELL_SECTION`), which names it: Deep Agents says it where
    it is given ``execute``, and the harness may take ``execute`` out after it (commands off,
    held back to fit the window). As it is where ``execute`` is offered or nothing says it."""
    system = request.system_message
    if system is None or any(_named(t) == EXECUTE for t in request.tools):
        return request
    content = _texts(system.content, lambda text: SHELL_SECTION.sub("", text, count=1))
    if content is system.content:
        return request
    return request.override(system_message=system.model_copy(update={"content": content}))


def _skills_in_shell(request: ModelRequest[Any], runtime: Runtime | None) -> ModelRequest[Any]:
    """The request of a Deep Agents graph whose ``execute`` runs on the harness's shell
    (``CodeBackend``, the run's sandbox), sent without the lines of Deep Agents' list of the
    routes the shell cannot reach (:data:`UNREACHABLE`) that it does reach — the rest of what
    it says as it says it (the graph's state, ``/``, is out of reach): a route to the run's
    skills (``deep_agent(skills=)``: the harness writes a skill there, where the command runs,
    before it runs: ``SandboxSource.with_skills``), and one to the shell's own working folder
    (``CodeBackend.routed``). With a skills route, ``execute`` also says where a
    skill's files are for a command (``skills.FOR_COMMANDS``). Said once (a graph given
    ``ModelHooks`` alone is run through :func:`_narrow` too). Outside a run, or on any other
    backend, as it is."""
    tool = next((t for t in request.tools if isinstance(t, BaseTool) and t.name == EXECUTE), None)
    backend = files_backend(tool) if tool is not None else None
    if runtime is None or tool is None or backend is None or not _on_our_shell(backend):
        return request
    skills = serves_skills(backend.routes.get(SKILLS_ROOT))
    folders = {f"- `{p}`" for p, b in backend.routes.items() if getattr(b, "trellis_folder", 0)}
    system = request.system_message
    content = _reachable(system.content, folders, skills) if system is not None else None
    if system is not None and content is not system.content:
        request = request.override(system_message=system.model_copy(update={"content": content}))
    return _skill_files_said(request, tool) if skills else request


def _skill_files_said(request: ModelRequest[Any], tool: BaseTool) -> ModelRequest[Any]:
    """``request`` with ``tool`` (``execute``) saying where a skill's files are for a command
    (``skills.FOR_COMMANDS``) — as it is where it says so already."""
    if FOR_COMMANDS in tool.description:
        return request
    said = tool.model_copy(update={"description": f"{tool.description}\n\n{FOR_COMMANDS}"})
    return request.override(tools=[said if t is tool else t for t in request.tools])


def _on_our_shell(backend: Any) -> bool:
    """Whether ``backend`` is a ``CompositeBackend`` whose commands run on the harness's shell
    (its default ``CodeBackend``, or the run's ``SandboxBackend``)."""
    from deepagents.backends import CompositeBackend  # noqa: PLC0415 - an extra

    if not isinstance(backend, CompositeBackend):
        return False
    shell = backend.default
    return bool(getattr(shell, DEFAULT_CODE, False) or getattr(shell, "trellis_sandbox", False))


def _reachable(content: Any, folders: Collection[str], skills: bool) -> Any:
    """``content`` (a text, or content blocks: each text block's text) without the lines of
    the routes the shell reaches in Deep Agents' list (:func:`_unlisted`), and without a block
    that held nothing else (Deep Agents adds its section as a block of its own, and a provider
    refuses an empty one); ``content`` itself where nothing is taken out."""
    return _texts(content, lambda text: _unlisted(text, folders, skills))


def _texts(content: Any, edit: Callable[[str], str]) -> Any:
    """``content`` (a text, or content blocks: each text block's text) edited by ``edit``,
    without a block it left empty (a provider refuses an empty one); ``content`` itself where
    nothing is changed."""
    if isinstance(content, str):
        return edit(content)
    read = [
        {**b, "text": edit(b["text"])} if isinstance(b, dict) and b.get("type") == "text" else b
        for b in content
    ]
    blocks = [b for b, was in zip(read, content, strict=True) if b == was or b["text"]]
    return content if blocks == content else blocks


def _unlisted(text: str, folders: Collection[str], skills: bool) -> str:
    """``text`` with the lines of the routes the shell reaches — the working folder's
    (``folders``), the skills route's (``skills``) — taken out of the list after
    :data:`UNREACHABLE`, and the heading with the blank line before it where no route is left;
    where every route listed was the working folder's, Deep Agents' whole section
    (:data:`SHELL_PATHS`), which it added for them alone."""
    lines = text.split("\n")
    if UNREACHABLE not in lines:
        return text
    head = lines.index(UNREACHABLE)
    end = head + 1
    while end < len(lines) and lines[end].startswith("- `"):
        end += 1
    reached = {*folders, *([SKILLS_UNREACHABLE] if skills else [])}
    given = lines[head + 1 : end]
    listed = [line for line in given if line not in reached]
    if len(listed) == len(given):
        return text
    if all(line in folders for line in given) and SHELL_PATHS in lines[:head]:
        head = head - lines[:head][::-1].index(SHELL_PATHS) - 1
    # a heading left with no route goes, and the blank line Deep Agents puts before it where
    # there is one — never a line of text
    blank = head > 0 and not lines[head - 1]
    kept = [*lines[:head], UNREACHABLE, *listed] if listed else lines[: head - blank]
    return "\n".join([*kept, *lines[end:]])


def _with_task(request: ModelRequest[Any], runtime: Runtime | None) -> ModelRequest[Any]:
    """The request with the task kept ahead of a summary: a summarization middleware (Deep
    Agents', LangChain's) replaces the older turns by a summary, the run's task and its pushed
    memory context among them — the conversation's leading system messages and the run's
    question (its last user message not steered into it: earlier turns replayed before it are
    the summary's) are put back before it; where the summary took them out of the graph's
    state too (LangChain's removes what it summarized), the run's own (:func:`_asked_again`)."""
    messages = request.messages
    if not messages or not _summary(messages[0]):
        return request
    # a summary kept in the state (LangChain's) ends what is looked at
    state = list(itertools.takewhile(lambda m: not _summary(m), request.state.get("messages", [])))
    asked = next(
        (m for m in reversed(state) if typed(m) and STEERED not in m.response_metadata),
        None,
    )
    if asked is None:
        again = _asked_again(messages, runtime)
        return request if again is None else request.override(messages=[again, *messages])
    # the conversation's leading system messages: the run's note first, as the state held it
    # where it was given in the input (:func:`noted`)
    note = _note(runtime)
    lead = [*([note] if note else []), *itertools.takewhile(_led, state)]
    sent = {m.id for m in messages if m.id is not None}
    kept = [m for m in [*lead, asked] if m.id is None or m.id not in sent]
    return request.override(messages=[*kept, *messages]) if kept else request


def _task_fitted(request: ModelRequest[Any], runtime: Runtime | None) -> ModelRequest[Any]:
    """The request with the task kept ahead of a summary (:func:`_with_task`), what it puts back
    after the window's fit fitted with it (:data:`_FIT`)."""
    put = _with_task(request, runtime)
    fit = _FIT.get()
    return put if put is request or fit is None else fit(put)


def _led(message: BaseMessage) -> bool:
    """Whether ``message`` is a system message of the graph's own (not a note a checkpoint
    kept from before: :func:`noted`)."""
    return isinstance(message, SystemMessage) and message.id != CONTEXT_MESSAGE_ID


def _asked_again(messages: Sequence[BaseMessage], runtime: Runtime | None) -> HumanMessage | None:
    """The run's question as its turn asked it — the context pushed with it marked off ahead
    of it (``history.marked``), screened as the graph screens the user's message —
    for a request whose summary left neither in the graph's state; ``None`` with no run, no
    question, or one the request still sends."""
    if runtime is None or not runtime.task:
        return None
    if any(isinstance(m, HumanMessage) and runtime.task in m.text for m in messages):
        return None
    said: list[str | dict[str, Any]] = [{"type": "text", "text": runtime.task}]
    context, after_it = _said_after(runtime.pushed_context or "")
    context = apart(context, runtime.skills_said)  # after the instructions: _skills_after
    if after_it:  # after the question, as a thread the framework keeps is told it
        said = [{"type": "text", "text": functools.reduce(noted_after, after_it, runtime.task)}]
    if context:
        told = marked(screened(runtime.agent.target, context), memory=_remembers(runtime))
        said.insert(0, {"type": "text", "text": told})
    return HumanMessage(content=said)


#: Each run's per-turn note as its graph's model calls are sent it (:func:`noted`): the run's
#: pushed context, screened once, and the message made of it.
_NOTES: weakref.WeakKeyDictionary[Runtime, tuple[str, SystemMessage]] = weakref.WeakKeyDictionary()


#: The run's note as the window's fit (:class:`FitWindow`) sent it, for the model call under
#: way: what the stack after it sends of the note (:func:`_note`), never the note whole again.
_FITTED_NOTE: ContextVar[SystemMessage | None] = ContextVar("trellis_fitted_note", default=None)
#: The window's fit (:class:`FitWindow`) of the model call under way, to its budget: what the
#: stack after it puts back once a summary is made (:func:`_with_task`) is fitted with it.
_FIT: ContextVar[Callable[[ModelRequest[Any]], ModelRequest[Any]] | None] = ContextVar(
    "trellis_fit", default=None
)


def _note(runtime: Runtime | None) -> SystemMessage | None:
    """The run's per-turn note (``Runtime.pushed_context``: memory's context, or with memory off
    what the harness says of the conversation) as the system message
    :data:`CONTEXT_MESSAGE_ID`, for a graph whose model calls the harness makes
    (``LangGraphAdapter.notes_per_call``: ``HarnessTools``, the narrowing copy), which is never
    given it in its input: its checkpointer keeps what it keeps alone. Screened as the graph
    screens the user's message (``langgraph.screened``), once a run. ``None`` outside a run, in
    a helper's work (a Deep Agents sub-agent is given its own: ``bridges.helpers``), with no
    note, for any other graph (its input carries the note), and in a rewound run
    (``Agent.rewind``): it continues its checkpoint as LangGraph's time travel does, asked
    nothing new — its question was asked in the run it was rewound from, and a note made now
    would say that run's pause waits and its question was an earlier turn."""
    adapter = getattr(getattr(runtime, "agent", None), "adapter", None)
    if runtime is None or not getattr(adapter, "notes_per_call", False):
        return None
    context = runtime.pushed_context
    if not context or runtime.rewound_from is not None or inside(runtime) is not None:
        return None
    found = _NOTES.get(runtime)
    if found is None or found[0] != context:
        text = screened(runtime.agent.target, context)
        found = _NOTES[runtime] = (context, SystemMessage(content=text, id=CONTEXT_MESSAGE_ID))
    runtime.context_read = True  # it reaches the model: not said to reach nothing
    return _FITTED_NOTE.get() or found[1]


def noted(request: ModelRequest[Any], runtime: Runtime | None) -> ModelRequest[Any]:
    """The request with the run's note (:func:`_note`) ahead of the conversation, where a graph's
    input once put it in the graph's state (:func:`with_question` then sends it with the
    question) — one a checkpoint kept from before is left out, never sent. A request that
    starts with a summary is sent none here: the summary took the older turns' place, as it
    took the note's from the state, and the run's task is put back ahead of it with the note
    (:func:`_with_task`). The request as it is for a graph the note is not sent so."""
    note = _note(runtime)
    if note is None:
        return request
    messages = [m for m in request.messages if m.id != CONTEXT_MESSAGE_ID]
    if not (messages and _summary(messages[0])):
        messages.insert(0, note)
    if len(messages) == len(request.messages) and all(
        a is b for a, b in zip(messages, request.messages, strict=True)
    ):
        return request
    return request.override(messages=messages)


def with_question(
    request: ModelRequest[Any], skills: str | None = None, *, memory: bool = True
) -> ModelRequest[Any]:
    """The request with the pushed context (the system message
    :data:`~trellis.harness.adapters.langgraph.CONTEXT_MESSAGE_ID`) sent as the first part of this
    turn's question rather than ahead of the history. It is new for every question, and a provider's
    prompt cache keeps only what a request shares with an earlier one from its start: so the next
    turn's request repeats this one's history as it was sent (audit K1). It is a part of the user's
    message, never a system message after the first: some providers refuse one there. Only the
    request changes; the conversation the graph keeps does not. The question is the latest user
    message the graph's state holds (a spent budget's last word is not). The context is marked off
    (``history.marked``: as memory's only with ``memory``): after a long one, a model read the
    question as one more saved note. A cache that keeps only what a request marks keeps the history
    too (:func:`history_marked`). The run's skills listing (``skills``: ``Runtime.skills_said``) is
    not moved with it: it is said after the instructions (:func:`_skills_after`), and a context that
    held nothing else leaves the question as the user asked it. A question this call's request sends
    with the note already (a handler before this one sent it: ``ModelHooks`` in a graph the harness
    runs a copy of, :func:`_narrow` after it) is sent it once (:func:`_sent_with_note`)."""
    messages = list(request.messages)
    at = next(
        (
            n
            for n, m in enumerate(messages)
            if isinstance(m, SystemMessage) and m.id == CONTEXT_MESSAGE_ID
        ),
        None,
    )
    if at is None:
        return request
    kept = {m.id for m in request.state.get("messages", []) if m.id is not None}
    asked = next(
        (
            n
            for n in range(len(messages) - 1, at, -1)
            if typed(messages[n]) and messages[n].id in kept
        ),
        None,
    )
    if asked is None:
        return request
    question = messages[asked]
    if _sent_with_note(question, request.state):
        del messages[at]
        return request.override(messages=messages)
    # the freshness note of a replayed window after the question, as a thread the framework
    # keeps is told it (:func:`_stale_noted`), not in the context before it
    context, after_it = _said_after(messages[at].text)
    context = apart(context, skills)
    del messages[at]
    if not context and not after_it:
        return request.override(messages=messages)
    content = functools.reduce(noted_after, after_it, question.content)
    said = content if isinstance(content, list) else [{"type": "text", "text": content}]
    told = [
        *([{"type": "text", "text": marked(context, memory=memory)}] if context else []),
        *said,
    ]
    messages[asked - 1] = question.model_copy(update={"content": told})
    return request.override(messages=messages)


def _said_after(context: str) -> tuple[str, list[str]]:
    """``context`` without what is said after the question, and that: its freshness note
    (``snapshots.parted``), and the call a person answered about (``resumed.parted``)."""
    context, told = resumed.parted(context)
    context, note = snapshots.parted(context)
    return context, [said for said in (note, told) if said is not None]


def _remembers(runtime: Runtime | None) -> bool:
    """Whether ``runtime`` has memory: the note sent with its question is marked memory's
    (``history.marked``) only then."""
    return runtime is not None and runtime.run_memory is not None


def _sent_with_note(question: BaseMessage, state: Mapping[str, Any]) -> bool:
    """Whether this model call's copy of ``question`` begins with the run's note, which the
    question the graph keeps (``state``) does not: a handler before this one sent the note with
    it (:func:`with_question`)."""
    parts = question.content if isinstance(question.content, list) else []
    first = parts[0] if parts else None
    if not (isinstance(first, dict) and str(first.get("text", "")).startswith(MARKED_HEADS)):
        return False
    kept = next((m for m in state.get("messages", []) if m.id == question.id), None)
    return kept is not None and kept.content != question.content


def history_marked(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with the answer that ends the history — just before the latest question the
    graph's state holds (a spent budget's last word is not one), the end of what the next
    turn repeats — given the request's cache breakpoint, for a cache that keeps only what a
    request marks (Anthropic's: a prompt-caching middleware sets the request's
    ``cache_control``, :class:`PromptCache`); the request as it is without one."""
    marker = request.model_settings.get("cache_control")
    if not marker:
        return request
    messages = list(request.messages)
    kept = {m.id for m in request.state.get("messages", []) if m.id is not None}
    asked = next(
        (
            n
            for n in range(len(messages) - 1, 0, -1)
            if typed(messages[n]) and messages[n].id in kept
        ),
        None,
    )
    if asked is None:
        return request
    answer = _answer_marked(messages[asked - 1], marker)
    if answer is messages[asked - 1]:
        return request
    messages[asked - 1] = answer
    return request.override(messages=messages)


class PromptCache(AgentMiddleware):
    """Anthropic's prompt cache for every Anthropic chat model, however it is given: a
    ``ChatAnthropic``, or a model name the harness routes (``gateways.routed_chat_model``) whose
    route makes one of it now (the provider's own SDK). LangChain's
    ``AnthropicPromptCachingMiddleware`` (``native``: the one given to ``ReAct``, else its
    defaults) decides on the chat model the call is made with and marks what it marks — the
    tools, the instructions, the request's own breakpoint — and the answer that ends a history
    the harness replays gets the same mark (:func:`history_marked`; the model's own answer in
    a graph's thread is sent as it gave it): 4 breakpoints, Anthropic's most. Any
    other chat model's request is sent as it was. Named as LangChain's, it stands in Deep
    Agents' place for it (Deep Agents replaces a middleware of the same name), last of what
    changes the request."""

    def __init__(self, native: AgentMiddleware | None = None) -> None:
        super().__init__()
        if native is None:
            from langchain_anthropic.middleware import (  # noqa: PLC0415 - Deep Agents' own
                AnthropicPromptCachingMiddleware,
            )

            native = AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")
        self.native = native

    @property
    def name(self) -> str:
        return CACHING

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelCallResult[Any]:
        given = request.model
        # what comes after it — the model call, and Deep Agents' memory, which marks its own
        # block only for a chat model it knows as Anthropic's — is handed the routed name's
        # model of this call (the route chosen once: the gateway's headers are on already)
        made = cast(Any, given).resolved() if routed(given) else given

        async def sent(marked: ModelRequest[Any]) -> ModelResponse[Any]:
            return await handler(history_marked(marked).override(model=made))

        return await self.native.awrap_model_call(request.override(model=made), sent)


#: The name of LangChain's Anthropic prompt-caching middleware, which :class:`PromptCache` has.
CACHING: Final = "AnthropicPromptCachingMiddleware"


def prompt_cache(given: Sequence[Any]) -> tuple[PromptCache, list[Any]]:
    """The :class:`PromptCache` a graph is built with — around LangChain's caching middleware
    among ``given``, its settings kept, else around its defaults — and the rest of ``given``."""
    own = [m for m in given if m.name == CACHING]
    rest = [m for m in given if m.name != CACHING]
    return PromptCache(own[0] if own else None), rest


def _answer_marked(answer: AnyMessage, marker: Any) -> AnyMessage:
    """The answer that ends the history with a cache breakpoint (``marker``) on its last text
    part; any other message (a call, a result) as it is, and so is an answer that has one.
    So is an answer the model itself gave in this thread (a graph's own checkpointer keeps it,
    with its usage): Anthropic holds a model's own earlier turns to what it produced (its
    thinking stays valid only in that conversation), and marking one measurably changed the
    answers after it — the request's own breakpoint caches that thread anyway. What is marked
    is a history the harness replays (memory's window)."""
    if not isinstance(answer, AIMessage) or answer.tool_calls or answer.usage_metadata:
        return answer
    content = answer.content
    parts: list[Any] = (
        list(content) if isinstance(content, list) else [{"type": "text", "text": content}]
    )
    texts = [
        n
        for n, p in enumerate(parts)
        if isinstance(p, dict) and p.get("type") == "text" and p.get("text")
    ]
    if not texts or any(isinstance(p, dict) and "cache_control" in p for p in parts):
        return answer
    parts[texts[-1]] = {**parts[texts[-1]], "cache_control": marker}
    return answer.model_copy(update={"content": parts})


def typed(message: Any) -> bool:
    """Whether ``message`` is one the user sent: a human message the harness or a framework did
    not add (``adapters.langgraph.notified``: a background task's update, a summary of earlier
    turns) — or a run's input marked as its question (``adapters.langgraph.ASKED``: a
    notification run's). The turn's question is the last such message, never a notification
    after it."""
    return isinstance(message, HumanMessage) and (
        ASKED in message.response_metadata or notified(message) is None
    )


def _summary(message: BaseMessage) -> bool:
    return isinstance(message, HumanMessage) and (
        message.additional_kwargs.get("lc_source") == "summarization"
    )


@contextlib.asynccontextmanager
async def _limited(runtime: Runtime | None, seconds: float | None) -> AsyncIterator[None]:
    """At most ``seconds`` and what is left of the run's time."""
    left = runtime.remaining() if runtime is not None else None
    bounds = [s for s in (seconds, left) if s is not None]
    limit = min(bounds) if bounds else None
    if runtime is None:
        async with asyncio.timeout(limit):
            yield
        return
    async with runtime.limited(limit):
        yield


def _retries_itself(model: Any) -> bool:
    """Whether a chat model's own client tries a failed request again: LangChain's chat
    models' ``max_retries`` (unset: the provider SDK's default, which retries). A model the
    harness routes sets none (the gateway retries), and its failure is the run's to retry."""
    return hasattr(model, "max_retries") and model.max_retries != 0


def model_error(exc: Exception, timeout: float | None = None) -> Exception:
    """A failed model call as the harness reports it: out of time, or the openai client's
    error, as a :class:`ModelError` that says whether a retry may pass (no answer, a timeout,
    or a status in bifrost-sdk's ``RETRYABLE``, the set the gateway client and the memory
    service retry on); anything else as it is."""
    if isinstance(exc, TimeoutError):
        within = "" if timeout is None else f" within {timeout:g}s"
        return ModelTimeout(
            f"the model did not answer{within}: the step stalled",
            source="langgraph",
            details={} if timeout is None else {"seconds": timeout},
        )
    try:
        import openai  # noqa: PLC0415 - the model client of the react extra
    except ImportError:  # pragma: no cover - the react extra installs it
        return exc
    if isinstance(exc, openai.APIConnectionError):  # a timeout is one
        return ModelError(f"the model call failed: {exc}", source="langgraph", retryable=True)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        retryable = status in RETRYABLE  # bifrost-sdk's: the one set every model call retries on
        return ModelError(
            f"the model call failed ({status}): {exc.message}",
            source="langgraph",
            retryable=retryable,
            details={"status": status},
        )
    return exc


def _model_name(model: Any) -> str | None:
    for attribute in ("model_name", "model"):
        name = getattr(model, attribute, None)
        if isinstance(name, str) and name:
            return name
    return None


def _said(request: ModelRequest[Any]) -> list[dict[str, Any]]:
    """The call's messages as a span keeps them: structured (the redactor walks them)."""
    system = [request.system_message] if request.system_message is not None else []
    return [_spoken(m) for m in [*system, *request.messages]]


def _spoken(message: BaseMessage) -> dict[str, Any]:
    said: dict[str, Any] = {"role": message.type, "content": message.content}
    if isinstance(message, AIMessage) and message.tool_calls:
        said["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in message.tool_calls]
    return said


def _replied(span: Any, reply: ModelResponse[Any]) -> None:
    message = _ai(reply)
    if message is None:
        return
    metadata = message.response_metadata or {}
    counts: dict[str, Any] = dict(message.usage_metadata or {})
    details = counts.get("input_token_details") or {}
    reason = metadata.get("finish_reason")
    usage(
        span,
        model=metadata.get("model_name"),
        input_tokens=counts.get("input_tokens"),
        output_tokens=counts.get("output_tokens"),
        finish_reasons=[reason] if isinstance(reason, str) else [],
        cached_tokens=details.get("cache_read"),
        written_tokens=budget.cache_written(details)[0],
        cost=budget.gateway_cost(metadata),
    )
    span_output(span, message.text or _spoken(message).get("tool_calls"))


def _ai(reply: ModelResponse[Any]) -> AIMessage | None:
    return next((m for m in reversed(reply.result) if isinstance(m, AIMessage)), None)


# --------------------------------------------------------------------------- limits
def step_limit(
    max_steps: int = MAX_STEPS, *, scoped: bool = False
) -> AgentMiddleware[Any, Any, Any]:
    """At most ``max_steps`` model calls that may call tools, then one that answers
    (:class:`AnswerAtLimit`). ``scoped``: counted per thread (a ``ReAct`` graph's thread is its run,
    so a resume keeps the count), else per invocation (``middleware()`` in a graph whose thread
    outlives a run)."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ConfigurationError("max_steps is a number of model calls from 1")
    return AnswerAtLimit(max_steps, scoped=scoped)


class AnswerAtLimit(ModelCallLimitMiddleware):
    """LangChain's own ``ModelCallLimitMiddleware`` counting the model calls, which after
    ``max_steps`` of them makes one more — the model told the limit is reached
    (``budget.LIMIT``) and offered no tool, as :class:`StallGuard` does on a stall
    (:func:`_answer_now`) — so the run ends with an answer saying what was found and what is
    left, not LangChain's "Model call limits exceeded" message. A model turn asked for after
    that answer (a background task's outcome, after a final answer: Deep Agents' async
    sub-agents, the harness's own tasks) counts as any call, and past the limit it is not made:
    the run ends with the answer it has, where LangChain's limit, one call past ``max_steps``,
    would put its message in the answer's place. Named as LangChain's (a ``ReAct(middleware=)``
    of that name is refused, naming ``max_steps=``). The limit is the run's budget of steps
    (``Runtime.budget_spent``), so the run ends ``PARTIAL``, as at every framework's own limit; a
    sub-agent's is its own: its answer goes to the run, which goes on."""

    def __init__(self, max_steps: int, *, scoped: bool) -> None:
        self.max_steps = max_steps
        self.counted = "thread_model_call_count" if scoped else "run_model_call_count"
        limit = {"thread_limit" if scoped else "run_limit": max_steps + 1}
        super().__init__(exit_behavior="end", **limit)

    @property
    def name(self) -> str:
        return ModelCallLimitMiddleware.__name__

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if state.get(self.counted, 0) <= self.max_steps:
            return None
        return {"jump_to": "end", **_unread(state)}

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        if request.state.get(self.counted, 0) < self.max_steps:
            return await handler(request)
        reply = await _answer_now(
            request,
            handler,
            budget.LIMIT.format(limit=self.max_steps),
            STEP_STOPPED.format(limit=self.max_steps),
            warning="step_limit",
        )
        runtime = current()
        if runtime is not None and inside(runtime) is None:
            runtime.budget_spent = STEPS_SPENT.format(limit=self.max_steps)
        return reply


def _unread(state: Mapping[str, Any]) -> dict[str, Any]:
    """The background tasks' outcomes read after the final answer (Deep Agents' async
    sub-agents' notifications) for a model turn the step limit does not make: not read after
    all — their notifications leave the turn, and their tasks' records say they still work, so
    the conversation's next turn reads and tells them again."""
    messages = state.get("messages") or []
    answered = max((n for n, m in enumerate(messages) if isinstance(m, AIMessage)), default=-1)
    told = [
        m
        for m in messages[answered + 1 :]
        if (notified(m) or {}).get("source") == task_tools.SOURCE
    ]
    if not told:
        return {}
    tasks = state.get("async_tasks") or {}
    ids = {str(((notified(m) or {}).get("data") or {}).get("task_id")) for m in told}
    return {
        "messages": [RemoveMessage(id=str(m.id)) for m in told],
        "async_tasks": {t: {**tasks[t], "status": "running"} for t in ids if t in tasks},
    }


class StallGuard(AgentMiddleware):
    """A run that goes nowhere ends with one answer: the same call with the same arguments in
    ``max_repeats`` consecutive steps (before it runs again), or :data:`ERROR_STREAK`
    consecutive steps in which every call failed (a malformed one among them) and a failure
    was met again (:func:`_failing`), or a reply cut at the model's output limit with no answer
    (:func:`answered_in_full`). The model is told so (``bridge.STALLED``, :data:`FAILING`,
    ``budget.CUT_OFF``) and called once more, offered no tool (:func:`no_tool`), so the
    user is told what went wrong; no answer then stops the run (``ModelError``)."""

    def __init__(self, max_repeats: int = MAX_REPEATS) -> None:
        super().__init__()
        if max_repeats < 2:
            raise ConfigurationError("max_repeats is a number of steps from 2")
        self.max_repeats = max_repeats

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        handler = functools.partial(_first_if_refused, handler)
        history = request.state.get("messages", [])
        failing = _failing(history)
        if failing >= ERROR_STREAK:
            return await _answer_now(
                request,
                handler,
                FAILING.format(steps=failing),
                f"stopped: every tool call failed in {failing} consecutive steps",
            )
        reply = await answered_in_full(request, handler)
        message = _ai(reply)
        if message is not None and message.tool_calls:
            # a stall needs only the latest steps: no more than max_repeats - 1 are looked at
            steps = list(itertools.islice(_steps(history), self.max_repeats - 1))
            for call in message.tool_calls:
                key = _call_key(call)
                streak = 1
                for earlier in steps:
                    if key not in earlier:
                        break
                    streak += 1
                if streak >= self.max_repeats:
                    stopped = (
                        f"stopped: the model called {call['name']!r} with the same arguments "
                        f"{streak} times in a row (a stall)"
                    )
                    others = _elsewhere(request, history, call, self.max_repeats)
                    if others is not None:
                        told = STALLED_ELSEWHERE.format(tool=call["name"], times=streak)
                        return await _answer_elsewhere(others, handler, told, stopped, call["name"])
                    told = bridge.STALLED.format(tool=call["name"], times=streak)
                    return await _answer_now(request, handler, told, stopped)
        return await figures_checked(request, handler, reply)


#: The tools a figure is computed with: the harness's exact query over kept rows, and a shell.
COMPUTES: Final = frozenset({query.QUERY_RESULT, EXECUTE, "sandbox_exec"})
#: What a model whose answer states figures nothing it was given holds is told, once a run.
FIGURES: Final = (
    "Before this answer is sent: {figures} in it {verb} in no tool result and no earlier "
    "message of this conversation. A figure worked out by hand is often wrong. Compute "
    "{them} with a tool ({tools}) and give the whole answer again with what the tool "
    "returns, or give the answer without a figure you cannot compute. Keep the first "
    "answer's format and all of its content: a table stays a table, every row and line kept."
)


async def figures_checked(
    request: ModelRequest[Any],
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    reply: ModelResponse[Any],
) -> ModelResponse[Any]:
    """``reply`` — or, when it is an answer stating figures that no message of its request
    holds (``figures.unbacked``: worked out in the model's head, the commonest wrong figure of
    a follow-up), the model's reply to being told which (:data:`FIGURES`), with its tools: it
    computes them (the run goes on with its calls) or answers again. Once a run
    (``Runtime.figures_checked``), where a tool that computes is offered (:data:`COMPUTES`) and
    the run checks its answers (``without=["grounding"]`` turns it off); a reply with neither
    an answer nor a call leaves the first answer the run's. The model's next answer that
    states the figures sent back again, unchanged, leaves the first answer the run's, as it
    was (:func:`_agreed`): only a changed figure replaces it."""
    runtime = current()
    message = _ai(reply)
    if runtime is None or message is None or message.tool_calls or not message.text:
        return reply
    if runtime.figures_checked:
        return _agreed(runtime, reply, str(message.text))
    tools = sorted(name for t in request.tools if (name := _named(t)) in COMPUTES)
    if not _shelled(runtime):  # the harness's own shell, listed and off in this run
        tools = [name for name in tools if name == query.QUERY_RESULT]
    if not tools or not runtime.uses("grounding") or request.response_format is not None:
        return reply
    sent = [request.system_message, *request.messages]
    given = "\n".join(_as_text(m.content) for m in sent if m is not None)
    found = figures.unbacked(str(message.text), given)
    if not found:
        return reply
    runtime.figures_checked = True
    runtime.figures_sent_back = (reply, found)
    told = FIGURES.format(
        figures=", ".join(found),
        verb="is" if len(found) == 1 else "are",
        them="it" if len(found) == 1 else "them",
        tools=", ".join(tools),
    )
    asked = request.override(messages=[*request.messages, message, HumanMessage(content=told)])
    again = await handler(asked)
    answer = _ai(again)
    if answer is None or not (answer.tool_calls or answer.text):
        runtime.figures_sent_back = None
        return reply
    _warned("figures", f"asked again: {len(found)} figure(s) of the answer had no source")
    # it computes them (its next answer is compared), or answers again
    return again if answer.tool_calls else _agreed(runtime, again, str(answer.text))


#: What a run whose model was refused after its answer was sent back for its figures says (a
#: warning: the first answer is the run's).
REFUSED_AFTER: Final = (
    "the provider refused the model's reply after its answer was sent back for its figures: "
    "the first answer is the run's, its figures unchecked"
)


async def _first_if_refused(
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    request: ModelRequest[Any],
) -> ModelResponse[Any]:
    """The model's reply to ``request`` — or, while the run holds an answer sent back for its
    figures (``Runtime.figures_sent_back``), that answer, as it was, when the provider refuses
    the reply (a refusal block: Deep Agents' ``ModelRefusalMiddleware`` raises it as
    ``ModelRefusalError``, a ``create_agent`` graph returns it with what was streamed before),
    said so (:data:`REFUSED_AFTER`, a ``refused`` warning). The check is the harness's: the run
    it sent back ended with no answer, or with the fragment refused."""
    runtime = current()
    try:
        reply = await handler(request)
    except ModelRefusalError:
        if runtime is None or runtime.figures_sent_back is None:
            raise
    else:
        message = _ai(reply)
        if runtime is None or runtime.figures_sent_back is None or message is None:
            return reply
        if not any(block["type"] == "refusal" for block in message.content_blocks):
            return reply
    (first, _), runtime.figures_sent_back = runtime.figures_sent_back, None
    _warned("refused", REFUSED_AFTER)
    return first


def _agreed(runtime: Runtime, reply: ModelResponse[Any], text: str) -> ModelResponse[Any]:
    """``reply``, the model's answer after its first was sent back for its figures
    (``Runtime.figures_sent_back``) — or that first answer, as it was, when ``text`` states
    each of those figures again (``figures.restated``) and no figure the first does not
    (``figures.stated``): the check agreed, and a correct answer is not replaced (its format,
    a table, kept). A figure ``text`` changed, flagged or not, makes ``reply`` the run's."""
    sent_back, runtime.figures_sent_back = runtime.figures_sent_back, None
    if sent_back is None:
        return reply
    first, found = sent_back
    answer = _ai(first)
    assert answer is not None  # an answer: it was sent back
    if not figures.restated(text, found) or not figures.restated(
        str(answer.text), figures.stated(text)
    ):
        return reply
    log.debug("run %s: the figure check agreed: the first answer is kept", runtime.run_id)
    return first


def _shelled(runtime: Runtime) -> bool:
    """Whether the shell the run's model is listed is one it can call: its agent's own, or the
    harness's default where the run has it (``without=["code"]`` and a deployment that says
    ``deny`` leave it listed to this middleware and take it out after: ``sandbox.code_of``)."""
    agent = runtime.agent
    if getattr(agent, "codes", None) != "default":
        return True
    return runtime.uses("code") and getattr(agent, "code", None) is not None


def _as_text(content: Any) -> str:
    """A message's content as text: its string, or its blocks as JSON (their text and data)."""
    return content if isinstance(content, str) else json.dumps(content, default=str)


#: What a model whose call failed each time it made it is told at its stall (:func:`_elsewhere`):
#: the bridge's words, as every other adapter's loop is told them.
STALLED_ELSEWHERE: Final = bridge.STALLED_ELSEWHERE


def _elsewhere(
    request: ModelRequest[Any], history: Sequence[AnyMessage], call: Any, repeats: int
) -> ModelRequest[Any] | None:
    """The request without the stalled ``call``'s tool, when that call failed each time it was
    made this turn and this is its first stall (it was made ``repeats`` - 1 times before), and
    other tools are left: another source may give what it could not (a 503, a scan timing
    out). ``None`` otherwise — a call that answered, one that stalled before, a run whose
    answer is a schema: the stall ends with one answer offered no tool."""
    made = _results_of(history, _call_key(call))
    failed = len(made) == repeats - 1 and all(getattr(r, "status", "") == "error" for r in made)
    kept = [t for t in request.tools if _named(t) != call["name"]]
    if not failed or not kept or request.response_format is not None:
        return None
    return request.override(tools=kept)


def _results_of(history: Sequence[AnyMessage], key: str) -> list[ToolMessage | None]:
    """The result of each call ``key`` (:func:`_call_key`) this turn made, the latest first
    (``None``: none came back)."""
    results = {m.tool_call_id: m for m in _turn_back(history) if isinstance(m, ToolMessage)}
    calls = (c for m in _turn_back(history) if isinstance(m, AIMessage) for c in m.tool_calls)
    return [results.get(c["id"] or "") for c in calls if _call_key(c) == key]


#: What a run whose answer's reply reached the model's output limit says of it (a warning: the
#: answer is still the run's).
ANSWER_CUT: Final = "the model's answer reached its output limit: it may stop before its end"
#: Why a run whose model's reply reached its output limit with no answer, twice, stopped.
CUT_STOPPED: Final = "stopped: the model's reply reached its output limit before it gave an answer"
#: The budget a run stopped at its step limit spent (``Runtime.budget_spent``).
STEPS_SPENT: Final = "the step limit ({limit}) was reached"
#: Why a run stopped at its step limit: its model, asked to answer then, did not (a
#: ``step_limit`` warning says it when it does).
STEP_STOPPED: Final = f"stopped: {STEPS_SPENT}"


async def answered_in_full(
    request: ModelRequest[Any],
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
) -> ModelResponse[Any]:
    """The model's reply — or, when it reached the model's output limit before it gave an
    answer (``accounting.cut_off``), the model called once more, told so (``budget.CUT_OFF``)
    and offered no tool (:func:`_answer_now`, an ``output_limit`` warning): LangChain ends its
    loop on a reply with no tool call, so the run ended with no answer (the break-and-fix
    gate's LangGraph turns, 4,096 tokens of rows summed by hand). An answer the limit cut
    short is the run's as it is, said to be cut (:data:`ANSWER_CUT`, the same warning): it
    went out as a plain success, a table stopping mid-row. ``StallGuard`` has it, and a
    ``create_agent`` graph without the harness's middleware runs it (:func:`narrowing`)."""
    reply = await handler(request)
    message = _ai(reply)
    if message is None or not accounting.at_output_limit(message):
        return reply
    if accounting.cut_off(message):
        return await _answer_now(
            request, handler, budget.CUT_OFF, CUT_STOPPED, warning="output_limit"
        )
    if not message.tool_calls:  # an answer, cut where the limit fell: the run's, said so
        _warned("output_limit", ANSWER_CUT)
    return reply


def no_tool(model: Any) -> Any:
    """The ``tool_choice`` that offers ``model`` no tool, in its own terms: LangChain's
    ``"none"`` (OpenAI's word), and Anthropic's ``{"type": "none"}`` for a ``ChatAnthropic`` — a
    model name routed to one too — whose ``bind_tools`` reads any other string as the name of
    a tool to force (Anthropic's API then refuses the request). The tools stay defined: a
    history with tool calls needs them."""
    from langchain_anthropic import ChatAnthropic  # noqa: PLC0415 - Deep Agents' own

    made = cast(Any, model).resolved() if routed(model) else model
    return {"type": "none"} if isinstance(made, ChatAnthropic) else "none"


async def _answer_now(
    request: ModelRequest[Any],
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    told: str,
    stopped: str,
    *,
    warning: str = "stalled",
) -> ModelResponse[Any]:
    """The model called once more, told ``told`` and offered no tool; its answer (``warning``
    on the run's stream), or the run stopped (``ModelError(stopped)``) when it gives none.
    A run whose answer is a schema (``response_format``) is offered none of its tools instead:
    LangChain forces a tool call for a structured answer (``tool_choice`` ``any``, beside the
    schema's own tool), so ``no_tool`` would not reach the model, and its answer is the
    schema's (``structured_response``), a call of the schema's tool."""
    told_now = [*request.messages, HumanMessage(content=told)]
    if request.response_format is not None:
        last = request.override(messages=told_now, tools=[])
    else:
        choice = no_tool(request.model) if request.tools else request.tool_choice
        last = request.override(messages=told_now, tool_choice=choice)
    reply = await handler(last)
    message = _ai(reply)
    in_schema = reply.structured_response is not None
    if message is None or (not in_schema and (message.tool_calls or not message.text)):
        raise ModelError(stopped, source="langgraph")
    _warned(warning, stopped)
    return reply


async def _answer_elsewhere(
    others: ModelRequest[Any],
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    told: str,
    stopped: str,
    held: str,
) -> ModelResponse[Any]:
    """The model called once more, told ``told``, offered every tool but ``held``
    (:func:`_elsewhere`): its answer, or its calls of other tools, which the run goes on with;
    a reply with neither, or calling ``held`` all the same, stops the run."""
    reply = await handler(others.override(messages=[*others.messages, HumanMessage(content=told)]))
    message = _ai(reply)
    calls = {c["name"] for c in message.tool_calls} if message is not None else {held}
    if held in calls or not (calls or (message and message.text)):
        raise ModelError(stopped, source="langgraph")
    _warned("stalled", stopped)
    return reply


def _warned(warning: str, stopped: str) -> None:
    """Why the run's model was stopped, in the log and on the run's stream (``warning``)."""
    runtime = current()
    log.warning("run %s %s", runtime.run_id if runtime else "-", stopped)
    if runtime is not None:
        runtime.events.warning(warning, stopped)


def _call_key(call: Any) -> str:
    return content_key("stall", call["name"], call["args"])


def _turn_back(history: Sequence[AnyMessage]) -> Iterator[AnyMessage]:
    """This invocation's messages (since the last user message), the latest first — read from
    the end, as far as the caller reads."""
    for n in range(len(history) - 1, -1, -1):
        message = history[n]
        if typed(message):
            return
        yield message


def _steps(history: Sequence[AnyMessage]) -> Iterator[set[str]]:
    """The calls of each step of this invocation, the latest first."""
    for message in _turn_back(history):
        if isinstance(message, AIMessage):
            yield {_call_key(c) for c in message.tool_calls}


def _failing(history: Sequence[AnyMessage]) -> int:
    """How many of the latest steps had every call fail — when a failure among them repeats
    (the same tool failing with the same error), else 0: a model whose every failed call
    failed differently read each error and is correcting itself (a wrong type, then a missing
    argument, then a made-up name), which only the step limit bounds; one that meets an error
    it met before is making no progress (OpenHands' stuck detector counts the same action
    meeting the same error). Read from the end, a step's results (after it) before the step,
    as far as the first step with a call that did not fail."""
    results: dict[str, ToolMessage] = {}
    streak = 0
    met: set[str] = set()
    repeated = False
    for message in _turn_back(history):
        if isinstance(message, ToolMessage):
            results[message.tool_call_id] = message
            continue
        if not isinstance(message, AIMessage):
            continue
        repeats = _repeats(message)  # a repeat did not run: its first call's status counts
        made = [
            (c["name"], results.get(c["id"] or ""))
            for c in message.tool_calls
            if c["id"] not in repeats
        ]
        failed = [(name, r) for name, r in made if r is not None and r.status == "error"]
        if not made or len(failed) < len(made):
            break
        streak += 1
        failures = {content_key("failure", name, r.text) for name, r in failed}
        repeated = repeated or bool(failures & met)
        met |= failures
    return streak if repeated else 0


# --------------------------------------------------------------------------- results
class ReadTools(AgentMiddleware):
    """``read_file``, the one tool that reads back what was put aside, offered once there is
    something to read: once a result was cleared (``cleared``: the graph clears older results,
    LangChain's ``ClearToolUsesEdit``; ``read_file`` pages one from the graph's state by the
    path its placeholder names, the harness's own when the graph has none), once the graph's
    state holds a file (a large result saved, a summarized history) or the run keeps a result
    — a small model offered it from the start reads nothing, again and again. ``files=True``:
    ``read_file`` always offered (its files are outside the graph's state: a disk, a store, a
    sandbox, the skills)."""

    def __init__(self, *, cleared: bool, files: bool = False) -> None:
        super().__init__()
        self.cleared = cleared
        self.files = files

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        tools = list(request.tools)
        has = any(_named(t) == READ_FILE for t in tools)
        if self.cleared and any(_cleared(m) for m in request.messages):
            # a result was cleared: read_file reads it back; query_result computes over one
            # that holds rows (its placeholder names the table: ``_rows_said``)
            rows = any(_cleared(m) and query.QUERY_RESULT in m.text for m in request.messages)
            tools += _readers(current(), request.state, {_named(t) for t in tools}, held=rows)
        elif has and not (self.files or request.state.get("files") or results.kept()):
            tools = [t for t in tools if _named(t) != READ_FILE]
        return await handler(
            request if tools == list(request.tools) else request.override(tools=tools)
        )


# --------------------------------------------------------------------------- the window
#: Where a model's profile keeps the window the model said, when ``ReAct`` was given another
#: (``react._profiled``): the reply is reserved out of the model's own (``FitWindow._budget``).
OWN_WINDOW: Final = "trellis_own_window"


def _sending(model: Any) -> Any:
    """The chat model that sends a request made of ``model``: a model name's, the one its
    route resolves to now (its ``max_tokens`` is the reply the call asks for); any other
    model, itself. The name itself where the route cannot make one: the call says why."""
    if not routed(model):
        return model
    try:
        return cast(Any, model).resolved()
    except Exception:
        return model


def _reply_reserved(request: ModelRequest[Any]) -> int:
    """The reply the call reserves, in tokens: its own setting, else its chat model's (0: none)."""
    sends = _sending(request.model)
    reply = 0
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        value = request.model_settings.get(key, getattr(sends, key, None))
        if isinstance(value, int) and not isinstance(value, bool):
            reply = max(reply, value)
    return reply


#: Tools a narrowing keeps at least, beside the ones it must keep (the run's used ones, the
#: graph's own state tools): the descriptions are compacted, the longest results cut and the
#: older turns left out before any of them is dropped.
FIT_KEEP: Final = 8
#: A compacted tool description's most characters (its first sentence, at most this).
FIT_DESCRIPTION: Final = 120
#: What a tool offered by its signature alone says where its description was (:func:`_signature`).
FIT_SIGNATURE: Final = "(description left out to fit the window)"
#: What the instructions say of the tools a request no longer offers at all, and what finds
#: one (``tool_search``, where the run has it) or that nothing does at this size.
FIT_HELD: Final = "Tools held back to fit the window ({how}): {names}"
FIT_FOUND: Final = f"{TOOL_SEARCH} finds one and offers it again"
FIT_NOT_FOUND: Final = "not offered at this window size"
#: The window's own ``tool_search`` (:class:`FitWindow`): in a run with no other — memory's,
#: or a framework's own of that name — offered where a call holds tools back, it finds them by
#: what they are for, and those it names are offered from the next call (``Runtime.fitting``,
#: where memory's finds go). Memory off, a tool the question named no word of was held with
#: nothing to find it.
FINDER: Final = ToolSpec(
    name=TOOL_SEARCH,
    # one sentence within FIT_DESCRIPTION: compacted, it is said whole
    description="Finds tools held back to fit the window by a task: those it names are offered "
    "from your next step.",
    input_schema={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "What a tool is to do, in a few words and in the words of the "
                "tools' own names and descriptions (their language, whatever the user's): "
                "count the units on hand of an item.",
            }
        },
        "required": ["task"],
    },
    side_effects="read",
    idempotent=True,
)
#: The most tools the window's ``tool_search`` names for a task, the best first.
FIT_FINDS: Final = 5
#: What it says beside the tools it found, and when it found none.
FINDER_FOUND: Final = "offered from your next step: call one by its name"
FINDER_NONE: Final = (
    "no tool fits that task: say it in other words, in the words of the tools' own names and "
    "descriptions (their language, whatever the user's), or do without one"
)
_HELD: Final = FIT_HELD.split("(", maxsplit=1)[0]
#: The share of a request's budget the line naming held tools takes at most: past it, the
#: rest are counted (:data:`FIT_HELD_MORE`) — 2,000 tools' names were more than a window.
FIT_HELD_SHARE: Final = 0.05
FIT_HELD_MORE: Final = "and {count} more"
#: What the line says when not one name fits its share.
FIT_HELD_COUNT: Final = "{count} tools"
#: What the latest question of a request opens with when no ``write_todos`` call in it shows
#: the todo list the graph's state keeps (:func:`todos_shown`).
TODOS_SHOWN: Final = "Your todo list (write_todos), as you last wrote it:\n{todos}"
_TODOS_SHOWN: Final = TODOS_SHOWN.split(":", maxsplit=1)[0]
_HELD_SIZE: Final = len(FIT_HELD.format(how=FIT_FOUND, names="")) / 4 + 1
#: What the count of the held tools past the line's share takes.
_MORE_SIZE: Final = len(FIT_HELD_MORE.format(count=10**6)) / 4 + 1
#: The characters a cut result's marker takes at most (its size, and where the rest is read).
CUT_MARKER: Final = 192
#: The steps :class:`FitWindow` takes, in order, each only while the request does not fit;
#: how often each fired in this process (a bounded counter: these keys only).
FIT_STEPS: Final = ("tools", "descriptions", "results", "turns", "steps", "memory")
#: ``refit``: a request the model's server refused as over its window, fitted again with the
#: server's own count (:data:`_RATIOS`) and sent once more.
FITTED: Final[collections.Counter[str]] = collections.Counter()
#: A model's tokens per counted token, by model name: learned from what its replies say their
#: requests were, and from a request its server refused as too large (the count is an
#: estimate: a tokenizer makes more or fewer tokens of the same text); within ``FIT_RATIOS``.
_RATIOS: Final[LRU[str, float]] = LRU(64)
FIT_RATIOS: Final = (0.8, 2.0)
#: The window a model server says it has, in refusing a request as over it (OpenAI's and vLLM's
#: "maximum context length is N", Anthropic's "> N maximum", llama.cpp's "context size (N").
_OVERFLOW_LIMIT: Final = re.compile(
    r"maximum context length is (\d+)|> (\d+) maximum|context size \((\d+)", re.IGNORECASE
)
#: The window a model's server named when it refused a request, by model name: what is known
#: of a model whose window no one else said (:meth:`FitWindow._learning`).
_LEARNED: Final[LRU[str, int]] = LRU(64)


#: What says a line of the memory context states a rule (``FitWindow`` never trims it): a rule,
#: a policy, a "never", an "always", a "must", something forbidden or not allowed.
_RULE: Final = re.compile(
    r"\b(?:rules?|polic(?:y|ies)|never|always|must|forbid\w*|prohibit\w*|not allowed)\b",
    re.IGNORECASE,
)


class ContextTooLarge(ModelError):
    """The user's own message, with the instructions, does not fit the model's window."""

    code = budget.CONTEXT_TOO_LARGE


#: What a cleared result reads as in a run without ``results``, whose readers are not offered.
CLEARED_UNREAD: Final = "[result cleared to keep the context small]"


@dataclass(slots=True)
class ThisTurnsResults(ClearToolUsesEdit):
    """LangChain's ``ClearToolUsesEdit`` for the turn under way: past its ``trigger`` (counted
    over the whole request, as LangChain counts it), it clears the older results of the calls
    made since the user's latest message, never those of the earlier turns before it. The
    conversation the memory service replays was sized for the request it goes into (its
    budget is what the window leaves: ``Agent.conversation_budget``), so clearing its results
    at the turn's start would only undo that; a request still over the window is fitted by
    :class:`FitWindow`, which leaves older turns out first. Each cleared result's
    ``placeholder`` names where it is read again (``{path}``: Deep Agents' path for its call,
    ``/large_tool_results/<call id>``, which :func:`_cleared_result` reads) — a model is not
    shown the ids of its calls, so a placeholder that left the id to it sent it to fetch the
    result again. In a run without ``results`` (``results.used``) nothing reads it again: it
    reads :data:`CLEARED_UNREAD`."""

    def apply(self, messages: list[AnyMessage], *, count_tokens: TokenCounter) -> None:
        start = next(
            (i for i in range(len(messages) - 1, -1, -1) if typed(messages[i])),
            0,
        )
        turn = messages[start:]
        shown = [m.text if isinstance(m, ToolMessage) else "" for m in turn]  # before clearing
        earlier = count_tokens(messages[:start]) if start else 0
        ClearToolUsesEdit.apply(
            replace(self, trigger=self.trigger - earlier), turn, count_tokens=count_tokens
        )
        kept = results.used()
        for n, message in enumerate(turn):
            if _cleared(message) and message.content == self.placeholder and not kept:
                turn[n] = message.model_copy(update={"content": CLEARED_UNREAD})
            elif _cleared(message) and message.content == self.placeholder:
                # the result's own rows, never the message's words: a kept table's message
                # ends with its note, and read with it a JSON result's "columns" were its data
                path, result = _shown(shown[n], f"{results.PREFIX}/{message.tool_call_id}")
                rows = "" if result is None else _rows_said(path, result, query.TABLE)
                said = self.placeholder.replace("{path}", path) + rows
                turn[n] = message.model_copy(update={"content": said})
        messages[start:] = turn


class SentEditing(ContextEditingMiddleware):
    """LangChain's ``ContextEditingMiddleware`` (``ReAct``'s edit: :class:`ThisTurnsResults`),
    its edits made to what the model is sent. With a summarization after it (``summarized``:
    Deep Agents', ``ReAct``'s on a backend), that is its summary in the place of the messages it
    summarized (:func:`_summarized`, as :class:`FitWindow` counts them), which the graph's
    state keeps: counted, a long chat's summarized turns were past the edit's trigger, and
    every later turn's older results were cleared however small the request. Those messages
    are then put back where they were (:func:`_in_place`). Named as LangChain's: ``ReAct``
    refuses one given of that name, which would replace it."""

    def __init__(self, *, edits: Iterable[ContextEdit], summarized: bool) -> None:
        super().__init__(edits=edits)
        self.summarized = summarized

    @property
    def name(self) -> str:
        return "ContextEditingMiddleware"

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | AIMessage:
        shown, replaced = _summarized(request) if self.summarized else (request, [])
        if not replaced:
            return await super().awrap_model_call(request, handler)

        async def sent(edited: ModelRequest[Any]) -> ModelResponse[Any]:
            return await handler(_in_place(edited, replaced))

        return await super().awrap_model_call(shown, sent)


@functools.lru_cache(maxsize=256)
def _rows_said(path: str, text: str, table: str) -> str:
    """What the mark of a result the window no longer shows whole (cleared, or cut to fit)
    adds when the result holds rows: the ``table`` ``query_result`` computes over them at
    ``path``, as every held result's note says (``results.table_said``) — so it is counted
    exactly, not read back and added up. ``""`` for one with no rows (prose, a document).
    Each result is parsed once: the request is cleared and fitted anew before every model
    call."""
    columns, rows = query.rows_of(text)
    if not rows or columns == ["line"]:
        return ""
    return " " + results.table_said(path, text, table)


#: What a summarized request says, after its summary, of the results the run keeps that no
#: message left in it names; and the most it names (the rest are counted).
HELD_NAMED: Final = (
    "Results of this run that are still kept, each a table query_result computes over and "
    "read_file pages: {named}{more}."
)
HELD_MOST: Final = 100


def _held_named(runtime: Runtime | None, request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with its summary — a summarization's, LangChain's or Deep Agents' — saying
    which results the run still keeps that nothing left in the request names: each by its
    table and its path (:data:`HELD_NAMED`). A summarization replaces the messages that named
    them with a summary in the summarizer's own words, which may name none (0 of 56, and the
    model said it had lost track of the results); the run keeps them all the same. The
    request's copy says it, never the graph's state. As it is with no summary, outside a run,
    or when every kept result is still named."""
    at = next(
        (
            n
            for n in range(len(request.messages) - 1, -1, -1)
            if request.messages[n].additional_kwargs.get("lc_source") == "summarization"
        ),
        None,
    )
    if runtime is None or at is None:
        return request
    read = " ".join(m.text for m in request.messages)
    names = query.tables(runtime)
    lost = [p for p in runtime.replay.journal.results if p not in read]
    if not lost:
        return request
    named = "; ".join(f"{names[p]} at {p}" for p in lost[:HELD_MOST])
    more = f"; and {len(lost) - HELD_MOST} more" if len(lost) > HELD_MOST else ""
    summary = request.messages[at]
    said = f"{summary.text}\n\n{HELD_NAMED.format(named=named, more=more)}"
    messages = list(request.messages)
    messages[at] = summary.model_copy(update={"content": said})
    return request.override(messages=messages)


def _start(text: str, room: int) -> str:
    """The first ``room`` characters of ``text``, saying how much was left out; ``text`` when
    it fits."""
    left = results.SHORTENED.format(left=len(text) - room)
    return text if room + len(left) >= len(text) else f"{text[:room]}{left}"


def _page_cut(messages: Sequence[AnyMessage], at: int, room: int) -> str | None:
    """The page ``read_file`` returned in ``messages[at]``, in about ``room`` characters: its
    first whole lines, then where to read on — the file the call read, from the line after
    the last one shown. A page is a view of a result (its lines, numbered), not a result:
    kept as one, its rows were the numbered lines, named as a table, and a join against it
    matched nothing. ``None``: the page fits, shows no whole line in that room, or its call
    is not in the request (it is then cut at its start as it stands: :func:`_start`)."""
    page = messages[at].text
    head = page[: page.rfind("\n", 0, room) + 1]
    call = next(
        (
            c
            for m in messages[:at]
            if isinstance(m, AIMessage)
            for c in m.tool_calls
            if c["id"] == cast(ToolMessage, messages[at]).tool_call_id
        ),
        None,
    )
    if room >= len(page) or not head.strip() or call is None:
        return None
    asked = call["args"]
    offset = asked.get("offset")
    start = max(0, offset) if isinstance(offset, int) else 0
    on = start + sum(1 for line in head.splitlines() if line.strip())
    cut = f"{len(page) - len(head)} characters cut to fit the window"
    path = "/" + str(asked.get("file_path", "")).lstrip("/")
    return f'{head}…[{cut}; read on: {READ_FILE}(file_path="{path}", offset={on})]'


def _mark(message: AnyMessage) -> bool:
    """Whether a tool message is a mark — what stands in the request for a result it does not
    show: a cleared result's line, a stub — and so never a result itself."""
    return _cleared(message) or (
        isinstance(message, ToolMessage) and message.text.startswith(results.EVICTED)
    )


def _cleared(message: AnyMessage) -> TypeGuard[ToolMessage]:
    """Whether LangChain's ``ClearToolUsesEdit`` cleared this result from the request (its
    own mark on the message)."""
    return isinstance(message, ToolMessage) and bool(
        message.response_metadata.get("context_editing", {}).get("cleared")
    )


class StateKept(AgentMiddleware):
    """Sends the summarization after it (Deep Agents') the request's messages each where the
    graph's state holds it: without the run's note (:func:`noted`), which the state does not
    hold. That summarization keeps its cut as an index of the state, counted in what it is
    sent: the note ahead put the first summary's cut one message later, and every later call
    was sent the results of the step the summary kept without the message that called them
    (a provider refuses that). ``ModelHooks`` after it sends the note again. The latest step's
    results go as the state holds them, never a result the run cleared (:func:`_cleared`):
    over its budget, that summarization offloads each of them as it is sent it and puts its
    stub in the state in its place — sent the mark, it saved the mark, and the result was
    nowhere."""

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        messages = [m for m in request.messages if m.id != CONTEXT_MESSAGE_ID]
        held = {m.id: m for m in request.state.get("messages", []) if isinstance(m, ToolMessage)}
        step = len(messages)
        while step and isinstance(messages[step - 1], ToolMessage):
            step -= 1
        messages[step:] = [held.get(m.id, m) if _cleared(m) else m for m in messages[step:]]
        if any(a is not b for a, b in itertools.zip_longest(messages, request.messages)):
            request = request.override(messages=messages)
        return await handler(request)


class FitWindow(AgentMiddleware):
    """A model call never fails because its request does not fit the window. Before each call,
    when the request (its messages, instructions and tools, counted as Deep Agents counts them)
    is over :data:`FIT_SHARE` of the window less the reply's tokens, it is made smaller, step
    by step, only as far as it must, each step said on the run (a ``context_fit`` warning and a
    log line) and counted (:data:`FITTED`):

    1. ``tools`` — the offered tools narrowed to the most relevant: those the run already used
       (and the graph's own state tools) always kept, then those the tool hints chose, then by
       how much each is about the request (BM25: a term fewer tools hold counts more),
       :data:`FIT_KEEP` of them at least besides; a tool not kept is still offered by its
       signature while that fits (always, when the hints chose it), and one held back
       altogether is named after the instructions, with what finds one: memory's
       ``tool_search``, else the window's own (:data:`FINDER`, offered on such a call only);
    2. ``descriptions`` — the kept tools' descriptions compacted (the first sentence, no
       parameter descriptions);
    3. ``results`` — the longest results cut to their head and tail, each kept whole and its
       cut naming where ``read_file`` reads the rest (clearing older results is LangChain's
       ``ClearToolUsesEdit``'s, before it: one clearing pass). ``turns=False`` (a Deep Agents
       summarization after it) leaves the results to it: it offloads a result whole to its
       backend and reads it back with its own ``read_file``, so a result is stored once, where
       its sandbox's code reads it;
    4. ``turns`` — the older turns left out, the latest kept whole: first their tool calls and
       results, the oldest turn's first, each such turn then its question and answer (what
       memory's window gives of an older turn), and whole, the oldest first, only when those do
       not fit either (``turns=False`` leaves the turns to a summarization after it:
       ``ReAct``'s summarizes them); only then the tools narrowed past :data:`FIT_KEEP`, as far
       as the latest turn leaves no room, those :data:`FIT_KEEP` staying by their signature: the
       tools the question needs are never dropped for older turns, nor for the latest turn's own
       bulk; the newest older turns that fit beside them are then sent again;
    5. ``steps`` — the latest turn's older steps (a call and its results), the oldest first,
       never the latest :data:`KEEP_STEPS`: said in one note after the question, a line each
       (the call and the start of its result) — a turn of many small steps is over a small
       window by itself (``turns=False`` leaves them to the summarization after it);
    6. ``memory`` — last, only when the latest turn would still not fit: the memory context's
       lowest-ranked items left out (those its ``## Most relevant`` does not name first, the
       last first), never a line that states a rule, nor one of the standing instructions (the
       profile), the summary, the recent turns or the learned plan (its skills and tools).

    The count is an estimate (Deep Agents'): when the model's server still refuses the request
    as over its window (its tokenizer makes more tokens of it), it is fitted again by the
    server's own count and sent once more (``refit``), that model's later calls fitted by the
    learned ratio from the start (a refusal that states no count tightens that call only); the
    ratio is also learned from what each reply says its request was, so a request that fits by
    the model's own count is sent as it is.

    When the instructions and the user's own message alone do not fit (once a summary the
    stack after it made puts the question back, they and the summary: :meth:`_sending`), the
    call fails with a :class:`ContextTooLarge` naming the window and the size. A request that
    fits is sent as it is, the same object. ``window``: the model's input window in tokens,
    else its LangChain profile's; neither known, it steps aside."""

    @removed(optional="it dropped the tool guidance, which is gone: nothing else is optional")
    def __init__(
        self, window: int | None = None, *, turns: bool = True, finder: bool = False
    ) -> None:
        super().__init__()
        if window is not None and window <= 0:
            raise ConfigurationError("a window is a number of tokens over 0")
        self.window = window
        self.turns = turns
        #: a call that holds tools back offers the window's own ``tool_search`` (:data:`FINDER`),
        #: run by the stack's ``HarnessTools`` (``middleware()`` and ``ReAct`` set it): alone, a
        #: graph has nothing that runs it, and LangChain refuses a tool no middleware runs
        self.finder = finder
        #: each run's tools its last narrowed call kept (:func:`_narrowed`'s ``before``)
        self._kept: weakref.WeakKeyDictionary[Runtime, frozenset[str]] = weakref.WeakKeyDictionary()
        #: and those it was given and offered in no form (``held``): they stay held, while a
        #: tool new to the request is ranked as any other
        self._held: weakref.WeakKeyDictionary[Runtime, frozenset[str]] = weakref.WeakKeyDictionary()
        #: each run's tools before its last call that held some back: what its window's own
        #: ``tool_search`` (:data:`FINDER`) finds among
        self._given: weakref.WeakKeyDictionary[Runtime, Sequence[BaseTool | dict[str, Any]]] = (
            weakref.WeakKeyDictionary()
        )
        #: that ``tool_search``, as the run's toolbox holds it (run through the bridge as the
        #: harness's tools are: governed as a read, journaled), and as a request offers it
        #: (:attr:`_offered`)
        self._finder = Tool(FINDER, self._find, feature="tool_finder", confined=True)
        self._converted: BaseTool | None = None

    @property
    def _offered(self) -> BaseTool:
        """The window's own ``tool_search`` as a request offers it, converted on the first call
        that may offer it: a stack whose calls all fit converts nothing more than its tools,
        once for its runs."""
        if self._converted is None:
            self._converted = converted.convert([self._finder])[0]
        return self._converted

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        handler = _note_fitted(handler)
        shown, summarized = self._sent(request)
        told = todos_shown(shown)  # no write_todos call in what the model is sent
        request = request if told is shown else _in_place(told, summarized)
        budget = self._budget(request)
        if budget is None:
            return await self._learning(request, handler)
        name = _model_name(request.model)
        ratio = (_RATIOS.get(name) if name else None) or 1.0
        within = int(budget / ratio)
        sent, counted = self._within(request, within)
        if sent is request:
            self._forget(current())  # every tool offered: the run's narrowed set is over
        try:
            return await self._sending(handler, sent, within)
        except Exception as exc:
            real = refused_size(exc)
            if real is None:
                raise
            limit = _refused_limit(exc)
        # the server's own window, where it names one: a model holds no more, whatever else
        # was said of it — from then on (a model with no name: this call)
        now = budget
        if limit:
            if name:
                _LEARNED[name] = limit
            stated = self._budget(request, limit)
            assert stated is not None  # a window is known
            now = stated
        # fitted again by the server's count, once
        learned = _refusal_taught(
            name, ratio, real, counted, sent_over=counted > within, lowered=now < budget
        )
        FITTED["refit"] += 1
        log.info("the model's server refused %s tokens: fitted again", real or "too many")
        again = int(now / learned)
        return await self._sending(handler, self._within(request, again, refit=True)[0], again)

    async def _sending(
        self,
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
        request: ModelRequest[Any],
        budget: int,
    ) -> ModelResponse[Any]:
        """``request`` sent, what the stack after it puts back fitted to ``budget`` too
        (:data:`_FIT`): the request the model is sent is the fitted one."""

        def fit(final: ModelRequest[Any]) -> ModelRequest[Any]:
            room = _told_size(final)
            if _size(final) + room <= budget:
                return final
            return self._fitted(final, budget - room, final=True)

        token = _FIT.set(fit)
        try:
            return await handler(request)
        finally:
            _FIT.reset(token)

    def _forget(self, runtime: Runtime | None) -> None:
        """The run's narrowed set ended: a call offered every tool, so the next narrowing of the
        run is a first one (what an earlier one held back was offered since)."""
        if runtime is not None:
            self._kept.pop(runtime, None)
            self._held.pop(runtime, None)
            self._given.pop(runtime, None)

    async def _learning(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """The call of a model whose window no one said — not the caller, not the library's
        profile, not the route: sent as it is, and when the server refuses it as over its
        window and names that window (:func:`_refused_limit`), fitted to it and sent again.
        The window is the model's from then on (:data:`_LEARNED`, by its name). Nothing was
        fitted for such a model, so its first long request ended the run with the refusal;
        a refusal that names no window still does."""
        try:
            return await handler(request)
        except Exception as exc:
            limit = _refused_limit(exc)
            if limit is None:
                raise
        name = _model_name(request.model)
        if name:
            _LEARNED[name] = limit
        budget = self._budget(request, limit)
        assert budget is not None  # a window is known now
        FITTED["refit"] += 1
        log.info("the model's server said its window is %s tokens: fitted to it", limit)
        return await handler(self._within(request, budget, refit=True)[0])

    def _sent(self, request: ModelRequest[Any]) -> tuple[ModelRequest[Any], list[AnyMessage]]:
        """What the model is sent of ``request``, and the messages it is not: with a
        summarization after it (``turns=False``), its summary in the place of the messages it
        summarized (:func:`_summarized`), which the state still keeps."""
        return (request, []) if self.turns else _summarized(request)

    def _within(
        self, request: ModelRequest[Any], budget: int, *, refit: bool = False
    ) -> tuple[ModelRequest[Any], int]:
        """The request fitted to ``budget`` (counted tokens), and its count — of what the model
        is sent (:meth:`_sent`)."""
        shown, summarized = self._sent(request)
        room = _told_size(request)  # said after this counts it (``ModelHooks``, ``_narrow``)
        size = _size(shown) + room
        if size <= budget:
            return request, size
        fitted = self._fitted(shown, budget - room, refit=refit)
        return _in_place(fitted, summarized), _size(fitted) + room

    def _budget(self, request: ModelRequest[Any], said_now: int | None = None) -> int | None:
        """What the request may hold: the window's share (:data:`FIT_SHARE`), and no more than
        the model's own window leaves beside the reply the call will send — a provider takes
        input and reply together. A window the model's server named holds whatever else was
        said: a window given above it had the same request refused, call after call. The
        reply is the call's own setting, else the chat model's
        that makes the call (a model name's: the one its route resolves to; read from the
        name there was none, and 950,000 tokens were sent where the provider took 872,000).
        A window the caller gives below the model's own is not what the reply is taken out
        of: given 32,000 for a model replying up to 64,000, nothing was left for the input —
        the model's own is its profile's (``ReAct``'s copy keeps it as :data:`OWN_WINDOW`).
        The window is the one given, else the model's profile's, else the one its server
        named when it refused a request (``said_now``, :data:`_LEARNED`); ``None``: no one
        has said it."""
        profile = getattr(request.model, "profile", None)
        said = profile if isinstance(profile, dict) else {}
        name = _model_name(request.model)
        learned = said_now or (_LEARNED.get(name) if name else None)
        window = self.window or said.get("max_input_tokens") or learned
        if not isinstance(window, int) or isinstance(window, bool):
            return None
        reply = _reply_reserved(request)
        # the model's own window: kept beside the given one by ReAct, the profile's where the
        # window was given here (``middleware(context_window=)``), else the one in use
        own = said.get(OWN_WINDOW) or said.get("max_input_tokens") or learned or window
        if learned:  # the server's own word
            window, own = min(window, learned), min(own, learned)
        held = int(own * FIT_SHARE)
        if reply >= held:  # no room left for any request: said as that
            raise ContextTooLarge(
                f"the reply this call reserves ({reply} tokens) is as much as this model's "
                f"window holds for a request and its reply ({held} tokens of its {own}): lower "
                "the call's max_tokens or use a model with a larger window",
                source="langgraph",
                details={"reply": reply, "window": own},
            )
        return min(int(window * FIT_SHARE), held - reply)

    def _results(
        self, request: ModelRequest[Any], budget: int, *, refit: bool
    ) -> ModelRequest[Any]:
        """The longest results cut (:func:`_cut`) — with a summarization after it, whose own
        overflow handling offloads them whole (Deep Agents'), only once the request was refused
        all the same (``refit``: what it keeps, its ``read_file``'s pages, did not fit beside its
        summary), and only the latest turn's: the messages it cuts the summary at stay where
        they are."""
        if self.turns:
            return _cut(request, budget)
        return _cut(request, budget, latest=True) if refit else request

    def _turns(
        self,
        request: ModelRequest[Any],
        budget: int,
        runtime: Runtime | None,
        before: tuple[Collection[str], Collection[str]],
        given: Sequence[BaseTool | dict[str, Any]],
        *,
        refit: bool,
    ) -> ModelRequest[Any]:
        """The older turns left out (none with a summarization after it: ``turns=False``) —
        their calls and results first (:func:`_answers`), whole when their questions and answers
        do not fit either — then the tools past :data:`FIT_KEEP` narrowed only as far as what is
        left does not fit, and those :data:`FIT_KEEP` kept by their signature: a latest turn
        that fills the window by itself is not made to fit by taking away the tools it goes on
        with. Only a request the model's server itself refused (``refit``) gives them up too.
        The newest older turns that fit beside them then come back (:func:`_newest_back`)."""
        older = None
        if self.turns:
            request = todos_shown(_answers(request, budget))
            if _size(request) <= budget:
                return request
            older, request = request, todos_shown(_latest(request))
        fitted = self._narrowing(
            request,
            runtime,
            given,
            lambda r: _narrowed(
                r,
                budget,
                runtime,
                least=0,
                signed=0 if refit else FIT_KEEP,
                before=before[0],
                held=before[1],
                given=given,
            ),
        )
        return fitted if older is None else _newest_back(fitted, older, budget)

    def _narrowing(
        self,
        request: ModelRequest[Any],
        runtime: Runtime | None,
        given: Sequence[BaseTool | dict[str, Any]],
        narrow: Callable[[ModelRequest[Any]], ModelRequest[Any]],
    ) -> ModelRequest[Any]:
        """``narrow(request)``, with the window's own ``tool_search`` (:data:`FINDER`) among the
        tools it must keep where the run has no other (:meth:`_finds`) and a tool of ``given``
        (the call's tools before any narrowing) is held back — offered in no form: the line
        naming them then says it finds one. A call that holds none back is as without it."""
        if not self._finds(runtime, request.tools):
            return narrow(request)
        assert runtime is not None  # a run's call
        tools = list(request.tools)
        out = narrow(request.override(tools=[*tools, self._offered]))
        if not {_named(t) for t in given} - {_named(t) for t in out.tools}:  # none held back
            kept = [t for t in out.tools if _named(t) != TOOL_SEARCH]  # whole or compacted
            same = len(kept) == len(tools) and all(map(operator.is_, kept, tools))
            return request if same else out.override(tools=kept)
        runtime.toolbox[TOOL_SEARCH] = self._finder
        self._given[runtime] = given
        return out

    def _finds(self, runtime: Runtime | None, tools: Sequence[BaseTool | dict[str, Any]]) -> bool:
        """Whether a narrowing of the run's call may offer the window's own ``tool_search``: the
        stack runs it (:attr:`finder`), the run is not without it (``tool_search``: ``memory``
        leaves it on), it is not held back at a stall (``Runtime.offers``), and the run has no
        other — memory's, in its toolbox, or a framework's own of the name, among the call's
        tools."""
        if not self.finder or runtime is None:
            return False
        if not (runtime.uses("tool_finder") and runtime.offers(TOOL_SEARCH)):
            return False
        held = runtime.toolbox.get(TOOL_SEARCH)
        if held is not None and held.feature != "tool_finder":
            return False
        return all(_named(t) != TOOL_SEARCH for t in tools)

    async def _find(self, args: dict[str, Any]) -> dict[str, Any]:
        """The window's ``tool_search``: of the tools the run's latest call held some of back,
        those that fit the ``task`` best (:func:`_found`), joined to the tools offered from the
        next call on, after those there (``Runtime.fitting``: what memory's finds join)."""
        runtime = current()
        assert runtime is not None  # the bridge runs it in a run
        found = _found(self._given.get(runtime, ()), str(args.get("task", "")))
        fitting = runtime.fitting
        runtime.fitting = (*fitting, *(f["name"] for f in found if f["name"] not in fitting))
        return {"tools": found, "said": FINDER_FOUND if found else FINDER_NONE}

    def _fitted(
        self, request: ModelRequest[Any], budget: int, *, refit: bool = False, final: bool = False
    ) -> ModelRequest[Any]:
        """``request`` made to fit ``budget``; ``final``: as the model is sent it, a summary
        already made (:meth:`_sending`), none after it to make it fit."""
        runtime = current()
        before: frozenset[str] = frozenset()
        held: frozenset[str] = frozenset()
        if runtime is not None:
            before, held = self._kept.get(runtime, before), self._held.get(runtime, held)
        given = request.tools
        taken: dict[str, None] = {}  # in order, each once
        whole = self.turns or final  # no summarization after it to make the request fit
        steps: tuple[Callable[[ModelRequest[Any], int], ModelRequest[Any]], ...] = (
            lambda r, b: self._narrowing(
                r,
                runtime,
                given,
                lambda r: _narrowed(
                    r, b, runtime, least=FIT_KEEP, before=before, held=held, given=given
                ),
            ),
            lambda r, b: r.override(tools=[t if _deferred(t) else _compact(t) for t in r.tools]),
            lambda r, b: self._results(r, b, refit=refit or final),
            lambda r, b: self._turns(r, b, runtime, (before, held), given, refit=refit),
            lambda r, b: _steps_said(r, b) if self.turns else r,
            lambda r, b: _remembered_less(r, b, after=None if whole else _latest),
        )
        for name, step in zip(FIT_STEPS, steps, strict=True):
            if name == "memory" and not whole and _size(_latest(request)) <= budget:
                break  # the summarization after it makes it fit: memory stays whole
            smaller = step(request, budget)
            if smaller is not request:
                # with a summarization after it this step leaves no turn out: tools alone
                taken["tools" if name == "turns" and not self.turns else name] = None
                FITTED[name] += 1
                request = smaller
            if _size(request) <= budget:
                break
        size = _size(request if whole else _latest(request))
        alone, said = _bare(request), "the instructions and the user's message"
        if final:  # the summary made before it is sent whole: nothing after it to fit it
            summary = [m for m in request.messages if _summary(m)]
            alone = alone.override(messages=[*summary, *alone.messages])
            said = "the instructions, the user's message and the conversation's summary"
        if size > budget and _size(alone) > budget:
            raise ContextTooLarge(
                f"{said} alone are about "
                f"{_size(alone)} tokens, more than the {max(budget, 0)} this model's window "
                "holds for a request: shorten the message or use a model with a larger window",
                source="langgraph",
                details={"budget": budget, "size": size},
            )
        if runtime is not None and taken.keys() & {"tools", "turns"}:
            self._kept[runtime] = frozenset(_named(t) for t in request.tools if _whole(t))
            offered = {_named(t) for t in request.tools}
            self._held[runtime] = frozenset(_named(t) for t in given) - offered
        said = (
            f"the request was made to fit the model's window ({budget} tokens): {', '.join(taken)}"
        )
        log.info("%s", said)
        if runtime is not None and taken:
            runtime.events.warning("context_fit", said)
        return request


def _note_fitted(
    handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
) -> Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]:
    """``handler`` with the run's note as the request it is sent holds it (its lowest-ranked
    items left out to fit) for what sends the note after it (:data:`_FITTED_NOTE`): sent
    whole again, it put a fitted request over the window."""

    async def sent(request: ModelRequest[Any]) -> ModelResponse[Any]:
        note = next((m for m in request.messages if m.id == CONTEXT_MESSAGE_ID), None)
        token = _FITTED_NOTE.set(note if isinstance(note, SystemMessage) else None)
        try:
            return await handler(request)
        finally:
            _FITTED_NOTE.reset(token)

    return sent


def _refusal_taught(
    name: str | None, ratio: float, real: int, counted: int, *, sent_over: bool, lowered: bool
) -> float:
    """The server's tokens per counted token a refusal of a request of ``counted`` tokens teaches
    (``real``: the count the server stated, 0: none), to fit the call again by. A request sent
    over its budget knowingly (``sent_over``: the tools offered whatever the room) or over a
    window the server has just named (``lowered``) says only its count; one that fit by the
    estimate says the estimate is short, at least a tenth. A named model keeps it within
    :data:`FIT_RATIOS` (an image the count gives 85 tokens, a provider some 1,600: 40
    screenshots taught 18). A refusal that states no count (Deep Agents' own budget check after
    its summary) tightens this call only."""
    if not (real and counted):
        return ratio if lowered else ratio * 1.25
    observed = real / counted
    learned = observed if lowered or sent_over else max(ratio * 1.1, observed)
    if name:
        low, high = FIT_RATIOS
        _RATIOS[name] = min(high, max(low, learned))
    return learned


def _calibrated(name: str, counted: int, reply: Any) -> None:
    """The model's tokens per counted token, from what its reply says the request was
    (``usage_metadata``): the count is an estimate, over a tokenizer's count or under it; a
    request that fits the window by the model's own count is then not narrowed. Averaged with
    what was learned, within :data:`FIT_RATIOS`."""
    said = reply.result[-1] if isinstance(reply, ModelResponse) and reply.result else reply
    usage = getattr(said, "usage_metadata", None) or {}
    real = usage.get("input_tokens")
    if not name or not isinstance(real, int) or real <= 0 or counted <= 0:
        return  # a model with no name keeps nothing: every such model would share it
    low, high = FIT_RATIOS
    observed = min(high, max(low, real / counted))
    known = _RATIOS.get(name)
    _RATIOS[name] = observed if known is None else (known + observed) / 2


def _refused_limit(exc: BaseException) -> int | None:
    """The window a model server named in refusing a request as over it, or ``None``: ``exc``
    is no such refusal (:func:`refused_size`), or names none."""
    if refused_size(exc) is None:
        return None
    for seen in causes(exc):
        said = _OVERFLOW_LIMIT.search(str(seen))
        if said is not None:
            return int(next(n for n in said.groups() if n))
    return None


def _summarized(request: ModelRequest[Any]) -> tuple[ModelRequest[Any], list[AnyMessage]]:
    """The request as Deep Agents' summarization after :class:`FitWindow` sends it — its
    earlier summary (the graph's ``_summarization_event``) in the place of the messages it
    summarized, as it applies it — and those messages (none: no summary yet). The state keeps
    them all: counted, a long chat's summarized turns were over the window, and the tools'
    descriptions were cut in requests far below it."""
    from deepagents.middleware.summarization import (  # noqa: PLC0415 - an extra
        SUMMARIZATION_EVENT_KEY,
        SummarizationMiddleware,
    )

    event = request.state.get(SUMMARIZATION_EVENT_KEY)
    messages = list(request.messages)
    sent = SummarizationMiddleware._apply_event_to_messages(messages, event)
    if not sent or not _summary(sent[0]):  # no summary, or one Deep Agents does not apply
        return request, []
    return request.override(messages=sent), messages[: len(messages) - len(sent) + 1]


def _in_place(sent: ModelRequest[Any], summarized: list[AnyMessage]) -> ModelRequest[Any]:
    """``sent`` (:func:`_summarized`'s, made smaller or told more) with the messages its
    summary stands for back in its place: every message where it was, for the summarization
    after it to cut at its index; ``sent`` itself when there are none."""
    return sent.override(messages=[*summarized, *sent.messages[1:]]) if summarized else sent


def _size(request: ModelRequest[Any]) -> int:
    """The request's tokens, as Deep Agents' summarization counts them — but for the tools
    the provider defers (:func:`_deferred`): not in the model's context."""
    system = [request.system_message] if request.system_message is not None else []
    loaded = [t for t in request.tools if not _deferred(t)]
    return count_tokens_approximately([*system, *request.messages], tools=loaded)


def _told_size(request: ModelRequest[Any]) -> int:
    """The tokens of what the run's model is told of schedules (``schedules.told``) after its
    instructions once the window is fitted (:func:`_dated`, by the stack after
    :class:`FitWindow`): counted with the request, so what is sent fits; 0 outside a run, for
    a run offered no schedule tool, or where the instructions already hold it. Only the run's
    tools (and, where it is offered a schedule tool, its limits) are read: the day line after
    it is a few tokens, left uncounted as it always was."""
    runtime = current()
    said = schedules.told(runtime) if runtime is not None else None
    system = request.system_message
    if said is None or (system is not None and said in system.text):
        return 0
    return count_tokens_approximately([SystemMessage(content=said)])


def _deferred(tool: BaseTool | dict[str, Any]) -> bool:
    """Whether the provider defers loading the tool (Anthropic's ``defer_loading``, a field of
    the definition or of LangChain's ``extras``): known to the request, and loaded into the
    model's context only once its own tool search surfaces it. Neither counted nor narrowed:
    held back, it was out of the provider's own search (one it surfaced is counted short:
    the server's refusal fits it again)."""
    found = tool if isinstance(tool, dict) else (tool.extras or {})
    return bool(found.get("defer_loading"))


def _bare(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with only its instructions and the user's latest message, no tools (nor
    the line naming those held back: not the instructions)."""
    asked = next((m for m in reversed(request.messages) if typed(m)), None)
    return _unheld(request).override(messages=[asked] if asked is not None else [], tools=[])


def _narrowed(
    request: ModelRequest[Any],
    budget: int,
    runtime: Runtime | None,
    *,
    least: int,
    signed: int = FIT_KEEP,
    before: Collection[str] = (),
    held: Collection[str] = (),
    given: Sequence[BaseTool | dict[str, Any]] | None = None,
) -> ModelRequest[Any]:
    """The request's tools ranked — those it must keep (the run's used ones, the graph's own
    state tools, the readers of a result the run keeps, :data:`SAVING`, which its preview says
    to call, and what finds a held tool, ``tool_search``), those an earlier call of the run
    kept whole (``before``: the same set call after call, so a prompt cache keeps its prefix;
    a tool an earlier call held back, ``held``, stays held unless the hints choose it; a tool
    new to the request since is ranked as any other), those the tool hints chose, then by how
    much each is about the user's latest message (:func:`_about`) — and kept in that order
    while they fit
    what the messages leave, ``least`` of them at least besides those it must keep — which are
    set aside first by their first sentence (:func:`_compact`), and kept whole only where that
    leaves the others room. A tool the provider defers (:func:`_deferred`) is as it is.

    A tool it does not keep is still offered while its signature fits (:func:`_signature`:
    its name and arguments, what a call takes), and whatever the room when the tool hints chose
    it or it is among the first ``signed`` besides those it must keep: the model reaches for a
    tool it has not called yet, and it is there at every window size. Only past those is a
    tool held back, and the instructions name it (:func:`_held_said`: of ``given``, the tools
    before any narrowing of the call, the most relevant first, as far as
    :data:`FIT_HELD_SHARE` of the budget, the rest counted) — a line whose room is set aside
    first."""
    tools, incoming = list(request.tools), request
    if not tools:
        return request
    request = _unheld(request)  # an earlier narrowing's line: said anew, of what is held now
    must = _must_keep(request, tools, runtime)
    hinted = set(runtime.fitting) if runtime is not None else set()
    asked = next((m.text for m in reversed(request.messages) if typed(m)), "")
    source = tools if given is None else list(given)
    about = _about(source, asked)

    def rank(item: tuple[int, BaseTool | dict[str, Any]]) -> tuple[int, float, int]:
        n, tool = item
        name = _named(tool)
        tier = 0 if name in must else 1 if name in before else 2 if name in hinted else 3
        return (tier, -about.get(name, 0.0), n)

    offered = [_named(t) for _, t in sorted(enumerate(source), key=rank) if not _deferred(t)]
    most = budget * FIT_HELD_SHARE
    aside, reserve = _naming_set_aside(offered, must, most)
    room = budget - _size(request.override(tools=[])) - (_HELD_SIZE + reserve)
    kept: dict[int, BaseTool | dict[str, Any]] = {
        n: tool for n, tool in enumerate(tools) if _deferred(tool)
    }
    ranked = sorted(((n, t) for n, t in enumerate(tools) if n not in kept), key=rank)
    # those it must keep take their compacted room first, and are kept whole only where the
    # others still fit beside them (``write_todos`` whole held back the task's tools at 8,000)
    musts = {n: tool for n, tool in ranked if _named(tool) in must}
    least_of = {n: count_tokens_approximately([], tools=[_compact(t)]) for n, t in musts.items()}
    room -= sum(least_of.values())
    more = 0  # kept, or offered by signature, beside those it must keep
    for n, tool in ranked:
        name = _named(tool)
        if n in musts or (name in held and name not in hinted):
            continue  # a tool an earlier call held back stays held: the same set call after call
        cost = count_tokens_approximately([], tools=[tool]) - aside.get(name, 0)
        if more < least or cost <= room:
            kept[n] = tool
        else:
            bare = _signature(tool)
            cost = count_tokens_approximately([], tools=[bare]) - aside.get(name, 0)
            if not (name in hinted or more < signed or cost <= room):
                continue  # held back: named in the instructions
            kept[n] = bare
        more += 1
        room -= cost
    for n, tool in musts.items():
        extra = count_tokens_approximately([], tools=[tool]) - least_of[n]
        whole = extra <= room
        kept[n] = tool if whole else _compact(tool)
        room -= extra if whole else 0
    if all(kept.get(n) is tool for n, tool in enumerate(tools)):
        return incoming
    out = request.override(tools=[kept[n] for n in sorted(kept)])  # the offered order kept
    return _held_said(out, offered, most)


def _text(tool: BaseTool | dict[str, Any], arguments: Iterable[str] | None = None) -> str:
    """What a tool is matched to a task by: its name, its description and its arguments' names
    (``_`` and ``-`` part words in each, :func:`skills.relevance`'s terms)."""
    names = _properties(tool) if arguments is None else arguments
    return f"{_named(tool)} {_described(tool)} {' '.join(names)}"


def _about(tools: Sequence[BaseTool | dict[str, Any]], asked: str) -> dict[str, float]:
    """How much each of ``tools`` is about ``asked`` (the user's latest message), by name:
    :func:`skills.relevance` over each one's :func:`_text` — a term fewer of the tools hold
    counts more, so the words every tool's description has ("the", "of", "a list of") count for
    little, and a long description no more for its length; 0: no term shared. Counting the
    words each shared, the everyday ones as much as the rarest, put 7 of the 23 tools the cost
    suite's tasks need past the first 8 of 2,000 (one 745th); this puts all 23 in the first
    6. A head start, never what decides a tool's reach: a message in another language shares no
    term with an English catalog and orders nothing, and the model finds a held tool itself with
    ``tool_search`` in the tools' own words (:data:`FINDER`)."""
    if not asked.strip():
        return {}
    scores = relevance([_text(t) for t in tools], asked)
    return {_named(t): score for t, score in zip(tools, scores, strict=True) if score > 0}


def _found(tools: Sequence[BaseTool | dict[str, Any]], task: str) -> list[dict[str, Any]]:
    """Of ``tools``, those that fit ``task`` — by :func:`skills.relevance` over each one's
    :func:`_text` — the best first, at most
    :data:`FIT_FINDS`, each as a call reads it: its name, its first sentence and its arguments.
    A tool the provider defers or defines itself is the provider's to find; one sharing no term
    with the task is not found."""
    among = [
        t
        for t in tools
        if not _deferred(t)
        and not (isinstance(t, dict) and _provider_own(t))
        and _named(t) != TOOL_SEARCH
    ]
    argued = [list(_properties(t)) for t in among]
    scores = relevance([_text(t, names) for t, names in zip(among, argued, strict=True)], task)
    best = sorted((n for n, s in enumerate(scores) if s > 0), key=lambda n: (-scores[n], n))
    return [
        {
            "name": _named(among[n]),
            "description": _first_sentence(_described(among[n])),
            "arguments": argued[n],
        }
        for n in best[:FIT_FINDS]
    ]


def _properties(tool: BaseTool | dict[str, Any]) -> dict[str, Any]:
    """The arguments a tool takes, by name (its schema's ``properties``; a schema with none
    takes none — ``BaseTool.args`` raises on it)."""
    if not isinstance(tool, dict):
        given = tool.args_schema
        return dict(given.get("properties") or {}) if isinstance(given, dict) else dict(tool.args)
    function = tool.get("function") or tool
    schema = function.get("parameters") or function.get("input_schema") or {}
    return dict(schema.get("properties") or {})


def _first_sentence(text: str) -> str:
    """``text``'s first sentence, at most :data:`FIT_DESCRIPTION` characters."""
    return re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0][:FIT_DESCRIPTION]


def _must_keep(
    request: ModelRequest[Any], tools: Sequence[BaseTool | dict[str, Any]], runtime: Runtime | None
) -> set[str]:
    """The tools a narrowing keeps whatever the room: the run's used ones, the graph's own state
    tools, what finds a held tool (``tool_search``), :data:`SAVING` where a result is kept, and a
    provider's own tool (``provider_tools``: its definition is the provider's, not cut)."""
    must = set(runtime.used) if runtime is not None else set()
    must |= {*STATE_TOOLS, TOOL_SEARCH, *(SAVING if _saved(request.state) else ())}
    return must | {_named(t) for t in tools if isinstance(t, dict) and _provider_own(t)}


def _naming_set_aside(
    offered: Sequence[str], must: Collection[str], most: float
) -> tuple[dict[str, float], float]:
    """What naming a held tool takes, set aside for each tool of ``offered`` that could be held
    and given back by each that stays (by name), and the room set aside for the line: the line
    is part of what must fit — of ``most`` at most, past which no tool that stays gives any
    back (the line is as long as its share, the rest counted)."""
    naming = {name: (len(name) + 2) / 4 for name in offered if name not in must}
    if sum(naming.values()) <= most:
        return naming, sum(naming.values())
    return {}, most + _MORE_SIZE


def _provider_own(tool: dict[str, Any]) -> bool:
    """Whether a tool given as a ``dict`` is a provider's own (a ``type`` other than a
    function's), not a schema."""
    return "function" not in tool and tool.get("type") not in (None, "function")


def _signature(tool: BaseTool | dict[str, Any]) -> BaseTool | dict[str, Any]:
    """A tool as its name and the arguments a call takes (their names, types and which are
    required), no description: what a call needs, in a few tokens."""
    return _compact(tool, FIT_SIGNATURE)


def _whole(tool: BaseTool | dict[str, Any]) -> bool:
    """Whether a tool is offered with its description (not by its signature alone)."""
    return _described(tool) != FIT_SIGNATURE


def _held_said(
    request: ModelRequest[Any], offered: Sequence[str], most: float | None = None
) -> ModelRequest[Any]:
    """The request saying, after its instructions, which of the tools ``offered`` before any
    narrowing (the most relevant first) it no longer offers, and what finds one: a tool is
    never held back in silence (a model that was not told answered that no tool held the
    data). Named as far as ``most`` tokens, the rest counted: 2,000 tools' names were more than
    the window, and the call failed as if the user's message were too long."""
    now = {_named(t) for t in request.tools}
    held = [name for name in offered if name not in now]
    if not held:
        return request
    named: list[str] = []
    taken = 0.0
    for name in held:
        taken += (len(name) + 2) / 4
        if most is not None and taken > most:
            break
        named.append(name)
    rest = len(held) - len(named)
    if rest:
        named.append(
            FIT_HELD_MORE.format(count=rest) if named else FIT_HELD_COUNT.format(count=rest)
        )
    how = FIT_FOUND if TOOL_SEARCH in now else FIT_NOT_FOUND
    line = FIT_HELD.format(how=how, names=", ".join(named))
    system = request.system_message
    content = system.content if system is not None else ""
    said = after(content, line)
    return request.override(system_message=SystemMessage(content=said))


def _unheld(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request without the line an earlier narrowing of the call said (:func:`_held_said`)."""
    system = request.system_message
    if system is None or _HELD not in system.text:
        return request
    content = system.content  # the line is the last thing said: a block of its own, or a part
    left: str | list[str | dict[Any, Any]] = (
        content[:-1] if isinstance(content, list) else content[: content.rindex(_HELD)].rstrip()
    )
    return request.override(system_message=SystemMessage(content=left) if left else None)


def _described(tool: BaseTool | dict[str, Any]) -> str:
    if isinstance(tool, dict):
        return str((tool.get("function") or tool).get("description") or "")
    return tool.description or ""


def _compact(tool: BaseTool | dict[str, Any], said: str | None = None) -> BaseTool | dict[str, Any]:
    """A tool as its definition with the description cut to its first sentence (at most
    :data:`FIT_DESCRIPTION` characters; ``said``: in its place) and no description of its
    arguments at any depth (:func:`_undescribed`: an OpenAPI operation's "signature" was 13,354
    tokens of 13,369, its nested descriptions kept). A provider's own tool (a definition that
    is no function: web search, code execution) is as it is: nothing of it is the harness's to
    cut. A tool carrying provider fields (LangChain's ``extras``: Anthropic's
    ``defer_loading``, a ``cache_control``) stays a tool carrying them — a provider reads them
    from the tool, not from a definition — and one in Anthropic's own form (``input_schema``)
    stays in it, with every field it has."""
    if isinstance(tool, dict) and tool.get("type", "function") != "function":
        return tool
    own = isinstance(tool, dict) and "input_schema" in tool and "function" not in tool
    given = tool if isinstance(tool, dict) and own else convert_to_openai_tool(tool)
    found = copy.deepcopy(given)
    function = found.get("function", found)
    first = _first_sentence(str(function.get("description") or ""))
    function["description"] = first if said is None else said
    _undescribed(function.get("input_schema" if own else "parameters"))
    if isinstance(tool, dict) or not tool.extras:
        return found
    cut = {"description": function["description"], "args_schema": function["parameters"]}
    return tool.model_copy(update=cut)


#: Where a JSON schema holds more schemas: a mapping of them (the keys are names — of
#: arguments, of definitions — never fields), a list of them, or one.
_SCHEMAS_BY_NAME: Final = ("properties", "patternProperties", "$defs", "definitions")
_SCHEMAS_LISTED: Final = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_OF: Final = (
    "items",
    "additionalItems",
    "additionalProperties",
    "unevaluatedProperties",
    "contains",
    "propertyNames",
    "not",
    "if",
    "then",
    "else",
)


def _undescribed(schema: Any) -> None:
    """``schema`` (a JSON schema, changed in place) with no ``description`` at any depth — of
    an argument, an item, a choice, a definition — and nothing else changed: an argument named
    ``description`` is a key of ``properties``, and stays."""
    seen: set[int] = set()
    found = [schema]
    while found:
        node = found.pop()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        node.pop("description", None)
        for key in _SCHEMAS_BY_NAME:
            inner = node.get(key)
            if isinstance(inner, dict):
                found.extend(inner.values())
        for key in (*_SCHEMAS_LISTED, *_SCHEMA_OF):
            inner = node.get(key)
            found.extend(inner if isinstance(inner, list) else [inner])


def _asked(request: ModelRequest[Any]) -> int | None:
    """Where the request's latest turn starts (:func:`_question`) — or ``None`` when no turn is
    before it."""
    asked = _question(request)
    return None if asked is None or asked <= _lead(request.messages) else asked


def _question(request: ModelRequest[Any]) -> int | None:
    """Where the user's latest message in the conversation is — a note appended to this call
    alone, as the step limit's and the budget's are, is not one: the turn starts at the
    question before it — or ``None`` when the request holds none."""
    state = request.state.get("messages") or []
    said = {id(m) for m in state}
    named = {m.id for m in state if m.id is not None}
    return max(
        (
            n
            for n, m in enumerate(request.messages)
            if typed(m) and (id(m) in said or m.id in named)
        ),
        default=None,
    )


def _lead(messages: Sequence[AnyMessage]) -> int:
    """How many messages open a request before its turns: its leading system messages, and
    the summary a summarization of the graph's own (LangChain's, Deep Agents') put in its
    older turns' place. The summary is what is left of those turns: left out with the turns
    that follow it, they would be lost twice."""
    opens = itertools.takewhile(lambda m: isinstance(m, SystemMessage) or _summary(m), messages)
    return sum(1 for _ in opens)


def _latest(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with what opens it (:func:`_lead`) and its latest turn only
    (:func:`_asked`)."""
    asked = _asked(request)
    if asked is None:
        return request
    messages = list(request.messages)
    return request.override(messages=[*messages[: _lead(messages)], *messages[asked:]])


def _answers(request: ModelRequest[Any], budget: int) -> ModelRequest[Any]:
    """The request with its older turns' tool calls and their results left out — the oldest
    turn's first, a turn's all together, only as far as it must — each such turn then its
    question and what the assistant answered: what the memory service's window gives of an
    older turn, and the run store's turns with memory off (``conversation.earlier``)."""
    asked = _asked(request)
    messages = list(request.messages)
    over = _size(request) - budget
    gone: set[int] = set()
    for n, message in enumerate(messages[: asked or 0]):
        if over <= 0 and typed(message):
            break  # the next turn: its calls and results stay
        if isinstance(message, ToolMessage) or (
            isinstance(message, AIMessage) and message.tool_calls
        ):
            gone.add(n)
            over -= count_tokens_approximately([message])
    if not gone:
        return request
    return request.override(messages=[m for n, m in enumerate(messages) if n not in gone])


def _newest_back(
    fitted: ModelRequest[Any], older: ModelRequest[Any], budget: int
) -> ModelRequest[Any]:
    """``fitted`` (``older``'s latest turn, its tools fitted beside it) with ``older``'s older
    turns put back after what opens it (:func:`_lead`), whole, the newest first, while they fit
    the room left. They stayed out all together: a long chat whose older questions and answers
    were just over the window was sent its current turn alone."""
    asked = _asked(older)
    if asked is None:
        return fitted
    messages = list(older.messages)
    lead = _lead(messages)
    room = budget - _size(fitted)
    cut = asked
    for start in reversed([n for n in range(lead, asked) if typed(messages[n])]):
        size = count_tokens_approximately(messages[start:cut])
        if size > room:
            break  # this turn and the older ones stay out
        room -= size
        cut = start
    if cut == asked:
        return fitted
    kept = list(fitted.messages)
    return fitted.override(messages=[*kept[:lead], *messages[cut:asked], *kept[lead:]])


#: The latest turn's steps (a call and its results) :func:`_steps_said` always keeps whole.
KEEP_STEPS: Final = 3
#: What the note in the place of the latest turn's older steps says (:func:`_steps_said`),
#: then a line of each step's calls: ``- name(arguments) -> the start of its result``, each part
#: at most :data:`STEP_LINE` characters.
STEPS_LEFT: Final = (
    "The {count} earliest steps of this turn, left out to fit the window: each call made and "
    "the start of its result (the latest steps follow whole){unlisted}:"
)
STEPS_UNLISTED: Final = "; the first {count} of them not listed"
#: How many steps a note of :func:`_steps_said` stands for (its first group).
STEPS_LEFT_COUNT: Final = re.compile(r"The (\d+) earliest steps of this turn, left out to fit")
STEP_LINE: Final = 100
#: The source of the note's notification metadata: no message of the user's (:func:`typed`).
STEPS_SOURCE: Final = "trellis_fit_window"


def _steps_said(request: ModelRequest[Any], budget: int) -> ModelRequest[Any]:
    """The request with its latest turn's older steps — each a model's call and its results —
    left out until it fits, the oldest first, never the latest :data:`KEEP_STEPS`, and said in
    one note in their place after the question (:data:`STEPS_LEFT`): a line for each call, its
    name and arguments and the start of its result, the earliest lines left out too when the
    lines alone do not fit. A turn of many small steps (200 lookups) is over a small window by
    itself, where no result is long enough to cut and no older turn is there to leave out: it
    was sent whole, over the window. The note is a notification (no question of the user's),
    so the turn still starts at the question."""
    from langchain_core.messages import add_notification_metadata  # noqa: PLC0415

    asked = _question(request)
    if asked is None:
        return request
    messages = list(request.messages)
    groups: list[list[int]] = []
    n = asked + 1
    while n < len(messages) and _calls_tools(messages[n]):
        group = [n]
        n += 1
        while n < len(messages) and isinstance(messages[n], ToolMessage):
            group.append(n)
            n += 1
        groups.append(group)
    # the note's own head, its role and what a message adds besides (Deep Agents' count)
    over = _size(request) - budget + _tokens_of([STEPS_LEFT, STEPS_UNLISTED, "user"]) + 3
    lines: list[str] = []
    gone: set[int] = set()
    left = 0
    for group in groups[:-KEEP_STEPS]:
        if over <= 0:
            break
        said = _step_lines(messages, group)
        lines += said
        gone.update(group)
        left += 1
        over -= count_tokens_approximately([messages[i] for i in group]) - _tokens_of(said)
    if not left:
        return request
    unlisted = 0
    while over > 0 and unlisted < len(lines):  # the lines alone do not fit: the earliest go
        over -= _tokens_of(lines[unlisted : unlisted + 1])
        unlisted += 1
    head = STEPS_LEFT.format(
        count=left,
        unlisted=STEPS_UNLISTED.format(count=unlisted) if unlisted else "",
    )
    note = add_notification_metadata(
        HumanMessage(content="\n".join([head, *lines[unlisted:]])), source=STEPS_SOURCE
    )
    kept = [m for i, m in enumerate(messages) if i not in gone]
    return request.override(messages=[*kept[: asked + 1], note, *kept[asked + 1 :]])


def _calls_tools(message: AnyMessage) -> bool:
    return isinstance(message, AIMessage) and bool(message.tool_calls)


def _step_lines(messages: Sequence[AnyMessage], group: Sequence[int]) -> list[str]:
    """A step's calls, a line each: its name and arguments, and the start of its result."""
    call_message = cast(AIMessage, messages[group[0]])
    results = {cast(ToolMessage, messages[i]).tool_call_id: messages[i].text for i in group[1:]}
    lines = []
    for call in call_message.tool_calls:
        args = _clipped(json.dumps(call["args"], separators=(",", ":"), default=str))
        lines.append(f"- {call['name']}({args}) -> {_clipped(results.get(call['id'] or '', ''))}")
    return lines


def _clipped(text: str) -> str:
    """``text`` on one line, at most :data:`STEP_LINE` characters."""
    flat = " ".join(text.split())
    return flat if len(flat) <= STEP_LINE else f"{flat[: STEP_LINE - 1]}…"


def _tokens_of(lines: Sequence[str]) -> int:
    """What ``lines`` add to a request, counted as :func:`_size` counts it."""
    return sum(len(line) + 1 for line in lines) // 4 + 1


def todos_shown(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The request with the todo list the graph's state keeps (``todos``: LangChain's
    ``TodoListMiddleware``) said at the start of its latest question (:data:`TODOS_SHOWN`)
    when none of its messages is a ``write_todos`` call — the call that wrote it left out to
    fit the window (:class:`FitWindow`), a summary in its place, or the earlier turns given as
    text (a graph with no thread of its own): the model reads the list only in that call. Said
    once; only the request changes, never the conversation the graph keeps."""
    todos = request.state.get("todos")
    messages = list(request.messages)
    at = max((n for n, m in enumerate(messages) if typed(m)), default=None)
    if not todos or at is None or _TODOS_SHOWN in messages[at].text:
        return request
    if any(isinstance(m, AIMessage) and _wrote_todos(m) for m in messages):
        return request
    listed = "\n".join(f"- [{t.get('status', 'pending')}] {t.get('content', '')}" for t in todos)
    question = messages[at]
    said = (
        question.content
        if isinstance(question.content, list)
        else [{"type": "text", "text": question.content}]
    )
    told = [{"type": "text", "text": f"{TODOS_SHOWN.format(todos=listed)}\n\n"}, *said]
    messages[at] = question.model_copy(update={"content": told})
    return request.override(messages=messages)


def _wrote_todos(message: AIMessage) -> bool:
    return any(call["name"] == "write_todos" for call in message.tool_calls)


#: The memory context's sections (``## ...``), its items' lines (``- ...``) and their handles
#: (``[m3]``), the sections kept whole — the standing instructions (the profile), the summary,
#: the recent turns, the learned plan (its skills, tools, procedures) — and the section that
#: names the best-ranked items (the memory service's rendering).
_SECTION: Final = re.compile(r"^##\s+(.*)$")
_ITEM_LINE: Final = re.compile(r"^\s*[-*] ")
_HANDLE: Final = re.compile(r"\[([^\]\s]+)\]")
_KEPT_SECTION: Final = re.compile(
    r"^(profile|conversation summary|recent conversation|learned skills|tools|procedures?|plan)\b",
    re.IGNORECASE,
)
_RANKED_SECTION: Final = "most relevant"


def _remembered_less(
    request: ModelRequest[Any],
    budget: int,
    *,
    after: Callable[[ModelRequest[Any]], ModelRequest[Any]] | None = None,
) -> ModelRequest[Any]:
    """The request with the memory context's lowest-ranked items left out until it (``after``
    it is reduced so: the latest turn) fits — those the best-ranked section does not name
    first, the last line first, then the best-ranked ones, their last first; never a line of a
    kept section (:data:`_KEPT_SECTION`), nor one that states a rule (:data:`_RULE`)."""
    messages = list(request.messages)
    at = next(
        (
            n
            for n, m in enumerate(messages)
            if isinstance(m, SystemMessage) and m.id == CONTEXT_MESSAGE_ID
        ),
        None,
    )
    if at is None:
        return request
    lines = messages[at].text.split("\n")
    items: list[tuple[int, str]] = []  # (line, its section)
    section = ""
    for n, line in enumerate(lines):
        if heading := _SECTION.match(line.strip()):
            section = heading.group(1).strip().casefold()
        elif _ITEM_LINE.match(line) and not _KEPT_SECTION.match(section) and not _RULE.search(line):
            items.append((n, section))
    best = {
        handle
        for n, where in items
        if where == _RANKED_SECTION
        for handle in _HANDLE.findall(lines[n])
    }
    ranked = {
        n
        for n, where in items
        if where == _RANKED_SECTION or not best.isdisjoint(_HANDLE.findall(lines[n]))
    }
    lowest = [n for n, _ in reversed(items) if n not in ranked]
    lowest += sorted(ranked, reverse=True)
    over = _size(after(request) if after is not None else request) - budget
    gone: set[int] = set()
    for n in lowest:
        if over <= 0:
            break
        gone.add(n)
        over -= len(lines[n]) // 4 + 1
    if not gone:
        return request
    kept = "\n".join(line for n, line in enumerate(lines) if n not in gone)
    messages[at] = messages[at].model_copy(update={"content": kept})
    return request.override(messages=messages)


def _cut(request: ModelRequest[Any], budget: int, *, latest: bool = False) -> ModelRequest[Any]:
    """The longest tool results cut to their head and tail until the request (``latest``: its
    latest turn, :func:`_latest`, whose results alone are cut) fits — inside a run, each kept
    whole first (``tools.results``) and its cut saying where the rest is: the ``read_file`` call
    that reads on from the line the cut starts on (offered with it), so no row of it is out of
    the model's reach. A kept table's note (``results.noted``: its path and the table to query)
    stays whole after the cut: without it, the model guessed a table name and read another
    result's rows; a result with rows and no note is given one (:func:`_rows_said`). A mark
    (:func:`_mark`) is no result: it is shortened as one (``results.shortened``), never kept —
    cut as a result, a cleared result's mark was kept as one, and "the rest" of it was the
    mark's own words."""
    tools = list(request.tools)
    runtime = current()
    inside = runtime is not None and any(isinstance(m, ToolMessage) for m in request.messages)
    if inside:  # what is cut is held: read_file is offered with it
        tools += _readers(runtime, request.state, {_named(t) for t in tools}, held=False)
    messages = list(request.messages)
    measured = request.override(tools=tools)
    start = 0
    if latest:
        measured = _latest(measured)
        start = _asked(request) or 0
    over = _size(measured) - budget
    for n in sorted(
        (n for n, m in enumerate(messages) if n >= start and isinstance(m, ToolMessage)),
        key=lambda n: -len(messages[n].text),
    ):
        if over <= 0:
            break
        if _mark(messages[n]) or messages[n].name == READ_FILE:
            # no result: a mark is shortened as a mark, a page read of a result as a page
            # (where to read on in the file it read) — nothing of either is kept
            whole = messages[n].text
            room = max(200, len(whole) - over * 4 - CUT_MARKER)
            if _mark(messages[n]):
                less = results.shortened(whole, room)
            else:  # a page: its whole lines and where to read on, else its start as it stands
                less = _page_cut(messages, n, room) or _start(whole, room)
            messages[n] = messages[n].model_copy(update={"content": less})
            over -= (len(whole) - len(less)) // 4
            continue
        text, note = results.noted(messages[n].text)
        # tokens to characters, as the count does, and room for the marker said in its place
        keep = max(200, len(text) - over * 4 - CUT_MARKER)
        if keep >= len(text):
            continue
        half = keep // 2
        said = f"{len(text) - keep} characters cut to fit the window"
        # a kept table's rows are kept already, at the path its note names: the same copy
        path = results.keep(text, tool=messages[n].name) if inside else None
        if path is not None and runtime is not None:
            line = results.line_at(text, half)
            said += f'; the rest: {results.READ_FILE}(file_path="{path}", offset={line})'
            # no note of its own (fewer rows than a table read whole is kept at): its rows'
            note = note or _rows_said(path, text, query.tables(runtime)[path])
            if note:  # rows: query_result too, which the note names
                tools += _readers(runtime, request.state, {_named(t) for t in tools}, held=True)
        cut = f"{text[:half]}\n…[{said}]…\n{text[-half:]}{note}"
        messages[n] = messages[n].model_copy(update={"content": cut})
        over -= (len(text) + len(note) - len(cut)) // 4
    if messages == list(request.messages):
        return request
    return request.override(messages=messages, tools=tools)


# --------------------------------------------------------------------------- checkpoints
class CheckpointUnreadable(HarnessError):
    """A graph checkpoint :class:`RunCheckpointer` kept that cannot be read back (damaged, or
    written with types this release cannot load): the run fails with it, and is not run again
    — starting the graph over would make again the calls its checkpoint had moved past."""

    code = "CHECKPOINT_UNREADABLE"


class RewindRefused(HarnessError):
    """A harness run's graph was continued from an earlier checkpoint than its latest
    (LangGraph's ``update_state`` or a ``checkpoint_id`` on the run's own thread, from code
    inside the run): refused — the run's history is read (``get_state_history``), never forked."""

    code = "REWIND_REFUSED"


#: The thread whose checkpoints a task reads outside the thread's run, and where they are
#: (:meth:`RunCheckpointer.bound`).
_BOUND: ContextVar[tuple[str, dict[str, Any]] | None] = ContextVar("trellis_bound", default=None)
#: Outside a run, how many threads :class:`RunCheckpointer` keeps (the most recently used).
THREADS_KEPT: Final = 10_000


class RunCheckpointer(BaseCheckpointSaver[int]):
    """A checkpointer that keeps every checkpoint, as LangGraph's own savers do (its
    ``get_state_history``, ``update_state`` and a thread continued from a ``checkpoint_id``
    work on it as on ``InMemorySaver``) — and, in a harness run whose ``thread_id`` is the
    run (``LangGraphAdapter`` sees to it), keeps them in the run's journal (``Journal.graph``),
    saved with the run's progress and with its pause, until the run ends (the run store
    clears a run's checkpoint with its ending). A resume in any worker continues where the
    graph stopped: the model is not asked
    again, a summary is not written again, a tool that finished beside a pause is not run
    again. Outside a run it is an in-memory checkpointer.

    A namespace's record is its latest checkpoint — its pending writes, and each delta
    channel's last snapshot with the writes applied since (``deltas``: LangGraph's
    ``DeltaChannel``, Deep Agents' ``messages`` and ``files``, is stored in a checkpoint only
    every so many updates and rebuilt from the writes in between) — and its ``history``: every
    earlier checkpoint, oldest first, each with the writes applied after it. A delta channel
    at an earlier checkpoint is rebuilt from that history (:meth:`_delta_history`).

    As the root graph's checkpoint moves past a step, the journal's records of that step's
    calls go (``Replay.passed``): the graph does not make them again. Inside a run, a
    checkpoint that follows an earlier one than the latest — a fork from the run's own code —
    is refused (:class:`RewindRefused`): a run is rewound from outside it, into a new run
    that asks a person about the writes it would repeat (``Agent.rewind``: :meth:`rewound`,
    :meth:`bound`). A checkpoint that
    cannot be read back fails the run (:class:`CheckpointUnreadable`). The thread ends with
    the run; what its conversation carries to its next turn
    (``adapters.langgraph.CARRIED``) is read from each checkpoint as it is kept
    (``Runtime.carried``)."""

    def __init__(self) -> None:
        super().__init__(serde=STRICT_SERDE)
        #: outside a run: the threads' latest checkpoints, the least recently used forgotten
        #: past the bound (an in-memory checkpointer; inside a run, the run's journal)
        self._threads: LRU[str, dict[str, Any]] = LRU(THREADS_KEPT)

    # ------------------------------------------------------------------ storage
    @contextlib.contextmanager
    def bound(self, thread_id: str, graph: dict[str, Any]) -> Iterator[None]:
        """Inside, ``thread_id``'s checkpoints are ``graph`` — a run's ``Journal.graph``, read
        from the run store — for the task that entered: LangGraph's own API reads a run's
        history (``get_state_history``), or updates the state a rewound run starts from
        (``update_state``), outside any attempt of the run (``bridges.rewind``)."""
        token = _BOUND.set((thread_id, graph))
        try:
            yield
        finally:
            _BOUND.reset(token)

    def rewound(self, graph: Mapping[str, Any], checkpoint_id: str) -> dict[str, Any] | None:
        """``graph`` (a thread's checkpoints, by namespace) as a thread that stopped at its
        root graph's checkpoint ``checkpoint_id``: that one its latest — with none of the
        writes made after it, so the steps that followed it are made again —, the earlier
        ones its history, a sub-graph's as they are. ``None``: no checkpoint it kept."""
        root = graph.get("") or {}
        target = _kept_checkpoints(root).get(checkpoint_id)
        if target is None:
            return None
        names = list(root.get("deltas") or {})
        latest = {
            **{key: target[key] for key in ("id", "checkpoint", "metadata", "parent")},
            "writes": [],
            "deltas": self._delta_history(root, checkpoint_id, names),
            "history": [r for r in root.get("history", ()) if r["id"] < checkpoint_id],
        }
        return {**graph, "": latest}

    def _slot(self, thread_id: str) -> dict[str, Any]:
        """Where the thread's checkpoints are: what the task is :meth:`bound` to, else the
        run's journal, for the run's own thread."""
        bound = _BOUND.get()
        if bound is not None and bound[0] == thread_id:
            return bound[1]
        runtime = current()
        if runtime is not None and runtime.run_id == thread_id:
            journal = runtime.replay.journal
            if journal.graph is None:
                journal.graph = {}
            return journal.graph
        return self._threads.setdefault(thread_id, dict)

    def _dumped(self, value: Any) -> list[str]:
        kind, data = self.serde.dumps_typed(value)
        return [kind, base64.b64encode(data).decode()]

    def _loaded(self, dumped: list[str]) -> Any:
        try:
            return self.serde.loads_typed((dumped[0], base64.b64decode(dumped[1])))
        except Exception as exc:
            raise CheckpointUnreadable(
                f"the graph's checkpoint cannot be read back ({type(exc).__name__}: {exc}): "
                "the run stops rather than start the graph over, which would make its calls "
                "again; start a new run"
            ) from exc

    # ------------------------------------------------------------------ the saver
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id, ns = _where(config)
        record = self._slot(thread_id).get(ns) or {}
        found = _kept_checkpoints(record).get(str(get_checkpoint_id(config) or record.get("id")))
        return None if found is None else self._tuple(thread_id, ns, found)

    def _tuple(self, thread_id: str, ns: str, record: Mapping[str, Any]) -> CheckpointTuple:
        """A kept checkpoint (the latest's record, or one of its ``history``) as LangGraph's."""
        parent = record.get("parent")
        return CheckpointTuple(
            config=_config(thread_id, ns, record["id"]),
            checkpoint=self._loaded(record["checkpoint"]),
            metadata=self._loaded(record["metadata"]),
            pending_writes=[
                (task, channel, self._loaded(value))
                for checkpoint_id, task, _, channel, value, _ in record.get("writes", [])
                if checkpoint_id == record["id"]
            ],
            parent_config=_config(thread_id, ns, parent) if parent else None,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """The kept checkpoints, the newest first (LangGraph's order), read back one at a
        time: ``limit`` of them cost ``limit`` reads."""
        threads = [_configurable(config)["thread_id"]] if config else list(self._threads)
        ceiling = str(get_checkpoint_id(before)) if before is not None else None
        found = (
            self._tuple(thread_id, ns, record)
            for thread_id in threads
            for ns, kept in list(self._slot(thread_id).items())
            for checkpoint_id, record in sorted(_kept_checkpoints(kept).items(), reverse=True)
            if ceiling is None or checkpoint_id < ceiling
        )
        matching = (
            t for t in found if all(t.metadata.get(k) == v for k, v in (filter or {}).items())
        )
        yield from itertools.islice(matching, limit)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id, ns = _where(config)
        slot = self._slot(thread_id)
        before = slot.get(ns) or {}
        parent = _configurable(config).get("checkpoint_id")
        latest = before.get("id")
        history: list[dict[str, Any]] = before.get("history") or []
        if latest is not None and latest not in (parent, checkpoint["id"]):
            # it follows an earlier checkpoint than the latest: a fork of the thread
            runtime = current()
            if runtime is not None and runtime.run_id == thread_id:
                raise RewindRefused(
                    f"run {thread_id}: its graph continues from its latest checkpoint, not "
                    f"from an earlier checkpoint ({parent}): a run's history is read "
                    "(get_state_history), and a run is not rewound from code inside it"
                )
            followed = _kept_checkpoints(before).get(str(parent)) or {}
            deltas = self._delta_history(before, str(parent), list(before.get("deltas") or {}))
        else:
            followed, deltas = before, before.get("deltas") or {}
        # the writes the new checkpoint applied — those of the one it follows — in the order
        # they were applied (the tasks' paths, LangGraph's ``apply_writes``), not finished in
        applied = sorted(
            (w for w in followed.get("writes", []) if w[0] == parent), key=lambda w: (w[5], w[2])
        )
        if latest is not None and latest != checkpoint["id"]:
            history.append(_archived(before, first=not history))
        slot[ns] = {
            "id": checkpoint["id"],
            "checkpoint": self._dumped(checkpoint),
            "metadata": self._dumped(get_checkpoint_metadata(config, metadata)),
            "parent": parent,
            "writes": [w for w in before.get("writes", []) if w[0] >= checkpoint["id"]],
            "deltas": self._deltas(deltas, checkpoint, metadata, applied),
            "history": history,
        }
        runtime = current()
        if not ns and runtime is not None and runtime.run_id == thread_id:
            runtime.replay.passed(parent)  # the steps it follows are done: not made again
            # what the run's conversation carries to its next turn, as the graph now holds it
            values = checkpoint["channel_values"]
            runtime.carried = carried_plain(values, runtime.carried or {})
        return _config(thread_id, ns, checkpoint["id"])

    def _deltas(
        self,
        kept: Mapping[str, Any],
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        applied: Sequence[Sequence[Any]],
    ) -> dict[str, Any]:
        """Each delta channel's last stored value and the writes applied since (``kept``, then
        what this checkpoint holds or ``applied``): the channels the checkpoint's metadata
        counts updates of (``counters_since_delta_snapshot``), those it stores a snapshot of,
        and those kept before."""
        values = checkpoint["channel_values"]
        counted = cast(Mapping[str, Any], metadata.get("counters_since_delta_snapshot") or {})
        names = {*kept, *counted, *(k for k, v in values.items() if isinstance(v, _DeltaSnapshot))}
        deltas: dict[str, Any] = {}
        for name in sorted(names):
            if name in values:  # stored whole: the history starts again from it
                deltas[name] = {"seed": self._dumped(values[name]), "writes": []}
                continue
            entry = kept.get(name) or {"seed": None, "writes": []}
            added = [[w[1], w[4]] for w in applied if w[3] == name]
            deltas[name] = {**entry, "writes": [*entry["writes"], *added]} if added else entry
        return deltas

    def _delta_history(
        self, record: Mapping[str, Any], checkpoint_id: str, channels: Sequence[str]
    ) -> dict[str, Any]:
        """Each of ``channels`` at the kept checkpoint ``checkpoint_id``, as ``deltas`` keeps
        one (its last stored value and the writes applied since): the latest's and the first
        kept one's as kept; any other's from the writes applied after each checkpoint before
        it, back to the nearest that stores the channel whole — or to the first one kept
        (LangGraph's own walk of the parent chain, over what the record holds)."""
        kept = _kept_checkpoints(record)
        target = kept.get(checkpoint_id) or {}
        if "deltas" in target:  # the latest, or the first one kept: as it was rebuilt
            return {name: target["deltas"].get(name) or _EMPTY for name in channels}
        found: dict[str, Any] = {name: {"seed": None, "writes": []} for name in channels}
        left = set(channels)
        cursor = kept.get(str(target.get("parent")))
        while cursor is not None and left:
            applied = sorted(cursor.get("writes", []), key=lambda w: (w[5], w[2]))
            values = self._loaded(cursor["checkpoint"])["channel_values"]
            base = cursor.get("deltas") or {}
            for name in sorted(left):
                added = [[w[1], w[4]] for w in applied if w[0] == cursor["id"] and w[3] == name]
                entry = found[name]
                entry["writes"] = [*added, *entry["writes"]]
                if name in values:  # stored whole: the history starts from it
                    entry["seed"] = self._dumped(values[name])
                elif name in base:  # the first checkpoint kept: what it was rebuilt from
                    entry["seed"] = base[name]["seed"]
                    entry["writes"] = [*base[name]["writes"], *entry["writes"]]
                else:
                    continue
                left.discard(name)
            cursor = kept.get(str(cursor.get("parent")))
        return found

    def get_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        """The delta channels' last stored values and the writes since, at a kept checkpoint
        (the latest when the config names none; one not kept: nothing)."""
        thread_id, ns = _where(config)
        record = self._slot(thread_id).get(ns) or {}
        wanted = str(get_checkpoint_id(config) or record.get("id"))
        deltas = (
            self._delta_history(record, wanted, channels)
            if wanted in _kept_checkpoints(record)
            else {}
        )
        found: dict[str, DeltaChannelHistory] = {}
        for name in channels:
            entry = deltas.get(name) or _EMPTY
            history: DeltaChannelHistory = {
                "writes": [(task, name, self._loaded(value)) for task, value in entry["writes"]]
            }
            if entry["seed"] is not None:
                history["seed"] = self._loaded(entry["seed"])
            found[name] = history
        return found

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        return self.get_delta_channel_history(config=config, channels=channels)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id, ns = _where(config)
        checkpoint_id = _configurable(config)["checkpoint_id"]
        latest = self._slot(thread_id).setdefault(ns, {})
        # an earlier checkpoint's (the thread continued from it) are kept with it
        record = next((r for r in latest.get("history", ()) if r["id"] == checkpoint_id), latest)
        kept: list[list[Any]] = record.setdefault("writes", [])
        # by (checkpoint, task, index), in the order kept: a write of a key it holds is the
        # same write (kept), unless a special one (a negative index), which replaces it
        found = {(w[0], w[1], w[2]): w for w in kept}
        for n, (channel, value) in enumerate(writes):
            index = WRITES_IDX_MAP.get(channel, n)
            key = (checkpoint_id, task_id, index)
            if key in found and index >= 0:
                continue
            found.pop(key, None)
            found[key] = [checkpoint_id, task_id, index, channel, self._dumped(value), task_path]
        kept[:] = found.values()

    def delete_thread(self, thread_id: str) -> None:
        """Forget a thread kept outside a run (a run's own goes with its journal)."""
        self._threads.pop(thread_id, None)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for found in self.list(config, filter=filter, before=before, limit=limit):
            yield found

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        saved = self.put(config, checkpoint, metadata, new_versions)
        runtime = current()
        if runtime is not None and runtime.run_id == _where(config)[0]:
            await runtime.progress(now=False)  # a worker's run: saved with its progress
        return saved

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)


#: A delta channel nothing is kept of.
_EMPTY: Final[Mapping[str, Any]] = {"seed": None, "writes": []}


def _kept_checkpoints(record: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """A namespace's kept checkpoints by id: its ``history`` and its latest (none: a record
    that holds only writes, or nothing)."""
    if record.get("id") is None:
        return {}
    return {r["id"]: r for r in (*record.get("history", ()), record)}


def _archived(record: Mapping[str, Any], *, first: bool) -> dict[str, Any]:
    """The latest checkpoint's ``record`` as its ``history`` keeps it once another follows:
    with the writes applied after it; its ``deltas`` only when it is the ``first`` kept (what
    every later one is rebuilt from: :meth:`RunCheckpointer._delta_history`)."""
    kept = {k: record[k] for k in ("id", "checkpoint", "metadata", "parent")}
    kept["writes"] = [w for w in record.get("writes", []) if w[0] == record["id"]]
    if first:
        kept["deltas"] = record.get("deltas") or {}
    return kept


def _where(config: RunnableConfig) -> tuple[str, str]:
    configurable = _configurable(config)
    return str(configurable["thread_id"]), str(configurable.get("checkpoint_ns", ""))


def _configurable(config: RunnableConfig) -> dict[str, Any]:
    return dict(config.get("configurable") or {})


def _config(thread_id: str, ns: str, checkpoint_id: str) -> RunnableConfig:
    """A kept checkpoint's config: every caller names the checkpoint."""
    return {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": ns,
            "checkpoint_id": checkpoint_id,
        }
    }


__all__ = [
    "CheckpointUnreadable",
    "ContextTooLarge",
    "FitWindow",
    "HarnessTools",
    "ModelHooks",
    "ReadTools",
    "RewindRefused",
    "RunCheckpointer",
    "StallGuard",
    "model_error",
    "step_limit",
]
