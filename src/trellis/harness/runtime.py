"""``trellis.current()``: the run a tool or a node is executing in.

The runtime is set for the duration of one attempt of one run (a ``ContextVar``, so every
task the framework spawns inherits it). It carries the run's identity, its memory scope, its
tools, its time (:meth:`Runtime.remaining`; inside a tool call, that call's
:attr:`~Runtime.idempotency_key`) and the one way to pause: :meth:`Runtime.ask`.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import json
import logging
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Collection, Hashable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final

import jsonpatch
from pydantic import BaseModel

from trellis.contracts import (
    AgentPaused,
    ConfigurationError,
    ErrorCategory,
    Interrupt,
    InterruptReason,
    InterruptResolution,
    ModelError,
    Option,
    RunEventType,
    ToolCall,
    ToolError,
    ToolSpec,
)
from trellis.harness import snapshots, telemetry
from trellis.harness.asking import Question
from trellis.harness.events import LOG, RunEvents
from trellis.harness.features import Feature
from trellis.harness.files import EVENT as FILE_EVENT
from trellis.harness.files import StoredFile, digest_of, scope
from trellis.harness.history import Said
from trellis.harness.identity import Identity
from trellis.harness.journal import (
    Made,
    Pending,
    Replay,
    approval_read,
    call_key,
    calling_ident,
    calling_key,
    content_key,
)
from trellis.runs import LeaseLostError, ValidationError

if TYPE_CHECKING:
    from pathlib import Path

    from trellis.contracts import RunRecord
    from trellis.harness.agent import Agent
    from trellis.harness.bridges.helpers import Helpers
    from trellis.harness.budget import Budget
    from trellis.harness.clients.memory import Permissions, RunMemory
    from trellis.harness.conversation import Steer
    from trellis.harness.frontend import Frontend
    from trellis.harness.governance.decision import Decision
    from trellis.harness.prompts import ResolvedPrompt
    from trellis.harness.sandbox.base import Sandbox
    from trellis.harness.schedules import Fired, ScheduleLimits
    from trellis.harness.skills import SkillSet
    from trellis.harness.tools.base import Tool
    from trellis.memory import MemoryContext
    from trellis.memory.models import ToolHints

log = logging.getLogger("trellis.run")

#: A table or diff larger than this (compact JSON) travels by reference: stored as a run
#: artifact in agent-runs (``payload_ref``), not inside the question.
INLINE_PAYLOAD_BYTES: Final = 16 * 1024

#: The tag of a framework's own tool that hands the work to another agent
#: (``adapters.base.HELPER``, kept here: the runtime imports no adapter).
HELPER: Final = "helper"
#: The tag of a tool the framework gives the model of itself, which the run's code did not bring
#: (Claude Code's and Kimi's built-ins, Deep Agents' own): of the run's tool set, but not of
#: what the run brought (:meth:`Runtime.own_tools`, ``adapters.base.BUILTIN``).
BUILTIN: Final = "builtin"
#: The first wait, and the longest, between tries to save the start of a call that does more
#: than read while agent-runs cannot be reached (:meth:`Runtime.saved_start`).
START_RETRY_SECONDS: Final = (1.0, 8.0)
#: The sleep those waits take (a test's clock replaces it).
_pause = asyncio.sleep
#: How often the journal is saved as progress after calls that only read (or model steps);
#: after a side-effecting call it is saved at once.
PROGRESS_SECONDS: Final = 20.0

#: The most one model call — a step, the provider's hosted tools it runs included — may go
#: without an answer when nothing tighter bounds it (a ``call_timeout``, the run's time left):
#: past it the step has stalled, and the run ends with a :class:`ModelTimeout`.
STALL_SECONDS: Final = 600.0
#: The most a run its schedule fired waits for its user's answer — to a question its agent
#: asks, or when its schedule waits for what nobody approved (``schedules.UNAPPROVED``): past
#: it the run ends ``TIMEOUT``, nobody answered (the interrupt's ``deadline``, which
#: agent-runs and ``LocalRuns`` keep).
UNANSWERED: Final = timedelta(hours=24)
#: The message a stalled step's watchdog cancels the attempt with.
STALLED: Final = "trellis: the model call stalled"
#: The run's last tool calls a kept file's record names (``Runtime.save_file``).
RECORDED_CALLS: Final = 20


class ModelTimeout(ModelError):
    """A model call (a step) got no answer within its bound: ``min(call timeout, the run's
    time left)``, else :data:`STALL_SECONDS`. A ``TIMEOUT`` error, retryable (a stalled
    provider may answer the next time); ``details``: the ``step`` and its ``seconds``."""

    code = "MODEL_TIMEOUT"
    category = ErrorCategory.TIMEOUT
    retryable = True


_current: ContextVar[Runtime | None] = ContextVar("trellis_runtime", default=None)


@dataclass(frozen=True, slots=True)
class _Call:
    """The tool or model call the code running now is in: when it must end (``time.monotonic``)
    and, for a tool call, its idempotency key, the id the run's stream gives it and the call
    as the model made it."""

    ends: float | None
    key: str | None
    ref: str | None = None
    made: Made | None = None


_call: ContextVar[_Call | None] = ContextVar("trellis_call", default=None)


def current() -> Runtime | None:
    """The run this code executes in, or ``None`` outside a harness run."""
    return _current.get()


def add_context(runtime: Runtime, said: str | None) -> None:
    """``said`` after what ``runtime``'s context says already."""
    runtime.context = "\n\n".join(p for p in (runtime.pushed_context, said) if p)


class Paused(AgentPaused):
    """Raised by :meth:`Runtime.ask` to stop the run until a person answers. Frameworks that
    swallow it do not keep the run going: the harness checks the runtime, not the exception."""

    def __init__(self, interrupt: Interrupt) -> None:
        super().__init__(interrupt.question, expects=interrupt.expects, payload=interrupt.payload)
        self.interrupt = interrupt


Suspend = Callable[[dict[str, Any]], Any]


@dataclass(eq=False)
class Runtime:
    """One attempt of one run."""

    identity: Identity
    agent: Agent
    events: RunEvents
    replay: Replay
    attempt: int = 1
    run_memory: RunMemory | None = None
    #: the pushed memory context, as the framework's system message carries it (the run's
    #: own code reads it as :attr:`context`, the harness as :attr:`pushed_context`)
    _context: str | None = field(default=None, repr=False)
    #: the run's skills listing (``skills.told``), part of :attr:`context`: where the harness
    #: moves the context into the question (``middleware.with_question``) it is said after the
    #: instructions instead, never beside the user's message
    skills_said: str | None = field(default=None, repr=False)
    #: whether the run's own code read :attr:`context` (a function target, a graph's node)
    context_read: bool = field(default=False, repr=False)
    #: where memory keeps the conversation and the framework replays it as messages: the
    #: thread's recent messages (``[]``: none yet); with memory off, the conversation's
    #: earlier turns from the run store (``Agent.recalled``); ``None`` where it does not
    history: list[Said] | None = None
    #: the run continues the session its framework kept for the conversation's last turn
    #: (``Agent.sessions``: a Claude Agent SDK or ACP session), which holds the history
    continued: bool = False
    #: the runs whose turns the framework's own thread holds (``Adapter.held_runs``), read
    #: once by ``Agent.recalled`` where it keeps the turns itself; ``None``: not read, or it
    #: cannot say (every turn is then taken as held)
    framework_held: frozenset[str] | None = None
    #: what the conversation's earlier turns still wait on a person for, as the run's note
    #: lists it (``conversation.awaited``, ``Agent.waiting_noted``); ``None``: not listed
    awaited: list[str] | None = None
    #: the messages given to the run with ``mode="steer"`` that its framework took, in order
    steers: list[Steer] = field(default_factory=list)
    #: how far memory covered the question (its ``evidence_status``: ``COMPLETE``,
    #: ``INCOMPLETE``, ``INSUFFICIENT``), when a context was pushed
    evidence: str | None = None
    #: what the pushed memory context showed — its ``bundle_id`` and the ids of the memories
    #: in it (``memory_ids``) — kept with the run's outcome record so a person's verdict on
    #: the run cites them (``RunMemory.cited``); empty when nothing was pushed
    pushed: dict[str, Any] = field(default_factory=dict)
    #: the question the run is working on (memory queries, tool-call tasks)
    task: str = ""
    #: the documents the run's memory context draws its passages from (``document_ids=``;
    #: ``None``: every one its scope may read)
    document_ids: list[str] | None = None
    #: this run's tools by name (the agent's own, the MCP tools, the memory pull tools)
    toolbox: dict[str, Tool] = field(default_factory=dict)
    #: the tools the framework gives the model itself, beside the harness's (an OpenAI agent's
    #: own and hosted tools, its MCP servers' and handoffs', Claude's built-ins and its MCP
    #: servers', a graph's tool nodes', a Deep Agent's sub-agents'), by name: with the
    #: toolbox they are the run's tool set (:meth:`tool_set`)
    native: dict[str, ToolSpec] = field(default_factory=dict)
    #: the sources the run's code added (``agent.tools.use``), beside its agent's
    added: list[Any] = field(default_factory=list)
    #: what each object given to ``agent.tools.use`` added, by its id (the object held, so the
    #: id stays its own): a tool called again in the run joins it once
    joined: dict[int, tuple[Any, list[str]]] = field(default_factory=dict)
    #: memory's tool hints for the request: the run's tools that fit it, best first. Context on
    #: top of the tools the run has (``agent.fitting_line``), never a narrowing: every tool
    #: stays offered, and these are kept first only where the model's window cannot hold every
    #: tool's schema (``middleware.FitWindow``). What a ``tool_search`` finds joins them
    #: (:meth:`Tools.hints`)
    fitting: tuple[str, ...] = ()
    #: the tools this run has called, in any attempt (the journal keeps them across a pause)
    used: set[str] = field(default_factory=set)
    #: governance's action (``run``, ``announce``, ``ask``) on each call its framework runs
    #: itself, by the call's key (``journal.call_key``), as decided before it ran
    #: (``bridge.permitted``): what its ``execute_tool`` span says once it ran (``observed``)
    governed: dict[str, str] = field(default_factory=dict)
    #: the run's budget is spent (``budget.reached``: which limit): no new tool call starts,
    #: and the run ends ``PARTIAL``
    budget_spent: str | None = None
    #: the tokens of replies its framework reported that no result has accounted yet (Claude
    #: Code's, as they come: ``budget.noted``): the budget counts them (``budget.reached``)
    #: until their query's result accounts them, cost and all
    noted_tokens: int = 0
    #: the model's latest reply was cut at its output limit (its ``max_tokens``) before it gave
    #: an answer — what a run that ends with no answer says it ended for (``pipeline``)
    cut_off: bool = False
    #: the latest harness tool call (its key), how many times in a row it was made
    #: (``tools.bridge``: one made :data:`~trellis.harness.tools.bridge.MAX_REPEATS` times is
    #: not run again), the decision that made it last (:attr:`deciding`) and the framework's
    #: step it was made in (``Replay.here``)
    repeating: tuple[str, int, Hashable | None, str | None] = ("", 0, None, None)
    #: the run's answer was sent back once for figures nothing it was given holds
    #: (``middleware.figures_checked``): once a run, whatever its next answer says
    figures_checked: bool = False
    #: the answer sent back and the figures it was sent back for, until the model's next
    #: answer (``middleware.figures_checked``): kept when that one states them again
    figures_sent_back: tuple[Any, list[str]] | None = None
    #: the framework's own session cannot be continued: its provider refused the session's
    #: request and said a retry will not help (an ACP agent's failed turn) — not kept for the
    #: conversation's next turn (``pipeline._kept_session``)
    session_refused: bool = False
    #: the model the run's first reply was accounted with (``budget.account``): its agent's
    #: model where no builder named one (``Agent.called``)
    called: str | None = None
    #: the latest harness tool call that came back (its key) and how many times in a row it
    #: has failed — a call that failed each time it was made stalls its own tool, not the run
    #: (``tools.bridge._repeated``)
    failing: tuple[str, int] = ("", 0)
    #: the tools held back for the rest of the run: each stalled on a call that failed each
    #: time (``bridge.STALLED_ELSEWHERE``); offered no more (:meth:`offers`)
    withheld: set[str] = field(default_factory=set)
    #: set by an adapter whose framework says which decision a call comes from, the same for
    #: each execution its framework makes of that decision (a LangGraph task, run again by its
    #: ``RetryPolicy``): the call made again by the same decision is no repeat of it
    deciding: Callable[[], Hashable | None] | None = None
    #: the answers a person gave about this attempt's calls, by the decision each call is part
    #: of and what was asked (``tools.bridge``): the framework's own tries of that call again
    #: are answered by them, not asked again — one call, one question
    decided: dict[Hashable, InterruptResolution] = field(default_factory=dict)
    #: the stored prompts this attempt pinned (``Prompts.pin``: a ``ReAct``'s
    #: ``system_prompt=stored(...)``), by their journal key
    prompts: dict[str, ResolvedPrompt] = field(default_factory=dict)
    #: the sandbox this attempt's sandbox tools work in, once one of them ran (``sandbox``)
    sandbox: Sandbox | None = None
    #: set by an adapter whose framework can suspend itself (LangGraph ``interrupt``)
    suspend: Suspend | None = None
    #: the pause this attempt ended on
    pending: Pending | None = None
    #: what stopped a tool call a framework runs in a task of its own (a ``BaseException``
    #: that is no cancellation: the process ending), raised out of the attempt by its adapter
    #: (:meth:`raise_stopped`)
    stopped_by: BaseException | None = None
    #: the Code Mode scripts this attempt ran, each as (when it started, its step): their
    #: nested calls are read back from the gateway's log and recorded at their script's step
    code_mode_scripts: list[tuple[datetime, int | None]] = field(default_factory=list)
    #: the tool calls started on this attempt's stream and not ended there yet, by reference
    #: (``tools.bridge``: each ends once, the attempt's end closing any still under way)
    open_calls: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    #: the tool calls the attempt's end cut short (``tools.bridge``: cancelled, out of time,
    #: paused), as tool and arguments: said as not completed to the conversation's later turns
    #: (``chats.ran``)
    cut: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    #: how many model calls in a row have failed in this attempt (``accounting``: a reply
    #: ends the row): past one, something of the framework's tried a failed call again, so a
    #: failure that still ends the attempt is not run again on top (``pipeline._settled``)
    model_failures: int = 0
    #: the tool node calls under way of each model step of the run, by the step
    #: (``middleware.govern_tool_nodes``): a call that pauses waits for the others of its step
    beside: dict[Hashable, set[Any]] = field(default_factory=dict, repr=False)
    #: when each tool call of this attempt returned, by its reference (the framework's call
    #: id): the time the run record says it was fetched (``snapshots.FETCHED``)
    fetched: dict[str, datetime] = field(default_factory=dict)
    #: the tool each result this attempt kept came from, by its path (``tools.results.keep``):
    #: its table's name in a query (``tools.query.tables``); and when it was fetched (kept)
    kept_from: dict[str, str] = field(default_factory=dict)
    kept_at: dict[str, datetime] = field(default_factory=dict)
    #: the call each result this attempt kept is the result of, by its path: its tool's name and
    #: its arguments (``tools.results.keep``'s ``call``), what a view's source names it by
    kept_calls: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    #: the child run each sub-agent call of this attempt started, by the call's idempotency
    #: key (``subagents.SubAgent``): what its step names (``trail.py``)
    children_made: dict[str, str] = field(default_factory=dict)
    #: the skills the run was given, by name, and the version of each (``skills.pinned``)
    skill_versions: dict[str, str] = field(default_factory=dict)
    #: the sets of skills pinned for the run (``SkillSet.pinned``): its agent's, and those of
    #: each agent of its team that carries its own
    skill_sets: list[SkillSet] = field(default_factory=list, repr=False)
    #: whether the run was given an earlier run's addresses (``list_runs``, a starting note:
    #: ``tools.past_runs``): ``read_file`` and ``query_result`` are offered from then on
    runs_told: bool = False
    #: what the run is told of the files kept for its user (``tools.stored.noted``): its
    #: conversation's, or that other chats have some — ``None`` when there are none
    files_note: str | None = None
    #: the past tool results the memory context names (an earlier conversation's steps list:
    #: ``result msg_...``), which ``query_result(results=)`` loads (``tools.query``)
    past_results: tuple[str, ...] = ()
    #: the results the conversation's earlier turns saved in this process, by path
    #: (``Agent.results``): read and queried as the run's own (``tools.query.saved``)
    earlier_results: dict[str, str] = field(default_factory=dict)
    #: the results the conversation held by reference whose run, or artifact, the run store
    #: let go of as this run read them (``tools.query.load``), by path: the tool that returned
    #: each (``None``: not said), so a read of one says it is gone and what returned it
    results_gone: dict[str, str | None] = field(default_factory=dict)
    #: the folder, on the disk where the agent's own file tools run, that holds the run's kept
    #: results as files (``tools.query.told_path``): a CLI's (Claude Code's, Kimi Code's) — ``None``
    #: for an agent with no file tools of its own there
    results_folder: str | None = None
    #: the name the run's model is offered the harness's shell by where its framework's own
    #: shell takes ``sandbox_exec``'s place, run in the same sandbox (the OpenAI Agents SDK's
    #: ``ShellTool``: ``tools.convert.openai_agents.sdk_shell``) — ``None`` otherwise
    shell: str | None = None
    #: the run's agent declares ``ask_user`` (``ReAct(tools=[ask_user()])``): its model may ask
    #: though nobody is known to read the run (:attr:`may_ask`) — set by ``Agent.tools_for``
    asks_declared: bool = False
    #: the run's one ask is its framework's own question tool (``Adapter.asks``: Claude's and
    #: Kimi's ``AskUserQuestion``): the run's model has it and the run may ask
    #: (:attr:`may_ask`) — set by ``Agent.tools_for`` (``Agent._one_ask``); where it is not,
    #: the framework's own is not offered (disallowed, or not listed and declined)
    asks_natively: bool = False
    #: the graph state the run's conversation carries from turn to turn
    #: (``adapters.langgraph.CARRIED``): what its last turn ended with (``Agent.results`` in
    #: this process, the file store anywhere: ``pipeline``), then what the attempt's graph
    #: holds of it (its latest checkpoint; with no checkpointer, the state its turn ended with)
    carried: dict[str, Any] = field(default_factory=dict)
    #: the latest model reply's calls repeating an earlier one of it (the same tool, the same
    #: arguments), where its framework runs the reply's calls and the harness reads the reply
    #: (OpenAI Agents: ``hooks.openai_agents``), by what each call's tool is handed — its id,
    #: its tool, its arguments as the model wrote them: the earlier call's id, taken once by
    #: the repeat, which does not run (``tools.bridge.same``)
    repeats: dict[tuple[str, str, str], str] = field(default_factory=dict)
    #: the tools the run's model requests bind themselves that are neither the toolbox's nor
    #: its framework's own (a graph built by hand binding the harness's tools), by name, as
    #: the requests were seen (``middleware._earlier``): their freshness is read there too
    #: (``snapshots.declared_max_age``)
    bound: dict[str, ToolSpec] = field(default_factory=dict, repr=False)
    #: memory's thread as the attempt read it (``bridges.session.thread``: read once, for the
    #: out-of-date note and an OpenAI run's session alike), or why it could not be
    thread_read: Any = field(default=None, repr=False)
    #: what the attempt keeps of the calls its framework carries out on this machine, made on
    #: first use by the code that governs them (``tools.convert.openai_local.Local``)
    local_calls: Any = field(default=None, repr=False)
    #: the worker holding the run's lease, when a worker runs it, and that lease's length
    #: (what a progress checkpoint's heartbeat extends it by)
    worker_id: str | None = None
    lease_seconds: int | None = None
    #: the lease was lost while saving progress: the run stops and writes nothing more
    lease_lost: bool = False
    #: what this run turned off itself (``agent.run(without=)``, kept with its record; its
    #: sub-agents' runs inherit it) — its agent's are ``agent.without``
    without: frozenset[Feature] = frozenset()
    #: the framework's own run options, as its adapter hands them to its run call: the agent's
    #: (``h.wrap(framework_options=)``) with the run's own over them (``agent.run(
    #: framework_options=)``, kept with its record)
    framework_options: dict[str, Any] = field(default_factory=dict)
    started_at: datetime | None = None
    #: when the run must stop working (``time.monotonic``): what was left of its time limit
    #: and its deadline when the attempt began (``None``: neither)
    ends_at: float | None = None
    #: when the run must have ended (its ``deadline``), which a sub-agent's run inherits
    deadline: datetime | None = None
    #: the run whose tool call this run works in (a sub-agent's run, a nested run): its
    #: journal is kept in the parent's, and saved with the parent's progress
    parent: Runtime | None = None
    #: the most this run may spend: its own (``run(budget=)``, kept with its record), else its
    #: agent's (``h.wrap(budget=)``); ``None``: no cap
    budget: Budget | None = None
    #: the helpers the framework spawns in this attempt (``bridges.helpers``), once its
    #: adapter made them
    helpers: Helpers | None = None
    #: the task the attempt runs in (``agent.cancel`` cancels it), and why it was cancelled
    running_in: asyncio.Task[Any] | None = None
    cancelled: str | None = None
    _asked: int = 0
    _steps: int = 0
    #: the child runs this attempt started, by where it started them and their agent
    _children: Counter[tuple[str, str]] = field(default_factory=Counter, repr=False)
    _saved_at: float | None = None
    #: one progress save at a time, so a later save never lands before an earlier one
    _saving: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    #: the model calls under way, each with the watchdog that ends the attempt when it stalls
    _watched: dict[str, asyncio.TimerHandle] = field(default_factory=dict, repr=False)
    #: why the latest progress save failed (``None``: it did not), for :meth:`saved_start`
    _unsaved_error: Exception | None = field(default=None, repr=False)
    #: the spending saves under way (:meth:`spent_more`), and whether one is what holds
    #: :attr:`_saving` (a save of the spending alone: no journal taken)
    _spending: asyncio.Task[None] | None = field(default=None, repr=False)
    _spending_only: bool = field(default=False, repr=False)
    #: the attempt ended (:meth:`unwatched`): no spending save starts — its pause or end
    #: records what it spent
    _spending_closed: bool = field(default=False, repr=False)
    #: the replies accounted (:meth:`spent_more`), and how many of them a save has carried:
    #: what a read waits for (:meth:`spent_saved`), told as each save ends (``_spent_told``)
    _spent_count: int = field(default=0, repr=False)
    _spent_carried: int = field(default=0, repr=False)
    _spent_told: asyncio.Future[None] | None = field(default=None, repr=False)
    #: a spending save failed and was said (once in the run: the next progress save carries it)
    _spending_warned: bool = field(default=False, repr=False)
    #: the step that stalled (its watchdog cancelled the attempt): the attempt's error
    stalled: ModelTimeout | None = None
    #: what the run's front end gave it: its tools, context and state (``frontend.py``)
    frontend: Frontend | None = None
    #: the chat schedule that fired this run (``schedules.py``): whether it is delivered
    scheduled: Fired | None = None
    #: the schedule limits in force for the run's user, read as an attempt starts where it is
    #: offered a schedule tool (``schedules.held``): what it is told of them (``schedules.told``)
    schedule_limits: ScheduleLimits | None = None
    #: the run is a turn of a chat's own for a background task's outcome
    #: (``background.notify``): its input, the notification it gives the model
    notification: Said | None = None
    #: the run this one was rewound from (``Agent.rewind``): its question is that run's,
    #: recorded under that run's id — one question in memory, not a new turn
    rewound_from: str | None = None
    #: whether this attempt goes on with a person's answer, its own or one of the run's it works
    #: for: taken once for all the runs it is handed on to (``pipeline.engine_changed``)
    answered: bool = False
    #: its sub-agents' runs found paused that its journal does not know, each with its agent
    #: (``subagents.child_run``): looked at once this run pauses (``pipeline._engines_of_found``)
    found_paused: dict[str, tuple[Agent, RunRecord]] = field(default_factory=dict, repr=False)
    #: the background tasks this attempt started (``background.start``: their ids), counted
    #: with the conversation's unfinished ones before its task list says them
    tasks_started: set[str] = field(default_factory=set, repr=False)
    #: what the person allowed for this conversation in its runs (``conversation.allowed``),
    #: once read in this attempt
    #: — each with the shape of the tool it was allowed for (``None``: not known)
    allowed: Mapping[str, str | None] | None = field(default=None, repr=False)
    #: the conversation's earlier turns a replay holds (``conversation.ended``: an ``Ended``),
    #: once read in this attempt
    turns: Any = field(default=None, repr=False)
    #: what its user allowed always (the memory service's tool permissions:
    #: ``tools.bridge._always``), once read in this attempt
    always: Permissions | None = field(default=None, repr=False)
    #: the credentials hook's headers, per target, for this run only (``credentials.py``)
    credentials: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict, repr=False)
    _state: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.frontend is not None:
            self._state = copy.deepcopy(self.frontend.state)

    # ------------------------------------------------------------------ the front end's state
    @property
    def state(self) -> Any:
        """The front end's shared state (AG-UI ``state``) as the run has it now; ``None``
        without one. Set it to change it: each change is streamed — ``STATE_DELTA`` (a JSON
        Patch from the state before) or, where either is not a JSON object or array,
        ``STATE_SNAPSHOT``."""
        return self._state

    @state.setter
    def state(self, value: Any) -> None:
        if value == self._state:
            return
        operations = _patch(self._state, value)
        self._state = copy.deepcopy(value)  # a change made in place later is a change too
        if operations is None:
            self.events.emit(RunEventType.STATE_SNAPSHOT, data={"snapshot": self._state})
        else:
            self.events.emit(RunEventType.STATE_DELTA, data={"delta": operations})

    # ------------------------------------------------------------------ the memory context
    @property
    def context(self) -> str | None:
        """The memory context pushed for this run, as the framework's system message carries
        it: a function target whose input is text (and a graph's node, whose input has no
        ``messages``) reads it here, where the harness could not put it into the input."""
        self.context_read = True
        return self._context

    @context.setter
    def context(self, value: str | None) -> None:
        self._context = value

    @property
    def pushed_context(self) -> str | None:
        """:attr:`context` as the harness reads it (not the run's own code reading it)."""
        return self._context

    # ------------------------------------------------------------------ identity
    @property
    def run_id(self) -> str:
        return self.identity.run_id

    @property
    def agent_id(self) -> str:
        return self.identity.agent_id

    @property
    def user(self) -> str:
        return self.identity.user

    @property
    def thread(self) -> str | None:
        return self.identity.thread

    @property
    def conversation(self) -> str:
        """The key the run's conversation keeps its state under (``Identity.conversation``)."""
        return self.identity.conversation

    def steered(self) -> list[Steer]:
        """The messages sent to the run's conversation with ``mode="steer"`` since its
        framework last looked (at one of its steps), now taken: its answer answers them."""
        taken = self.agent.turns.steered(self.conversation, self.run_id)
        self.steers.extend(taken)
        return taken

    @property
    def tenant(self) -> str:
        return self.identity.tenant

    @property
    def trace_run(self) -> str:
        """The run whose trace this run's spans and scores are in: a sub-agent's run is in its
        parent's."""
        return self.run_id if self.parent is None else self.parent.trace_run

    # ------------------------------------------------------------------ services
    @property
    def memory(self) -> MemoryContext:
        """The memory service in this run's scope (the SDK's verbs)."""
        if self.run_memory is None:
            raise ConfigurationError(
                "memory is off for this run: set MEMORY_URL (and leave it out of without=)"
            )
        return self.run_memory.ctx

    @property
    def attended(self) -> bool:
        """Whether a person is known to read this run and answer what it asks: a chat front
        end started it (``serve_chat``, which shows a pause and takes its answer:
        :attr:`frontend`), and no schedule fired it. Unknown is no: a run started from code
        (``run``, ``stream``), queued (``start``), fired, called over A2A or by another run
        may pause with nobody to resume it."""
        return self.frontend is not None and self.fired is None

    @property
    def fired(self) -> Fired | None:
        """The schedule whose fire this run works for: the one that fired it, or for a child
        run (a sub-agent's) its root's — the one answer every decision of what a run working
        for a fired run is offered, told and refused reads (``Agent.tools_for``,
        ``schedules.told``, ``tools.bridge``)."""
        return self.root().scheduled

    @property
    def may_ask(self) -> bool:
        """Whether the run's model may ask its user (``ask_user``, or its framework's own
        question tool: Claude's and Kimi's ``AskUserQuestion``): a person is known to read the
        run (:attr:`attended`), or its agent declares asking (:attr:`asks_declared`) — then a
        question waits for its answer as any pause does, or for its deadline in a fired run.
        The one rule every adapter's ask follows."""
        return self.attended or self.asks_declared

    @property
    def asks_with_ask_user(self) -> bool:
        """Whether the harness's ``ask_user`` is this run's ask wherever the harness gives it
        (``Agent.tools_for`` adds it, a graph built with it binds it, ``middleware`` offers it,
        ``tools.bridge`` runs it): the run may ask (:attr:`may_ask`) and its framework's own
        question tool is not its ask (:attr:`asks_natively`). The one answer each of them
        reads."""
        return self.may_ask and not self.asks_natively

    def uses(self, feature: Feature) -> bool:
        """Whether ``feature`` is on for this run: neither the run nor its agent turned it off
        (``without=``)."""
        return feature not in self.without and feature not in self.agent.without

    @property
    def tools(self) -> Tools:
        return Tools(self)

    def log(self, message: str, **fields: Any) -> None:
        """A line in the run's log and on its event stream."""
        log.info("%s", message, extra={"run_id": self.run_id, **fields})
        self.events.custom(LOG, message=message, **fields)

    def tool_names(self) -> list[str]:
        """The run's own harness tools (the built-in ones, the memory service's pull tools and
        the schedule tools, are not candidates)."""
        return [name for name, found in self.toolbox.items() if not _built_in(found)]

    def tool_set(self) -> list[str]:
        """The run's tool set: its harness tools (:meth:`tool_names`) and the framework's own
        (:attr:`native`), each once — what the tool hints and ``tool_search`` choose among."""
        return list(dict.fromkeys([*self.tool_names(), *self.native]))

    def own_tools(self) -> list[str]:
        """The run's tool set (:meth:`tool_set`) less its framework's built-ins
        (:data:`BUILTIN`): the tools the run brought."""
        return [
            n for n in self.tool_set() if BUILTIN not in getattr(self.native.get(n), "tags", ())
        ]

    def offers(self, name: str) -> bool:
        """Whether the model is offered ``name`` now (per turn where the framework allows):
        every tool is, but one held back at its stall (:attr:`withheld`). Memory's hints take
        none away (:attr:`fitting`)."""
        return name not in self.withheld

    def child_number(self, place: str, agent_id: str) -> int:
        """How many runs of ``agent_id`` this attempt started at ``place`` (a tool call's key,
        or the run's id) before this one: the same in every attempt that makes the same
        calls, so a re-run finds each child again (``subagents.child_run``)."""
        n = self._children[(place, agent_id)]
        self._children[(place, agent_id)] = n + 1
        return n

    def next_step(self, count: int = 1) -> int:
        """The number of the run's next call — the first of ``count`` calls made at once,
        numbered in their order."""
        first = self._steps + 1
        self._steps += count
        return first

    # ------------------------------------------------------------------ time
    @property
    def idempotency_key(self) -> str | None:
        """Inside a tool call: its idempotency key — the same for that call in every attempt
        of the run (re-run after a pause or a crash), different for every other call (another
        run's, a second identical call of this run). Hand it to the service the tool calls,
        which then performs a repeated request once (OpenAPI tools send it as
        ``Idempotency-Key``). ``None`` outside a tool call."""
        call = _call.get()
        return call.key if call is not None else None

    @property
    def call_id(self) -> str | None:
        """Inside a tool call: the id its ``TOOL_CALL_*`` events carry (the framework's call
        id, else the run's and the call's step). ``None`` outside a tool call."""
        call = _call.get()
        return call.ref if call is not None else None

    def remaining(self) -> float | None:
        """The seconds the code running now may still take: what is left of the run's time
        (its ``timeout`` and ``deadline``) and of the tool or model call it is in; ``None``
        when nothing limits it."""
        call = _call.get()
        ends = [t for t in (self.ends_at, call.ends if call else None) if t is not None]
        if not ends:
            return None
        return max(0.0, min(ends) - time.monotonic())

    @contextlib.asynccontextmanager
    async def limited(
        self,
        seconds: float | None,
        *,
        key: str | None = None,
        ref: str | None = None,
        made: Made | None = None,
    ) -> AsyncIterator[None]:
        """The code inside — a tool call (``key``: its idempotency key, ``ref``: its id on the
        stream, ``made``: the call as the model made it) or a model call —
        takes at most ``seconds`` (``None``: no limit of its own), or raises ``TimeoutError``;
        the run's own time bounds it as well (the pipeline stops the run)."""
        own = None if seconds is None else time.monotonic() + seconds
        outer = _call.get()
        ends = [t for t in (own, outer.ends if outer else None) if t is not None]
        token = _call.set(_Call(min(ends) if ends else None, key, ref, made))
        try:
            async with asyncio.timeout(seconds):
                yield
        finally:
            _call.reset(token)

    @contextlib.asynccontextmanager
    async def asking_within(self, tool: str, args: dict[str, Any]) -> AsyncIterator[Made]:
        """The code inside asks a person on behalf of a call its framework runs itself
        (``tool``, ``args``: Claude Code's ``AskUserQuestion``, the plan an ACP agent presents
        for review): the call as the model made it. A pause in here is that call's
        (``Pending.inside``): the resumed session is told to make it again, the call it then
        makes — in other words, perhaps — is the one the person answered (``Replay.made``),
        and what it reads of the journal is its own (``Replay.calling``). Left without a
        pause, the call ran to its end."""
        made = self.replay.made(tool, args)
        async with self.limited(None, made=made):
            # the same call's check goes on after its framework's own decision (Claude Code's
            # ``PreToolUse``): a pause in here puts back what that read too, its hooks' verdict
            with self.replay.calling(call_key(tool, made.args), again=True):
                yield made
        self.replay.ended(made)

    def raise_stopped(self) -> None:
        """Raise what stopped one of this attempt's tool calls in a framework's own task
        (:attr:`stopped_by`), once one did: the attempt ends with it, as a framework that runs
        the call in the attempt's own task ends it."""
        if self.stopped_by is not None:
            raise self.stopped_by

    # ------------------------------------------------------------------ stalls

    def model_started(self, key: str, seconds: float | None = None) -> None:
        """A model call (``key``: the framework's id of it) began: its watchdog ends the
        attempt with a :class:`ModelTimeout` unless :meth:`model_ended` comes within
        ``seconds`` (else :data:`STALL_SECONDS`). The run's own time left bounds it too: the
        run ends ``TIMEOUT`` when that comes first. A key already watched is watched anew.
        Once a save found the run's lease lost, the call does not start (``LeaseLostError``):
        another worker may hold the run."""
        self._lease_held()
        if self._elsewhere(self.model_started, key, seconds):
            return
        self.model_ended(key)
        bound = STALL_SECONDS if seconds is None else seconds
        loop = asyncio.get_running_loop()
        self._watched[key] = loop.call_later(bound, self._stall, key, bound)

    def model_ended(self, key: str) -> None:
        """The model call ``key`` answered (or failed): its watchdog is off."""
        if self._elsewhere(self.model_ended, key):
            return
        found = self._watched.pop(key, None)
        if found is not None:
            found.cancel()

    def _elsewhere(self, then: Callable[..., None], *args: Any) -> bool:
        """Whether this is called outside the run's event loop — a model called in a graph's
        sync node, which LangGraph runs in a thread — and ``then(*args)`` was handed to the
        run's loop to do there."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            assert self.running_in is not None  # a run's runtime runs in its task
            self.running_in.get_loop().call_soon_threadsafe(then, *args)
            return True
        return False

    def unwatched(self) -> None:
        """The attempt ended: every watchdog still on is off, and no spending save starts
        (how the attempt ended says what it spent: :meth:`spending_ended`)."""
        for handle in self._watched.values():
            handle.cancel()
        self._watched.clear()
        self._spending_closed = True

    async def spending_ended(self) -> None:
        """Before the attempt writes how it ended — its pause or its end, or nothing as its
        worker hands the run back: no spending save starts any more, and the one under way
        has its answer first. It is not cut off: a heartbeat already sent may still be
        applied, and applied after that write — after the run went back on the queue and
        this worker claimed it again — it would put this attempt's checkpoint back over the
        next one's."""
        self._spending_closed = True
        task = self._spending
        if task is not None and not task.done():
            await asyncio.wait([task])

    def _stall(self, key: str, seconds: float) -> None:
        self._watched.pop(key, None)
        task = self.running_in
        if self.stalled is not None or task is None or task.done():
            return
        self.stalled = ModelTimeout(
            f"the model did not answer within {seconds:g}s: the step stalled",
            details={"step": key, "seconds": seconds},
            source=self.agent.adapter.name,
        )
        log.warning("run %s: %s", self.run_id, self.stalled.message)
        self.events.warning(ModelTimeout.code.lower(), self.stalled.message)
        attributes = {"trellis.step": key, "trellis.step.seconds": seconds}
        telemetry.failure(
            self.trace_run, self.run_id, "model_timeout", self.stalled.message, attributes
        )
        task.cancel(STALLED)

    # ------------------------------------------------------------------ progress
    async def progress(self, *, now: bool) -> None:
        """Save the journal as the run's progress checkpoint, on a heartbeat of the worker's
        lease (a worker's run only: nobody resumes an in-process run after its process died).
        ``now`` after a side-effecting call — the attempt after a crash replays it instead of
        running it again; otherwise at most every :data:`PROGRESS_SECONDS`. A save sends only
        what changed since the last one (``Journal.save``), and nothing when nothing did; one
        that waited for a save under way is made whatever the interval. A refused save is a
        warning (the run goes on; the next save tries again); a lost lease stops the run
        (``LeaseLostError``). A sub-agent's run saves its parent's progress, which holds its
        journal. Saves made at once (tools running together) go one at a time."""
        try:
            if self.parent is not None:
                await self.parent.progress(now=now)
                return
            # a save that waits for one under way is never put off: that one's journal was
            # taken before this change (a graph checkpoint written during its upload) — unless
            # it saves the spending alone, which takes no journal
            behind = self._saving.locked() and not self._spending_only
            async with self._saving:
                await self._saved(now=now or behind)
        except LeaseLostError:
            self.lease_lost = True
            raise

    async def _saved(self, *, now: bool) -> None:
        if self.worker_id is None or self.lease_seconds is None:
            return
        clock = time.monotonic()
        if not now and self._saved_at is not None and clock - self._saved_at < PROGRESS_SECONDS:
            return
        runs = self.agent.harness.runs
        journal = self.replay.journal
        try:
            counted = self._spent_count  # the replies the journal saved now holds
            save = await journal.save(
                runs.artifacts, self.run_id, worker_id=self.worker_id, tenant=self.tenant
            )
            if save is None:  # nothing changed since the last save: nothing to send
                self._saved_at = clock
                self._carried(counted)
                return
            await self._beat(save.checkpoint)
            journal.saved(save)
        except LeaseLostError:
            raise
        except Exception as exc:
            self._unsaved_error = exc
            self._unsaved(f"{type(exc).__name__}: {exc}")
            return
        self._saved_at = clock
        self._carried(counted)

    async def _beat(self, checkpoint: dict[str, Any]) -> None:
        """The progress saved on the run's heartbeat, with the events not in its log yet in
        its transaction (``RunLog.unsent``: a worker killed right after a step leaves both or
        neither). An agent-runs that refuses the events (a release before it took them) is
        sent the progress alone, from then on, and the events reach the log as appends."""
        assert self.worker_id is not None and self.lease_seconds is not None
        harness = self.agent.harness
        unsent = None if harness._saves_without_events else self.events.unsent
        shown = unsent() if unsent is not None else []
        beat = functools.partial(
            harness.runs.heartbeat,
            self.run_id,
            self.worker_id,
            lease_seconds=self.lease_seconds,
            checkpoint=checkpoint,
            tenant=self.tenant,
        )
        if not shown:
            await beat()
            return
        try:
            await beat(events=shown)
        except ValidationError:
            harness._saves_without_events = True
            log.info("agent-runs takes no events on a heartbeat: progress is saved without them")
            await beat()

    def spent_more(self) -> None:
        """A model reply was accounted (``budget.account``): what the run has spent is saved,
        on its own (:meth:`_send_spent`), so a worker that dies before its next progress save
        does not take the reply's spending with it — a worker's run only, saved by the run
        its sub-agents' runs work inside, and only while its attempt goes on. In a task of
        its own, the attempt not held up; the replies accounted while one is under way go
        with the next (one at a time)."""
        root = self.root()
        if root.worker_id is None or root.lease_seconds is None or root.lease_lost:
            return
        if root._spending_closed or self._elsewhere(self.spent_more):  # a sync node's thread
            return
        root._spent_count += 1
        if root._spending is None or root._spending.done():
            root._spending = asyncio.get_running_loop().create_task(root._send_spent())

    async def spent_saved(self) -> None:
        """The replies accounted before now saved (:meth:`spent_more`): before a call that
        only reads runs — a worker that dies in it has had their spending saved. It waits
        for the save that carries them alone (the one under way, else the next), not for
        those of replies accounted meanwhile, and not at all when one did or when a save
        failed (the next carries them). Once a save found the lease lost, the call does not
        run (``LeaseLostError``). A call that does more than read saves the whole journal
        before it runs (:meth:`saved_start`)."""
        root = self.root()
        self._lease_held()
        counted = root._spent_count
        while root._spent_carried < counted:
            task = root._spending
            if task is None or task.done():
                break
            if root._spent_told is None:
                root._spent_told = asyncio.get_running_loop().create_future()
            await asyncio.wait([task, root._spent_told], return_when=asyncio.FIRST_COMPLETED)
        self._lease_held()

    def _carried(self, counted: int) -> None:
        """A save carried the first ``counted`` replies' spending: the reads that wait for
        them go on."""
        self._spent_carried = max(self._spent_carried, counted)
        told, self._spent_told = self._spent_told, None
        if told is not None:
            told.set_result(None)

    def _lease_held(self) -> None:
        root = self.root()
        if root.lease_lost:
            raise LeaseLostError(
                f"{root.worker_id} lost the lease on {root.run_id}: nothing written",
                code="LEASE_LOST",
                status=409,
            )

    async def _send_spent(self) -> None:
        """What the run has spent, sent with a heartbeat of its lease while replies are
        accounted that no save carried: one small segment of it after the segments the run
        store holds (``Journal.save_spending``), the previous spending segment replaced — a
        checkpoint of segments alone, as every save sends; with no segments to add to
        (before the first save, or a chain as long as a save keeps), the journal is saved
        whole (:meth:`progress`). A save that fails is not tried again: the next one carries
        the spending, and the failure is a warning once in the run (a lost lease stops the
        run at its next model call, read or save, and no more spending is sent). Not once the
        attempt ended: its pause or end records the spending."""
        while self._spent_carried < self._spent_count:
            async with self._saving:
                if self.lease_lost or self._spending_closed:
                    return
                counted = self._spent_count
                if not await self._spending_sent(counted):
                    return

    async def _spending_sent(self, counted: int) -> bool:
        """Whether the save of the first ``counted`` replies' spending went: one is made
        (:meth:`_send_spent`)."""
        journal, runs = self.replay.journal, self.agent.harness.runs
        try:
            if not journal.spends_alone():
                await self._saved(now=True)  # a failure said there
                return self._spent_carried >= counted
            self._spending_only = True
            save = await journal.save_spending(
                runs.artifacts, self.run_id, worker_id=self.worker_id, tenant=self.tenant
            )
            if save is not None:  # else the spending is what the run store holds
                if self._spending_closed:  # the attempt's end records it
                    return False
                await runs.heartbeat(
                    self.run_id,
                    self.worker_id or "",
                    lease_seconds=self.lease_seconds or 0,
                    checkpoint=save.checkpoint,
                    tenant=self.tenant,
                )
                journal.spending_saved(save)
        except LeaseLostError:
            self.lease_lost = True
            return False
        except Exception as exc:  # the next save carries it
            self._spending_unsaved(exc)
            return False
        finally:
            self._spending_only = False
        self._carried(counted)
        return True

    def _spending_unsaved(self, exc: Exception) -> None:
        why = f"what it spent: {type(exc).__name__}: {exc}"
        if self._spending_warned:
            log.debug("progress of run %s not saved: %s", self.run_id, why)
            return
        self._spending_warned = True
        self._unsaved(why)

    def root(self) -> Runtime:
        """The run this one works inside: its parent's root, for a child run (a sub-agent's);
        itself, for a run of its own — what the user's turn is."""
        root = self
        while root.parent is not None:
            root = root.parent
        return root

    async def saved_start(self) -> bool:
        """Save the journal before a call that does more than read runs, so the attempt after a
        crash knows it was running (:meth:`progress`, ``now``). While agent-runs cannot be
        reached (a save that may pass later) it tries again, waiting longer each time, for up
        to half the lease: past the lease another worker may take the run, and finding no start
        it would run the call again. ``False`` then: the call must not run. A save refused for
        good (one that will not pass) is a warning, as for any save, and the call runs; an
        in-process run saves no progress (nobody resumes it elsewhere)."""
        root = self.root()
        began, slept = time.monotonic(), 0.0
        wait, longest = START_RETRY_SECONDS
        while True:
            root._unsaved_error = None
            await self.progress(now=True)
            error = root._unsaved_error
            if error is None or not getattr(error, "retryable", False):
                return True
            if max(time.monotonic() - began, slept) + wait > (root.lease_seconds or 0) / 2:
                return False
            await _pause(wait)
            slept += wait
            wait = min(wait * 2, longest)

    def _unsaved(self, why: str) -> None:
        message = f"progress of run {self.run_id} not saved: {why}"
        log.warning("%s", message)
        self.events.warning("progress_unsaved", message)

    # ------------------------------------------------------------------ pausing
    async def ask(
        self,
        question: str,
        *,
        expects: dict[str, Any] | None = None,
        form: type[BaseModel] | None = None,
        table: Sequence[dict[str, Any]] | None = None,
        diff: tuple[Any, Any] | None = None,
        options: Sequence[Option | str] | None = None,
        multiple: bool = False,
        ui_schema: dict[str, Any] | None = None,
        component: str | None = None,
        props: dict[str, Any] | None = None,
        assignee: str | None = None,
        deadline: datetime | None = None,
        escalate_to: str | None = None,
        source: Mapping[str, str] | None = None,
    ) -> Any:
        """Ask a person and wait for the answer: the run pauses here, and on resume this call
        returns what they answered (the edited value for a review; a list of values with
        ``multiple``; an instance of ``form``, a pydantic model whose JSON Schema is
        ``expects``). A cancellation ends the run.

        What the person sees follows from what is asked (``trellis.harness.asking.Question``):
        ``options`` (strings or ``Option(value, label, description)``) a choice, ``table`` a
        table, ``diff=(before, after)`` a diff, otherwise a form (``expects`` or ``form`` its
        schema, ``ui_schema`` its widget hints). ``component`` names your own screen and
        ``props`` its data: a surface that has it renders it, any other the control above. A
        table or diff with ``expects`` is a review. It is the run's user's to answer unless
        ``assignee`` names someone else (``user:…``, ``role:…``), by ``deadline`` (in a run
        its schedule fired, :data:`UNANSWERED` from now unless given); ``source`` says who asked
        (the payload's ``asking.SOURCE``: ``ask_user``'s, a framework's own question tool's).
        A question that cannot be asked as given (an ``expects`` that is not a JSON Schema,
        ``props`` without a ``component``...) is refused here (``ConfigurationError``, saying
        why); an answer must fit it (``Agent.resume``)."""
        asked = Question(
            question,
            expects=expects,
            form=form,
            table=table,
            diff=diff,
            options=list(options or []),
            multiple=multiple,
            ui_schema=ui_schema,
            component=component,
            props=props,
            assignee=assignee or principal(self.user),
            deadline=deadline or self._answered_by(),
            escalate_to=escalate_to,
            source=source,
        )
        resolution = await self.interrupt(asked.key, payload=asked.payload, **asked.fields())
        return asked.answer(resolution)

    async def approve(
        self, call: ToolCall, decision: Decision, choices: Sequence[Option] = ()
    ) -> InterruptResolution:
        """Ask for approval of a tool call (the bridge's pause): the question is governance's
        (``Decision.question``), whose it is and the screen it is reviewed on a hook's ``Ask``
        (else anyone's, the approval control). ``choices``: what the person picks from
        (``governance.decision.choices``), offered as the interrupt's options and said after
        the question, for plain chat. A call a helper the framework spawned makes names the
        helper in the payload (``bridges.helpers.named``)."""
        from trellis.harness.bridges.helpers import named  # noqa: PLC0415 - a cycle
        from trellis.harness.governance.decision import SAID  # noqa: PLC0415 - a cycle

        said = SAID.get(tuple(choices))
        resolution = await self.interrupt(
            content_key("approve", call.tool, call.args),
            # a helper's call: the payload names the helper, whose run recorded it
            payload=named(self),
            reason=InterruptReason.APPROVAL,
            question=decision.question if said is None else f"{decision.question} {said}",
            ui="approve",
            options=list(choices),
            tool_call=call,
            assignee=decision.assignee,
            component=decision.component,
            props=None if decision.props is None else dict(decision.props),
            deadline=self._answered_by(),
        )
        approval_read(call)  # answered (a pause raises): for ``journal.approvals_read``
        return resolution

    def _answered_by(self) -> datetime | None:
        """When a question or an approval in an unattended run must be answered
        (:data:`UNANSWERED` from now): in a run its schedule fired, ``None`` in any other."""
        # a child run waits as its parent's schedule does
        return None if self.fired is None else datetime.now(UTC) + UNANSWERED

    def files_folder(self) -> str:
        """Where this run's files are kept in the store: its tenant, user, conversation and run
        (``files.scope``)."""
        return scope(self.tenant, self.user, self.conversation, self.run_id)

    async def wrote_file(self, path: Path | None, *, boxed: bool = False) -> None:
        """A file tool of the run's framework just wrote ``path``, directly in the folder it
        works in (``governance.shell.Shell.made``: a bare name there, what a user names
        without a place; ``None``: no such file): noted in the run's journal with what the
        call left there, to be kept for the run's user — once, however often it is written
        (``sandbox.delivered``). ``boxed``: the folder is in the run's own sandbox, which no
        other run writes; else this machine's, which other runs may share, so what is kept
        later is checked against this."""
        if path is None:
            return
        left = "" if boxed else await asyncio.to_thread(digest_of, path)
        if left is not None:
            self.replay.journal.written[str(path)] = left

    async def save_file(
        self,
        name: str,
        data: bytes,
        *,
        source: str,
        content_type: str | None = None,
        made: dict[str, Any] | None = None,
    ) -> StoredFile:
        """Keep ``data`` as the file ``name`` for the run's user (``harness.files``: stored, never
        parsed or remembered), named in the run's journal and announced on its stream (the
        ``file`` event: the file's name, size, media type, source), where AG-UI serves it
        (``GET .../runs/{run_id}/files/{name}``). ``source``: what made it (a tool's name);
        ``made``: how (``query_result``'s query, the results it read). Beside it is kept its
        record (``FileStore.record``): the run, when, ``source``, ``made`` and the run's last
        :data:`RECORDED_CALLS` tool calls, so a later run reads how it was made. A sub-agent's
        run, working in its parent's tool call (:attr:`parent`), keeps it for the run its user
        watches: with that run, on its stream, served by its agent — its own run named in the
        record (``by_run``)."""
        if self.parent is not None:
            return await self.parent.save_file(
                name,
                data,
                source=source,
                content_type=content_type,
                made={"by_run": self.run_id, **(made or {})},
            )
        files, folder = self.agent.harness.files, self.files_folder()
        stored = await files.put(folder, name, data, source=source, content_type=content_type)
        calls = self.replay.journal.trajectory[-RECORDED_CALLS:]
        await files.keep_record(
            folder,
            name,
            {
                "run": self.run_id,
                "saved_at": snapshots.now().isoformat(),
                "source": source,
                **(made or {}),
                "calls": [
                    {"tool": c.tool, "args": c.args, "status": o.status.value} for c, o in calls
                ],
            },
        )
        kept, making = self.replay.journal.files, calling_key()  # the call that made it, if any
        made_by = {"call": making} if making is not None else {}
        kept[:] = [f for f in kept if f["name"] != name] + [{**stored.model_dump(), **made_by}]
        announced = stored.model_dump(exclude={"name"})
        self.events.custom(FILE_EVENT, file=stored.name, **announced)
        return stored

    async def interrupt(
        self, key: str, *, payload: dict[str, Any] | None = None, **fields: Any
    ) -> InterruptResolution:
        """The one pause: an answer already given (a re-run), the framework's own suspension,
        or a :class:`Paused` that ends this attempt. A ``payload`` larger than
        :data:`INLINE_PAYLOAD_BYTES` is stored as a run artifact and travels as
        ``payload_ref``."""
        answered = self.replay.answer(key)
        if answered is not None:
            return answered
        self._asked += 1
        ident = interrupt_id(self.run_id, self.attempt, self._asked)
        if payload is not None:
            data = json.dumps(payload, default=str, separators=(",", ":")).encode()
            if len(data) <= INLINE_PAYLOAD_BYTES:
                fields["payload"] = payload
            else:
                fields["payload_ref"] = await self.agent.harness.runs.artifacts.upload(
                    self.run_id, data, worker_id=self.worker_id, tenant=self.tenant
                )
        interrupt = Interrupt(
            interrupt_id=ident, tenant_id=self.tenant, run_id=self.run_id, **fields
        )
        # calls made at once may each ask: the run pauses on the first, the others ask again
        # when it resumes
        if self.pending is None:
            # asked inside a tool call, where the framework does not resume in place: its model
            # makes that call again when the run resumes (``Replay.made``)
            call = _call.get()
            inside = call.made if call is not None and self.suspend is None else None
            self.pending = Pending(
                key=key,
                interrupt=interrupt,
                inside=inside,
                ident=calling_ident(),
                occurrence=self.replay.content_occurrence(),
            )
            if self.suspend is None:  # what the calls before this one read stays read
                helpers = self.helpers
                self.replay.paused(since=None if helpers is None else helpers.begun_again())
        if self.suspend is None:
            raise Paused(self.pending.interrupt)
        # the framework's own pause (LangGraph's ``interrupt``): its resume is answered from the
        # journal, above (the attempt files the answer there first). LangGraph also hands a
        # call's answers back by their position in it, and a call asks only what is still open:
        # the earlier questions' answers it hands back are passed over until it pauses
        filed = {
            a.get("interrupt_id")
            for answers in self.replay.journal.answers.values()
            for a in answers
        }
        while True:
            value = self.suspend({MARKER: True, **interrupt.awaiting()})
            handed = InterruptResolution.model_validate(value)
            assert handed.interrupt_id in filed, "a resume's answer is filed in the journal"


#: The key an ``ask`` marks its LangGraph interrupt value with, telling it apart from a
#: graph's own ``interrupt(...)``.
MARKER: Final = "trellis_interrupt"
#: The key of the LangGraph interrupt a call waiting its turn ends its task with when an
#: earlier call of the same model step paused (``middleware.HarnessTools``): no question —
#: the call runs, in its turn, when the run resumes.
DEFERRED: Final = "trellis_deferred"


def _patch(before: Any, after: Any) -> list[dict[str, Any]] | None:
    """The JSON Patch from ``before`` to ``after`` (RFC 6902), or ``None`` where it cannot be
    one (either is not a JSON object or array: a snapshot says it then)."""
    if not isinstance(before, (dict, list)) or not isinstance(after, (dict, list)):
        return None
    return list(jsonpatch.make_patch(before, after).patch)


def interrupt_id(run_id: str, attempt: int, n: int) -> str:
    """Unique per run and attempt, and names its run (``resume`` needs nothing else)."""
    return f"{run_id}.{attempt}.{n}"


def principal(user: str) -> str:
    """A run's user as an assignee (``user:<id>``); one already naming a kind is kept."""
    return user if ":" in user else f"user:{user}"


def answers(assignee: str | None, user: str) -> bool:
    """Whether the run's ``user``, answering on a chat surface (AG-UI, A2A), answers a question
    assigned to ``assignee``: one that is theirs, or anyone's. One a rule assigned to someone
    else (a hook's ``Ask(assignee="role:finance")``) is that person's, answered through the
    inbox (``h.inbox``, ``agent.resume``): never approved by the user whose action it is."""
    return assignee is None or principal(assignee) == principal(user)


def run_of(interrupt_id_: str) -> str:
    return interrupt_id_.rsplit(".", 2)[0]


def reason_of(resolution: InterruptResolution) -> str | None:
    """The reviewer's reason given with a decision (``resume(..., "reject", answer="why")``,
    else the decision's ``comment``): what the model is told about a rejected call."""
    for given in (resolution.answer, resolution.comment):
        if isinstance(given, str) and given.strip():
            return given.strip()
    return None


@dataclass(frozen=True, slots=True)
class Tools:
    """``trellis.current().tools`` (a function target's ``agent.tools``): call this run's tools,
    add more to it, and ask for hints."""

    runtime: Runtime

    async def call(self, tool: Any, /, **args: Any) -> Any:
        """Call one of the run's tools with ``args`` — governed, journaled, recorded, as every
        call is (``tools.bridge``) — and return what it answered: a tool by name (the run's
        toolbox: its builder's tools, the MCP tools the virtual key allows, the memory tools,
        what :meth:`use` added), or a tool itself (``tool(fn)``, which joins the run first)."""
        from trellis.harness.tools.bridge import call  # noqa: PLC0415 - bridge imports runtime

        name = tool if isinstance(tool, str) else (await self.use(tool))[0]
        found = self.runtime.toolbox.get(name)
        if found is None:
            raise ToolError(f"no tool {name!r} in this run", source="tools")
        return (await call(found, args)).output

    async def use(self, *sources: Any) -> list[str]:
        """Add the tools of ``sources`` — ``tool(fn)`` (a function is one), ``mcp(...)``,
        ``openapi(...)``, ``sandbox().tools()``, ``a2a(url)``, a wrapped agent (a sub-agent) —
        to this run's toolbox, for :meth:`call`: the names they add, in order (a function
        target's own tools; a builder's are declared on it)."""
        from trellis.harness.tools.sources import as_source  # noqa: PLC0415 - imports runtime

        names: list[str] = []
        for given in sources:
            known = self.runtime.joined.get(id(given))
            if known is None:
                source = as_source(given)
                self.runtime.added.append(source)
                resolved = list(await source.resolve())
                for found in resolved:
                    _joined(self.runtime.toolbox, found)
                known = self.runtime.joined[id(given)] = (given, [t.spec.name for t in resolved])
            names.extend(known[1])
        return names

    async def hints(self, task: str) -> ToolHints:
        """What the memory service suggests for ``task`` among this run's tool set (its harness
        tools and the framework's own): what fits, not a narrowing (every tool stays offered).
        The tools it names join :attr:`Runtime.fitting`, after those there: a window too small
        for every schema (``FitWindow``) offers them from the next call on, as the line naming
        the tools it held back says (``tool_search`` finds one)."""
        if self.runtime.run_memory is None:
            raise ConfigurationError("tool hints come from the memory service: set MEMORY_URL")
        hints = await self.runtime.run_memory.tool_hints(task, self.runtime.tool_set())
        fitting = self.runtime.fitting
        self.runtime.fitting = (*fitting, *(t.name for t in hints.tools if t.name not in fitting))
        return hints  # type: ignore[no-any-return]


def _joined(toolbox: dict[str, Tool], found: Tool) -> None:
    """``found`` in the run's ``toolbox`` (:meth:`Tools.use`): a tool of the same name stays,
    but the code tool the harness gave by itself (``feature`` ``code``) gives way to the
    sandbox the run's code adds (``sandbox().tools()``)."""
    held = toolbox.get(found.spec.name)
    if held is None or held.feature == "code":
        toolbox[found.spec.name] = found


def named_in(text: str, names: Collection[str]) -> set[str]:
    """The tool ``names`` that ``text`` names, as whole words (the memory context: its tools
    section, a learned skill's steps): one pass over the text, whatever the number of tools. A
    name may hold a dot, a colon or a hyphen, and so does the punctuation after it: "Call
    fetch_consent_message." names the tool."""
    found = set(re.findall(r"[A-Za-z0-9_.:-]+", text or ""))
    found |= {word.rstrip(".:-") for word in found}
    return {name for name in names if name in found}


def _built_in(tool: Tool) -> bool:
    """A tool the harness gives a run by itself: the memory service's pull tools, the schedule
    tools, ``ask_user``, the code tool, the window's own ``tool_search`` — never a hint's
    candidate."""
    return tool.spec.source == "memory" or tool.feature in ("runs", "ask", "code", "tool_finder")
