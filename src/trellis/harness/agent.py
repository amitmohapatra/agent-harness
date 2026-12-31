"""``Agent``: a framework target with the harness attached — what ``Harness.wrap`` returns."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError as PydanticError

from trellis.contracts import (
    ConfigurationError,
    ErrorCategory,
    HarnessError,
    Interrupt,
    InterruptDecision,
    InterruptRemember,
    InterruptResolution,
    RunEvent,
    RunEventType,
    RunOutcome,
    RunRecord,
    RunStart,
    RunStatus,
    Schedule,
    ScheduleSpec,
    ToolCall,
    ToolOutcome,
    ToolSpec,
    ToolStatus,
    new_id,
    safe_id,
)
from trellis.harness import (
    background,
    chats,
    children,
    compat,
    conversation,
    frontend,
    history,
    host,
    pipeline,
    sandbox,
    skills,
    snapshots,
    stopping,
    telemetry,
)
from trellis.harness.adapters import detect
from trellis.harness.adapters.base import (
    FIT_SHARE,
    FRAMEWORK_OPTIONS,
    PROMPT_METADATA,
    context_window,
    declared_tools,
    deployed,
    merged,
    metadata_of,
    model_name,
    summarized_at,
)
from trellis.harness.adapters.langgraph import (
    HARNESS_TOOLS,
    bound_tools,
    checkpointing,
    hitl_response,
    is_hitl,
    run_scoped,
)
from trellis.harness.asking import DECIDED, asked_by, asked_by_model, picked
from trellis.harness.bounded import LRU, LRUSet
from trellis.harness.bridges import helpers, session
from trellis.harness.bridges.note import session_note
from trellis.harness.budget import BUDGET, Budget
from trellis.harness.clients.memory import (
    CITED_MAX,
    DOCUMENTS,
    PUSHED_BUNDLE,
    PUSHED_MEMORIES,
    RunMemory,
    Window,
    context_budget,
    documents,
)
from trellis.harness.conversation import STEERED_INTO, Mode, Turn, Turns
from trellis.harness.evals import (
    GROUNDING_SAMPLE,
    EvalCase,
    EvalServices,
    Evaluator,
    grounding,
    grounding_score,
    judge,
    name_of,
    sample_of,
    sampled,
)
from trellis.harness.features import COVERS, WITHOUT, Feature, features, run_without
from trellis.harness.frontend import FRONTEND, Frontend
from trellis.harness.gateways import known_window
from trellis.harness.governance.decision import chosen as choice
from trellis.harness.history import Said, from_window, recorded
from trellis.harness.hooks import Chain, Hooks
from trellis.harness.identity import (
    AGENT_GROUP,
    Identity,
    conversation_key,
    queued_with,
    run_user,
)
from trellis.harness.journal import Journal, SessionNote, content_key
from trellis.harness.line import INTERRUPTS, Line
from trellis.harness.own_runs import runs_tools
from trellis.harness.result import Result
from trellis.harness.runlog import event_log
from trellis.harness.runtime import (
    Runtime,
    add_context,
    current,
    named_in,
    principal,
    reason_of,
    run_of,
)
from trellis.harness.schedules import SCHEDULE_TOOLS, dated, schedule_tools, told
from trellis.harness.subagents import child_run
from trellis.harness.telemetry import metrics, output, retrieval_span, trace_hex
from trellis.harness.tools import ask, query
from trellis.harness.tools.ask import ASK_USER
from trellis.harness.tools.base import Source, Tool, arguments_problem
from trellis.harness.tools.results import Conversations
from trellis.harness.tools.sources import as_source
from trellis.harness.tools.toolbox import Toolbox, said_undeclared
from trellis.harness.writes import ORDER
from trellis.memory.models import PromptContext
from trellis.runs import Job, RateLimitedError
from trellis.runs.answers import answer_problem

if TYPE_CHECKING:
    from trellis.harness.harness import Harness
    from trellis.harness.runs import RunStore

log = logging.getLogger("trellis.run")

#: Everything a run does with the memory service: without all of it, a run has no memory scope.
MEMORY: Final = frozenset(COVERS["memory"])
#: Whether this trellis-contracts' schedules carry a queue order (``ScheduleSpec.priority``,
#: ``concurrency_key``: 0.6.1 on).
SCHEDULES_QUEUE: Final = {"priority", "concurrency_key"} <= set(ScheduleSpec.model_fields)
#: What a run keeps of its own choices in its record's metadata (``Agent._metadata``): a run
#: rewound from it takes them (:meth:`Agent.rewind`).
CHOICES: Final = (WITHOUT, FRAMEWORK_OPTIONS, DOCUMENTS, BUDGET)
#: The metadata key of a run rewound from another (``pipeline.REWOUND``).
REWOUND: Final = pipeline.REWOUND
#: What an agent whose runs keep no checkpoint history answers :meth:`Agent.checkpoints` and
#: :meth:`Agent.rewind`.
NO_HISTORY: Final = (
    "checkpoints and rewind are not supported for this agent: only a graph that keeps its "
    "checkpoints in its run has a history to read and rewind (ReAct, or a create_agent or Deep "
    "Agents graph built with middleware())"
)
#: How often ``RunHandle.result`` looks at a queued run.
POLL_SECONDS: Final = 0.5
#: The best tool hint's confidence from which the hints say which tools fit the request
#: (:data:`FITTING`) and a hinted tool answers the question (``memory_note``): below it they
#: say nothing. A match scores about 0.6 at its best (the service scores relative to the best
#: match); nothing matching scores 0 to 0.1. Every tool is offered either way.
HINT_FLOOR: Final = 0.5
#: What a reply is left room for when the replayed conversation's budget is sized from the
#: model's window (:func:`conversation_budget`), in tokens.
REPLY_TOKENS: Final = 1024
#: The fewest and most tokens the memory service sizes a conversation window to.
CONVERSATION_TOKENS: Final = (100, 1_000_000)
#: How a run's memory context reaches an agent whose input has no place for it, by framework
#: (``Agent.unreached``): what the warning names as the fix.
UNREACHED_FIX: Final = {
    "function": "read agent.context (the runtime your function is given; "
    "trellis.current().context in the code it calls), or pass the input as a list of "
    "messages, which gets the context as its leading system message",
    "langgraph": "give the graph's input its messages (a 'messages' state key: "
    "{'messages': [...]}), which get the context as a system message, or read "
    "trellis.current().context in a node",
}
#: How long a turn's transcript may take to write before the run returns, where memory keeps
#: the conversation; past it the write is queued (``writes``) and the run returns.
TURN_WRITE_SECONDS: Final = 5.0
#: How many tool records a run's journal keeps while they are on their way to memory
#: (``Journal.unrecorded``): past it a record goes as before (queued, spooled), not saved.
UNRECORDED_MAX: Final = 64
#: How many conversations' last framework sessions an agent keeps in this process
#: (``Agent.sessions``; a session's transcripts can be large): the least recently used goes,
#: and its next turn starts a new one.
SESSIONS_KEPT: Final = 128
#: Why a blank message (empty, or whitespace only) opens no run: there is nothing to answer, a
#: provider refuses a blank user message (Anthropic does), and kept in the thread it would fail
#: every later turn of it.
BLANK: Final = (
    "the message is blank (empty or whitespace only): there is nothing to answer, so no run is "
    "opened and nothing is sent to the model"
)
#: What the model is told when memory has nothing for the question (``evidence_status``
#: INSUFFICIENT) or only part of it (INCOMPLETE): for what depends on the user's history, an
#: honest "I don't know" instead of a confident guess the memory never held — one that names
#: the detail it does not have and offers to look it up or to be told it, so the user knows
#: what is missing and what to do next. Not when a hinted tool answers the question (its
#: confidence at least :data:`HINT_FLOOR`): told "do not guess", a weak model searched
#: memory in loops instead of calling it.
ABSTAIN_NOTES: Final = {
    "INSUFFICIENT": (
        "## Memory\nMemory holds nothing about this question. If the answer depends on "
        "something the user told you before, do not guess: say which detail you do not "
        "have, and offer to look it up or ask the user for it."
    ),
    "INCOMPLETE": (
        "## Memory\nMemory covers only part of this question, or someone else. Answer the "
        "part it covers; for the rest, do not fill the gap: say which detail you do not "
        "have, and offer to look it up or ask the user for it."
    ),
}

#: The memory service's search tool, and what the note says of it when the run offers it: a
#: detail the user gave in an earlier conversation is there, and memory's context for this
#: question does not reach it.
SEARCH_TOOL: Final = "memory_search"
EARLIER_CHATS: Final = (
    "It may be in one of the user's earlier conversations: search them first (memory_search "
    'with kinds ["message"]) before you say a detail is missing.'
)
#: What the model is told when memory holds something for the question and none of it is
#: attached (``without=["recall"]``: the model searches memory itself): that there is
#: something to find, and how. Not when memory holds nothing (the note above says so), and
#: not when a hinted tool answers the question.
ON_DEMAND: Final = (
    "## Memory\nMemory holds more that bears on this request, and none of it is attached "
    "here. When the answer depends on something the user said, decided or uploaded before, "
    "search it first (memory_search: its kinds and options say what each gives) and answer "
    "from what it returns. Do not guess what a search can tell you."
)


def memory_note(status: str, *, answered: bool, search: bool, recall: bool) -> str | None:
    """What the model is told of memory beside its context, by the context's
    ``evidence_status``: nothing when a hinted tool answers the question (``answered``) or
    memory covers it and is attached; that memory holds nothing or only part
    (:data:`ABSTAIN_NOTES`), with where else to look when the run offers the ``search`` tool
    (:data:`EARLIER_CHATS`); and, where what memory ranks is left to the model (``recall``
    false), that memory holds something to search for (:data:`ON_DEMAND`)."""
    if answered:
        return None
    if not recall and status != "INSUFFICIENT":
        return ON_DEMAND
    note = ABSTAIN_NOTES.get(status)
    if note is not None and search:
        return f"{note}\n{EARLIER_CHATS}"
    return note


#: The line beside a memory context naming the run's tools that fit the request, best first
#: (memory's tool hints): those the context does not name already (its ``## Tools`` section
#: names only a tool it has more to say of; a learned skill's steps name theirs). Context on top
#: of the tools the run has — none is taken away.
FITTING: Final = "Of your tools, these fit this request, best first: {tools}."


def fitting_line(candidates: Sequence[str], context: str) -> str | None:
    """:data:`FITTING` for the hinted ``candidates`` the ``context`` does not name (none:
    ``None``)."""
    named = named_in(context, set(candidates))
    left = [name for name in candidates if name not in named]
    return FITTING.format(tools=", ".join(left)) if left else None


#: The line beside a memory context that names tools behind Code Mode (as the next step, a
#: learned skill's steps), by names the model cannot call: how each is reached.
SCRIPTED: Final = (
    "Not callable by name: {tools}. Call each inside an execute_tool_code script, "
    "server-tool as server.tool(param=value)."
)


def scripted_line(behind: Sequence[str], context: str) -> str | None:
    """:data:`SCRIPTED` for the tools ``behind`` Code Mode the ``context`` names (none:
    ``None``)."""
    named = named_in(context, behind)
    return SCRIPTED.format(tools=", ".join(n for n in behind if n in named)) if named else None


#: The line beside a memory context the service answered at its deadline without some of its
#: parts (its ``missing_sections``): a fact, said once, with where the rest is when the run
#: has the search tool (:data:`PARTIAL_SEARCH`), else a full stop.
PARTIAL: Final = "Memory was not read whole in time: {sections} were not ready"
PARTIAL_SEARCH: Final = "; memory_search reaches them."


#: The section of missing tool hints: advice on the run's own tools, not what memory holds -
#: missing, it names no tool, and memory_search does not reach it - so the model is not told.
HINTS_SECTION: Final = "tools"


def partial_line(missing: Sequence[str], *, search: bool) -> str | None:
    """The line for a context answered without ``missing``: the parts of memory among them
    (none: ``None``)."""
    told = [name for name in missing if name != HINTS_SECTION]
    if not told:
        return None
    return PARTIAL.format(sections=", ".join(told)) + (PARTIAL_SEARCH if search else ".")


#: The memory service's line for what it holds of a question (its ``evidence_status``), last
#: in its context when it holds nothing or only part.
STATUS: Final = "\n\n## Evidence status (long-term memory)\n"


def told_once(context: str, note: str | None) -> str:
    """``context`` without the memory service's status line when ``note`` says the same in
    words (:func:`memory_note`): the status is said once, with what to do about it."""
    if note is None or STATUS not in context:
        return context
    head, _, tail = context.rpartition(STATUS)
    rest = tail.split("\n\n", 1)
    return head + ("\n\n" + rest[1] if len(rest) > 1 else "")


#: When and how the model asks its user, for every adapter and every topic, sent with every
#: memory context (as the notes above) and, memory on or off, to every run whose model has a
#: question tool (``Agent.push``), said once: a "which one" is asked, never guessed or answered for
#: each (as an app's own "ask which one is meant" says); else ask only when the model cannot
#: find out itself, the choice is the user's and a wrong guess costs; otherwise act and say the
#: assumption. The shape of each question is the model's: the
#: app's own tool when one fits (AG-UI front-end tools), else its question tool (``ask_user``,
#: Claude's and Kimi's ``AskUserQuestion``), else its reply. A risky action is never asked
#: about here: governance asks for its approval.
#: How the line naming out-of-date tools starts (``snapshots.NOTE``): said once a context.
_NOTE_START: Final = snapshots.NOTE.split("{", 1)[0]
#: How the line of what the conversation still waits on begins (said once: ``waiting_noted``).
_WAITING_START: Final = conversation.WAITING.split("{", 1)[0]
#: When to ask and when to act: behaviour, whatever the run asks with — no tool of the
#: harness's named, nothing a run without ``ask_user`` cannot do.
WHEN_TO_ASK: Final = (
    "## Asking the user\n"
    "Most turns ask nothing. When several things fit the user's words and they mean one (a "
    "product, a person, a period), ask which one: do not pick one or answer for each. "
    "Otherwise ask only when all three hold: your tools, memory and this chat cannot tell "
    "you; the choice is the user's (a preference, a trade-off, scope, a conflict with "
    "something they have or a rule they set, a missing value with no safe default); and a "
    "wrong guess costs (a different result, money or time, hard to undo). Otherwise act, and "
    "say the assumption you made. Never ask to confirm what their request or a rule already "
    "settles, never what they decided, nothing after 'just do it'. Ask with the app's tool "
    "when one fits, else your question tool, else in your reply."
)
#: What the harness's governance does for the model: it asks the user's approval itself.
APPROVALS_ASKED: Final = "Approvals are asked for you."
#: How to use the harness's own ``ask_user``: said only to a run it is offered to
#: (:func:`asking_note`), never of a framework's own question tool.
HOW_TO_ASK: Final = (
    "One question (up to 4 related). An open question has no options; options only for a few "
    "known choices, several picks only when they combine; recommend one only for a reason "
    "(their earlier choice or newest instruction, the safer choice for money, a delete or a "
    "send, the best by the data) and say why."
)
#: The note a run offered ``ask_user`` gets (:func:`asking_note`).
ASKING: Final = f"{WHEN_TO_ASK} {APPROVALS_ASKED}\n{HOW_TO_ASK}"
#: The values of an earlier request: the part of the note below that comes with the memory
#: entries too (:data:`MEMORIES`). What the user asked for in an earlier chat reaches a new one
#: as an entry with no profile, and told nothing of it the model wrote with those values and
#: said so after the write, the approval shown without a word of what was filled in ("Create
#: a low-stock alert for SKU-00031 too", 0 of 4 asked first).
USING: Final = "## Using what you remember\n"
EARLIER_VALUES: Final = (
    "Values the request leaves out that an earlier one of theirs had (their last alert, "
    "order or report, 'as before'): ask once before you act, all of them in one question, "
    "each filled in with the remembered value and where it is from; the values they gave "
    "now stand and are not asked again. Confirm the same way a rule, preference or value "
    "said more than six months ago, or one a tool shows was changed since."
)
#: How to use the remembered rules, preferences and values (memory dates each one,
#: ``standing_rules``), sent only with a context that has them (the service's profile, the
#: ``## Profile`` heading it renders): a standing rule or preference used and said with its
#: date; the values of an earlier request confirmed once before they are used again, filled
#: in (``ask_user``'s ``fields``), as is anything old or changed since; a superseded rule
#: asked about.
REMEMBERED: Final = (
    f"{USING}"
    "When you use a remembered rule, preference or value from the profile, say which one and "
    'the date it was said ("as CSV, as you said on 2026-10-15").\n'
    f"{EARLIER_VALUES}\n"
    "A rule shown with 'earlier:' replaced that rule by its words, not by the user's say: ask "
    "which holds (the newer recommended), unless they said to change it."
)
#: The heading the memory service renders its profile under (rules, preferences, about the user).
PROFILE: Final = "## Profile\n"


#: The heading the memory service renders its memory entries under.
MEMORIES: Final = "## Memories\n"
#: What memory is, sent with any context that carries it (its entries or the profile): what
#: was true when it was said, to be used where it bears on the request, and checked with the
#: agent's tools where it can have changed since - a stock figure, a status, a price.
BACKGROUND: Final = (
    "## Memory is background\n"
    "Memory is background from earlier conversations: what was true when it was said. For "
    "anything that can change since (a figure, a status, a price, availability), check it "
    "with your tools before you rely on it, and say which you used."
)
#: How to answer from the memory entries, sent only with a context that holds them (the
#: service's ``## Memories`` heading). Without it a model with no reader prompt of its own
#: stopped at the first entry, declined when the entries said it indirectly, and answered for
#: the person asked about what another person had said. Measured on LoCoMo through this path
#: (the service's context, these notes, a neutral system prompt; 1,528 questions, the same
#: memories): 0.828 -> 0.851 judged correct, 65 gained and 29 lost, every category up, and
#: questions with a false premise unchanged (363 -> 365 of 446 declined or corrected).
ANSWERING: Final = (
    "## Answering from memory\n"
    "Before you answer, go through every memory entry in your reasoning and note each one "
    "that bears on the question, with its date and what it says: the answer is often spread "
    "over several entries, so collect every item they hold. Then answer from what you noted: "
    "give every item, with the names, dates and details the entries give. Answer from what "
    "the entries say even when they are indirect or worded differently from the question. "
    "When they do not state the answer but show enough about the person to choose, give the "
    'best-supported answer and say it is an inference ("Likely: ..."). Say you do not know '
    "only when no entry bears on the question, or when the entries give what is asked only "
    "to someone else: then say you do not know it for the one asked and, in a few words, "
    "whose it is, without answering for them. Work dates out from the entries' own dates."
)


def background_note(context: str) -> str | None:
    """The note on what memory is, for a context that carries memory."""
    return BACKGROUND if MEMORIES in context or PROFILE in context else None


def answering_note(context: str) -> str | None:
    """The note on answering from memory entries, for a context that holds them."""
    return ANSWERING if MEMORIES in context else None


def reading_notes(context: str, *, recall: bool, note: str | None) -> tuple[str | None, ...]:
    """What memory is and how to answer from its entries: for a context that carries them, and
    for an agent told to search memory itself (``recall`` off, with a note telling it so),
    which reads what it finds as it would read an attached context."""
    if not recall and note is not None:
        return BACKGROUND, ANSWERING
    return background_note(context), answering_note(context)


def asking_note(asks_user: bool) -> str:
    """The note on asking, composed from what the run is offered: when to ask
    (:data:`WHEN_TO_ASK`) and what governance does (:data:`APPROVALS_ASKED`) for every run; how
    to use ``ask_user`` (:data:`HOW_TO_ASK`) only where it is offered (``asks_user``) — never
    for a framework's own question tool. Nothing where the note is off (:data:`ASKING` empty)."""
    return ASKING if asks_user else ASKING and f"{WHEN_TO_ASK} {APPROVALS_ASKED}"


def asking_notes(context: str, *, asks_user: bool = False) -> str:
    """The notes on asking a memory context gets: when to ask, always (:func:`asking_note`);
    how to use remembered rules, preferences and values, with the profile that holds them; the
    values of an earlier request alone, with memory entries and no profile."""
    asking = asking_note(asks_user)
    earlier = f"{USING}{EARLIER_VALUES}" if MEMORIES in context else ""
    remembered = REMEMBERED if PROFILE in context else earlier
    return f"{asking}\n\n{remembered}" if remembered and asking else asking


def conversation_budget(
    window: int | None, *, holds: int, context: int, share: float = FIT_SHARE
) -> int | None:
    """The tokens the replayed conversation may take of a model reading ``window`` tokens: what
    one request may hold (``share`` of it: :data:`~trellis.harness.adapters.base.FIT_SHARE`, as
    ``FitWindow`` fits it, or where the target summarizes its older turns itself) less what else
    the request ``holds`` (its instructions, tools and question), the memory context's
    ``context`` budget and :data:`REPLY_TOKENS`, within what the service takes
    (:data:`CONVERSATION_TOKENS`); ``None`` when the window is not known."""
    if not window:
        return None
    low, high = CONVERSATION_TOKENS
    return max(low, min(high, int(window * share) - holds - context - REPLY_TOKENS))


class Agent:
    """Run it, stream it, queue it, resume it, cancel it, schedule it, serve it."""

    #: whether which of its declared ``ask_user`` and its framework's own question tool is its
    #: runs' ask was said (``_one_ask``: once, then set on the agent)
    _one_ask_said: bool = False
    #: whether its skills reach its model through the skill tools among ``sources``
    #: (``skills.give``): a run with neither tool is refused (``skills.told``)
    _skills_by_tool: bool = False

    def __init__(
        self,
        harness: Harness,
        target: Any,
        *,
        id: str,
        version: str | None = None,
        description: str | None = None,
        hooks: Sequence[Hooks] = (),
        judges: Sequence[Evaluator] = (),
        budget: Budget | None = None,
        run_timeout: float | None = None,
        without: Collection[str] = (),
        framework_options: Mapping[str, Any] | None = None,
        rewindable: bool = False,
    ):
        if run_timeout is not None and run_timeout <= 0:
            raise ConfigurationError(f"{id}: run_timeout is a number of seconds over 0")
        if any(isinstance(j, grounding) for j in judges):
            raise ConfigurationError(
                f"{id}: grounding() is not one of h.wrap's judges: every wrapped run's answer is "
                "already checked against its memory context, on a sampled share of runs "
                '(without={"grounding"} turns it off); grounding() is for h.evaluate and judge()'
            )
        self.harness = harness
        self.target = target
        self.id = safe_id(id)
        #: the version of the agent's code: recorded with every run it starts, on its spans
        #: (else the OpenTelemetry resource's ``service.version``)
        self.version = version or telemetry.agent_version()
        #: what the agent does, as other agents and the A2A card read it (else its function's
        #: docstring)
        self.description = description
        #: the most working time one of its runs may take, in seconds, when the run names
        #: none (``None``: no limit)
        self.timeout = run_timeout
        #: what the harness does not do for any of its runs (``h.wrap(without=)``)
        self.without = features(without)
        #: the most each of its runs may spend (``budget.py``; ``None``: no cap)
        self.budget = budget
        #: the hooks around its runs, model calls and tool calls
        self.hooks = Chain(list(hooks))
        #: the online judges every sampled successful run of it is scored by
        #: (``llm_judge(sample=)``: the share of runs each scores)
        self.judges: list[Evaluator] = list(judges)
        self.adapter = detect(target)
        if self.adapter.name == "langgraph":  # a middleware() graph: its checkpoint in the run
            self.target = checkpointing(target)
        #: its ended runs keep their checkpoint history, to be rewound (``h.wrap``)
        self.rewindable = rewindable and run_scoped(self.target)
        # a framework outside the range this release was tested with: said once, never refused
        compat.check(self.adapter.name)
        for gated in sorted(gated_tools(target)):
            log.warning(
                "%s: %s is approved in the framework's own gate: governance counts that "
                "approval, so each call is asked once; approval rules belong in the tool "
                "catalog (risk, approve_when), the one place every framework reads",
                id,
                gated,
            )
        #: the framework's own options for every run's call (``h.wrap(framework_options=)``):
        #: a run's own go over them
        self.framework_options = dict(framework_options or {})
        self.adapter.check_options(self.framework_options)
        self.adapter.wrapped(target, self.framework_options, harness.model_gateway)
        #: the model's window when it is known (the target's word, else its model's by name:
        #: ``gateways.known_window``), and the pushed context's token budget: a share of it
        self.model_window = context_window(target) or self._named_window()
        self.context_budget = context_budget(self.model_window)
        #: the instructions' text, when the builder says it (``ReAct``): what the replayed
        #: conversation's budget leaves room for
        self.instructions: str | None = metadata_of(target).get(PROMPT_METADATA)
        #: the name of the agent's model when its builder says it (``ReAct``): what the
        #: memory service is told with the endpoint, with its profile
        self.model = model_name(target)
        #: the model the first reply of its runs was accounted with (``Runtime.called``): the
        #: agent's model where its framework calls it itself and no builder names it (a graph
        #: of the team's own, the OpenAI Agents SDK, Claude Code, Kimi)
        self.called: str | None = None
        #: the tools the harness runs for the agent: what its builder declares
        #: (``ReAct(tools=, subagents=)``); besides them every run has the MCP tools the
        #: virtual key allows and the memory tools (``tools_for``)
        self.sources: list[Source] = [as_source(t) for t in declared_tools(target)]
        #: the ids of the agents whose runs it starts as background tasks
        #: (``background.startable``: a ``ReAct``'s own sub-agents), which ``list_runs`` lists,
        #: and whose schedules the user's chat lists with its own (``schedules._agents``)
        self.background_agents = background.startable(target, self.id)
        #: the skills it carries where its framework takes them (``trellis.skills``), in its
        #: framework's own slot or as the skill tools (``skills.give``)
        self.skills: skills.SkillSet | None = None
        skills.give(self)
        #: what runs code in the agent (``Adapter.code``), and the sandbox the harness gives it
        #: by itself (``sandbox.code_for``; ``None``: none) with the tool source added to its
        #: tools for it (``sandbox_exec``; none where its own ``execute`` runs there: ReAct's)
        self.codes = self.adapter.code(self.target, self.framework_options)
        self.code, self._code_tools = sandbox.code_for(self)
        #: the toolbox per tenant, kept fresh
        self._toolboxes: LRU[str, Toolbox] = LRU()
        #: the framework's own tools last published to each tenant's catalog, by name
        self._published_native: LRU[str, tuple[str, ...]] = LRU()
        #: the runs an attempt of which runs in this process now, by id
        self.running: dict[str, Runtime] = {}
        #: the runs ``cancel`` is stopping here, with the reason the run store keeps: their
        #: attempt's end is the store's cancel (``pipeline._settle_cancelled``); each only
        #: while its ``cancel`` waits for that end
        self.cancelling: dict[str, str | None] = {}
        #: the framework options a run started here was given that are not JSON (objects: an
        #: OpenAI Agents ``RunHooks``, a ``context``), by run id: its record keeps the JSON
        #: ones only, so a resume in this process gets these again (:meth:`_continue`); let go
        #: of when the run ends (``pipeline.attempt``) — the most recent kept
        self.run_objects: LRU[str, dict[str, Any]] = LRU()
        #: one run of a conversation at a time in this process (``pipeline.attempt``)
        self.turns = Turns()
        #: the conversations' ended turns ``conversation.earlier`` read (each ended run once)
        self.earlier_turns: LRU[str, Turn] = LRU()
        #: the conversations a turn of which paused here and may still wait for a person: only
        #: their next turns list the thread's paused runs (``conversation.awaited``), which
        #: forgets one where none of them waits any more
        self.waiting_in: LRUSet[str] = LRUSet()
        #: the session its framework kept for each conversation's last turn in this process, as
        #: a journal of that session alone (``pipeline._session_only``: a Claude Agent SDK session
        #: and its transcripts, an ACP agent's session; and the background runs at work in it it
        #: was not told the end of): the next turn continues it (``pipeline``, ADR 0005), the most
        #: recent kept; one let go of is the framework's to forget (:meth:`_session_gone`)
        self.sessions: LRU[str, Journal] = LRU(SESSIONS_KEPT, gone=self._session_gone)
        #: the latest turn of each conversation this process served — a turn resumed after a
        #: pause no later than those served since, unless it keeps a session of its own
        #: (``pipeline._kept_session``): a session kept here is stale once another worker
        #: started a later one (``pipeline._served_elsewhere``)
        self.turned: LRU[str, str] = LRU(SESSIONS_KEPT)
        #: what each framework session last took of the run's note in this process, by session
        #: (``bridges.note``): a turn paused in a session and one served in it since take
        #: their notes in turn, whichever run's journal holds the later copy
        self.session_notes: LRU[str, SessionNote] = LRU(SESSIONS_KEPT)
        #: the large results each conversation's turns saved in this process (``tools.results``):
        #: its later turns read and query them where its history names them (``pipeline``)
        self.results = Conversations()
        #: each conversation's turns this process wrote whose transcript is still on its way to
        #: memory (queued past :data:`TURN_WRITE_SECONDS`), by run id: a rendered window's next
        #: turn says them (:meth:`unwritten_said`), as a messages window's reads them from the
        #: run store (:meth:`caught_up`)
        self.unwritten: LRU[str, dict[str, list[Said]]] = LRU(SESSIONS_KEPT)
        #: the attempt each of those turns was said in, and its run's memory scope, by
        #: conversation and run id: a later turn's write sends them again under their own keys
        #: and scopes, as they were first sent (:meth:`_queued_turn`)
        self.attempts_of: LRU[str, dict[str, tuple[int, RunMemory]]] = LRU(SESSIONS_KEPT)
        #: who follows a run's events in this process (``events``), by run id
        self._watching: dict[str, list[Callable[[RunEvent | None], None]]] = {}
        #: whether a run's memory context reaching nothing was said (``unreached``: once)
        self._unreached_said = False

    def _one_ask(self, runtime: Runtime, tools: list[Tool]) -> list[Tool]:
        """The run's one ask, decided here alone, and ``tools`` with no second one: the
        framework's own question tool where the run's model has one (``Adapter.asks``) and the
        run may ask (``Runtime.asks_natively``), a declared ``ask_user`` then being its leave
        to ask (``Runtime.asks_declared``) and not offered beside it; else ``ask_user``,
        declared or by itself (:meth:`tools_for`). A tool the team wrote and named
        ``ask_user`` is no helper of the harness's (``ask.helper``): it stays, the
        framework's own not offered. Which one gave way is said once per agent."""
        declared = next((t for t in tools if t.name == ASK_USER), None)
        runtime.asks_declared = declared is not None
        own = self.adapter.asks(self.target, runtime.framework_options)
        helper = declared is None or ask.helper(declared)
        runtime.asks_natively = own and runtime.may_ask and helper
        if own and declared and not self._one_ask_said:
            self._one_ask_said = True
            theirs = f"{self.adapter.name}'s own question tool"
            asks, other = (theirs, ASK_USER) if helper else (ASK_USER, theirs)
            log.info(
                "%s: %s is the run's one ask: %s is not offered beside it", self.id, asks, other
            )
        return [t for t in tools if t is not declared] if runtime.asks_natively else tools

    async def aclose(self) -> None:
        """End what the agent's framework keeps running between runs in this process (the
        Claude Agent SDK's live sessions: ``bridges.claude_live``; an ACP agent's, and the
        files of the sessions kept for a conversation's next turn), where it keeps any."""
        await self.adapter.aclose()

    def _session_gone(self, _conversation: str, kept: Journal) -> None:
        """The session ``kept`` for a conversation's next turn is kept no more (its place
        given to another conversation's, or dropped): the framework lets go of what it keeps
        of it, where it keeps any (an ACP agent's files: ``ACPAdapter.session_gone``)."""
        assert kept.session is not None  # a session's journal (``pipeline._session_only``)
        self.adapter.session_gone(kept.session)

    @property
    def evals(self) -> EvalServices:
        """What this agent's runs are evaluated with: the harness's services (the judge is the
        gateway's judge alias, never the agent's own model)."""
        return self.harness.evals

    # ------------------------------------------------------------------ running
    async def run(
        self,
        input: Any,
        *,
        user: str,
        thread: str | None = None,
        tenant: str | None = None,
        run_timeout: float | None = None,
        deadline: datetime | None = None,
        budget: Budget | None = None,
        without: Collection[str] = (),
        framework_options: Mapping[str, Any] | None = None,
        document_ids: Sequence[str] | None = None,
        mode: Mode | str = Mode.QUEUE,
    ) -> Result:
        """Run to its end (or its first pause) and return how it ended. ``run_timeout``: the
        most working time the run may take, in seconds (not counting a pause; else the
        agent's, ``h.wrap(run_timeout=)``), and ``deadline`` when it must have ended; past
        either it ends ``TIMEOUT``. ``budget``: the most the run may spend (else the agent's,
        ``h.wrap(budget=)``). ``without``: what the harness does not do for this run, besides
        what the agent's ``without`` says (``trellis.harness.features``). ``framework_options``: the
        framework's own options for this run's call, over the agent's
        (``h.wrap(framework_options=)``; each framework's page says where they go). The run
        keeps the JSON ones with its record, for its later attempts (a resume); a value that
        is not JSON (an object) is kept in this process only: a resume here runs with it, one in
        another process does not. ``document_ids``: the documents
        (``h.add_document``'s ``document_id``) the run's memory context draws its passages
        from, none else (unset: all the person's); kept with the run, its sub-agents' runs
        included. ``mode``: what the run does when another run of the same conversation
        (``thread``) works in this process (``conversation.Mode``): ``"queue"`` waits for it
        to end (the default), ``"interrupt"`` cancels it and continues the conversation,
        ``"steer"`` gives the message to it at its framework's next step — its answer is this
        run's — where the target can take one (else it waits, as ``"queue"``).

        Called inside another run (a tool of it, a node, a function target's code), the run is
        that run's child, as a sub-agent's is (``trellis.harness.subagents.child_run``): its
        record names its parent, its memory scope is derived from the parent's, it takes the
        parent's tenant, thread, documents and what the parent is without, and never works
        past the parent's time; its journal is kept in the parent's (a crash continues it, a
        re-run finds it again), a question it asks pauses the parent, whose resume answers it,
        and cancelling the parent cancels it."""
        parent = current()
        if parent is not None:
            result = await child_run(
                self,
                parent,
                input,
                user=user,
                thread=thread,
                tenant=tenant,
                timeout=run_timeout,
                deadline=deadline,
                budget=budget,
                without=without,
                framework_options=framework_options,
                document_ids=document_ids,
            )
            return self.hooks.answer(result)
        mode = Mode(mode)
        record = await self._opened(
            input,
            user=user,
            thread=thread,
            tenant=tenant,
            timeout=run_timeout,
            deadline=deadline,
            budget=budget,
            without=without,
            framework_options=framework_options,
            document_ids=document_ids,
            mode=mode,
        )
        return self.hooks.answer(await pipeline.attempt(self, record, input, mode=mode))

    async def stream(
        self,
        input: Any,
        *,
        user: str,
        thread: str | None = None,
        tenant: str | None = None,
        run_timeout: float | None = None,
        deadline: datetime | None = None,
        budget: Budget | None = None,
        without: Collection[str] = (),
        framework_options: Mapping[str, Any] | None = None,
        document_ids: Sequence[str] | None = None,
        mode: Mode | str = Mode.QUEUE,
    ) -> AsyncGenerator[RunEvent]:
        """The run's events as they happen, ending with ``RUN_FINISHED``. Closing the stream
        early cancels the run. ``run_timeout``, ``deadline``, ``budget``, ``without``,
        ``framework_options``, ``document_ids`` and ``mode`` as for :meth:`run` (a message
        steered into the working run streams that run's answer, under its id). Streamed
        inside another run, it is that run's child (its record names the parent; tenant,
        thread, documents and what the parent is without carried over), whose events are the
        stream's: a
        question it asks ends the stream paused, for the caller to answer (``run`` pauses the
        parent instead)."""
        record = await self._opened(
            input,
            user=user,
            thread=thread,
            tenant=tenant,
            timeout=run_timeout,
            deadline=deadline,
            budget=budget,
            without=without,
            framework_options=framework_options,
            document_ids=document_ids,
            parent=current(),
            mode=Mode(mode),
        )
        async for event in self._events(
            lambda listen: pipeline.attempt(self, record, input, listener=listen, mode=Mode(mode))
        ):
            yield self.hooks.event(event)

    async def start(
        self,
        input: Any,
        *,
        user: str,
        thread: str | None = None,
        tenant: str | None = None,
        run_timeout: float | None = None,
        deadline: datetime | None = None,
        budget: Budget | None = None,
        without: Collection[str] = (),
        framework_options: Mapping[str, Any] | None = None,
        document_ids: Sequence[str] | None = None,
        priority: int = 0,
        concurrency_key: str | None = None,
    ) -> RunHandle:
        """Queue the run for a worker (``h.worker([...]).run()``); it outlives this process.
        ``run_timeout``, ``deadline``, ``budget``, ``without``, ``framework_options`` and
        ``document_ids`` as for :meth:`run`: the
        working time counts across every worker that runs it, a crash included; the framework
        options are kept with the run, so they are JSON (an object goes on
        ``h.wrap(framework_options=)``). ``priority`` (-1000 to 1000):
        a higher one is claimed first among the tenant's queued runs. ``concurrency_key``:
        runs sharing it run one at a time (the run store's limit) — by default the
        conversation's (``thread:<conversation>``, when ``thread`` is given: the key of the
        tenant's, the user's and the thread's, ``identity.conversation_key``), so a second
        message to a busy conversation waits for the first run instead of running beside it,
        and another user's conversation named alike never waits for it."""
        try:
            json.dumps(input)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("a queued run's input must be JSON") from exc
        _kept_as_json(framework_options)
        tenant = await self.harness._tenant(tenant)
        conversation = conversation_key(tenant, user, thread) if thread else None
        concurrency_key = concurrency_key or (conversation and queued_with(conversation))
        start = await self._start(
            input,
            user=user,
            thread=thread,
            tenant=tenant,
            timeout=run_timeout,
            deadline=deadline,
            budget=budget,
            without=without,
            framework_options=framework_options,
            priority=priority,
            concurrency_key=concurrency_key,
            document_ids=document_ids,
            parent=current(),
        )
        await admitted(self.harness.runs.start(start, queue=True), "start")
        return RunHandle(self, start.run_id, tenant=start.tenant_id)

    async def cancel(
        self, run_id: str, *, reason: str | None = None, tenant: str | None = None
    ) -> RunRecord:
        """Cancel a run, whatever it is doing, keeping ``reason`` with it: a queued or paused
        run is ``CANCELLED`` at once; one running in this process, or waiting its
        conversation's turn here, stops now and ends ``CANCELLED``; one a worker or another
        process runs is asked to stop — still ``RUNNING`` in the record returned — and is
        stopped by its holder at its next heartbeat (agent-runs). Its sub-agents' runs that
        have not ended are cancelled with it. A run that already ended raises
        ``ConflictError``. The run's record is returned.
        ``tenant`` is the run's, named by a platform key only."""
        tenant = await self.harness._tenant(tenant)
        runs = self.harness.runs
        runtime = self.running.get(run_id)
        # read first: its ending clears the checkpoint, which names the run's sandbox
        held = await runs.get(run_id, tenant=tenant) if runtime is None else None
        if runtime is not None and runtime.worker_id is not None:
            # a worker's lease: the store asks it to stop first (its events are taken till it
            # ends), then its attempt here stops and ends it
            await runs.cancel(run_id, reason=reason, tenant=tenant)
            ending = self.stop(run_id, reason or "cancelled")
            assert ending is not None
            await asyncio.wait({ending})
        else:
            # it works or waits its turn here: it stops first, so its log takes its last
            # events, and its end is the store's cancel (``pipeline._settle_cancelled``)
            ending = await self._stopped(run_id, reason)
        if ending is None:  # neither works nor waits here: the store cancels it
            record = await runs.cancel(run_id, reason=reason, tenant=tenant)
            if held is not None and record.status is RunStatus.CANCELLED:  # no attempt ends it
                await sandbox.ended(self, await _sandbox_of(runs, held), run_id)
                self._unwatched(run_id)
        else:
            found = await runs.get(run_id, tenant=tenant)
            assert found is not None
            record = found
        # the run is cancelled whatever its children's endings: one that fails is in the log
        await children.children_ended(
            self, run_id, tenant, status=RunStatus.CANCELLED, reason=reason
        )
        return record

    async def _stopped(self, run_id: str, reason: str | None) -> asyncio.Future[Any] | None:
        """Stop run ``run_id``'s attempt here (or its wait for its turn) for ``cancel``, and
        wait for its end, which the store's cancel writes with ``reason``; ``None`` when
        nothing here ends it."""
        self.cancelling[run_id] = reason
        try:
            ending = self.stop(run_id, reason or "cancelled")
            if ending is not None:
                await asyncio.wait({ending})
            return ending
        finally:
            del self.cancelling[run_id]

    def stop(self, run_id: str, reason: str) -> asyncio.Future[Any] | None:
        """Stop what this process does for run ``run_id``, cancelled for ``reason``: its
        attempt under way stops now and ends it ``CANCELLED``; one waiting its conversation's
        turn takes none and ends so too (``Turns.cancel``). What is done once it ended here;
        ``None`` when the run neither works nor waits here."""
        runtime = self.running.get(run_id)
        if runtime is None:
            return self.turns.cancel(run_id, reason)
        return stopping.stop_attempt(runtime, reason)

    async def resume(
        self,
        interrupt_id: str,
        decision: InterruptDecision | str,
        *,
        answer: Any = None,
        reviewer: str,
        comment: str | None = None,
        remember: InterruptRemember = "once",
        tenant: str | None = None,
    ) -> Result:
        """Answer the interrupt a run is paused on (``interrupt_id``, or the run's id: what it
        waits on now). A run started in process continues here; a run that came from the queue
        goes back to it (``QUEUED``) and a worker continues it. ``answer`` is the answer to a
        question (a result from outside the run included: what an ``ask`` in a tool returns
        to it), or the edited arguments of an ``EDIT``. ``reviewer`` is who decided;
        ``comment`` their remark, kept with the decision (the run record, the ``decision``
        event, the span, the feedback); ``remember="run"`` with an ``approve`` of a tool call
        approves that tool's later calls in this run without asking (never another run's).
        ``tenant`` is the run's, named by a platform key only. A question a sub-agent asked is
        answered here, on its parent's run: the answer goes on to the sub-agent's run."""
        record, resolution = await self._resolution(
            interrupt_id,
            decision,
            answer,
            reviewer,
            tenant=await self.harness._tenant(tenant),
            comment=comment,
            remember=remember,
        )
        return self.hooks.answer(await self._continue(record, resolution))

    async def checkpoints(
        self, run_id: str, *, reader: str, tenant: str | None = None
    ) -> AsyncIterator[Any]:
        """The checkpoint history of a run of this agent, the newest first, as LangGraph's
        ``StateSnapshot``s (its ``get_state_history``: each with its ``values``, what runs
        ``next``, and its ``config``, whose ``checkpoint_id`` :meth:`rewind` takes) — read from
        what the run store keeps of the run (saved with its pause, and with a worker's
        progress), a page of ``bridges.rewind.CHECKPOINTS_PAGE`` at a time. Read-only.

        The run store keeps a run's checkpoint until the run ends: an ended run has no
        history left, and says so. For an agent whose runs keep their graph's checkpoints
        (``ReAct``, a ``middleware()`` graph); any other answers that it has none. ``reader``
        is who reads it: only the run's own user does (its states hold the conversation), as
        only they rewind it. ``tenant`` is the run's, named by a platform key only; a run that
        is not this agent's in that tenant is refused as every read of a run is."""
        record, journal = await self._kept(run_id, tenant)
        _own_user(record, reader, "reads its checkpoints")
        from trellis.harness.bridges import rewind  # noqa: PLC0415 - the react extra

        async for state in rewind.checkpoints(self.target, run_id, journal):
            yield state

    async def rewind(
        self,
        run_id: str,
        checkpoint_id: str,
        *,
        values: Any = None,
        reviewer: str,
        tenant: str | None = None,
    ) -> Result:
        """Continue a paused run's conversation from an earlier checkpoint of it
        (:meth:`checkpoints`), as LangGraph's time travel does — ``values`` applied to that
        state first, as its ``update_state`` applies them — in a new run of the same user and
        thread, with what the run kept of its own choices, to its end or its first pause. The
        run store records the new run (its ``metadata["rewound"]``: the run and the checkpoint
        it continues, ``reviewer`` and when); the run rewound stays as it was — paused on its
        question, its history readable: answer it, or cancel it.

        What the run already did in the world is not undone, so nothing is done twice
        unasked: a call that did more than read past the checkpoint asks a person before the
        new run makes it again, whatever was allowed for the run or the conversation before;
        a read is made again freely. What the run spent stays counted against the budget.

        Refused: a run at work (queued or running, on any server), a run that has ended with
        no checkpoints kept (kept only for an agent wrapped ``rewindable``), a ``reviewer``
        who is not the run's user, a checkpoint that is none of the run's, a run that is not
        this agent's in ``tenant`` (the key's own; a platform key names it), and an agent whose
        runs keep no checkpoints."""
        record, journal = await self._kept(run_id, tenant)
        if record.status is not RunStatus.PAUSED and not record.final:
            raise ConfigurationError(
                f"run {run_id} is {record.status.value.lower()}: a run is rewound while it is "
                "paused, or once it has ended (an agent wrapped rewindable)"
            )
        user = _own_user(record, reviewer, "rewinds it")
        start = await self._start(
            record.input,
            user=user,
            thread=record.thread_id,
            tenant=record.tenant_id,
            record_input=True,
        )
        from trellis.harness.bridges import rewind  # noqa: PLC0415 - the react extra

        seeded = await rewind.rewound(self.target, journal, start.run_id, checkpoint_id, values)
        if seeded is None:
            raise ConfigurationError(f"no checkpoint {checkpoint_id} of run {run_id}")
        seeded.engine = self.adapter.name  # a run of its own: it begins here
        kept = {key: record.metadata[key] for key in CHOICES if key in record.metadata}
        rewound = {
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "reviewer": reviewer,
            "at": datetime.now(UTC).isoformat(),
        }
        start = start.model_copy(update={"metadata": {**kept, REWOUND: rewound}})
        await admitted(self.harness.runs.start(start), "start")
        opened = RunRecord.from_start(start)
        return self.hooks.answer(await pipeline.attempt(self, opened, record.input, journal=seeded))

    async def _kept(self, run_id: str, tenant: str | None) -> tuple[RunRecord, Journal]:
        """A run of this agent whose checkpoints are read or rewound from, and the journal the
        run store keeps of it: the agent one whose runs keep their graph's checkpoints, the
        run its own in the caller's tenant (what every read of a run checks), and not ended —
        the run store clears a run's checkpoint with its ending, and what a conversation's turn
        keeps past it of any other agent holds no graph (``pipeline._history_kept``)."""
        if not run_scoped(self.target):
            raise ConfigurationError(NO_HISTORY)
        record = await self.harness.runs.get(run_id, tenant=await self.harness._tenant(tenant))
        if record is None or record.agent_id != self.id:
            raise ConfigurationError(f"no run {run_id} of agent {self.id}")
        artifacts = self.harness.runs.artifacts
        journal = await Journal.read(record.checkpoint, artifacts, tenant=record.tenant_id)
        if record.final and journal.graph is None:
            raise ConfigurationError(
                f"run {run_id} has ended ({record.status.value.lower()}) with no checkpoints "
                "kept: the run store keeps an ended run's checkpoints for an agent wrapped "
                "rewindable (h.wrap(rewindable=True)) only"
            )
        return record, journal

    async def schedule(
        self,
        cron: str,
        *,
        user: str,
        input: Any,
        tz: str = "UTC",
        tenant: str | None = None,
        run_timeout: float | None = None,
        budget: Budget | None = None,
        without: Collection[str] = (),
        framework_options: Mapping[str, Any] | None = None,
        document_ids: Sequence[str] | None = None,
        priority: int = 0,
        concurrency_key: str | None = None,
    ) -> Schedule:
        """Queue a run of this agent on ``cron`` (evaluated in ``tz``), for ``user`` with
        ``input``. Workers run them. Idempotent: the same agent, person, cadence and input are
        one schedule (agent-runs answers the existing one), so a redeploy adds none. Each
        fired run records the agent's ``version`` and takes what :meth:`start` takes for one
        run: ``run_timeout`` (else the agent's), ``budget``, ``without``, ``framework_options``
        (JSON),
        ``document_ids``, ``priority`` and ``concurrency_key`` — kept with the schedule (its
        ``metadata``, under the keys a started run keeps them under) and copied into every run
        it fires. Pause or resume it with ``trellis.runs.RunsClient``: ``schedules.update(id,
        ScheduleUpdate(enabled=…))``."""
        _kept_as_json(framework_options)
        queued = {"priority": priority or None, "concurrency_key": concurrency_key}
        ordered = {name: value for name, value in queued.items() if value is not None}
        if ordered and not SCHEDULES_QUEUE:
            raise ConfigurationError(
                f"schedule({', '.join(f'{n}=' for n in ordered)}) needs trellis-contracts "
                "0.6.1 or later: this one's ScheduleSpec has no priority or concurrency_key"
            )
        spec = ScheduleSpec(
            tenant_id=await self.harness._tenant(tenant),
            agent_id=self.id,
            name=f"{self.id} for {user}",
            cadence=cron,
            timezone=tz,
            on_behalf_of=user,
            input=input,
            timeout_seconds=self.timeout if run_timeout is None else run_timeout,
            agent_version=self.version,
            metadata=self._metadata(features(without), framework_options, document_ids, budget),
            **ordered,
        )
        return await admitted(self.harness.runs.schedules.create(spec), "schedule")

    # ------------------------------------------------------------------ surfaces
    def serve_chat(self, app: Any, *, path: str = "/agui", identity: Any = None) -> None:
        """Mount the AG-UI routes for this agent on a FastAPI ``app``. The caller is the user
        the trusted ``X-Trellis-Identity`` header names (as ``serve_a2a`` reads it; a request
        without it is ``401``), else ``identity(request) -> user`` when given."""
        from trellis.harness.agui import mount  # noqa: PLC0415 - optional extra

        mount(app, self, path=path, identity=identity)

    def serve_a2a(self, app: Any, url: str, *, identity: Any = None) -> None:
        """Publish this agent over A2A at ``url`` (its card and JSON-RPC routes on ``app``)."""
        from trellis.harness.a2a.server import mount  # noqa: PLC0415 - optional extra

        mount(app, self, url=url, identity=identity)

    # ------------------------------------------------------------------ used by surfaces
    async def _resolution(
        self,
        interrupt_id: str,
        decision: InterruptDecision | str,
        answer: Any,
        reviewer: str,
        *,
        tenant: str,
        comment: str | None = None,
        remember: InterruptRemember = "once",
    ) -> tuple[RunRecord, InterruptResolution]:
        run_id = run_of(interrupt_id)
        record = await self.harness.runs.get(run_id, tenant=tenant)
        if record is None or record.agent_id != self.id:
            raise ConfigurationError(f"no run {run_id} of agent {self.id}")
        if record.status is not RunStatus.PAUSED or record.awaiting is None:
            raise ConfigurationError(f"run {run_id} is {record.status.value}, not paused")
        if interrupt_id == run_id:  # the run's id: what it waits on now
            interrupt_id = record.awaiting.interrupt_id
        if record.parent_run_id is not None:
            raise ConfigurationError(
                f"run {run_id} is a sub-agent's run: answer the question its parent run "
                f"{record.parent_run_id} waits on"
            )
        if record.awaiting.interrupt_id != interrupt_id:
            raise ConfigurationError(
                f"run {run_id} waits on {record.awaiting.interrupt_id}, not {interrupt_id}"
            )
        chosen = InterruptDecision(str(decision).upper())
        awaiting = record.awaiting
        question = awaiting.tool_call is None
        model = question and asked_by_model(awaiting)
        if chosen in DECIDED and (model or (question and awaiting.options and answer is not None)):
            # a model's question, and a choice saying what was picked, is answered with what is
            # picked or said: yes or no tells the model nothing
            if answer is None:
                raise ConfigurationError(
                    f"not an answer to {interrupt_id}: it is answered with what is picked or "
                    "said, not approved or rejected"
                )
            chosen = InterruptDecision.ANSWER
        if chosen is InterruptDecision.ANSWER:  # an option handed back is that option
            answer = picked(awaiting, answer)
        named = choice(answer) if answer in awaiting.option_values else None
        if chosen is InterruptDecision.ANSWER and awaiting.tool_call is not None and named:
            (chosen, remember), answer = named, None  # an approval's choice: what it names
        edited = chosen is InterruptDecision.EDIT
        try:
            resolution = InterruptResolution(
                interrupt_id=interrupt_id,
                run_id=run_id,
                decision=chosen,
                answer=None if edited else answer,
                payload=answer if edited else None,
                reviewer=reviewer,
                comment=comment,
                remember=remember,
            )
        except PydanticError as exc:
            reasons = "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())
            raise ConfigurationError(f"not an answer to {interrupt_id}: {reasons}") from exc
        problem = answer_problem(record.awaiting, resolution) or await self._edit_problem(
            record.awaiting, resolution, tenant=tenant
        )
        if problem:
            raise ConfigurationError(f"not an answer to {interrupt_id}: {problem}")
        awaited = record.awaiting.payload
        if chosen is not InterruptDecision.CANCEL and is_hitl(awaited):
            hitl_response(awaited or {}, resolution)  # a decision the calls do not allow raises
        return record, resolution

    async def _edit_problem(
        self, awaiting: Interrupt, resolution: InterruptResolution, *, tenant: str
    ) -> str | None:
        """Why the edited arguments of a tool call do not fit the tool's input schema
        (``arguments_problem``). Only for a tool the agent's toolbox lists now: one it cannot
        list (an MCP server that is down) is left to the call, where the tool checks its own
        arguments when it runs; a call LangChain's middleware holds is the middleware's
        (``hitl_response``)."""
        call = awaiting.tool_call
        if (
            resolution.decision is not InterruptDecision.EDIT
            or call is None
            or is_hitl(awaiting.payload)
        ):
            return None
        try:
            tools = await self._toolbox(tenant).tools()
        except Exception as exc:
            log.info("the edit of %s is not checked: no toolbox (%s)", call.tool, exc)
            return None
        found = next((t for t in tools if t.name == call.tool), None)
        if found is None:
            return None
        problem = arguments_problem(found.spec.input_schema or {}, resolution.payload or {})
        return f"the edited arguments do not fit {call.tool}: {problem}" if problem else None

    async def _continue(
        self,
        record: RunRecord,
        resolution: InterruptResolution,
        listener: Callable[[RunEvent], None] | None = None,
        *,
        app: Frontend | None = None,
    ) -> Result:
        """The answered run's next attempt, in this process (a run that came from the queue
        goes back to it). ``app``: what its front end gives it now, over what the run kept
        (a surface's resume: the front end's current state)."""
        journal, resumed = await self._resumed(record, resolution)
        if resumed.status is RunStatus.CANCELLED:  # its children wait on nobody now
            await children.children_ended(
                self,
                record.run_id,
                record.tenant_id,
                status=RunStatus.CANCELLED,
                reason=reason_of(resolution),
            )
            # a background task's question, cancelled: the task with it
            await background.abandoned(self, record.awaiting, reason_of(resolution))
            await sandbox.ended(self, journal.sandbox, record.run_id)
            self._unwatched(record.run_id)
            chats.cancelled(self, record)  # the call it was asked about, said never run
        if resumed.status is not RunStatus.RUNNING:
            # cancelled, or back on the queue for a worker (a run that came from the queue)
            return Result(run_id=record.run_id, status=resumed.status)
        given = dict(resumed.metadata)
        if app is not None:
            given[FRONTEND] = app.kept()
        objects = self.run_objects.get(record.run_id)
        if objects is not None:  # the run's own objects: in the process it was started in
            given[FRAMEWORK_OPTIONS] = {**given.get(FRAMEWORK_OPTIONS, {}), **objects}
        resumed = resumed.model_copy(update={"metadata": given})
        return await pipeline.attempt(
            self, resumed, record.input, journal=journal, resolution=resolution, listener=listener
        )

    async def _resumed(
        self, record: RunRecord, resolution: InterruptResolution, *, handed_on: bool = False
    ) -> tuple[Journal, RunRecord]:
        """The paused run answered in the run store, with the journal its next attempt reads;
        a decision about a tool call becomes feedback (a sub-agent's question is fed back
        where it was asked: on the sub-agent's run; a decision on a call a helper the
        framework spawned made, on the helper's run, which recorded the call: the memory
        service counts an approval only where the call it approves was recorded). Refused for a
        change of engine, unless another run took the answer and hands it on (``handed_on``):
        it is never lost on the way."""
        runs = self.harness.runs
        assert record.awaiting is not None
        identity = Identity.of(record)
        feedback = (
            None
            if asked_by(record.awaiting) is not None
            else resolution.to_feedback(record.awaiting, identity.context())
        )
        helper_run = helpers.asked_inside(record.awaiting)
        if feedback is not None and helper_run is not None:
            # the run the decision is about (``Feedback.agent_run_id``): the helper's
            feedback = feedback.model_copy(update={"agent_run_id": helper_run})
            identity = helpers.helper_identity(identity, helper_run)
        # read before the resume: a journal that cannot be read leaves the run waiting
        journal = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
        if not handed_on and resolution.decision is not InterruptDecision.CANCEL:
            changed = await pipeline.engine_changed(self, record, journal)
            if changed is not None:
                log.warning("run %s: its answer is not taken: %s", record.run_id, changed)
                raise changed
        # The run store first: a decision is feedback only once it took effect. A resume
        # the store refuses (answered already, a stale interrupt) raises here, before
        # anything is sent, so approval patterns never learn from a decision that never was.
        resumed = await admitted(runs.resume(resolution, tenant=record.tenant_id), "resume")
        without = run_without(record)
        run_memory = await self.run_memory(identity, without)
        if (
            feedback is not None
            and run_memory is not None
            and "records" not in without | self.without
        ):
            await self.harness.writes.submit(
                "memory.feedback",
                lambda: run_memory.feedback(feedback),
                record=run_memory.record("feedback", record=feedback.model_dump(mode="json")),
            )
        return journal, resumed

    async def execute(self, job: Job) -> Result:
        """The next attempt of a run of this agent a worker claimed (``job``: its record, the
        worker holding its lease, the lease's length and the working time it says is left) —
        fresh from the queue, continuing after a person's answer, or after a worker died (its
        checkpoint is the progress it saved) — with its journal, governance, memory and
        limits. Any worker hands it the runs it claims: ``h.worker``, a
        ``trellis.runs.Worker(runs, agent.execute, [agent.id])``, or a loop of your own around
        ``runs.claim``."""
        record = job.record
        if record.agent_id != self.id:
            raise ConfigurationError(f"run {record.run_id} is {record.agent_id}'s, not {self.id}'s")
        queued = record.created_at if record.attempt == 1 else None
        if record.last_resolution is not None:  # queued again when a person answered
            queued = record.last_resolution.resolved_at
        if queued is not None:
            metrics.queue_waited(self.id, (datetime.now(UTC) - queued).total_seconds())
        artifacts = self.harness.runs.artifacts
        return await pipeline.attempt(
            self,
            record,
            record.input,
            journal=await Journal.read(record.checkpoint, artifacts, tenant=record.tenant_id),
            resolution=record.last_resolution,
            job=job,
        )

    async def _events(
        self, execute: Callable[[Callable[[RunEvent], None]], Any]
    ) -> AsyncIterator[RunEvent]:
        """Run ``execute(listener)`` in a task and yield what it emits up to its
        ``RUN_FINISHED``. Closing the iterator early cancels the task."""
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        task = asyncio.create_task(execute(queue.put_nowait))
        task.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (event := await queue.get()) is not None:
                yield event
                if event.type is RunEventType.RUN_FINISHED:
                    break
            await task  # surface an unexpected failure of the harness itself
        finally:
            if not task.done():
                task.cancel()

    async def events(
        self, run_id: str, *, after: int = 0, tenant: str | None = None
    ) -> AsyncIterator[RunEvent]:
        """A run's events, until it ends (a paused run's stay open: its next attempt's
        follow). With agent-runs (``RUNS_URL``) every event of the run past position ``after``
        in its log, then each as it is appended — wherever the run is executed (a worker, a
        replica). In process (no ``RUNS_URL``), the events of its attempts run in this process
        from now on (``after`` is not used: nothing is kept). ``tenant`` is the run's, named by
        a platform key only."""
        tenant = await self.harness._tenant(tenant)
        store = event_log(self.harness.runs)
        if store is not None:
            async for entry in store.stream_events(run_id, after=after, tenant=tenant):
                yield self.hooks.event(entry.event)
            return
        record = await self.harness.runs.get(run_id, tenant=tenant)
        if record is None or record.agent_id != self.id:
            raise ConfigurationError(f"no run {run_id} of agent {self.id}")
        if record.final:
            return
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        watchers = self._watching.setdefault(run_id, [])
        watchers.append(queue.put_nowait)
        runtime = self.running.get(run_id)
        if runtime is not None:  # the attempt running now
            runtime.events.listen(queue.put_nowait)
        try:
            while (event := await queue.get()) is not None:
                yield self.hooks.event(event)
                if event.type is RunEventType.RUN_FINISHED and event.outcome not in (
                    RunOutcome.INTERRUPT,
                    None,
                ):
                    return
        finally:
            watchers.remove(queue.put_nowait)
            if not watchers:
                del self._watching[run_id]

    def watchers(self, run_id: str) -> list[Callable[[RunEvent], None]]:
        """Who follows ``run_id``'s events in this process (``events``)."""
        return list(self._watching.get(run_id, ()))

    def _unwatched(self, run_id: str) -> None:
        """The run ended with no attempt to say so (cancelled while it waited): whoever
        follows its events here is done."""
        for watcher in self._watching.get(run_id, ()):
            watcher(None)

    # ------------------------------------------------------------------ used by the pipeline
    async def run_memory(
        self, identity: Identity, without: frozenset[Feature] = frozenset()
    ) -> RunMemory | None:
        """The memory service in the run's scope — none with memory off, for the deployment or
        for the run (``without=memory``: no push, no pull, no records)."""
        memory = self.harness.memory
        if memory is None or without | self.without >= MEMORY:
            return None
        await self.harness._registered(memory, identity, self.model or self.called)
        return memory.bind(identity)

    def _works_for(self, parent: Agent) -> None:
        """This agent is a sub-agent ``parent``'s framework runs, at work as an agent of its own
        (``background.agent_for``): it has ``parent``'s tool sources and, carrying no skills of
        its own, its skills (``skills.share``)."""
        skills.share(parent, self)

    async def tools_for(self, runtime: Runtime) -> list[Tool]:
        """The toolbox (kept fresh per tenant: ``tools/toolbox.py``), the memory pull
        tools — none, with a warning, when the memory service cannot list them —, the
        schedule tools (``schedules.py``) with ``list_runs`` (``own_runs.py``) and, in a run a
        person is known to read (``Runtime.attended``) whose framework's own question tool is
        not its ask (``Runtime.asks_natively``), ``ask_user`` (``tools/ask.py``; a target whose
        tools are fixed gets none of these; one its agent declares is offered in any run whose
        framework has none of its own: :meth:`_one_ask`), less the tools
        of what the run is without (``without=``: its MCP tools...); and the tools the run's
        front end declared (``frontend.py``), but one named as one of those, which is said in
        a warning."""
        box = self._toolbox(runtime.tenant)
        tools = await box.tools(code_mode=runtime.uses("code_mode"))
        tools = self._one_ask(runtime, tools)
        if (
            runtime.run_memory is not None
            and not self.adapter.fixed_tools
            and runtime.uses("memory_pull")
        ):
            try:
                tools.extend(await self.harness._pull_tools(runtime.run_memory))
            except Exception as exc:
                runtime.events.warning("memory_unavailable", f"no memory tools: {exc}")
        # the agent's own tool of the same name wins; a fired run (and a child working for one)
        # does its task, no more
        if not self.adapter.fixed_tools and runtime.fired is None:
            named = {t.name for t in tools}
            built_in = [*schedule_tools(runtime), *runs_tools()]
            tools.extend(t for t in built_in if t.name not in named)
            if ASK_USER not in named and runtime.asks_with_ask_user:
                tools.append(ask.for_run(runtime))
        tools = [t for t in tools if t.feature is None or runtime.uses(t.feature)]
        if runtime.frontend is not None and runtime.frontend.tools:
            theirs, taken = runtime.frontend.offered({t.name for t in tools})
            if taken:
                said = ", ".join(taken)
                runtime.events.warning("frontend_tools", f"the agent's own tools win: {said}")
            tools.extend(theirs)
        return tools

    async def native_tools(self, runtime: Runtime) -> dict[str, ToolSpec]:
        """The tools the framework gives the model itself (the adapter's ``native``), less the
        run's harness tools — with them the run's tool set — published to the tenant's catalog
        (an administrator's risk and rules govern them as any tool's), once per set of names
        per tenant — those that declare no side effects named then, in one warning. One that
        cannot be read is a warning: the run goes on with its harness tools."""
        try:
            specs = sandbox.offered(runtime, await self.adapter.native(self.target))
        except Exception as exc:
            runtime.events.warning("native_tools", f"the framework's own tools: {exc}")
            return {}
        found = {s.name: s for s in specs if s.name not in runtime.toolbox}
        names = tuple(found)
        if found and self._published_native.get(runtime.tenant) != names:
            governance = self.harness._governance(runtime.tenant)
            await governance.publish(list(found.values()))
            said_undeclared(list(found.values()))
            self._published_native[runtime.tenant] = names
        return found

    def _toolbox(self, tenant: str) -> Toolbox:
        box = self._toolboxes.get(tenant)
        if box is None:
            box = self._toolboxes[tenant] = self.harness._toolbox(
                [*self.sources, *self._code_tools],
                tenant=tenant,
                without=self.without,
                agent_id=self.id,
            )
        return box

    async def push(self, runtime: Runtime) -> PromptContext | None:
        """What is pushed into the framework's input, in the runtime's context: the memory
        context (:meth:`remembered`), returned when there is one — or, with memory off, the
        conversation's earlier turns (:meth:`recalled`) — and after it the front end's
        context and state (``frontend.rendered``), which take at most
        :data:`~trellis.harness.frontend.SHARE` of the context's token budget, the memory
        context the rest; and when to ask (:func:`asking_note`) where the model has a question
        tool (:meth:`offers_a_question`) and the memory context did not say it already —
        once, memory on or off."""
        app, used = frontend.rendered(
            runtime.frontend, runtime.state, int(self.context_budget * frontend.SHARE)
        )
        pushed = None
        # what the user's previous conversation ended with, read while memory builds the
        # context (a conversation's first message, memory on: ``chats.early``)
        early = chats.early(runtime)
        if runtime.run_memory is None:
            await self.recalled(runtime)
        else:
            pushed = await self.remembered(runtime, budget=self.context_budget - used)
        # the tools whose earlier results reach the model past their age: in the replayed
        # messages (marked), in what the framework's own replay holds, in the steps list
        # (the note said where it was before the list: ahead of what still waits, and the list)
        stale = [*snapshots.marked(runtime.history or ()), *await self.earlier_stale(runtime)]
        said, listed = await self.chats_said(runtime, early)
        self.freshness_noted(runtime, [*stale, *listed])
        await self.waiting_noted(runtime)
        if said is not None:
            add_context(runtime, said)
        if app:
            add_context(runtime, app)
        asking = asking_note(self.asks_user(runtime))
        if asking not in (runtime.pushed_context or "") and self.offers_a_question(runtime):
            # when to ask reaches the model wherever it has a question tool, memory or none
            add_context(runtime, asking)
        bound = self._bound_said(runtime)
        if bound is not None and bound not in (runtime.pushed_context or ""):
            add_context(runtime, bound)
        return pushed

    def _bound_said(self, runtime: Runtime) -> str | None:
        """What the run's note says where its target's tools are fixed when it is built
        (``Adapter.binds``: ``h.harness_tools()`` in a graph built by hand) — the harness adds
        nothing to such a target's instructions, where every other run is told it
        (``schedules.dated``): binding a schedule tool, the schedules' rules and the day and
        hour in the user's zone, with the folder its commands work in where it binds the
        harness's shell; binding the shell alone, that folder (``sandbox.worked_in``).
        ``None`` for any other run."""
        if not self.adapter.fixed_tools:
            return None
        shell = self.adapter.binds(self.target, {sandbox.EXEC})
        if self.adapter.binds(self.target, set(SCHEDULE_TOOLS)):
            return dated(runtime, commands=shell)
        return sandbox.worked_in(runtime) if shell else None

    async def earlier_stale(self, runtime: Runtime) -> list[str]:
        """Where the harness sees none of the model's requests to mark an earlier turn's result
        in (OpenAI Agents, Claude's and Kimi's own sessions, a graph built by hand: not
        ``Adapter.marks_earlier``), the tools whose results the conversation's earlier turns
        hold past their age, for the run's note (:meth:`freshness_noted`) — what memory's
        replay and ``middleware._stale_noted`` say; none when memory's context said it already
        (``freshness-03``: those adapters answered from the earlier stock; OpenAI with memory on
        too, its session's replay marked and no note: :meth:`_earlier_turns`)."""
        if getattr(self.adapter, "marks_earlier", False) or _NOTE_START in str(
            runtime.pushed_context
        ):
            return []
        try:
            earlier = await self._earlier_turns(runtime)
        except Exception:  # a store that cannot say: nothing is marked, as before
            return []
        age = functools.partial(snapshots.declared_max_age, runtime)
        return snapshots.out_of_date(earlier, age)[1]

    def freshness_noted(self, runtime: Runtime, stale: Sequence[str]) -> None:
        """The one owner of whether the run's context says that earlier values may have
        changed (``snapshots.note``): when an earlier turn's live result past its age reaches
        the model from any source (``stale``: the replay's marked results, the framework's own
        replay, the steps list), naming each tool once — and never a second time where memory's
        context says it already. A thread its framework keeps is noted in its request by the
        middleware (``middleware._stale_noted``) too, for the results its thread holds; the
        steps list can say turns that thread does not hold (a calls-route click's turn, those
        before a restart), so both can name tools: the request is sent one note naming them all
        (``snapshots.with_note``, where the note is said after the question)."""
        note = snapshots.note(dict.fromkeys(stale), kept=runtime.kept_from.values())
        if note is not None and _NOTE_START not in str(runtime.pushed_context):
            add_context(runtime, note)

    async def waiting_noted(self, runtime: Runtime) -> None:
        """The run's context names what an earlier turn of its conversation still waits on a
        person for (``conversation.waits_said``: a new message is a new run, not the answer), on
        every adapter; once, and nothing when nothing waits or the store cannot say. The waits
        are kept on the run (``Runtime.awaited``): a framework session told of one that ended
        is told it has (``bridges.note``), and is listed for (``conversation.awaited``)."""
        if _WAITING_START in str(runtime.pushed_context):
            return
        last = session_note(runtime, runtime.replay.journal.session)
        told = last.waited if last is not None else ()
        try:
            runtime.awaited = await conversation.awaited(runtime, told=told)
        except Exception:  # a store that cannot say: nothing is said, as before
            return
        line = conversation.waits_said(runtime.awaited)
        if line is not None:
            add_context(runtime, line)

    async def chats_said(self, runtime: Runtime, early: Any = None) -> tuple[str | None, list[str]]:
        """What the run's context says of where its message stands among its user's chats
        (``chats.facts``: its conversation's first message, what the previous one ended with —
        ``early``: as read beside the context call —; with memory off, the earlier turns' times
        and steps), on every adapter, and the tools whose results its steps say past their age
        (``chats.stale``), for the run's note; nothing when the stores cannot say."""
        try:
            found = await chats.facts(runtime, early)
        except Exception:  # a store that cannot say: nothing is said
            return None, []
        if found is None:
            return None, []
        return chats.said(found, snapshots.zone(runtime)), chats.stale(runtime, found)

    async def _earlier_turns(self, runtime: Runtime) -> list[Said]:
        """The earlier turns :meth:`earlier_stale` reads: memory's thread where an OpenAI
        run's session replays it (``bridges.session.thread``: the one read of the attempt,
        shared); none where memory's window was replayed as the run's messages, marked and
        noted already (:meth:`remembered`); else the run store's, with the transcripts this
        process kept (:meth:`recorded_run`)."""
        if runtime.run_memory is not None:
            store = self.adapter.thread_store(self.target, runtime.framework_options)
            if store is history.MEMORY_THREAD:
                return await session.thread(runtime)
            if self.window(runtime) is Window.MESSAGES:
                return []
        return await conversation.earlier(runtime, whole=True, replayed=False)

    def offers_a_question(self, runtime: Runtime) -> bool:
        """Whether the run's model has a question tool: ``ask_user`` (:meth:`asks_user`), or
        its framework's own where that is the run's ask (``Runtime.asks_natively``: Claude's
        and Kimi's ``AskUserQuestion``, which any other run does not offer or declines)."""
        return self.asks_user(runtime) or runtime.asks_natively

    def teams(self, runtime: Runtime) -> list[str]:
        """The run's tools that are the team's, not the harness's: those its toolbox last
        listed (its builder's sources, the gateway's MCP tools for the virtual key) but those
        the harness gives by itself (its shell: not among ``Runtime.tool_names``) — never the
        harness's own tools nor the app's, which no toolbox lists."""
        own = set(runtime.tool_names())
        listed = self._toolbox(runtime.tenant).listed()
        return [name for name in listed if name in own or name not in runtime.toolbox]

    def asks_user(self, runtime: Runtime) -> bool:
        """Whether the run's model is offered the harness's ``ask_user``: among the run's tools,
        or bound in a graph built with it (``Adapter.binds``: ``h.harness_tools()``) where the
        run may ask — elsewhere a call of it is refused (``bridge._off``)."""
        if ASK_USER in runtime.toolbox:
            return True
        bound = self.adapter.fixed_tools and self.adapter.binds(self.target, {ASK_USER})
        return bound and runtime.asks_with_ask_user

    async def recalled(self, runtime: Runtime) -> None:
        """With memory off (or unreachable where it replays the conversation), the
        conversation's earlier turns from the run store (``conversation.earlier``: as many as
        the model's window leaves room for, never a count of turns; each one's question and
        answer; whole — its tool calls and their results too, as kept here — for a
        target that takes messages and fits each request to a known window: ``ReAct``'s
        ``FitWindow`` and clearing, a result past its tool's age marked out of date as memory's
        window marks it, and the context saying so in one line: :meth:`freshness_noted`) — only
        where nothing else keeps them (ADR 0005): not where the
        framework keeps its own thread (a checkpointer, a session of the run's, a conversation
        on OpenAI's servers) or continues the session it kept for the conversation's last turn
        (``Runtime.continued``). A target that takes messages (``Adapter.history_in ==
        "messages"``) gets them as its own (a function as ``agent.history``); the others in the
        context's text."""
        if self.keeps_turns(runtime) and not await self._thread_lost(runtime):
            return
        whole = self.adapter.history_in == "messages" and self.model_window is not None
        try:
            spare = await self.unused_context(runtime) if whole else 0
            earlier = await conversation.earlier(runtime, whole=whole, spare=spare)
        except Exception as exc:
            runtime.events.warning("earlier_turns", f"the conversation's earlier turns: {exc}")
            return
        if not earlier:
            return
        if self.adapter.history_in == "messages":
            # each result past its age marked; the note naming those tools is said once, by
            # :meth:`freshness_noted` (``snapshots.marked``)
            runtime.history, _ = snapshots.out_of_date(
                earlier, lambda name: snapshots.declared_max_age(runtime, name)
            )
        else:
            runtime.context = conversation.rendered(earlier)

    async def _thread_lost(self, runtime: Runtime) -> bool:
        """Whether the framework's own thread holds none of the conversation, where it says
        whose turns it holds (``Adapter.held_runs``: a checkpointer kept in RAM, a new
        process's after a restart): the run store's turns are then replayed as where it keeps
        none (:meth:`recalled`). What it holds is kept for the list of earlier turns
        (``Runtime.framework_held``, ``chats``); a store that cannot be read is a warning,
        and taken to hold them all."""
        if runtime.continued:
            return False
        try:
            runtime.framework_held = await self.adapter.held_runs(self.target, runtime)
        except Exception as exc:
            runtime.events.warning("earlier_turns", f"the turns the framework holds: {exc}")
            return False
        return runtime.framework_held == frozenset()

    def keeps_turns(self, runtime: Runtime) -> bool:
        """Whether the run's framework keeps the conversation's earlier turns itself, whole:
        its own thread (a checkpointer, a session of the run's, a conversation on OpenAI's
        servers) or the session it kept for the conversation's last turn
        (``Runtime.continued``) — where the harness replays none (:meth:`recalled`). Not the
        run's own session a resume after a pause goes on in: on another worker it is the
        session as the pause saved it, which holds none of the turns served since."""
        store = self.adapter.thread_store(self.target, runtime.framework_options)
        return runtime.continued or (store is not None and store is not history.MEMORY_THREAD)

    async def unused_context(self, runtime: Runtime) -> int:
        """The tokens of the pushed context's budget the run's context leaves unused, where the
        run store's turns are replayed (:meth:`recalled`: memory off, or unreachable): the front
        end's context and state (``frontend.rendered``) take their part; memory's part holds,
        with memory off, the earlier turns said under ``## This conversation``
        (``chats.facts``, within ``chats.facts_budget``), and nothing with memory unreachable
        (no memory context, and the facts say no earlier turn with memory on).
        :meth:`conversation_budget` keeps all of it out, as the turns are chosen before the
        facts are said (and the facts say those turns): what is not taken is room the
        replay's newest turns whole may take too. A run store that cannot be read raises, as
        the replay's own read would (:meth:`recalled` warns, once)."""
        said = ""
        if runtime.run_memory is None:  # (with memory on, the facts would read memory)
            found = await chats.facts(runtime)
            said = chats.said(found, snapshots.zone(runtime)) if found is not None else ""
        share = int(self.context_budget * frontend.SHARE)
        _, app = frontend.rendered(runtime.frontend, runtime.state, share)
        return max(0, self.context_budget - app - chats.tokens(said))

    async def remembered(
        self, runtime: Runtime, *, budget: int | None = None
    ) -> PromptContext | None:
        """The memory context for this run, in the runtime. Asked with the run's tool set —
        the harness's tools and the ones its framework gives the model itself
        (``Runtime.native``: an OpenAI Agents agent's own, hosted, MCP and handoff tools,
        Claude's built-ins and MCP tools, a graph's tool nodes', a Deep Agent's sub-agents') —
        it carries the skills the agent learned for the task, and - from five tools, the
        service's threshold - the tools that fit (the ``hints`` feature): context on top of the
        tools the run has, which takes none away. They are named beside the context
        (:func:`fitting_line`, those the context does not name already) and kept in the
        runtime (``Runtime.fitting``); every tool stays offered as its framework offers it.
        The tenant's first hints wait for its tools to be indexed (``Toolbox.indexed``); hints
        below :data:`HINT_FLOOR` name none; the tools behind Code Mode are asked about too, and
        those the context names are said to be reached by a script (:func:`scripted_line`).
        ``budget``: its tokens (else the agent's :attr:`context_budget`). A failure is a
        warning."""
        memory = runtime.run_memory
        if memory is None or not runtime.task or not runtime.uses("memory_push"):
            return None
        own = runtime.tool_set()
        hints = runtime.uses("hints")
        box = self._toolbox(runtime.tenant)
        hidden = box.hidden(code_mode=runtime.uses("code_mode"))
        behind = [n for n in hidden if n not in own]
        if hints:
            await box.indexed()
        window = await self.asked_window(runtime)
        replayed = self.conversation_budget(runtime) if window is Window.MESSAGES else None
        # taken before memory is asked: a turn that lands while it answers is in its window
        # or in these, never in neither
        on_its_way = self.on_its_way(runtime, window)
        # left to the model's own search only where the run offers it one
        recall = runtime.uses("memory_recall") or SEARCH_TOOL not in runtime.toolbox
        with retrieval_span(runtime.task) as span:
            try:
                pushed = await memory.context(
                    runtime.task,
                    tools=[*own, *(behind if hints else ())] or None,
                    window=window,
                    hints=hints,
                    budget=self.context_budget if budget is None else budget,
                    conversation_budget=replayed,
                    document_ids=runtime.document_ids,
                    recall=recall,
                )
            except Exception as exc:
                runtime.events.warning("memory_unavailable", f"no memory context: {exc}")
                if window is not Window.NONE:
                    # memory replays the conversation: without it, the run store's turns do
                    await self.recalled(runtime)
                return None
            output(span, pushed.rendered)
        stale: list[str] = []
        if window is Window.MESSAGES:
            said = from_window(pushed.conversation.messages if pushed.conversation else [])
            runtime.history, stale = snapshots.out_of_date(
                await self.caught_up(runtime, said),
                lambda name: snapshots.declared_max_age(runtime, name),
            )
        # the hints are memory's context, on top of the tools the run has: they name the tools
        # that fit, and take none away (every tool stays listed as its framework lists it)
        candidates = [n for n in pushed.tool_names if n in runtime.toolbox or n in runtime.native]
        best = max((t.confidence for t in pushed.tools or ()), default=0.0)
        runtime.fitting = tuple(candidates) if hints and best >= HINT_FLOOR else ()
        status = pushed.evidence_status
        runtime.evidence = status
        runtime.pushed = {
            "bundle_id": pushed.bundle_id,
            "memory_ids": pushed.memory_ids[:CITED_MAX],
        }
        note = memory_note(
            status,
            # a question a hinted tool answers is no question memory must answer
            answered=hints and best >= HINT_FLOOR,
            search=SEARCH_TOOL in runtime.toolbox,
            recall=recall,
        )
        missing = pushed.missing_sections
        if missing:
            runtime.events.warning(
                "memory_partial", f"memory context answered without: {', '.join(missing)}"
            )
        parts = (
            told_once(pushed.rendered, note),
            fitting_line(runtime.fitting, pushed.rendered),
            scripted_line(behind, pushed.rendered),
            partial_line(missing, search=SEARCH_TOOL in runtime.toolbox),
            self.unwritten_said(runtime, pushed.rendered, on_its_way),
            note,
            snapshots.note(stale, kept=runtime.kept_from.values()),
            *reading_notes(pushed.rendered, recall=recall, note=note),
            asking_notes(pushed.rendered, asks_user=self.asks_user(runtime)),
        )
        rendered = "\n\n".join(part for part in parts if part)
        runtime.context = rendered or None
        runtime.past_results = query.past_refs(pushed.rendered)
        runtime.events.emit(
            RunEventType.CONTEXT_LOADED,
            data={"chars": len(rendered), "evidence_status": status},
        )
        return pushed

    async def caught_up(self, runtime: Runtime, window: list[Said]) -> list[Said]:
        """Memory's ``window`` with the conversation's latest turns it does not hold yet, from
        the run store (``conversation.earlier``: each one's question and answer, within the
        conversation's budget): a turn whose transcript was still on its way when its run
        returned (past :data:`TURN_WRITE_SECONDS`, queued), on whichever process ran it.
        Matched by message id — the window gives each chat message's back
        (``history.from_window``) — so a turn memory holds is never said twice: only the turns
        after the newest one it holds are read and added (all the run store gives when the
        window is empty), and none when the window names no turn the run store has (written
        before the window gave ids back, another agent's). One listing of the run store a
        turn, and one run read for each turn memory lacks. A run store that cannot be read is
        a warning, and the window is as memory gave it."""
        known = {s.id for s in window if s.id is not None}
        if window and not known:
            return window
        try:
            return [*window, *await conversation.earlier(runtime, held=known)]
        except Exception as exc:
            runtime.events.warning("earlier_turns", f"the conversation's earlier turns: {exc}")
            return window

    def on_its_way(self, runtime: Runtime, window: Window) -> dict[str, list[Said]]:
        """The conversation's turns still on their way to memory, as they stand now, for a
        rendered ``window`` to say after it (:meth:`unwritten_said`; none for another: a
        messages window reads them from the run store, :meth:`caught_up`)."""
        if window is not Window.RENDERED:
            return {}
        return self.still_unwritten(runtime)

    def still_unwritten(self, runtime: Runtime) -> dict[str, list[Said]]:
        """The conversation's earlier turns this process wrote whose transcript is still on its
        way to memory (:attr:`unwritten`), as they stand now, oldest first, by run id — the
        run's own left out (an earlier attempt's: its framework holds it). What reads memory's
        conversation takes them before it asks memory, so that one landing meanwhile is in one
        of the two (:meth:`unwritten_said`; ``bridges.session.thread``, the OpenAI Agents
        SDK's session)."""
        on_its_way = self.unwritten.get(runtime.conversation) or {}
        return {run_id: said for run_id, said in on_its_way.items() if run_id != runtime.run_id}

    def unwritten_said(
        self, runtime: Runtime, rendered: str, on_its_way: Mapping[str, list[Said]] | None = None
    ) -> str:
        """The conversation's turns this process wrote whose transcript is still on its way to
        memory (:attr:`unwritten`; ``on_its_way``: as they stood before ``rendered`` was read,
        so that one landing meanwhile is not lost between the two) — those memory's
        ``rendered`` window does not say already — as text after it: a rendered window names
        no message ids, so the run store's turns cannot be matched to it (:meth:`caught_up` is
        the messages window's)."""
        if on_its_way is None:
            on_its_way = self.still_unwritten(runtime)
        turns = [
            said for said in on_its_way.values() if not all(s.content in rendered for s in said)
        ]
        return conversation.latest([s for turn in turns for s in turn]) if turns else ""

    def _named_window(self) -> int | None:
        """The window of the model the target names (``Adapter.names_model``), looked up by the
        harness's own route."""
        named = self.adapter.names_model(self.target, self.framework_options)
        return None if named is None else known_window(named, self.harness.model_gateway)

    def conversation_budget(self, runtime: Runtime) -> int | None:
        """The tokens the replayed conversation may take — memory's window, or the run store's
        turns the harness replays itself (``conversation.replay_budget``): what the run's next
        request leaves of the model's window once its instructions, offered tools (a
        graph's own among them where the harness holds none back) and question are in (LangChain's
        ``count_tokens_approximately``), with the pushed context's budget (memory's and the
        front end's; with memory off, the earlier turns' facts in memory's part:
        ``chats.facts_budget``) and a reply's room kept (:func:`conversation_budget`); ``None``
        when the window is not known (memory's: the service's default; the run
        store's: ``conversation.EARLIER_TOKENS``)."""
        if not self.model_window:
            return None
        from langchain_core.messages import HumanMessage, SystemMessage  # noqa: PLC0415 - extra
        from langchain_core.messages.utils import count_tokens_approximately  # noqa: PLC0415

        specs = [t.spec for t in runtime.toolbox.values()] + list(runtime.native.values())
        tools: list[Any] = [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.input_schema,
                },
            }
            for s in specs
        ]
        harnessed = HARNESS_TOOLS in (getattr(self.target, "channels", None) or {})
        if summarized_at(self.target) is not None or not harnessed:
            # a graph's own tools the harness holds none of — a graph without its middleware
            # (``HarnessTools``: nothing holds them back), or ``ReAct`` that summarizes its own
            # older turns (holds none) — are offered on every request: Deep Agents' file,
            # planning and helper tools, in no toolbox of the run. Left out, a long chat's
            # replay set Deep Agents' summarization off on every turn
            named = {s.name for s in specs}
            tools += [t for t in bound_tools(self.target) if getattr(t, "name", None) not in named]
        # what it is told after its instructions too: of schedules (``told``; the day line
        # after it is a few tokens, left uncounted as it always was)
        instructed = "\n\n".join(p for p in (self.instructions, told(runtime)) if p)
        said = [SystemMessage(instructed), HumanMessage(runtime.task)]
        holds = count_tokens_approximately(said, tools=tools)
        # the pushed context's: memory's and the front end's (:meth:`push`) — with memory off,
        # the conversation's earlier turns said in memory's part (``chats.facts_budget``)
        context = self.context_budget
        # under where the target summarizes its own older turns, when that is below what a
        # request may hold: a summary lives in the run, so a replay past it paid one every turn
        share = min(FIT_SHARE, summarized_at(self.target) or FIT_SHARE)
        return conversation_budget(self.model_window, holds=holds, context=context, share=share)

    def unreached(self, runtime: Runtime) -> None:
        """The memory context pushed for ``runtime`` reached nothing: the adapter found no
        place for it in the input (a function's text, a graph's input with no messages) and
        the run's own code never read it (``agent.context``). Said once per agent, naming the
        fix (:data:`UNREACHED_FIX`); the context is left as it is, never put elsewhere."""
        if self._unreached_said or runtime.context_read:
            return
        self._unreached_said = True
        message = (
            f"{self.id}: the memory context pushed for its runs reaches neither its input nor "
            f"its code, so the agent answers without it: {UNREACHED_FIX[self.adapter.name]}"
        )
        log.warning("%s", message)
        runtime.events.warning("memory_context", message)

    def window(self, runtime: Runtime) -> Window:
        """How this run's context carries the thread's recent messages: not at all where the
        framework owns the thread (a durable store, ``history.owner``) or continues the session
        it kept for the conversation's last turn (``Runtime.continued``: that session replays
        the turns, ADR 0005 §4); as the framework's own
        messages where memory owns it, the framework keeps no store and replays messages; in
        the context's text otherwise — a store kept in RAM included, which a restart empties:
        where it still holds every turn, the window is left out (:meth:`replays_itself`)."""
        if runtime.continued:
            return Window.NONE  # the continued session holds the turns
        store = self.adapter.thread_store(self.target, runtime.framework_options)
        if self.owner(runtime, store) is history.Owner.FRAMEWORK or store is history.MEMORY_THREAD:
            return Window.NONE  # the framework's store holds it, or reads memory's thread itself
        if store is None and self.adapter.replays_history:
            return Window.MESSAGES
        return Window.RENDERED

    async def asked_window(self, runtime: Runtime) -> Window:
        """The window this run's context is asked with: :meth:`window`, left out where the
        framework's own store, kept in RAM, replays every turn (:meth:`replays_itself`)."""
        window = self.window(runtime)
        if window is Window.RENDERED and await self.replays_itself(runtime):
            return Window.NONE  # never given twice
        return window

    async def replays_itself(self, runtime: Runtime) -> bool:
        """Whether the framework's own thread store, kept in RAM, holds every turn of the
        conversation the run store lists (``Adapter.held_runs``, ``conversation.held``): it
        replays them, so memory's rendered window would say them twice. A store that lacks
        one (a restarted worker's, one another replica's turn went past) leaves memory's
        window on; so does a store or run store that cannot be read (a warning)."""
        if self.adapter.thread_store(self.target, runtime.framework_options) is None:
            return False
        try:
            runs = await self.adapter.held_runs(self.target, runtime)
            return await conversation.held(runtime, runs)
        except Exception as exc:
            runtime.events.warning("earlier_turns", f"the turns the framework holds: {exc}")
            return False

    def owner(self, runtime: Runtime, store: Any = ...) -> history.Owner:
        """Who owns the run's conversation (``history.owner``) — of ``store`` when it was read."""
        if store is ...:
            store = self.adapter.thread_store(self.target, runtime.framework_options)
        return history.owner(store, agent_id=self.id)

    async def record_tool(self, runtime: Runtime, call: ToolCall, outcome: ToolOutcome) -> None:
        """A tool call, recorded in the memory service under the run — or, made while a helper
        the framework spawned works (``bridges.helpers.inside``), under the helper's run."""
        helper = helpers.inside(runtime)
        memory = helper.memory if helper is not None else runtime.run_memory
        if memory is None or not runtime.uses("records") or call.tool in _pull(self):
            return
        record = memory.record(
            "record_tool",
            call=call.model_dump(mode="json"),
            outcome=outcome.model_dump(mode="json"),
        )
        # kept in the journal until it lands: a process killed before then leaves it to the
        # attempt after it (``resent_records``)
        kept = runtime.replay.journal.unrecorded
        key = content_key("record_tool", record["args"]["call"])
        if len(kept) < UNRECORDED_MAX:
            kept[key] = record

        async def sent() -> None:
            await memory.record_tool(call, outcome)
            kept.pop(key, None)

        await self.harness.writes.submit(
            "memory.record_tool", sent, events=runtime.events, record=record
        )

    async def resent_records(self, runtime: Runtime) -> None:
        """The tool records an earlier attempt queued and did not see land (its process died
        first; ``Journal.unrecorded``), queued again: each is the same write, which the
        service stores once."""
        kept = runtime.replay.journal.unrecorded
        for key, record in list(kept.items()):
            work = self.harness._replay(record)
            if work is None:  # memory off here: nothing to send it to
                continue

            async def sent(work: Callable[[], Awaitable[object]] = work, key: str = key) -> None:
                await work()
                kept.pop(key, None)

            await self.harness.writes.submit(
                "memory.record_tool", sent, events=runtime.events, record=record
            )

    async def recorded_run(self, runtime: Runtime, messages: Sequence[Said]) -> None:
        """The attempt's transcript, whether the run succeeded, paused or failed. Where memory
        owns the conversation (``history.owner``), it is written before the run returns, so
        the next turn's window holds it wherever that turn runs; a write that fails there is
        queued like every other (:mod:`trellis.harness.writes`: retried, spooled). It is kept in
        this process for the conversation's later turns too (``Agent.results``,
        ``conversation.earlier``): their earlier turns with memory off, and with memory on
        which tools' earlier results are out of date (:meth:`earlier_stale`)."""
        memory = runtime.run_memory
        await chats.ran(runtime)  # its tool calls, for its conversation's later turns to be told
        if not messages:
            return
        if runtime.parent is None and runtime.conversation != runtime.run_id:
            # its later turns read this one here (``conversation.earlier``): with memory off,
            # nothing else keeps it; with memory on, which tools' results are out of date
            self.results.said(runtime.conversation, runtime.run_id, messages)
        if memory is None or not runtime.uses("records"):
            return
        self.called = self.called or runtime.called
        if self.model is None and self.called is not None and self.harness.memory is not None:
            # the model this run's replies named, told before its turn is written: the
            # service's work on the turn goes where the agent's does (``Harness._registered``)
            await self.harness._registered(
                self.harness.memory, runtime.identity, self.called, within=TURN_WRITE_SECONDS
            )
        run_id, attempt = runtime.run_id, runtime.attempt
        conversation_key = runtime.conversation
        on_its_way = self.unwritten.get(conversation_key) or {}
        # written now only when no earlier turn of the conversation is still on its way: past
        # one, it would be stored before it — it goes behind them instead
        if self.owner(runtime) is history.Owner.MEMORY and not on_its_way:
            try:
                async with asyncio.timeout(TURN_WRITE_SECONDS):
                    await memory.record_messages(messages, run_id, attempt)
                return
            except Exception as exc:
                log.warning(
                    "the turn could not be written before the run returned; it is queued",
                    extra={"run_id": run_id, "error_class": type(exc).__name__},
                )
        await self._queued_turn(runtime, memory, messages, on_its_way)

    async def _queued_turn(
        self,
        runtime: Runtime,
        memory: RunMemory,
        messages: Sequence[Said],
        on_its_way: dict[str, list[Said]],
    ) -> None:
        """The turn's transcript queued (``writes``: retried, spooled); until memory has it,
        the conversation's next turns read it from here (:attr:`unwritten`). Memory keeps a
        conversation's messages in the order they arrive, so the write sends the earlier turns
        still on their way first, each as its own write again (memory stores a message once):
        whichever write lands first, the conversation is in order, and no write waits for
        another."""
        run_id, attempt, conversation_key = runtime.run_id, runtime.attempt, runtime.conversation
        attempts = self.attempts_of.get(conversation_key) or {}
        attempts[run_id] = (attempt, memory)
        self.attempts_of[conversation_key] = attempts
        on_its_way[run_id] = list(messages)
        self.unwritten[conversation_key] = on_its_way
        # in the order they were said, this one last; each under its own run's scope, so a turn
        # sent again is its first write byte for byte (its retry key's payload)
        turns = [(r, said, *attempts.get(r, (1, memory))) for r, said in on_its_way.items()]

        async def written() -> None:
            for turn_id, said, said_in, its_memory in turns:
                if turn_id in on_its_way:  # else in memory already
                    await its_memory.record_messages(said, turn_id, said_in)
                    on_its_way.pop(turn_id, None)  # its window says it from now on
                    attempts.pop(turn_id, None)

        await self.harness.writes.submit(
            "memory.transcript",
            written,
            events=runtime.events,
            record=memory.record(
                "record_messages",
                messages=[recorded(m) for m in messages],
                run_id=run_id,
                attempt=attempt,
            )
            | {ORDER: [conversation_key, time.time()]},
        )

    async def recorded_outcome(self, runtime: Runtime, status: RunStatus, note: str | None) -> None:
        """How the run ended, as the run's ``system`` feedback: the lowest-ranked voice on
        its outcome (the judge's and a person's override it in the memory service). Its
        ``confirm`` is unverified, so the service keeps it as the outcome only: it moves no
        memory's confidence, learned skill or tool statistic. It keeps what the run's context
        showed (``Runtime.pushed``, under :data:`PUSHED_BUNDLE` and :data:`PUSHED_MEMORIES`):
        the memories a person's verdict on the run cites when no grounding verdict did
        (``h.feedback``)."""
        memory = runtime.run_memory
        verdict = OUTCOME_VERDICTS.get(status)
        if memory is None or not runtime.uses("records") or verdict is None:
            return
        feedback = {
            "verdict": verdict,
            "source": "system",
            "comment": note,
            "key": f"{runtime.run_id}:outcome",
            # what its context showed, which a person's verdict on the run cites
            "metadata": {
                PUSHED_BUNDLE: runtime.pushed["bundle_id"],
                PUSHED_MEMORIES: runtime.pushed["memory_ids"],
            }
            if runtime.pushed
            else None,
        }
        await self.harness.writes.submit(
            "memory.outcome",
            lambda: memory.run_feedback(**feedback),
            events=runtime.events,
            record=memory.record("run_feedback", **feedback),
        )

    async def grounded(self, runtime: Runtime, answer: Any, pushed: PromptContext | None) -> None:
        """On a sampled run, the answer (:func:`graded`) checked against the context it was
        given (the memory service's ``/v1/verify``, which records it as the run's ``judge``
        feedback), and the score put on the run's trace. Only such a verified run, and a
        person's reviewed verdict (``h.feedback``), teach the memory service: a run's own
        ``confirm`` (:meth:`recorded_outcome`) is its outcome only."""
        memory = runtime.run_memory
        text = graded(answer)
        if (
            memory is None
            or pushed is None
            or not text
            or not runtime.uses("grounding")
            or not sampled(runtime.run_id, GROUNDING_SAMPLE)
        ):
            return
        bundle_id, run_id, traced = pushed.bundle_id, runtime.run_id, runtime.trace_run

        async def work() -> None:
            score = await grounding_score(memory.ctx, text, bundle_id)
            if score is not None:
                key = f"{run_id}:grounding"
                await self.harness._score(run_id, "grounding", score, key=key, trace=traced)

        await self.harness.writes.submit("memory.verify", work, events=runtime.events)

    async def judged(self, runtime: Runtime, answer: Any, pushed: PromptContext | None) -> None:
        """Each of the agent's online judges (``h.wrap(judges=)``) on the share of runs it
        samples (``llm_judge(sample=)``, chosen by the run id), in the background — never on the
        request path — as ``judge(case, [it], services=self.evals)``, its score on the run's
        trace; the case's output is the answer as :func:`graded`. A judge that fails is a
        warning."""
        text = graded(answer)
        if not text or not runtime.uses("judges"):
            return
        chosen = [
            e for e in self.judges if sampled(f"{runtime.run_id}:judge:{name_of(e)}", sample_of(e))
        ]
        if not chosen:
            return
        memory = runtime.run_memory
        case = EvalCase(
            input=runtime.task,
            output=text,
            run_id=runtime.run_id,
            trace_id=trace_hex(runtime.trace_run),
            bundle_id=pushed.bundle_id if pushed is not None else None,
            context=runtime.pushed_context,
            memory=memory.ctx if memory is not None else None,
            trajectory=list(runtime.replay.journal.trajectory),
        )
        services, events = self.evals, runtime.events
        dims = {**telemetry.attribution(runtime), "purpose": "judge"}
        for evaluator in chosen:
            name = name_of(evaluator)

            async def work(evaluator: Evaluator = evaluator, name: str = name) -> None:
                with telemetry.attributed(dims):  # the judge's calls: whose run they judge
                    _, failed = await judge(case, [evaluator], services=services)
                if failed:
                    events.warning("judge_failed", f"judge {name}: {failed[name]}")

            await self.harness.writes.submit(f"judge.{name}", work, events=events)

    async def imported_code_mode_calls(self, runtime: Runtime) -> None:
        """The calls the run's Code Mode scripts made, read back from the gateway's log and
        recorded in the order they ran, each at the step of the script that made it
        (:func:`script_step`): a learned procedure takes its steps in that order, a tool the
        run called after the script after them."""
        memory, gateway = runtime.run_memory, self.harness.gateway
        if memory is None or gateway is None or not runtime.uses("records"):
            return
        run_id, since, task = runtime.run_id, runtime.started_at or datetime.now(UTC), runtime.task
        scripts = list(runtime.code_mode_scripts)

        async def work() -> None:
            logged = await gateway.code_mode_calls(run_id, since)
            for entry in sorted(logged, key=lambda e: (e.timestamp, e.id)):
                call = ToolCall(
                    tool=entry.name,
                    args=entry.arguments if isinstance(entry.arguments, dict) else {},
                    task=task,
                    step=script_step(scripts, entry.timestamp),
                )
                outcome = ToolOutcome(
                    tool=entry.name,
                    status=ToolStatus.OK if entry.error is None else ToolStatus.ERROR,
                    output=entry.result,
                    latency_ms=entry.latency_ms,
                    error_class="MCPToolError" if entry.error else None,
                )
                await memory.record_tool(call, outcome)

        await self.harness.writes.submit("memory.code_mode_calls", work, events=runtime.events)

    # ------------------------------------------------------------------ internals
    async def _opened(
        self,
        input: Any,
        *,
        user: str,
        thread: str | None,
        tenant: str | None,
        run_id: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - the run's limit, kept across attempts
        deadline: datetime | None = None,
        budget: Budget | None = None,
        without: Collection[str] = (),
        framework_options: Mapping[str, Any] | None = None,
        document_ids: Sequence[str] | None = None,
        parent: Runtime | None = None,
        mode: Mode = Mode.QUEUE,
        app: Frontend | None = None,
    ) -> RunRecord:
        """Record an in-process run as started; its record, which its first attempt starts
        from (``pipeline.attempt``) — with its framework options as given, where the stored
        record keeps their JSON. A turn of a conversation (``thread``, not a child run) takes
        the conversation's ``concurrency_key``, as a queued one does: its place in the
        conversation's line, which every process reads (``line``). (Surfaces pass their own
        ``run_id`` when the protocol names the run, and what its front end gave it, ``app``.)"""
        # the messages of a conversation sent here reach the run store in the order they were
        # sent, which places each after the one before: their turns' order (``line``)
        tenant = await self.harness._tenant(tenant or (parent.tenant if parent else None))
        accepting = (
            self.turns.accepting(conversation_key(tenant, user, thread))
            if thread and parent is None
            else contextlib.nullcontext()
        )
        async with accepting:
            start = await self._start(
                input,
                user=user,
                thread=thread,
                tenant=tenant,
                run_id=run_id,
                record_input=True,
                timeout=timeout,
                deadline=deadline,
                budget=budget,
                without=without,
                framework_options=framework_options,
                document_ids=document_ids,
                parent=parent,
                app=app,
            )
            conversation = conversation_key(start.tenant_id, user, thread) if thread else None
            if conversation is not None and parent is None:  # its turn: in the line (``line``)
                start = start.model_copy(update={"concurrency_key": queued_with(conversation)})
                start = await self._addressed(start, conversation, mode)
            await admitted(self.harness.runs.start(start), "start")
        record = RunRecord.from_start(start)
        if not framework_options:
            return record
        objects = {key: value for key, value in framework_options.items() if not _json(value)}
        if objects:
            self.run_objects[record.run_id] = objects
        given = {**record.metadata, FRAMEWORK_OPTIONS: dict(framework_options)}
        return record.model_copy(update={"metadata": given})

    async def _addressed(self, start: RunStart, conversation: str, mode: Mode) -> RunStart:
        """``start``, a message of ``conversation`` sent with ``mode``, naming in its metadata
        the working run it is for: the run it is given to (``STEER``, where that run's target
        takes one: its answer may be this run's, ``earlier``), or the run it interrupts
        (``INTERRUPT``) when that run holds the conversation's turn in another process, which
        stops it there (``Line.interrupted``); one working here is cancelled here
        (``pipeline._arrived``)."""
        live = self.turns.live(conversation)
        if mode is Mode.STEER and live is not None and live.steers:
            named = {STEERED_INTO: live.run_id}
        elif mode is Mode.INTERRUPT and live is None:
            h, asking = self.harness, RunRecord.from_start(start)
            named = {INTERRUPTS: await Line(h.runs, asking, self.turns.seen, h.followers).holder()}
        else:
            return start
        return start.model_copy(update={"metadata": {**start.metadata, **named}})

    async def _start(
        self,
        input: Any,
        *,
        user: str,
        thread: str | None,
        tenant: str | None,
        run_id: str | None = None,
        record_input: bool = False,
        timeout: float | None = None,  # noqa: ASYNC109 - the run's limit, kept across attempts
        deadline: datetime | None = None,
        budget: Budget | None = None,
        parent: Runtime | None = None,
        without: Collection[str] = (),
        framework_options: Mapping[str, Any] | None = None,
        priority: int = 0,
        concurrency_key: str | None = None,
        document_ids: Sequence[str] | None = None,
        app: Frontend | None = None,
    ) -> RunStart:
        """``record_input`` keeps an in-process run's input as JSON (it may be any object);
        a queued run's input already is. The run's time limit (else the agent's), deadline,
        its budget, the agent's version, what it is ``without``, its framework options that are
        JSON, the
        documents its context draws on (``document_ids``), what its front end gave it
        (``app``), and how a queued run waits its turn (``priority``, ``concurrency_key``) go
        with it when there are any. A run started
        inside another (``parent``: a sub-agent's, a nested ``run``/``stream``/``start``) is
        its child: its record names the parent and the agent group of the
        tree, and it takes the parent's tenant, thread, documents, deadline (the earlier of
        both) and what the parent is without, unless it names its own (``without`` adds to the
        parent's)."""
        if not user:
            raise ConfigurationError("a run is for somebody: pass user=")
        if isinstance(input, str) and not input.strip():
            raise ConfigurationError(BLANK)
        run_id = run_id or new_id("run_")
        turned_off = features(without)
        if parent is not None:
            tenant = tenant or parent.tenant
            thread = thread or parent.thread
            turned_off |= parent.without
            document_ids = parent.document_ids if document_ids is None else document_ids
            ends = [d for d in (deadline, parent.deadline) if d is not None]
            deadline = min(ends) if ends else None
        metadata = self._metadata(turned_off, framework_options, document_ids, budget)
        if app is not None:  # kept even when it gave nothing: the run has a front end
            metadata[FRONTEND] = app.kept()
        if parent is not None:
            metadata[AGENT_GROUP] = parent.identity.own_group
        given = {
            "timeout_seconds": self.timeout if timeout is None else timeout,
            "deadline": deadline,
            "agent_version": self.version,
            "parent_run_id": None if parent is None else parent.run_id,
            "priority": priority or None,
            "concurrency_key": concurrency_key,
        }
        return RunStart(
            run_id=run_id,
            tenant_id=await self.harness._tenant(tenant),
            agent_id=self.id,
            thread_id=thread or run_id,  # a run with no conversation is its own thread
            user_id=user,
            input=pipeline.jsonable(input) if record_input else input,
            metadata=metadata,
            **{name: value for name, value in given.items() if value is not None},
        )

    def _metadata(
        self,
        without: frozenset[Feature],
        framework_options: Mapping[str, Any] | None,
        document_ids: Sequence[str] | None = None,
        budget: Budget | None = None,
    ) -> dict[str, Any]:
        """What a run keeps of its own choices (``RunStart.metadata``; a schedule's, copied
        into each run it fires): the parts it is ``without``, its framework options — checked
        against the adapter, over the agent's — that are JSON, the documents its context
        draws on, and its own budget."""
        own = dict(framework_options or {})
        if own:
            self.adapter.check_options(merged(self.framework_options, own))
            host.refuse(self, merged(self.framework_options, own))
            deployed(self.adapter.name, self.framework_options, own)
        metadata: dict[str, Any] = {WITHOUT: sorted(without)} if without else {}
        kept = {key: value for key, value in own.items() if _json(value)}
        if kept:
            metadata[FRAMEWORK_OPTIONS] = kept
        if document_ids is not None:
            metadata[DOCUMENTS] = documents(document_ids)
        if budget is not None:
            metadata[BUDGET] = budget.kept()
        return metadata


class Throttled(HarnessError):
    """agent-runs refused a call with ``429`` (the tenant's rate limit) and its SDK already
    waited the ``Retry-After`` it asked for, as often as it retries: try again after
    ``retry_after`` seconds (``details["retry_after"]``). Not retried by the harness — one
    retry layer, the SDK's."""

    code = "RUNS_RATE_LIMITED"
    category = ErrorCategory.RATE_LIMIT
    retryable = True

    def __init__(self, message: str, *, retry_after: float | None) -> None:
        super().__init__(message, details={"retry_after": retry_after}, source="agent-runs")
        self.retry_after = retry_after


async def admitted[T](call: Awaitable[T], operation: str) -> T:
    """``call`` to the run store; a ``429`` it still answers after the SDK's retries is a
    :class:`Throttled`, counted (``trellis.runs.rate_limited``)."""
    try:
        return await call
    except RateLimitedError as exc:
        metrics.rate_limited(operation)
        after = f" after {exc.retry_after:g}s" if exc.retry_after is not None else " later"
        raise Throttled(
            f"agent-runs is rate limiting this tenant ({operation}): try again{after}",
            retry_after=exc.retry_after,
        ) from exc


#: The run's ``system`` feedback verdict for how it ended (a cancelled run says nothing
#: about the agent).
OUTCOME_VERDICTS: Final = {RunStatus.SUCCESS: "confirm", RunStatus.ERROR: "reject"}


def script_step(scripts: Sequence[tuple[datetime, int | None]], at: datetime) -> int | None:
    """The step of the Code Mode script a call logged ``at`` ran in: of ``scripts`` (when each
    started, its step; in the order they started; at least one), the last one started by
    then, else the first (the gateway's clock a little behind the harness's)."""
    started = [step for when, step in scripts if when <= at]
    return started[-1] if started else scripts[0][1]


def graded(answer: Any) -> str:
    """An answer as the grounding check and the online judges grade it: its text, or — a
    structured answer (a pydantic model, a dict, a list) — its JSON; empty for no answer."""
    if answer is None or isinstance(answer, str):
        return answer or ""
    return json.dumps(pipeline.jsonable(answer), default=str)


def gated_tools(target: Any) -> set[str]:
    """The tools a target's own approval gate holds: LangChain's
    ``HumanInTheLoopMiddleware`` (Deep Agents' ``interrupt_on``) in a compiled graph, an
    OpenAI Agents tool with ``needs_approval``."""
    gated: set[str] = set()
    for node in (getattr(target, "nodes", None) or {}).values():
        owner = getattr(getattr(getattr(node, "bound", None), "func", None), "__self__", None)
        gates = getattr(owner, "interrupt_on", None)
        if type(owner).__name__ == "HumanInTheLoopMiddleware" and isinstance(gates, dict):
            gated |= {name for name, config in gates.items() if config}
    for tool in getattr(target, "tools", None) or []:
        if getattr(tool, "needs_approval", False) and isinstance(getattr(tool, "name", None), str):
            gated.add(tool.name)
    return gated


def _kept_as_json(framework_options: Mapping[str, Any] | None) -> None:
    """A queued or scheduled run keeps its framework options with it: each is JSON."""
    objects = [key for key, value in (framework_options or {}).items() if not _json(value)]
    if objects:
        raise ConfigurationError(
            f"a queued run keeps its framework_options as JSON, and "
            f"{', '.join(map(repr, objects))} is not: give it on h.wrap(framework_options=), "
            "which every worker's agent has"
        )


def _json(value: Any) -> bool:
    """Whether ``value`` is JSON (what a run's record keeps of it)."""
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _pull(agent: Agent) -> frozenset[str]:
    """The memory service's own tools are recorded by the service, not again by the harness."""
    listed = agent.harness.memory.listed if agent.harness.memory is not None else None
    return frozenset(t.name for t in listed or ())


class RunHandle:
    """A queued run: its ``id``, where it is (:meth:`status`), and a way to wait for it
    (:meth:`result`). Cancel it with ``agent.cancel(handle.id)``."""

    def __init__(self, agent: Agent, run_id: str, *, tenant: str) -> None:
        self._agent = agent
        self.id = run_id
        self._tenant = tenant

    async def status(self) -> RunRecord:
        record = await self._agent.harness.runs.get(self.id, tenant=self._tenant)
        if record is None:
            raise ConfigurationError(f"no run {self.id}")
        return record

    async def result(self, *, wait: float | None = None) -> Result:
        """Wait until the run pauses or ends (a worker must be running it), at most ``wait``
        seconds (``None``: as long as it takes; past it, ``TimeoutError``). A poll the run
        store refuses for the tenant's request budget (429) waits what it says, then polls
        again."""
        async with asyncio.timeout(wait):
            while True:
                try:
                    record = await self.status()
                except RateLimitedError as exc:
                    await asyncio.sleep(exc.retry_after or POLL_SECONDS * 4)
                    continue
                if record.status is RunStatus.PAUSED or record.final:
                    return self._agent.hooks.answer(Result.of(record))
                await asyncio.sleep(POLL_SECONDS)


__all__ = ["Agent", "RunHandle", "Throttled"]


async def _sandbox_of(runs: RunStore, record: RunRecord) -> dict[str, Any] | None:
    """The sandbox a run's journal names; ``None`` when its journal cannot be read (the
    sandbox reaper deletes what nothing ended)."""
    try:
        journal = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
    except HarnessError as exc:
        log.warning("run %s: its sandbox is left to the reaper: %s", record.run_id, exc)
        return None
    return journal.sandbox


def _own_user(record: RunRecord, who: str, does: str) -> str:
    """The run's user, who alone ``does`` what is asked of the run (its checkpoints hold its
    conversation) — a schedule's fire's, whom it runs on behalf of (``identity.run_user``);
    anyone else (``who``) is refused."""
    user = run_user(record)
    if user is None or principal(who) != principal(user):
        raise ConfigurationError(
            f"run {record.run_id} is {user}'s: only its user {does}, not {who}"
        )
    return user
