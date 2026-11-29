"""What a run is told of where its message stands among its user's chats: whether it is its
conversation's first, what the user's previous conversation ended with, and — where memory does
not say it — when each earlier turn was asked and the steps it took.

"What was my previous question?" asked as a new conversation's first message, "what was my
previous question in this thread?" asked as one's first, "when did I ask that?" and "what steps
did you follow?" are answered from facts every run is told, on every adapter, memory on or off,
never from a guess about the question's words (``Agent.chats_noted``, under :data:`HEADING`):

* **the first message** of a conversation (no earlier turn of it in the run store:
  ``conversation.ended``) is said to be the first (:data:`FIRST`), with the last message the
  user said in their previous conversation and when (:data:`PREVIOUS`) — read from memory's
  messages by time (``memory_search``, the newest of the user's). Only the asking user's own
  conversations, in their tenant: another user's are never read. With memory off each
  conversation sees only itself: the run is told the user's other conversations cannot be read
  (:data:`UNREADABLE`), so it says so rather than make one up.
* **a later message** with memory off is told its conversation's earlier turns
  (:data:`TURNS`) that its replay holds (``conversation.ended``: within the conversation's
  budget), the newest back as long as they fit the context's part memory's context has with
  memory on (:func:`facts_budget`; its *latest* turns where older ones are past either): when
  each was asked and its tool calls — as the run's journal had them where it ran in this
  process (``Agent.results``), else from its event log (agent-runs), read once a run. With
  memory on, memory's context carries the conversation and the steps behind its answers
  itself.

The facts are data (:func:`facts`, :class:`Facts`); :func:`said` renders them as the run's
context says them today. Times are said to the minute in the user's zone
(``snapshots.said_at``), as schedules say them.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import RunEventType
from trellis.harness import conversation, frontend, snapshots
from trellis.harness.history import notification_in
from trellis.harness.runlog import event_log

if TYPE_CHECKING:
    from trellis.harness.runtime import Runtime

HEADING: Final = "## This conversation"
FIRST: Final = "This is the first message of this conversation: the user said nothing in it before."
PREVIOUS: Final = (
    "The user's previous conversation (another one, not this) ended with their message "
    "({at}): {said}. When you refer to it, say when it was said."
)
NONE_BEFORE: Final = "The user has no earlier conversation here."
UNREADABLE: Final = (
    "The user's other conversations cannot be read here: if asked about one, say so plainly; "
    "never make one up."
)
TURNS: Final = "Its {which} turns, oldest first: when each was asked, and the steps you took."
NO_CALLS: Final = "no tool calls"
UNRECORDED: Final = "steps not recorded here"
#: The most characters of a message, and of one call, said here.
QUOTE_CHARS: Final = 300
CALL_CHARS: Final = 200
#: The most steps of one turn said here: 12 calls of at most :data:`CALL_CHARS` (200) each,
#: about 2,400 characters, is about 600 tokens (4 characters a token) a turn at most. A turn
#: with more says its first ones in order, then how many more (:data:`MORE_STEPS`).
MAX_STEPS: Final = 12
MORE_STEPS: Final = "and {more} more"
#: How many of the user's newest messages are read for the one their previous conversation
#: ended with (this conversation's own may be among them).
PREVIOUS_READ: Final = 3
#: The memory tool that reads messages by when they were said, and what this module asks it
#: (by time, the query names nothing to rank by: it says whose read it is).
SEARCH: Final = "memory_search"
LAST_SAID: Final = "the user's last message in their previous conversation"


@dataclass(frozen=True, slots=True)
class Previous:
    """The last message the user said in their previous conversation, and when."""

    said: str
    at: datetime | None
    day: str | None = None


@dataclass(frozen=True, slots=True)
class EarlierTurn:
    """An earlier turn of the conversation: its question, when it was asked, and its tool
    calls with how each ended (``None``: not recorded here)."""

    asked: str
    at: datetime
    steps: tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class Facts:
    """What a run is told of where its message stands among its user's chats, as data: whether
    it is its conversation's first message; on the first, whether the user's other
    conversations can be read here and the last message of the previous one (``None``: there
    is none); on a later one with memory off, its earlier turns — those the replay holds
    and fit :func:`facts_budget` (``latest``: older ones are past either, not among them)."""

    first: bool
    readable: bool = True
    previous: Previous | None = None
    turns: tuple[EarlierTurn, ...] = ()
    latest: bool = False


#: What :func:`early` reads: whether the user's other conversations can be read, and the
#: previous one's last message.
Read = tuple[bool, Previous | None]


def early(runtime: Runtime) -> asyncio.Task[Read] | None:
    """What the user's previous conversation ended with (:func:`_previous_read`), begun now so
    it is read while memory builds the run's context: for a run in a conversation with memory
    on that may be its first message (no turn of it ran in this process); ``None`` otherwise.
    Whether it is the first is known only after the context (:func:`facts`): a later message
    in a new process reads it for nothing."""
    thread = runtime.thread
    if runtime.parent is not None or thread is None or thread == runtime.run_id:
        return None
    if runtime.run_memory is None or set(_kept(runtime)) - {runtime.run_id}:
        return None
    return asyncio.ensure_future(_previous_read(runtime))


async def facts(runtime: Runtime, early: asyncio.Task[Read] | None = None) -> Facts | None:
    """The :class:`Facts` of ``runtime``: on its conversation's first message, that it is the
    first and what the previous one ended with (``early``: as :func:`early` began it); on a
    later one with memory off, the earlier turns' times and steps; ``None`` for a run outside a
    conversation, a child run, and a later message with memory on (memory's context says it)."""
    thread = runtime.thread
    if runtime.parent is not None or thread is None or thread == runtime.run_id:
        return None
    memory = runtime.run_memory is not None
    if memory and set(_kept(runtime)) - {runtime.run_id}:
        return None  # a turn of it ran here: not its first, and memory says the rest
    # (a store that cannot list them raises here: ``early``, a short read that never raises,
    # then ends on its own)
    ended = await conversation.ended(runtime)
    if turns := ended.turns:
        if early is not None:
            early.cancel()  # not its first: what the last chat ended with is not said
        if memory:
            return None
        budget, zone = facts_budget(runtime), snapshots.zone(runtime)
        earlier: list[EarlierTurn] = []
        used = 0
        for t in reversed(turns):  # the newest back, while they fit: a list with no gap
            turn = EarlierTurn(_question(t.input), t.created_at, await steps_of(runtime, t.run_id))
            cost = tokens(_line(len(turns), turn, zone))
            if earlier and used + cost > budget:
                break
            earlier.append(turn)
            used += cost
        older = ended.older or len(earlier) < len(turns)
        return Facts(first=False, turns=tuple(earlier[::-1]), latest=older)
    readable, previous = await early if early is not None else await _previous_read(runtime)
    return Facts(first=True, readable=readable, previous=previous)


def _steps_said(steps: tuple[str, ...]) -> str:
    """A turn's steps as said: at most :data:`MAX_STEPS` in order, then how many more — the
    one place they are joined, whatever they were read from; :data:`NO_CALLS` for none."""
    shown = list(steps[:MAX_STEPS])
    if len(steps) > MAX_STEPS:
        shown.append(MORE_STEPS.format(more=len(steps) - MAX_STEPS))
    return "; ".join(shown) or NO_CALLS


def facts_budget(runtime: Runtime) -> int:
    """The tokens a later message's earlier turns may take with memory off: the pushed
    context's part memory's context takes with memory on (the front end's is
    :data:`~trellis.harness.frontend.SHARE`), which ``Agent.conversation_budget`` keeps out of
    the replay's."""
    whole = runtime.agent.context_budget
    return whole - int(whole * frontend.SHARE)


def _line(n: int, turn: EarlierTurn, zone: str | None) -> str:
    """Earlier turn number ``n`` as said."""
    done = UNRECORDED if turn.steps is None else _steps_said(turn.steps)
    asked = json.dumps(turn.asked, ensure_ascii=False)
    return f"{n}. {snapshots.said_at(turn.at, zone)} {asked}: {done}"


def tokens(text: str) -> int:
    """``text``'s tokens as LangChain's estimate counts them (4 characters a token)."""
    return -(-len(text) // 4)


def said(found: Facts, zone: str | None) -> str:
    """``found`` as the run's context says it, under :data:`HEADING`, times in ``zone``."""
    if not found.first:
        lines = [TURNS.format(which="latest" if found.latest else "earlier")]
        lines += [_line(n, turn, zone) for n, turn in enumerate(found.turns, 1)]
        return "\n".join((HEADING, *lines))
    if not found.readable:
        last = UNREADABLE
    elif found.previous is None:
        last = NONE_BEFORE
    else:
        p = found.previous
        when = snapshots.said_at(p.at, zone) if p.at else p.day
        last = PREVIOUS.format(at=when, said=json.dumps(p.said, ensure_ascii=False))
    return "\n".join((HEADING, FIRST, last))


async def noted(runtime: Runtime, early: asyncio.Task[Read] | None = None) -> str | None:
    """What :data:`HEADING` says for ``runtime`` (:func:`facts`, :func:`said`)."""
    found = await facts(runtime, early)
    return None if found is None else said(found, snapshots.zone(runtime))


def _kept(runtime: Runtime) -> dict[str, Any]:
    """The conversation's turns this process ran (``Agent.results``), by run."""
    return runtime.agent.results.turns(runtime.conversation)


# --------------------------------------------------------------------------- the previous chat
async def _previous_read(runtime: Runtime) -> Read:
    """Whether the user's other conversations can be read here, and the previous one's last
    message: with memory off, never (each conversation sees only itself); with memory, unless
    it cannot say now."""
    if runtime.run_memory is None:
        return False, None
    try:
        return True, await previous(runtime)
    except Exception:  # memory cannot say now: nothing is claimed
        return False, None


async def previous(runtime: Runtime) -> Previous | None:
    """The newest of the user's messages in a conversation other than this one (``memory_search``
    by time, the user's own conversations only), with when it was said (the message's own time;
    its day where the message cannot be read); ``None`` when there is none."""
    memory = runtime.run_memory
    assert memory is not None
    items = await memory.call_agent_tool(
        SEARCH,
        {
            "query": LAST_SAID,
            "kinds": ["message"],
            "order": "newest",
            "said_by": "user",
            "k": PREVIOUS_READ,
        },
    )
    found = items if isinstance(items, list) else []
    item = next(
        (
            i
            for i in found
            # not this conversation's: by the service's mark where it gives one, else by the
            # thread it names
            if isinstance(i, Mapping)
            and (i["here"] is False if "here" in i else i.get("thread_id") != runtime.conversation)
        ),
        None,
    )
    if item is None:
        return None
    said = str(item.get("text") or "").partition(": ")[2]
    at = _parsed(item.get("said_at"))
    if at is None:  # a service whose search gives the day alone: the message gives the time
        try:
            at = (await memory.past_result(str(item["id"]))).occurred_at
        except Exception:  # the message cannot be read now: its day is still known
            at = None
    return Previous(_clipped(said, QUOTE_CHARS), at, item.get("observed_on"))


# --------------------------------------------------------------------------- earlier turns
def ran(runtime: Runtime) -> None:
    """Run ``runtime``'s tool calls so far, each with how it ended (its journal's trajectory,
    across its attempts), kept in this process for its conversation's later turns."""
    runtime.agent.results.steps[runtime.run_id] = tuple(
        _call(call.tool, call.args, outcome.status.value)
        for call, outcome in runtime.replay.journal.trajectory
    )


async def steps_of(runtime: Runtime, run_id: str) -> tuple[str, ...] | None:
    """The tool calls run ``run_id`` of this conversation made, each with how it ended: as
    this process kept them (:func:`ran`), else from its event log (agent-runs), read once;
    ``None`` where neither is there, or the log cannot be read now."""
    kept = runtime.agent.results.steps
    found = kept.get(run_id)
    log = event_log(runtime.agent.harness.runs)
    if found is None and log is not None:
        try:
            found = kept[run_id] = await _calls_logged(log, run_id, runtime.tenant)
        except Exception:  # the log cannot be read now: nothing is claimed
            return None
    return found


async def _calls_logged(log: Any, run_id: str, tenant: str) -> tuple[str, ...]:
    """A run's tool calls as its event log keeps them: each call's tool, arguments and how its
    result ended, in the order the calls started."""
    calls: dict[str, dict[str, Any]] = {}
    async for entry in log.stream_events(run_id, after=0, tenant=tenant):
        event = entry.event
        data = event.data
        if event.type is RunEventType.TOOL_CALL_START:
            calls[event.tool_call_id] = {"tool": data.get("tool"), "args": {}}
        elif event.tool_call_id in calls and event.type is RunEventType.TOOL_CALL_ARGS:
            calls[event.tool_call_id]["args"] = data.get("args") or {}
        elif event.tool_call_id in calls and event.type is RunEventType.TOOL_CALL_RESULT:
            calls[event.tool_call_id]["status"] = data.get("status")
    return tuple(_call(str(c["tool"]), c["args"], c.get("status")) for c in calls.values())


def _call(name: str, args: Mapping[str, Any], status: Any) -> str:
    """One call as said: ``tool(name="value", ...)`` and how it ended, when known."""
    given = ", ".join(
        f"{k}={json.dumps(v, ensure_ascii=False, default=str)}" for k, v in args.items()
    )
    said = _clipped(f"{name}({given})", CALL_CHARS)
    return f"{said} {status}" if status else said


def _question(input: Any) -> str:
    """A run's question as the user sent it (a notification's own text)."""
    told = notification_in(input)
    text = told.content if told is not None else conversation.text_of(input)
    return _clipped(text, QUOTE_CHARS)


def _parsed(value: Any) -> datetime | None:
    """The RFC 3339 time a search item gives (``said_at``), else ``None``."""
    return datetime.fromisoformat(value) if isinstance(value, str) else None


def _clipped(text: str, most: int) -> str:
    return text if len(text) <= most else f"{text[: most - 1]}…"


__all__ = [
    "FIRST",
    "HEADING",
    "LAST_SAID",
    "MAX_STEPS",
    "MORE_STEPS",
    "NONE_BEFORE",
    "PREVIOUS",
    "TURNS",
    "UNREADABLE",
    "EarlierTurn",
    "Facts",
    "Previous",
    "early",
    "facts",
    "facts_budget",
    "noted",
    "previous",
    "ran",
    "said",
    "steps_of",
    "tokens",
]
