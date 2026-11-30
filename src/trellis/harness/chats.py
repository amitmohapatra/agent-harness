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
  process (``Agent.results``), else from its event log (agent-runs), read once a run: each the
  call made and how it ended, never its result, as the list's first line says. With
  memory on, memory's context carries the conversation and the steps behind its answers
  itself.

The facts are data (:func:`facts`, :class:`Facts`); :func:`said` renders them as the run's
context says them today. Times are said to the minute in the user's zone
(``snapshots.said_at``), as schedules say them.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import InterruptDecision, RunEventType, RunStatus, ToolStatus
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
#: The list's first line: what it holds of each step, and what it does not. A step is the call
#: made and how it ended, never its result; a model not told so read a call's arguments as what
#: it returned, and took back an earlier answer that rightly named a value the result held.
TURNS: Final = (
    "Its {which} turns, oldest first: when each was asked, and the steps you took, each a call "
    "with the arguments you gave it and how it ended; what a call returned is not repeated here."
)
NO_CALLS: Final = "no tool calls"
UNRECORDED: Final = "steps not recorded here"
#: The most characters of a message, and of one call, said here.
QUOTE_CHARS: Final = 300
CALL_CHARS: Final = 200
#: A shortened turn's steps (:func:`_within`): how many of the rest are not said.
LEFT_OUT: Final = "{left} steps left out here for space"
#: What a step a person decided says (the run store's answered approvals: ``resolutions``).
APPROVED: Final = "a person approved it"
EDITED: Final = "a person approved it with changes"
REJECTED: Final = "a person rejected it"
DECIDED: Final = {
    InterruptDecision.APPROVE: APPROVED,
    InterruptDecision.EDIT: EDITED,
    InterruptDecision.REJECT: REJECTED,
}
#: Said once under the list's first line when a step in it carries a person's decision: a
#: person is asked before the step runs, outside the tool, so its result never shows it.
DECISIONS: Final = (
    "Where a step says a person approved or rejected it, that is the system's record of what "
    "the person was asked and answered: a person is asked before the step runs, outside the "
    "tool, so the tool's result never shows it."
)
#: A step with no result recorded: the turn ended while it was under way.
NOT_COMPLETED: Final = "did not complete"
#: How a turn that did not answer ended, said after its steps.
ENDINGS: Final = {
    RunStatus.CANCELLED: "it was cancelled before it answered",
    RunStatus.ERROR: "it failed before it answered",
    RunStatus.TIMEOUT: "it ran out of time before it answered",
}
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
    """An earlier turn of the conversation: its question, when it was asked, its tool calls
    with how each ended (``None``: not recorded here), how the turn ended, and how many of its
    steps are said (``None``: all of them; fewer where the list is past its budget:
    :func:`_within`)."""

    asked: str
    at: datetime
    steps: tuple[str, ...] | None
    ended: RunStatus = RunStatus.SUCCESS
    shown: int | None = None
    #: a person decided one of its steps (:class:`Steps`)
    decided: bool = False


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
        said = _within(await _read(runtime, turns, budget, zone), budget, zone)
        return Facts(first=False, turns=said, latest=ended.older or len(said) < len(turns))
    readable, previous = await early if early is not None else await _previous_read(runtime)
    return Facts(first=True, readable=readable, previous=previous)


async def _read(
    runtime: Runtime, turns: Sequence[conversation.Turn], budget: int, zone: str | None
) -> list[EarlierTurn]:
    """``turns``' questions, times, endings and steps (:func:`steps_of`), oldest first: from
    the newest back while they fit ``budget`` with no step said — an older one would not be
    said, whatever its steps were shortened to."""
    found: list[EarlierTurn] = []
    used = _head(decided=False)
    for t in reversed(turns):
        turn = EarlierTurn(_question(t.input), t.created_at, (), t.status)
        used += _cost(len(turns), turn, zone)
        if found and used > budget:
            break
        steps = await steps_of(runtime, t.run_id)
        decided = steps is not None and steps.decided
        found.append(dataclasses.replace(turn, steps=steps, decided=decided))
    return found[::-1]


def _within(turns: list[EarlierTurn], budget: int, zone: str | None) -> tuple[EarlierTurn, ...]:
    """``turns`` (oldest first) as said within ``budget`` — by size, never a count of steps:
    each turn's steps whole while they fit; past it, the oldest turns' steps shortened first
    (:func:`_shortened`), then, still past it, the oldest turns left out (the newest always
    said: a list with no gap)."""

    def cost(turn: EarlierTurn) -> int:
        return _cost(len(turns), turn, zone)

    costs = [cost(t) for t in turns]
    over = _head(any(t.decided for t in turns)) + sum(costs) - budget
    for n, turn in enumerate(turns):  # the oldest first
        if over <= 0:
            break
        turns[n] = _shortened(turn, costs[n] - over, cost)
        now = cost(turns[n])
        over -= costs[n] - now
        costs[n] = now
    first = 0
    while over > 0 and first < len(turns) - 1:
        over -= costs[first]
        first += 1
    return tuple(turns[first:])


def _shortened(turn: EarlierTurn, most: int, cost: Callable[[EarlierTurn], int]) -> EarlierTurn:
    """``turn`` saying as many of its first steps as keep it within ``most`` tokens, and how
    many it leaves out (:data:`LEFT_OUT`) — none of them where even that is past ``most``."""
    if not turn.steps:
        return turn
    fit = bisect.bisect_right(
        range(len(turn.steps)), most, key=lambda k: cost(dataclasses.replace(turn, shown=k))
    )
    return dataclasses.replace(turn, shown=max(fit - 1, 0))


def _steps_said(steps: tuple[str, ...], shown: int | None) -> str:
    """A turn's steps as said, in order — the one place they are joined, whatever they were
    read from: all of them, or the first ``shown`` and how many more are left out;
    :data:`NO_CALLS` for none."""
    if shown is None:
        return "; ".join(steps) or NO_CALLS
    return "; ".join([*steps[:shown], LEFT_OUT.format(left=len(steps) - shown)])


def _head(decided: bool) -> int:
    """The tokens the list's heading and first lines take, the line breaks counted: with
    :data:`DECISIONS` where a step of it carries a person's decision (``decided``)."""
    said = tokens(DECISIONS) + 1 if decided else 0
    return tokens(HEADING) + tokens(TURNS.format(which="earlier")) + 2 + said


def _cost(n: int, turn: EarlierTurn, zone: str | None) -> int:
    """The tokens turn number ``n`` takes in the list, its line break counted (at most what
    the joined list adds for it: ``tokens`` rounds each part up)."""
    return tokens(_line(n, turn, zone)) + 1


def facts_budget(runtime: Runtime) -> int:
    """The tokens a later message's earlier turns may take with memory off: the pushed
    context's part memory's context takes with memory on (the front end's is
    :data:`~trellis.harness.frontend.SHARE`), which ``Agent.conversation_budget`` keeps out of
    the replay's."""
    whole = runtime.agent.context_budget
    return whole - int(whole * frontend.SHARE)


def _line(n: int, turn: EarlierTurn, zone: str | None) -> str:
    """Earlier turn number ``n`` as said."""
    done = UNRECORDED if turn.steps is None else _steps_said(turn.steps, turn.shown)
    asked = json.dumps(turn.asked, ensure_ascii=False)
    line = f"{n}. {snapshots.said_at(turn.at, zone)} {asked}: {done}"
    ending = ENDINGS.get(turn.ended)
    return line if ending is None else f"{line} — {ending}"


def tokens(text: str) -> int:
    """``text``'s tokens as LangChain's estimate counts them (4 characters a token)."""
    return -(-len(text) // 4)


def said(found: Facts, zone: str | None) -> str:
    """``found`` as the run's context says it, under :data:`HEADING`, times in ``zone``."""
    if not found.first:
        lines = [TURNS.format(which="latest" if found.latest else "earlier")]
        lines += [DECISIONS] if any(turn.decided for turn in found.turns) else []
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
class Steps(tuple[str, ...]):
    """A run's tool calls as said (:func:`steps_of`), and whether a person decided one of
    them (``decided``: the list then says :data:`DECISIONS`)."""

    decided: bool

    def __new__(cls, said: Sequence[str], *, decided: bool = False) -> Steps:
        made = super().__new__(cls, said)
        made.decided = decided
        return made


def _as_said(steps: Sequence[_Step]) -> Steps:
    """``steps`` as said, and whether a person decided one of them."""
    return Steps(tuple(map(_said, steps)), decided=any(s.decided is not None for s in steps))


@dataclass(frozen=True, slots=True)
class _Step:
    """One tool call of a run: its tool, its arguments, how it ended (``None``: no result was
    recorded, the run ended while it was under way) and what a person decided of it."""

    tool: str
    args: Mapping[str, Any]
    status: Any
    decided: str | None = None


async def ran(runtime: Runtime) -> None:
    """Run ``runtime``'s tool calls so far, each with how it ended (its journal's trajectory,
    across its attempts), the calls its end cut short (``Runtime.cut``) and what a person
    decided of those they were asked about, kept in this process for its conversation's later
    turns."""
    journal = runtime.replay.journal
    steps = [_Step(call.tool, call.args, out.status.value) for call, out in journal.trajectory]
    steps += [_Step(tool, args, None) for tool, args in runtime.cut]
    if runtime.attempt > 1:  # a later attempt (a person may have answered): as the store keeps
        runs = runtime.agent.harness.runs
        with contextlib.suppress(Exception):  # the store cannot say now: nothing is claimed
            steps = _decided(steps, await _decisions(runs, runtime.run_id, runtime.tenant))
    runtime.agent.results.steps[runtime.run_id] = _as_said(steps)


async def steps_of(runtime: Runtime, run_id: str) -> Steps | None:
    """The tool calls run ``run_id`` of this conversation made, each with how it ended and what
    a person decided of it: as this process kept them (:func:`ran`), else from its event log
    and its answered approvals (agent-runs), read once; ``None`` where neither is there, or the
    log cannot be read now."""
    kept = runtime.agent.results.steps
    found = kept.get(run_id)
    log = event_log(runtime.agent.harness.runs)
    if found is None and log is not None:
        try:
            found = kept[run_id] = await _calls_logged(log, run_id, runtime.tenant)
        except Exception:  # the log cannot be read now: nothing is claimed
            return None
    return found


async def _calls_logged(log: Any, run_id: str, tenant: str) -> Steps:
    """A run's tool calls as its event log keeps them: each call's tool, arguments and how its
    result ended (a call the run's end cut short: not completed), in the order the calls
    started, with what a person decided of them."""
    calls: dict[str, dict[str, Any]] = {}
    async for entry in log.stream_events(run_id, after=0, tenant=tenant):
        event = entry.event
        data = event.data
        if event.type is RunEventType.TOOL_CALL_START:
            calls[event.tool_call_id] = {"tool": data.get("tool"), "args": {}}
        elif event.tool_call_id in calls and event.type is RunEventType.TOOL_CALL_ARGS:
            calls[event.tool_call_id]["args"] = data.get("args") or {}
        elif event.tool_call_id in calls and event.type is RunEventType.TOOL_CALL_RESULT:
            calls[event.tool_call_id]["status"] = _ended_as(data, calls[event.tool_call_id])
    steps = [_Step(str(c["tool"]), c["args"], c.get("status")) for c in calls.values()]
    return _as_said(_decided(steps, await _decisions(log, run_id, tenant)))


def _ended_as(result: Mapping[str, Any], call: Mapping[str, Any]) -> Any:
    """How a call ended, as its result event says: ``None`` for one the run's end cut short
    (its result is the harness's note of that, no result of its own: ``bridge.CUT``)."""
    from trellis.harness.tools.bridge import CUT  # noqa: PLC0415 - it imports the runtime

    status = result.get("status")
    cut = CUT.get(str(status))
    return (
        None
        if cut is not None and result.get("output") == cut.format(tool=call["tool"])
        else status
    )


async def _decisions(runs: Any, run_id: str, tenant: str) -> list[tuple[str, Any, Any]]:
    """What a person decided of the run's calls they were asked to approve, in the order they
    answered: each call's tool, arguments and decision, as the run store keeps every answered
    interrupt (``resolutions``)."""
    found: list[tuple[str, Any, Any]] = []
    cursor: str | None = None
    while True:
        page = await runs.resolutions(
            run_id, cursor=cursor, limit=conversation.RESOLUTIONS_PAGE, tenant=tenant
        )
        for entry in page.items:
            call = entry.interrupt.tool_call
            decision, edited = entry.resolution.decision, entry.resolution.payload
            if call is not None and decision in DECIDED:
                # approved with changes: the call made is the edited one
                edits = decision is InterruptDecision.EDIT and isinstance(edited, dict)
                args = edited if edits else call.args
                found.append((call.tool, args, decision))
        if (cursor := page.next_cursor) is None:
            return found


def _decided(steps: list[_Step], decisions: Sequence[tuple[str, Any, Any]]) -> list[_Step]:
    """``steps`` with what a person decided of each they were asked about (``decisions``, in
    the order answered): the decided call is the first step with its tool and arguments after
    the one decided before it. A rejected call never ran, and has no step where the journal
    keeps the run's calls: it is said right after the call decided before it — at the end
    when none was."""
    found = list(steps)
    at = 0
    for tool, args, decision in decisions:
        said = DECIDED[decision]
        n = next(
            (i for i in range(at, len(found)) if found[i].tool == tool and found[i].args == args),
            None,
        )
        if n is not None:
            found[n] = dataclasses.replace(found[n], decided=said)
        elif decision is InterruptDecision.REJECT:
            n = at if at else len(found)
            found.insert(n, _Step(tool, args, ToolStatus.REJECTED.value, said))
        else:  # approved with changes: the call made is not the one asked about
            continue
        at = n + 1
    return found


def _said(step: _Step) -> str:
    """One call as said: ``tool(name="value", ...)``, how it ended, and what a person decided
    of it."""
    given = ", ".join(
        f"{k}={json.dumps(v, ensure_ascii=False, default=str)}" for k, v in step.args.items()
    )
    ended = NOT_COMPLETED if step.status is None else step.status
    said = f"{_clipped(f'{step.tool}({given})', CALL_CHARS)} {ended}"
    return said if step.decided is None else f"{said} ({step.decided})"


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
    "APPROVED",
    "DECISIONS",
    "EDITED",
    "ENDINGS",
    "FIRST",
    "HEADING",
    "LAST_SAID",
    "LEFT_OUT",
    "NONE_BEFORE",
    "NOT_COMPLETED",
    "PREVIOUS",
    "REJECTED",
    "TURNS",
    "UNREADABLE",
    "EarlierTurn",
    "Facts",
    "Previous",
    "Steps",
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
