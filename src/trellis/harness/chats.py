"""What a run is told of where its message stands among its user's chats: whether it is its
conversation's first, what the user's previous conversation ended with, and — where memory does
not say it — when each earlier turn was asked and the steps it took.

"What was my previous question?" asked as a new conversation's first message, "what was my
previous question in this thread?" asked as one's first, "when did I ask that?" and "what steps
did you follow?" are answered from facts every run is told, on every adapter, memory on or off,
never from a guess about the question's words (``Agent.chats_said``, under :data:`HEADING`):

* **the first message** of a conversation (no earlier turn of it in the run store:
  ``conversation.ended``) is said to be the first (:data:`FIRST`), with the last message the
  user said in their previous conversation and when (:data:`PREVIOUS`) — read from memory's
  messages by time (``memory_search``, the newest of the user's). Only the asking user's own
  conversations, in their tenant: another user's are never read. With memory off each
  conversation sees only itself: the run is told the user's other conversations cannot be read
  (:data:`UNREADABLE`), so it says so rather than make one up — or, offered ``list_runs``, that
  they are read only through it (:data:`UNREADABLE_LISTED`).
* **a later message** with memory off is told its conversation's earlier turns
  (:data:`TURNS`) that its replay holds (``conversation.ended``: within the conversation's
  budget), the newest back as long as they fit the context's part memory's context has with
  memory on (:func:`facts_budget`; its *latest* turns where older ones are past either): when
  each was asked and its tool calls — as the run's journal had them where it ran in this
  process (``Agent.results``), else from its event log (agent-runs), read once a run: each the
  call made, how it ended and the start of what it returned (:data:`RESULT_CHARS`: a failed
  call's error; none for a call that ended otherwise; where one is cut short, the run's
  address that holds it whole, :data:`WHOLE`), as the list's first line says — the result
  left out of a turn
  the run is sent whole already (:func:`_held`: its framework keeps the conversation, or the
  replay holds that turn's tool results). With memory on, memory's context carries the
  conversation and the steps behind its answers itself.

The facts are data (:func:`facts`, :class:`Facts`); :func:`said` renders them as the run's
context says them today. Times are said to the second in the user's zone
(``snapshots.said_at``), as the harness's other tools say them.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import dataclasses
import functools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import InterruptDecision, RunEventType, RunStatus, ToolStatus
from trellis.harness import conversation, frontend, snapshots
from trellis.harness.history import Speaker, notification_in
from trellis.harness.runlog import event_log
from trellis.harness.tools import past_runs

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
#: The tool that reads the user's runs in any of their chats (``own_runs.LIST_RUNS``).
RUNS_TOOL: Final = "list_runs"
#: Said instead of :data:`UNREADABLE` to a run offered :data:`RUNS_TOOL`, which reads them.
UNREADABLE_LISTED: Final = (
    "The user's other conversations are not in your context: they can be read only through "
    "list_runs. If asked about one, read it there, or say plainly you cannot see it; never make "
    "one up."
)
#: The list's first line: what it holds of each step. A model told only the call and how it
#: ended read a call's arguments as what it returned, and disowned right details of its earlier
#: answers ("the tool didn't return a time": it had) — it could not see the results.
TURNS: Final = (
    "Its {which} turns, oldest first: when each was asked, and the steps you took, each a call "
    "with the arguments you gave it, how it ended and the start of what it returned; a result "
    "cut short says so."
)
#: Said after :data:`TURNS` when some of the turns listed are in the run's history whole (a
#: session or a checkpointer its framework keeps, the turns replayed with their results): those
#: say no step the history holds, but the steps a person decided (:data:`DECISIONS`).
HELD_TOO: Final = "A turn your history above holds says only the steps a person decided."
#: The list's first line when every turn listed is in the run's history whole: their steps are
#: there, and only when each was asked is said here (the history has no times).
TIMES: Final = (
    "Its {which} turns, oldest first, each with when it was asked; your history above holds "
    "their steps."
)
#: Said after the first lines when older turns of the chat are past the list (the replay's
#: budget or its listing's pages), to a run not offered :data:`RUNS_TOOL`: nothing reads them.
NOT_SHOWN: Final = (
    "Earlier turns of this chat are not shown here: you cannot see what they asked or answered."
)
#: ... and to a run offered it, which reads them back ("what was my first question?"): its
#: chat's runs oldest first, and — where it can read an earlier run's addresses
#: (``tools.past_runs``) — a run's whole question (:data:`QUESTION_READ`, as ``{read}``).
NOT_SHOWN_LISTED: Final = (
    "Earlier turns of this chat are not shown here: list_runs(this_chat=true, "
    "oldest_first=true) lists them, oldest first, each with what it asked{read}."
)
QUESTION_READ: Final = '; read_file(file_path="/runs/<run>/question") reads a run\'s question whole'
NO_CALLS: Final = "no tool calls"
UNRECORDED: Final = "steps not recorded here"
#: The most characters of a message, and of one call, said here.
QUOTE_CHARS: Final = 300
CALL_CHARS: Final = 200
#: The most characters of a call's result said here (its JSON), and what a longer one ends
#: with. Measured (the list's budget 4,000 tokens with no window known): a 24-step turn of long
#: results takes about 1,260 tokens (160 without results); a 32-turn chat of one quote a turn
#: about 1,440 (800), and of two calls a turn, one long, about 3,240 — every turn said whole.
RESULT_CHARS: Final = 160
RETURNED: Final = "returned {result}"
CUT_SHORT: Final = "… (cut short)"
#: How a call's end says what it returned: one that ended ok its result, one that failed its
#: error (a later "why did that fail?" is answered from it); any other none (how it ended says).
SAYS_OUTPUT: Final = frozenset({ToolStatus.OK, ToolStatus.ERROR, ToolStatus.TIMEOUT})
#: Said after a turn's steps when a result of them is cut short and the run can read earlier
#: runs (``tools.past_runs``): the run's steps, each with its whole result's own address.
WHOLE: Final = "each result cut short is whole under {at}"
#: A shortened turn's steps (:func:`_within`): how many of the rest are not said.
LEFT_OUT: Final = "{left} steps left out here for space"
#: What a step a person decided says (the run store's answered approvals: ``resolutions``).
APPROVED: Final = "a person approved it"
EDITED: Final = "a person approved it with changes"
REJECTED: Final = "a person rejected it"
CANCELLED: Final = "a person was asked and cancelled the run: it never ran"
DECIDED: Final = {
    InterruptDecision.APPROVE: APPROVED,
    InterruptDecision.EDIT: EDITED,
    InterruptDecision.REJECT: REJECTED,
    InterruptDecision.CANCEL: CANCELLED,
}
#: How a call a person's decision kept from running ends, said where it has no step.
NEVER_RAN: Final = {
    InterruptDecision.REJECT: ToolStatus.REJECTED,
    InterruptDecision.CANCEL: ToolStatus.CANCELLED,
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
    #: the run's history holds it whole (``_held``): its steps are the ones a person decided
    held: bool = False
    #: where its results cut short are read whole (:data:`WHOLE`), ``None``: none is
    whole: str | None = None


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
    #: the run is offered :data:`RUNS_TOOL`: the other conversations are read through it
    listed: bool = False
    #: the results the list says, each its tool and when it was fetched (:func:`stale`)
    results: tuple[tuple[str, datetime], ...] = ()
    #: a later one: how turns past the list are read (:data:`NOT_SHOWN`'s place: ``None``,
    #: nothing reads them; else :data:`NOT_SHOWN_LISTED`'s ``read``)
    reread: str | None = None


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
        held = _held(runtime, turns)
        read = await _read(runtime, turns, budget, zone, held)
        said = _within(read, budget, zone)
        return Facts(
            first=False,
            turns=said,
            latest=ended.older or len(said) < len(turns),
            results=_results(read[len(read) - len(said) :]),
            reread=_reread(runtime),
        )
    readable, previous = await early if early is not None else await _previous_read(runtime)
    return Facts(first=True, readable=readable, previous=previous, listed=_lists(runtime))


async def _read(
    runtime: Runtime,
    turns: Sequence[conversation.Turn],
    budget: int,
    zone: str | None,
    held: Callable[[str], bool],
) -> list[EarlierTurn]:
    """``turns``' questions, times, endings and steps (:func:`steps_of`), oldest first: from
    the newest back while they fit ``budget`` with no step said — an older one would not be
    said, whatever its steps were shortened to. A turn the run holds whole already (``held``)
    says only the steps a person decided, without their results: the history has the rest."""
    found: list[EarlierTurn] = []
    used = _head(())
    readable = past_runs.readable(runtime)
    for t in reversed(turns):
        turn = EarlierTurn(_question(t.input), t.created_at, (), t.status)
        used += _cost(len(turns), turn, zone)
        if found and used > budget:
            break
        steps = await steps_of(runtime, t.run_id, answered=t.answered)
        decided = steps is not None and steps.decided
        whole = held(t.run_id)
        if whole:  # its steps are in the history: those a person decided are not
            steps = Steps(steps.marked if steps is not None else (), decided=decided)
        cut = readable and any(CUT_SHORT in s for s in steps or ())
        at = past_runs.addresses(t.run_id)["steps"] if cut else None
        if cut:  # its address given: the readers offered (``results.kept``)
            runtime.runs_told = True
        found.append(dataclasses.replace(turn, steps=steps, decided=decided, held=whole, whole=at))
    return found[::-1]


def _results(turns: Sequence[EarlierTurn]) -> tuple[tuple[str, datetime], ...]:
    """The results ``turns``' steps say, each its tool and when it was fetched — the turn's
    time where its record does not say (no earlier than the fetch: its age said no less)."""
    return tuple(
        (tool, when or t.at)
        for t in turns
        if isinstance(t.steps, Steps)
        for tool, when in t.steps.shown
    )


def stale(runtime: Runtime, found: Facts) -> list[str]:
    """The tools whose results the list says (:attr:`Facts.results`) past their age
    (``snapshots.aged``): what the run's freshness note names for them (``Agent.push``)."""
    return snapshots.aged(found.results, functools.partial(snapshots.declared_max_age, runtime))


def _lists(runtime: Runtime) -> bool:
    """Whether the run's model has :data:`RUNS_TOOL`: among the run's tools — a target whose
    tools are fixed when it is built (a graph built by hand) only where it binds it
    (``Adapter.binds``: ``h.harness_tools()``). What the run is told of reading the user's
    other chats (:attr:`Facts.listed`) and this one's turns past the list (:func:`_reread`)."""
    adapter, target = runtime.agent.adapter, runtime.agent.target
    fixed = adapter.fixed_tools and adapter.binds(target, {RUNS_TOOL})
    return RUNS_TOOL in runtime.toolbox or fixed


def _reread(runtime: Runtime) -> str | None:
    """How the run reads its chat's turns past the list (:attr:`Facts.reread`): through
    :data:`RUNS_TOOL`, where its model has it (:func:`_lists`)."""
    if not _lists(runtime):
        return None
    return QUESTION_READ if past_runs.readable(runtime) else ""


def _held(runtime: Runtime, turns: Sequence[conversation.Turn]) -> Callable[[str], bool]:
    """Whether the run is sent an earlier turn's tool results already, by run — what the run
    can tell cheaply: every turn where its framework keeps the conversation itself
    (``Agent.keeps_turns``: a session it continues, a checkpointer) — those its thread holds,
    where it says whose (``Runtime.framework_held``: not the turns before a restart); else a
    turn whose replay (``Runtime.history``) holds a tool result after that turn's question
    (``ReAct`` with a known window, the turns this process kept whole). Not said twice."""
    if runtime.agent.keeps_turns(runtime):  # the turns its own thread holds, where it says
        found = runtime.framework_held
        return (lambda _: True) if found is None else found.__contains__
    asked = {conversation.question_id(runtime.conversation, t.run_id): t.run_id for t in turns}
    whole: set[str] = set()
    at: str | None = None
    for said in runtime.history or ():
        at = asked.get(said.id or "", at)
        if said.role is Speaker.TOOL and at is not None:
            whole.add(at)
    return whole.__contains__


def _within(turns: list[EarlierTurn], budget: int, zone: str | None) -> tuple[EarlierTurn, ...]:
    """``turns`` (oldest first) as said within ``budget`` — by size, never a count of steps:
    each turn's steps whole while they fit; past it, the oldest turns' steps shortened first
    (:func:`_shortened`), then, still past it, the oldest turns left out (the newest always
    said: a list with no gap)."""

    def cost(turn: EarlierTurn) -> int:
        return _cost(len(turns), turn, zone)

    costs = [cost(t) for t in turns]
    over = _head(turns) + sum(costs) - budget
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


def _heading(
    turns: Sequence[EarlierTurn], latest: bool, reread: str | None = QUESTION_READ
) -> list[str]:
    """The list's first lines for ``turns`` — the one place they are chosen: :data:`TURNS`
    where a turn's steps are said, with :data:`HELD_TOO` where others are in the history whole;
    :data:`TIMES` where every one is; where older turns are left out (``latest``),
    :data:`NOT_SHOWN`, or how they are read (``reread``: :data:`NOT_SHOWN_LISTED`);
    :data:`DECISIONS` where a step said carries a person's
    decision. ``()``: the most they take, for a list not read yet."""
    which = "latest" if latest else "earlier"
    held = any(t.held for t in turns) or not turns
    lines = [TURNS.format(which=which), *([HELD_TOO] if held else [])]
    if turns and all(t.held for t in turns):
        lines = [TIMES.format(which=which)]
    if latest:
        lines.append(NOT_SHOWN if reread is None else NOT_SHOWN_LISTED.format(read=reread))
    return lines + ([DECISIONS] if any(t.decided for t in turns) or not turns else [])


def _head(turns: Sequence[EarlierTurn]) -> int:
    """The tokens the list's heading and first lines take (:func:`_heading`), the line breaks
    counted; ``()``: the most they take."""
    return tokens(HEADING) + 1 + sum(tokens(line) + 1 for line in _heading(turns, latest=True))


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


#: An earlier turn's line in the list: its number, then what is said of it (:func:`_line`).
NUMBERED: Final = "{n}. {said}"
_NUMBER: Final = re.compile(r"(\d+)\. ")
_JSON: Final = json.JSONDecoder()


@dataclass(frozen=True, slots=True)
class Listed:
    """A line of the list (:func:`listed`): its number, what it says of its turn after the
    number, and the turn it is of — when it was asked and its question, as said."""

    number: int
    said: str
    turn: str


def listed(line: str) -> Listed | None:
    """``line`` read as :func:`_line` says an earlier turn — ``None`` for any other line."""
    found = _NUMBER.match(line)
    if found is None:
        return None
    said = line[found.end() :]
    start = said.find('"')  # the question, after the time (which holds no quote)
    if start < 0:
        return None
    try:
        _, end = _JSON.raw_decode(said, start)
    except ValueError:
        return None
    return Listed(int(found[1]), said, said[:end])


def _line(n: int, turn: EarlierTurn, zone: str | None) -> str:
    """Earlier turn number ``n`` as said."""
    asked = json.dumps(turn.asked, ensure_ascii=False)
    line = NUMBERED.format(n=n, said=f"{snapshots.said_at(turn.at, zone)} {asked}")
    if not (turn.held and not turn.steps):  # (a turn held whole: no step of it but decided)
        done = UNRECORDED if turn.steps is None else _steps_said(turn.steps, turn.shown)
        line = f"{line}: {done}"
    if turn.whole is not None:
        line = f"{line}; {WHOLE.format(at=turn.whole)}"
    ending = ENDINGS.get(turn.ended)
    return line if ending is None else f"{line} — {ending}"


def tokens(text: str) -> int:
    """``text``'s tokens as LangChain's estimate counts them (4 characters a token)."""
    return -(-len(text) // 4)


def said(found: Facts, zone: str | None) -> str:
    """``found`` as the run's context says it, under :data:`HEADING`, times in ``zone``."""
    if not found.first:
        lines = _heading(found.turns, found.latest, found.reread)
        lines += [_line(n, turn, zone) for n, turn in enumerate(found.turns, 1)]
        return "\n".join((HEADING, *lines))
    if not found.readable:
        last = UNREADABLE_LISTED if found.listed else UNREADABLE
    elif found.previous is None:
        last = NONE_BEFORE
    else:
        p = found.previous
        when = snapshots.said_at(p.at, zone) if p.at else p.day
        last = PREVIOUS.format(at=when, said=json.dumps(p.said, ensure_ascii=False))
    return "\n".join((HEADING, FIRST, last))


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
    """A run's tool calls as said (:func:`steps_of`), each with the start of what it returned;
    whether a person decided one of them (``decided``: the list then says :data:`DECISIONS`);
    the results said, each its tool and when it was fetched (``shown``: ``None`` where the
    record does not say); and those a person decided, without their results (``marked``: all a
    turn the run holds whole says of its steps)."""

    decided: bool
    shown: tuple[tuple[str, datetime | None], ...]
    marked: tuple[str, ...]

    def __new__(
        cls,
        said: Sequence[str],
        *,
        decided: bool = False,
        shown: Sequence[tuple[str, datetime | None]] = (),
        marked: Sequence[str] = (),
    ) -> Steps:
        made = super().__new__(cls, said)
        made.decided = decided
        made.shown = tuple(shown)
        made.marked = tuple(marked)
        return made


def _as_said(steps: Sequence[_Step]) -> Steps:
    """``steps`` as said, whether a person decided one of them, and those they decided
    without their results."""
    decided = [s for s in steps if s.decided is not None]
    return Steps(
        tuple(map(_said, steps)),
        decided=bool(decided),
        shown=[
            (s.tool, s.fetched)
            for s in steps
            if s.returned is not None and str(s.status) == ToolStatus.OK.value
        ],
        marked=[_said(dataclasses.replace(s, returned=None)) for s in decided],
    )


@dataclass(frozen=True, slots=True)
class _Step:
    """One tool call of a run: its tool, its arguments, how it ended (``None``: no result was
    recorded, the run ended while it was under way), what a person decided of it and the start
    of what it returned as said (:func:`_returned`; ``None``: nothing said)."""

    tool: str
    args: Mapping[str, Any]
    status: Any
    decided: str | None = None
    returned: str | None = None
    #: when it returned, as its record says (``None``: it does not)
    fetched: datetime | None = None


async def ran(runtime: Runtime) -> None:
    """Run ``runtime``'s tool calls so far, each with how it ended (its journal's trajectory,
    across its attempts), the calls its end cut short (``Runtime.cut``) and what a person
    decided of those they were asked about, kept in this process for its conversation's later
    turns."""
    journal = runtime.replay.journal
    steps = [
        _Step(
            call.tool,
            call.args,
            out.status.value,
            returned=_returned(out.status, out.output),
            fetched=runtime.fetched.get(call.idempotency_key or ""),
        )
        for call, out in journal.trajectory
    ]
    steps += [_Step(tool, args, None) for tool, args in runtime.cut]
    if runtime.attempt > 1:  # a later attempt (a person may have answered): as the store keeps
        runs = runtime.agent.harness.runs
        with contextlib.suppress(Exception):  # the store cannot say now: nothing is claimed
            steps = _decided(steps, await _decisions(runs, runtime.run_id, runtime.tenant))
    runtime.agent.results.steps[runtime.run_id] = _as_said(steps)


def cancelled(agent: Any, record: Any) -> None:
    """The steps this process kept of the run ``record`` (:func:`ran`), which a person cancelled
    when asked about its call: that call said last, never run (:data:`CANCELLED`). A cancel
    starts no later attempt, which would read the decision from the store; a run whose steps
    this process does not keep reads it there (:func:`steps_of`)."""
    kept = agent.results.steps.get(record.run_id)
    call = record.awaiting.tool_call if record.awaiting is not None else None
    if kept is None or call is None:
        return
    decision = InterruptDecision.CANCEL
    said = _said(_Step(call.tool, call.args, NEVER_RAN[decision].value, DECIDED[decision]))
    agent.results.steps[record.run_id] = Steps(
        (*kept, said), decided=True, shown=kept.shown, marked=(*kept.marked, said)
    )


async def steps_of(runtime: Runtime, run_id: str, *, answered: bool = True) -> Steps | None:
    """The tool calls run ``run_id`` of this conversation made, each with how it ended and what
    a person decided of it: as this process kept them (:func:`ran`), else from its event log
    and its answered approvals (agent-runs), read once — those of a run a person answered
    (``answered``): another has none to read; ``None`` where neither is there, or the log
    cannot be read now."""
    kept = runtime.agent.results.steps
    found = kept.get(run_id)
    log = event_log(runtime.agent.harness.runs)
    if found is None and log is not None:
        try:
            found = kept[run_id] = await _calls_logged(log, run_id, runtime.tenant, answered)
        except Exception:  # the log cannot be read now: nothing is claimed
            return None
    return found


async def _calls_logged(log: Any, run_id: str, tenant: str, answered: bool) -> Steps:
    """A run's tool calls as its event log keeps them (:func:`logged_steps`), with what a
    person decided of them."""
    entries = [entry async for entry in log.stream_events(run_id, after=0, tenant=tenant)]
    steps = logged_steps(entries)
    decisions = await _decisions(log, run_id, tenant) if answered else []
    return _as_said(_decided(steps, decisions))


def logged_steps(entries: Sequence[Any]) -> list[_Step]:
    """The tool calls of a run's event log ``entries`` (all of it, or its start): each call's
    tool, arguments, how its result ended (``None``: no result logged — a call the run's end
    cut short, or one past the entries) and the start of its output (the result event's:
    ``events.preview``), in the order the calls started."""
    calls: dict[str, dict[str, Any]] = {}
    for entry in entries:
        event = entry.event
        data = event.data
        if event.type is RunEventType.TOOL_CALL_START:
            calls[event.tool_call_id] = {"tool": data.get("tool"), "args": {}}
        elif event.tool_call_id in calls and event.type is RunEventType.TOOL_CALL_ARGS:
            calls[event.tool_call_id]["args"] = data.get("args") or {}
        elif event.tool_call_id in calls and event.type is RunEventType.TOOL_CALL_RESULT:
            status = _ended_as(data, calls[event.tool_call_id])
            calls[event.tool_call_id]["status"] = status
            calls[event.tool_call_id]["returned"] = _returned(status, data.get("output"))
            calls[event.tool_call_id]["fetched"] = event.timestamp
    return [
        _Step(
            str(c["tool"]),
            c["args"],
            c.get("status"),
            returned=c.get("returned"),
            fetched=c.get("fetched"),
        )
        for c in calls.values()
    ]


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
    the one decided before it. A rejected call never ran, nor one whose run a person cancelled
    when asked about it, and has no step where the journal keeps the run's calls: it is said
    right after the call decided before it — at the end when none was."""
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
        elif decision in NEVER_RAN:
            n = at if at else len(found)
            found.insert(n, _Step(tool, args, NEVER_RAN[decision].value, said))
        else:  # approved with changes: the call made is not the one asked about
            continue
        at = n + 1
    return found


def _said(step: _Step) -> str:
    """One call as said: ``tool(name="value", ...)``, how it ended, what a person decided of
    it, and the start of what it returned."""
    given = ", ".join(
        f"{k}={json.dumps(v, ensure_ascii=False, default=str)}" for k, v in step.args.items()
    )
    ended = NOT_COMPLETED if step.status is None else step.status
    said = f"{_clipped(f'{step.tool}({given})', CALL_CHARS)} {ended}"
    said = said if step.decided is None else f"{said} ({step.decided})"
    return said if step.returned is None else f"{said}, {RETURNED.format(result=step.returned)}"


def _returned(status: Any, output: Any) -> str | None:
    """The start of what a call returned, as said: its JSON (a text quoted), cut at
    :data:`RESULT_CHARS` with :data:`CUT_SHORT`. The record holds the output's start as the
    stream previews it (``events.preview``), never the stub a large one was read as: such a
    result says its start, cut short, as any long one; a failed call's, its error. Nothing for
    a call that ended otherwise (rejected, stopped: how it ended says it, :data:`SAYS_OUTPUT`)
    or returned nothing."""
    if str(status) not in SAYS_OUTPUT or output is None:
        return None
    said = json.dumps(output, ensure_ascii=False, default=str)
    return said if len(said) <= RESULT_CHARS else f"{said[:RESULT_CHARS]}{CUT_SHORT}"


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
    "CUT_SHORT",
    "DECISIONS",
    "EDITED",
    "ENDINGS",
    "FIRST",
    "HEADING",
    "HELD_TOO",
    "LAST_SAID",
    "LEFT_OUT",
    "NONE_BEFORE",
    "NOT_COMPLETED",
    "NOT_SHOWN",
    "NOT_SHOWN_LISTED",
    "PREVIOUS",
    "QUESTION_READ",
    "REJECTED",
    "RESULT_CHARS",
    "RETURNED",
    "SAYS_OUTPUT",
    "TIMES",
    "TURNS",
    "UNREADABLE",
    "UNREADABLE_LISTED",
    "WHOLE",
    "EarlierTurn",
    "Facts",
    "Previous",
    "Steps",
    "early",
    "facts",
    "facts_budget",
    "previous",
    "ran",
    "said",
    "stale",
    "steps_of",
    "tokens",
]
