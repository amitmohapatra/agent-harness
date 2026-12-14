"""``list_runs``: the user's runs of this agent in any of their chats, in any state, and how each
stands — "what is running right now?", "did my report finish?", "did anything fail?" asked from
another chat, memory on or off. A built-in tool, offered where the schedule tools are and off
with them (``without=["runs"]``; none in a run a chat schedule fired): the same adapters,
conditions, governance (a read: run, never asked) and journal (``schedules.schedule_tools``).

* **From the run store alone.** Memory is off in a deployment that answers this, so a user's
  questions about their runs are answered from what the run store keeps of each, and nothing
  of memory's: that a run ran, in which chat, when it started and ended, how it ended, why it
  failed, how long it worked and what it waits on; and of each run of theirs it lists
  (:func:`details`), the start of its answer (its record's ``output``), what it was asked
  (bounded), and — read once, bounded, from the store — each approval of its calls (decision,
  who, when: the store's answered interrupts) and, for an ended run whose store keeps its
  event log (agent-runs), its steps in order and how each ended and what it spent (tokens and
  cost: its log's last ``RUN_FINISHED``). Nothing is stored for this; a store that keeps no
  log (in process) says no steps or spend.
* **What it says** of each, newest started first (and says so: :data:`ORDER`): its ``id``,
  ``chat`` (thread; a run of the chat it is asked in also says ``this_chat``: the model cannot
  place a thread's id), when it ``started`` (in the user's zone, as ``chats`` says a time), the
  first words of what the user ``asked`` it, and its ``status`` in plain words (:data:`SAID`):
  queued, running, waiting (and on what: the approval of which tool, or the question), done,
  done but cut short at a limit, failed (and why: the error's message), ran out of time,
  cancelled. An ended run also says when it ``ended`` and how long it ``worked`` (its record's
  ``updated_at`` and ``worked_seconds``); a run at work in this process (a background task's
  attempt is its sub-agent's) its ``steps`` so far and ``last_step``, what its attempt warned
  of so far (``warnings``: the latest message of each kind, ``RunEvents.warned``), and the
  sub-agents' runs at work inside its calls (``sub_agents``), each by its ``agent`` and said
  so in turn (its steps, last step, warnings, its own sub-agents): what the run's own steps
  leave out while its sub-agent does the work. Not its record's ``attempt``: a resume after
  an approval counts one as a restart does, so it is no fact of the run's own. ``status``
  narrows it (:data:`STATUSES`); a page of :data:`PAGE`, its size not the model's to choose,
  says what it leaves out (:data:`MORE`, :data:`MORE_OPEN`).
* **Whose**: the run store lists only the asking user's runs of the asking run's tenant
  (``RunStore.iterate(user=)``: its ``user_id``, or, fired by a schedule, whom it runs on
  behalf of — ``identity.run_user``): the agent's runs no other run started (``top_level``), so
  each is read only to be said; and, per agent it starts in the background
  (``Agent.background_agents``; with none, no listing), that agent's runs — the background tasks
  it started in any of the user's chats, beside that agent's calls in the foreground, which run
  on their caller's thread, not a task's own (``conversation.TASK_THREAD``), and are not read,
  however many the user made. Each run read is checked all
  the same to be the user's, of their tenant, and the agent's top-level run or a task it
  started (its ``background.BACKGROUND``'s ``agent``): a store that ignored the filter would
  still never show another user's run. Another user's, agent's or tenant's run, a child run
  (its parent's work) and the asking run itself are never said.
* **A background task** is said as any run is, with its ``background_task`` (the sub-agent's
  name: that it is one) and the ``chat`` it was started in; not what it was ``asked``: the
  agent wrote that, the call's arguments.
* **Which runs**: with no ``status``, every open run (queued, running, waiting: "what is
  running?"), the newest started :data:`PAGE` of them when there are more, and the room left
  filled with the newest started ended runs ("did it finish?"); the run started last is among
  them unless more runs are open than a page holds. With a ``status``, its newest started
  :data:`PAGE`. A run store lists newest started first (``RunStore.iterate``), so a listing not
  read whole is read only as far as the page can still take, and one more to know there are
  more.
* **Bounded and cheap**: with no ``status``, each open status is listed whole (one listing
  each), then one listing of ended runs, none when the open ones fill the page; with a
  ``status``, only its own statuses are listed — each of these once for the agent's own runs and
  once per agent it starts in the background.
  Each run listed is read at most once, :data:`LOOKED` times :data:`LOOK_PAGES` (200) in all
  the call's listings; a call that reached that bound says only the user's newest were looked
  at (:data:`LOOKED_SAID`), so a run of the user's is never said not to exist. What a run at
  work here says of its steps, warnings and sub-agents is this process's, read from no store.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final
from zoneinfo import ZoneInfo

from trellis.contracts import InterruptDecision, RunEventType, RunRecord, RunStatus, ToolSpec
from trellis.harness import chats, snapshots, trail
from trellis.harness.conversation import TASK_THREAD
from trellis.harness.identity import run_user
from trellis.harness.runlog import event_log
from trellis.harness.runs import ERROR_SAID, THREAD
from trellis.harness.runtime import Runtime, current
from trellis.harness.tools import past_runs
from trellis.harness.tools.base import Tool

LIST_RUNS: Final = "list_runs"
#: The tools' names.
RUNS_TOOLS: Final = (LIST_RUNS,)
#: How a run stands, in plain words, by its status.
SAID: Final[dict[RunStatus, str]] = {
    RunStatus.QUEUED: "queued",
    RunStatus.RUNNING: "running",
    RunStatus.PAUSED: "waiting",
    RunStatus.SUCCESS: "done",
    RunStatus.PARTIAL: "done, cut short at a limit",
    RunStatus.ERROR: "failed",
    RunStatus.TIMEOUT: "ran out of time",
    RunStatus.CANCELLED: "cancelled",
}
#: What ``status`` may be, and the statuses each covers.
STATUSES: Final[dict[str, tuple[RunStatus, ...]]] = {
    "running": (RunStatus.QUEUED, RunStatus.RUNNING),
    "waiting": (RunStatus.PAUSED,),
    "done": (RunStatus.SUCCESS, RunStatus.PARTIAL),
    "failed": (RunStatus.ERROR, RunStatus.TIMEOUT),
    "cancelled": (RunStatus.CANCELLED,),
}
#: The statuses of a run not ended: listed whole when no status is asked.
OPEN: Final = (RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.PAUSED)
#: The runs said.
PAGE: Final = 10
#: The listing's page, and the most pages read; the runs a call reads at most is their product.
LOOKED: Final = 50
LOOK_PAGES: Final = 4
#: The most characters of what the user asked said.
WORDS: Final = 500
#: The most characters of a run's answer said (the start of its record's ``output``).
ANSWER_CHARS: Final = 400
#: The most events of an ended run's log read, once (agent-runs' largest page): its steps and
#: what it spent are what those hold; a longer log says what was not read (:data:`LOG_CUT`).
EVENTS_READ: Final = 500
#: The most steps of an ended run said, and approvals of its calls (the first answered).
STEPS_SAID: Final = 20
APPROVALS_SAID: Final = 5
#: The step said last when the log or the steps went on past what is said.
LOG_CUT: Final = "… (more steps not read)"
#: How a person decided a call they were asked to approve, in words.
DECIDED: Final[dict[InterruptDecision, str]] = {
    InterruptDecision.APPROVE: "approved",
    InterruptDecision.EDIT: "approved with changes",
    InterruptDecision.REJECT: "rejected",
    InterruptDecision.CANCEL: "cancelled",
}
#: What it says with none of the user's runs.
NO_RUNS: Final = "You have no runs here."
NONE_SO: Final = "You have no {status} runs."
#: What it says with none narrowed by a skill: a skill only given as text is not recorded.
NONE_WITH_SKILL: Final = (
    "No {status}run of yours recorded using the skill {skill}: called without skill, "
    "list_runs lists your runs."
)
#: The count of open runs with none open.
NONE_OPEN: Final = "nothing running or waiting"
#: The run metadata keys a schedule's firing sets (``ScheduleSpec.run_start``).
SCHEDULE_ID: Final = "schedule_id"
SCHEDULE_NAME: Final = "schedule_name"
#: The order the runs are said in.
ORDER: Final = "by when each started, newest first"
ORDER_OLDEST: Final = "by when each started, oldest first"
#: What a page says it leaves out: older runs of a kind ("ended", or the status asked); or,
#: when the open runs fill it, every ended run and any open run past it (``open`` counts them
#: all).
MORE: Final = "Older {what} runs are not listed; a status narrows the list."
MORE_OPEN: Final = (
    "Only runs not yet ended are listed, the newest started {page}; a status lists ended ones."
)
#: What a call for a schedule's runs says of a schedule that is not the user's (or not there).
NO_SCHEDULE: Final = "No schedule {id} of yours."
#: What a page of a schedule's runs says it leaves out.
MORE_FIRED: Final = "Older runs of this schedule are not listed."
#: What a page of runs narrowed (by day, chat or skill) says it leaves out.
MORE_PAGE: Final = "More runs are left: page={page} lists the next."
#: What a call says of ended runs where the agent binds no reader (a graph built by hand).
UNREADABLE: Final = (
    "What each ended run produced is kept, but this agent cannot read it: its developer binds "
    "the harness's readers (h.harness_tools())."
)
#: What a call says that reached its bound.
LOOKED_SAID: Final = "Only your {count} newest runs were looked at: an older one may be left out."

SPEC: Final = ToolSpec(
    name=LIST_RUNS,
    description="What the user asked in each of their runs, in any chat, what it did and "
    "produced, and how it stands (running, waiting and on what, done, failed and why): the "
    "start of its answer, its steps, what it spent and who approved what, from the run store. "
    "What is set to run later: list_schedules.",
    input_schema={
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": list(STATUSES)},
            "schedule": {
                "type": "string",
                "description": "A schedule's id (list_schedules): only the runs it fired.",
            },
            "since": {"type": "string", "description": "YYYY-MM-DD: started on or after."},
            "until": {"type": "string", "description": "YYYY-MM-DD: started on or before."},
            "this_chat": {"type": "boolean"},
            "skill": {"type": "string", "description": "A skill their runs loaded."},
            "page": {"type": "integer", "minimum": 1},
            "oldest_first": {"type": "boolean"},
        },
        "required": [],
    },
    source="local",
    side_effects="read",
)


def runs_tools() -> list[Tool]:
    """The tool, of the schedule tools' feature: offered and turned off with them."""
    return [Tool(SPEC, _list_runs, feature="runs", confined=True)]


async def _list_runs(args: dict[str, Any]) -> Any:
    runtime = current()
    assert runtime is not None  # the bridge runs a tool inside a run
    status, schedule_id = args.get("status") or None, args.get("schedule") or None
    if status is not None and status not in STATUSES:
        return f"status is one of {', '.join(STATUSES)}, not {status!r}."
    wanted = _Wanted.of(args)
    if isinstance(wanted, str):
        return wanted
    reader = _Reader(runtime, wanted=wanted)
    if schedule_id is not None:
        reader.fired = await _fired_by(runtime, str(schedule_id))
        if reader.fired is None:
            return NO_SCHEDULE.format(id=schedule_id)
    await reader.read(status)
    if not reader.found:
        none = NONE_SO.format(status=status) if status else NO_RUNS
        if wanted.skill is not None:
            none = NONE_WITH_SKILL.format(status=f"{status} " if status else "", skill=wanted.skill)
        return f"{none} {_looked()}" if reader.bounded else none
    return await _said(runtime, reader, status)


async def _said(runtime: Runtime, reader: _Reader, status: str | None) -> dict[str, Any]:
    """What ``list_runs`` says of the runs ``reader`` found: a page of them, and what is left."""
    page, more = reader.page(status)
    said: dict[str, Any] = {}
    if reader.open_whole:  # every open run was read: their count is exact
        said["open"] = _open_count(reader.found)
    said["order"] = ORDER_OLDEST if reader.wanted.oldest else ORDER
    at_work = _at_work(runtime)
    said["runs"] = [await _shown(runtime, r, at_work) for r in page]
    if any(r.final for r in page):  # their addresses given: the readers offered
        if past_runs.readable(runtime):
            runtime.runs_told = True
        else:  # a graph built by hand with no reader of the harness's: nothing it can read
            said["read"] = UNREADABLE
    if more is not None:
        said["more"] = more
    return said


def _newest(runs: list[RunRecord]) -> list[RunRecord]:
    """``runs`` newest started first, as a run store lists them."""
    return sorted(runs, key=lambda r: (r.created_at, r.run_id), reverse=True)


def _looked() -> str:
    return LOOKED_SAID.format(count=LOOKED * LOOK_PAGES)


def _open_count(found: list[RunRecord]) -> str:
    """How many of the user's runs are open, by how each stands: "2 running, 1 waiting"."""
    counts = [(sum(r.status is s for r in found), SAID[s]) for s in OPEN]
    said = [f"{n} {word}" for n, word in counts if n]
    return ", ".join(said) or NONE_OPEN


@dataclass(frozen=True)
class _Wanted:
    """Which of the user's runs a call wants beyond a status or a schedule — started between
    two of the user's days (``since``, ``until``), of this chat, that used a skill — and the
    page of them. Each is checked of a run read (within the call's bound: :data:`LOOKED`
    times :data:`LOOK_PAGES`), a skill by what the run kept of itself (``trail.read``)."""

    since: date | None = None
    until: date | None = None
    this_chat: bool = False
    skill: str | None = None
    page: int = 1
    oldest: bool = False

    @property
    def narrowed(self) -> bool:
        """Whether more than a status or a schedule narrows the runs, or a later page is asked."""
        return self != _Wanted()

    @classmethod
    def of(cls, args: Mapping[str, Any]) -> _Wanted | str:
        """What ``args`` want; or what is wrong with them, as the model reads it."""
        days: dict[str, date | None] = {}
        for name in ("since", "until"):
            given = args.get(name)
            try:
                days[name] = None if not given else date.fromisoformat(str(given))
            except ValueError:
                return f"{name} is a day as YYYY-MM-DD, not {given!r}."
        page = 1 if args.get("page") is None else args["page"]
        if not isinstance(page, int) or page < 1:
            return f"page is a whole number from 1, not {page!r}."
        skill = args.get("skill") or None
        return cls(days["since"], days["until"], bool(args.get("this_chat")),
                   None if skill is None else str(skill), page,
                   bool(args.get("oldest_first")))  # fmt: skip

    def ordered(self, runs: list[RunRecord]) -> list[RunRecord]:
        """``runs`` newest started first, or oldest first where that is wanted."""
        newest = _newest(runs)
        return newest[::-1] if self.oldest else newest

    async def holds(self, runtime: Runtime, record: RunRecord) -> bool:
        """Whether ``record`` is wanted: started within the days (the user's zone), of this
        chat (a background task: the chat it was started in), and having used the skill."""
        day = record.created_at.astimezone(ZoneInfo(snapshots.zone(runtime) or "UTC")).date()
        if (self.since and day < self.since) or (self.until and day > self.until):
            return False
        task = past_runs.task_of(runtime, record)
        chat = record.thread_id if task is None else task.get("thread")
        if self.this_chat and chat != runtime.thread:
            return False
        if self.skill is None:
            return True
        kept = await trail.read(runtime.agent.harness.runs.artifacts, record)
        return kept is not None and any(s["name"] == self.skill for s in kept.get("skills", ()))


@dataclass
class _Reader:
    """The asking user's runs as a call reads them from the store: each run listed read once,
    at most :data:`LOOKED` times :data:`LOOK_PAGES` in all (``bounded`` once that is reached)."""

    runtime: Runtime
    found: list[RunRecord] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    left: int = LOOKED * LOOK_PAGES
    bounded: bool = False
    #: whether every open run was read (with no status asked, before the bound)
    open_whole: bool = False
    #: how many of ``found`` the open listings found (with no status asked), ahead of the rest
    opened: int = 0
    #: the schedule whose fired runs alone are wanted (``list_runs(schedule=)``)
    fired: _Fired | None = None
    #: which of the user's runs are wanted, and the page (``list_runs(since=, ...)``)
    wanted: _Wanted = field(default_factory=_Wanted)

    def page(self, status: str | None) -> tuple[list[RunRecord], str | None]:
        """The runs said, newest started first — the open ones (the newest started
        :data:`PAGE`), then the newest started ended ones the room left takes — and what the
        page leaves out, said only as far as it is known."""
        opened, ended = self.found[: self.opened], self.found[self.opened :]
        shown = _newest(opened)[:PAGE]
        room = PAGE - len(shown)
        skip = (self.wanted.page - 1) * PAGE
        page = self.wanted.ordered(shown + self.wanted.ordered(ended)[skip : skip + room])
        if len(opened) >= PAGE:  # the open ones fill the page: no ended run was read
            return page, MORE_OPEN.format(page=PAGE)
        if len(ended) > skip + room:
            if self.wanted.narrowed:
                cut = f"{_looked()} " if self.wanted.oldest and self.bounded else ""
                return page, cut + MORE_PAGE.format(page=self.wanted.page + 1)
            return page, MORE_FIRED if self.fired else MORE.format(what=status or "ended")
        return page, _looked() if self.bounded else None

    async def read(self, status: str | None) -> None:
        """The runs the call says: with no ``status``, :meth:`everything`; with one, its own
        statuses' newest started; of a schedule (``fired``), its runs of any status or of the
        one asked, newest started."""
        if status is None and self.fired is None and not self.wanted.narrowed:
            await self.everything()
            return
        for each in STATUSES[status] if status else (None,):
            # oldest first: every run within the call's bound (:data:`LOOKED`), then ordered
            keep = None if self.wanted.oldest else PAGE * self.wanted.page + 1
            await self.listed(each, keep=keep)

    async def everything(self) -> None:
        """Every open run, then the newest started ended ones the page has room for, and one
        more; none when the open ones fill it."""
        for status in OPEN:
            await self.listed(status, keep=None)
        self.open_whole = not self.bounded
        self.opened = len(self.found)
        room = PAGE - min(self.opened, PAGE)
        if room:
            await self.listed(None, keep=room + 1, ended=True)

    async def listed(
        self, status: RunStatus | None, *, keep: int | None, ended: bool = False
    ) -> None:
        """The user's runs of ``status`` (``None``: any) each of the call's listings names
        (:func:`_listings`), newest started first, at most ``keep`` of each (``None``: all);
        ``ended``: only ended ones. None is started once the call's reads are spent
        (``bounded`` says so already)."""
        listings = _listings(self.runtime) if self.fired is None else [(self.fired.agent, True)]
        for agent_id, top_level in listings:
            if self.left == 0:
                return
            await self._listed(status, agent_id, top_level, keep=keep, ended=ended)

    async def _listed(
        self,
        status: RunStatus | None,
        agent_id: str,
        top_level: bool,
        *,
        keep: int | None,
        ended: bool,
    ) -> None:
        """One listing's runs of the user's, of ``agent_id`` (``top_level``: only those no
        other run started), as :meth:`listed` takes them."""
        runtime, runs = self.runtime, self.runtime.agent.harness.runs
        kept = listed = 0
        async for summary in runs.iterate(
            status=status,
            agent_id=agent_id,
            user=runtime.user,
            top_level=top_level,
            thread_id=None if self.fired is None else self.fired.thread,
            limit=LOOKED,
            tenant=runtime.tenant,
            max_pages=LOOK_PAGES,
        ):
            listed += 1
            if keep is not None and kept >= keep:
                return
            tasks = not top_level  # a sub-agent's listing (``_listings``): its tasks only
            thread = summary.thread_id
            if self._skipped(summary.run_id, summary.status, thread, ended=ended, tasks=tasks):
                continue
            self.left -= 1
            self.seen.add(summary.run_id)
            record = await runs.get(summary.run_id, tenant=runtime.tenant)
            if (
                record is not None
                and _whose(runtime, record, self.fired)
                and await self.wanted.holds(runtime, record)
            ):
                self.found.append(record)
                kept += 1
            if self.left == 0:
                break
        # the reads spent, or a listing cut at its pages: older runs were not looked at
        self.bounded |= self.left == 0 or listed >= LOOKED * LOOK_PAGES

    def _skipped(
        self, run_id: str, status: RunStatus, thread: str | None, *, ended: bool, tasks: bool
    ) -> bool:
        """Whether a run listed is not read: the asking run, one read already, an open one
        where only ended ones are wanted, or, where only background tasks are (``tasks``), one
        not on a task's own thread (:data:`~trellis.harness.conversation.TASK_THREAD`): a call
        of the sub-agent in the foreground, however many the user made."""
        return (
            run_id == self.runtime.run_id
            or run_id in self.seen
            or (ended and not status.final)
            or (tasks and not (thread or "").startswith(TASK_THREAD))
        )


#: What a schedule's fire is told of its previous fire as it starts (:func:`note`).
PREVIOUS: Final = (
    "This run is a fire of the schedule {schedule}. Its previous fire, run {run} (started "
    '{started}, {status}), kept what it produced: read_file(file_path="/runs/{run}") lists '
    "it — its answer, its steps with their results, its files — each at its own address."
)
#: What a run is told as its model first reads a skill a run of the user's used before.
USED_BEFORE: Final = (
    "You used the skill {skill} before: run {run} (started {started}, {status}) kept what it "
    'produced: read_file(file_path="/runs/{run}") lists it — its answer, its steps with their '
    "results, its files — each at its own address."
)
#: The most runs a note reads to find the run it names.
NOTE_LOOKED: Final = 20


async def note(runtime: Runtime) -> str | None:
    """What a schedule's fire is told as it starts of the fire before it (:data:`PREVIOUS`):
    its run and where what it produced is read (``tools.past_runs``); ``None`` for a run no
    schedule fired, a first fire, or one whose previous fire is not among the
    :data:`NOTE_LOOKED` newest runs of its chat (a warning when the store cannot say)."""
    fired = runtime.scheduled
    if fired is None or not past_runs.readable(runtime):
        return None
    try:
        found = await _fired_by(runtime, fired.schedule_id)
    except Exception as exc:
        runtime.events.warning("runs", f"the schedule's previous fire: {type(exc).__name__}")
        return None
    if found is None:
        return None
    last = await _previous(runtime, _Reader(runtime, fired=found, left=NOTE_LOOKED), "fire")
    if last is None:
        return None
    schedule = _scheduled(last).get("schedule", fired.schedule_id)
    return PREVIOUS.format(schedule=schedule, **_told(runtime, last))


async def skill_note(runtime: Runtime | None, skill: str) -> str:
    """What a run is told as its model first reads a skill (``skills``: ``load_skill``, or a
    framework's read of its ``SKILL.md``) that one of the user's runs used before
    (:data:`USED_BEFORE`): that run's addresses, a schedule's fire or a chat's run alike — the
    newest of the :data:`NOTE_LOOKED` newest runs of the user's that used it (each run's
    record read). Empty for none, outside a run, or a run that cannot read it."""
    if runtime is None or not past_runs.readable(runtime):
        return ""
    reader = _Reader(runtime, wanted=_Wanted(skill=skill), left=NOTE_LOOKED)
    last = await _previous(runtime, reader, "use of the skill")
    return "" if last is None else "\n\n" + USED_BEFORE.format(skill=skill, **_told(runtime, last))


async def _previous(runtime: Runtime, reader: _Reader, what: str) -> RunRecord | None:
    """The newest ended run ``reader`` finds; ``None`` for none, or when the store cannot say
    (a warning: the run goes on)."""
    try:
        await reader.listed(None, keep=1, ended=True)
    except Exception as exc:
        runtime.events.warning("runs", f"the previous {what}: {type(exc).__name__}")
        return None
    return reader.found[0] if reader.found else None


def _told(runtime: Runtime, last: RunRecord) -> dict[str, str]:
    """An earlier run as a note names it — its id, when it started, how it ended — the run
    told of it offered the readers from then on (``Runtime.runs_told``)."""
    runtime.runs_told = True
    started = snapshots.said_at(last.created_at, snapshots.zone(runtime))
    return {"run": last.run_id, "started": started, "status": SAID[last.status]}


def _listings(runtime: Runtime) -> list[tuple[str, bool]]:
    """What a call lists of the user's runs, by agent and whether only top-level runs: the
    agent's own no other run started, then each agent it starts in the background, whose runs
    hold the tasks it started (its calls in the foreground among them, not read:
    :meth:`_Reader._skipped`)."""
    agent = runtime.agent
    return [(agent.id, True), *((helper, False) for helper in agent.background_agents)]


def _whose(runtime: Runtime, record: RunRecord, fired: _Fired | None = None) -> bool:
    """Whether ``record`` is the asking user's, of their tenant (``identity.run_user``: whom the
    listing asked the store for, checked again), and a run of this agent no other run started,
    or a background task it started (``past_runs.task_of``) — or, for a schedule's runs (``fired``),
    a top-level run of its agent that it fired (the fire's metadata names it)."""
    if record.tenant_id != runtime.tenant or run_user(record) != runtime.user:
        return False
    if fired is not None:
        return (
            record.agent_id == fired.agent
            and record.parent_run_id is None
            and record.metadata.get(SCHEDULE_ID) == fired.schedule_id
        )
    return past_runs.ours(runtime, record)


@dataclass(frozen=True)
class _Fired:
    """A schedule of the user's whose fired runs are listed: its id, the agent it runs (the
    chat agent, or one its sub-agents run as) and the chat its runs are fired into."""

    schedule_id: str
    agent: str
    thread: str | None


async def _fired_by(runtime: Runtime, schedule_id: str) -> _Fired | None:
    """The schedule ``schedule_id`` when it is the user's, of their tenant, and set for this
    agent or an agent its sub-agents run as (``Agent.background_agents``, as
    ``list_schedules`` lists them); else ``None``: nothing of it is listed."""
    found = await runtime.agent.harness.runs.schedules.get(schedule_id, tenant=runtime.tenant)
    agents = (runtime.agent.id, *runtime.agent.background_agents)
    if found is None or found.on_behalf_of != runtime.user or found.agent_id not in agents:
        return None
    thread = found.metadata.get(THREAD)
    return _Fired(schedule_id, found.agent_id, thread if isinstance(thread, str) else None)


async def _shown(
    runtime: Runtime, record: RunRecord, at_work: Mapping[str, Runtime]
) -> dict[str, Any]:
    """One run as the tool says it: what it is, how it stands, how far along (``at_work``: the
    attempts under way in this process, :func:`_at_work`) or how it ended; a background task,
    its name and the chat it was started in, not what it was asked."""
    task = past_runs.task_of(runtime, record)
    chat = record.thread_id if task is None else task.get("thread")
    return {
        "id": record.run_id,
        "started": snapshots.said_at(record.created_at, snapshots.zone(runtime)),
        "chat": chat,
        **({"this_chat": True} if chat == runtime.thread else {}),
        "status": SAID[record.status],
        **(
            {"asked": _words(past_runs.question(record.input))}
            if task is None
            else {"background_task": task.get("name")}
        ),
        **_waiting(record),
        **_active(runtime, record),
        **_ended(runtime, record),
        **_cancelled(record),
        **_scheduled(record),
        **_progress(at_work, record.run_id),
        **await details(runtime, record),
        **(
            {"read_at": past_runs.addresses(record.run_id)}
            if record.final and past_runs.readable(runtime)
            else {}
        ),
    }


async def details(runtime: Runtime, record: RunRecord) -> dict[str, Any]:
    """What the run store keeps of what a run of the user's did (``list_runs``' runs, a
    schedule's last run): the start of its ``answer``; each approval of its calls
    (``approvals``: decision, by whom, when; the store's answered interrupts, one page read,
    only for a run a person answered); and, ended, from its event log (one bounded read, where
    the store keeps one) its steps in order and how each ended (``steps_taken``) and what it
    spent (``spent``: tokens and cost, its last ``RUN_FINISHED``'s) — where the store keeps
    no log, from what the run kept of itself as it ended (``trail.read``)."""
    said: dict[str, Any] = {}
    if record.final and record.output is not None:
        said["answer"] = said_answer(record.output)
    if record.last_resolution is not None:
        said |= await _approvals(runtime, record)
    entries = await _logged(runtime, record)
    steps = [f"{s.tool}: {s.status or 'not completed'}" for s in chats.logged_steps(entries)]
    finished = [e.event for e in entries if e.event.type is RunEventType.RUN_FINISHED]
    if len(steps) > STEPS_SAID or (len(entries) == EVENTS_READ and not finished):
        steps = [*steps[:STEPS_SAID], LOG_CUT]
    if steps:
        said["steps_taken"] = steps
    spent = finished[-1].data.get("spent") if finished else None
    said, spent = await _kept_of_itself(runtime, record, entries, said, spent)
    if isinstance(spent, Mapping):
        said["spent"] = {"tokens": int(spent.get("tokens") or 0),
                         "cost_usd": round(float(spent.get("cost") or 0.0), 6)}  # fmt: skip
    return said


async def _kept_of_itself(
    runtime: Runtime,
    record: RunRecord,
    entries: Sequence[Any],
    said: dict[str, Any],
    spent: Any,
) -> tuple[dict[str, Any], Any]:
    """``said`` and ``spent``, where the store keeps no log of the run (``entries``: none; no
    agent-runs), with what the ended run kept of itself (``trail.read``: read once, from the
    checkpoint kept past its end) — its steps, where it took any, and what it spent — else as
    they are."""
    if entries or not record.checkpoint:  # a log, or nothing kept past its end
        return said, spent
    kept = await trail.read(runtime.agent.harness.runs.artifacts, record)
    if kept is None:
        return said, spent
    steps = [f"{s['tool']}: {s['status']}" for s in kept["steps"][:STEPS_SAID]]
    return (said | {"steps_taken": steps} if steps else said), kept["spent"]


async def _logged(runtime: Runtime, record: RunRecord) -> Sequence[Any]:
    """An ended run's event log, from its start, at most :data:`EVENTS_READ` events (read once:
    the store's stream of an ended run ends with its last event); none from a store that keeps
    no log, or for a run not ended (its log is not whole yet)."""
    log = event_log(runtime.agent.harness.runs)
    if log is None or not record.final:
        return []
    found: list[Any] = []
    async for entry in log.stream_events(record.run_id, after=0, tenant=runtime.tenant):
        found.append(entry)
        if len(found) == EVENTS_READ:
            break
    return found


async def _approvals(runtime: Runtime, record: RunRecord) -> dict[str, Any]:
    """Each call of the run a person was asked to approve, the first :data:`APPROVALS_SAID`
    answered (one page of the store's answered interrupts, oldest first): its tool, the
    decision in words (:data:`DECIDED`), who answered (where the store keeps it) and when."""
    runs, zone = runtime.agent.harness.runs, snapshots.zone(runtime)
    page = await runs.resolutions(record.run_id, limit=APPROVALS_SAID, tenant=runtime.tenant)
    approvals = [
        {
            "tool": entry.interrupt.tool_call.tool,
            "decision": DECIDED.get(entry.resolution.decision, entry.resolution.decision.value),
            **({"by": entry.resolution.reviewer} if entry.resolution.reviewer else {}),
            "at": snapshots.said_at(entry.recorded_at, zone),
        }
        for entry in page.items
        if entry.interrupt.tool_call is not None
    ]
    return {"approvals": approvals} if approvals else {}


def said_answer(output: Any) -> str:
    """A run's answer as the tool says it: the start of its record's ``output``."""
    return _clipped(output, ANSWER_CHARS)


def _clipped(value: Any, limit: int) -> str:
    """``value`` as text (JSON unless a string), at most ``limit`` characters."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _active(runtime: Runtime, record: RunRecord) -> dict[str, str]:
    """A queued or running run: when its record last changed ("is it stuck?")."""
    if record.status not in STATUSES["running"]:
        return {}
    return {"last_active": snapshots.said_at(record.updated_at, snapshots.zone(runtime))}


def _cancelled(record: RunRecord) -> dict[str, str]:
    """Why a run was cancelled, where its record holds it: a person cancelling at its question
    (``last_resolution``). A reason the record does not hold is not said."""
    answered = record.last_resolution
    if (
        record.status is not RunStatus.CANCELLED
        or answered is None
        or answered.decision is not InterruptDecision.CANCEL
    ):
        return {}
    who = f"{answered.reviewer} cancelled it" if answered.reviewer else "cancelled"
    why = f"{who} when asked"
    return {"why": f"{why}: {answered.comment}" if answered.comment else why}


def _scheduled(record: RunRecord) -> dict[str, str]:
    """The schedule that fired a run, as its firing named it in the run's metadata."""
    schedule = record.metadata.get(SCHEDULE_ID)
    if not isinstance(schedule, str):
        return {}
    return {"schedule": f"{record.metadata.get(SCHEDULE_NAME) or schedule} ({schedule})"}


def _waiting(record: RunRecord) -> dict[str, str]:
    """What a paused run waits on: the approval of a call, by its tool, or an answer."""
    awaiting = record.awaiting
    if awaiting is None:
        return {}
    call = awaiting.tool_call
    if call is None:
        return {"waiting_for": f"your answer: {awaiting.question}"}
    return {"waiting_for": f"your approval of {call.tool}: {awaiting.question}"}


def _ended(runtime: Runtime, record: RunRecord) -> dict[str, str]:
    """An ended run's own facts: when it ended, how long it worked, and why it failed."""
    if not record.final:
        return {}
    said = {
        "ended": snapshots.said_at(record.updated_at, snapshots.zone(runtime)),
        "worked": _worked(record.worked_seconds),
    }
    if record.status in STATUSES["failed"] and record.error is not None:
        said["error"] = record.error.message[:ERROR_SAID]
    return said


def _worked(seconds: float) -> str:
    """How long a run worked, in words: seconds, else minutes and seconds."""
    whole = round(seconds)
    if whole < 60:
        return f"{whole} s"
    return f"{whole // 60} min {whole % 60} s"


def _at_work(runtime: Runtime) -> dict[str, Runtime]:
    """Every run's attempt under way in this process, by run id, of any of the harness's agents:
    a background task's is its sub-agent's, a sub-agent's run inside a call its own agent's."""
    agents = runtime.agent.harness.agents.values()
    return {each.run_id: each for agent in agents for each in agent.running.values()}


def _progress(at_work: Mapping[str, Runtime], run_id: str) -> dict[str, Any]:
    """A run at work in this process (its attempt in ``at_work``): its steps so far, its last
    step's tool, what its attempt warned of (the latest of each kind: ``RunEvents.warned``, cut
    as an error is), and each sub-agent's run at work inside its calls (whose ``parent`` it is),
    by its agent, said as it is. Not what any of them was asked or found."""
    found = at_work.get(run_id)
    if found is None:
        return {}
    calls = found.replay.journal.trajectory
    warned = [message[:ERROR_SAID] for message in found.events.warned.values()]
    inside = [
        {"agent": each.agent_id, **_progress(at_work, each.run_id)}
        for each in at_work.values()
        if each.parent is found
    ]
    return {
        "steps": len(calls),
        **({"last_step": calls[-1][0].tool} if calls else {}),
        **({"warnings": warned} if warned else {}),
        **({"sub_agents": inside} if inside else {}),
    }


def _words(text: str) -> str:
    return _clipped(text, WORDS)
