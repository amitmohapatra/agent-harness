"""Schedules a user sets in chat ("every Monday at 8 check stock and tell me if under 5"): four
built-in tools every adapter gets while the run store can schedule (off: ``without=
["runs"]``), on agent-runs' schedules (``RUNS_URL``) or ``LocalRuns``'.

* ``schedule_task(task, when, condition=None, once=False, in_minutes=None, timezone=None)``:
  ``when`` is a 5-field cron the model writes, checked with ``croniter`` (agent-runs' own);
  ``list_schedules()``; ``update_schedule(id, ...)``; ``cancel_schedule(id)``. Each user sees
  and changes only their own (the run's user and tenant), and only those set in chat, with
  this agent or one of its sub-agents: one a sub-agent made for them, in the background or the
  foreground, is theirs in the chat too, and its fires still run the sub-agent (:func:`_agents`).
* A fired run is the same agent, the same user and the same thread: the schedule's metadata
  names the thread (agent-runs fires the run into it), so its reply is in that chat's history.
  It waits for the chat's turns at work when a worker takes it (``Line.after_work``): a turn
  the user's message started is answered before it works. It holds no place in the chat's
  line, so a message never waits for it — queued for a worker, or at work. It takes the
  agent's own ``run_timeout`` and budget, and its writes go through the same governance and
  approvals as any run's.
* With a ``condition``, the run is told to answer exactly :data:`NO_REPORT` when it does not
  hold. Such a run is not delivered: its output is ``NO_REPORT``, it is not written to the
  conversation, and the thread stream leaves it out. A condition that still holds is reported
  once: the next runs are quiet until it stops holding (:data:`REPORTED`, in the schedule's
  metadata). ``once=True`` deletes the schedule after its run, switched off while that run
  works or waits (its cron names no year: the store's next fire of it is the same minute next
  year). A one-time run with a condition ("tell me when it is done") that answers
  ``NO_REPORT`` does not spend it: it is checked again as long on as it had waited since the
  user set or changed it, never under a minute nor over the least time between runs
  (:func:`limits`), until the condition holds (reported, then it ends) or its end
  (``end_at``, else the days untouched before asking): the run whose next check would fall
  there is told it is the last (:data:`LAST_CHECK`) and says what it found.
* The user's zone: the one the model names, else the one their app sends
  (``forwardedProps.timezone``, ``frontend.py``), else UTC. A run offered ``schedule_task``
  is told the day and the hour in it (:func:`now_said`), so "tomorrow at 9" has a date;
  "in 2 hours" is ``in_minutes``. A fired run is offered none of these tools: it does its
  task.
* Asked with buttons (``Runtime.ask(options=)``) where the answer changes the outcome: a
  schedule the model judged like one the user has (``alike``, read from ``list_schedules``:
  update it, recommended, keep both, or neither; the very same again, :func:`_same`, is
  "already set" whatever was passed), ``cancel_schedule(id="all")``, several that
  fit the user's words (``ids``) and a vague ask (``choices``).
* Unattended safety: after ``TRELLIS_SCHEDULE_PAUSE_AFTER_FAILURES`` failed runs in a row
  (``ERROR``, ``TIMEOUT``) the schedule is paused and the last run's error says so (the reply in
  the thread, the run's record and its ``run.finished`` webhook); a schedule the user has not
  touched for ``TRELLIS_SCHEDULE_EXPIRE_DAYS`` is paused at its next run, which does its task
  and then asks, in its model's words and the user's language, whether they still need it
  (:data:`EXPIRING`): they keep it in chat, which resumes it, or cancel it. The count and the
  touch are in the schedule's metadata (:data:`FAILURES`, :data:`TOUCHED`). agent-runs runs one
  fire of a schedule at a time and spreads the fires over the minute.
* Limits: ``TRELLIS_SCHEDULE_*`` (``Settings``: the least time between runs, schedules per
  user, each fired run's time and tool calls, failures before a pause, days before asking),
  per user ``Harness(schedule_limits=)``, the same names; agent-runs' own floor, rate limits and
  ``max_running_per_tenant`` still apply. A limit reached is a sentence the model tells the
  user, not an error.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import re
import time as time_module
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import croniter

from trellis.contracts import (
    AgentError,
    Option,
    RunStatus,
    Schedule,
    ScheduleSpec,
    ToolSpec,
    ToolStatus,
    stable_id,
)
from trellis.harness import own_runs, sandbox, snapshots
from trellis.harness.budget import Budget
from trellis.harness.journal import spec_digest
from trellis.harness.notifications import Kind, Notification
from trellis.harness.runs import ERROR_SAID, THREAD
from trellis.harness.runtime import Runtime, current
from trellis.harness.settings import Settings
from trellis.harness.tools.base import Tool
from trellis.runs import ConflictError, NotFoundError, ScheduleUpdate, ValidationError

if TYPE_CHECKING:
    from trellis.harness.agent import Agent
    from trellis.harness.result import Result

log = logging.getLogger("trellis.schedules")

#: What a scheduled run answers when its condition does not hold: it is not delivered.
NO_REPORT: Final = "NO_REPORT"
#: The schedule metadata key of what the user asked (``task``, ``condition``, ``once``): it
#: marks a schedule set in chat.
TASK: Final = "trellis_task"
#: The schedule metadata key of whether the last run found the condition holding (reported).
REPORTED: Final = "trellis_reported"
#: The schedule metadata key of its runs' failures in a row.
FAILURES: Final = "trellis_failures"
#: Failed runs in a row that pause a schedule, by default (``TRELLIS_SCHEDULE_PAUSE_AFTER_
#: FAILURES``; agent-runs pauses one whose fires fail as it does).
MAX_FAILURES: Final[int] = Settings.model_fields["schedule_pause_after_failures"].default
#: The schedule metadata key of when the user last made or changed it (ISO 8601).
TOUCHED: Final = "trellis_touched"
#: The schedule metadata key of its zone, for its runs: a fired run has no app to say it.
ZONE: Final = "trellis_zone"
#: The schedule metadata key of how a condition reports (:data:`REPORTS`), when not the default.
REPORT: Final = "trellis_report"
#: The schedule metadata key of the run that made it: what that run made is not one it has to
#: read before it makes another (:func:`_unread`).
MADE_IN: Final = "trellis_made_in"
#: The schedule metadata key of the run in which the user chose to keep it when asked to cancel
#: all (:data:`KEPT_SAID`): that run cancels none of them one by one.
KEPT: Final = "trellis_kept_in"
#: What a run is told after the user said yes to a cancel of one with more left: the yes covered
#: that one alone, and every one left goes with one question in one call (``id`` 'all').
SEVERAL: Final = (
    "The yes covered this schedule only: a further cancel asks the user again. To cancel every "
    "schedule left, call with id 'all': the user confirms once."
)
#: What a run is told that cancels, one by one, a schedule the user chose to keep in it.
KEPT_SAID: Final = (
    "Not cancelled: {id} is one the user chose to keep in this turn, when asked to cancel "
    "all. Cancel none of them unless the user asks for it again."
)
#: What ``schedule_task`` says when the user has schedules the run has not read: the model reads
#: them and judges whether one already does the same thing (``alike``), never code by the
#: words (handoff 2.5).
UNREAD: Final = (
    "Nothing scheduled yet: the user has {count} schedule{s} this turn has not read. Call "
    "list_schedules, then schedule_task again: with alike set to the id of one that does the "
    "same thing (the user is asked), or as it was if none does. If one is this very schedule, "
    "tell the user it is already set instead."
)
#: A schedule's last run, said of one that has not run (``list_schedules``).
NOT_RUN: Final = "not yet"
#: How a condition reports: until it clears (once while it holds, again after it stopped: the
#: default), every run it holds, or once and then the schedule ends.
REPORTS: Final = ("until_clears", "every_time", "once")
#: The schedule metadata key of why it is paused, when it was paused for a reason the user is
#: told (its runs failed, its one run failed, the user paused it, it waits to be kept).
PAUSED_BY: Final = "trellis_paused_by"
#: The schedule metadata key of its fired run that waits on a person, while it waits: the store
#: ends one nobody answers (its deadline), never the harness, so the next run counts it.
WAITS: Final = "trellis_waits"
#: How long a schedule runs untouched before its next run asks whether it is still needed, by
#: default (``TRELLIS_SCHEDULE_EXPIRE_DAYS``).
STALE: Final = timedelta(days=Settings.model_fields["schedule_expire_days"].default)
#: How long agent-runs' schedule policy read is kept before it is read again, in seconds.
FLOOR_KEPT: Final = 60.0
#: Why a schedule unchanged for its days is paused (``paused_because``).
KEEP_IT: Final = "it waits for the user to keep it"
#: What a fired run of such a schedule is told, after its task: its model asks the user, in
#: their words and language, never a fixed text of code (handoff 2.6).
EXPIRING: Final = (
    "This schedule has run unchanged for a long time and is now paused. Do the task, then end "
    "your reply by asking the user, in their own language, whether they still need this "
    "schedule: saying so keeps it (it resumes), or they can cancel it. Ask even if there is "
    "nothing to report."
)
#: What the last run of a one-time check with a condition is told (its next check would fall
#: at or after its end): never silence, its model's words.
LAST_CHECK: Final = (
    "This is the last check of this schedule. If the condition does not hold, do not reply "
    f"{NO_REPORT}: say what you found and that it will not be checked again."
)
#: What a framework that says the date itself is told of the harness's day and hour
#: (:func:`now_said`): its own is the machine's, which may be another day than the user's.
USE_THIS: Final = (
    "This is the date and hour to use: it is the user's; another date you are given may be "
    "the machine's, in another zone."
)
#: What a run offered any schedule tool is told of schedules, once, beside the day it is
#: (:func:`told`): the facts true of every schedule a schedule question may need, said where no
#: tool has to be loaded first (Claude Code loads a tool's description only when it searches
#: for it). One fact a sentence.
FACTS: Final = (
    "About schedules: they run on the service, not on the user's device: a run happens with "
    "their device off or the chat closed, and its reply is posted in the chat the schedule was "
    "set in (one set outside a chat posts in none). Each user sees and changes only their own "
    "schedules. A step of a run that needs approval the user did not allow when setting the "
    "schedule is not done unattended: the run skips it and says so, or waits for the user "
    "where they chose that. Tell the user times as days and clock times, never as a cron."
)
#: And the limits in force for the run's user (theirs, else the deployment's), where they were
#: read (:func:`held`): the same text every turn.
LIMITS: Final = (
    "The user's limits: runs of a schedule at least {every} apart; at most {most} schedules; "
    "each run at most {timeout} and {calls} tool calls; {failures} failed runs in a row pause "
    "a schedule; one unchanged for {days} days is paused, asking whether it is still needed."
)
#: The tools' names.
SCHEDULE_TOOLS: Final = (
    snapshots.SCHEDULE_TASK,
    "list_schedules",
    "update_schedule",
    "cancel_schedule",
)
#: The tool that reads the user's schedules: read before one more is made (:func:`_unread`).
LIST: Final = "list_schedules"
#: Occurrences measured to find a cron's shortest interval (as agent-runs measures its floor).
PROBES: Final = 8
_PROBE_FROM: Final = datetime(2024, 1, 1, tzinfo=UTC)
#: A cron's fields: minute, hour, day of month, month, day of week.
CRON_FIELDS: Final = 5
MINUTE: Final = 60
#: The longest ``in_minutes``: a cron names no year, so a year less its last day.
YEAR: Final = 364 * 24 * MINUTE
#: The most schedules a vague ask is offered to pick from.
CHOICES: Final = 3
#: The values of the options the user is asked with: update it (or cancel all), keep both,
#: neither.
UPDATE: Final = "update"
BOTH: Final = "both"
NEITHER: Final = "none"
#: What an answer to a schedule question may be besides its suggestions, as a JSON Schema the
#: app renders from the user's own settings (a time picker, the days to tick, a calendar, or
#: words): how often, which days, the time, a date, when it ends. The model reads the answer
#: and makes the schedule it says; nothing here turns it into one.
WHEN_ANSWER: Final = {
    "type": "object",
    "title": "When",
    "properties": {
        "repeat": {"type": "string", "title": "How often",
                   "enum": ["once", "daily", "weekdays", "weekly", "monthly"]},
        "days": {"type": "array", "title": "Days", "uniqueItems": True,
                 "items": {"type": "string",
                           "enum": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}},
        "time": {"type": "string", "format": "time", "title": "Time"},
        "date": {"type": "string", "format": "date", "title": "Date"},
        "ends": {"type": "string", "format": "date", "title": "Ends"},
    },
}  # fmt: skip
#: What the model reads of a harness question (confirm, pick, cancel) answered in the user's
#: own words, in any language, as written (:func:`_replied`): their reply to the question
#: asked, and what it is for. Code reads nothing of the words.
REPLIED: Final = (
    "{nothing}: asked {question!r}, the user answered in their own words: {said}. This is the "
    "user's reply to this question, not a note: {then}"
)
#: What a reply to a new schedule's question is for.
MAKE_FROM_IT: Final = "make the schedule as it says, or apply the change it asks for."
#: What a question with buttons also takes: the user's reply in their own words, in any
#: language (an option's value or label handed back is that option). Code never reads the
#: words; the model does (:func:`_unpicked`).
WORDS: Final = {"type": "string"}
#: The confirmation's recommended answer: make the schedule with each open detail as offered.
CONFIRM: Final = "confirm"
#: The schedule metadata key of what its unattended runs do with a call nobody approved: skip it
#: and say so in the reply (:data:`UNATTENDED`'s first, the default), or wait for its user.
UNAPPROVED: Final = "trellis_unapproved"
UNATTENDED: Final = ("skip", "wait")
#: What the model reads of what the user assumed nothing about (``inferred``): those details
#: of a schedule, confirmed with the user in its one question.
INFERRED: Final = ("time", "days", "zone", "condition", "end")
#: The schedule metadata key of the writes the user allowed its runs when they confirmed it:
#: a fired run calls them without asking (``tools.bridge``); any other write still asks.
ALLOWED: Final = "trellis_allowed"
#: And the shape of each of those tools then (``tools.bridge.spec_digest``), by name: what the
#: allow covers (a tool its source reshaped since asks again in its runs).
ALLOWED_SHAPES: Final = "trellis_allowed_shapes"


@dataclass(frozen=True)
class ScheduleLimits:
    """One user's limits (``Harness(schedule_limits=)``); a field left ``None`` is the
    environment's, ``Settings.schedule_<field>``: the same names, one source each."""

    #: the least seconds between two runs of a schedule
    min_interval: float | None = None
    #: how many schedules the user may have, per agent
    max_per_user: int | None = None
    #: the most seconds one fired run may take
    run_timeout: float | None = None
    #: the most harness tool calls one fired run may make
    run_max_tool_calls: int | None = None
    #: fired runs failed in a row that pause the schedule
    pause_after_failures: int | None = None
    #: days a schedule runs unchanged before its next run asks to keep it
    expire_days: int | None = None


#: ``Harness(schedule_limits=)``: ``async (user, tenant) -> ScheduleLimits | None``.
LimitsHook = Callable[[str, str], Awaitable[ScheduleLimits | None]]


@dataclass
class Fired:
    """A run a chat schedule fired, as its metadata says: what decides whether it is
    delivered, and what its end changes on the schedule."""

    schedule_id: str
    condition: str | None
    once: bool
    #: whether the run before this one reported (the condition held)
    reported: bool
    #: what the user asked, as they said it
    task: str = ""
    #: its runs' failures in a row before this one
    failures: int = 0
    #: when the user last made or changed it
    touched: datetime | None = None
    #: whether this run found the condition holding (set when it answers)
    met: bool | None = None
    #: the writes the user allowed its runs when they confirmed it (:data:`ALLOWED`)
    allowed: tuple[str, ...] = ()
    #: the shape of each of them when the user allowed it (:data:`ALLOWED_SHAPES`), by name;
    #: one not named (a schedule made before shapes were kept) has none
    shapes: dict[str, str] = dataclasses.field(default_factory=dict)
    #: the schedule's zone: the day and hour its runs are told
    zone: str | None = None
    #: how its condition reports (:data:`REPORTS`)
    report: str = REPORTS[0]
    #: whether this run asks the user to keep it (unchanged for its days: :func:`stale`)
    expiring: bool = False
    #: whether its answer is delivered (:func:`quiet`), once it answered
    delivered: bool | None = None
    #: why this run paused its schedule (:func:`failed`), when it did
    paused: str | None = None
    #: what a call nobody approved does in its runs (:data:`UNATTENDED`); a schedule made
    #: before it was asked waits, as it did
    unapproved: str = UNATTENDED[1]
    #: its run before this one, when that one waited on a person (:data:`WAITS`)
    waits: str | None = None
    #: whether this run is the last check of a one-time condition (:func:`_last_check`)
    last: bool = False
    #: the tick that fired this run (the fire's ``fire_time``): a next check comes after it
    fired_at: datetime | None = None

    @property
    def rechecks(self) -> bool:
        """Whether it is a one-time check with a condition: checked again until it holds."""
        return self.once and self.condition is not None

    def not_yet(self, *, ran: bool) -> bool:
        """Whether this run of a one-time check found its condition not holding, and it is
        checked again: it ran, answered NO_REPORT, and was not its last check."""
        return self.rechecks and ran and self.met is False and not self.last

    @classmethod
    def of(cls, metadata: dict[str, Any]) -> Fired | None:
        task, schedule_id = metadata.get(TASK), metadata.get("schedule_id")
        if not isinstance(task, dict) or not isinstance(schedule_id, str):
            return None
        touched = metadata.get(TOUCHED)
        return cls(
            schedule_id=schedule_id,
            condition=task.get("condition") or None,
            once=bool(task.get("once")),
            reported=bool(metadata.get(REPORTED)),
            task=str(task.get("task") or ""),
            failures=int(metadata.get(FAILURES) or 0),
            touched=datetime.fromisoformat(touched) if isinstance(touched, str) else None,
            allowed=tuple(str(name) for name in metadata.get(ALLOWED) or ()),
            shapes=_shapes(metadata.get(ALLOWED_SHAPES)),
            zone=metadata.get(ZONE) if isinstance(metadata.get(ZONE), str) else None,
            report=str(metadata.get(REPORT) or REPORTS[0]),
            unapproved=str(metadata.get(UNAPPROVED) or UNATTENDED[1]),
            waits=metadata.get(WAITS) if isinstance(metadata.get(WAITS), str) else None,
            fired_at=_instant(metadata.get("fire_time")),
        )


def _instant(given: Any) -> datetime | None:
    """An ISO 8601 instant in metadata (the firing's own ``fire_time``), else ``None``."""
    at = datetime.fromisoformat(given) if isinstance(given, str) else None
    return at if at is None or at.utcoffset() is not None else at.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- the user's time


def zone_of(name: Any) -> str | None:
    """``name`` when it is an IANA zone, else ``None``."""
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return name.strip()


def now_said(runtime: Runtime) -> str:
    """When it is, as a run offered ``schedule_task`` is told it: the day and the hour in the
    user's zone (not the minute: the line stays the same for an hour; ``in_minutes`` counts
    from the minute), or in UTC, said as not theirs — as the run started, the same line for
    each of its model calls. Where the harness says the day, after the instructions
    (``snapshots.today``); to Claude Code and Kimi Code, which say the date themselves, in the
    turn's note (``bridges.note``). Never in the tool's description: a framework that keeps a
    session lists a tool once (Kimi Code keeps the first definition and only says it "has an
    update"), and a prompt cache starts over from a changed one. Said as the one to use
    (:data:`USE_THIS`): those frameworks say the date on the machine's clock, with no switch to
    leave it out, and the two differ wherever the machine's day is not the user's."""
    now = snapshots.said(runtime.started_at or snapshots.now(), snapshots.zone(runtime), hour=True)
    return f"{now} {USE_THIS}"


def offered(runtime: Runtime) -> set[str]:
    """The schedule tools ``runtime``'s model may call: those of its toolbox, and those a target
    whose tools are fixed when it is built binds (``h.harness_tools()`` in a graph built by
    hand), which no toolbox lists — unless its run answers them off (without ``runs``, or
    working for a fired run)."""
    found = {name for name in SCHEDULE_TOOLS if name in runtime.toolbox}
    agent = getattr(runtime, "agent", None)  # a test's stand-in run has none
    adapter = getattr(agent, "adapter", None)
    if getattr(adapter, "fixed_tools", False) and runtime.uses("runs") and runtime.fired is None:
        target = runtime.agent.target
        found |= {name for name in SCHEDULE_TOOLS if runtime.agent.adapter.binds(target, {name})}
    return found


def told(runtime: Runtime) -> str | None:
    """What a run offered any schedule tool is told of schedules (:data:`FACTS`), the one text
    every way of reaching them carries: after the instructions, before the day, where the
    harness says the day (:func:`dated`), in the turn's note to Claude Code and Kimi Code
    (``bridges.note``), whichever tool the model loads — the same for every run. ``None`` for
    a run offered none (one working for a fired run: ``Runtime.fired``)."""
    if not offered(runtime):
        return None
    held = runtime.schedule_limits
    said = [
        FACTS,
        LIMITS.format(
            every=_every(float(held.min_interval or 0)),
            most=held.max_per_user,
            timeout=_every(float(held.run_timeout or 0)),
            calls=held.run_max_tool_calls,
            failures=held.pause_after_failures,
            days=held.expire_days,
        )
        if held is not None
        else "",
    ]
    return " ".join(p for p in said if p)


def dated(runtime: Runtime, *, commands: bool = True) -> str:
    """What a run's model is told after its instructions, where the harness says the day:
    what it is told of schedules (:func:`told`, of the tools this run is offered: a
    sub-agent's run is told them where it is offered them, as any run) and of the folder its
    commands work in (``sandbox.worked_in``; not for an agent offered no tool that runs them:
    ``commands=False``), text that never changes, ahead of the day line that does
    (``snapshots.today``). The OpenAI Agents SDK's
    agent tool (``Agent.as_tool``) works inside its caller's run and is given none of the
    schedule tools: it is told the day alone (``adapters.openai_agents._child_config``)."""
    folder = sandbox.worked_in(runtime) if commands else None
    hour = snapshots.SCHEDULE_TASK in offered(runtime)
    said = (told(runtime), folder, snapshots.today(runtime, hour=hour))
    return "\n\n".join(p for p in said if p)


async def held(runtime: Runtime) -> None:
    """The limits in force for the run's user kept on the run, where it is offered a schedule
    tool, so what it is told of schedules says them (:func:`told`) — with no call to the run
    store: the user's own (``Harness(schedule_limits=)``) else the settings'. The run store's
    floor is never mixed in: the text stays the same from turn to turn (a changed one restarts
    a prompt cache, and leaves two limits in a CLI's session), and the user's least time is
    true as a least — the tools keep to the larger, and say it when it is reached. Limits the
    deployment's hook cannot give are not said, with a warning: the run goes on."""
    if not offered(runtime):
        return
    try:
        runtime.schedule_limits = await _given(runtime)
    except Exception as exc:  # the deployment's own hook: whatever its code raises
        runtime.events.warning("runs", f"the schedule limits: {type(exc).__name__}")


# --------------------------------------------------------------------------- fired runs


def quiet(runtime: Runtime, answer: Any) -> bool:
    """Whether a run's answer is not delivered: a fired run that answered :data:`NO_REPORT`,
    or whose condition held already at the run before (reported once)."""
    fired = runtime.scheduled
    if fired is None:
        return False
    fired.delivered = not _quiet(fired, answer)
    return not fired.delivered


def _quiet(fired: Fired, answer: Any) -> bool:
    fired.met = not (isinstance(answer, str) and re.sub(r"\W", "", answer) == NO_REPORT)
    if fired.expiring or fired.paused:  # its question (its pause) reaches the user, met or not
        return not fired.met
    held_before = fired.condition is not None and fired.reported
    return not fired.met or (held_before and fired.report == REPORTS[0])


async def ended(agent: Agent, runtime: Runtime, result: Result) -> None:
    """After a fired run ended: a ``once`` schedule is deleted (one with a condition not met
    yet moves to its next check, :func:`_next_check`); a condition's state is kept
    when it changed; a success clears the failures in a row. A failure is logged: the run's
    own result stands."""
    fired = runtime.scheduled
    if fired is None:
        return
    await _told(agent, runtime, fired, result)
    store = agent.harness.runs.schedules
    # a run that paused its schedule did nothing else: it clears no failure, ends no schedule
    ran = result.status in (RunStatus.SUCCESS, RunStatus.PARTIAL) and not fired.paused
    waits = result.status is RunStatus.PAUSED  # on a person: the next run sees how it ended
    kept, change = ({WAITS: runtime.run_id}, {}) if waits else _after(fired, ran=ran)
    told = fired.report == REPORTS[2] and fired.condition is not None and bool(fired.met)
    try:
        if fired.not_yet(ran=ran):  # "tell me when": checked again (its run switched it off)
            await _check_again(runtime, fired, kept, change)
        elif (fired.once and ran) or told:  # done: a failed one-time run stays, paused
            await store.delete(fired.schedule_id, tenant=runtime.tenant)
        elif kept or change:
            await store.update(
                fired.schedule_id, ScheduleUpdate(metadata=kept, **change), tenant=runtime.tenant
            )
    except NotFoundError:  # cancelled meanwhile
        pass
    except Exception:
        log.warning("schedule %s not updated after its run", fired.schedule_id, exc_info=True)


def _after(fired: Fired, *, ran: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """What a fired run's end changes on its schedule: the metadata kept (a condition's state
    that changed, the failures a success clears) and its other fields (a schedule whose run
    was told to ask to be kept, and asked nothing, back on: never paused unsaid)."""
    kept: dict[str, Any] = {}
    if fired.condition is not None and fired.met not in (None, fired.reported):
        kept[REPORTED] = fired.met
    if fired.failures and ran:
        kept[FAILURES] = 0
    if fired.waits is not None:  # the run before that waited ended, and was counted
        kept[WAITS] = None
    change: dict[str, Any] = {}
    if fired.expiring and not (ran and fired.met):
        change = {"enabled": True}
        kept[PAUSED_BY] = None
    return kept, change


async def _told(agent: Agent, runtime: Runtime, fired: Fired, result: Result) -> None:
    """What a fired run comes to, on the user's channels (``notifications``), once each: its
    result when delivered, its failure (the pause it caused, when it did), its wait for an
    approval. A channel failing never fails the run."""
    if result.status is RunStatus.PAUSED and result.interrupt is not None:
        kind, text = Kind.APPROVAL, f"{fired.task}: {result.interrupt.question}"
    elif result.status in (RunStatus.ERROR, RunStatus.TIMEOUT):
        error = result.error.message if result.error is not None else result.status.value
        kind = Kind.PAUSED if fired.paused else Kind.FAILURE
        text = error
    elif fired.delivered and isinstance(result.answer, str):
        kind, text = Kind.RESULT, result.answer
    else:
        return
    notification = Notification(
        kind=kind,
        tenant=runtime.tenant,
        user=runtime.user,
        text=text,
        key=stable_id(runtime.run_id, kind.value),
        thread=runtime.identity.thread,
        run_id=runtime.run_id,
        schedule_id=fired.schedule_id,
    )
    try:
        await agent.harness.notify(notification)
    except Exception:
        log.warning("schedule %s: its run not told", fired.schedule_id, exc_info=True)


async def failed(agent: Agent, runtime: Runtime, error: AgentError) -> AgentError:
    """A fired run's failure, counted on its schedule before the run ends (:func:`_counted`):
    the one that pauses the schedule says so in the run's error (the Kubernetes CronJob and
    Temporal leave a failing schedule running; an unattended one that fails every time only
    costs)."""
    fired = runtime.scheduled
    if fired is None or (why := await _counted(runtime, fired)) is None:
        return error
    return error.model_copy(update={"message": f"{error.message} {_paused_said(why, fired)}"})


async def _counted(runtime: Runtime, fired: Fired) -> str | None:
    """One more failed run in a row, kept on the schedule: the :data:`MAX_FAILURES`-th (a
    one-time schedule's first) pauses it, and why is returned; ``None`` when it does not, or
    when the count is not kept (the schedule gone meanwhile, or the store failing: logged)."""
    fired.failures += 1
    stop = fired.once or fired.failures >= int((await limits(runtime)).pause_after_failures or 1)
    counted: dict[str, Any] = {FAILURES: fired.failures}
    why = "its one run failed" if fired.once else f"its runs failed {fired.failures} times in a row"
    if stop:
        counted[PAUSED_BY] = why
        fired.paused = why
    change = (
        ScheduleUpdate(metadata=counted, enabled=False)
        if stop
        else ScheduleUpdate(metadata=counted)
    )
    try:
        await runtime.agent.harness.runs.schedules.update(
            fired.schedule_id, change, tenant=runtime.tenant
        )
    except NotFoundError:
        return None
    except Exception:
        log.warning("schedule %s: failure not counted", fired.schedule_id, exc_info=True)
        return None
    return why if stop else None


def _paused_said(why: str, fired: Fired) -> str:
    """What the run that paused its schedule says of it."""
    return (
        f"This schedule is paused because {why}: {fired.task}. Ask me to resume it once the "
        "cause is fixed."
    )


async def _unanswered(runtime: Runtime, fired: Fired) -> str | None:
    """Its run before this one waited on a person and the store ended it (nobody answered by
    its deadline, or its holder stopped): a failed run in a row the harness never saw end,
    counted now (:func:`_counted`). The one that pauses the schedule is said as this run's
    answer, and the run does nothing else."""
    if fired.waits is None:
        return None
    before = await runtime.agent.harness.runs.get(fired.waits, tenant=runtime.tenant)
    if (
        before is None
        or before.status not in (RunStatus.ERROR, RunStatus.TIMEOUT)
        or before.error is None
        or before.error.source != "agent-runs"
    ):
        return None
    why = await _counted(runtime, fired)
    return None if why is None else f"{before.error.message}. {_paused_said(why, fired)}"


async def stale(runtime: Runtime) -> str | None:
    """Before a fired run works: a schedule the user has not changed for its days
    (``TRELLIS_SCHEDULE_EXPIRE_DAYS``) is paused until they keep it, and this run asks them, in
    its model's words and their language (handoff 2.6), after doing its task
    (:func:`expiring`): the user keeps it in chat (``update_schedule``, which renews it) or
    cancels it. A one-time schedule's run switches it off: nothing fires it again (one with a
    condition is switched on again by its end when not met: its last check is told so instead
    of asking to be kept, :func:`_last_check`). What a run that does nothing else answers
    (:func:`_unanswered`), else ``None``."""
    fired = runtime.scheduled
    if fired is None:
        return None
    said = await _unanswered(runtime, fired)
    if said is None and fired.once:  # its one run: after it, its cron (no year) says next year
        with contextlib.suppress(NotFoundError):  # cancelled meanwhile
            await runtime.agent.harness.runs.schedules.update(
                fired.schedule_id, ScheduleUpdate(enabled=False), tenant=runtime.tenant
            )
    if said is not None:
        return said
    if fired.rechecks:
        fired.last = await _last_check(runtime, fired)
        return None
    if fired.touched is None:
        return None
    days = int((await limits(runtime)).expire_days or 0)
    if datetime.now(UTC) - fired.touched < timedelta(days=days):
        return None
    waits = ScheduleUpdate(enabled=False, metadata={PAUSED_BY: KEEP_IT})
    await runtime.agent.harness.runs.schedules.update(
        fired.schedule_id, waits, tenant=runtime.tenant
    )
    fired.expiring = True
    return None


def expiring(runtime: Runtime, input: Any) -> Any:
    """A fired run's input, with what :func:`stale` leaves to its model: after the task, ask
    whether the user still needs the schedule, in their language; or, its last check, say
    what it found even when the condition does not hold."""
    fired = runtime.scheduled
    if fired is None or not isinstance(input, str):
        return input
    if fired.last:
        return f"{input}\n\n{LAST_CHECK}"
    return f"{input}\n\n{EXPIRING}" if fired.expiring else input


async def _next_check(runtime: Runtime, fired: Fired) -> tuple[str, str, str]:
    """A one-time check's next one: :func:`_wait` on from :func:`_from`, as ``in_minutes``
    makes it (:func:`_in_minutes`)."""
    start = _from(fired)
    timed = _in_minutes(_wait(await limits(runtime), fired) / MINUTE, fired.zone or "UTC", start)
    assert not isinstance(timed, str)  # a wait is less than a year
    return timed


async def _check_again(
    runtime: Runtime, fired: Fired, kept: dict[str, Any], change: dict[str, Any]
) -> None:
    """A one-time check whose condition does not hold yet, moved to its next check and on
    again, with what its run's end changes besides (:func:`_after`)."""
    cadence, _, zone = await _next_check(runtime, fired)
    change = {**change, "cadence": cadence, "timezone": zone, "enabled": True}
    await runtime.agent.harness.runs.schedules.update(
        fired.schedule_id, ScheduleUpdate(metadata=kept, **change), tenant=runtime.tenant
    )


def _tick(fired: Fired) -> datetime:
    """The tick that fired a run (its ``fire_time``), else now."""
    return fired.fired_at or datetime.now(UTC)


def _from(fired: Fired) -> datetime:
    """When a one-time check's next one is counted from: now, or its own tick when that is
    later (never the tick it fired for again)."""
    return max(datetime.now(UTC), _tick(fired))


def _pace(held: ScheduleLimits) -> float:
    """The least time between a schedule's runs (:func:`limits`), never under a minute."""
    return max(float(held.min_interval or 0), MINUTE)


def _wait(held: ScheduleLimits, fired: Fired) -> float:
    """How long a one-time check waits for its next one, in seconds: as long again as it had
    waited at its tick since the user set or last changed it (:data:`TOUCHED`), never under a
    minute nor over the pace (:func:`_pace`); the pace when no touch is recorded."""
    pace = _pace(held)
    if fired.touched is None:
        return pace
    return min(max((_tick(fired) - fired.touched).total_seconds(), MINUTE), pace)


async def _last_check(runtime: Runtime, fired: Fired) -> bool:
    """Whether a one-time check's next one would fall at or after its end: its ``end_at``,
    else the days it may run untouched (``TRELLIS_SCHEDULE_EXPIRE_DAYS``)."""
    schedule = await runtime.agent.harness.runs.schedules.get(
        fired.schedule_id, tenant=runtime.tenant
    )
    if schedule is None:
        return False
    held = await limits(runtime)
    # its next check, a minute on for the whole minute it is rounded up to
    nxt = _from(fired) + timedelta(seconds=_wait(held, fired) + MINUTE)
    ends = [getattr(schedule, "end_at", None)]
    if fired.touched is not None:
        ends.append(fired.touched + timedelta(days=int(held.expire_days or 0)))
    return any(end is not None and nxt >= end for end in ends)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# --------------------------------------------------------------------------- the tools

_TASK: Final = {"type": "string", "description": "What to do, as the user said it."}
_WHEN: Final = {
    "type": "string",
    "description": "5-field cron in the user's zone: '0 9 * * *' daily 9:00, '0 9,17 * * *' "
    "9:00 and 17:00, '0 9 * * 1-5' weekdays, '0 8 * * 1' Mondays, '0 9 1 * *' the 1st, "
    "'0 18 L * *' the last day of the month, '0 9 * * 1#1' the first Monday; one day "
    "('tomorrow at 9', 'next Monday at 10') "
    "counted from today: '0 9 4 11 *' with once.",
}
_CONDITION: Final = {"type": "string", "description": "Report only when this holds."}
#: ``schedule_task``'s condition: what a model reads as it fills one says to check it first.
_NEW_CONDITION: Final = {
    "type": "string",
    "description": "Report only when this holds. Check it once now with your tools and tell "
    "the user the value before scheduling.",
}
_ID: Final = {"type": "string", "description": "An id from list_schedules."}
#: When a schedule ends: the user's last day, or an exact time, in their zone.
_END_AT: Final = {
    "type": "string",
    "description": "When it ends, in the user's zone: the last day it runs ('2026-12-31' for "
    "'until 31 December'; count 'for 3 weeks' from today), or 'YYYY-MM-DDTHH:MM' for an exact "
    "time. In update_schedule, '' removes the end.",
}
#: How a condition reports: the model picks it from the user's words.
_REPORT: Final = {
    "type": "string",
    "enum": list(REPORTS),
    "description": "For a condition (a run says nothing while it does not hold): until_clears "
    "(default) reports when it holds, then not again until it stopped holding; every_time "
    "each run it holds; once the first time it holds, then the schedule ends.",
}
#: The schedules the user's words fit, when several do: the user picks one.
_IDS: Final = {
    "type": "array",
    "items": {"type": "string"},
    "description": "When the user's words fit several: all their ids; the user picks one.",
}
#: ``update_schedule``'s and a choice's ``when``: as ``schedule_task``'s, said once.
_NEW_WHEN: Final = {"type": "string", "description": "A new 5-field cron."}
#: ``update_schedule``'s pause and resume.
_ENABLED: Final = {"type": "boolean", "description": "false pauses it, true resumes it."}


#: ``schedule_task``'s sentence on a deferred answer: what the user asked to hear is not known
#: yet (a job still running), so the answer is a check that reports back to this chat, or a
#: question asking when. Told nothing of it, a model offered the tool answered "I can check
#: again when you ask" and arranged nothing (``ReAct`` on Haiku, 2026-11-29).
LATER: Final = (
    "An ask to be told when something still under way is done, or to be reminded: schedule a "
    "check that reports back, or ask the user when if the time is unclear."
)


def _spec(name: str, description: str, properties: dict[str, Any], required: list[str]) -> ToolSpec:
    side_effects = "read" if name == "list_schedules" else "write"
    schema = {"type": "object", "properties": properties, "required": required}
    return ToolSpec(
        name=name,
        description=description,
        input_schema=schema,
        source="local",
        side_effects=side_effects,
    )


SPECS: Final = (
    _spec(
        "schedule_task",
        "Run a task later or on a timetable when the user asks ('every Monday...', "
        "'tomorrow at 9...', 'tell me when...'). Not when a question only mentions a time or a "
        "habit; the reply comes back to this chat. "
        f"{LATER} A condition that holds already: say so, and "
        "schedule only if they want to hear again. If no tool of yours can check it, do not "
        "schedule: say so and offer two or three things your tools can watch, by name. A "
        "vague ask, one that does not say what to run ('keep an eye on sales'): call "
        "schedule_task with choices, 2-3 concrete schedules your tools can run, the best first; "
        "the user picks one. An ask that says what to run is not vague: schedule it, and where "
        "a detail is left out use the likeliest and list it in inferred, which the user "
        "confirms. With no time said, "
        "use {default_time} and list time in inferred. One schedule can run at several times or "
        "days ('0 9,17 * * *', '0 9 * * 1,4'). A condition reports as report says. Read "
        "list_schedules first in this turn (while the user has any, none is made before); one "
        "doing the same thing, perhaps at another time or value: pass its id as alike, and the "
        "user is asked to update it or keep both. The very same again is not made twice.",
        {
            "task": _TASK,
            "when": _WHEN,
            "condition": _NEW_CONDITION,
            "once": {
                "type": "boolean",
                "description": "Run once, then end (a failed run pauses it).",
            },
            "report": _REPORT,
            "end_at": _END_AT,
            "inferred": {
                "type": "array",
                "items": {"type": "string", "enum": list(INFERRED)},
                "description": "Never list what the user said: a time they gave ('at 9am', "
                "'17:00') is not an assumed time, days they gave ('weekdays', 'every day', 'on "
                "Mondays') are not assumed days, and their own time zone, when you pass no "
                "timezone, is not an assumed zone. Only what the user's message leaves out and "
                "you filled in: the user confirms it in one question, with everything else "
                "still open. Leave it out when they said when in full.",
            },
            "alike": {
                "type": "string",
                "description": "The id (list_schedules) of the user's schedule that does the "
                "same thing as this one: the user picks, update it or keep both.",
            },
            "in_minutes": {
                "type": "number",
                "description": "Instead of when: run once this many minutes from now "
                "('in 2 hours': 120).",
            },
            "choices": {
                "type": "array",
                "description": "Only for a vague ask: 2-3 concrete schedules, the best first; "
                "the user picks one, which is made.",
                "items": {
                    "type": "object",
                    "properties": {"task": _TASK, "when": _NEW_WHEN, "condition": _CONDITION},
                    "required": ["task", "when"],
                },
            },
            "timezone": {
                "type": "string",
                "description": "An IANA zone, only when the user names one; default theirs.",
            },
            "tools": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Tools its runs will call that change something: the user "
                "allows them now.",
            },
        },
        ["task"],
    ),
    _spec(
        "list_schedules",
        "The user's scheduled tasks: read them when the user asks what is set or refers to one "
        "('the stock one', 'my reports'). A reference that fits one is that one; one that fits "
        "several: pass all their ids to update_schedule or cancel_schedule, and the user picks. "
        "Says each one's next run, last run, and why it is paused or failing.",
        {},
        [],
    ),
    _spec(
        "update_schedule",
        "Change, pause or resume one of the user's scheduled tasks (an id from list_schedules): "
        "its time, task or condition. Its zone and once cannot change.",
        {
            "id": _ID,
            "ids": _IDS,
            "when": _NEW_WHEN,
            "task": _TASK,
            "condition": _CONDITION,
            "report": _REPORT,
            "end_at": _END_AT,
            "enabled": _ENABLED,
        },
        ["id"],
    ),
    _spec(
        "cancel_schedule",
        "Cancel one of the user's scheduled tasks, or id 'all' (the user is asked to confirm).",
        {
            "id": {"type": "string", "description": "An id from list_schedules, or 'all'."},
            "ids": _IDS,
        },
        ["id"],
    ),
)


def schedule_tools(
    runtime: Runtime | None = None, *, settings: Settings | None = None
) -> list[Tool]:
    """The tools; ``schedule_task``'s description says the deployment's default time (the
    run's harness's settings, else ``settings``, else the defaults) — never when it is
    (:func:`now_said`) nor the user's limits (:func:`told`): a tool's definition stays the same
    for a conversation."""
    given = runtime.agent.harness.settings if runtime is not None else settings or Settings()
    said = SPECS[0].description.format(default_time=given.schedule_default_time)
    specs = [SPECS[0].model_copy(update={"description": said}), *SPECS[1:]]
    return [Tool(spec, _RUN[spec.name], feature="runs", confined=True) for spec in specs]


def _every(seconds: float) -> str:
    """A shortest repeat in words: whole hours, else whole minutes, else seconds."""
    for unit, size in (("hour", 3600), ("minute", 60)):
        if seconds >= size and seconds % size == 0:
            n = int(seconds // size)
            return f"{n} {unit}{'s' if n != 1 else ''}"
    return f"{seconds:g} seconds"


async def _schedule_task(args: dict[str, Any]) -> Any:
    runtime = _runtime()
    if choices := args.get("choices"):  # a vague ask: the user picks one of these
        return await _vague(runtime, args, list(choices))
    task, when = str(args["task"]).strip(), str(args.get("when") or "").strip()
    condition = (args.get("condition") or "").strip() or None
    zone = str(args.get("timezone") or "").strip() or snapshots.zone(runtime) or "UTC"
    once, counted, place = bool(args.get("once")), "", zone
    if minutes := args.get("in_minutes"):  # once, at that minute
        timed = _in_minutes(float(minutes), zone)
        if isinstance(timed, str):
            return timed
        (when, counted, place), once = timed, True
    held = await limits(runtime)
    min_interval, max_per_user = float(held.min_interval or 0), int(held.max_per_user or 0)
    ends = _ending(args.get("end_at"), zone)
    mine = await _mine(runtime)
    about = {"task": task, "condition": condition, "once": once}
    if said := (
        _refused(when, min_interval)
        or (ends if isinstance(ends, str) else _unending(ends, when, place))
        or _already(
            mine,
            {
                **about,
                "alike": args.get("alike"),
                "report": args.get("report"),
                "end": ends if isinstance(ends, datetime) else None,
            },
            when,
            place,
        )
        or _full(mine, max_per_user)
        or _unread(runtime, mine, args)
    ):
        return said
    metadata = _made_metadata(runtime, held, about, zone, args.get("report"))
    when, answer = await _settled(runtime, args, mine, about, (when, place), metadata=metadata)
    if isinstance(answer, str):
        return answer
    agent = runtime.agent
    # the schedule asked for, every field of it: made, or the alike one updated to it
    asked = {
        "agent_id": agent.id,
        "name": task[:200],
        "cadence": when,
        "timezone": place,
        "input": _input(task, condition),
        "timeout_seconds": min(t for t in (agent.timeout, held.run_timeout) if t is not None),
        "agent_version": agent.version,
        "metadata": metadata,
        "end_at": ends if isinstance(ends, datetime) else None,
    }
    if answer is not None:  # the alike one, which the user confirmed updating
        return await _changed(runtime, answer, asked)
    return await _made(runtime, asked, held, counted)


async def _made(runtime: Runtime, asked: dict[str, Any], held: ScheduleLimits, counted: str) -> str:
    """The schedule ``asked`` (every field of it, :func:`_schedule_task`) made, as the user
    is told it — or why it was refused."""
    try:
        spec = ScheduleSpec(tenant_id=runtime.tenant, on_behalf_of=runtime.user, **asked)
        made = await runtime.agent.harness.runs.schedules.create(spec)
    except (ValueError, ValidationError, ConflictError) as exc:
        return _refusal(exc, "That schedule was refused")
    return f"Scheduled {made.schedule_id}: {_described(made)}{counted}{_again_said(made, held)}"


async def _settled(
    runtime: Runtime,
    args: dict[str, Any],
    mine: list[Schedule],
    about: dict[str, Any],
    at: tuple[str, str],
    *,
    metadata: dict[str, Any],
) -> tuple[str, Any]:
    """The schedule's ``when`` once every open detail is settled, in its one question when
    anything is (:func:`_confirmed`): what the model assumed (``inferred``), the schedule it
    judged alike, the writes its runs make. ``metadata`` takes what the user allowed. Beside
    it, the tool's answer (nothing made), or the alike schedule the user chose to update to
    the one asked for — every field of it (``schedule_task``), as one made of it."""
    when, zone = at
    assumed = _assumed(runtime, args, when)
    open_ = {
        "time": _assumed_time(when, assumed),
        "twin": next((m for m in mine if m.schedule_id == str(args.get("alike") or "")), None),
        "writes": await _asking(runtime, args.get("tools") or []),
    }
    if not any(open_.values()) and not assumed:
        # made with no question: nothing assumed, nothing alike, no write. Whatever the model
        # marks assumed (``inferred``, less what the user said: :func:`_assumed`) is put to
        # the user, as the tool says — whatever the cron's shape; an exact time is offered to
        # change only where it is one (``open_["time"]``), the rest is the schedule said
        return when, None
    confirmed = await _confirmed(runtime, _said(about, when, zone), open_)
    if isinstance(confirmed, str):
        return when, confirmed
    when = _at(when, confirmed.time)
    metadata[UNAPPROVED] = confirmed.unapproved
    if confirmed.allow:
        metadata[ALLOWED] = list(open_["writes"])
        metadata[ALLOWED_SHAPES] = open_["writes"]
    if open_["twin"] is None or confirmed.alike != UPDATE:
        return when, None
    return when, open_["twin"]


def _again_said(made: Schedule, held: ScheduleLimits) -> str:
    """What a one-time check with a condition does when its condition does not hold yet: it
    is checked again, until it holds or its end; ``""`` for any other schedule."""
    about = made.metadata[TASK]
    if not (about.get("once") and about.get("condition")):
        return ""
    ends = getattr(made, "end_at", None)
    until = (
        f"until it ends, {_ends_said(ends, made.timezone)}"
        if ends is not None
        else f"for {int(held.expire_days or 0)} days"
    )
    return (
        f" If it does not hold then, it is checked again, soon at first and then every "
        f"{_every(_pace(held))}, until it holds (then reported once, and it ends), at most "
        f"{until}; the last check says what it found."
    )


def _in_minutes(
    minutes: float, zone: str, start: datetime | None = None
) -> tuple[str, str, str] | str:
    """``in_minutes``' one run: its cron for the next whole minute that many minutes of real
    time on (never one gone), the minute it was counted from, said where the model reads the
    time it got (the tool's text says only the hour, cached: 03:53 for "in 2 hours" at 01:53
    is right), and the zone the cron is in: ``zone``, or UTC where a clock change makes that
    wall-clock minute come twice or not at all. A delay before now, or one no cron can name
    (it has no year), is said back."""
    start = (start or datetime.now(UTC)).astimezone(UTC)
    place = zone_of(zone) or "UTC"
    local = start.astimezone(ZoneInfo(place))
    if not 0 <= minutes <= YEAR:
        return (
            f"{minutes:g} minutes from now ({local:%H:%M}, {zone}) cannot be scheduled: "
            "in_minutes is a delay ahead of at most a year; for a later day, say a date with "
            "when and once."
        )
    # up to the next whole minute: a delay that ends inside one fires in the next
    at = start + timedelta(minutes=minutes, microseconds=-1)
    at = at.replace(second=0, microsecond=0) + timedelta(minutes=1)
    counted = f" That is {minutes:g} minutes from {local:%H:%M} ({zone}), as asked."
    cron = _date_cron(at.astimezone(local.tzinfo))
    if croniter(cron, local).get_next(datetime) != at:  # the user's clock says it twice or never
        return _date_cron(at), counted, "UTC"
    return cron, counted, zone


def _date_cron(at: datetime) -> str:
    """The cron of ``at``'s minute on its day, in its own zone."""
    return f"{at.minute} {at.hour} {at.day} {at.month} *"


def _made_metadata(
    runtime: Runtime, held: ScheduleLimits, about: dict[str, Any], zone: str, report: Any
) -> dict[str, Any]:
    """What a schedule made in chat keeps: its runs' budget, its task, when the user made it,
    its zone, how its condition reports, and the chat it was set in."""
    agent = runtime.agent
    budget = _run_budget(agent.budget, int(held.run_max_tool_calls or 0))
    metadata = {
        **agent._metadata(runtime.without, None, budget=budget),
        TASK: about,
        TOUCHED: _now(),
        MADE_IN: runtime.run_id,
        ZONE: zone,
        UNAPPROVED: UNATTENDED[0],  # never waiting for nobody, unless the user says so
    }
    # how it reports, said even as the default, and not reported yet: an alike schedule
    # updated to it takes both (merged into its own)
    metadata[REPORT] = report if report in REPORTS else REPORTS[0]
    metadata[REPORTED] = False
    if runtime.conversation != runtime.run_id:  # the chat it was set in
        metadata[THREAD] = runtime.identity.thread
    return metadata


def _limit_said(error: Any) -> str | None:
    """agent-runs' limit (``RUNS__SCHEDULES__*``, its code and numbers) as the user is told it:
    which limit, its number, what to do. ``None`` for anything else."""
    code, details = getattr(error, "code", None), getattr(error, "details", None) or {}
    try:
        if code == "SCHEDULE_LIMIT":
            most, count = int(details["max_per_tenant"]), int(details["schedule_count"])
            return (
                f"Your organisation has {count} of {most} schedules, the most it allows: cancel "
                "one of yours, or ask your admin to raise the limit."
            )
        if code == "CADENCE_TOO_FREQUENT":
            gap, least = details["interval_seconds"], details["min_interval_seconds"]
            return (
                f"That runs every {_every(float(gap))}, more often than every "
                f"{_every(float(least))}, the most often a schedule may run here: pick a longer "
                "gap."
            )
        if code == "FIRES_PER_DAY":
            return (
                f"Your organisation's {int(details['max_fires_per_day'])} scheduled runs for the "
                "day were used up, so this one did not run; it runs again at its next time."
            )
    except (KeyError, TypeError, ValueError):  # a limit without its numbers: as it was said
        return None
    return None


def _refusal(exc: Exception, lead: str) -> str:
    """Why the store refused a schedule or a change, as the model tells the user."""
    return _limit_said(exc) or f"{lead}: {exc}"


def _ending(given: Any, zone: str) -> datetime | str | None:
    """``end_at`` as the instant the schedule ends: a day is its last day, so the instant that
    day ends in ``zone``; a date and time, that time there; ``''`` none (``update_schedule``
    removes the end). What cannot be one, or is already past, is said back."""
    text = str(given or "").strip()
    if not text:
        return None
    place = ZoneInfo(zone_of(zone) or "UTC")
    try:
        if len(text) == len("2026-12-31"):
            last = date.fromisoformat(text)
            ends = datetime.combine(last + timedelta(days=1), time(), tzinfo=place)
        else:
            ends = datetime.fromisoformat(text).replace(tzinfo=place)
    except ValueError:
        return f"{text!r} is not a day ('2026-12-31') or a time ('2026-12-31T17:00')."
    if ends <= datetime.now(UTC):
        return f"{text} is already past in {zone}: say a later end."
    return ends.astimezone(UTC)


def _unending(ends: datetime | None, when: str, zone: str) -> str | None:
    """What the user is told of an end that leaves the schedule no run, else ``None``."""
    place = ZoneInfo(zone_of(zone) or "UTC")
    if (
        ends is None
        or not croniter.is_valid(when)
        or croniter(when, datetime.now(place)).get_next(datetime) < ends
    ):
        return None
    first = runs_said(when, zone, once=True, now=_now_told()).removeprefix("next ")
    return (
        f"It would never run: its first run, {first}, is not before its end, "
        f"{_ends_said(ends, zone)}: say a later end or another time."
    )


def _ends_said(ends: datetime, zone: str) -> str:
    """When a schedule ends, in words in its zone: after its last day, or at a time."""
    local = ends.astimezone(ZoneInfo(zone_of(zone) or "UTC"))
    if local.time() == time():
        last = local - timedelta(days=1)
        return f"after {last:%a} {last.day} {last:%b} {last.year} ({zone})"
    return f"at {local:%a} {local.day} {local:%b} {local.year}, {local:%H:%M} ({zone})"


def _run_budget(own: Budget | None, max_tool_calls: int) -> Budget:
    """A fired run's budget: the agent's, its tool calls at most ``max_tool_calls`` (the
    agent's own lower limit stays)."""
    own = own or Budget()
    held = own.max_tool_calls
    calls = max_tool_calls if held is None else min(held, max_tool_calls)
    return dataclasses.replace(own, max_tool_calls=calls)


def _full(mine: list[Schedule], max_per_user: int) -> str | None:
    """What the user is told when they have as many schedules as they may, else ``None``."""
    if len(mine) < max_per_user:
        return None
    return f"You have {len(mine)} of {max_per_user} schedules: cancel one before adding another."


async def _asking(runtime: Runtime, names: list[Any]) -> dict[str, str]:
    """Of the tools ``names`` says a schedule's runs will call, those a call of would ask a
    person about because they write (or say nothing of what they do), in the run's own tool
    set: never an ``irreversible`` one, which asks every call, nor one that does not ask —
    each with its shape now (``bridge.spec_digest``), what the user's allow covers."""
    governance = runtime.agent.harness._governance(runtime.tenant)
    asking: dict[str, str] = {}
    for name in dict.fromkeys(str(n) for n in names):
        found = runtime.toolbox.get(name)
        spec = found.spec if found is not None else runtime.native.get(name)
        if spec is None or name not in runtime.own_tools():
            continue
        decision = await governance.check(
            name, {}, side_effects=spec.side_effects, agent_id=runtime.agent_id
        )
        confined = found is not None and found.confined  # announced, never asked
        if decision.asks and decision.risk != "irreversible" and not confined:
            asking[name] = spec_digest(spec)
    return asking


def _shapes(given: Any) -> dict[str, str]:
    """The shapes a schedule's metadata keeps (:data:`ALLOWED_SHAPES`): none when it keeps
    none, or not as a mapping of names to shapes."""
    if not isinstance(given, dict):
        return {}
    return {str(k): v for k, v in given.items() if isinstance(v, str)}


async def _vague(runtime: Runtime, args: dict[str, Any], choices: list[Any]) -> Any:
    """A vague ask's choices, asked as one question (:func:`_chosen`) — those that can be made
    only: what no pick could make (the user at their limit, their schedules not read, every
    choice too often) is said instead, never asked first. Asked "Which should I set up?" at
    their limit, a user's every pick was refused after."""
    held = await limits(runtime)
    mine = await _mine(runtime)
    if said := _full(mine, int(held.max_per_user or 0)) or _unread(runtime, mine, args):
        return said
    min_interval = float(held.min_interval or 0)
    tasks = [c for c in choices if isinstance(c, dict) and c.get("task")]
    why = {id(c): _refused(str(c.get("when") or ""), min_interval) for c in tasks}
    offered = [c for c in tasks if why[id(c)] is None]
    if tasks and not offered:  # none of them can be made: why, not a question
        return why[id(tasks[0])]
    return await _chosen(runtime, args, offered[:CHOICES])


def _unread(runtime: Runtime, mine: list[Schedule], args: dict[str, Any]) -> str | None:
    """Why a schedule is not made yet while the user has schedules this run has not read
    (``list_schedules``): the model reads them first and judges whether one does the same thing
    (:data:`UNREAD`); ``None`` once it has, when its ``alike`` names one of theirs (it judged
    against one it read: an id it made up is not that), or when they have none but those this
    run made itself (:data:`MADE_IN`: two schedules asked for in one message). Read is a
    ``list_schedules`` call of the run that returned its listing (on the run's trajectory,
    which its journal keeps: a run resumed after a question asked in ``schedule_task`` reads as
    it did); one started and not returned — made in the same step, as a framework runs a
    step's calls at once — or one that failed is not a read: the model has seen no listing.

    Never a dead end: told to read, the model is offered ``list_schedules`` from its next call
    whatever the window (``Runtime.fitting``, as ``tool_search`` offers what it finds: a
    narrowing to fit may have held it back), and a run with no ``list_schedules`` tool is not
    told to read with it."""
    others = [m for m in mine if m.metadata.get(MADE_IN) != runtime.run_id]
    judged = any(m.schedule_id == args.get("alike") for m in mine)
    if not others or judged or LIST not in runtime.toolbox or _read(runtime):
        return None
    if LIST not in runtime.fitting:
        runtime.fitting = (*runtime.fitting, LIST)
    return UNREAD.format(count=len(others), s="" if len(others) == 1 else "s")


def _read(runtime: Runtime) -> bool:
    """Whether the run read the user's schedules: a ``list_schedules`` call that returned them."""
    return any(
        call.tool == LIST and outcome.status is ToolStatus.OK
        for call, outcome in runtime.replay.journal.trajectory
    )


def _already(mine: list[Schedule], asked: dict[str, Any], when: str, zone: str) -> str | None:
    """The very same schedule again (:func:`_same`): said to be set, nothing made. ``asked``:
    its task, condition and once, the schedule the model judged alike, its report and end."""
    same = next((m for m in mine if _same(m, asked, when, zone)), None)
    return None if same is None else f"Already set, nothing changed: {_described(same)}"


@dataclass(frozen=True)
class _Confirmed:
    """What the user confirmed of a new schedule: its time (``HH:MM``, when it was open), the
    schedule they keep when one is alike (:data:`UPDATE` it or :data:`BOTH`), whether its runs
    may make its writes unasked, and what they do with a call nobody approved."""

    time: str | None
    alike: str
    allow: bool
    unapproved: str


async def _confirmed(
    runtime: Runtime,
    said: str,
    open_: dict[str, Any],
) -> _Confirmed | str:
    """The one question a new schedule asks, every open detail in it (``open_``: the time it
    assumed, the schedule the model judged alike, the writes its runs make): Confirm with
    each as offered (recommended), the details changed in the app's form, Cancel, or the
    user's own words — what the model then reads (:func:`_replied`). A plain approve is
    Confirm, a reject Cancel (``asking.answer_of``'s ``True`` and ``False``: no option named)."""
    fields = _fields(open_)
    question = " ".join(
        [f"Set up this schedule? {said}."]
        + ([f"You already have one like it: {_described(open_['twin'])}"] if open_["twin"] else [])
        + ([f"Its runs will call {', '.join(open_['writes'])}, which change things."]
           if open_["writes"] else [])
    )  # fmt: skip
    answer = await runtime.ask(
        question,
        options=[
            Option(value=CONFIRM, label="Confirm", recommended=True),
            Option(value=NEITHER, label="Cancel"),
        ],
        expects={"anyOf": [{"type": "string"}, {"type": "object", "properties": fields}]},
    )
    answer = _decided(answer)
    if answer == NEITHER:
        return "Nothing scheduled: the user did not want it."
    if answer != CONFIRM and not isinstance(answer, dict):
        return _replied("Nothing scheduled yet", question, answer, MAKE_FROM_IT)
    picked = {name: field.get("default") for name, field in fields.items()}
    picked |= answer if isinstance(answer, dict) else {}
    unapproved = picked["unapproved"]
    return _Confirmed(
        time=picked.get("time"),
        alike=str(picked.get("alike") or BOTH),
        allow=picked.get("allow") is True,
        unapproved=unapproved if unapproved in UNATTENDED else UNATTENDED[0],
    )


def _decided(answer: Any) -> Any:
    """A confirmation's answer: a plain approve (``True``) is Confirm, a reject Cancel."""
    if isinstance(answer, bool):
        return CONFIRM if answer else NEITHER
    return answer


def _fields(open_: dict[str, Any]) -> dict[str, Any]:
    """The confirmation's form: a field for each open detail, its recommended answer its
    default (the app renders a time picker, a choice, a box to tick)."""
    fields: dict[str, Any] = {}
    if open_["time"] is not None:
        fields["time"] = {
            "type": "string",
            "format": "time",
            "title": "Time",
            "default": open_["time"],
        }
    if open_["twin"] is not None:
        fields["alike"] = {
            "type": "string",
            "title": "The one you have",
            "enum": [UPDATE, BOTH],
            "default": UPDATE,
        }
    if open_["writes"]:
        fields["allow"] = {
            "type": "boolean",
            "default": True,
            "title": f"Allow {', '.join(open_['writes'])} in its runs unasked",
        }
    fields["unapproved"] = {
        "type": "string",
        "title": "A step nobody approved",
        "enum": list(UNATTENDED),
        "default": UNATTENDED[0],
    }
    return fields  # fmt: skip


def _at(when: str, time_: str | None) -> str:
    """``when`` at ``time_`` (``HH:MM``) where the user changed the time it assumed."""
    if not time_ or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", time_):
        return when
    hour, minute = time_.split(":")
    return " ".join([str(int(minute)), str(int(hour)), *when.split()[2:]])


#: A clock time as a user writes it: with am or pm ("9am", "7:30 pm", "6 p.m."), on the
#: 24-hour clock ("17:00"), or by name.
_CLOCK_12: Final = re.compile(r"\b(\d{1,2})(?::([0-5]\d))?\s*([ap])\.?m\b\.?", re.IGNORECASE)
_CLOCK_24: Final = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])(?!\s*[ap]\.?m)")
_NAMED_TIMES: Final = {"noon": (12, 0), "midday": (12, 0), "midnight": (0, 0)}


def _times_said(text: str) -> set[tuple[int, int]]:
    """The clock times ``text`` states, as (hour, minute) on the 24-hour clock. "At 9" is
    none: morning or evening is not said."""
    said = {(int(h), int(m)) for h, m in _CLOCK_24.findall(text)}
    for hour, minute, half in _CLOCK_12.findall(text):
        said.add((int(hour) % 12 + (12 if half.lower() == "p" else 0), int(minute or 0)))
    lowered = text.lower()
    return said | {at for name, at in _NAMED_TIMES.items() if re.search(rf"\b{name}\b", lowered)}


def _assumed(runtime: Runtime, args: dict[str, Any], when: str) -> set[str]:
    """What the model says it assumed (``inferred``) that the user did not in fact give: a
    model marks a time the user said ("every day at 9am") and the zone their own app gave as
    its own assumptions, and the user was then asked to confirm what they had said in full.
    The time is theirs when their message states it; the zone when their app says one
    (``snapshots.zone``) and no other ``timezone`` was passed."""
    assumed: set[str] = {str(said) for said in args.get("inferred") or ()} & set(INFERRED)
    minute, hour, *_ = [*when.split(), "", ""]
    if (
        minute.isdigit()
        and hour.isdigit()
        and (int(hour), int(minute)) in _times_said(runtime.task or "")
    ):
        assumed.discard("time")
    zone = snapshots.zone(runtime)
    if zone and str(args.get("timezone") or "").strip() in ("", zone):
        assumed.discard("zone")
    return assumed


def _assumed_time(when: str, inferred: Any) -> str | None:
    """The time a schedule runs at, ``HH:MM``, when the model assumed it (``inferred``)."""
    minute, hour, *_ = [*when.split(), "", ""]
    if "time" not in (inferred or ()) or not (minute.isdigit() and hour.isdigit()):
        return None
    return f"{int(hour):02d}:{int(minute):02d}"


async def _chosen(runtime: Runtime, args: dict[str, Any], choices: list[Any]) -> Any:
    """The schedule the user picked among ``choices`` (the best first), made; or none."""
    zone = str(args.get("timezone") or "").strip() or snapshots.zone(runtime) or "UTC"
    options = [
        Option(value=str(n), label=_said(c, str(c.get("when") or ""), zone))
        for n, c in enumerate(choices)
        if isinstance(c, dict) and c.get("task")
    ]
    if not options:
        return "Each choice needs a task and a when."
    question = "Which should I set up?"
    picked = await runtime.ask(
        question,
        options=[*options, Option(value=NEITHER, label="None of these")],
        # a suggestion's value, the user's own words, or the app's fields for any time
        expects={"anyOf": [WORDS, WHEN_ANSWER]},
    )
    if picked == NEITHER or picked is False:  # a reject is "None of these"
        return "Nothing scheduled: the user wants none of these."
    if picked is True:  # no choice is recommended: an approve picks none
        return "Nothing scheduled yet: the user approved without saying which."
    if not isinstance(picked, str) or picked not in {o.value for o in options}:
        return _replied("Nothing scheduled yet", question, picked, MAKE_FROM_IT)
    return await _schedule_task({**args, "choices": None, **choices[int(picked)]})


async def _list_schedules(args: dict[str, Any]) -> Any:
    runtime = _runtime()
    mine = await _mine(runtime)
    if not mine:
        return "You have no schedules."
    shown = []
    for schedule in mine:
        shown.append({**_shown(schedule), **await _last_run(runtime, schedule)})
    return shown


async def _last_run(runtime: Runtime, schedule: Schedule) -> dict[str, Any]:
    """What the schedule's last run's own record says: what it waits on while it waits on a
    person (point 29: its next tick starts no other run meanwhile), or why it failed (its
    error, as the run store keeps it: "why did my report fail?" answered with memory off); and
    what the store keeps of what it did, as ``list_runs`` says a run's (``own_runs.details``:
    the start of its answer, its steps, spend and approvals)."""
    if schedule.last_run_id is None:
        return {}
    record = await runtime.agent.harness.runs.get(schedule.last_run_id, tenant=runtime.tenant)
    if record is None:
        return {}
    said: dict[str, Any] = {}
    if record.status is RunStatus.PAUSED and record.awaiting is not None:
        said["waiting"] = f"for your answer: {record.awaiting.question}"
    elif record.status in (RunStatus.ERROR, RunStatus.TIMEOUT) and record.error is not None:
        said["last_run_error"] = record.error.message[:ERROR_SAID]
    if details := await own_runs.details(runtime, record):
        said["last_run_details"] = details
    return said


async def _update_schedule(args: dict[str, Any]) -> Any:
    runtime = _runtime()
    schedule = await _which(runtime, args, "change")
    if isinstance(schedule, str):
        return schedule
    changes: dict[str, Any] = {}
    if args.get("when"):
        min_interval = float((await limits(runtime)).min_interval or 0)
        if (refused := _refused(str(args["when"]).strip(), min_interval)) is not None:
            return refused
        changes["cadence"] = str(args["when"]).strip()
    about = dict(schedule.metadata[TASK])
    if args.get("task") or "condition" in args:
        about["task"] = str(args.get("task") or about["task"]).strip()
        if "condition" in args:
            about["condition"] = (args["condition"] or "").strip() or None
        changes.update(_about(about))
    more = _more_changes(args, schedule)
    if isinstance(more, str):
        return more
    ends = more.get("end_at", getattr(schedule, "end_at", None))
    if refused := _unending(ends, changes.get("cadence", schedule.cadence), schedule.timezone):
        return refused
    metadata = {**changes.get("metadata", {}), **more.pop("metadata", {})}
    return await _changed(runtime, schedule, {**changes, **more, "metadata": metadata})


def _more_changes(args: dict[str, Any], schedule: Schedule) -> dict[str, Any] | str:
    """``update_schedule``'s pause or resume (and why, the user's own), end and report, as a
    schedule's changes; what cannot be one, said back."""
    changes: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    if args.get("enabled") is not None:
        changes["enabled"] = bool(args["enabled"])
        metadata[PAUSED_BY] = None if changes["enabled"] else "the user paused it"
    if args.get("end_at") is not None:
        ends = _ending(args["end_at"], schedule.timezone)
        if isinstance(ends, str):
            return ends
        changes["end_at"] = ends
    if (report := args.get("report")) is not None:
        if report not in REPORTS:
            return f"report is one of {', '.join(REPORTS)}, not {report!r}."
        metadata[REPORT] = report
    return {**changes, "metadata": metadata}


async def _changed(runtime: Runtime, schedule: Schedule, changes: dict[str, Any]) -> Any:
    store = runtime.agent.harness.runs.schedules
    # the user's own change: touched now, failures cleared
    kept = {**changes.get("metadata", {}), TOUCHED: _now(), FAILURES: 0}
    if changes.get("timezone"):
        kept[ZONE] = changes["timezone"]
    changes = {**changes, "metadata": kept}
    try:
        updated = await store.update(
            schedule.schedule_id, ScheduleUpdate(**changes), tenant=runtime.tenant
        )
    except (ValidationError, ConflictError) as exc:
        return _refusal(exc, "That change was refused")
    return _shown(updated)


async def _cancel_schedule(args: dict[str, Any]) -> Any:
    runtime = _runtime()
    if str(args.get("id")).strip().lower() == "all":
        return await _cancel(runtime, await _mine(runtime), every=True)
    schedule = await _which(runtime, args, "cancel")
    if isinstance(schedule, str):
        return schedule
    if schedule.metadata.get(KEPT) == runtime.root().run_id:
        return KEPT_SAID.format(id=schedule.schedule_id)
    return await _cancel(runtime, [schedule], every=False)


async def _cancel(runtime: Runtime, these: list[Schedule], *, every: bool) -> str:
    """``these`` cancelled, by what the user's turn cancels do, however they are spelled and in
    whichever run of the turn's tree (the run itself, its sub-agents': :func:`_cancelled`): a
    cancel of one schedule is made at once only where it is the user's only one (:func:`_mine`
    at the call, with those the turn cancelled: it had no other); every other — all of them
    (``id`` 'all'), or one of several — asks the user first, a yes or no question naming what
    it cancels and how many the turn cancelled already: a cancelled schedule cannot be brought
    back. An approve is yes, a reject no (as :func:`_decided` reads one). A yes covers only
    what the question named: a further cancel of one asks again, and the model, told so after
    a yes to one with more left, is told how every one left goes with one question
    (:data:`SEVERAL`). A no keeps every schedule left, and the rest of the turn cancels none of
    them (:data:`KEPT`). Answered in their own words, in any language, nothing is cancelled or
    kept: the model reads the reply (:func:`_unpicked`). A run working for a fired run is
    offered no schedule tool (``Runtime.fired``): it never asks."""
    if not these:
        return "You have no schedules."
    done = _cancelled(runtime)
    left = len(these) if every else len(await _mine(runtime))
    if not every and left + len(done) == 1:
        return await _cancelled_now(runtime, these, every=False)
    if every:
        question = f"Cancel all {len(these)} of your schedules?"
        options = [Option(value=UPDATE, label=f"Cancel all {len(these)}"),
                   Option(value=NEITHER, label="Keep them")]  # fmt: skip
    else:
        question = f"Cancel this schedule? {_label(these[0])}."
        options = [Option(value=UPDATE, label="Cancel it"),
                   Option(value=NEITHER, label="Keep the rest")]  # fmt: skip
    if done:
        question += f" Already cancelled in this turn: {len(done)}."
    sure = await runtime.ask(question, options=options, expects=WORDS)
    yes, no = sure == UPDATE or sure is True, sure == NEITHER or sure is False
    if yes:
        said = await _cancelled_now(runtime, these, every=every)
        return said if every or left == 1 else f"{said} {SEVERAL}"
    if no:
        return await _kept(runtime, every=every)
    return _unpicked("Nothing cancelled", question, sure, these)


async def _kept(runtime: Runtime, *, every: bool) -> str:
    """Every schedule the user has left, kept for the rest of the turn (:data:`KEPT`: by the
    run the turn is, so its sub-agents' runs keep them too)."""
    store = runtime.agent.harness.runs.schedules
    turn = runtime.root().run_id
    for schedule in await _mine(runtime):
        if schedule.metadata.get(KEPT) != turn:
            await store.update(
                schedule.schedule_id,
                ScheduleUpdate(metadata={KEPT: turn}),
                tenant=runtime.tenant,
            )
    if every:
        return "Nothing cancelled: the user chose to keep them all."
    return (
        "Nothing cancelled: the user chose to keep it, and every schedule left is kept this turn."
    )


async def _cancelled_now(runtime: Runtime, these: list[Schedule], *, every: bool) -> str:
    """``these`` cancelled, their ids on the turn's record (:func:`_cancelled`) before the
    first await."""
    said = (
        f"Cancelled all {len(these)}: " + "; ".join(_label(s) for s in these)
        if every
        else f"Cancelled {these[0].schedule_id}: {these[0].metadata[TASK]['task']}."
    )
    _cancelled(runtime).extend(s.schedule_id for s in these)
    store = runtime.agent.harness.runs.schedules
    for schedule in these:
        await store.delete(schedule.schedule_id, tenant=runtime.tenant)
    return said


def _cancelled(runtime: Runtime) -> list[str]:
    """What the user's turn cancelled: the schedule ids kept on the journal of the run the turn
    is (``Journal.cancelled``, ``Runtime.root``), for every run of its tree — saved with that
    journal, so a turn resumed with the user's answer, in this process or another, asks the
    same question. A journal that keeps none yet starts its record here: empty, or — one saved
    before the record was kept — with every ``cancel_schedule`` call on the trajectory of the
    run and of the turn's run, by the id it was called with: one that cancelled nothing counts
    too, so the next cancel asks rather than going ahead unasked."""
    root = runtime.root()
    journal = root.replay.journal
    if journal.cancelled is None:
        runs = dict.fromkeys([root, runtime])  # each trajectory once
        journal.cancelled = [
            str(call.args.get("id"))
            for run in runs
            for call, outcome in run.replay.journal.trajectory
            if call.tool == "cancel_schedule" and outcome.status is ToolStatus.OK
        ]
    return journal.cancelled


_RUN: Final = {
    "schedule_task": _schedule_task,
    "list_schedules": _list_schedules,
    "update_schedule": _update_schedule,
    "cancel_schedule": _cancel_schedule,
}


# --------------------------------------------------------------------------- helpers


def _runtime() -> Runtime:
    runtime = current()
    assert runtime is not None  # the bridge runs a tool inside a run
    return runtime


def _input(task: str, condition: str | None) -> str:
    """What each fired run is asked."""
    said = f"Scheduled task: {task}"
    if condition is None:
        return said
    return (
        f"{said}\nReport only if this holds: {condition}. If it does not, reply exactly "
        f"{NO_REPORT} and nothing else."
    )


async def limits(runtime: Runtime) -> ScheduleLimits:
    """The limits in force for the run's user (:func:`_given`), the least time between runs
    no less than the run store's floor (:func:`_service_floor`)."""
    held = await _given(runtime)
    least = max(float(held.min_interval or 0), await _service_floor(runtime))
    return dataclasses.replace(held, min_interval=least)


async def _given(runtime: Runtime) -> ScheduleLimits:
    """The run's user's limits: each field the hook's (``Harness(schedule_limits=)``), else
    the settings' ``schedule_<field>``: none left ``None``."""
    settings, hook = runtime.agent.harness.settings, runtime.agent.harness.schedule_limits
    own = (
        await hook(runtime.user, runtime.tenant) if hook is not None else None
    ) or ScheduleLimits()
    return ScheduleLimits(
        **{
            f.name: getattr(settings, f"schedule_{f.name}")
            if getattr(own, f.name) is None
            else getattr(own, f.name)
            for f in dataclasses.fields(ScheduleLimits)
        }
    )


async def _service_floor(runtime: Runtime) -> float:
    """agent-runs' own least time between a schedule's runs (``schedules.policy``), read at
    most once a :data:`FLOOR_KEPT` per tenant: 0 where the store says none (``LocalRuns``) or
    it cannot be read now (its own refusal, said in words, still applies)."""
    harness = runtime.agent.harness
    kept = harness.schedule_floors.get(runtime.tenant)
    now = time_module.monotonic()
    if kept is not None and now - kept[1] < FLOOR_KEPT:
        return kept[0]
    policy = getattr(harness.runs.schedules, "policy", None)
    floor = 0.0
    if policy is not None:
        try:
            floor = float((await policy(tenant=runtime.tenant)).min_interval_seconds)
        except Exception:
            log.warning("agent-runs' schedule policy not read", exc_info=True)
            return kept[0] if kept is not None else 0.0
    harness.schedule_floors[runtime.tenant] = (floor, now)
    return floor


def _refused(when: str, min_interval: float) -> str | None:
    """Why ``when`` cannot be a schedule's time, in a sentence; ``None`` when it can. A day of
    the month and a day of the week given both: cron runs on either (``croniter``'s and
    agent-runs' reading), so "the first Monday" written ``1-7 * 1`` would run on days 1 to 7
    and on every Monday — the model is told the one way to write it (``1#1``)."""
    if len(when.split()) != CRON_FIELDS or not croniter.is_valid(when):
        return (
            f"'{when}' is not a cron expression: write 5 fields (minute hour day-of-month month "
            "day-of-week), e.g. '0 9 * * *' for daily at 9:00."
        )
    day, weekday = when.split()[2], when.split()[4]
    if day not in ANY_DAY and weekday not in ANY_DAY:
        return (
            f"'{when}' runs on every day of the month it names and on every weekday it names "
            "(cron reads the two day fields as either), not only on days that are both. For a "
            "weekday of the month leave the day of the month '*' and write the weekday with "
            "'#': '0 9 * * 1#1' the first Monday, '0 9 * * 5#3' the third Friday. For days of "
            "the month alone leave the weekday '*'; for both, make two schedules."
        )
    cursor = croniter(when, _PROBE_FROM)
    times = [cursor.get_next(datetime) for _ in range(PROBES)]
    shortest = min((b - a).total_seconds() for a, b in pairwise(times))
    if shortest < min_interval:
        return (
            f"That runs every {_every(shortest)}, more often than every {_every(min_interval)}, "
            "the most often a schedule may run here: pick a longer gap."
        )
    return None


async def _mine(runtime: Runtime) -> list[Schedule]:
    """The run's user's schedules set in chat with this agent or one of its sub-agents
    (:func:`_agents`), newest made first across them all: the store filters one agent a
    listing, so one listing each, every page of it."""
    store, found = runtime.agent.harness.runs.schedules, []
    for agent_id in _agents(runtime):
        cursor = None
        while True:
            page = await store.list(
                agent_id=agent_id, on_behalf_of=runtime.user, cursor=cursor, tenant=runtime.tenant
            )
            found += [s for s in page.items if _theirs(runtime, s)]
            if (cursor := page.next_cursor) is None:
                break
    return sorted(found, key=lambda s: (s.created_at, s.schedule_id), reverse=True)


def _agents(runtime: Runtime) -> list[str]:
    """The agents whose schedules set in chat are the run's user's in this agent's chat: the
    agent, and the agents its sub-agents run as (``Agent.background_agents``) — a task in the
    background, and a wrapped sub-agent's call in the foreground, whose child run is that
    agent's (a Deep Agents sub-agent called in the foreground works in the agent's own run).
    Such a schedule stays its sub-agent's: its fires run the sub-agent. Bounded: the sub-agents
    are what the agent was built with (``ReAct(subagents=)``), none added by a user or a run,
    so a call lists the store once per agent of them and once for its own."""
    agent = runtime.agent
    return [agent.id, *agent.background_agents]


async def _own(runtime: Runtime, schedule_id: str) -> Schedule | None:
    found = await runtime.agent.harness.runs.schedules.get(schedule_id, tenant=runtime.tenant)
    return found if found is not None and _theirs(runtime, found) else None


def _theirs(runtime: Runtime, schedule: Schedule) -> bool:
    return (
        schedule.on_behalf_of == runtime.user
        and schedule.agent_id in _agents(runtime)
        and isinstance(schedule.metadata.get(TASK), dict)
    )


async def _which(runtime: Runtime, args: dict[str, Any], verb: str) -> Schedule | str:
    """The schedule a call names (``id``), or — the user's words fitting several (``ids``) —
    the one the user picks; a sentence when there is none, or when the answer picks none (a
    reject, an approve that names none, the user's own words: :func:`_unpicked`). A run
    resuming with an answer whose schedule went meanwhile never takes another for it: a pick
    gone is said to be gone when one is left; else, the question changed, what is left is
    asked about again."""
    ids = list(dict.fromkeys(str(i) for i in args.get("ids") or [] if i))
    ids = ids or [str(args.get("id") or "")]
    found = [s for i in ids if (s := await _own(runtime, i)) is not None]
    if not found:
        return f"No schedule {', '.join(ids)} of yours."
    if (taken := _unasked(runtime, ids, found)) is not None:
        return taken
    question = f"Which one should I {verb}?"
    picked = await runtime.ask(
        question,
        options=[Option(value=s.schedule_id, label=_label(s)) for s in found],
        expects=WORDS,
    )
    chosen = next((s for s in found if s.schedule_id == picked), None)
    return chosen or _unpicked(f"Nothing {_DONE[verb]}", question, picked, found)


def _unasked(runtime: Runtime, ids: list[str], found: list[Schedule]) -> Schedule | str | None:
    """What :func:`_which` takes without asking, when one of ``ids`` is ``found``: the one
    picked, named alone, or the only one of them there is; a sentence when the pick a resumed
    run was answered with went meanwhile. ``None``: the user is asked."""
    if len(found) != 1:
        return None
    gone = _picked(runtime, ids)
    if gone is not None and gone != found[0].schedule_id:
        return f"No schedule {gone} of yours now."
    if gone is not None or len(ids) == 1 or not runtime.replay.journal.answers:
        return found[0]
    return None


#: What a verb of :func:`_which` did to a schedule, as its sentence says it.
_DONE: Final = {"cancel": "cancelled", "change": "changed"}


def _unpicked(nothing: str, question: str, answer: Any, asked: list[Schedule]) -> str:
    """What the model reads when ``question`` was answered with none of its options: a reject
    (no pick), an approve that says none, or the user's own words, in any language, as
    written, with the ids of the schedules ``asked`` about, which the model acts on by id.
    Code reads nothing of the words."""
    if answer is False:
        return f"{nothing}: the user picked none of them."
    if answer is True:
        return f"{nothing}: the user approved without saying which."
    about = "; ".join(f"{s.schedule_id}: {_label(s)}" for s in asked)
    return _replied(nothing, question, answer, f"act on it by these ids: {about}.")


def _replied(nothing: str, question: str, answer: Any, then: str) -> str:
    """The user's own words given to the model as their reply to ``question`` (:data:`REPLIED`):
    the one shape of every schedule question's, ``then`` saying what the reply is for."""
    said = json.dumps(answer, ensure_ascii=False)
    return REPLIED.format(nothing=nothing, question=question, said=said, then=then)


def _picked(runtime: Runtime, ids: list[str]) -> str | None:
    """The one of ``ids`` this run's journal holds as a person's answer: the pick a resumed
    run's question was answered with (a first call has none)."""
    answers = runtime.replay.journal.answers.values()
    return next((a["answer"] for given in answers for a in given if a.get("answer") in ids), None)


def _same(schedule: Schedule, asked: dict[str, Any], when: str, zone: str) -> bool:
    """Whether ``asked`` at ``when`` is ``schedule`` again: the same thing — the schedule the
    model judged does the same thing (``alike``: the meaning, read by the model, never by code
    from the words), or the very words of its task — and what makes a schedule: its time,
    zone and once, the presence and figures of its condition, how it reports, its end."""
    theirs = schedule.metadata[TASK]

    def figures(condition: Any) -> tuple[bool, list[str]]:
        found = re.findall(r"(?<![\w-])\d+(?:\.\d+)?(?![\w-])", str(condition or ""))
        return condition is not None, found

    def words(task: Any) -> str:
        return " ".join(str(task).lower().split())

    return (
        (
            schedule.schedule_id == asked.get("alike")
            or words(theirs.get("task", "")) == words(asked["task"])
        )
        and schedule.cadence == when
        and schedule.timezone == zone
        and bool(theirs.get("once")) == asked["once"]
        and figures(theirs.get("condition")) == figures(asked["condition"])
        and str(schedule.metadata.get(REPORT) or REPORTS[0])
        == str(asked.get("report") or REPORTS[0])
        and getattr(schedule, "end_at", None) == asked.get("end")
    )


def _about(about: dict[str, Any]) -> dict[str, Any]:
    """The changes that make a schedule ``about``'s task and condition."""
    return {
        "name": about["task"][:200],
        "input": _input(about["task"], about["condition"]),
        "metadata": {TASK: about, REPORTED: False},
    }


#: The days of the week as a cron numbers them (0 and 7: Sunday), and their names' first three
#: letters, as a cron may name them.
_DAYS: Final = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
_DAY_NAMES: Final = {name[:3].lower(): n for n, name in enumerate(_DAYS)}
WEEKDAYS: Final = frozenset(range(1, 6))
WEEKEND: Final = frozenset({0, 6})
#: The days every month has: a day of the month after it is not in every month.
SHORTEST_MONTH: Final = 28
#: How a cron's day field says "any day" ("?" is croniter's and Quartz's "any" too).
ANY_DAY: Final = frozenset({"*", "?"})
#: A weekday of the month as a cron's day-of-week field writes it: ``1#2``, the second Monday.
_NTH: Final = re.compile(r"^(\w+)#([1-5])$")
_ORDINALS: Final = ("first", "second", "third", "fourth", "fifth")


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _day_number(field: str) -> int | None:
    """A day of the week as a cron writes it (0 to 7, or its name), as its number there."""
    if field.isdigit():
        return int(field) if int(field) <= len(_DAYS) else None
    return _DAY_NAMES.get(field.lower())


def _days_said(field: str) -> str | None:
    """A cron's day-of-week field in words ("every day", "every weekday (Monday to Friday)",
    "every Monday and Thursday"); ``None`` for a shape it does not say (a step, a ``#``, ``L``,
    a range across Sunday)."""
    if field == "*":
        return "every day"
    days: set[int] = set()
    for part in field.split(","):
        first, _, last = part.partition("-")
        start, end = _day_number(first), _day_number(last or first)
        if start is None or end is None or start > end:
            return None
        days |= {n % len(_DAYS) for n in range(start, end + 1)}  # 7 is Sunday too
    if days == set(range(len(_DAYS))):
        return "every day"
    if days == WEEKDAYS:
        return "every weekday (Monday to Friday)"
    if days == WEEKEND:
        return "every Saturday and Sunday"
    return "every " + _and([_DAYS[d] for d in sorted(days, key=lambda d: (d - 1) % 7)])


def _repeats(when: str) -> str | None:
    """How a repeating cron repeats, in words, with its times: "every day at 09:00", "every
    weekday (Monday to Friday) at 08:30", "every Monday and Thursday at 09:00 and 17:00", "on
    day 1 of every month at 07:00", "on the second Monday of every month at 09:00"; ``None`` for
    any other shape (a step, a month named, several weekdays of the month), which is said by its
    next runs alone."""
    fields = when.split()
    if len(fields) != CRON_FIELDS:
        return None
    # "?" is "any" in either day field, as "*"
    minute, hours, day, month, weekdays = (f if f != "?" else "*" for f in fields)
    times, days = _clock_said(minute, hours), _month_said(day, weekdays)
    return None if month != "*" or times is None or days is None else f"{days} at {times}"


def _clock_said(minute: str, hours: str) -> str | None:
    """A cron's minute and hour fields as the times of day they give ("09:00 and 17:00");
    ``None`` unless each is a number."""
    if not minute.isdigit() or not all(h.isdigit() for h in hours.split(",")):
        return None
    return _and([f"{h:02d}:{int(minute):02d}" for h in sorted({int(h) for h in hours.split(",")})])


def _month_said(day: str, weekdays: str) -> str | None:
    """The days a cron's two day fields give, in words: a weekday of the month ("on the second
    Monday of every month"), days of the week (:func:`_days_said`), or a day of the month;
    ``None`` for any other shape."""
    nth = _NTH.match(weekdays)
    if day == "*" and nth and (number := _day_number(nth[1])) is not None:
        weekday = _DAYS[number % len(_DAYS)]  # 7 is Sunday too
        return f"on the {_ORDINALS[int(nth[2]) - 1]} {weekday} of every month"
    if day == "*":
        return _days_said(weekdays)
    if weekdays == "*" and day.isdigit():
        some = " that has one" if int(day) > SHORTEST_MONTH else ""  # 29 to 31: not every month
        return f"on day {int(day)} of every month{some}"
    return None


def runs_said(
    when: str,
    zone: str,
    *,
    once: bool = False,
    after: datetime | None = None,
    now: datetime | None = None,
) -> str:
    """When a schedule runs, as the model and the user read it — never its cron, which stays
    inside (handoff 2.4): a one-time run by its day, date and hour in its zone; a repeating one
    by how it repeats, in words (:func:`_repeats`), and its next run — or, a shape not said in
    words, by its next two runs "and so on". Said by its next two dates alone, a daily check
    read as one that runs on those two days: models told users so, and one changed a daily
    schedule to run on those two dates only. A run today or tomorrow says which ("next today,
    Mon 14 Dec, 07:30"): told only its date at 07:00-07:59 that Monday, small models told users
    a daily check starts "tomorrow, Monday 14 December". Today and tomorrow are the user's, as
    the "It is now" line the same model is told says them (``now``: that line's time, in its
    zone, the user's or UTC, :func:`_now_told`; by default the cron's start in UTC), said only
    where the run's date in the schedule's zone is that same date in the user's: a run on
    "Mon 14 Dec, 09:00 (Asia/Kolkata)" is still Sunday in New York, and its date alone is said —
    told "today" against "It is now Sun 2026-12-13", models told a New York user "tomorrow".
    So the word can never contradict that line. A cron that does not parse is said as it is."""
    try:
        start = (after or snapshots.now()).astimezone(ZoneInfo(zone))
        cursor = croniter(when, start)
        first = cursor.get_next(datetime)
    except (ValueError, KeyError, ZoneInfoNotFoundError):
        return f"'{when}' ({zone})"
    year = start.year  # a date in another year says its year
    users = now or start.astimezone(UTC)

    def day(at: datetime) -> str:
        dated = f"{at:%a} {at.day} {at:%b}" + (f" {at.year}" if at.year != year else "")
        same = at.astimezone(users.tzinfo).date() == at.date()  # the user's date is the one said
        ahead = (at.date() - users.date()).days if same else -1
        relative = {0: "today, ", 1: "tomorrow, "}.get(ahead, "")
        return f"{relative}{dated}, {at:%H:%M}"

    if once:
        return f"next {day(first)} ({zone})"
    if (repeats := _repeats(when)) is not None:
        return f"{repeats} ({zone}), next {day(first)}"
    then = day(cursor.get_next(datetime))
    return f"repeating: next {day(first)}, then {then}, and so on ({zone})"


def _now_told() -> datetime | None:
    """The time the current run's model is told it is (``snapshots.today``): as its run started,
    in the user's zone, or UTC; ``None`` outside a run (:func:`runs_said`'s default)."""
    if (runtime := current()) is None:
        return None
    place = ZoneInfo(snapshots.zone(runtime) or "UTC")
    return (runtime.started_at or snapshots.now()).astimezone(place)


def _said(about: dict[str, Any], when: str, zone: str) -> str:
    runs = runs_said(when, zone, once=bool(about.get("once")), now=_now_told())
    said = f"{about.get('task')}, {runs}"
    return f"{said}, only when {about['condition']}" if about.get("condition") else said


def _label(schedule: Schedule) -> str:
    return _said(schedule.metadata[TASK], schedule.cadence, schedule.timezone)


def _shown(schedule: Schedule) -> dict[str, Any]:
    about = schedule.metadata[TASK]
    due = schedule.next_fire_at if schedule.enabled else None
    once = bool(about.get("once", False))
    runs = runs_said(schedule.cadence, schedule.timezone, once=once, now=_now_told())
    return {
        "id": schedule.schedule_id,
        "task": about["task"],
        "runs": runs if due else None,
        "timezone": schedule.timezone,
        "condition": about.get("condition"),
        "once": once,
        "status": "active" if schedule.enabled else "paused",
        # when it was made, as the harness says a time (to the second, in its zone)
        "created": snapshots.said_at(schedule.created_at, zone_of(schedule.timezone)),
        **_history(schedule),
    }


def _history(schedule: Schedule) -> dict[str, Any]:
    """What the schedule keeps of its runs: the last run (in its zone, or :data:`NOT_RUN`) and,
    where there is something, its failed runs in a row, why its last fire failed, and for a
    condition how it reports and whether it was reported (why a watch went quiet)."""
    said: dict[str, Any] = {}
    if (ends := getattr(schedule, "end_at", None)) is not None:
        said["ends"] = _ends_said(ends, schedule.timezone)
    if (at := schedule.last_fired_at) is not None:  # as list_runs says when a run started
        said["last_run"] = snapshots.said_at(at, zone_of(schedule.timezone))
    else:  # said, not left out: "when did it last run?" of one that never has is "not yet"
        said["last_run"] = NOT_RUN
    if failures := int(schedule.metadata.get(FAILURES) or 0):
        said["failed_runs_in_a_row"] = failures
    if schedule.consecutive_failures and schedule.last_error is not None:
        said["fire_error"] = _limit_said(schedule.last_error) or schedule.last_error.message
    if not schedule.enabled and (why := schedule.metadata.get(PAUSED_BY)):
        said["paused_because"] = str(why)
    if schedule.metadata[TASK].get("condition"):
        said["reports"] = str(schedule.metadata.get(REPORT) or REPORTS[0])
        said["reported"] = bool(schedule.metadata.get(REPORTED))
    return said


def _described(schedule: Schedule) -> str:
    shown = _shown(schedule)
    said = f"{shown['task']}, {shown['runs'] or 'paused'}"
    if shown["condition"]:
        said += f", reported only when {shown['condition']}"
    return f"{said}."
