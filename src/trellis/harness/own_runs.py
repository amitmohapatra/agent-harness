"""``list_runs``: the user's runs of this agent in any of their chats, in any state, and how each
stands — "what is running right now?", "did my report finish?", "did anything fail?" asked from
another chat, memory on or off. A built-in tool, offered where the schedule tools are and off
with them (``without=["schedules"]``; none in a run a chat schedule fired): the same adapters,
conditions, governance (a read: run, never asked) and journal (``schedules.schedule_tools``).

* **A run's facts, not what was said.** That a run ran, in which chat, when it started and
  ended, how it ended, why it failed, how long it worked and what it waits on are the run
  store's, and are given. What was said in a chat — an answer's text, any output, a call's
  arguments or results, anything of the conversation beyond the first words that name the run
  — is memory's, and is never given here.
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

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from trellis.contracts import InterruptDecision, RunRecord, RunStatus, ToolSpec
from trellis.harness import snapshots
from trellis.harness.conversation import BACKGROUND, TASK_THREAD, text_of
from trellis.harness.history import notification_in
from trellis.harness.identity import run_user
from trellis.harness.runs import ERROR_SAID
from trellis.harness.runtime import Runtime, current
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
WORDS: Final = 160
#: What it says with none of the user's runs.
NO_RUNS: Final = "You have no runs here."
NONE_SO: Final = "You have no {status} runs."
#: The count of open runs with none open.
NONE_OPEN: Final = "nothing running or waiting"
#: The run metadata keys a schedule's firing sets (``ScheduleSpec.run_start``).
SCHEDULE_ID: Final = "schedule_id"
SCHEDULE_NAME: Final = "schedule_name"
#: The order the runs are said in.
ORDER: Final = "by when each started, newest first"
#: What a page says it leaves out: older runs of a kind ("ended", or the status asked); or,
#: when the open runs fill it, every ended run and any open run past it (``open`` counts them
#: all).
MORE: Final = "Older {what} runs are not listed; a status narrows the list."
MORE_OPEN: Final = (
    "Only runs not yet ended are listed, the newest started {page}; a status lists ended ones."
)
#: What a call says that reached its bound.
LOOKED_SAID: Final = "Only your {count} newest runs were looked at: an older one may be left out."

SPEC: Final = ToolSpec(
    name=LIST_RUNS,
    description="The user's runs in any of their chats and how each stands (running, waiting "
    "and on what, done, failed and why); not what was said in them.",
    input_schema={
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": list(STATUSES)},
        },
        "required": [],
    },
    source="local",
    side_effects="read",
)


def runs_tools() -> list[Tool]:
    """The tool, of the schedule tools' feature: offered and turned off with them."""
    return [Tool(SPEC, _list_runs, feature="schedules", confined=True)]


async def _list_runs(args: dict[str, Any]) -> Any:
    runtime = current()
    assert runtime is not None  # the bridge runs a tool inside a run
    status = args.get("status") or None
    if status is not None and status not in STATUSES:
        return f"status is one of {', '.join(STATUSES)}, not {status!r}."
    reader = _Reader(runtime)
    if status is None:
        await reader.everything()
    else:
        for each in STATUSES[status]:
            await reader.listed(each, keep=PAGE + 1)
    if not reader.found:
        none = NONE_SO.format(status=status) if status else NO_RUNS
        return f"{none} {_looked()}" if reader.bounded else none
    page, more = reader.page(status)
    said: dict[str, Any] = {}
    if reader.open_whole:  # every open run was read: their count is exact
        said["open"] = _open_count(reader.found)
    said["order"] = ORDER
    at_work = _at_work(runtime)
    said["runs"] = [_shown(runtime, r, at_work) for r in page]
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

    def page(self, status: str | None) -> tuple[list[RunRecord], str | None]:
        """The runs said, newest started first — the open ones (the newest started
        :data:`PAGE`), then the newest started ended ones the room left takes — and what the
        page leaves out, said only as far as it is known."""
        opened, ended = self.found[: self.opened], self.found[self.opened :]
        shown = _newest(opened)[:PAGE]
        room = PAGE - len(shown)
        page = _newest(shown + _newest(ended)[:room])
        if len(opened) >= PAGE:  # the open ones fill the page: no ended run was read
            return page, MORE_OPEN.format(page=PAGE)
        if len(ended) > room:
            return page, MORE.format(what=status or "ended")
        return page, _looked() if self.bounded else None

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
        for agent_id, top_level in _listings(self.runtime):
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
            if record is not None and _whose(runtime, record):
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


def _listings(runtime: Runtime) -> list[tuple[str, bool]]:
    """What a call lists of the user's runs, by agent and whether only top-level runs: the
    agent's own no other run started, then each agent it starts in the background, whose runs
    hold the tasks it started (its calls in the foreground among them, not read:
    :meth:`_Reader._skipped`)."""
    agent = runtime.agent
    return [(agent.id, True), *((helper, False) for helper in agent.background_agents)]


def _whose(runtime: Runtime, record: RunRecord) -> bool:
    """Whether ``record`` is the asking user's, of their tenant (``identity.run_user``: whom the
    listing asked the store for, checked again), and a run of this agent no other run started,
    or a background task it started (:func:`_task`)."""
    own = record.agent_id == runtime.agent.id and record.parent_run_id is None
    return (
        record.tenant_id == runtime.tenant
        and run_user(record) == runtime.user
        and (own or _task(runtime, record) is not None)
    )


def _task(runtime: Runtime, record: RunRecord) -> Mapping[str, Any] | None:
    """Where the background task ``record`` came from (its :data:`BACKGROUND`: the sub-agent's
    name, the chat), when this agent started it; ``None`` for any other run."""
    origin = record.metadata.get(BACKGROUND)
    started = isinstance(origin, Mapping) and origin.get("agent") == runtime.agent.id
    return origin if started else None


def _shown(runtime: Runtime, record: RunRecord, at_work: Mapping[str, Runtime]) -> dict[str, Any]:
    """One run as the tool says it: what it is, how it stands, how far along (``at_work``: the
    attempts under way in this process, :func:`_at_work`) or how it ended; a background task,
    its name and the chat it was started in, not what it was asked."""
    task = _task(runtime, record)
    chat = record.thread_id if task is None else task.get("thread")
    return {
        "id": record.run_id,
        "started": snapshots.said_at(record.created_at, snapshots.zone(runtime)),
        "chat": chat,
        **({"this_chat": True} if chat == runtime.thread else {}),
        "status": SAID[record.status],
        **(
            {"asked": _words(_question(record.input))}
            if task is None
            else {"background_task": task.get("name")}
        ),
        **_waiting(record),
        **_active(runtime, record),
        **_ended(runtime, record),
        **_cancelled(record),
        **_scheduled(record),
        **_progress(at_work, record.run_id),
    }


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


def _question(input: Any) -> str:
    """What the user asked the run (a notification's own text)."""
    told = notification_in(input)
    return told.content if told is not None else text_of(input)


def _words(text: str) -> str:
    return text if len(text) <= WORDS else f"{text[: WORDS - 1]}…"
