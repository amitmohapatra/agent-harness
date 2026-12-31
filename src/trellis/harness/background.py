"""Background tasks with no server to host: a sub-agent's run that goes on after the turn that
started it replied, while the chat takes new messages, its outcome brought back to the chat —
the harness's own, for ``ReAct``'s sub-agents (``bridges.background_tasks.BackgroundTasks``),
in the shape of Deep Agents' async sub-agents, whose tools, task record and notification it
keeps: the model sees one interface, governed one way (``task_tools``), whether a task runs on
a server (``AsyncSubAgent``) or here.

* **The task** is a child run of the turn that started it (``Agent._start``, its parent the
  turn: its tenant, user, documents and what it is without), on a conversation of its own (a
  thread of its own, whose id is Deep Agents' ``task_id`` and ``thread_id``), its metadata
  naming it (:data:`BACKGROUND`: the sub-agent's name, and the agent and chat that started
  it). Its attempts run in this process, apart from the turn (:class:`Tasks`), through the
  pipeline as any run's — its tool calls governed, recorded under its run, its budget and time
  its agent's — and held in the run store meanwhile (``holding``): a server killed with it
  leaves a run the store ends (``holder_lost``), the harness closing cuts it off
  (:data:`CUT_OFF`), and cancelling the turn cancels it (``children.end_children``:
  :meth:`Tasks.stop` ends its attempt here); cancelled on
  another replica, its hold here is refused and its attempt stops (``Harness._lost``). Its
  record is the run store's, so a check, the list, an update or a cancel reads it from any
  replica.
* **Its record** in the agent's state is Deep Agents' ``AsyncTask`` (:func:`task_of`): its id,
  the sub-agent's name, its thread, its latest run, a status (:data:`STATUS`, from the run's)
  and three times — kept from turn to turn as Deep Agents' list is
  (``adapters.langgraph.CARRIED``).
* **Its outcome** — ended, or waiting for a person — comes back as Deep Agents' notification
  (:func:`update_of`, :func:`content`): a user-role message the user did not type, marked with
  langchain-core's notification metadata (source :data:`SOURCE`, its data the ``TaskEvent``).
  It reaches the conversation at its next model call, or its next turn, as Deep Agents' pull
  does; and, while the chat is idle, by a turn of the chat's own (:func:`notify`): a run of the
  agent in the chat's thread, its input the notification (:data:`NOTIFIED` in its metadata),
  which the chat's thread stream delivers as it delivers a scheduled run's
  (``agui.threads``). One that a turn of the conversation already gave the model is quiet
  (:func:`stale`): not delivered again.
* **A question it asks** (an approval, an answer) pauses its run; the harness asks it through
  the chat as soon as it knows (:func:`ask`, ``Offered.asked``) — a turn of the chat's own when
  it is idle, the next turn at its start, a turn at work before its next model call — once
  (:func:`asked_elsewhere`), in a run a person reads, as a sub-agent's question is asked
  through its parent; the answer resumes the task where the answer reached (:func:`answered`),
  on any replica; the turn that handed the answer on tells its model so (:data:`HANDED_STEP`),
  and what was asked and answered is told with the task (:func:`asked_of`).
* **Follow-ups** (``update_async_task``) are a new run of the task's conversation, in the mode
  Deep Agents' ``update_strategy`` names: ``interrupt`` cancels the run at work and starts
  the follow-up (``conversation.Mode.INTERRUPT``), ``enqueue`` waits for it (``Mode.QUEUE``).
  The follow-up is a child run of the turn and a turn of the task's conversation
  (``conversation.a_turn``): it is given that conversation's earlier turns — what the task did
  so far, none of the chat's — and continues the session the task's last turn ended in, as a
  chat's turn does (``pipeline._continued_session``: Claude Code's on any server, Kimi Code's
  where it ran). It is the task's run from then on (``replaced_run_ids``: a record of a run it
  replaced never stands over it, :func:`successor`). A task that waits for a person takes none
  (:data:`WAITS`): the person's question is never thrown away; nor does one the turn handed a
  person's answer to (:data:`HANDED`): the answer is acted on.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import html
import json
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, cast

from trellis.contracts import (
    AgentError,
    ErrorCategory,
    Interrupt,
    InterruptDecision,
    InterruptResolution,
    RunRecord,
    RunStatus,
    new_id,
    safe_id,
    stable_id,
)
from trellis.harness import admission, children, stopping, task_tools
from trellis.harness.adapters.base import BACKGROUND_ATTRIBUTE
from trellis.harness.adapters.langgraph import ASKED
from trellis.harness.asking import asked_by
from trellis.harness.bounded import LRU, MAXSIZE
from trellis.harness.conversation import BACKGROUND, INTERRUPTED, TASK_THREAD, Mode
from trellis.harness.frontend import FRONTEND
from trellis.harness.identity import conversation_key, queued_with, run_user
from trellis.harness.journal import Journal
from trellis.harness.own_runs import OPEN

if TYPE_CHECKING:
    from trellis.harness.agent import Agent
    from trellis.harness.runtime import Runtime

log = logging.getLogger("trellis.harness")

#: The metadata key of a notification run (:func:`notify`): the ``TaskEvent`` it delivers, and
#: the server whose start made it (``by``: its holds' name), the one that runs it.
NOTIFIED: Final = "trellis_notified"
#: The key of a task run's :data:`BACKGROUND` naming the engine each agent of its harness was on
#: as it began: what the chat's turn that asks its question knows of it (``Journal.engines``),
#: with no read of its journal.
ENGINES: Final = "engines"
#: The key of a waiting task's question naming the engines, by agent, its run and its sub-agents'
#: were on when they are not those it began with: it went on through a change of engine.
WENT_ON: Final = "trellis_engines"
#: A task's status by its run's (Deep Agents' words: ``pending`` not started yet, ``waiting``
#: for a person).
STATUS: Final[Mapping[RunStatus, str]] = {
    RunStatus.QUEUED: "pending",
    RunStatus.RUNNING: "running",
    RunStatus.PAUSED: "waiting",
    RunStatus.SUCCESS: "success",
    RunStatus.PARTIAL: "success",
    RunStatus.ERROR: "error",
    RunStatus.TIMEOUT: "timeout",
    RunStatus.CANCELLED: "cancelled",
    RunStatus.REJECTED: "error",  # refused (its policy, a rule): it failed, as Deep Agents says
}
#: The statuses that can still change: what a pull reads again.
UNFINISHED: Final = frozenset(task_tools.UNFINISHED)
#: What every notification says first (Deep Agents' words): not the user's message.
NOTE: Final = (
    "An async subagent task you started has an update. This is not a message from the user: "
    "don't treat it as their answer to any question."
)
#: The step a notification of a question answered in the turn says next (:data:`NEXT`): the
#: answer was handed to the task (``Offered.asked``).
HANDED_STEP: Final = "handed"
#: What a notification says to do next, by the task's status (or its ``step``).
NEXT: Final[Mapping[str, str]] = {
    "success": "Use the result to continue; report back to the user if they're waiting on it.",
    "error": "Use `check_async_task` for details, then decide whether to retry, try another "
    "approach, or tell the user.",
    "timeout": "The task ran too long and was stopped. Decide whether to retry with a smaller "
    "task, or tell the user.",
    "cancelled": "The task's run was cancelled before it finished, outside your tools. Decide "
    "whether to start it again, or tell the user.",
    "waiting": "The subagent waits for the user: its question is asked in this chat, and you "
    "can't answer or approve it for them. Keep working; once they answer, it goes on.",
    HANDED_STEP: "This update is not the user's message, but it tells of their real answer: the "
    "harness asked the user the subagent's question in this chat (you did not see it: it was "
    "shown to them directly), and their answer was handed to the task, which goes on with it. "
    "Nothing needs passing on; don't send the answer with `update_async_task`. Use "
    "`check_async_task` to see how it goes, or wait for its result.",
}
#: :data:`NEXT` in a run nobody reads (``Runtime.attended``: no front end), which asks nothing:
#: a task's question is not asked there.
UNATTENDED: Final[Mapping[str, str]] = {
    **NEXT,
    "waiting": "The subagent waits for the user's answer to its question. Nobody reads this "
    "run, so it is not asked here, and you can't answer or approve it for them: say that it "
    "waits for the user.",
}
#: What ``update_async_task`` answers for a task the turn handed a person's answer to: the turn
#: has no newer instruction from the user for it (``handed_in``: the run that handed it on).
HANDED: Final = (
    'Not sent: the user\'s answer to "{question}" was handed to task {task_id} in this turn, and '
    "the task is acting on it. Check it with `check_async_task`; it takes new instructions in a "
    "later turn."
)
#: What ``update_async_task`` answers for a task that waits for a person: its question is never
#: thrown away by new instructions (the person answers it, in this chat).
WAITS: Final = (
    'Not sent: task {task_id} waits for the user\'s answer to "{question}". The user is asked '
    "in this chat; the task takes new instructions once that is answered. Use "
    "`cancel_async_task` to stop it instead."
)
#: The longest result a notification carries (Deep Agents' bound: a large tool result's).
RESULT_CHARS: Final = 4 * 20_000
#: What a failed task's notification says of it: the details are ``check_async_task``'s.
FAILED: Final = "The subagent failed."
#: Why a task at work in this process ended when the harness closed first.
CUT_OFF: Final = "its work in the background was cut off: the harness closed before it ended"
#: The error code of a task cut off.
UNFINISHED_CODE: Final = "BackgroundUnfinished"
#: The most attempts at work in one process (:class:`Tasks`): past it a start is refused
#: (:data:`NO_ROOM`), an idle chat's outcome waits for the conversation's next turn, and an
#: answer waits to be asked for again.
AT_WORK: Final = MAXSIZE
#: How long the harness's close waits for the starts under way here (:meth:`Tasks.placed`: a
#: run the store may have made, not yet at work) before it cuts off what is at work.
STARTS_SECONDS: Final = 10.0
#: How many times in a row a task's outcome, told by a turn of the chat's own (:func:`notify`),
#: may start or update a task with no message of the user's between: past it the chain ends
#: (:data:`CHAINED`).
CHAIN: Final = 3
#: What a start or an update answers when it is not admitted (:func:`start`): too many
#: unfinished tasks in the chat, a chain of outcomes past :data:`CHAIN`, no room in the process.
TOO_MANY: Final = (
    "Not started: this chat has {count} background tasks unfinished, the most at once "
    "({limit}). Wait for one to end, or cancel one that is no longer needed, then start it again."
)
CHAINED: Final = (
    "Not started: the results of background tasks have started or updated a task {limit} "
    "times in a row with no message from the user between. Tell the user what was found; "
    "their next message can start more."
)
NO_ROOM: Final = (
    "Not started: this server has no room for more background work right now. Do the work "
    "with the subagent directly, or try again later."
)
#: The newest open runs of a chat of each status read to tell whether it is idle
#: (:func:`idle`), and the newest runs of a task's conversation to find the follow-up that
#: replaced its run (:func:`successor`).
IDLE_RUNS: Final = 5
#: The most pages of a chat's paused turns listed to find where a task's question was asked
#: (:func:`asked_elsewhere`): the user's own, far more than a chat has waiting at once.
ASKED_PAGES: Final = 4
#: The most runs a task's record names as replaced by follow-ups (``replaced_run_ids``).
REPLACED: Final = 10


def now() -> str:
    """The time now, as Deep Agents' task records keep it (seconds, UTC)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def status_of(record: RunRecord) -> str:
    """The task status of the run ``record`` is."""
    return STATUS[record.status]


def task_of(record: RunRecord, name: str) -> dict[str, Any]:
    """The task record (Deep Agents' ``AsyncTask``) of a task whose run is ``record``."""
    at = now()
    return {
        "task_id": record.thread_id,
        "agent_name": name,
        "thread_id": record.thread_id,
        "run_id": record.run_id,
        "status": status_of(record),
        "created_at": at,
        "last_checked_at": at,
        "last_updated_at": at,
    }


def observed(task: Mapping[str, Any], record: RunRecord) -> dict[str, Any]:
    """``task`` as its run ``record`` says it is now."""
    return moved(task, run_id=record.run_id, status=status_of(record))


def moved(task: Mapping[str, Any], *, run_id: str, status: str) -> dict[str, Any]:
    """``task`` read now, on the run ``run_id`` with ``status`` (Deep Agents' ``_observed``):
    checked now, and updated now when either differs from what its record said."""
    at = now()
    changed = status != task["status"] or run_id != task["run_id"]
    return {
        **task,
        "run_id": run_id,
        "status": status,
        "last_checked_at": at,
        "last_updated_at": at if changed else task["last_updated_at"],
    }


def result_of(
    task: Mapping[str, Any], record: RunRecord, asked: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """What ``check_async_task`` answers (Deep Agents' check result): the status and the thread,
    and the answer of a task that succeeded, the error of one that failed, the question of one
    that waits; and the questions a person answered for its run (``asked``: :func:`asked_of`),
    when there are any."""
    status = status_of(record)
    found: dict[str, Any] = {"status": status, "thread_id": task["thread_id"]}
    found |= {"asked": asked} if asked else {}
    if status == "success":
        found["result"] = _text(record.output)
    elif status in ("error", "timeout"):
        found["error"] = record.error.message if record.error is not None else FAILED
    elif status == "waiting":
        found["interrupts"] = _interrupts(record)
        found["note"] = NEXT["waiting"]
    return found


def update_of(
    task: Mapping[str, Any], record: RunRecord, asked: list[dict[str, Any]] | None = None
) -> dict[str, Any] | None:
    """The notification of an outcome the task reached (Deep Agents' ``TaskEvent`` and what the
    model reads of it: the result, a failure, the question, and the questions a person answered
    for its run, ``asked``); ``None`` while it works."""
    status = status_of(record)
    if status in ("pending", "running"):
        return None
    update: dict[str, Any] = {**event_of(task, record)}
    update |= {"asked": asked} if asked else {}
    if status == "success":
        update["result"] = _text(record.output)
    elif status == "error":
        update["error"] = FAILED
    elif status == "waiting":
        update["interrupts"] = _interrupts(record)
    return update


def event_of(task: Mapping[str, Any], record: RunRecord) -> dict[str, Any]:
    """The ``TaskEvent`` of ``record``'s run of ``task``."""
    return {
        "task_id": task["task_id"],
        "agent_name": task["agent_name"],
        "status": status_of(record),
        "run_id": record.run_id,
    }


def content(update: Mapping[str, Any], steps: Mapping[str, str] = NEXT) -> list[dict[str, Any]]:
    """A task update as the model reads it, block by block, in Deep Agents' notification's
    shape: the note, the task's header, its result or details, and what to do next (``steps``,
    by status) — the sub-agent's words escaped, so they cannot close the tags and pose as the
    system."""
    header = (
        f"<task-notification>\n<task-id>{_escape(update['task_id'])}</task-id>\n"
        f"<agent-name>{_escape(update['agent_name'])}</agent-name>\n"
        f"<status>{_escape(update['status'])}</status>\n"
    )
    blocks = [_block(f"{NOTE}\n"), _block(header)]
    if "result" in update:
        said = _escape(_clip(str(update["result"])))
        blocks += [_block("<result>\n"), _block(said), _block("\n</result>\n")]
    details = {key: update[key] for key in ("error", "interrupts", "asked") if key in update}
    if details:
        said = _escape(_clip(json.dumps(details, default=str)))
        blocks.append(_block(f"<details>{said}</details>\n"))
    step = update.get("step", update["status"])
    blocks.append(_block(f"</task-notification>\n{steps[step]}"))
    return blocks


def _block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _escape(text: str) -> str:
    return html.escape(str(text), quote=False)


def _clip(text: str) -> str:
    if len(text) <= RESULT_CHARS:
        return text
    return text[:RESULT_CHARS] + "\n... [cut off; use `check_async_task` for the full details]"


def _text(output: Any) -> str:
    if output is None:
        return "(completed with no output)"
    return output if isinstance(output, str) else json.dumps(output, default=str)


async def asked_of(runs: Any, record: RunRecord) -> list[dict[str, Any]]:
    """The questions a person answered for the run ``record`` — what was asked, what was
    answered and when, from its recorded answers (``runs.resolutions``) — none read when it
    was never answered (no ``last_resolution``); never who answered."""
    if record.last_resolution is None:
        return []
    page = await runs.resolutions(record.run_id, tenant=record.tenant_id)
    return [_answered_entry(entry) for entry in page.items]


def _answered_entry(entry: Any) -> dict[str, Any]:
    resolution = entry.resolution
    decision = resolution.decision
    answer = resolution.answer if decision is InterruptDecision.ANSWER else decision.value.lower()
    return {
        "question": entry.interrupt.question,
        "answer": answer,
        "answered_at": resolution.resolved_at.isoformat(),
    }


def _interrupts(record: RunRecord) -> list[dict[str, Any]]:
    asked = record.awaiting
    if asked is None:
        return []
    return [{"id": asked.interrupt_id, "value": asked.question}]


def notification(update: Mapping[str, Any], *, attended: bool = True) -> Any:
    """A task update as the message the model is given: a LangChain ``HumanMessage`` of its
    :func:`content`, marked with langchain-core's notification metadata — source
    ``task_tools.SOURCE``, its data the ``TaskEvent`` — as Deep Agents' notification is. In a
    run nobody reads (``attended`` false) it says what to do next as :data:`UNATTENDED` does:
    a question is not asked there."""
    from langchain_core.messages import (  # noqa: PLC0415 - LangChain, an extra's
        HumanMessage,
        add_notification_metadata,
    )

    event = {k: update[k] for k in ("task_id", "agent_name", "status", "run_id")}
    return add_notification_metadata(
        HumanMessage(content=cast(Any, content(update, NEXT if attended else UNATTENDED))),
        source=task_tools.SOURCE,
        data=event,
    )


def input_of(update: Mapping[str, Any], *, attended: bool = True) -> list[dict[str, Any]]:
    """A notification run's input (:func:`notify`): the :func:`notification` as JSON, marked as
    the run's question although the user did not type it (``adapters.langgraph.ASKED``);
    ``attended``: whether a person reads the run (the chat had a front end)."""
    message = notification(update, attended=attended)
    return [
        {
            "role": "user",
            "content": message.content,
            "additional_kwargs": message.additional_kwargs,
            "response_metadata": {ASKED: True},
        }
    ]


# --------------------------------------------------------------------------- its runs
class Tasks:
    """The background tasks' attempts at work in this process (``Harness.background``): each
    apart from the turn that started it (a context of its own: the turn is not its parent
    there), held in the run store by its attempt (``pipeline.attempt``)."""

    def __init__(self) -> None:
        self._at_work: dict[str, asyncio.Task[None]] = {}
        self._agents: dict[str, Agent] = {}
        #: the record each attempt at work was given (its tenant, the status it began from)
        self._records: dict[str, RunRecord] = {}
        #: the runs a place is kept for while their caller starts them (:meth:`placed`)
        self._coming: set[str] = set()
        #: set when none is (:meth:`aclose` waits for it)
        self._none_coming = asyncio.Event()
        self._none_coming.set()
        #: the harness is closing: no place is given any more
        self._closed = False
        #: how the task runs whose attempt ended here ended: their final records
        self._ended: LRU[str, RunRecord] = LRU()

    def ended(self, run_id: str) -> RunRecord | None:
        """The final record of the run ``run_id``, when its attempt ended here: what no read
        of the run store needs to ask again."""
        return self._ended.get(run_id)

    def at_work(self, run_id: str) -> bool:
        return run_id in self._at_work or run_id in self._coming

    @contextlib.contextmanager
    def placed(self, run_id: str) -> Iterator[bool]:
        """A place among the attempts at work here — :data:`AT_WORK` at most — kept for the
        run ``run_id`` while its caller starts it: whether it has one (its earlier attempt's,
        or a free one, taken now and given back when the caller is done: an attempt begun
        meanwhile keeps its own)."""
        held = self.at_work(run_id)
        free = not self._closed and (held or len(self._at_work) + len(self._coming) < AT_WORK)
        took = free and not held
        if took:
            self._coming.add(run_id)
            self._none_coming.clear()
        try:
            yield free
        finally:
            if took:
                self._coming.discard(run_id)
                if not self._coming:
                    self._none_coming.set()

    def run(
        self,
        agent: Agent,
        record: RunRecord,
        *,
        then: Callable[[RunRecord], Awaitable[None]] | None = None,
        journal: Journal | None = None,
        resolution: InterruptResolution | None = None,
        mode: Mode = Mode.QUEUE,
    ) -> None:
        """The next attempt of ``record``'s run, under way here from now; ``then`` is told how
        it left the run (ended or paused)."""
        work = self._work(
            agent, record, then=then, journal=journal, resolution=resolution, mode=mode
        )
        task = asyncio.get_running_loop().create_task(work, context=contextvars.Context())
        self._at_work[record.run_id] = task
        self._agents[record.run_id] = agent
        self._records[record.run_id] = record
        task.add_done_callback(lambda _: self._done(record.run_id, task))

    def _done(self, run_id: str, task: asyncio.Task[None]) -> None:
        # the run's next attempt may be at work already (the person answered while this one
        # still handed its outcome on): only this attempt is forgotten
        if self._at_work.get(run_id) is task:
            del self._at_work[run_id]
            del self._agents[run_id]
            del self._records[run_id]

    async def _work(
        self,
        agent: Agent,
        record: RunRecord,
        *,
        then: Callable[[RunRecord], Awaitable[None]] | None,
        journal: Journal | None,
        resolution: InterruptResolution | None,
        mode: Mode,
    ) -> None:
        from trellis.harness import pipeline  # noqa: PLC0415 - it imports this module

        runs, tenant = agent.harness.runs, record.tenant_id
        try:
            await pipeline.attempt(
                agent, record, record.input, journal=journal, resolution=resolution, mode=mode
            )
        except Exception:
            log.exception("background task %s", record.run_id)
        if then is None:
            return
        try:  # the read too: a run store that fails here must not end this task unheard
            found = await runs.get(record.run_id, tenant=tenant)
            if found is not None and found.final:
                self._ended[record.run_id] = found
            if found is not None and (found.final or found.status is RunStatus.PAUSED):
                await then(found)
        except Exception:
            log.exception("background task %s: its outcome not delivered", record.run_id)

    def stop(self, run_id: str, reason: str) -> None:
        """What this process does for the task's run ``run_id`` stopped, when it is at work
        here, as any run's is (``Agent.stop``): its attempt under way stops (its run is ended
        in the store already, or ends ``CANCELLED`` with ``reason``), and one waiting its turn
        behind the task's earlier run leaves the line now, not once that run does."""
        agent = self._agents.get(run_id)
        if agent is not None:
            agent.stop(run_id, reason)

    async def aclose(self) -> None:
        """The harness closes: each task still at work is cut off — its run ended ``ERROR``
        (:data:`CUT_OFF`), its attempt stopped. A start under way here (:meth:`placed`) is
        waited for first, :data:`STARTS_SECONDS` at most, so a run the store made as the close
        began is cut off too, never left ``RUNNING`` with nobody at work on it until its hold
        lapses; no place is given after."""
        self._closed = True
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(STARTS_SECONDS):
                await self._none_coming.wait()
        error = AgentError(code=UNFINISHED_CODE, category=ErrorCategory.DEPENDENCY, message=CUT_OFF)
        for run_id, task in list(self._at_work.items()):
            agent, record = self._agents[run_id], self._records[run_id]
            runtime = agent.running.get(run_id)
            # at work, or given here RUNNING and its attempt not begun (a run the store made
            # for it): ended as cut off; one handed on to resume keeps its state
            if runtime is not None or record.status is RunStatus.RUNNING:
                tenant = runtime.tenant if runtime is not None else record.tenant_id
                await stopping.unless_ended(  # (or it ended meanwhile)
                    agent.harness.runs.finish(run_id, RunStatus.ERROR, error=error, tenant=tenant)
                )
            task.cancel()
        await asyncio.gather(*self._at_work.values(), return_exceptions=True)


class Refused(Exception):
    """A start or an update not admitted: what the model reads instead of its result."""


async def start(
    runtime: Runtime, agent: Agent, name: str, description: str, tasks: Mapping[str, Any]
) -> dict[str, Any]:
    """A task of ``agent`` (the sub-agent called ``name``) on ``description``, started from
    ``runtime``'s turn, whose conversation carries ``tasks``: its run started and at work
    here; its task record. Admitted first (:class:`Refused` otherwise): the turn is not past
    the chain of outcomes (:func:`depth_of`), the process has room (``Tasks.placed``), and the
    conversation has fewer unfinished tasks than a run may have children working at once
    (:func:`_counted`)."""
    place = runtime.idempotency_key or new_id("call_")
    # the task's conversation (its id) and its first turn: follow-ups are turns of it too
    thread = stable_id(place, BACKGROUND, name, prefix=TASK_THREAD)
    run_id = stable_id(place, BACKGROUND, name, prefix="run_")
    origin = {"name": name, "agent": runtime.agent_id, "thread": runtime.identity.thread}
    origin |= {"depth": await depth_of(runtime)}
    origin |= {FRONTEND: runtime.frontend.kept()} if runtime.frontend is not None else {}
    with runtime.agent.harness.background.placed(run_id) as free:
        if not free:
            raise Refused(NO_ROOM)
        _counted(runtime, tasks, thread)
        record = await _started(
            runtime, agent, description, run_id=run_id, thread=thread, origin=origin
        )
        _go(runtime.agent, agent, record)
    return task_of(record, name)


async def depth_of(runtime: Runtime) -> int:
    """How many outcomes in a row, with no message of the user's between, led to ``runtime``'s
    turn: none for a turn a message began; for a turn of the chat's own (:func:`notify`), one
    more than the turn that started the task it tells of — a task here, or one on a server of
    the user's (``bridges.async_tasks``: its run's :data:`~trellis.harness.bridges.helpers.
    HELPER` metadata carries the depth, :func:`origin_of`). Past :data:`CHAIN` the turn starts
    and updates nothing (:class:`Refused`): a result cannot keep work going by itself."""
    if runtime.notification is None:
        return 0
    record = await runtime.agent.harness.runs.get(runtime.run_id, tenant=runtime.tenant)
    told = {} if record is None else record.metadata.get(NOTIFIED) or {}
    depth = int(told.get("depth", CHAIN + 1))  # unknown: past the chain
    if depth > CHAIN:
        raise Refused(CHAINED.format(limit=CHAIN))
    return depth


def _counted(runtime: Runtime, tasks: Mapping[str, Any], task_id: str) -> None:
    """The task ``task_id`` counted among the unfinished ones of ``runtime``'s conversation —
    those its list (``tasks``) says, and those this attempt started since (its calls of one
    model step do not see each other's) — when they are fewer than a run may have children
    working at once (``admission``: the limit falls under pressure); else :class:`Refused`."""
    admission.ADMISSION.admitting()
    limit = admission.ADMISSION.limit
    unfinished = {i for i, t in tasks.items() if t.get("status") in UNFINISHED}
    unfinished |= {i for i in runtime.tasks_started if i not in tasks}
    if task_id not in unfinished and len(unfinished) >= limit:
        raise Refused(TOO_MANY.format(count=len(unfinished), limit=limit))
    runtime.tasks_started.add(task_id)


async def follow_up(
    runtime: Runtime,
    agent: Agent,
    task: Mapping[str, Any],
    latest: RunRecord,
    message: str,
    *,
    mode: Mode,
) -> dict[str, Any]:
    """``message`` sent to ``task``, whose run of now is ``latest`` (the conversation's:
    :func:`owned`): a new run of its conversation under the task's id — a child run of the
    turn, and a turn of the task's conversation (``conversation.a_turn``): given its earlier
    turns, what the task did so far, as a chat's turn is. ``mode`` is what Deep Agents'
    ``update_strategy`` says of the run at work: ``Mode.INTERRUPT`` stops it first (here, as
    the conversation's line does; elsewhere, by its cancel), ``Mode.QUEUE`` waits for it. The
    task's record, updated. Admitted as a start is, but for the count (it is no new task):
    :class:`Refused` otherwise."""
    origin = {**latest.metadata[BACKGROUND], "depth": await depth_of(runtime)}
    place = runtime.idempotency_key or new_id("call_")
    run_id = stable_id(place, BACKGROUND, task["task_id"], prefix="run_")
    tasks = runtime.agent.harness.background
    with tasks.placed(run_id) as free:
        if not free:
            raise Refused(NO_ROOM)
        if mode is Mode.INTERRUPT and not latest.final and not tasks.at_work(latest.run_id):
            # at work on another replica, or waiting for a person: stopped there
            await stopping.unless_ended(  # (or it ended meanwhile)
                agent.cancel(latest.run_id, reason=INTERRUPTED, tenant=runtime.tenant)
            )
        record = await _started(
            runtime, agent, message, run_id=run_id, thread=task["task_id"], origin=origin
        )
        _go(runtime.agent, agent, record, mode=mode)
    updated = moved(task, run_id=record.run_id, status="running")
    if mode is Mode.QUEUE and not latest.final:
        updated["superseded_run_ids"] = [*task.get("superseded_run_ids", []), task["run_id"]]
    else:  # the run it replaced: a record of it, read before this one was known, never stands
        updated |= replaced(task, record.run_id)
    return updated


async def _started(
    runtime: Runtime,
    agent: Agent,
    input: str,
    *,
    run_id: str,
    thread: str,
    origin: Mapping[str, Any],
) -> RunRecord:
    """The run of a task's turn started in the run store: ``runtime``'s child, on the task's
    own conversation (``thread``) and in its line (``line``: a follow-up queued behind the run
    at work waits for it, in any process), its metadata naming where it came from."""
    conversation = conversation_key(runtime.tenant, runtime.user, thread)
    origin = {key: value for key, value in origin.items() if key != ENGINES}
    if runtime.agent.harness.agents.get(agent.id) is agent:  # not another harness's
        origin[ENGINES] = agent.harness._engines()
    started = await agent._start(
        input,
        user=runtime.user,
        thread=thread,
        tenant=runtime.tenant,
        run_id=run_id,
        record_input=True,
        parent=runtime,
        concurrency_key=queued_with(conversation),
    )
    started = started.model_copy(update={"metadata": {**started.metadata, BACKGROUND: origin}})
    return await agent.harness.runs.start(started)


def _go(parent: Agent, agent: Agent, record: RunRecord, *, mode: Mode = Mode.QUEUE) -> None:
    """``record``'s run at work here, its outcome then brought back to the chat it came from."""

    async def then(found: RunRecord) -> None:
        await delivered(parent, found)

    # of another harness's agent no engine is recorded: it is not known here by its id
    journal = None if of_this_harness(record) else Journal(engine=None)
    parent.harness.background.run(agent, record, then=then, mode=mode, journal=journal)


async def stop(runtime: Runtime, agent: Agent, task: Mapping[str, Any], latest: RunRecord) -> bool:
    """``task`` cancelled: its run of now (``latest``), and the earlier ones a queued follow-up
    left behind it that still work (newest first, so cancelling one does not let the next
    begin) — each one the conversation's (:func:`owned`). Whether its run of now was
    cancelled: ``False`` when it had ended first (a cancel of an ended run is refused)."""
    earlier = [
        {**task, "run_id": run_id} for run_id in reversed(task.get("superseded_run_ids", []))
    ]
    cancelled = await _cancelled(runtime, agent, latest)
    for record in [await owned(runtime, t) for t in earlier]:
        if record is not None:
            await _cancelled(runtime, agent, record)  # (or it ended already)
    return cancelled


async def _cancelled(runtime: Runtime, agent: Agent, record: RunRecord) -> bool:
    """Whether run ``record`` was cancelled now: ``False`` when it had ended first."""
    return await stopping.unless_ended(
        agent.cancel(
            record.run_id, reason="cancelled by the agent that started it", tenant=runtime.tenant
        )
    )


# --------------------------------------------------------------------------- whose it is
async def owned(runtime: Runtime, task: Mapping[str, Any]) -> RunRecord | None:
    """The run ``task``'s record names, when it is a task of ``runtime``'s conversation: a
    background task's run (:data:`BACKGROUND`) of its tenant and user that its agent started
    in its chat thread (:func:`of_chat`), on the conversation the task's id names, of the
    sub-agent the record names. ``None``
    for any other — a record is only what a conversation's state says, and the run it names
    is read, asked about, sent instructions or cancelled only here: every tool, the questions
    asked, each pull and the turn's last look go through this, and what is not owned is
    answered as a task the conversation does not track."""
    harness, run_id = runtime.agent.harness, str(task.get("run_id"))
    # how it ended here, when it did: no read of the store says more
    record = harness.background.ended(run_id) or await harness.runs.get(
        run_id, tenant=runtime.tenant
    )
    origin = None if record is None else record.metadata.get(BACKGROUND)
    if record is None or not isinstance(origin, Mapping):
        return None
    mine = of_chat(runtime, record, agent=origin.get("agent"), thread=origin.get("thread"))
    named = (record.thread_id, origin.get("name")) == (task.get("task_id"), task.get("agent_name"))
    return record if mine and named else None


def of_chat(runtime: Runtime, record: RunRecord, *, agent: Any, thread: Any) -> bool:
    """Whether ``record`` is a run of ``runtime``'s conversation's making: its tenant's and its
    user's, started by its agent (``agent``) in its chat thread (``thread``) — as the record
    says of itself where its kind keeps them (a background task's :data:`BACKGROUND`, a Deep
    Agents task's helper record: ``bridges.async_tasks``)."""
    return (
        record.tenant_id == runtime.tenant
        and record.user_id == runtime.user
        and agent == runtime.agent_id
        and thread == runtime.thread
    )


def replaced(task: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """``task`` on the run ``run_id`` a follow-up started in place of its run of now, which it
    names among the runs it replaced (``task_tools.EARLIER``: the last :data:`REPLACED`)."""
    earlier = [*task.get("replaced_run_ids", []), task["run_id"]]
    return {**task, "run_id": run_id, "replaced_run_ids": earlier[-REPLACED:]}


async def successor(runs: Any, record: RunRecord) -> RunRecord | None:
    """The run a follow-up (``update_async_task``) started in place of the task's run
    ``record``, when that run was cancelled: the newest run of the task's conversation with the
    same origin (its :data:`BACKGROUND`: agent, chat thread, sub-agent) and user, started after
    it; ``None`` for a run not cancelled, or cancelled with nothing after it. A record of the
    task read before the follow-up was known is read again as this run, never told as a cancel
    "outside your tools"."""
    origin = record.metadata.get(BACKGROUND)
    if record.status is not RunStatus.CANCELLED or not isinstance(origin, Mapping):
        return None
    newest: RunRecord | None = None
    tenant = record.tenant_id
    async for summary in runs.iterate(
        agent_id=record.agent_id,
        thread_id=record.thread_id,
        tenant=tenant,
        limit=IDLE_RUNS,
        max_pages=1,
    ):
        mine = summary.run_id == record.run_id
        found = None if mine else await runs.get(summary.run_id, tenant=tenant)
        if found is not None and _after(found, record, origin):
            newest = found if newest is None or found.created_at > newest.created_at else newest
    return newest


def _after(found: RunRecord, record: RunRecord, origin: Mapping[str, Any]) -> bool:
    """Whether ``found`` is a later run of the task whose run ``record`` (of ``origin``) is."""
    theirs = found.metadata.get(BACKGROUND)
    named = ("agent", "thread", "name")
    return (
        isinstance(theirs, Mapping)
        and found.created_at > record.created_at
        and (found.tenant_id, found.user_id) == (record.tenant_id, record.user_id)
        and all(theirs.get(key) == origin.get(key) for key in named)
    )


async def now_of(
    runtime: Runtime, task: Mapping[str, Any]
) -> tuple[dict[str, Any], RunRecord] | None:
    """``task`` and its run of now, when it is the conversation's (:func:`owned`): the run its
    record names, or the follow-up that replaced it (:func:`successor`), ``task`` then on it."""
    record = await owned(runtime, task)
    if record is None:
        return None
    later = await successor(runtime.agent.harness.runs, record)
    if later is None:
        return dict(task), record
    return replaced(task, later.run_id), later


# --------------------------------------------------------------------------- its outcome
async def delivered(
    parent: Agent,
    record: RunRecord,
    *,
    update: Mapping[str, Any] | None = None,
    ending: str | None = None,
) -> None:
    """A child run of a chat's turn ended or paused — a task here, a Deep Agents async task on
    its server (``bridges.async_tasks``), any run a tool started in the background: its outcome
    (``update``: the ``TaskEvent`` and what the model reads of it, else :func:`update_of` the
    run) told to the chat it came from by a turn of the chat's own (:func:`notify`) when the
    chat is idle — a turn at work, or waiting for a person, gives its model the outcome itself
    (at its next model call, after its answer, or at the conversation's next turn). Told while
    a turn of the chat holds its turn in this process, it is told again once that turn has let
    go (``Live.later``, by the turn's own task — never by the caller's, which that turn may be
    waiting on: a cancel of the task): a turn still at work may read the outcome itself (a turn
    of the chat's own then finds it told, and is quiet: :func:`stale`), but one that is
    finishing looked for the last time already (:func:`left`), and would leave it told by
    nobody. ``ending``: the turn of the chat that is ending now, which took no notice of it
    (:func:`left`). A run a follow-up replaced (:func:`successor`) has no outcome to tell: the
    follow-up's is the task's."""
    origin = await origin_of(parent, record)
    user = record.user_id
    if origin is None or not user or await successor(parent.harness.runs, record) is not None:
        return
    thread = str(origin["thread"])
    if update is None:
        task = {"task_id": origin["task_id"], "agent_name": origin.get("name", "")}
        update = update_of(task, record, await asked_of(parent.harness.runs, record))
    live = parent.turns.live(conversation_key(record.tenant_id, user, thread))
    if update is None:  # it works: nothing to tell
        pass
    elif live is not None and live.run_id != ending:
        told = update
        live.later.append(lambda: _told_later(parent, record, told))
    elif await idle(parent, record.tenant_id, user, thread, ending=ending):
        await notify(parent, record, update, user=user, thread=thread, origin=origin)


async def _told_later(parent: Agent, record: RunRecord, update: Mapping[str, Any]) -> None:
    """``record``'s outcome (``update``) told once the chat's turn that held it off has let go
    (:func:`delivered`); what fails is said in the log, never raised in that turn."""
    try:
        await delivered(parent, record, update=update)
    except Exception:
        log.exception("background task %s: its outcome not delivered", record.run_id)


async def origin_of(parent: Agent, record: RunRecord) -> dict[str, Any] | None:
    """Where the child run ``record`` came from, as its outcome is told: the chat ``thread``,
    the sub-agent's ``name``, the ``task_id`` the model knows it by and the chat's front end
    (:data:`~trellis.harness.frontend.FRONTEND`) — its :data:`BACKGROUND` metadata, else its
    parent's record (a framework's helper: its ``task_id`` the one it names, else its run's);
    ``None``: no chat to tell (a run with no thread of its own)."""
    from trellis.harness.bridges.helpers import HELPER  # noqa: PLC0415 - it imports this

    own = record.metadata.get(BACKGROUND)
    if isinstance(own, Mapping):
        found = {**own, "task_id": record.thread_id}
        return found if found.get("thread") else None
    above = None
    if record.parent_run_id is not None:
        above = await parent.harness.runs.get(record.parent_run_id, tenant=record.tenant_id)
    if above is None or not above.thread_id or above.thread_id == above.run_id:
        return None
    helper = record.metadata.get(HELPER) or {}
    found = {
        "thread": above.thread_id,
        "name": str(helper.get("name") or record.agent_id),
        "agent": above.agent_id,
        "task_id": str(helper.get("task_id") or record.run_id),
        "depth": int(helper.get("depth") or 0),  # a remote task's turn's (``depth_of``)
    }
    found |= {FRONTEND: above.metadata[FRONTEND]} if FRONTEND in above.metadata else {}
    return found


async def idle(
    agent: Agent,
    tenant: str,
    user: str,
    thread: str,
    *,
    ending: str | None = None,
    statuses: Sequence[RunStatus] = OPEN,
) -> bool:
    """Whether ``user``'s chat ``thread`` with ``agent`` has no turn at work in the run store
    and none waiting for a person — where a turn of its own may begin — but the one ``ending``
    now (one holding the chat's turn in this process, its end written already, is
    :func:`delivered`'s to wait for). Only the user's open runs of the chat are listed
    (``own_runs.OPEN``, a listing each; ``user``: a thread's name is its user's own), so a turn
    that waits is found however many turns ended after it and whatever other users' chats of
    its name hold; a turn a schedule of the chat fired is the user's too (``identity.run_user``).
    ``statuses``: the open ones looked at (all of them).
    """
    runs = agent.harness.runs
    for status in statuses:
        async for summary in runs.iterate(
            agent_id=agent.id,
            thread_id=thread,
            status=status,
            user=user,
            limit=IDLE_RUNS,
            tenant=tenant,
            max_pages=1,
        ):
            if summary.run_id == ending:
                continue
            found = await runs.get(summary.run_id, tenant=tenant)
            if found is not None and run_user(found) == user and not found.final:
                return False
    return True


async def notify(
    agent: Agent,
    record: RunRecord,
    update: Mapping[str, Any],
    *,
    user: str,
    thread: str,
    origin: Mapping[str, Any],
    run_id: str | None = None,
    then: Callable[[RunRecord], Awaitable[None]] | None = None,
) -> bool:
    """A turn of the chat's own that gives its model the task's ``update``: a run of ``agent``
    in the chat ``thread``, its input the notification (:func:`input_of`), started once per outcome
    (its id is the outcome's: a question the task waits on is one) and run only by the server
    whose start made it — another server telling the same outcome at once finds it made and
    stops —, at work here and delivered by the chat's thread stream. ``run_id``: the run's own
    id, for a turn no other server can tell (:func:`carried_on`), in the chat's line: it may
    begin while a turn of the chat is at work; ``then`` is told how it left the run. Whether it
    is at work here from this call."""
    asked = record.awaiting.interrupt_id if record.awaiting is not None else ""
    line = None if run_id is None else queued_with(conversation_key(record.tenant_id, user, thread))
    run_id = run_id or stable_id(
        NOTIFIED, update["task_id"], update["run_id"], update["status"], asked, prefix="run_"
    )
    runs, tasks = agent.harness.runs, agent.harness.background
    if tasks.at_work(run_id):
        return False  # being told here already
    with tasks.placed(run_id) as free:
        # no room here: the conversation's next turn reads the outcome itself
        if not free or await runs.get(run_id, tenant=record.tenant_id) is not None:
            return False  # or told already
        started = await agent._start(
            input_of(update, attended=FRONTEND in origin),
            user=user,
            thread=thread,
            tenant=record.tenant_id,
            run_id=run_id,
            record_input=True,
            concurrency_key=line,
        )
        # who made it: the run store answers a start of a run that exists with that run, so
        # the server whose start made it is the one that finds its own name there, and runs it
        by = agent.harness.holds.name
        told = {k: update[k] for k in ("task_id", "agent_name", "status", "run_id")}
        # one outcome further from the user's last message than the turn that started the task
        depth = int(origin.get("depth", 0)) + 1
        metadata = {**started.metadata, NOTIFIED: {**told, "by": by, "depth": depth}}
        if FRONTEND in origin:  # the chat's front end: a person reads and answers what it asks
            metadata[FRONTEND] = origin[FRONTEND]
        found = await runs.start(started.model_copy(update={"metadata": metadata}))
        ours = (found.metadata.get(NOTIFIED) or {}).get("by") == by
        begun = ours and found.status is RunStatus.RUNNING
        if begun:
            tasks.run(agent, found, then=then)  # not told meanwhile by another server
        return begun


async def carried_on(
    agent: Agent,
    turn: RunRecord,
    update: Mapping[str, Any],
    *,
    run_id: str,
    then: Callable[[RunRecord], Awaitable[None]],
) -> bool:
    """A turn the agent's framework runs by itself, in the session it keeps for the chat, once
    background work that the chat's turn ``turn`` started ended (``update``: that end): the
    run ``run_id`` of the chat's own (:func:`notify`) begun to answer for it
    (``bridges.live.Own``), in the chat's line behind the turn at work, if any. ``False``: the
    chat waits for a person, whose answer goes on with the chat; the chain of outcomes is past
    :data:`CHAIN` (:func:`depth_of`); or this server has no room."""
    user, thread = turn.user_id, turn.thread_id
    depth = int((turn.metadata.get(NOTIFIED) or {}).get("depth", 0))
    if not user or not thread or depth > CHAIN:
        return False
    if not await idle(agent, turn.tenant_id, user, thread, statuses=(RunStatus.PAUSED,)):
        return False
    origin = {"depth": depth}
    origin |= {FRONTEND: turn.metadata[FRONTEND]} if FRONTEND in turn.metadata else {}
    return await notify(
        agent, turn, update, user=user, thread=thread, origin=origin, run_id=run_id, then=then
    )


async def stale(runtime: Runtime) -> bool:
    """Whether ``runtime`` is a turn of the chat's own for a task's outcome (:func:`notify`)
    that a turn of the conversation already gave the model — the task's record, which the
    conversation carries, says that outcome already, or a later run of the task: it is quiet,
    not delivered again; for a question, once the task waits on it no more (answered,
    cancelled). Only its first attempt is: a resumed one goes on."""
    if runtime.notification is None or runtime.attempt > 1:
        return False
    told = (runtime.notification.notified or {}).get("data") or {}
    if told.get("status") == "waiting":
        found = await runtime.agent.harness.runs.get(str(told.get("run_id")), tenant=runtime.tenant)
        return found is None or found.status is not RunStatus.PAUSED
    tasks = runtime.carried.get("async_tasks") or {}
    task = tasks.get(told.get("task_id")) if isinstance(tasks, Mapping) else None
    if not isinstance(task, Mapping):
        return False
    return task.get("run_id") != told.get("run_id") or task.get("status") == told.get("status")


def quiet(runtime: Runtime, answer: Any) -> bool:
    """Whether ``runtime``'s answer is not delivered: a turn of the chat's own found
    :func:`stale` (it answers ``schedules.NO_REPORT``, as a scheduled run with nothing to report
    does, and the chat's thread stream leaves it out the same way)."""
    from trellis.harness.schedules import NO_REPORT  # noqa: PLC0415 - it imports the runtime

    return runtime.notification is not None and answer == NO_REPORT


def of_turn(runtime: Runtime) -> list[str]:
    """The runs of the background tasks ``runtime``'s conversation carries: they go on whatever
    the turn's clock says (a turn out of time ends its children in its call, not these)."""
    tasks = runtime.carried.get("async_tasks") or {}
    found: list[str] = []
    for task in tasks.values() if isinstance(tasks, Mapping) else ():
        found += [task["run_id"], *task.get("superseded_run_ids", [])]
    return found


async def left(agent: Agent, runtime: Runtime, result: Any) -> None:
    """A turn of a chat ended (not paused): an outcome one of its tasks reached after the turn
    last read it — while the turn was finishing, too late for it and too early for an idle
    chat — told by a turn of the chat's own (:func:`delivered`)."""
    if runtime.parent is not None or result.status is RunStatus.PAUSED:
        return
    tasks = runtime.carried.get("async_tasks") or {}
    for task in tasks.values() if isinstance(tasks, Mapping) else ():
        if task.get("status") not in UNFINISHED:
            continue
        found = await now_of(runtime, task)
        if found is None:
            continue  # not the harness's (a task on a server of Deep Agents'), or not its own
        record = found[1]
        # a new outcome, or a question the turn did not ask (it asks none once at work)
        if status_of(record) != task["status"] or record.status is RunStatus.PAUSED:
            await delivered(agent, record, ending=runtime.run_id)


def agent_for(parent: Agent, name: str, target: Any) -> Agent:
    """The agent the sub-agent ``name`` that ``parent``'s framework runs itself (a Deep Agents
    sub-agent: ``target``, its compiled graph) works as in the background: one per parent and
    name, kept with the harness's agents — a replica that built the same parent finds its runs
    again — with the parent's tools (a sub-agent that names none has the run's), skills
    (``Agent._works_for``: its own where it carries some), budget, time limit, what it is without
    and framework options."""
    from trellis.harness.agent import Agent  # noqa: PLC0415 - it imports this module

    ident = _agent_id(parent.id, name)
    harness = parent.harness
    found = harness.agents.get(ident)
    if found is None:
        found = Agent(
            harness,
            target,
            id=ident,
            budget=parent.budget,
            run_timeout=parent.timeout,
            without=parent.without,
            framework_options=parent.framework_options,
        )
        found._works_for(parent)
        harness.agents[ident] = found
    return found


def _agent_id(parent_id: str, name: str) -> str:
    """The id of the agent the sub-agent ``name`` of the agent ``parent_id``'s framework runs
    itself works as in the background (:func:`agent_for`)."""
    return safe_id(f"{parent_id}.{name}")


def startable(target: Any, parent_id: str) -> list[str]:
    """The ids of the agents whose runs the agent ``parent_id``, of ``target``, starts as
    background tasks: a ``ReAct``'s own sub-agents (``adapters.base.BACKGROUND_ATTRIBUTE``);
    none for any other target."""
    offered = getattr(target, BACKGROUND_ATTRIBUTE, None)
    return offered.agent_ids(parent_id) if isinstance(offered, Offered) else []


# --------------------------------------------------------------------------- its questions
async def ask(runtime: Runtime, record: RunRecord) -> InterruptResolution | None:
    """The question ``record``'s task run waits on asked in ``runtime``'s turn — the chat's, as
    a sub-agent's question is asked through its parent: the turn pauses with it, and its
    answer, once given, is returned (``None``: the run waits on nothing now)."""
    from trellis.harness.subagents import (  # noqa: PLC0415 - it imports this
        asked_for_background,
        with_engines,
    )

    asked: Interrupt | None = record.awaiting
    if record.status is not RunStatus.PAUSED or asked is None:
        return None
    origin = record.metadata.get(BACKGROUND) or {}
    name = str(origin.get("name") or record.agent_id)
    payload = dict(asked.payload or {})
    since = payload.pop(WENT_ON, [])  # the harness's own note: no part of the question
    asked = asked.model_copy(update={"payload": payload})
    with_engines(runtime, [*origin.get(ENGINES, {}).items(), *since])
    return await asked_for_background(runtime, asked, agent_id=name, run_id=record.run_id)


def kept_question(runtime: Runtime, asked: Interrupt) -> Interrupt:
    """``asked`` as ``runtime``'s run waits on it: as it is, but a task's that went on through
    a change of engine says so (:data:`WENT_ON`), for the turn that asks its question."""
    engines = runtime.replay.journal.began_on(runtime.agent_id)
    if runtime.task_engines is None or runtime.task_engines.items() >= set(engines):
        return asked
    return asked.model_copy(update={"payload": {**(asked.payload or {}), WENT_ON: engines}})


def engines_began(record: RunRecord) -> dict[str, str] | None:
    """The engines of its harness's agents as a task's run ``record`` began (:data:`ENGINES`)."""
    engines: dict[str, str] | None = record.metadata.get(BACKGROUND, {}).get(ENGINES)
    return engines


def of_this_harness(record: RunRecord) -> bool:
    """Whether the agent of ``record``'s run is known by its id in the harness of the run that
    started it: not that of a task whose sub-agent another harness wrapped (or of one an older
    release started, which names no engine either)."""
    origin = record.metadata.get(BACKGROUND)
    return origin is None or ENGINES in origin


def _may_wait(task: Mapping[str, Any], *, every: bool, at_work: Callable[[str], bool]) -> bool:
    """Whether ``task``'s run may wait on a question its record does not know of yet."""
    status = task.get("status")
    if status == "waiting":
        return True
    return every and status in UNFINISHED and not at_work(str(task.get("run_id")))


async def asked_elsewhere(runtime: Runtime, record: RunRecord) -> bool:
    """Whether a run of ``runtime``'s chat other than its own (of its agent and thread) is
    paused on the question ``record``'s task run waits on (asked there already); none read
    when it waits on none. Only the chat whose task it is asks a task's question
    (:func:`owned`), so a run paused on it is its user's: the user's paused runs of the chat
    are listed (each summary names its question: no read of a run), at most
    :data:`ASKED_PAGES` pages, so the one that asked it is found however many turns of the
    chat paused after it, and other users' chats of its name are never listed."""
    question = record.awaiting
    if question is None:
        return False
    async for summary in runtime.agent.harness.runs.iterate(
        agent_id=runtime.agent_id,
        thread_id=runtime.thread,
        status=RunStatus.PAUSED,
        user=runtime.user,
        tenant=runtime.tenant,
        max_pages=ASKED_PAGES,
    ):
        named = asked_by(summary.awaiting) if summary.awaiting is not None else None
        if named and named.get("interrupt_id") == question.interrupt_id:
            return True
    return False


async def abandoned(parent: Agent, asked: Interrupt | None, reason: str | None) -> None:
    """The question a chat's turn asked for a task (:func:`ask`, ``asked``) answered with a
    cancel: the task's run is cancelled with the turn, as a sub-agent's is when its question,
    asked through its parent, is — its attempt here stopped, and its own children ended with
    it (``children.end_child``)."""
    named = asked_by(asked) if asked is not None else None
    if asked is None or not named or not named.get("background"):
        return
    run_id = str(named["run_id"])
    await children.end_child(
        parent, run_id, asked.tenant_id, status=RunStatus.CANCELLED, reason=reason
    )


async def answered(
    parent: Agent, agent: Agent, record: RunRecord, resolution: InterruptResolution
) -> None:
    """The person's answer to the question ``record``'s task run waits on: the run resumed with
    it in the run store and its next attempt at work here — wherever the answer reached. A run
    no longer waiting on that question (answered already, cancelled) is left as it is."""
    found = await agent.harness.runs.get(record.run_id, tenant=record.tenant_id)
    if (
        found is None
        or found.status is not RunStatus.PAUSED
        or found.awaiting is None
        or found.awaiting.interrupt_id != resolution.interrupt_id
    ):
        return
    tasks = parent.harness.background
    with tasks.placed(found.run_id) as free:
        if not free:  # the question stays the task's: the conversation's next turn asks it
            log.warning("background task %s: no room here to go on with", found.run_id)
            return
        journal, resumed = await agent._resumed(found, resolution)
        if resumed.status is not RunStatus.RUNNING:
            return  # cancelled by the answer: it ended there

        async def then(ended: RunRecord) -> None:
            await delivered(parent, ended)

        tasks.run(agent, resumed, then=then, journal=journal, resolution=resolution)


# --------------------------------------------------------------------------- the five tools
# The model-facing tools: Deep Agents' async sub-agent tools by name (``task_tools``),
# arguments and words; ``bridges.background_tasks`` gives each a LangChain tool's shape.
#: What ``start_async_task`` says: when a task in the background is the right call, and what
#: comes back (the model-facing guidance, here and nowhere else).
START: Final = (
    "Start a subagent on a task in the background of this chat. It returns at once with a "
    "task ID; the subagent works on while this chat goes on.\n\n"
    "Available async agent types:\n{available_agents}\n\n"
    "## Usage notes:\n"
    "1. Use it for work that takes a while (research, a long analysis, several steps of "
    "tools) when the user need not wait for it; for a quick lookup whose answer this reply "
    "needs, call the subagent directly instead.\n"
    "2. It returns at once with a task ID for internal coordination. Briefly tell the user "
    "what was delegated and that the result will come; omit the task ID unless asked. Do NOT "
    "immediately check its status.\n"
    "3. You are told when a task finishes, fails or needs the user's input: a message that is "
    "not from the user brings its result into this chat. Don't check just to see whether it "
    "is done; use `check_async_task` when the user asks, or a notification says to.\n"
    "4. Use `update_async_task` to send a running task new instructions, `cancel_async_task` "
    "to stop one that is no longer needed.\n"
    "5. Several tasks can run at once: start each and let them run.\n"
    "6. A task with status `waiting` waits for the user (an approval or an answer), who is "
    "asked in this chat; you can't answer or approve it for them."
)
CHECK: Final = (
    "Check a background task's status, and its result once it is done (what it asks the user "
    "when its status is `waiting`). Statuses shown earlier in the conversation are stale: call "
    "this for the current one rather than reporting one from an earlier result."
)
UPDATE: Final = (
    "Send a background task new instructions: its current run is stopped and a new one starts "
    "on the same task with your message, and sees what the task did so far. The task_id stays "
    "the same. A task that waits for the user "
    "(status `waiting`) takes none until they answer."
)
#: What ``update_async_task`` adds for sub-agents whose follow-ups queue (Deep Agents' words).
QUEUED: Final = (
    "\n\nException: for {names}, follow-ups queue behind the current run without interrupting "
    "it; send one follow-up per task per turn, and combine several into one message."
)
CANCEL: Final = (
    "Cancel a running or waiting background task. Use it to stop a task that is no longer needed."
)
#: What ``cancel_async_task`` answers for a task whose run ended before the cancel reached it:
#: nothing was stopped, and how it ended (``state``: what ``check_async_task`` answers).
ENDED: Final = (
    "Not cancelled: task {task_id} had ended before the cancel reached it, so nothing was "
    "stopped. How it ended: {state}"
)
LIST: Final = (
    "List the background tasks of this chat with their current statuses ('running', "
    "'waiting', 'success', 'error', 'cancelled'); `status_filter` narrows them. Use "
    "`check_async_task` for a finished task's result. Statuses shown earlier in the "
    "conversation are stale: call this rather than report one from an earlier result."
)
#: What a tool answers for a task id the conversation does not track (Deep Agents' words).
UNTRACKED: Final = "No tracked task found for task_id: {task_id!r}"
NONE: Final = "No async subagent tasks tracked."
#: What a start answers outside a harness run, where nothing can run the task.
NO_RUN: Final = "Background tasks run inside a harness run: none is under way."
#: What a tool's work answers: what the model reads, and the task records it changed.
Answer = tuple[str, dict[str, Any]]


class Offered:
    """The five tools' work for ``subagents`` — each by its name: a wrapped agent, or a target
    the parent's framework runs itself (a Deep Agents sub-agent's compiled graph: its agent is
    :func:`agent_for`'s; ``None`` until :meth:`found`). A call takes the run, the task list its
    conversation carries (the graph's state) and the call's arguments, and answers what the
    model reads and the task records it changed. ``described`` lists each sub-agent with what
    it is for; ``strategies``, what a follow-up to each one's task does with the run at work
    (Deep Agents' ``update_strategy``: ``Mode.INTERRUPT`` by default, or ``Mode.QUEUE``)."""

    def __init__(
        self,
        subagents: Mapping[str, Any],
        *,
        described: Mapping[str, str],
        strategies: Mapping[str, Mode] | None = None,
    ) -> None:
        self.subagents: dict[str, Any] = dict(subagents)
        #: the wrapped agents' ids, by name (a Deep Agents sub-agent is given none: ``found``)
        self._wrapped = {name: a.id for name, a in subagents.items() if a is not None}
        self.strategies = {name: (strategies or {}).get(name, Mode.INTERRUPT) for name in subagents}
        available = "\n".join(f"- {name}: {what}" for name, what in described.items())
        queued = ", ".join(f"`{n}`" for n, m in self.strategies.items() if m is Mode.QUEUE)
        #: each tool's description, by name
        self.descriptions = {
            task_tools.START: START.format(available_agents=available),
            task_tools.CHECK: CHECK,
            task_tools.UPDATE: UPDATE + (QUEUED.format(names=queued) if queued else ""),
            task_tools.CANCEL: CANCEL,
            task_tools.LIST: LIST,
        }
        #: each tool's work, by name
        self._work: Mapping[str, Callable[..., Awaitable[Answer]]] = {
            task_tools.START: self._start,
            task_tools.CHECK: self._check,
            task_tools.UPDATE: self._update,
            task_tools.CANCEL: self._cancel,
            task_tools.LIST: self._list,
        }

    def found(self, targets: Mapping[str, Any]) -> None:
        """The targets of the sub-agents given none yet, by name (a Deep Agents sub-agent's
        compiled graph, once the graph that runs it is built)."""
        for name in self.subagents:
            if self.subagents[name] is None and name in targets:
                self.subagents[name] = targets[name]

    def agent(self, runtime: Runtime, name: str) -> Agent:
        from trellis.harness.agent import Agent  # noqa: PLC0415 - it imports this module

        found = self.subagents[name]
        return found if isinstance(found, Agent) else agent_for(runtime.agent, name, found)

    def agent_ids(self, parent_id: str) -> list[str]:
        """The ids of the agents the sub-agents' tasks run as, started by the agent
        ``parent_id``: a wrapped agent's own, else the one :func:`agent_for` makes of a Deep
        Agents sub-agent."""
        return [self._wrapped.get(name) or _agent_id(parent_id, name) for name in self.subagents]

    async def call(
        self, name: str, runtime: Runtime | None, tasks: Mapping[str, Any], args: Mapping[str, Any]
    ) -> Answer:
        """The tool ``name`` called with ``args`` in ``runtime``'s run, whose conversation
        carries ``tasks``: what the model reads, and the task records the call changed."""
        if runtime is None:
            return NO_RUN, {}
        try:
            return await self._work[name](runtime, tasks, args)
        except Refused as why:
            return str(why), {}

    async def _task(
        self, runtime: Runtime, tasks: Mapping[str, Any], args: Mapping[str, Any]
    ) -> tuple[dict[str, Any], RunRecord]:
        """The task a call names and its run of now, when the conversation tracks it and it is
        its own (:func:`owned`); else :class:`Refused`, as a task it does not track."""
        task_id = str(args["task_id"])
        task = tasks.get(task_id.strip())
        tracked = isinstance(task, Mapping) and task.get("agent_name") in self.subagents
        found = await now_of(runtime, task) if isinstance(task, Mapping) and tracked else None
        if found is None:
            raise Refused(UNTRACKED.format(task_id=task_id))
        return found

    async def _start(
        self, runtime: Runtime, tasks: Mapping[str, Any], args: Mapping[str, Any]
    ) -> Answer:
        name = str(args["subagent_type"])
        if name not in self.subagents:
            allowed = ", ".join(f"`{n}`" for n in self.subagents)
            return f"Unknown async subagent type `{name}`. Available types: {allowed}", {}
        agent = self.agent(runtime, name)
        task = await start(runtime, agent, name, str(args["description"]), tasks)
        return f"Launched async subagent. task_id: {task['task_id']}", {task["task_id"]: task}

    async def _check(
        self, runtime: Runtime, tasks: Mapping[str, Any], args: Mapping[str, Any]
    ) -> Answer:
        task, record = await self._task(runtime, tasks, args)
        asked = await asked_of(runtime.agent.harness.runs, record)
        said = json.dumps(result_of(task, record, asked))
        return said, {task["task_id"]: observed(task, record)}

    async def _update(
        self, runtime: Runtime, tasks: Mapping[str, Any], args: Mapping[str, Any]
    ) -> Answer:
        task, record = await self._task(runtime, tasks, args)
        name, task_id = task["agent_name"], task["task_id"]
        if task.get("handed_in") == runtime.run_id:
            # the turn handed a person's answer to it: it has no newer instruction from them
            [asked] = (await asked_of(runtime.agent.harness.runs, record))[-1:]
            return HANDED.format(question=asked["question"], task_id=task_id), {}
        if record.status is RunStatus.PAUSED and record.awaiting is not None:
            # a person's question is theirs to answer: never thrown away by new instructions
            question = record.awaiting.question or ""
            said = WAITS.format(task_id=task_id, question=question)
            return said, {task_id: observed(task, record)}
        updated = await follow_up(
            runtime,
            self.agent(runtime, name),
            task,
            record,
            str(args["message"]),
            mode=self.strategies[name],
        )
        queued = updated.get("superseded_run_ids") != task.get("superseded_run_ids")
        said = (
            "Queued follow-up to async subagent without interrupting its current run. "
            f"task_id: {task_id}"
            if queued
            else f"Updated async subagent. task_id: {task_id}"
        )
        return said, {task_id: updated}

    async def _cancel(
        self, runtime: Runtime, tasks: Mapping[str, Any], args: Mapping[str, Any]
    ) -> Answer:
        task, record = await self._task(runtime, tasks, args)
        if await stop(runtime, self.agent(runtime, task["agent_name"]), task, record):
            cancelled = moved(task, run_id=task["run_id"], status="cancelled")
            return f"Cancelled async subagent task: {task['task_id']}", {task["task_id"]: cancelled}
        # it had ended first: how, as a check says it — the outcome told here, and its record
        # as it ended (a later read has nothing new to tell)
        state, kept = await self._check(runtime, tasks, args)
        return ENDED.format(task_id=task["task_id"], state=state), kept

    async def _list(
        self, runtime: Runtime, tasks: Mapping[str, Any], args: Mapping[str, Any]
    ) -> Answer:
        status_filter = args.get("status_filter")
        listed = [dict(t) for t in tasks.values()]
        if status_filter and status_filter != "all":
            listed = [t for t in listed if t["status"] == status_filter]
        if not listed:
            return NONE, {}
        # a task that ended is as its record says: only the unfinished are read
        reading = [t for t in listed if t["status"] in UNFINISHED]
        records = await asyncio.gather(*(now_of(runtime, t) for t in reading))
        read = {now[0]["task_id"]: observed(*now) for now in records if now is not None}
        updated = {t["task_id"]: read.get(t["task_id"], t) for t in listed}
        entries = [
            f"- task_id: {t['task_id']}  agent: {t['agent_name']}  status: {t['status']}"
            for t in updated.values()
        ]
        return f"{len(entries)} tracked task(s):\n" + "\n".join(entries), updated

    async def asked(
        self, runtime: Runtime, tasks: Mapping[str, Any], *, every: bool = False
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """The questions ``tasks`` wait on asked in ``runtime``'s turn (:func:`ask`) — a
        task's whose record says ``waiting``, and with ``every`` (a turn's start) any unfinished
        task's not at work here: its run's record says whether it waits — each answer handed on
        to its task (:func:`answered`). A question a run of the chat waits on already is not
        asked again (:func:`asked_elsewhere`): a question is asked once. The records of the
        tasks whose question was answered, as their runs are now, and the update telling each
        answer handed on (:data:`HANDED_STEP`)."""
        here = runtime.agent.harness.background
        found: dict[str, dict[str, Any]] = {}
        handed: list[dict[str, Any]] = []
        for task in list(tasks.values()):
            mine = isinstance(task, Mapping) and task.get("agent_name") in self.subagents
            if not mine or not _may_wait(task, every=every, at_work=here.at_work):
                continue
            asked = await self._asked_one(runtime, task)
            if asked is not None:
                found[task["task_id"]], told = asked
                handed += [told] if told is not None else []
        return found, handed

    async def _asked_one(
        self, runtime: Runtime, task: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
        """``task``'s question, when its run waits on one nobody in the chat is asked yet,
        asked in ``runtime``'s turn and its answer handed on: ``task`` as its run is then —
        naming the turn that handed the answer on (``handed_in``) — and the update that tells
        the turn's model so (what was asked and answered: :func:`asked_of`); ``None`` for the
        update when the answer was not handed on (no room here: the question stays the task's)."""
        record = await owned(runtime, task)
        if record is None or await asked_elsewhere(runtime, record):
            return None
        resolution = await ask(runtime, record)
        if resolution is None:  # it waits on nothing (at work elsewhere, or ended)
            return None
        await answered(runtime.agent, self.agent(runtime, task["agent_name"]), record, resolution)
        now_ = await owned(runtime, task) or record
        found = observed(task, now_)
        last = now_.last_resolution
        if last is None or last.interrupt_id != resolution.interrupt_id:
            return found, None
        found["handed_in"] = runtime.run_id
        asked = (await asked_of(runtime.agent.harness.runs, now_))[-1:]
        return found, {**event_of(found, now_), "asked": asked, "step": HANDED_STEP}


async def pulled(
    runtime: Runtime, tasks: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The unfinished ``tasks`` read: their records, updated where their run moved on, and the
    update (:func:`update_of`) of each new outcome — one the conversation was told already
    (through a check, the list, an earlier notification) is not told again. A pull is made at
    every model call, so it asks the run store at most once, however many tasks there are: a
    task whose attempt is at work in this process is running, one whose attempt ended here
    ended as its run did (``Tasks.ended``), and of the rest the one read longest ago is read —
    each in its turn."""
    here = runtime.agent.harness.background
    unfinished = [t for t in tasks.values() if t.get("status") in UNFINISHED]
    working = [t for t in unfinished if here.at_work(t["run_id"])]
    known = [t for t in unfinished if here.ended(t["run_id"]) is not None]
    rest = [t for t in unfinished if t not in working and t not in known]
    oldest = sorted(rest, key=lambda t: (t["last_checked_at"], t["task_id"]))[:1]
    updated: dict[str, Any] = {
        t["task_id"]: moved(t, run_id=t["run_id"], status="running")
        for t in working
        if t["status"] != "running"
    }
    told: list[dict[str, Any]] = []
    for task in [*known, *oldest]:
        found = await now_of(runtime, task)
        if found is None:  # none of the conversation's: read, and passed over
            updated[task["task_id"]] = {**task, "last_checked_at": now()}
            continue
        update = await _news(runtime, *found, before=task)
        updated[task["task_id"]] = observed(*found)
        told += [update] if update is not None else []
    return updated, told


async def _news(
    runtime: Runtime, task: Mapping[str, Any], record: RunRecord, *, before: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The update of ``task``'s run ``record`` when it is new to the record read before
    (``before``: another status, or another run — a follow-up's); ``None`` else."""
    if (status_of(record), record.run_id) == (before["status"], before["run_id"]):
        return None
    return update_of(task, record, await asked_of(runtime.agent.harness.runs, record))


async def recorded(runtime: Runtime, event: Any, tasks: Mapping[str, Any]) -> dict[str, Any]:
    """The outcome a run's input tells (``event``, its ``TaskEvent``: a turn of the chat's own,
    :func:`notify`) recorded in its task's record, so no read tells it again (Deep Agents'
    ``_record_notification``) — when the run it names is the task's, in ``runtime``'s
    conversation (:func:`owned`): an input is what whoever started the run wrote."""
    task = tasks.get(str(event.get("task_id"))) if isinstance(event, Mapping) else None
    if not isinstance(event, Mapping) or not isinstance(task, Mapping):
        return {}
    if event.get("run_id") != task["run_id"] and task["status"] not in UNFINISHED:
        return {}
    run_id = str(event.get("run_id") or task["run_id"])
    if await owned(runtime, {**task, "run_id": run_id}) is None:
        return {}
    return {task["task_id"]: moved(task, run_id=run_id, status=str(event["status"]))}
