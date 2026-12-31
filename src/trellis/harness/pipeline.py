"""One attempt of one run: the fixed pipeline every framework goes through.

identity → (the run record, written by the caller) → tools → memory push (with the tool
hints that name the tools that fit, taking none away) → the adapter → the outcome recorded (paused
with its journal as the run's checkpoint, finished with its answer or error; the run's sandbox
paused or deleted with it) → background writes (transcript, the run's ``system`` outcome, the
grounding check of a run given a context, the sampled online judges). The adapter is the only
part that knows the framework. Each attempt is one ``invoke_agent`` span in the run's trace.

:func:`attempt` is the one way an attempt starts — ``agent.run``/``stream``, a resume, a
worker's claimed run (``agent.execute``), a sub-agent's call, ``serve_chat``, ``serve_a2a`` and
``h.evaluate`` alike — from the run's record: its identity, its attempt, its version, and what
is left of its time. The attempt works at most that (:class:`Budget`: its ``timeout`` — the
agent's default, ``h.wrap(run_timeout=)``, when the run names none — less the time it already
worked, and its ``deadline``) and then ends ``TIMEOUT``; cancelled (``agent.cancel``), it ends
``CANCELLED`` with the reason. Either way the children it still has open — a sub-agent's run
inside one of its calls, a helper a framework spawned in the foreground — end with it, as it
ended (:func:`_ended_with_children`: ``children.end_children``).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, cast

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from trellis.contracts import (
    AgentError,
    ConfigurationError,
    ErrorCategory,
    ErrorSource,
    HarnessError,
    Interrupt,
    InterruptDecision,
    InterruptReason,
    InterruptResolution,
    ModelError,
    RunEvent,
    RunEventType,
    RunOutcome,
    RunRecord,
    RunStatus,
    ToolCall,
    ToolOutcome,
)
from trellis.harness import (
    background,
    budget,
    children,
    conversation,
    own_runs,
    sandbox,
    schedules,
    skills,
    snapshots,
    stopping,
    trail,
)
from trellis.harness.adapters import convert
from trellis.harness.adapters.base import (
    FRAMEWORK_OPTIONS,
    Extracted,
    Invocation,
    NativePause,
    Output,
    merged,
    query_of,
)
from trellis.harness.adapters.langgraph import (
    DECISION_SCHEMA,
    FOREIGN,
    HITL,
    PLAN,
    PauseNotHeld,
    carries,
    hitl_approved,
    hitl_calls,
    hitl_rejected,
    hitl_said,
    holds,
    is_hitl,
    own_thread_state,
)
from trellis.harness.asking import Question, RunCancelled, asked_by
from trellis.harness.bridges.helpers import held
from trellis.harness.bridges.resumed import resumed_call
from trellis.harness.budget import BUDGET as KEPT_BUDGET
from trellis.harness.budget import Budget as Spending
from trellis.harness.clients.memory import DOCUMENTS
from trellis.harness.conversation import (
    INTERRUPTED,
    Live,
    Mode,
    a_turn,
    answer_id,
    identified,
    question_id,
    steering,
    steering_elsewhere,
)
from trellis.harness.events import DECISION, RunEvents
from trellis.harness.features import gone, run_without
from trellis.harness.files import part
from trellis.harness.frontend import Frontend
from trellis.harness.history import SCHEDULE, Called, Said, Speaker, notification_in
from trellis.harness.identity import Identity, queued_with, turn_user
from trellis.harness.journal import (
    TRAIL,
    EngineChanged,
    Journal,
    Pending,
    Replay,
    ResultRef,
    call_key,
    content_key,
    governance_held,
)
from trellis.harness.line import Line
from trellis.harness.result import Result
from trellis.harness.runlog import RunLog, event_log
from trellis.harness.runs import ERROR_SAID
from trellis.harness.runtime import (
    STALLED,
    Runtime,
    _call,
    _current,
    add_context,
    interrupt_id,
)
from trellis.harness.schedules import Fired
from trellis.harness.telemetry import RunTrace, agent_span, concluded, decided, metrics, output
from trellis.harness.tools import actions, bridge, past_runs, query, results, shown, stored
from trellis.harness.tools.base import SOURCES
from trellis.harness.tools.convert import text_of
from trellis.harness.tools.results import merged as merged_state
from trellis.harness.writes import DRAIN_SECONDS
from trellis.memory.models import PromptContext
from trellis.runs import RELEASED, ConflictError, Job, LeaseLostError, RunsError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from trellis.contracts import ArtifactRef
    from trellis.harness.agent import Agent
    from trellis.harness.tools.base import Tool
    from trellis.runs import RunSummary

log = logging.getLogger("trellis.run")

#: The adapters whose target has no model of its own: what it returns is its answer, none
#: included (a function).
NO_MODEL: Final = frozenset({"function"})
#: The metadata key of a run rewound from another (``Agent.rewind``): the run and the
#: checkpoint it continues, who rewound it and when.
REWOUND: Final = "rewound"
#: What a run that ended with no answer says its model's last reply did (:func:`_unanswered`).
UNANSWERED_CUT: Final = (
    "the model's last reply reached its output limit (its max_tokens) before it gave an answer"
)
UNANSWERED: Final = "the model's last reply had no text"
#: Why a child still open when the run that started it answered is cancelled.
ENDED_FIRST: Final = "the run that started it ended first"


@dataclass(frozen=True, slots=True)
class Budget:
    """What is left of a run's time as an attempt begins: ``seconds`` (none, or less, past
    it), the error the run ends ``TIMEOUT`` with when they run out, and the run's
    ``deadline`` (a sub-agent's run inherits it)."""

    seconds: float
    error: AgentError
    deadline: datetime | None = None

    @classmethod
    def of(
        cls,
        *,
        timeout: float | None,
        worked: float = 0.0,
        deadline: datetime | None,
        remaining: float | None = None,
    ) -> Budget | None:
        """The tighter of the working-time limit (``timeout`` less the seconds ``worked``
        in earlier attempts; or what a worker's lease says is ``remaining``: the run's limit
        or the service's, the lesser) and the ``deadline``; ``None`` when there is neither."""
        found: list[Budget] = []
        if remaining is not None:
            limit = "its time limit" if timeout is None else f"its time limit of {timeout:g}s"
            found.append(cls(remaining, _timed_out("run_timeout", f"the run worked past {limit}")))
        elif timeout is not None:
            message = f"the run worked past its time limit of {timeout:g}s"
            found.append(cls(timeout - worked, _timed_out("run_timeout", message)))
        if deadline is not None:
            left = (deadline - datetime.now(UTC)).total_seconds()
            message = f"the run did not end by its deadline, {deadline.isoformat()}"
            found.append(cls(left, _timed_out("run_deadline", message)))
        tightest = min(found, key=lambda b: b.seconds, default=None)
        return None if tightest is None else dataclasses.replace(tightest, deadline=deadline)


async def engine_changed(agent: Agent, record: RunRecord, journal: Journal) -> EngineChanged | None:
    """Why the run ``record``, as ``journal`` holds it, does not go on, nor takes an answer: it,
    or a run that goes on with it — each of its sub-agents' runs that has not ended, waiting or
    at work, theirs, and the background task whose question it asks — began on another engine
    than its agent is on now (:class:`EngineChanged`). ``None``: it goes on. The other runs are
    read only when an agent's engine did change (``Journal.engines``). One with no engine
    recorded (it began on an older release, or its agent is another harness's), or that cannot be
    read now, stops nothing, nor do the runs it goes on with, and nor does one of no agent here."""
    engine, now = journal.engine, agent.harness._engines()
    if engine is None:
        return None
    if engine != agent.adapter.name:
        return EngineChanged(
            f"run {record.run_id} began with agent {agent.id} on the engine {engine}, and "
            f"{agent.id} is on {agent.adapter.name} now: a run under way does not go on on "
            "another engine. Finish or cancel an agent's runs under way before you change its "
            f"engine; one that is still paused goes on once {agent.id} is on {engine} again, or "
            "is cancelled",
            details={"agent_id": agent.id, "began_on": engine, "engine": agent.adapter.name},
        )
    if not journal.engines_differ(now):
        return None
    others = dict.fromkeys([*journal.prefixes, *journal.children])
    if journal.pending is not None and (asked := asked_by(journal.pending.interrupt)):
        others[str(asked["run_id"])] = None
    for run_id in others:
        try:
            changed = await _child_changed(agent, record.tenant_id, run_id, journal)
        except Exception as exc:  # the engine it began on is not known now
            log.warning("run %s: whether its engine changed is not known: %s", run_id, exc)
            continue
        if changed is not None:
            return changed
    return None


async def _child_changed(
    agent: Agent, tenant: str, run_id: str, journal: Journal
) -> EngineChanged | None:
    """:func:`engine_changed` of the run ``run_id`` that a run of ``agent``'s, as ``journal``
    holds it, goes on with."""
    runs = agent.harness.runs
    child = await runs.get(run_id, tenant=tenant)
    if child is None or child.final:
        return None
    on = agent.harness.agents.get(child.agent_id)
    if on is None:
        return None
    kept = journal.children.get(run_id)  # at work: it saves none of its own
    if kept is None or child.checkpoint:
        kept = await Journal.read(child.checkpoint, runs.artifacts, tenant=tenant)
    return await engine_changed(on, child, kept)


async def _engines_of_found(runtime: Runtime, journal: Journal) -> None:
    """The engines (``Journal.began_on``) of the children ``runtime``'s run found paused that its
    ``journal`` does not know as its own: a worker died after the child's pause and before the
    parent's. Read as the parent pauses, its question chosen: no question waits on a read, nor
    is another asked first for it. From the child's journal, unless the parent's holds a copy and
    the child asks its own question. One that cannot be read stops no recovery: its engine is
    unknown (``""``, on which no agent is), so the answer has the runs themselves read
    (:func:`engine_changed`). The parent's journal knows it from then by a copy that says its
    engine alone: begun once more after another crash, it is the new run it would be with none."""
    for agent, record in runtime.found_paused.values():
        assert record.awaiting is not None
        kept = journal.children.get(record.run_id)
        if kept is None or asked_by(record.awaiting):
            artifacts = agent.harness.runs.artifacts
            try:
                kept = await Journal.read(record.checkpoint, artifacts, tenant=record.tenant_id)
            except Exception as exc:
                log.warning("run %s: the engine it began on is not read: %s", record.run_id, exc)
                kept = Journal(engine="")
        journal.goes_on_with({}, kept.began_on(agent.id))
        journal.children.setdefault(record.run_id, Journal(engine=kept.engine))


async def _on_its_engine(
    agent: Agent, record: RunRecord, journal: Journal, *, taken: bool
) -> EngineChanged | None:
    """Why the attempt that begins does not go on (:func:`engine_changed`); else the engine it
    goes on on is recorded. An answer that is under way is honoured, whatever nobody could know
    as it was taken: one ``taken`` in this process, and one a chat's turn took for its background
    task (which may have to wait for a worker)."""
    if not journal.model_fields_set:  # nothing is recorded of the run: it begins here
        journal.engine = agent.adapter.name
    taken = taken or background.handed_on(record)
    changed = None if taken else await engine_changed(agent, record, journal)
    if changed is not None:  # the other engine's session: no turn on this one goes on in it
        journal.session, journal.transcripts = None, {}
    elif journal.engine is not None:
        journal.engine = agent.adapter.name
    return changed


def _budget(agent: Agent, record: RunRecord, remaining: float | None) -> Budget | None:
    """What is left of a run's time, from its record: the working-time limit — the run's, else
    the agent's (a scheduled run names none) — less the time it already worked (agent-runs
    keeps it across attempts, a crash included), or what its lease says is ``remaining``; and
    the deadline."""
    return Budget.of(
        timeout=agent.timeout if record.timeout_seconds is None else record.timeout_seconds,
        worked=record.worked_seconds,
        deadline=record.deadline,
        remaining=remaining,
    )


def _timed_out(code: str, message: str) -> AgentError:
    # the category alone would say retryable: a run out of time is not run again
    return AgentError(code=code, category=ErrorCategory.TIMEOUT, message=message, retryable=False)


async def attempt(
    agent: Agent,
    record: RunRecord,
    input: Any,
    *,
    journal: Journal | None = None,
    resolution: InterruptResolution | None = None,
    listener: Callable[[RunEvent], None] | None = None,
    job: Job | None = None,
    remaining: float | None = None,
    observe: Callable[[PromptContext | None], None] | None = None,
    parent: Runtime | None = None,
    mode: Mode = Mode.QUEUE,
) -> Result:
    """Run the next attempt of the run ``record`` is (already RUNNING), on ``input`` (its
    record's, or — a run started in this process — the object it was started with), and
    record how it ended. ``listener`` hears its events, the text as it streams. ``job`` is the
    worker's claim of the run: the worker holding its lease (the store fences its writes), the
    lease's length (progress checkpoints extend it) and the working time it says is left (else
    ``remaining``). ``observe`` is told the memory context the run was given (an offline
    evaluation's evaluators read it). ``parent`` is the run in whose tool call this one works
    (a sub-agent's run: its progress is the parent's, its spans in the parent's trace).

    A run of a conversation (its thread) waits while another run of the same conversation and
    agent works, in this process or another: a second message to a busy conversation is
    answered after the first, never beside it, in the order of the run store's line
    (``line``; queued runs wait the same way in the run store, by their ``concurrency_key``).
    A sub-agent's run and a worker's do not wait here. ``mode`` says what a run sent while
    another holds the conversation's turn does instead of waiting (``conversation.Mode``:
    :func:`_arrived`; a turn held in another process: ``line``).

    A run this process executes without a worker's lease — every run but a claimed one — is
    held in the run store while its attempt is under way, waiting its turn included
    (``holding``): a process that dies with it leaves a run the store ends, not one
    ``RUNNING`` for ever. A claimed run is its lease's (its worker heartbeats it)."""
    held: contextlib.AbstractAsyncContextManager[Any] = (
        contextlib.nullcontext()
        if job is not None
        else agent.harness.holds.holding(record.run_id, record.tenant_id)
    )
    async with held:
        result = await _turned(
            agent,
            record,
            input,
            journal=journal,
            resolution=resolution,
            listener=listener,
            job=job,
            remaining=remaining,
            observe=observe,
            parent=parent,
            mode=mode,
        )
    if result.status is not RunStatus.PAUSED:  # ended: its own objects are let go of
        agent.run_objects.discard(record.run_id)
    return result


async def _turned(
    agent: Agent,
    record: RunRecord,
    input: Any,
    *,
    journal: Journal | None,
    resolution: InterruptResolution | None,
    listener: Callable[[RunEvent], None] | None,
    job: Job | None,
    remaining: float | None,
    observe: Callable[[PromptContext | None], None] | None,
    parent: Runtime | None,
    mode: Mode,
) -> Result:
    """The attempt (:func:`attempt`): the conversation's turn taken — or what a run sent
    while another holds it does instead — then :func:`_attempt`. A worker's run and a
    sub-agent's take none: the queue's claim, and the parent's call, are their turns."""
    work = functools.partial(
        _attempt,
        agent,
        record,
        input,
        journal=journal,
        resolution=resolution,
        listener=listener,
        job=job,
        remaining=remaining,
        observe=observe,
        parent=parent,
    )
    key = Identity.of(record).conversation
    h = agent.harness
    if job is not None and record.thread_id is not None and Fired.of(record.metadata) is not None:
        # a run a schedule set in a chat fired holds no place in the chat's line (a message
        # never waits for it): taken by a worker, it waits for the chat's turns at work
        chat = record.model_copy(update={"concurrency_key": queued_with(key)})
        await Line(h.runs, chat, agent.turns.seen, h.followers).after_work(agent.turns.here)
    if job is not None or parent is not None:
        return await work()
    line = (
        None
        if record.concurrency_key is None
        else Line(h.runs, record, agent.turns.seen, h.followers)
    )
    working = agent.turns.live(key)
    if working is not None and mode is not Mode.QUEUE:
        answered = await _arrived(agent, record, input, working, mode=mode, listener=listener)
        if answered is not None:
            return answered
    elif line is not None and mode is Mode.STEER and await line.ahead():
        steering_elsewhere(agent.id)  # nothing carries a message to a run working elsewhere
    steers = agent.adapter.steers(agent.target)
    async with agent.turns.taken(key, record.run_id, steers=steers, line=line) as live:
        if live is None:
            return await _left_the_line(agent, record, journal, listener)
        live.result = await work()
        return live.result


async def _arrived(
    agent: Agent,
    record: RunRecord,
    input: Any,
    live: Live,
    *,
    mode: Mode,
    listener: Callable[[RunEvent], None] | None,
) -> Result | None:
    """A run sent while ``live`` holds the conversation's turn, in ``mode``: ``INTERRUPT``
    cancels ``live`` (``agent.cancel``) and the run takes the turn after it; ``STEER`` gives
    the run's question to ``live`` where its target takes one (``Adapter.steers``; else it
    waits its turn, said once), and once ``live`` ends with an answer having taken it, that
    answer is this run's (:func:`_answered_by`). ``None``: the run takes its own turn."""
    if mode is Mode.INTERRUPT:
        await stopping.unless_ended(  # (or it ended meanwhile)
            agent.cancel(live.run_id, reason=INTERRUPTED, tenant=record.tenant_id)
        )
        return None
    if not live.steers:
        steering(agent.id, agent.adapter.name)
        return None
    taken = await live.steered(query_of(input) or str(input), record.run_id)
    answered: Result | None = live.result
    if not taken or answered is None or answered.status not in conversation.ANSWERED:
        return None  # it ended first, or without an answer: the message takes its own turn
    return await _answered_by(agent, record, answered, listener)


async def _left_the_line(
    agent: Agent,
    record: RunRecord,
    journal: Journal | None,
    listener: Callable[[RunEvent], None] | None,
) -> Result:
    """A run that takes no turn — cancelled while it waited in its conversation's line
    (``agent.cancel``, here or on another process), or ended in the run store before its turn
    came (its deadline, its time limit) — runs nothing: one cancelled is ended ``CANCELLED``
    here (with the sandbox a paused attempt left it), one ended is as the store says, and its
    stream is its start and that ending. A run the store ended is as it says even when that
    ending stopped it here (its hold refused: ``Harness._lost``): its result and its
    ``RUN_FINISHED`` say ``TIMEOUT`` when the store does, and nothing is written."""
    identity = Identity.of(record)
    events = _emitter(agent, identity, record.attempt, listener, None)
    events.emit(RunEventType.RUN_STARTED, data={"agent_id": agent.id})
    reason = agent.turns.cancelled(record.run_id)
    found = await agent.harness.runs.get(record.run_id, tenant=record.tenant_id)
    assert found is not None
    if reason is not None and stopping.ended_elsewhere(found) is None:
        if await _settle_cancelled(agent, identity, events, None, spent={}, reason=reason):
            await _let_go(journal, record.run_id)
            await sandbox.ended(agent, journal.sandbox if journal else None, record.run_id)
        return Result(run_id=record.run_id, status=RunStatus.CANCELLED)
    return await _as_the_store_ended(agent, events, found)


async def _as_the_store_ended(agent: Agent, events: RunEvents, found: RunRecord) -> Result:
    """A run the run store ended (``found``) ends here as the store says: its ``RUN_FINISHED``
    and its result have the store's status and error, and nothing is written."""
    outcome = RunOutcome.from_status(found.status)

    async def written() -> None:
        """Nothing to write: the run store ended it."""

    await events.settle(lambda: events.finished(outcome, error=found.error), written)
    metrics.run_finished(agent.id, outcome.value)
    return Result.of(found)


async def _answered_by(
    agent: Agent,
    record: RunRecord,
    answered: Result,
    listener: Callable[[RunEvent], None] | None,
) -> Result:
    """A run whose question the run ``answered`` took (``mode="steer"``) ends with its answer:
    its events are its start, that answer's text under that answer's id, and its end."""
    identity = Identity.of(record)
    events = _emitter(agent, identity, record.attempt, listener, None)
    events.emit(RunEventType.RUN_STARTED, data={"agent_id": agent.id})
    answer = jsonable(answered.answer)
    if isinstance(answer, str) and answer:
        said = answer_id(identity.conversation, answered.run_id)
        events.text(RunEventType.TEXT_MESSAGE_START, said)
        events.text(RunEventType.TEXT_MESSAGE_CONTENT, said, delta=answer)
        events.text(RunEventType.TEXT_MESSAGE_END, said)

    async def write() -> None:
        await _recorded(
            agent,
            identity.run_id,
            identity.tenant,
            lambda: agent.harness.runs.finish(
                identity.run_id, RunStatus.SUCCESS, output=answer, tenant=identity.tenant
            ),
            lambda r: r.status is RunStatus.SUCCESS,
        )

    try:
        await events.settle(lambda: events.finished(RunOutcome.SUCCESS, result=answer), write)
    except stopping.EndedFirst as first:
        return await _as_the_store_ended(agent, events, first.record)
    metrics.run_finished(agent.id, RunOutcome.SUCCESS.value)
    return Result(run_id=identity.run_id, status=RunStatus.SUCCESS, answer=answered.answer)


async def _attempt(
    agent: Agent,
    record: RunRecord,
    input: Any,
    *,
    journal: Journal | None,
    resolution: InterruptResolution | None,
    listener: Callable[[RunEvent], None] | None,
    job: Job | None,
    remaining: float | None,
    observe: Callable[[PromptContext | None], None] | None,
    parent: Runtime | None,
) -> Result:
    identity, without = Identity.of(record), run_without(record)
    if job is not None:
        remaining = job.remaining_seconds
    budget = _budget(agent, record, remaining)
    journal = journal or Journal()
    answered = resolution is not None or (parent is not None and parent.answered)
    changed = await _on_its_engine(agent, record, journal, taken=answered and job is None)
    continued = await _continued_session(agent, record, journal, parent)
    unresumable = changed or gone(record) or await _unheld(agent, identity, journal, resolution)
    pending = journal.pending
    events = _emitter(agent, identity, record.attempt, listener, job)
    runtime = Runtime(
        identity=identity,
        agent=agent,
        events=events,
        replay=_replay(journal, resolution),
        attempt=record.attempt,
        worker_id=None if job is None else job.worker_id,
        lease_seconds=None if job is None else job.lease_seconds,
        run_memory=await agent.run_memory(identity, without),
        without=without,
        framework_options=merged(
            agent.framework_options, record.metadata.get(FRAMEWORK_OPTIONS, {})
        ),
        used=set(journal.used),
        task=query_of(input),
        document_ids=record.metadata.get(DOCUMENTS),
        budget=Spending.of(record.metadata.get(KEPT_BUDGET)) or agent.budget,
        started_at=snapshots.now(),
        ends_at=None if budget is None else time.monotonic() + budget.seconds,
        deadline=None if budget is None else budget.deadline,
        parent=parent,
        running_in=asyncio.current_task(),
        continued=continued,
        frontend=Frontend.of(record.metadata),
        rewound_from=(record.metadata.get(REWOUND) or {}).get("run_id"),
        answered=answered,
        scheduled=None if parent is not None else Fired.of(record.metadata),
        notification=(
            notification_in(input)
            if parent is None and background.NOTIFIED in record.metadata
            else None
        ),
    )
    events.trace_run = runtime.trace_run
    await _earlier_results(agent, runtime, crashed=resolution is None and record.attempt > 1)
    decision = _started(agent, runtime, record, resolution)
    extracted: Extracted | None = None
    pushed: PromptContext | None = None
    error: Exception | None = None
    clock = asyncio.timeout(None if budget is None else budget.seconds)
    stopped = False  # by its worker, out of working time
    # a sub-agent's run works inside its parent's tool call: not in that call, in its own run
    tokens = (_current.set(runtime), _call.set(None))
    agent.running[identity.run_id] = runtime
    # the attempt's span lasts until it is concluded: how it ended, and what it spent, are on it
    with agent_span(_traced(runtime), runtime.task) as span:
        try:
            if decision is not None:
                decided(span, decision)
            async with clock:
                extracted, pushed = await _in_a_session(
                    agent,
                    runtime,
                    journal,
                    functools.partial(
                        _worked,
                        agent,
                        runtime,
                        input,
                        pending=pending,
                        resolution=resolution,
                        unresumable=unresumable,
                        observe=observe,
                        streaming=listener is not None,
                    ),
                )
            output(span, jsonable(extracted.answer))
        except RunCancelled as exc:
            runtime.cancelled = runtime.cancelled or str(exc)  # the first reason stands
        except asyncio.CancelledError as exc:
            stopped = await _cancelled(agent, runtime, journal, job, exc)
        except Exception as exc:
            # a framework may wrap or swallow the pause: the runtime is what says it paused
            if runtime.pending is None:
                error = exc
        finally:
            runtime.unwatched()
            _call.reset(tokens[1])
            _current.reset(tokens[0])
            agent.running.pop(identity.run_id, None)
        error = _stalled(runtime) or error
        timed_out = _timeout_error(runtime, budget, clock.expired() or stopped, error)
        bridge.unended(runtime, timed_out=timed_out is not None)
        return await _to_its_end(
            runtime,
            _closed(
                agent,
                runtime,
                journal,
                extracted,
                span,
                pushed=pushed,
                error=error,
                timed_out=timed_out,
            ),
        )


async def _closed(
    agent: Agent,
    runtime: Runtime,
    journal: Journal,
    extracted: Extracted | None,
    span: Any,
    *,
    pushed: PromptContext | None,
    error: Exception | None,
    timed_out: AgentError | None,
) -> Result:
    """The attempt concluded (:func:`_concluded`), then what follows its end."""
    try:
        result = await _concluded(
            agent, runtime, journal, extracted, pushed=pushed, error=error, timed_out=timed_out
        )
    except stopping.EndedFirst as first:
        result = await _ended_first(agent, runtime, journal, extracted, first.record)
    finally:
        sandbox.leaves(runtime)
    _traced_end(span, runtime, result)
    _kept_session(agent, runtime, journal, result)
    await _kept_results(agent, runtime, journal, result)
    await schedules.ended(agent, runtime, result)
    await agent.hooks.ended(runtime, result)
    return result


async def _to_its_end(runtime: Runtime, closing: Coroutine[Any, Any, Result]) -> Result:
    """The attempt's ``closing`` (:func:`_closed`), in a task of its own. Once its pause or end
    is written (``RunEvents.written``) the run holds no lease: its worker's next heartbeat is
    refused, and the claim loop cancels the attempt. That cancellation, or any other then,
    does not cut short what follows the end (its transcript, its outcome, its children's, its
    hooks): it is finished, for :data:`DRAIN_SECONDS` at most, before the cancellation goes
    on. Before the end is written, a cancellation stops the closing as it always did. The task
    starts at once (``eager_task_factory``): a closing that never waits is done without a turn
    of the event loop, as when it ran in the attempt's own task."""
    task = asyncio.eager_task_factory(asyncio.get_running_loop(), closing)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError as exc:
        if not runtime.events.written:
            task.cancel(*exc.args)
        with contextlib.suppress(asyncio.CancelledError):
            try:
                async with asyncio.timeout(DRAIN_SECONDS):
                    await task
            except TimeoutError:
                log.warning(
                    "run %s: what follows its end took over %s s: stopped",
                    runtime.run_id,
                    DRAIN_SECONDS,
                )
        raise


async def _continued_session(
    agent: Agent, record: RunRecord, journal: Journal, parent: Runtime | None
) -> bool:
    """A conversation's turn (``record``) on a target that keeps a session of its own
    (``Adapter.sessions``: the Claude Agent SDK's, an ACP agent's) continues the one its
    framework kept for the conversation's last turn in this process (``Agent.sessions``): its
    first attempt starts with that session in its journal — the journal's own session path, as
    a resume after a pause takes it — unless another worker served a turn of the conversation
    since (:func:`_served_elsewhere`): the session kept here, which never saw that turn, is
    dropped, and the turn starts a new one, as on a worker that kept none. Whether it does.
    A turn resumed after a pause is no later than the turns served here since it paused: it
    leaves the latest turn as it was (:func:`_kept_session` says whose session it keeps)."""
    identity = Identity.of(record)
    if not agent.adapter.sessions or parent is not None or identity.conversation == identity.run_id:
        return False
    conversation, mine = identity.conversation, agent.turned.get(identity.conversation)
    if record.attempt == 1 or mine is None:
        agent.turned[conversation] = identity.run_id  # the latest turn this process served
    if record.attempt != 1 or journal.session:
        return False
    kept = agent.sessions.get(conversation)
    if (
        kept is not None
        and mine is not None
        and await _served_elsewhere(agent, identity, mine, record.created_at)
    ):
        agent.sessions.discard(conversation)
        kept = None
    if kept is None:
        return await _last_turns_session(agent, identity, record.created_at, journal)
    _continue(journal, kept)
    return True


def _continue(journal: Journal, kept: Journal) -> None:
    """``journal`` set to continue the session ``kept`` holds (:func:`_session_only`, kept in
    this process or in the run store): the session, a copy of its transcripts, what it last
    took of the run's note, and the background runs at work in it it was not told the end of."""
    journal.session = kept.session
    journal.transcripts = {name: list(entries) for name, entries in kept.transcripts.items()}
    journal.session_note = kept.session_note.model_copy(deep=True) if kept.session_note else None
    journal.in_background = _in_background(kept)


async def _last_turns_session(
    agent: Agent, identity: Identity, asked: datetime, journal: Journal
) -> bool:
    """The session the conversation's last turn before this one (asked at ``asked``) ended
    in, as the run store keeps it past that turn's end (:func:`_history_kept`), put in
    ``journal`` for this turn to resume — on a worker that kept no session of the
    conversation (a restart, another worker's turn). A turn is a run :func:`_a_sessions_turn`
    says is one: a background task's too, a turn of the task's conversation. Only the last
    turn's: an older one never saw the turns after it, so a last turn that kept none (one that
    paused, failed for good, or ran on an older server) leaves this one to start a new session,
    given the conversation's turns (``Agent.window``). The listing is newest first: its first
    page is read, and the turns on it until the last one. A read that fails is a warning.
    Whether it does."""
    runs, tenant = agent.harness.runs, identity.tenant
    try:
        async for summary in _turns_listed(agent, identity):
            turn = await runs.get(summary.run_id, tenant=tenant)
            if (
                turn is None
                or not _a_sessions_turn(turn)
                or turn_user(turn) != identity.user  # a schedule's fire: its owner's
                or turn.created_at >= asked
            ):
                continue
            if not turn.status.final or not turn.checkpoint:
                return False
            kept = await Journal.read(turn.checkpoint, runs.artifacts, tenant=tenant)
            if kept.session is None or not kept.transcripts.get(kept.session):
                return False
            if kept.engine is not None and kept.engine != agent.adapter.name:
                return False  # another engine's session: this turn is given the turns
            _continue(journal, kept)
            return True
    except Exception as exc:
        log.warning("run %s: the last turn's session: %s", identity.run_id, exc)
    return False


async def _turns_listed(agent: Agent, identity: Identity) -> AsyncIterator[RunSummary]:
    """The conversation's runs on the run store's first page, newest started first: the user's
    own of the thread and agent (``user=``: a thread's name is its user's own, so other users'
    turns on a thread named alike neither fill the page nor cost a read; each caller still
    checks every record it reads is the user's, as a store that ignores the filter lists
    theirs), but this run and any queued one (not started yet)."""
    async for summary in agent.harness.runs.iterate(
        thread_id=identity.thread,
        agent_id=identity.agent_id,
        user=identity.user,
        tenant=identity.tenant,
        max_pages=1,
    ):
        if summary.run_id != identity.run_id and summary.status is not RunStatus.QUEUED:
            yield summary


async def _served_elsewhere(agent: Agent, identity: Identity, mine: str, asked: datetime) -> bool:
    """Whether a turn of the conversation was started after ``mine`` — the latest this
    process served — and before this one (asked at ``asked``), and not here: by another
    worker, whose framework session this process's never saw (the run store's turns of the
    thread — :func:`_a_sessions_turn`: a background task's runs too — of this user and agent; a
    queued one has not started yet, and one asked after this turn comes after it in the
    conversation's line: a burst's later messages, waiting their turn here). The listing is
    newest started first: it is read up to ``mine`` — the turns after are older — so a
    conversation of any length costs its own read and one page, and one read more for each run
    started since."""
    runs, tenant = agent.harness.runs, identity.tenant
    served = await runs.get(mine, tenant=tenant)
    if served is None:
        return False
    async for summary in _turns_listed(agent, identity):
        if summary.run_id == mine:
            break
        turn = await runs.get(summary.run_id, tenant=tenant)
        if (
            turn is not None
            and _a_sessions_turn(turn)
            and turn_user(turn) == identity.user
            and served.created_at < turn.created_at < asked
        ):
            return True
    return False


def _a_sessions_turn(turn: RunRecord) -> bool:
    """Whether ``turn`` is a turn of the conversation (``conversation.a_turn``) its framework's
    session went on in — not a turn of the chat's own (``background.notify``), which on a target
    that keeps a session (Claude Code's, an ACP agent's) says what the agent said of a
    background run's end in the session the turns before it left (``live.replied``): it goes on
    in no session of its own, and the conversation's next turn, on any worker, continues the
    one it would have continued without it."""
    return a_turn(turn) and background.NOTIFIED not in turn.metadata


#: What a run is told when the session its conversation kept was refused for good.
SESSION_LEFT: Final = (
    "the session this conversation kept was refused by its provider for good: the turn runs "
    "again in a new one, given the conversation's turns"
)


async def _in_a_session(
    agent: Agent,
    runtime: Runtime,
    journal: Journal,
    work: Callable[[], Awaitable[tuple[Extracted, PromptContext | None]]],
) -> tuple[Extracted, PromptContext | None]:
    """The attempt's ``work`` — made again, once, in a session of its own when the session it
    continued was refused for good before anything ran (:func:`_left_session`)."""
    used = set(runtime.used)
    try:
        return await work()
    except Exception:
        if not _left_session(agent, runtime, journal, used):
            raise
    return await work()


def _left_session(agent: Agent, runtime: Runtime, journal: Journal, used: set[str]) -> bool:
    """Whether the attempt, which failed, is run again in a session of its own: it continued
    the session its framework kept for the conversation (``Runtime.continued``), that session's
    own request was refused and a retry will not help (``Runtime.session_refused``), and
    nothing of the turn ran (no tool ``used`` since it began; no pause) — so running it again
    repeats nothing. The session is left (the conversation's kept one dropped, the journal's
    forgotten) and the attempt is one that continues none: its context is given the
    conversation's turns, as on a worker that kept no session. Said once on the run."""
    if not (runtime.continued and runtime.session_refused) or runtime.pending is not None:
        return False
    if runtime.used != used:
        return False
    agent.sessions.discard(runtime.conversation)
    journal.session, journal.transcripts = None, {}
    runtime.continued = runtime.session_refused = False
    log.warning("run %s: %s", runtime.run_id, SESSION_LEFT)
    runtime.events.warning("session", SESSION_LEFT)
    return True


def _kept_session(agent: Agent, runtime: Runtime, journal: Journal, result: Result) -> None:
    """The session a conversation's turn ended in, kept for its next turn
    (:func:`_continued_session`); a paused turn keeps it in its journal until it ends. A turn
    whose session its framework can no longer send (``Runtime.session_refused``: its provider
    refused the session's own request, for good) keeps none, and drops the one kept before it:
    it is refused again at every turn that continues it — the next turn starts a new session,
    given the conversation as a worker that kept none is (``Agent.window``). A turn that
    failed any other way (its process died) leaves a session that is resumed. A session other
    than the one kept before (a resumed turn's own, which a turn served since never went on
    in) saw no turn after this one: it is the latest turn (``Agent.turned``), so a turn served
    since is one the session never saw (:func:`_served_elsewhere`)."""
    if (
        not agent.adapter.sessions
        or runtime.parent is not None
        or runtime.conversation == runtime.run_id
        or result.status is RunStatus.PAUSED
    ):
        return
    if runtime.session_refused:
        agent.sessions.discard(runtime.conversation)
    elif journal.session:
        kept = agent.sessions.get(runtime.conversation)
        if kept is None or kept.session != journal.session:
            agent.turned[runtime.conversation] = runtime.run_id
        agent.sessions[runtime.conversation] = _session_only(journal)


async def _earlier_results(agent: Agent, runtime: Runtime, *, crashed: bool) -> None:
    """What earlier attempts and turns left this one. On an attempt that follows a crash
    (``crashed``: the run claimed again, not resumed by an answer), the tool records the
    attempt before it queued and did not see land go again (``Agent.resent_records``: its
    process died first; a run resumed after a pause had its process deliver them). A
    conversation's turn reads the large results its earlier turns saved as its own
    (``tools.query.saved``): its history names their paths, and a follow-up's ``read_file`` or
    ``query_result`` on one finds it — as Deep Agents keeps its files in the thread's state —
    those this process holds (``Agent.results``), and on any server those the conversation's
    newest turn handed on by reference (:func:`_handed_on`), each read when a reader reads it
    (``tools.query.load``). It starts with the graph state its last turn ended with
    (``Runtime.carried``: the channels a graph with no thread of its own carries,
    ``adapters.langgraph.CARRIED``): what this process kept of it, and over it what the file
    store keeps (:func:`_carried`), which has the turns other servers ran. A run with no
    conversation of its own, or a child run, has none."""
    if crashed:
        await agent.resent_records(runtime)
    if runtime.parent is not None or runtime.conversation == runtime.run_id:
        return
    runtime.earlier_results, tools = agent.results.of(runtime.conversation)
    for path, call in agent.results.calls(runtime.conversation).items():
        runtime.kept_calls.setdefault(path, call)
    journal = runtime.replay.journal
    journal.result_refs = {**await _handed_on(agent, runtime), **journal.result_refs}
    await _waited_on(agent, runtime)
    told = {path: ref.tool for path, ref in journal.result_refs.items() if ref.tool is not None}
    for path, tool in {**told, **tools}.items():
        runtime.kept_from.setdefault(path, tool)
    runtime.carried = agent.results.state(runtime.conversation)
    if carries(agent.target):
        runtime.carried = merged_state(runtime.carried, await _carried(agent, runtime))
    # the calls its graph's saved results came from (:func:`_carry_calls`): the run's, never
    # its graph's input
    calls = runtime.carried.get(CARRIED_CALLS) or {}
    runtime.carried = {k: v for k, v in runtime.carried.items() if k != CARRIED_CALLS}
    for path, call in calls.items():
        runtime.kept_calls.setdefault(path, (call["tool"], call["args"]))
        runtime.kept_from.setdefault(path, call["tool"])
    # the results its graph saved itself in an earlier turn: read as earlier turns' are — from
    # what the conversation carries, or the graph's own thread
    held = {**await own_thread_state(agent.target, runtime), **runtime.carried}
    carried = query.carried_results(held)
    runtime.earlier_results = {**carried, **runtime.earlier_results}


async def _handed_on(agent: Agent, runtime: Runtime) -> dict[str, ResultRef]:
    """The large results a conversation's earlier turns kept, by reference
    (``Journal.result_refs``), as its newest turn that kept a checkpoint past its end hands them
    on (``conversation.handed_on``): each turn hands on what it was handed and its own
    (:func:`_handed`), so one run is read. Its journal is read once in this process for a
    checkpoint (``Conversations.handed``; the one a turn here kept is known as it ends). The
    texts are not read here (``tools.query.load``: when a reader reads one). A read that fails
    is a warning: the turn starts knowing none, as one before the run store kept them."""
    try:
        checkpoint = await conversation.handed_on(runtime)
        if checkpoint is None:
            return {}
        piece = _piece(checkpoint)
        handed = agent.results.handed.get(piece)
        if handed is None:
            runs = agent.harness.runs
            kept = await Journal.read(checkpoint, runs.artifacts, tenant=runtime.tenant)
            handed = agent.results.handed[piece] = (kept.result_refs, kept.named)
        refs, named = handed
        _told_too(runtime, named)
        return dict(refs)
    except Exception as exc:
        log.warning(
            "run %s: the results the conversation's earlier turns kept were not read: %s: %s",
            runtime.run_id,
            type(exc).__name__,
            exc,
        )
        return {}


async def _waited_on(agent: Agent, runtime: Runtime) -> None:
    """The results of the conversation's turn that waits on a person (``conversation.waiting``),
    this turn's earlier ones as an ended turn's are (:func:`_handed_on`): what it stored by
    reference and was handed, by reference, the rest whole: what a call the calls route makes
    meanwhile reads by its data references. A read that fails is a warning."""
    try:
        checkpoint = await conversation.waiting(runtime)
        if checkpoint is None:
            return
        held = await Journal.read(checkpoint, agent.harness.runs.artifacts, tenant=runtime.tenant)
    except Exception as exc:
        log.warning(
            "run %s: the results of the turn that waits were not read: %s: %s",
            runtime.run_id,
            type(exc).__name__,
            exc,
        )
        return
    journal = runtime.replay.journal
    _told_too(runtime, held.named)
    refs = {**shown.named_wholes(held), **held.result_refs, **held.stored}
    journal.result_refs = {**refs, **journal.result_refs}
    whole = {p: t for p, t in held.results.items() if p not in held.stored}
    runtime.earlier_results = {**whole, **runtime.earlier_results}


def _told_too(runtime: Runtime, named: Mapping[str, str]) -> None:
    """The names an earlier or waiting turn told its results' tables by (``Journal.named``),
    this turn's as well where it names none: the one name a data reference, a click and the
    routes take a table by (``shown.base_of``)."""
    told = runtime.replay.journal.named
    for path, name in named.items():
        told.setdefault(path, name)


def _piece(checkpoint: Mapping[str, Any]) -> str:
    """A kept checkpoint as one key: its segments, which name their content (a checkpoint is
    one journal wherever it is read)."""
    return json.dumps(checkpoint, sort_keys=True)


#: What a large result a turn kept is stored as, a run artifact (:func:`_handed`): its text.
RESULT_MEDIA_TYPE: Final = "text/plain; charset=utf-8"


async def _handed(
    agent: Agent,
    identity: Identity,
    worker_id: str | None,
    journal: Journal,
    tools: Mapping[str, str],
    *,
    fetched: Mapping[str, datetime],
) -> dict[str, ResultRef]:
    """The large results a conversation's turn hands on to its later turns as it ends, by
    reference (``Journal.result_refs``): those its earlier turns handed on to it, then its own
    (``Journal.results``; ``tools``: the tool each came from, ``fetched``: when), each stored
    as an artifact of its run — where a pause's large payload is stored
    (``Runtime.interrupt``), the run store's blob store, on GCS or disk — kept as the run
    store keeps the run's artifacts: the newest as far as :data:`results.KEPT_CHARS` of them
    (what one query loads: each is one of its tables). A result the store does not take (past
    its bound on an artifact, the store out of reach) is said in the log and not handed on: a
    later turn on this server still reads it (``Agent.results``), one on another does not."""
    runs, run_id, tenant = agent.harness.runs, identity.run_id, identity.tenant
    await journal.store_results(runs.artifacts, run_id, worker_id=worker_id, tenant=tenant)
    own = [(path, text) for path, text in journal.results.items() if path not in journal.stored]
    stored = await asyncio.gather(
        *(_stored(agent, identity, worker_id, path, text) for path, text in own)
    )
    # those its framework kept itself under names of its own, by those names (Deep Agents')
    refs = {**shown.named_wholes(journal), **journal.result_refs}
    for path, ref in journal.stored.items():  # stored as the run saved: by reference already
        refs.pop(path, None)
        refs[path] = ref.model_copy(
            update={
                "tool": tools.get(path),
                "fetched_at": fetched.get(path),
            }
        )
    for (path, _), artifact in zip(own, stored, strict=True):
        if artifact is not None:
            refs.pop(path, None)  # the newest: last
            refs[path] = ResultRef(
                run_id=identity.run_id,
                artifact=artifact,
                tool=tools.get(path),
                fetched_at=fetched.get(path),
            )
    newest: list[tuple[str, ResultRef]] = []
    size = 0
    for path, ref in reversed(refs.items()):
        size += ref.size or ref.artifact.size_bytes or 0
        if size > results.KEPT_CHARS:
            break
        newest.append((path, ref))
    return dict(reversed(newest))


async def _stored(
    agent: Agent, identity: Identity, worker_id: str | None, path: str, text: str
) -> ArtifactRef | None:
    """``text``, the large result kept at ``path``, stored as an artifact of the run; ``None``
    when the store does not take it (said in the log)."""
    try:
        return await agent.harness.runs.artifacts.upload(
            identity.run_id,
            text.encode(),
            mime_type=RESULT_MEDIA_TYPE,
            worker_id=worker_id,
            tenant=identity.tenant,
        )
    except Exception as exc:
        log.warning(
            "run %s: the result %s is not kept past the run: %s: %s",
            identity.run_id,
            path,
            type(exc).__name__,
            exc,
        )
        return None


async def _kept_state(agent: Agent, runtime: Runtime) -> None:
    """The graph state a conversation's turn ended with (``Runtime.carried``), kept for its
    later turns (:func:`_earlier_results`) — in the file store too (:func:`_keep_carried`) —
    before the attempt's end is said: a warning about it is one of the run's events, before
    its ``RUN_FINISHED`` (where a stream ends), and the conversation's next turn, sent as
    this one ends, finds it on any server. A paused turn's state is kept as it pauses: what
    it holds of the world outside (a background task it started) is so whether the turn is
    ever approved or not."""
    if runtime.parent is not None or runtime.conversation == runtime.run_id:
        return
    if runtime.carried:
        _carry_calls(runtime)
        agent.results.left(runtime.conversation, runtime.carried)
        await _keep_carried(agent, runtime)


def _carry_calls(runtime: Runtime) -> None:
    """The call each result its graph saved in its state came from (``Runtime.kept_calls``:
    its tool, its arguments), carried with that state under :data:`CARRIED_CALLS`, so a later
    turn on any server names a saved result's table by its tool, as this process does."""
    saved = query.carried_results(runtime.carried)
    calls = {p: {"tool": c[0], "args": c[1]} for p, c in runtime.kept_calls.items() if p in saved}
    if calls:
        runtime.carried = {**runtime.carried, CARRIED_CALLS: calls}


async def _kept_results(agent: Agent, runtime: Runtime, journal: Journal, result: Result) -> None:
    """The large results a conversation's turn saved, kept for its later turns
    (:func:`_earlier_results`; its graph state was kept as it ended: :func:`_kept_state`). A
    paused turn keeps its results in its journal until it ends. Then an outcome its background
    tasks reached after it last read them is told (``background.left``)."""
    if runtime.parent is not None or runtime.conversation == runtime.run_id:
        return
    if (journal.results or runtime.kept_calls) and result.status is not RunStatus.PAUSED:
        given = runtime.kept_calls  # its framework's own results' calls too (Deep Agents')
        agent.results.add(runtime.conversation, journal.results, runtime.kept_from, given)
    # an outcome its background tasks reached since it last read them, told by a turn of its own
    await background.left(agent, runtime, result)


#: Where the file store (``harness.files``) keeps what a conversation carries from turn to
#: turn (``Runtime.carried``), below its root: a folder that is no tenant's (``files.part``
#: starts none with a dot), so no listing of a user's files shows it; then the tenant, the
#: user, the conversation and the agent, and in it one file per turn that kept it
#: (:func:`_kept_name`). And the most bytes one turn keeps there.
CARRIED_FOLDER: Final = ".carried"
CARRIED_BYTES: Final = 256 * 1024
#: What moves out of a turn's file when a conversation's state is past :data:`CARRIED_BYTES`: its
#: files (Deep Agents' ``files`` channel), the largest first, as far as needed, each kept whole
#: as an object of its own — the task list and the todos stay in the turn's file
#: (:func:`_fitted`).
CARRIED_CUT: Final = "files"
#: The folder, in a conversation's (:func:`_carried_at`), of the files moved out of its turns'
#: files: each an object named by its content (:func:`_moved_out`), so a file no turn changed is
#: the object it was, never sent again, and two turns that kept the same file name one object.
CARRIED_OBJECTS: Final = "files"
#: How a turn's file names a file moved out: ``{CARRIED_REF: <its object's name>}``.
CARRIED_REF: Final = "$carried"
#: Where what a conversation carries names the call each result its graph saved came from
#: (:func:`_carry_calls`): the harness's, no channel of the graph's.
CARRIED_CALLS: Final = "trellis/calls"
#: The suffix of a turn's file in that folder.
CARRIED_SUFFIX: Final = ".json"


def _carried_at(agent: Agent, runtime: Runtime) -> str:
    scope = (runtime.tenant, runtime.user, runtime.conversation, agent.id)
    return "/".join([CARRIED_FOLDER, *map(part, scope)])


def _kept_name(runtime: Runtime) -> str:
    """The name of the file a turn keeps what its conversation carries in: new for each time a
    turn keeps it — when (so files read in that order merge the newer over the older), the run,
    and a part of its own — so no turn ever writes over a file another turn wrote."""
    return f"{time.time_ns():020d}-{part(runtime.run_id)}-{uuid.uuid4().hex[:8]}{CARRIED_SUFFIX}"


async def _carried(agent: Agent, runtime: Runtime) -> dict[str, Any]:
    """What the file store keeps of the graph state the conversation's turns ended with
    (:func:`_keep_carried`), wherever they ran: the lists turns on other servers, or before a
    restart, left — merged, the newer over the older. None kept: none; a file that cannot be
    read is said in the log and left out — the turn starts with what this process kept."""
    return (await _read_carried(agent, runtime))[0]


async def _read_carried(
    agent: Agent, runtime: Runtime
) -> tuple[dict[str, Any], list[str], set[tuple[str, str]], set[str]]:
    """:func:`_carried`, and the files it merged — and those that hold no state (a write cut
    off, another program's file): the files a turn that keeps its own over them supersedes. A
    file that could not be read at all (the store out of reach) is neither. And the entries
    (channel, key) any file it read holds (not deleted: ``None``) — what a deletion marker
    keeps from coming back (:func:`_unmarked`). A file moved out of a turn's file
    (:data:`CARRIED_REF`) is read back from its object (:func:`_moved_back`). And the objects
    the store holds (:data:`CARRIED_OBJECTS`): what a turn need not send again."""
    folder = _carried_at(agent, runtime)
    files = agent.harness.files
    merged: dict[str, Any] = {}
    read: list[str] = []
    live: set[tuple[str, str]] = set()
    try:
        listed = await files.files(folder)
    except Exception as exc:
        _not_read(runtime, f"{type(exc).__name__}: {exc}")
        return merged, read, live, set()
    objects = _objects_in(listed, folder)
    names = sorted(n for where, n, size in listed if where == folder and size is not None)
    for name in names:
        try:
            data = await files.read(folder, name)
        except Exception as exc:
            _not_read(runtime, f"{type(exc).__name__}: {exc}")
            continue
        if data is None:
            continue  # merged into another turn's file meanwhile, and removed
        read.append(name)
        try:
            found = json.loads(data)
        except ValueError as exc:
            _not_read(runtime, f"{name}: {exc}")
            continue
        if not isinstance(found, dict):
            _not_read(runtime, f"{name}: it is not a graph state by channel")
            continue
        found = await _moved_back(files, folder, found, runtime)
        merged = merged_state(merged, found)
        live |= {
            (channel, key)
            for channel, value in found.items()
            if isinstance(value, dict)
            for key, entry in value.items()
            if entry is not None
        }
    return merged, read, live, objects


def _objects_in(listed: Sequence[tuple[str, str, int | None]], folder: str) -> set[str]:
    """The objects of files moved out (:data:`CARRIED_OBJECTS`) a listing of ``folder`` holds."""
    return {n for where, n, size in listed if where == f"{folder}/{CARRIED_OBJECTS}" and size}


def _named(state: dict[str, Any]) -> set[str]:
    """The objects a turn's file names (:data:`CARRIED_REF`)."""
    cut = state.get(CARRIED_CUT)
    entries = cut.values() if isinstance(cut, dict) else ()
    return {e[CARRIED_REF] for e in entries if isinstance(e, dict) and set(e) == {CARRIED_REF}}


async def _moved_back(
    files: Any, folder: str, found: dict[str, Any], runtime: Runtime
) -> dict[str, Any]:
    """``found`` (a turn's file) with each file moved out read back whole from its object; one
    that cannot be read is said in the log and left out, as a file lost."""
    named = _named(found)
    if not named:
        return found
    whole: dict[str, Any] = {}
    for name in sorted(named):
        try:
            data = await files.read(f"{folder}/{CARRIED_OBJECTS}", name)
            if data is None:
                raise FileNotFoundError(name)
            whole[name] = json.loads(data)
        except Exception as exc:
            _not_read(runtime, f"the file kept as {name}: {type(exc).__name__}: {exc}")
    cut: dict[str, Any] = {}
    for path, entry in found[CARRIED_CUT].items():
        ref = entry.get(CARRIED_REF) if isinstance(entry, dict) and len(entry) == 1 else None
        if ref is None:
            cut[path] = entry
        elif ref in whole:
            cut[path] = whole[ref]
    return {**found, CARRIED_CUT: cut}


def _not_read(runtime: Runtime, problem: str) -> None:
    log.warning("run %s: what the conversation carries was not read: %s", runtime.run_id, problem)


async def _keep_carried(agent: Agent, runtime: Runtime) -> None:
    """The graph state the turn ended with, kept in the file store for the conversation's next
    turn on any server, merged over what is kept there (``results.merged``) — JSON, at most
    :data:`CARRIED_BYTES`. A state that cannot be kept there (not JSON, past the bound, the
    store out of reach) is said in the log: this process keeps it all the same
    (``Agent.results``).

    The file store has no conditional write (fsspec writes a file whole, with no generation or
    ``If-Match`` to compare), so no turn writes over another's: each keeps a file of its own
    (:func:`_kept_name`) holding what it read merged with its own state, and only then removes
    the files it read — each one's state is in its file now. Two turns ending together on two
    servers, each reading before the other writes, each keep their file, and the next turn
    merges both: no task is lost whatever the order of their reads, writes and removals."""
    folder = _carried_at(agent, runtime)
    files = agent.harness.files
    kept, read, live, objects = await _read_carried(agent, runtime)
    state = _unmarked(merged_state(kept, runtime.carried), live)
    if state == kept:
        return  # what is kept holds this turn's state already
    try:
        data, moved = _fitted(state)
        for name, blob in moved.items():  # before the turn's file names them
            if name not in objects:
                await files.put(f"{folder}/{CARRIED_OBJECTS}", name, blob, source=CARRIED_FOLDER)
        await files.put(folder, _kept_name(runtime), data, source=CARRIED_FOLDER)
    except Exception as exc:
        problem = f"{type(exc).__name__}: {exc}"
        log.warning(
            "run %s: what the conversation carries was not kept: %s", runtime.run_id, problem
        )
        return
    for name in read:  # superseded: what each held is in this turn's file
        try:
            await files.remove(folder, name)
        except Exception as exc:  # left: merged again by the next turn, and removed then
            log.warning(
                "run %s: a superseded file of what the conversation carries was not removed: "
                "%s: %s",
                runtime.run_id,
                type(exc).__name__,
                exc,
            )
    if objects or moved:
        await _swept(files, folder, runtime)


async def _swept(files: Any, folder: str, runtime: Runtime) -> None:
    """The objects of files moved out (:data:`CARRIED_OBJECTS`) that no turn's file in
    ``folder`` names any more removed — a file a turn deleted or changed, an object a turn
    sent and then failed to keep its file for. Read after the turn's file is kept and those it
    supersedes removed, and none removed when a turn's file cannot be read, or is gone by the
    time it is read (a newer one, not listed, may name any of them): a conversation's turns
    run one at a time (``identity.queued_with``), so no other turn keeps a file meanwhile."""
    try:
        listed = await files.files(folder)
        named: set[str] = set()
        for name in sorted(n for where, n, size in listed if where == folder and size):
            data = await files.read(folder, name)
            if data is None:
                return  # superseded meanwhile: what names what is not known
            found = json.loads(data)
            named |= _named(found) if isinstance(found, dict) else set()
        for name in sorted(_objects_in(listed, folder) - named):
            await files.remove(f"{folder}/{CARRIED_OBJECTS}", name)
    except Exception as exc:  # left for the next turn's sweep
        log.warning(
            "run %s: the files a conversation no longer carries were not removed: %s: %s",
            runtime.run_id,
            type(exc).__name__,
            exc,
        )


def _unmarked(state: dict[str, Any], live: set[tuple[str, str]]) -> dict[str, Any]:
    """``state`` without the deletion markers (an entry ``None``: Deep Agents' deleted file)
    no file kept in the store could bring back — none of those this turn read holds the entry,
    and they are superseded by the file it keeps — so markers do not pile up turn after turn."""
    return {
        channel: {k: v for k, v in value.items() if v is not None or (channel, k) in live}
        if isinstance(value, dict)
        else value
        for channel, value in state.items()
    }


def _fitted(state: dict[str, Any]) -> tuple[bytes, dict[str, bytes]]:
    """``state`` as the JSON of a turn's file in the store, within :data:`CARRIED_BYTES`: its
    files (:data:`CARRIED_CUT`) moved out, the largest first, as far as needed — each named in
    the turn's file (:data:`CARRIED_REF`) and kept whole as an object of its own — the rest
    inline; and the objects to keep, by name (:func:`_moved_out`). A state past the bound with
    every file moved out is refused (``ValueError``)."""
    data = json.dumps(state).encode()
    cut = state.get(CARRIED_CUT)
    moved: dict[str, bytes] = {}
    if len(data) > CARRIED_BYTES and isinstance(cut, dict):
        sizes = {path: len(json.dumps([path, entry]).encode()) for path, entry in cut.items()}
        over = len(data) - CARRIED_BYTES
        refs: dict[str, Any] = {}
        for path in sorted(sizes, key=lambda p: (-sizes[p], p)):
            if cut[path] is None:
                continue  # a deletion marker: nothing to move
            name, blob = _moved_out(cut[path])
            moved[name], refs[path] = blob, {CARRIED_REF: name}
            over -= sizes[path] - len(json.dumps([path, refs[path]]).encode())
            if over <= 0:
                break
        data = json.dumps({**state, CARRIED_CUT: {**cut, **refs}}).encode()
    if len(data) > CARRIED_BYTES:
        raise ValueError(f"{len(data)} bytes, over the {CARRIED_BYTES} bytes kept")
    return data, moved


def _moved_out(entry: Any) -> tuple[str, bytes]:
    """A file moved out of a turn's file: its object's name — its content's SHA-256, so the
    same file is the same object — and its bytes (the entry as JSON)."""
    blob = json.dumps(entry, sort_keys=True).encode()
    return f"{hashlib.sha256(blob).hexdigest()}.json", blob


async def _worked(
    agent: Agent,
    runtime: Runtime,
    input: Any,
    *,
    pending: Pending | None,
    resolution: InterruptResolution | None,
    unresumable: ConfigurationError | None,
    observe: Callable[[PromptContext | None], None] | None,
    streaming: bool,
) -> tuple[Extracted, PromptContext | None]:
    """The attempt's work: its tool set (the harness's tools, the framework's own) and what is
    pushed into its input, then — its hooks told it starts — the framework; what it produced,
    and the memory context it was given."""
    await sandbox.conversation_folder(runtime)  # a CLI given no folder works in its chat's
    tools = await agent.tools_for(runtime)
    runtime.toolbox = {t.name: t for t in tools}
    runtime.native = await agent.native_tools(runtime)
    await schedules.held(runtime)  # the limits it is told, where it is offered a schedule tool
    if stored.looks(runtime):
        # the memory context, and — read meanwhile — the files kept for the run's user
        pushed, files, fired = await asyncio.gather(
            agent.push(runtime), stored.note(runtime), own_runs.note(runtime)
        )
        stored.told(runtime, files)
        past_runs.told(runtime, fired)
        past_runs.told(runtime, past_runs.earlier(runtime))  # once push said who keeps turns
        # a CLI's own tools (a read that asks nobody) find them in its folder from the start
        await query.files_on_disk(runtime)
    else:
        pushed = await agent.push(runtime)
    tools.extend(await skills.told(runtime))  # the skill tools for those a slot leaves out
    if observe is not None:
        observe(pushed)
    if unresumable is not None:
        raise unresumable
    await agent.hooks.started(runtime)
    # what its hooks added as it starts (``tools.use``) is offered with the rest
    tools = list(runtime.toolbox.values())
    if actions.asked(runtime):  # a shown view's action: its one call, no model step
        return Extracted(answer=await actions.turn(runtime)), pushed
    paused = await schedules.stale(runtime)  # its schedule paused before it began: said
    input = schedules.expiring(runtime, input)
    if paused is not None or await background.stale(runtime):  # else told already: nothing
        return Extracted(answer=paused or schedules.NO_REPORT), pushed
    extracted = await _invoked(
        agent,
        runtime,
        tools,
        input,
        pending=pending,
        resolution=resolution,
        streaming=streaming,
    )
    return extracted, pushed


async def _cancelled(
    agent: Agent, runtime: Runtime, journal: Journal, job: Job | None, exc: asyncio.CancelledError
) -> bool:
    """The attempt's task was cancelled: whether its worker stopped it at the end of the run's
    working time (it ends ``TIMEOUT``) — else the cancellation propagates, unless a model call
    stalled (its watchdog cancelled it: that is the attempt's error, :func:`_stalled`).

    ``agent.cancel`` ends the run CANCELLED with its reason, and its task goes on; otherwise
    the caller went away (a closed stream): the run ends here. A worker's run is the worker's
    to end — CANCELLED here only when someone asked (its heartbeat said so); stopped for its
    lease or a release, the worker ends it. Stopped by its worker at the end of its working
    time (the worker's clock and the attempt's end together, the worker's first), it ends
    TIMEOUT here, as when the attempt's own clock ends it. Whatever it writes, or nothing as
    its worker hands the run back, comes after the spending save under way
    (``Runtime.spending_ended``)."""
    await runtime.spending_ended()
    task = asyncio.current_task()
    assert task is not None
    stalled = STALLED in exc.args and runtime.stalled is not None
    stopped = not stalled and _out_of_time(job, exc)
    if not (stalled or stopped) and (runtime.cancelled is None or task.uncancel()):
        # a sub-agent's run its parent's clock cut off ends with its parent, as it ends
        # (``children.end_children``): out of time
        settles = (job is None and not _parent_out_of_time(runtime)) or (
            job is not None and job.cancel_requested and RELEASED not in exc.args
        )
        identity, events = runtime.identity, runtime.events
        ended = settles and await _settle_cancelled(
            agent, identity, events, runtime.worker_id, spent=budget.spent(runtime), runtime=runtime
        )
        await _ended_with_children(
            agent, runtime, journal, RunStatus.CANCELLED, ended=ended, cut_off=True
        )
        if ended:
            await _let_go(journal, identity.run_id)
            await sandbox.ended(agent, journal.sandbox, identity.run_id, runtime.added)
        raise exc
    return stopped


def _parent_out_of_time(runtime: Runtime) -> bool:
    """Whether the run whose call this one works in (a sub-agent's parent) is past its time:
    its clock is what cut this attempt off."""
    parent = runtime.parent
    return parent is not None and parent.ends_at is not None and time.monotonic() >= parent.ends_at


def _children_kept(runtime: Runtime, journal: Journal, *, cut_off: bool) -> list[str]:
    """The children that do not end with ``runtime``'s run. None when someone cancelled it: a
    cancelled run ends all its children. When its caller went away (``cut_off``: a closed
    stream), the helpers it handed on past its attempt (``Journal.handed_on``: a Claude
    subagent working in the background of its session, a Deep Agents async task), which are
    their keepers' to end. However else it ended, its conversation's background tasks too:
    the turn's end is not theirs (:func:`background.of_turn`)."""
    if runtime.cancelled is not None:
        return []
    if cut_off:
        return list(journal.handed_on)
    return [*journal.handed_on, *background.of_turn(runtime)]


async def _ended_with_children(
    agent: Agent,
    runtime: Runtime,
    journal: Journal,
    status: RunStatus,
    *,
    ended: bool,
    cut_off: bool = False,
    error: AgentError | None = None,
) -> None:
    """The attempt ended its run ``status`` (``ended``: here — not ended, or taken over,
    elsewhere already): the children it still has open — a sub-agent's run its call was
    working on, a helper a framework spawned in the foreground, one an earlier attempt left
    paused — end with it, as it ended (``children.end_children``), but those it keeps
    (:func:`_children_kept`). Out of time or failed (its ``error``: a stalled model call's
    too), they end with that status and error; cancelled, they are cancelled with its reason;
    answered without them, they are cancelled (:data:`ENDED_FIRST`). The run has ended
    already: a run store that cannot be read now is logged, and the run's result stands.
    A run stopped here that the store had ended first (not ``ended``, ``Runtime.cancelled``)
    writes nothing: only the keepers of the helpers it handed on stop
    (``children.stop_kept``)."""
    cancelled = runtime.cancelled
    if not ended:
        if cancelled is not None:
            # stopped here for a run the store ended first (``Harness._lost``): whoever ended
            # it there ends its children in the store; what this process keeps at work for
            # the helpers it handed on stops here
            for child in journal.handed_on:
                try:
                    await children.stop_kept(agent, child, cancelled)
                except Exception as exc:  # the others stop all the same; the run's end stands
                    log.warning("run %s: %s not stopped: %s", runtime.run_id, child, exc)
        return
    await children.children_ended(
        agent,
        runtime.run_id,
        runtime.tenant,
        status=status,
        reason=cancelled or (None if cut_off else ENDED_FIRST),
        error=error,
        kept=_children_kept(runtime, journal, cut_off=cut_off),
        cancelled=cancelled is not None,
    )


def _stalled(runtime: Runtime) -> Exception | None:
    """The step that stalled (``Runtime.model_started``'s watchdog), as the attempt's error —
    whether its cancellation reached the attempt, or the framework wrapped it in an error of
    its own or swallowed it — its cancellation taken back. ``None`` when none stalled (or the
    run was cancelled: that is its ending)."""
    if runtime.stalled is None or runtime.cancelled is not None:
        return None
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        task.uncancel()
    return runtime.stalled


#: What a worker's clock may leave of the working time as it stops an attempt: asyncio runs a
#: timer that is due within the clock's resolution (a nanosecond) early.
STOPPED_EARLY: Final = 1e-6


def _out_of_time(job: Job | None, cancelled: asyncio.CancelledError) -> bool:
    """Whether a worker stopped the attempt (``cancelled``) because the run's working time is
    up — not because someone cancelled it, its lease was lost or the worker released it."""
    left = None if job is None else job.remaining_seconds
    return (
        job is not None
        and not job.cancel_requested
        and RELEASED not in cancelled.args
        and left is not None
        and left <= STOPPED_EARLY
    )


def _timeout_error(
    runtime: Runtime, limits: Budget | None, ended: bool, error: Exception | None
) -> AgentError | None:
    """The attempt's time-out error when it ran out of time: its clock ended it, its worker did
    (``ended``), or what failed it failed past the run's time — a call bounded by what was left
    of it (a model call's ``TimeoutError``) fires with the clock, and its error may reach the
    attempt first."""
    late = error is not None and runtime.ends_at is not None and time.monotonic() >= runtime.ends_at
    return limits.error if limits is not None and (ended or late) else None


def _traced_end(span: Any, runtime: Runtime, result: Result) -> None:
    """How the attempt ended, and what the run spent, on its span (``telemetry.concluded``)."""
    asked = result.interrupt
    interrupt = (
        None
        if asked is None
        else {
            "id": asked.interrupt_id,
            "reason": asked.reason.value,
            "question": asked.question,
            "assignee": asked.assignee,
            "tool": None if asked.tool_call is None else asked.tool_call.tool,
            "component": asked.component,
            "options": [o if isinstance(o, str) else o.value for o in asked.options] or None,
        }
    )
    error = None if result.error is None else (result.error.code, result.error.message)
    if error is None and runtime.cancelled is not None:
        error = ("CANCELLED", runtime.cancelled)
    concluded(
        span,
        result.status.value,
        budget.spent(runtime),
        root=runtime.parent is None,
        error=error,
        interrupt=interrupt,
    )


def _traced(runtime: Runtime) -> RunTrace:
    """The attempt as its ``invoke_agent`` span says it: a sub-agent's in its parent's trace."""
    return RunTrace(
        run_id=runtime.run_id,
        agent_id=runtime.agent_id,
        tenant=runtime.tenant,
        user=runtime.user,
        thread=runtime.conversation,
        framework=runtime.agent.adapter.name,
        attempt=runtime.attempt,
        version=runtime.agent.version,
        parent=None if runtime.parent is None else runtime.parent.run_id,
    )


async def _concluded(
    agent: Agent,
    runtime: Runtime,
    journal: Journal,
    extracted: Extracted | None,
    *,
    pushed: PromptContext | None,
    error: Exception | None,
    timed_out: AgentError | None,
) -> Result:
    """Record how the attempt ended: cancelled, out of time, paused, failed or answered — the
    graph state its conversation carries kept first (:func:`_kept_state`). The run's sandbox
    is paused with the run, and deleted when the run ends — unless agent-runs runs it again
    (:func:`_again`). Written after the spending save under way (``Runtime.spending_ended``)."""
    await runtime.spending_ended()
    if runtime.lease_lost:
        # another worker may hold the run now (a framework may have swallowed the error)
        raise LeaseLostError(
            f"{runtime.worker_id} lost the lease on {runtime.run_id}: nothing written",
            code="LEASE_LOST",
            status=409,
        )
    await _kept_state(agent, runtime)
    try:
        stopped = runtime.cancelled is not None or timed_out is not None
        paused = None if stopped else _pause(runtime, extracted, error)
    except ConfigurationError as exc:  # a graph's interrupt asks what cannot be asked
        paused, error = None, exc
    if paused is not None:
        await sandbox.paused(runtime)
        return await _paused(agent, runtime, journal, paused, extracted)
    ended = True  # here: not ended, or taken over, elsewhere already
    if runtime.cancelled is not None:
        ended = await _settle_cancelled(
            agent,
            runtime.identity,
            runtime.events,
            runtime.worker_id,
            reason=runtime.cancelled,
            spent=budget.spent(runtime),
            runtime=runtime,
        )
        said = _transcript(runtime, extracted, RunStatus.CANCELLED)
        await agent.recorded_run(runtime, said)  # what it said so far
        result = Result(run_id=runtime.run_id, status=RunStatus.CANCELLED)
    elif timed_out is not None:
        log.warning("run %s timed out: %s", runtime.run_id, timed_out.message)
        await agent.hooks.failed("run", TimeoutError(timed_out.message))
        result = await _failed(agent, runtime, timed_out, extracted, status=RunStatus.TIMEOUT)
    elif error is not None:
        failure = _settled(_failure(error, agent.adapter.name), runtime)
        log.warning("run %s failed: %s", runtime.run_id, failure.message, exc_info=error)
        await agent.hooks.failed("run", error)
        result = await _failed(agent, runtime, failure, extracted)
    elif (unanswered := _unanswered(agent, runtime, extracted)) is not None:
        log.warning("run %s failed: %s", runtime.run_id, unanswered.message)
        result = await _failed(agent, runtime, unanswered, extracted)
    else:
        assert extracted is not None
        result = await _answered(agent, runtime, extracted, pushed)
    if not _again(runtime, result):
        # the run's end is final: its open children end with it, as it ended
        await _ended_with_children(
            agent, runtime, journal, result.status, ended=ended, error=result.error
        )
        await _let_go(journal, runtime.run_id)
        await sandbox.ended(agent, journal.sandbox, runtime.run_id, runtime.added)
    return result


async def _ended_first(
    agent: Agent,
    runtime: Runtime,
    journal: Journal,
    extracted: Extracted | None,
    found: RunRecord,
) -> Result:
    """The attempt came to its end, or was stopped here (a refused heartbeat), after the run
    store had ended the run (``found``: its hold lapsed while the store was away, its time
    limit, a cancel on another process): the run ends as the store says. What it said is kept
    in its conversation, and what it leaves at work or behind goes, as for one cancelled here
    (:func:`_concluded`)."""
    log.warning("run %s ended %s in its run store first", runtime.run_id, found.status.value)
    runtime.cancelled = stopping.ended_elsewhere(found)
    result = await _as_the_store_ended(agent, runtime.events, found)
    said = _transcript(runtime, extracted, found.status, error=found.error)
    await agent.recorded_run(runtime, said)
    await _ended_with_children(agent, runtime, journal, result.status, ended=False)
    await _let_go(journal, runtime.run_id)
    await sandbox.ended(agent, journal.sandbox, runtime.run_id, runtime.added)
    return result


async def _answered(
    agent: Agent, runtime: Runtime, extracted: Extracted, pushed: PromptContext | None
) -> Result:
    """The run answered: what it wrote for its user kept (``sandbox.delivered``), before its
    sandbox goes, then its success recorded. Whatever goes wrong with its files, the run ends:
    it fails, said why (a lost lease aside: another worker has the run)."""
    try:
        await sandbox.delivered(runtime, extracted.answer)
        await sandbox.folder_within_budget(runtime)
    except LeaseLostError:
        raise
    except Exception as exc:
        log.warning("run %s: its files were not kept: %s", runtime.run_id, exc)
        return await _failed(agent, runtime, AgentError.of(exc), extracted)
    return await _succeeded(agent, runtime, extracted, pushed)


def _failure(error: Exception, source: str) -> AgentError:
    """``error`` as the run's, reported by ``source``: a model server's refusal of a request over
    its window (``budget.refused_size``) has one code whatever framework made the call
    (``budget.CONTEXT_TOO_LARGE``), the server's own words its message, and is not run again: the
    same request is refused again. A ``HarnessError`` that is not the model's (a tool's) keeps
    its own code."""
    failure = AgentError.of(error, source=source)
    ours = isinstance(error, HarnessError) and not isinstance(error, ModelError)
    if ours or budget.refused_size(error) is None:
        return failure
    over = {
        "code": budget.CONTEXT_TOO_LARGE,
        "category": ErrorCategory.MODEL,
        "retryable": False,
    }
    return failure.model_copy(update=over)


def _settled(failure: AgentError, runtime: Runtime) -> AgentError:
    """``failure`` as the run reports it. Who tries a failed model call again has one owner:
    where the framework did (``Runtime.model_failures``: the model failed again after its
    own retry — LangChain's ``ModelRetryMiddleware``, a retrying node), a failure that still
    ends the attempt is not one a retry may pass, and the run store does not run the whole
    run again on top of those tries. Any other failure as it is: with no retry of the
    framework's, a retryable one is run again by a worker."""
    if failure.retryable and runtime.model_failures > 1:
        return failure.model_copy(update={"retryable": False})
    return failure


def _unanswered(agent: Agent, runtime: Runtime, extracted: Extracted | None) -> AgentError | None:
    """Why a model's run that would end ``SUCCESS`` with no answer (none, or blank text) ends
    ``ERROR`` instead (``budget.NO_ANSWER``), and what its last reply did: reached its output
    limit (``Runtime.cut_off``), or said nothing. Reported as a success, an empty answer hid the
    failure (the break-and-fix gate's two LangGraph turns). ``None``: it answered, its budget
    was spent (``PARTIAL`` says so), no model replied in it (a graph of nodes with no model
    answers with its state), or the target is a function (it returns what it returns)."""
    assert extracted is not None
    answer = extracted.answer
    if agent.adapter.name in NO_MODEL or runtime.budget_spent is not None:
        return None
    if answer is not None and not (isinstance(answer, str) and not answer.strip()):
        return None
    if not budget.spent(runtime)["model_calls"]:
        return None
    why = UNANSWERED_CUT if runtime.cut_off else UNANSWERED
    return AgentError(
        code=budget.NO_ANSWER,
        category=ErrorCategory.MODEL,
        message=f"the run ended with no answer: {why}",
        source=cast("ErrorSource", agent.adapter.name),  # every adapter's name is a source
    )


def _again(runtime: Runtime, result: Result) -> bool:
    """Whether agent-runs runs the run again after this attempt: a queued run (a worker's)
    that failed with an error that may pass."""
    error = result.error
    return runtime.worker_id is not None and error is not None and error.retryable


def _versioned(agent: Agent, runtime: Runtime, started_on: str | None) -> None:
    """A run continued by another version of the agent than the one that started it goes
    on, with a warning naming both."""
    if started_on is None or agent.version is None or started_on == agent.version:
        return
    message = (
        f"run {runtime.run_id} was started by {agent.id} {started_on} and continues on "
        f"{agent.version}"
    )
    log.warning("%s", message)
    runtime.events.warning("agent_version", message)


def _emitter(
    agent: Agent,
    identity: Identity,
    attempt: int,
    listener: Callable[[RunEvent], None] | None,
    job: Job | None,
) -> RunEvents:
    """The attempt's events: to ``listener``, and — agent-runs keeping runs' events — to the
    run's log, so any replica streams them (``runlog.py``)."""
    events = RunEvents(identity.context(), attempt)
    if listener is not None:
        events.listen(listener)
    store = event_log(agent.harness.runs)
    if store is not None:
        worker = None if job is None else job.worker_id
        ended = (
            None
            if job is not None
            else functools.partial(agent.harness._lost, identity.run_id, identity.tenant)
        )
        log_ = RunLog(
            store,
            identity.run_id,
            tenant=identity.tenant,
            worker_id=worker,
            events=events,
            ended=ended,
        )
        events.record(log_)
        events.unsent = log_.unsent
    return events


def _started(
    agent: Agent,
    runtime: Runtime,
    record: RunRecord,
    resolution: InterruptResolution | None,
) -> dict[str, Any] | None:
    """The attempt begins: whoever follows the run here (``agent.events``) listens, its
    ``RUN_STARTED``, the person's decision it goes on with (returned, for its span), and a
    warning when another version of the agent started it."""
    events = runtime.events
    events.decided = runtime.replay.journal.decisions  # kept past the end (``trail.py``)
    events.cut = lambda call_id, whole: _cut(runtime, call_id, whole)  # for the results route
    for watching in agent.watchers(runtime.run_id):
        events.listen(watching)
    events.emit(RunEventType.RUN_STARTED, data={"agent_id": runtime.agent_id})
    decision = _decision(resolution)
    if decision is not None:
        events.custom(DECISION, **decision)
    _versioned(agent, runtime, record.agent_version)
    return decision


def _cut(runtime: Runtime, call_id: str, whole: Any) -> None:
    """The whole result a cut ``TOOL_CALL_RESULT`` of ``call_id`` stands for: named for the
    results route by its call (``Replay.cut``), and kept for that route alone where the run
    keeps it no other way (``Journal.keep_cut``: a framework kept it itself)."""
    text = text_of(whole)
    ref = content_key("result", text)
    runtime.replay.cut(call_id, whole, ref)
    runtime.replay.journal.keep_cut(f"{results.PREFIX}/{ref}", text)


def _decision(resolution: InterruptResolution | None) -> dict[str, Any] | None:
    """A person's decision an attempt goes on with, as its ``decision`` event says it."""
    if resolution is None:
        return None
    return {
        "interrupt_id": resolution.interrupt_id,
        "decision": resolution.decision.value,
        "reviewer": resolution.reviewer,
        "comment": resolution.comment,
        "remember": resolution.remember,
    }


async def _unheld(
    agent: Agent, identity: Identity, journal: Journal, resolution: InterruptResolution | None
) -> ConfigurationError | None:
    """A checkpointed graph's pause resumes in place only where its checkpointer still holds it
    (an ``InMemorySaver`` is the pausing process's). Where it does not, a pause of the harness's
    own (an approval, an ``ask``) is answered from the journal instead — the graph runs again
    from its input, as without a checkpointer — and a graph's own pause (its ``interrupt()``,
    the HITL middleware's), which only the checkpointer can answer, is the error the attempt
    fails with."""
    pending = journal.pending
    if (
        resolution is None
        or pending is None
        or pending.native_id is None
        or pending.native_state is not None  # a serialised run (OpenAI Agents) travels along
        or await holds(agent.target, identity.conversation, pending.native_id, journal)
    ):
        return None
    if pending.key in (FOREIGN, HITL):
        return PauseNotHeld(
            f"the graph's checkpointer no longer holds the pause {pending.native_id} of thread "
            f"{identity.thread}: the framework's own pending approval or question was held in "
            "memory by its checkpointer (an InMemorySaver keeps it in the process that paused "
            "it), and only the checkpointer can answer it. Resume it in the process that "
            "paused it, or make such pauses durable: give every process a shared durable "
            "checkpointer (langgraph-checkpoint-postgres's AsyncPostgresSaver)"
        )
    log.info("run %s: its checkpointer lost the pause; answered from the journal", identity.run_id)
    journal.pending = pending.model_copy(update={"native_id": None})
    return None


def _replay(journal: Journal, resolution: InterruptResolution | None) -> Replay:
    """The cursor this attempt reads the journal with, the resolution filed where the
    re-run will ask for it (or left to the framework, when it resumes from its own state)."""
    pending = journal.pending
    goes_on = False
    if resolution is not None and pending is not None:
        held = pending.interrupt.payload or {}
        journal.approved_in_framework(
            resolution, hitl_approved(held, resolution) if is_hitl(held) else None
        )
        if is_hitl(held):
            journal.rejected_in_framework(hitl_rejected(held, resolution))
        # from the framework's serialised run, the attempt goes on where the run paused
        goes_on = bool(pending.native_state)
        if goes_on and not governance_held(pending):
            journal.pending = None
        else:
            # a checkpointed graph is handed it by its framework too; filed here, a later
            # question in the same call knows it was this one's (``Runtime.interrupt``)
            journal.answered(resolution)
    return Replay(journal, goes_on=goes_on)


async def _invoked(
    agent: Agent,
    runtime: Runtime,
    tools: list[Tool],
    input: Any,
    *,
    pending: Pending | None,
    resolution: InterruptResolution | None,
    streaming: bool,
) -> Extracted:
    """The framework's part: its input (resumed where it paused), the run's tools in its
    format, and what it produced."""
    adapter, target = agent.adapter, agent.target
    history, pushed = runtime.history or (), runtime.pushed_context
    prepared = adapter.prepare_input(target, input, pushed, history)
    native_input = prepared
    if pending is not None and resolution is not None:
        native_input = adapter.resume_input(target, native_input, pending, resolution)
        call = pending.call
        if native_input is prepared and call is not None and pending.interrupt.tool_call is None:
            # run again from its input (a function, a graph with no checkpointer) after a
            # question a tool asked: a model asked again may decide otherwise, and the answer
            # reaches it only through that call. It is told which, with the run's context
            add_context(runtime, resumed_call(call, call.tool, denied=False, asked=True))
            native_input = adapter.prepare_input(target, input, runtime.pushed_context, history)
    run_tools = [] if adapter.fixed_tools else tools
    if adapter.narrows == "run":
        run_tools = [t for t in run_tools if runtime.offers(t.name)]
    invocation = Invocation(runtime, run_tools, convert(adapter.tool_format, run_tools))
    produced = await _execute(agent, native_input, invocation, streaming=streaming)
    # the input had no place for it: handed on as it was (an adapter may hand on a copy); a
    # graph sent it with each model call instead (``notes_per_call``) is never handed it here
    handed = not getattr(adapter, "notes_per_call", False)
    if pushed and handed and (prepared is input or prepared == input):
        agent.unreached(runtime)
    return adapter.extract(target, produced)


async def _execute(
    agent: Agent, native_input: Any, invocation: Invocation, *, streaming: bool
) -> Any:
    adapter, target = agent.adapter, agent.target
    if not streaming:
        return await adapter.invoke(target, native_input, invocation)
    events = invocation.runtime.events
    message_id = answer_id(invocation.runtime.conversation, invocation.runtime.run_id)
    opened = False
    output: Any = None
    async for item in adapter.stream(target, native_input, invocation):
        if isinstance(item, Output):
            output = item.value
            continue
        if not opened:
            events.text(RunEventType.TEXT_MESSAGE_START, message_id)
            opened = True
        events.text(RunEventType.TEXT_MESSAGE_CONTENT, message_id, delta=item)
    if opened:
        events.text(RunEventType.TEXT_MESSAGE_END, message_id)
    return output


def _pause(
    runtime: Runtime, extracted: Extracted | None, error: BaseException | None
) -> Pending | None:
    native = extracted.pause if extracted is not None else None
    if runtime.pending is not None:
        if native is not None:
            # the framework's handle of this pause (calls made at once may each have asked)
            ids = native.ids or {}
            native_id = ids.get(
                runtime.pending.interrupt.interrupt_id,
                runtime.pending.native_id or native.native_id,  # a handle it knows already
            )
            return runtime.pending.model_copy(
                update={"native_id": native_id, "native_state": native.state}
            )
        # the framework gave no handle of this pause: one a tool noted (an agent tool's own
        # SDK gate, its child run's) is not this run's to resume, which the journal answers
        return runtime.pending.model_copy(update={"native_id": None})
    if native is None:
        return None
    return _foreign(runtime, native)


def _foreign(runtime: Runtime, native: NativePause) -> Pending:
    """A pause the framework raised on its own: an SDK approval, or a graph's ``interrupt``."""
    runtime._asked += 1
    ident = interrupt_id(runtime.run_id, runtime.attempt, runtime._asked)
    if native.tool is not None:
        # the framework goes on from its saved run: what the calls before read stays read
        helpers = runtime.helpers
        runtime.replay.paused(since=None if helpers is None else helpers.begun_again())
        interrupt = Interrupt(
            interrupt_id=ident,
            tenant_id=runtime.tenant,
            run_id=runtime.run_id,
            reason=InterruptReason.APPROVAL,
            question=f"Approve {native.tool}?",
            tool_call=ToolCall(
                tool=native.tool, args=native.args or {}, idempotency_key=native.native_id
            ),
            # a call a helper's work holds (an agent tool's own tool): the helper, whose run
            # recorded it
            payload=held(runtime),
        )
        return Pending(
            key=native.tool,
            interrupt=interrupt,
            native_id=native.native_id,
            native_state=native.state,
        )
    value = native.value
    if is_hitl(value):
        return _middleware_approval(runtime, ident, native)
    asked = Question.described(value)  # what ask(...) takes, mapped the one way ask maps it
    if asked.schema is None and native.schema is not None:
        # the answer the graph takes (``interrupt(response_schema=...)``): checked on the resume
        # (``answer_problem``), so one that does not fit is asked again, not run
        asked = dataclasses.replace(asked, expects=native.schema)
    interrupt = Interrupt(
        interrupt_id=ident,
        tenant_id=runtime.tenant,
        run_id=runtime.run_id,
        payload=value if isinstance(value, dict) else {"value": value},
        **asked.fields(),
    )
    return Pending(key=FOREIGN, interrupt=interrupt, native_id=native.native_id)


def _middleware_approval(runtime: Runtime, ident: str, native: NativePause) -> Pending:
    """LangChain's ``HumanInTheLoopMiddleware`` (Deep Agents' ``interrupt_on``) paused on the
    calls it holds — a batch, or one call (``interrupt_mode="per_call"``): an approval of the
    first, asked in the library's own words (``hitl_said``: each call's description, the plan,
    the decisions it takes — said, not offered as options, which would leave an answer or the
    middleware's own decisions no room), the whole request (every call, each one's
    ``allowed_decisions``, or the schema of the decision a per-call request takes, and the
    agent's plan: ``PLAN``) in the payload; the resume answers all of them."""
    request = json.loads(json.dumps(native.value, default=str))
    if native.schema is not None:
        request[DECISION_SCHEMA] = native.schema
    if native.plan:
        request[PLAN] = json.loads(json.dumps(native.plan, default=str))
    name, args = hitl_calls(request)[0]
    interrupt = Interrupt(
        interrupt_id=ident,
        tenant_id=runtime.tenant,
        run_id=runtime.run_id,
        reason=InterruptReason.APPROVAL,
        question=hitl_said(request),
        tool_call=ToolCall(tool=name, args=args, idempotency_key=native.native_id),
        payload=request,
    )
    return Pending(key=HITL, interrupt=interrupt, native_id=native.native_id)


async def _paused(
    agent: Agent,
    runtime: Runtime,
    journal: Journal,
    pending: Pending,
    extracted: Extracted | None,
) -> Result:
    journal.pending = pending
    interrupt = pending.interrupt
    await _engines_of_found(runtime, journal)
    checkpoint = await journal.checkpoint(
        agent.harness.runs.artifacts,
        runtime.run_id,
        worker_id=runtime.worker_id,
        tenant=runtime.tenant,
    )
    events = runtime.events

    def last() -> None:
        events.emit(RunEventType.INTERRUPT, data=interrupt.awaiting())
        events.finished(RunOutcome.INTERRUPT, interrupt=interrupt, spent=budget.spent(runtime))

    await events.settle(
        last,
        lambda: _recorded(
            agent,
            runtime.run_id,
            runtime.tenant,
            lambda: agent.harness.runs.pause(
                interrupt, checkpoint=checkpoint, worker_id=runtime.worker_id
            ),
            lambda r: r.awaiting is not None and r.awaiting.interrupt_id == interrupt.interrupt_id,
        ),
    )
    metrics.run_finished(runtime.agent_id, RunOutcome.INTERRUPT.value)
    if runtime.parent is None and runtime.conversation != runtime.run_id:
        agent.waiting_in.add(runtime.conversation)  # its next turns are told what waits
    said = _transcript(runtime, extracted, RunStatus.PAUSED)
    await agent.recorded_run(runtime, said)  # what it said so far
    return Result(run_id=runtime.run_id, status=RunStatus.PAUSED, interrupt=interrupt)


async def _failed(
    agent: Agent,
    runtime: Runtime,
    error: AgentError,
    extracted: Extracted | None,
    *,
    status: RunStatus = RunStatus.ERROR,
) -> Result:
    """The run ended ``ERROR`` — or ``TIMEOUT``, out of time — with ``error``."""
    error = await schedules.failed(agent, runtime, error)
    outcome = RunOutcome.TIMEOUT if status is RunStatus.TIMEOUT else RunOutcome.ERROR
    events = runtime.events

    def last() -> None:
        events.emit(RunEventType.RUN_ERROR, error=error)
        events.finished(outcome, error=error, spent=budget.spent(runtime))

    await events.settle(last, lambda: _ended(agent, runtime, status, error=error))
    metrics.run_finished(runtime.agent_id, outcome.value)
    await agent.recorded_run(runtime, _transcript(runtime, extracted, status, error=error))
    await agent.recorded_outcome(runtime, status, error.message)
    return Result(run_id=runtime.run_id, status=status, error=error)


async def _succeeded(
    agent: Agent, runtime: Runtime, extracted: Extracted, pushed: PromptContext | None
) -> Result:
    answer = extracted.answer
    if runtime.budget_spent is not None:
        return await _partial(agent, runtime, extracted)
    # a scheduled run with nothing to report (or reported already) is not delivered, and
    # neither is a background task's outcome a turn of the conversation told already
    if quiet := schedules.quiet(runtime, answer) or background.quiet(runtime, answer):
        answer = schedules.NO_REPORT
    await runtime.events.settle(
        lambda: runtime.events.finished(
            RunOutcome.SUCCESS, result=jsonable(answer), spent=budget.spent(runtime)
        ),
        lambda: _ended(agent, runtime, RunStatus.SUCCESS, output=jsonable(answer)),
    )
    metrics.run_finished(runtime.agent_id, RunOutcome.SUCCESS.value)
    if not quiet:  # in the conversation, checked and judged only when delivered
        await agent.recorded_run(runtime, _transcript(runtime, extracted, RunStatus.SUCCESS))
    await agent.recorded_outcome(runtime, RunStatus.SUCCESS, None)
    if not quiet:
        await agent.grounded(runtime, answer, pushed)
        await agent.judged(runtime, answer, pushed)
    if runtime.code_mode_scripts:
        await agent.imported_code_mode_calls(runtime)
    return Result(run_id=runtime.run_id, status=RunStatus.SUCCESS, answer=answer)


async def _partial(agent: Agent, runtime: Runtime, extracted: Extracted) -> Result:
    """An answer given when the run's budget was spent (``budget.py``): what it could do,
    recorded ``PARTIAL``; the result's error ``BUDGET_EXCEEDED`` (and the ``budget`` warning
    event) says which limit."""
    answer = extracted.answer
    error = AgentError(
        code=budget.BUDGET_EXCEEDED,
        category=ErrorCategory.POLICY,
        message=f"the run's budget is spent: {runtime.budget_spent}",
    )
    runtime.events.warning("budget", error.message)
    await runtime.events.settle(
        lambda: runtime.events.finished(
            RunOutcome.PARTIAL, result=jsonable(answer), spent=budget.spent(runtime)
        ),
        # the run record carries no error for a PARTIAL run (the contract): the warning event
        # and the recorded outcome say why
        lambda: _ended(agent, runtime, RunStatus.PARTIAL, output=jsonable(answer)),
    )
    metrics.run_finished(runtime.agent_id, RunOutcome.PARTIAL.value)
    await agent.recorded_run(runtime, _transcript(runtime, extracted, RunStatus.PARTIAL))
    await agent.recorded_outcome(runtime, RunStatus.PARTIAL, error.message)
    return Result(run_id=runtime.run_id, status=RunStatus.PARTIAL, answer=answer, error=error)


async def _ended(agent: Agent, runtime: Runtime, status: RunStatus, **fields: Any) -> None:
    error = fields.get("error")
    stopped = {"status": status.value, "error": None if error is None else error.message}
    kept = await _history_kept(
        agent,
        runtime.identity,
        runtime.worker_id,
        runtime.replay.journal,
        runtime.parent,
        refused=runtime.session_refused,
        tools=runtime.kept_from,
        fetched=runtime.kept_at,
        ending=(stopped, budget.spent(runtime)),
        facts=functools.partial(_facts, runtime),
    )
    await _recorded(
        agent,
        runtime.run_id,
        runtime.tenant,
        lambda: agent.harness.runs.finish(
            runtime.run_id,
            status,
            worker_id=runtime.worker_id,
            tenant=runtime.tenant,
            **fields,
            **kept,
        ),
        lambda r: r.status is status,
    )


def _facts(runtime: Runtime) -> dict[str, Any]:
    """What the record of ``runtime``'s run says of it beyond its journal (``past_runs.about``),
    with the skills its model read."""
    return past_runs.about(runtime, sandbox.skills_read(runtime))


async def _history_kept(
    agent: Agent,
    identity: Identity,
    worker_id: str | None,
    journal: Journal | None,
    parent: Runtime | None,
    *,
    tools: Mapping[str, str],
    fetched: Mapping[str, datetime] | None = None,
    refused: bool = False,
    ending: tuple[Mapping[str, Any], Mapping[str, float]] | None = None,
    facts: Callable[[], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """What an ending sends to keep the run's checkpoint past its end: for an agent whose
    ended runs are rewound (``h.wrap(rewindable=)``), the journal as it ends, saved; for a
    conversation's turn whose session lives in its journal (:func:`_resumable`: Claude's,
    kept as the SDK's session store), that session and its transcripts alone, which the
    conversation's next turn on a worker that kept none resumes (:func:`_last_turns_session`)
    — not one its provider refused for good (``refused``: ``Runtime.session_refused``). A
    conversation's turn hands on the large results the conversation keeps (:func:`_handed`;
    ``tools``: the tool each of its own came from), by reference, in that journal — or, for
    any other agent, in a journal of them alone — which its next turn reads on any server
    (:func:`_handed_on`). A sub-agent's run has no history of its own; nothing for any
    other. Every top-level run keeps what it did, as ``ending`` says it stopped and what it
    spent, with ``facts`` (:func:`_facts`, read only then) (``trail.py``): an artifact its kept
    checkpoint names (:attr:`Journal.trail`), the kept journal of a rewindable agent redacted
    as that record is — not a child run at work apart from its parent
    (``identity.parent_run``: a background task's, whose ``parent`` is not in this process),
    whose parent keeps its own."""
    if parent is not None or journal is None:
        return {}
    if identity.conversation != identity.run_id:
        journal.result_refs = await _handed(
            agent, identity, worker_id, journal, tools, fetched=fetched or {}
        )
    record = None
    if ending is not None and identity.parent_run is None:
        record = await trail.kept(
            agent.harness.runs.artifacts,
            identity.run_id,
            journal,
            stopped=ending[0],
            spent=ending[1],
            worker_id=worker_id,
            tenant=identity.tenant,
            facts={"conversation": identity.conversation, **(facts() if facts else {})},
            budget=agent.harness.settings.history_chars,
        )
    if agent.rewindable:
        kept = _redacted(journal)
    elif not refused and _resumable(agent, identity, journal):
        kept = _session_only(journal)
        kept.engine = journal.engine
        kept.result_refs = journal.result_refs
    elif journal.result_refs or journal.cut_refs:  # what a screen reads its results by
        kept = Journal(result_refs=journal.result_refs)
    elif record is not None:  # what it did, alone: named in the ending's checkpoint, nothing saved
        return {"keep_checkpoint": True, "checkpoint": {TRAIL: record.model_dump(mode="json")}}
    else:
        return {}
    kept.trail = record
    kept.cut_refs = journal.cut_refs  # which stored result each cut preview stands for
    kept.cut_stored = journal.cut_stored  # and those stored for the results route alone
    kept.named = journal.named  # the names its sub-agents told their tables by (``subagents``)
    checkpoint = await kept.checkpoint(
        agent.harness.runs.artifacts, identity.run_id, worker_id=worker_id, tenant=identity.tenant
    )
    agent.results.handed[_piece(checkpoint)] = (kept.result_refs, kept.named)
    return {"keep_checkpoint": True, "checkpoint": checkpoint}


def _redacted(journal: Journal) -> Journal:
    """A rewindable agent's journal as kept past its end: each call's arguments and result in
    its trajectory as the redactor gives them (``trail.masked``), as its record keeps them —
    the run's own journal, which its attempt may still read, unchanged."""
    kept = journal.model_copy()
    kept.trajectory = [
        (
            call.model_copy(update={"args": trail.masked(call.args)}),
            outcome.model_copy(update={"output": trail.masked(outcome.output)}),
        )
        for call, outcome in journal.trajectory
    ]
    return kept


def _resumable(agent: Agent, identity: Identity, journal: Journal) -> bool:
    """Whether a conversation's turn ``journal`` holds a session any worker can resume: the
    framework keeps one (``Adapter.sessions``) and its transcript is in the journal (the
    Claude Agent SDK's, whose session store is the journal: ``JournalSessions``; an ACP
    agent's lives on its own machine, and options that keep their own store keep it there)."""
    return (
        agent.adapter.sessions
        and identity.conversation != identity.run_id
        and journal.session is not None
        and bool(journal.transcripts.get(journal.session))
    )


def _session_only(journal: Journal) -> Journal:
    """``journal``'s session and the transcripts a resume restores with it (its own and its
    subagents', ``JournalSessions``), what it last took of the run's note — while that is this
    session's (a forked, new or re-run session took none of it) —, and the background runs at
    work in it the session was not told the end of (:func:`_in_background`): nothing of the
    run's calls, which are its own."""
    session = journal.session
    assert session is not None
    note = journal.session_note
    return Journal(
        session=session,
        transcripts={
            name: list(entries)
            for name, entries in journal.transcripts.items()
            if name == session or name.startswith(f"{session}/")
        },
        session_note=note.model_copy(deep=True) if note and note.session == session else None,
        in_background=_in_background(journal),
    )


def _in_background(journal: Journal) -> list[str]:
    """The background runs a conversation's next turn is to know of: those its earlier turns
    handed on, and this turn's."""
    return list(dict.fromkeys([*journal.in_background, *journal.handed_on]))


async def _recorded(
    agent: Agent,
    run_id: str,
    tenant: str,
    write: Callable[[], Awaitable[RunRecord]],
    holds: Callable[[RunRecord], bool],
) -> None:
    """Write the pause or the ending. The runs client retries a write whose answer was lost,
    and agent-runs answers a repeat with the stored record; a store that refuses the repeat
    instead (``ConflictError``) is read, and when the run already is what was written, it was
    written — the run is not failed, queued again or executed again because an answer got
    lost on the way. A run the store ended otherwise first is told so (``stopping.EndedFirst``).
    A lost lease (``LeaseLostError``, not a conflict) is never read away. An ending is kept
    as the agent's later turns read it (``conversation.ended_here``), not read back."""
    try:
        written = await write()
    except ConflictError:
        record = await agent.harness.runs.get(run_id, tenant=tenant)
        if record is None or not holds(record):
            if record is not None and record.status.final:
                raise stopping.EndedFirst(record) from None
            raise
        log.info("run %s was already recorded as %s", run_id, record.status.value)
        return
    if written.status.final and written.thread_id != run_id and a_turn(written):  # a chat's turn
        conversation.ended_here(agent, written)


def _transcript(
    runtime: Runtime,
    extracted: Extracted | None,
    status: RunStatus,
    *,
    error: AgentError | None = None,
) -> list[Said]:
    """The attempt's messages: the question, then what the agent said - its tool calls and
    their results too, where the framework reports them (where it reports no transcript of
    its own, a function calling ``agent.tools``: the calls its journal ran, then its answer) -
    with the run's record of them
    (:func:`_with_facts`), a failed run's ``error`` among it."""
    said = _reported(runtime, extracted)
    # the question as the framework kept it (a graph's middleware may have redacted it)
    task = (extracted.asked if extracted is not None else None) or runtime.task
    # a rewound run's question is the one its run was asked: recorded once, under that id
    first = runtime.rewound_from
    ident = None if first is None else question_id(runtime.conversation, first)
    # a child run's question is the hand-off of the agent above it, not the person's words
    handed = runtime.identity.parent_run is not None
    origin = SCHEDULE if runtime.scheduled is not None else None
    asked = (
        [Said(Speaker.USER, task, id=ident, delegated=handed, origin=origin)]
        if runtime.task
        else []
    )
    if not asked and runtime.notification is not None:  # a notification it was given to say
        asked = [runtime.notification]
    # a message steered into the run that its framework does not report: after the question
    reported = {s.id for s in said}
    steered = [
        Said(Speaker.USER, s.text, id=question_id(runtime.conversation, s.run_id))
        for s in runtime.steers
        if question_id(runtime.conversation, s.run_id) not in reported
    ]
    messages = identified(
        [*asked, *steered, *said], runtime, answered=status is not RunStatus.PAUSED
    )
    return _with_facts(messages, runtime, status, error)


def _reported(runtime: Runtime, extracted: Extracted | None) -> list[Said]:
    """What the agent said as its framework reports it; where it reports no transcript of its
    own (a function), the calls its journal ran and then its answer."""
    said: list[Said] = list(extracted.transcript) if extracted is not None else []
    if not said and extracted is not None and isinstance(extracted.answer, str):
        # a click's turn answers with its call's output (``actions.turn``): its call's result
        # says it, never an answer repeating it
        repeats = actions.asked(runtime)
        answer = (
            [Said(Speaker.ASSISTANT, extracted.answer)] if extracted.answer and not repeats else []
        )
        said = [*_journaled(runtime), *answer]
    return said


def _journaled(runtime: Runtime) -> list[Said]:
    """The calls the run's journal ran, each as the assistant's call and its result: the steps
    of a turn whose framework reports none (a function calling ``agent.tools``), so its
    conversation's later turns read them as any other turn's (memory's steps list, the run
    store's earlier turns)."""
    said: list[Said] = []
    for n, (call, outcome) in enumerate(runtime.replay.journal.trajectory):
        ident = call.idempotency_key or f"{runtime.run_id}:{n}"
        said.append(Said(Speaker.ASSISTANT, "", tool_calls=(Called(ident, call.tool, call.args),)))
        said.append(Said(Speaker.TOOL, text_of(outcome.output), tool_call_id=ident))
    return said


#: What a person's decision on a tool call is, in the run record's words.
DECIDED: Final = {
    InterruptDecision.APPROVE.value: "a tool call approved",
    InterruptDecision.EDIT.value: "a tool call approved with edits",
    InterruptDecision.REJECT.value: "a tool call rejected",
    InterruptDecision.CANCEL.value: "the run abandoned at a question",
}


def _with_facts(
    said: list[Said], runtime: Runtime, status: RunStatus, error: AgentError | None = None
) -> list[Said]:
    """``said`` with what the run's journal records of it (``Said.facts``, plain values: the
    service's custom metadata nests two levels at most): each tool result its call's status,
    seconds and sources (the trajectory's outcome of the same call, matched by content in
    order, as the journal matches calls), when it was fetched (``Runtime.fetched``: the one
    place a fetch time is kept, ``snapshots``) and how long its tool says its value stays
    current, and the last message the run's status, its seconds so far, the approvals given
    and, a run that failed, why (:data:`ERROR_SAID` of its error's message: "why did my report
    fail?" is answered from it, as any "why" is) — what the memory service's steps list of the
    turn shows (not when it is a tool result: a run stopped at a call keeps that call's own).
    A result no recorded call matches carries nothing (a harness reader's call is recorded as
    any call is: ``tools.results.recorded``)."""
    journal = runtime.replay.journal
    outcomes: dict[str, list[tuple[Any, ToolOutcome]]] = {}
    for call, outcome in journal.trajectory:
        outcomes.setdefault(call_key(call.tool, call.args), []).append((call, outcome))
    calls = {c.id: c for s in said for c in s.tool_calls}
    out: list[Said] = []
    for s in said:
        called = calls.get(s.tool_call_id or "")
        found = outcomes.get(call_key(called.name, dict(called.arguments))) if called else None
        if s.role is not Speaker.TOOL or not found:
            out.append(s)
            continue
        call, outcome = found.pop(0)
        facts: dict[str, Any] = {"status": outcome.status.value}
        if outcome.latency_ms is not None:
            facts["seconds"] = round(outcome.latency_ms / 1000, 3)
        sources = "; ".join(
            ", ".join(str(c[k]) for k in ("name", "date", "link") if c.get(k))
            for c in outcome.metadata.get(SOURCES) or ()
        )
        if sources:
            facts["sources"] = sources
        # by the key its record has: the model's call id, else (a graph's tool node ran it)
        # what the call is (``bridge``)
        fetched = runtime.fetched.get(call.idempotency_key or "")
        if fetched is not None:
            facts[snapshots.FETCHED] = fetched.strftime(snapshots.TIME)
        age = snapshots.declared_max_age(runtime, called.name) if called else None
        if age is not None:
            facts[snapshots.MAX_AGE] = age
        out.append(dataclasses.replace(s, facts=facts))
    if not out or out[-1].role is Speaker.TOOL:
        return out
    began = runtime.started_at
    run: dict[str, Any] = {"status": status.value}
    if error is not None and error.message:
        run["error"] = error.message[:ERROR_SAID]
    if began is not None:
        run["seconds"] = round((snapshots.now() - began).total_seconds(), 3)
    approvals = [
        DECIDED[a["decision"]]
        for answers in journal.answers.values()
        for a in answers
        if a.get("decision") in DECIDED
    ] + ["a tool call approved in the framework's own gate"] * len(journal.approved)
    run["approvals"] = "; ".join(approvals) or "none"
    out[-1] = dataclasses.replace(out[-1], facts=run)
    return out


async def _let_go(journal: Journal | None, run_id: str) -> None:
    """The files the run made in its agent's folder removed as it ends (``query.let_go``), off
    the loop — no thread at all for a run that made none (most)."""
    if journal is not None and journal.results_made:
        await asyncio.to_thread(query.let_go, journal, run_id)


async def _settle_cancelled(
    agent: Agent,
    identity: Identity,
    events: RunEvents,
    worker_id: str | None,
    *,
    spent: dict[str, float],
    reason: str | None = None,
    runtime: Runtime | None = None,
) -> bool:
    """End the run ``CANCELLED`` (a cancelled run carries no error: the ``reason`` —
    ``agent.cancel``'s, a person's — goes on its ``RUN_FINISHED`` event and in the log, with
    what it ``spent`` until then), and say whether it was ended here (not ended, or taken
    over, elsewhere already): its open children then end with it
    (:func:`_ended_with_children`, its caller's to call). A run ``agent.cancel`` stopped here
    (``Agent.cancelling``) is cancelled in the store once its log has its last events — the
    store keeps why, and who asked — and ended by its holder, this process, when the store
    only asked it to stop (a store that holds runs answers so for a held run). An attempt
    stopped here whose run the store had ended with another status ends as the store says
    (:func:`_ended_otherwise`), before anyone is told it was cancelled."""
    runs = agent.harness.runs
    journal, parent = (None, None) if runtime is None else (runtime.replay.journal, runtime.parent)

    async def finish() -> None:
        tools = {} if runtime is None else runtime.kept_from
        fetched = {} if runtime is None else runtime.kept_at
        stopped = {"status": RunStatus.CANCELLED.value, "reason": reason}
        kept = await _history_kept(
            agent,
            identity,
            worker_id,
            journal,
            parent,
            tools=tools,
            fetched=fetched,
            ending=(stopped, spent),
            facts=None if runtime is None else functools.partial(_facts, runtime),
        )
        await runs.finish(
            identity.run_id,
            RunStatus.CANCELLED,
            worker_id=worker_id,
            tenant=identity.tenant,
            **kept,
        )

    async def end() -> None:
        if identity.run_id in agent.cancelling:
            asked = agent.cancelling[identity.run_id]
            record = await runs.cancel(identity.run_id, reason=asked, tenant=identity.tenant)
            if record.status.final:
                return
        await finish()

    async def write() -> bool:
        written = await stopping.unless_ended(end())
        if not written:
            log.info("run %s was ended or taken over elsewhere; nothing written", identity.run_id)
            if runtime is not None and reason is not None:  # stopped, its caller still there
                await _ended_otherwise(agent, runtime)
        return written

    if reason is not None:
        log.info("run %s was cancelled: %s", identity.run_id, reason)
    said: dict[str, Any] = {"spent": spent}
    if reason is not None:
        said["reason"] = reason
    ended = await events.settle(lambda: events.finished(RunOutcome.CANCELLED, **said), write)
    metrics.run_finished(identity.agent_id, RunOutcome.CANCELLED.value)
    return ended


async def _ended_otherwise(agent: Agent, runtime: Runtime) -> None:
    """The run store refused the ``CANCELLED`` of an attempt stopped here: when it had ended the
    run with another status (``holder_lost``, its time limit) the run ends so here too
    (``stopping.EndedFirst``). The stop stands when the run is cancelled there as well, another
    holder has it, or the store cannot be read now."""
    try:
        found = await agent.harness.runs.get(runtime.run_id, tenant=runtime.tenant)
    except RunsError as exc:
        log.warning("run %s not read back after it was stopped: %s", runtime.run_id, exc)
        return
    if found is not None and found.status.final and found.status is not RunStatus.CANCELLED:
        raise stopping.EndedFirst(found)


def jsonable(value: Any) -> Any:
    """An answer as a run record stores it (a dataclass as its fields: a LangGraph state)."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable_python(value, fallback=str)
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value
