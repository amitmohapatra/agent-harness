"""A conversation across runs: its earlier turns, a message sent while it is busy, and the id
each of its messages keeps.

A conversation is a user's thread (``identity.conversation_key``: its tenant's, its user's
and its thread's); each run with ``thread=`` is a turn of it. Who keeps its history across
runs is ADR 0003's decision (point 6), unchanged: the framework's own thread when the target
keeps one, else the memory service's window. Where neither does — memory off, a target that
keeps no thread — the run store already holds every turn (its question, its answer):
:func:`earlier` reads them, so a follow-up still has the conversation (ADR 0005).

A message sent to a conversation one of whose runs works does what its ``mode`` says
(:class:`Mode`): it waits its turn (``queue``, the default — what a second message always
did), it cancels the working run and continues the conversation from there (``interrupt``,
wherever that run works), or it is given to the working run at its framework's next step
(``steer``: the target's ``Adapter.steers``), and that run's answer answers it. A target
with no hook between two of its steps steers nothing, and nothing reaches a run working in
another process: the message waits its turn instead, said once per agent. The turns are taken
in the order of the run store's line (``line``), on whichever process each message arrives.

Every message has an id (:func:`message_id`): a digest of the conversation and the message's
own name in it — the run's question (``<run>:input``), its answer (``<run>:answer``, the id
its text streams under), a tool call's result (``result:<call>``), an assistant message's
calls (``call:<first call>``), anything else the run said by what it said
(``<run>:said:...``, :func:`said_id`) — so the same message keeps its id across a resume, a
replay and a cleared tool result, and two conversations never share one (:func:`identified`).
A paused attempt has not answered: its last message is what it said, not the run's answer,
so the answer the resumed attempt gives takes the answer's id (the memory service keeps the
first message of an id it has seen, so a draft under it would stand for the answer).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import itertools
import json
import logging
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import Interrupt, InterruptDecision, InterruptResolution, RunStatus
from trellis.harness import snapshots
from trellis.harness.bounded import LRU, SAID_ONCE
from trellis.harness.frontend import Frontend
from trellis.harness.governance.decision import CONVERSATION, reach
from trellis.harness.history import Said, Speaker, notification_in
from trellis.harness.identity import Identity, turn_user
from trellis.harness.line import Here
from trellis.harness.runs import lists_several, refused_several

if TYPE_CHECKING:
    from trellis.contracts import RunRecord
    from trellis.harness.agent import Agent
    from trellis.harness.line import Cache, Line
    from trellis.harness.runtime import Runtime
    from trellis.runs import ResolutionEntry, RunSummary

log = logging.getLogger("trellis.harness")

#: The tokens the earlier turns :func:`earlier` replays may take where the model's window is
#: not known (``Agent.conversation_budget`` says none): a size, never a count of turns — half of
#: the smallest window the harness offers its long-task tools in (``automatic.MIN_WINDOW``,
#: 32,000), so the request still holds its instructions, tools and reply on any model it runs.
#: A chat of short turns (200 tokens each) replays its newest 80.
EARLIER_TOKENS: Final = 16_000
#: What a run's stream says (an ``earlier_turns`` warning) when the conversation's oldest turns
#: are left out of what the harness replays of it, and why there is no room for them.
LEFT_OUT: Final = (
    "the conversation's oldest turns are left out of what the model is given: its newest "
    "{kept} fit the {budget} tokens earlier turns may take ({why})"
)
WINDOW_KNOWN: Final = "what the request leaves of the model's window of {window}"
WINDOW_UNKNOWN: Final = (
    "the model's window is not known: ReAct(context_window=), or a context_window attribute on "
    "the agent or its model, says it"
)
#: How many of the store's newest runs of a thread and an ending one listing page holds
#: (:func:`earlier`, :func:`waiting`): other users' threads named alike are among them.
EARLIER_PAGE: Final = 50
#: The most pages of an ending :func:`earlier` lists before it stops (1,000 runs of the thread):
#: a bound on what one turn reads where turns cost almost nothing or many users share a thread
#: name, past which the older turns are not replayed whatever the budget.
EARLIER_PAGES: Final = 20
#: A run's answered interrupts read at once, for what the person allowed (:func:`allowed`).
RESOLUTIONS_PAGE: Final = 50
#: The endings whose question and answer are a turn of the conversation; a cancelled run's
#: question is one too (an ``interrupt`` continues from it), with no answer.
ANSWERED: Final = frozenset({RunStatus.SUCCESS, RunStatus.PARTIAL})
ASKED: Final = ANSWERED | {RunStatus.CANCELLED}
#: The endings of the turns the conversation's earlier turns are read for (:func:`ended`): those
#: :data:`ASKED`, and a turn that failed or ran out of time — the list of earlier turns says its
#: steps and how it ended (``chats``); a replay holds it not (no answer, nor a question replayed).
ENDED: Final = ASKED | {RunStatus.ERROR, RunStatus.TIMEOUT}
#: The ``RunStart.metadata`` key a run sent with ``mode="steer"`` keeps the run it was given
#: to under (its answer is that run's: :func:`earlier` keeps it once).
STEERED_INTO: Final = "steered_into"
#: The metadata key of a background task's run (``background``): ``{"name", "agent",
#: "thread"}`` — the sub-agent's name, and the agent and the chat thread that started it (and
#: that chat's front end, :data:`~trellis.harness.frontend.FRONTEND`, when it had one). Such a
#: run is a turn of the task's own conversation (:func:`a_turn`).
BACKGROUND: Final = "trellis_background"
#: The prefix of a background task's own thread (``background.start``): a task's runs, its
#: follow-ups too, are on it, while a sub-agent's call in the foreground is on its caller's
#: thread (``Agent._start``) — what tells the two apart in a run store's listing.
TASK_THREAD: Final = "task_"
#: The reason a run cancelled by a message sent with ``mode="interrupt"`` ends with.
INTERRUPTED: Final = "interrupted by a newer message of the conversation"
#: The context's line for what an earlier turn of the conversation still waits on a person for
#: (:func:`waiting`): each paused run's question, the call it holds back and when it was asked
#: (:data:`ASKED_AT`).
WAITING: Final = (
    "An earlier turn of this conversation still waits for the user, so it has not happened "
    "yet: {waiting}. The user's new message is not their answer to it (they answer it where "
    "it was asked): do not do it again, and do not say it was done."
)
#: When a waiting question was asked, after it (``snapshots.said_at``: as the conversation's
#: other times are said): "when did I ask for that?" is answered from it.
ASKED_AT: Final = "(asked {at})"
#: Said once to a framework's own session told of a wait (:data:`WAITING`) that no longer
#: waits — answered, or ended — (``bridges.note``): it keeps what it was told, and a wait
#: that is merely not said again would still wait there.
WAIT_ENDED: Final = "An earlier turn no longer waits for the user (answered or ended): {ended}."


def a_turn(record: RunRecord) -> bool:
    """Whether ``record``'s run is a turn of its conversation, given the earlier ones and given
    to the later ones: a run of no parent, or a background task's (:data:`BACKGROUND`: a turn
    of the task's own conversation, whichever turn of the chat started it or sent it new
    instructions) — never a sub-agent's call, a child run that sees nothing of its parent's
    conversation and is no turn of one."""
    return record.parent_run_id is None or BACKGROUND in record.metadata


def of_this(record: RunRecord, runtime: Runtime) -> bool:
    """Whether ``record``'s run is a turn (:func:`a_turn`) of ``runtime``'s conversation: of its
    agent, and of its tenant, user and chat — the same conversation key
    (``Identity.conversation``). What a turn reads of an earlier one by reference (the large
    results it kept: ``tools.query.load``) is read only from such a run."""
    return (
        a_turn(record)
        and record.agent_id == runtime.agent_id
        and Identity.of(record).conversation == runtime.conversation
    )


class Mode(StrEnum):
    """What a message sent to a conversation one of whose runs works in this process does."""

    #: it waits for that run to end, then runs (the default)
    QUEUE = "queue"
    #: that run is cancelled; the message continues the conversation from there
    INTERRUPT = "interrupt"
    #: it is given to that run at its framework's next step, and that run's answer answers
    #: it (a target that cannot take it: ``QUEUE``)
    STEER = "steer"


# --------------------------------------------------------------------------- message ids
def message_id(conversation: str, native: str) -> str:
    """The harness's id of the message named ``native`` in ``conversation``."""
    digest = hashlib.sha256(f"{conversation}\0{native}".encode()).hexdigest()
    return f"msg_{digest[:32]}"


def question_id(conversation: str, run_id: str) -> str:
    """The id of the question run ``run_id`` was asked (a message steered into another run
    keeps its own run's)."""
    return message_id(conversation, f"{run_id}:input")


def answer_id(conversation: str, run_id: str) -> str:
    """The id of run ``run_id``'s answer: the one its text streams under, and the one it is
    written to memory with."""
    return message_id(conversation, f"{run_id}:answer")


def result_id(conversation: str, call_id: str) -> str:
    """The id of the result of tool call ``call_id``: its ``TOOL_CALL_RESULT``'s message."""
    return message_id(conversation, f"result:{call_id}")


def said_id(conversation: str, run_id: str, said: Said, occurrence: int) -> str:
    """The id of a message run ``run_id`` said that names nothing else (an assistant's words
    on the way, a result with no call id): by who said what, and which time it said it
    (``occurrence``, from 0) — the same on every attempt that says it again (a resumed graph
    sends its whole transcript), and another for anything said differently."""
    digest = hashlib.sha256(f"{said.role.value}\0{said.content}".encode()).hexdigest()[:16]
    return message_id(conversation, f"{run_id}:said:{digest}:{occurrence}")


def identified(said: Sequence[Said], runtime: Runtime, *, answered: bool = True) -> list[Said]:
    """An attempt's messages (its question first, when it has one) each with its id: one
    named already keeps it (a steered message, an earlier turn); the question is the run's
    input; a tool result the call it answers; an assistant message that calls tools its
    first call; the last thing the assistant said without one, the run's answer — when the
    attempt ``answered`` (a paused one has not: it answers on its resume); anything else
    what it said (:func:`said_id`)."""
    conversation, run_id = runtime.conversation, runtime.run_id
    last = max(
        (n for n, s in enumerate(said) if s.role is Speaker.ASSISTANT and not s.tool_calls),
        default=-1,
    )
    seen: dict[tuple[Speaker, str], int] = {}
    out: list[Said] = []
    for n, s in enumerate(said):
        if s.id is not None:
            found = s.id
        elif s.role is Speaker.USER and n == 0:
            found = question_id(conversation, run_id)
        elif s.role is Speaker.TOOL and s.tool_call_id:
            found = result_id(conversation, s.tool_call_id)
        elif s.tool_calls:
            found = message_id(conversation, f"call:{s.tool_calls[0].id}")
        elif n == last and answered:
            found = answer_id(conversation, run_id)
        else:
            occurrence = seen.get((s.role, s.content), 0)
            seen[(s.role, s.content)] = occurrence + 1
            found = said_id(conversation, run_id, s, occurrence)
        out.append(dataclasses.replace(s, id=found))
    return out


# --------------------------------------------------------------------------- earlier turns
async def allowed(runtime: Runtime) -> Mapping[str, str | None]:
    """What the person allowed for this conversation: the tools (``governance.decision.reach``)
    whose approval offered :data:`~trellis.harness.governance.decision.CONVERSATION` and was
    answered with it, in any run of this tenant, user and thread — whichever agent or worker
    ran it, a child run's and a resumed run's included — as the run store keeps every answered
    interrupt (``resolutions``, append-only) — each with the shape of the tool its latest
    such answer was given for (``bridge.SPEC_DIGEST`` on the question's call; ``None``: not
    named). Read once per attempt, and only when a call asks; a run with no conversation of its
    own has none."""
    if runtime.allowed is None:
        runtime.allowed = await _allowed(runtime)
    return runtime.allowed


async def _allowed(runtime: Runtime) -> Mapping[str, str | None]:
    thread = runtime.thread
    if thread is None or thread == runtime.run_id:
        return {}
    runs, tenant = runtime.agent.harness.runs, runtime.tenant
    found: dict[str, tuple[datetime, str | None]] = {}
    # the user's own runs (``user=``): other users' chats of the same name are never read
    async for summary in runs.iterate(thread_id=thread, user=runtime.user, tenant=tenant):
        record = await runs.get(summary.run_id, tenant=tenant)
        # a schedule's fire, of no ``user_id``, is its owner's turn (``turn_user``)
        if record is None or turn_user(record) != runtime.user or record.last_resolution is None:
            continue
        cursor: str | None = None
        while True:
            page = await runs.resolutions(
                record.run_id, cursor=cursor, limit=RESOLUTIONS_PAGE, tenant=tenant
            )
            for entry in page.items:
                covered = _allowing(entry)
                kept = found.get(covered or "")
                if covered is not None and (kept is None or entry.recorded_at >= kept[0]):
                    found[covered] = (entry.recorded_at, _shape_of(entry))  # the latest holds
            if (cursor := page.next_cursor) is None:
                break
    return {covered: shape for covered, (_, shape) in found.items()}


def _shape_of(entry: ResolutionEntry) -> str | None:
    """The shape of the tool an answer was given for, as its question's call names it
    (``bridge.SPEC_DIGEST``); ``None``: a question asked before shapes were named."""
    call = entry.interrupt.tool_call
    shape = (call.model_extra or {}).get("spec_digest") if call is not None else None
    return shape if isinstance(shape, str) else None


def _allowing(entry: ResolutionEntry) -> str | None:
    """What one answered interrupt allowed for the conversation, if anything."""
    interrupt, resolution = entry.interrupt, entry.resolution
    call = interrupt.tool_call
    if (
        call is None
        or not remembered(interrupt, resolution)
        or resolution.decision is not InterruptDecision.APPROVE
        or resolution.remember != "run"
    ):
        return None
    return reach(call.tool, interrupt.assignee)


def remembered(interrupt: Interrupt, resolution: InterruptResolution) -> bool:
    """Whether the answer to a call's approval covers the tool's later calls (``remember``
    beyond ``"once"``): where the question offered it
    (:data:`~trellis.harness.governance.decision.CONVERSATION`), or offered no choices of its
    own (a framework's own approval, such as the OpenAI Agents SDK's ``needs_approval``: its
    ``always_approve``)."""
    if resolution.remember == "once" or interrupt.tool_call is None:
        return False
    return not interrupt.options or CONVERSATION.value in interrupt.option_values


async def earlier(
    runtime: Runtime,
    *,
    whole: bool = False,
    held: Set[str] = frozenset(),
    spare: int = 0,
    replayed: bool = True,
) -> list[Said]:
    """The conversation's earlier turns, oldest first, as the run store keeps them: each
    turn's question and answer (a cancelled turn's question alone), of this agent, tenant,
    user and thread — the run's own and other users' left out — within the tokens the model's
    window leaves them (:func:`replay_budget`), spent as the memory service spends its
    window's (:func:`_fitted`): the newest always, no gap, the oldest off first — never a
    count of turns. ``whole``: a turn this process kept the transcript of
    (``Agent.results``) is that transcript — its tool calls and their results too, the
    figures behind its answer — for a follow-up ("why was that?", "redo it with X"); ``spare``:
    the tokens of the budget's context part the run's context leaves unused
    (``Agent.unused_context``), which those transcripts may take too — never the turns chosen.
    ``held``: the message ids the caller has of the conversation already (memory's window:
    ``Agent.caught_up``) — only the turns after the newest one among them are given, none
    when the newest is, or when none of the listed turns is among them (nothing says where
    they would go). ``replayed``: they are what the run's model is given of the conversation, so
    the older turns left out are said on the run's stream (:data:`LEFT_OUT`); ``False`` where
    they are only read. A run with no conversation of its own, or a sub-agent's call, has none."""
    past = await ended(runtime)
    found = [turn for turn in past.turns if turn.status in ASKED]
    if not found:
        return []
    conversation = runtime.conversation
    if held:  # newest first: the turns before the first one the caller holds are the newer
        newer = list(
            itertools.takewhile(
                lambda turn: _lacking(held, conversation, turn.run_id), reversed(found)
            )
        )
        found = newer[::-1] if len(newer) < len(found) else []
    records = found
    kept = runtime.agent.results.turns(conversation) if whole else {}
    turns: list[list[Said]] = []
    previous: Any = None
    for record in records:
        # a run steered into another ran no attempt of its own: it has no transcript kept
        transcript = kept.get(record.run_id) if record.status in ANSWERED else None
        if transcript:
            turns.append(list(transcript))
            previous = record
            continue
        # a turn of the chat's own for a background task's outcome asked its notification
        told = notification_in(record.input)
        asked = dataclasses.replace(
            told or Said(Speaker.USER, text_of(record.input)),
            id=question_id(conversation, record.run_id),
        )
        answer = record.output if record.status in ANSWERED else None
        if (
            previous is not None
            and record.steered_into == previous.run_id
            and answer == previous.output
        ):
            # given to that run: its answer is this one's
            turns[-1].insert(len(turns[-1]) - 1, asked)
            continue
        turns.append([asked])
        previous = None
        if answer not in (None, ""):
            turns[-1].append(
                Said(Speaker.ASSISTANT, text_of(answer), id=answer_id(conversation, record.run_id))
            )
            previous = record
    budget = replay_budget(runtime)
    fitted = _fitted(turns, budget, spare)
    # ``held``: the caller has the turns before these (memory's window)
    if replayed and (len(fitted) < len(turns) or (past.dropped and not held)):
        _left_out(runtime, len(fitted), budget)
    return [s for turn in fitted for s in turn]


def _left_out(runtime: Runtime, kept: int, budget: int) -> None:
    """The run's stream says, once, that the conversation's oldest turns are left out of its
    replay (:data:`LEFT_OUT`): its newest ``kept`` are within ``budget``."""
    window = runtime.agent.model_window
    why = WINDOW_UNKNOWN if window is None else WINDOW_KNOWN.format(window=window)
    said = LEFT_OUT.format(kept=kept, budget=budget, why=why)
    if runtime.events.warned.get("earlier_turns") != said:
        runtime.events.warning("earlier_turns", said)


def replay_budget(runtime: Runtime) -> int:
    """The tokens the conversation's earlier turns may take where the harness replays them:
    what the run's next request leaves of the model's window (``Agent.conversation_budget``),
    else :data:`EARLIER_TOKENS`."""
    found = runtime.agent.conversation_budget(runtime)
    return EARLIER_TOKENS if found is None else found


@dataclass(frozen=True, slots=True)
class Ended:
    """The conversation's earlier turns a replay holds (:func:`ended`), and whether it has
    older ones past them."""

    turns: tuple[Turn, ...] = ()
    #: older turns are past the budget (or past :data:`EARLIER_PAGES`): not among ``turns``
    older: bool = False
    #: some of those are turns a replay would hold (:data:`ASKED`), left out of it
    dropped: bool = False


async def ended(runtime: Runtime) -> Ended:
    """The conversation's earlier turns that ended (:data:`ENDED`: asked, failed or out of
    time), oldest first, that a replay holds: those whose question and answer fit
    :func:`replay_budget`, from the newest back (:func:`_fitted`'s first pass) — of this agent,
    tenant, user and thread, the run's own and a sub-agent's call's left out (:func:`a_turn`:
    a background task's runs are turns of its conversation); read once an attempt
    (``Runtime.turns``). A run with no conversation of its own, or a sub-agent's call (a run
    in its parent's call: ``Runtime.parent``), has none."""
    thread = runtime.thread
    if runtime.parent is not None or thread is None or thread == runtime.run_id:
        return Ended()
    if runtime.turns is None:
        budget = replay_budget(runtime)
        # one listing of every ending (a store that lists one status at a time: one an ending)
        together = await _together(runtime, thread, budget)
        if together is None:
            asked, older, bound = await _listed(runtime, thread, ASKED, budget)
        else:
            asked, (older, bound) = _ending(together[0], ASKED), together[1:]
        # the replay's budget is the asked turns' alone: a turn that failed or ran out of
        # time is never replayed, and is said when it is not older than the replay's oldest
        fits = len(_fitted([_text(turn) for turn in asked], budget))
        replayed = asked[len(asked) - fits :]
        since = replayed[0].created_at if replayed else None
        if together is None:
            unanswered, cut, _ = await _listed(runtime, thread, ENDED - ASKED, budget, since)
        else:
            unanswered, cut = _not_older(_ending(together[0], ENDED - ASKED), since)
        turns = sorted([*replayed, *unanswered], key=lambda turn: turn.created_at)
        dropped = fits < len(asked) or bound
        if older and len(asked) == 1:
            # a listing stopped at one turn over the budget by itself did not see those before it
            dropped = dropped or await _has_others(runtime, asked[0].run_id)
        runtime.turns = Ended(tuple(turns), older or cut or dropped, dropped)
    return runtime.turns


async def _has_others(runtime: Runtime, run_id: str) -> bool:
    """Whether the conversation has a turn a replay would hold (:data:`ASKED`) beside
    ``run_id``'s, among its newest (:func:`_turns_of`)."""
    async for summary in _turns_of(runtime):
        if summary.status in ASKED and summary.run_id != run_id:
            return True
    return False


def _ending(turns: Sequence[Turn], endings: Set[RunStatus]) -> list[Turn]:
    """Those of ``turns`` that ended one of ``endings``, in their order."""
    return [turn for turn in turns if turn.status in endings]


def _not_older(turns: Sequence[Turn], since: datetime | None) -> tuple[list[Turn], bool]:
    """Those of ``turns`` not older than ``since`` (all, without it), and whether any is."""
    kept = [turn for turn in turns if since is None or turn.created_at >= since]
    return kept, len(kept) < len(turns)


async def _together(
    runtime: Runtime, thread: str, budget: int
) -> tuple[list[Turn], bool, bool] | None:
    """The conversation's turns that ended (:data:`ENDED`), oldest first, in one listing of
    every ending (:func:`_asked`, and what it says of older ones) — ``None`` where
    the run store lists one status at a time (``runs.lists_several``: an agent-runs older than
    several statuses refuses them before it lists any run, once a client), whose turns are
    listed an ending at a time (:func:`_listed`)."""
    runs = runtime.agent.harness.runs
    if not lists_several(runs):
        return None
    try:
        found, older, bound = await _asked(runtime, thread, ENDED, budget)
    except Exception as exc:
        if refused_several(runs, exc):
            return None
        raise
    return sorted(found, key=lambda turn: turn.created_at), older, bound


async def _listed(
    runtime: Runtime,
    thread: str,
    endings: Set[RunStatus],
    budget: int,
    since: datetime | None = None,
) -> tuple[list[Turn], bool, bool]:
    """The conversation's turns that ended one of ``endings`` (:func:`_asked`), oldest first,
    and what it says of older ones."""
    found: list[Turn] = []
    older = bound = False
    for status in sorted(endings):
        listed, more, ended = await _asked(runtime, thread, {status}, budget, since)
        found += listed
        older |= more
        bound |= ended
    found.sort(key=lambda turn: turn.created_at)
    return found, older, bound


async def held(runtime: Runtime, runs: Set[str] | None) -> bool:
    """Whether ``runs`` hold every turn of the conversation a replay holds (:func:`ended`: the
    newest that ended asked within the conversation's budget, the run's own left out), and
    there is one: a turn answered elsewhere in between (another replica, a worker since
    restarted) is not among them."""
    if not runs:
        return False
    found = [turn for turn in (await ended(runtime)).turns if turn.status in ASKED]
    return bool(found) and all(turn.run_id in runs for turn in found)


def waits_said(found: Sequence[str] | None) -> str | None:
    """The context's line (:data:`WAITING`) for what the conversation's earlier turns still
    wait on a person for (``found``: :func:`awaited`) — ``None`` when none waits, or none is
    listed. A paused run leaves the line, so a new message is a new run, never the answer
    (that is ``agent.resume``'s): told nothing, its model did the waiting action again."""
    return WAITING.format(waiting="; ".join(found)) if found else None


async def awaited(runtime: Runtime, *, told: Sequence[str] = ()) -> list[str] | None:
    """What the conversation's earlier turns still wait on a person for: each paused run of
    this agent, tenant, user and thread (not the run's own, nor a child's: its parent's run
    asks it), by the question its record awaits, the call it holds back and when it was asked
    (:func:`_awaited`) — ``[]`` when none waits. Listed only for a conversation a turn of which
    paused in this process (``Agent.waiting_in``), or whose session was told of a wait
    (``told``: on any worker, so a wait that ended is said to have, ``bridges.note``) — so a
    turn with nothing waiting costs the run store nothing more; ``None``: not listed (a run
    paused in another process is not known here)."""
    thread, waits = runtime.thread, runtime.agent.waiting_in
    if runtime.parent is not None or thread is None:
        return None
    if runtime.conversation not in waits and not told:
        return None
    runs, tenant = runtime.agent.harness.runs, runtime.tenant
    asked: list[str] = []
    async for summary in runs.iterate(  # the user's own (``user=``): others' never fill the page
        agent_id=runtime.agent_id,
        thread_id=thread,
        status=RunStatus.PAUSED,
        user=runtime.user,
        tenant=tenant,
        limit=EARLIER_PAGE,
        max_pages=1,
    ):
        if summary.awaiting is None or summary.run_id == runtime.run_id:
            continue
        record = await runs.get(summary.run_id, tenant=tenant)
        if record is not None and turn_user(record) == runtime.user and not record.parent_run_id:
            asked.append(_awaited(summary.awaiting, snapshots.zone(runtime)))
    if not asked:
        waits.discard(runtime.conversation)  # answered or ended: nothing to list next turn
    return asked


def _awaited(interrupt: Interrupt, zone: str | None) -> str:
    """A paused run's question, as asked, the call it holds back (``tool(args)``) and when it
    was asked (:data:`ASKED_AT`, in the user's ``zone``)."""
    said = interrupt.question
    if (call := interrupt.tool_call) is not None:
        said += f" {call.tool}({json.dumps(call.args, ensure_ascii=False, default=str)})"
    return f"{said} {ASKED_AT.format(at=snapshots.said_at(interrupt.created_at, zone))}"


@dataclass(frozen=True, slots=True)
class Turn:
    """An ended turn of a conversation as :func:`earlier` keeps it (``Agent.earlier_turns``):
    what it reads of the run's record, and no more (its error and its metadata are not kept)."""

    run_id: str
    created_at: datetime
    status: RunStatus
    #: whose turn it is (another user's thread named alike is not this conversation's), and
    #: whether it is a sub-agent's call (:func:`a_turn`: no turn)
    user: str | None
    child: bool
    input: Any
    output: Any
    steered_into: str | None
    #: whether a person answered a question it asked (its record's ``last_resolution``): only
    #: then are their decisions read (``chats.steps_of``)
    answered: bool
    #: the checkpoint it kept past its end (``pipeline._history_kept``): what it hands on to the
    #: conversation's later turns (:func:`handed_on`); ``None``: it kept none
    checkpoint: dict[str, Any] | None = None


async def _asked(
    runtime: Runtime,
    thread: str,
    endings: Set[RunStatus],
    budget: int,
    since: datetime | None = None,
) -> tuple[list[Turn], bool, bool]:
    """The conversation's turns that ended one of ``endings``, newest first, in one listing a
    page of :data:`EARLIER_PAGE` at a time until the questions and answers of those
    :data:`ASKED` among them (of all, when none is) are past ``budget`` — the older ones would
    not fit a replay — or one is older than ``since`` (the oldest turn the replay holds: a
    failed turn older than it is not said), or the conversation's start, at most
    :data:`EARLIER_PAGES` pages; whether older ones may be past them, and whether that bound
    stopped it. A turn that failed or
    ran out of time listed with asked ones is kept while those kept are within ``budget`` too,
    as a listing of its own would keep it. Only the endings that are turns are listed: the
    messages sent after this one, waiting their turn, never are. Each ended run is read once
    (``Agent.earlier_turns``), those of a batch of the listing together (:func:`_batches`): a
    server that has read none of them (after a restart, another replica) waits for a few
    rounds of reads, not for one read per earlier turn in sequence."""
    agent, tenant = runtime.agent, runtime.tenant
    # what stops the listing: the asked turns' budget, where any are listed
    stops = ASKED if endings & ASKED else endings
    found: list[Turn] = []
    spent = {True: 0, False: 0}  # by whether the turn's ending stops the listing
    listed = 0
    more = False
    # the user's own runs (a thread's name is its user's: other users' chats of the same name
    # neither cost a read nor fill the listing's bound); each still checked to be theirs
    listing = agent.harness.runs.iterate(
        agent_id=runtime.agent_id,
        thread_id=thread,
        status=_listed_as(endings),
        user=runtime.user,
        tenant=tenant,
        limit=EARLIER_PAGE,
        max_pages=EARLIER_PAGES,
    )
    async for batch in _batches(listing):
        listed += len(batch)
        for turn in await asyncio.gather(*(_turn(agent, s.run_id, tenant) for s in batch)):
            if turn is None:
                continue
            if turn.user == runtime.user and not turn.child and turn.run_id != runtime.run_id:
                if since is not None and turn.created_at < since:
                    return found, True, False
                stopping = turn.status in stops
                if not stopping and spent[False] > budget:
                    more = True  # past the budget of its own endings: not said
                    continue
                found.append(turn)
                spent[stopping] += _tokens(_text(turn))
                if spent[True] > budget:
                    return found, True, False
    bound = listed >= EARLIER_PAGE * EARLIER_PAGES
    return found, more or bound, bound


def _listed_as(endings: Set[RunStatus]) -> RunStatus | tuple[RunStatus, ...]:
    """``endings`` as a listing asks for them: one status as it always was, several in order."""
    return next(iter(endings)) if len(endings) == 1 else tuple(sorted(endings))


async def _batches(listing: AsyncIterator[RunSummary]) -> AsyncIterator[list[RunSummary]]:
    """``listing`` in batches: one run, then each batch twice the one before — so the reads
    of the runs past the replay's budget are at most about as many as those within it — none
    past the end of a listing page (:data:`EARLIER_PAGE`), so taking a batch lists no page the
    turns before it would not."""
    batch: list[RunSummary] = []
    size = taken = 1
    async for summary in listing:
        batch.append(summary)
        if len(batch) == size or taken % EARLIER_PAGE == 0:
            yield batch
            batch, size = [], min(size * 2, EARLIER_PAGE)
        taken += 1
    if batch:
        yield batch


async def _turn(agent: Agent, run_id: str, tenant: str) -> Turn | None:
    """Run ``run_id`` as an earlier turn, read once (``Agent.earlier_turns``); ``None``: the
    store holds it no more."""
    turn = agent.earlier_turns.get(run_id)
    if turn is None:
        record = await agent.harness.runs.get(run_id, tenant=tenant)
        if record is None:
            return None
        turn = ended_here(agent, record)
    return turn


def ended_here(agent: Agent, record: RunRecord) -> Turn:
    """The ended run ``record`` as an earlier turn, kept for the agent's later turns
    (``Agent.earlier_turns``): read from the store, or as this process just ended it."""
    turn = agent.earlier_turns[record.run_id] = Turn(
        run_id=record.run_id,
        created_at=record.created_at,
        status=record.status,
        user=turn_user(record),  # a schedule's fire: its owner's turn
        child=not a_turn(record),
        input=record.input,
        # a click's turn (the calls route's: ``tools.actions.turn``) answers with its call's
        # output, which the front end shows: its steps say it (the steps list, its transcript),
        # so a replay says no answer repeating it — said again, a 63,159-character result sat
        # beside its call's result replayed cut to 2,000
        output=None if _clicked(record) else record.output,
        steered_into=record.metadata.get(STEERED_INTO),
        answered=record.last_resolution is not None,
        checkpoint=record.checkpoint,
    )
    return turn


def _clicked(record: RunRecord) -> bool:
    """Whether ``record`` is a click's turn: the call the calls route asked of it
    (``Frontend.action``, kept with the run)."""
    found = Frontend.of(record.metadata)
    return found is not None and found.action is not None


#: The newest ended turns of a conversation :func:`handed_on` reads for what they hand on: every
#: turn the harness ends hands on what it was handed (``pipeline._history_kept``), so only a run
#: the run store ended itself (out of time, its server gone) keeps none after one that kept some.
#: Up to two such in a row are passed over, and the reads are this many however long the chat is.
HANDED_TURNS: Final = 3


async def handed_on(runtime: Runtime) -> dict[str, Any] | None:
    """The checkpoint the conversation's newest turn that kept one past its end kept
    (``Turn.checkpoint``: what each turn hands on to the later ones, ``pipeline._history_kept``),
    among its :data:`HANDED_TURNS` newest ended turns — of this agent, tenant and user, none a
    run another run started (a sub-agent's call, on its caller's thread) — or ``None``. Each is
    read once in this process (``Agent.earlier_turns``, the replay's too), together. For a turn
    of a conversation: the caller's to say."""
    agent, tenant = runtime.agent, runtime.tenant
    ended: list[str] = []
    async for summary in _turns_of(runtime):
        if summary.status.final and summary.run_id != runtime.run_id:
            ended.append(summary.run_id)
            if len(ended) == HANDED_TURNS:
                break
    for turn in await asyncio.gather(*(_turn(agent, run_id, tenant) for run_id in ended)):
        if turn is not None and turn.user == runtime.user and not turn.child and turn.checkpoint:
            return turn.checkpoint
    return None


async def _turns_of(runtime: Runtime) -> AsyncIterator[Any]:
    """The conversation's runs of this agent, tenant and user (a thread's name is the user's
    own), the newest first: one page, listed once for the attempt (:func:`handed_on` and
    :func:`waiting` read the same)."""
    listed = _LISTED.get(runtime)
    if listed is None:
        pages = runtime.agent.harness.runs.iterate(
            agent_id=runtime.agent_id,
            thread_id=runtime.thread,
            user=runtime.user,
            top_level=True,
            tenant=runtime.tenant,
            max_pages=1,
        )
        listed = _LISTED[runtime] = [summary async for summary in pages]
    for summary in listed:
        yield summary


#: each attempt's listing of its conversation's turns (:func:`_turns_of`)
_LISTED: weakref.WeakKeyDictionary[Runtime, list[Any]] = weakref.WeakKeyDictionary()


async def waiting(runtime: Runtime) -> dict[str, Any] | None:
    """The checkpoint of the conversation's newest turn, when it waits on a person (``PAUSED``,
    no turn ended after it) — of this agent, tenant and user, a turn of its own, not this run:
    what a turn made meanwhile (a call of the calls route) reads that turn's results from, as
    an ended turn's are handed on (:func:`handed_on`); else ``None``."""
    agent, tenant = runtime.agent, runtime.tenant
    async for summary in _turns_of(runtime):
        if summary.run_id == runtime.run_id or summary.status is not RunStatus.PAUSED:
            if summary.status.final:
                return None  # a turn ended after any that waits: it handed their results on
            continue
        # the run store lists the runs acting for the user (``run_user``): only their own turn
        # is read — not a run another started on their behalf, which is no turn of theirs
        record = await agent.harness.runs.get(summary.run_id, tenant=tenant)
        if record is None or not a_turn(record) or turn_user(record) != runtime.user:
            return None
        return record.checkpoint or None
    return None


def _text(turn: Turn) -> list[Said]:
    """What a replay says of an ended turn at the least: its question and its answer (a run
    steered into another, its question alone: that run's answer is its own)."""
    told = notification_in(turn.input)
    said = [told or Said(Speaker.USER, text_of(turn.input))]
    answer = turn.output if turn.status in ANSWERED and not turn.steered_into else None
    if answer not in (None, ""):
        said.append(Said(Speaker.ASSISTANT, text_of(answer)))
    return said


def _lacking(held: Set[str], conversation: str, run_id: str) -> bool:
    """Whether ``held`` has neither the question nor the answer of the turn ``run_id``."""
    return held.isdisjoint((question_id(conversation, run_id), answer_id(conversation, run_id)))


def _fitted(turns: Sequence[Sequence[Said]], budget: int, spare: int = 0) -> list[Sequence[Said]]:
    """``turns`` (oldest first) within ``budget`` tokens (LangChain's estimate, as the budget
    and ``FitWindow`` count), spent as the memory service spends its window's (its
    ``replay_window``): each turn's text — its questions and what the assistant said, without
    the calls and their results — from the newest back while it fits (the newest always, a
    window has no gaps), then each of those whole, from the newest back, while it fits — in
    ``budget`` and the ``spare`` tokens the request's context left unused."""
    texts = [[dataclasses.replace(s, tool_calls=()) for s in turn if _spoken(s)] for turn in turns]
    shown: list[Sequence[Said]] = []
    used = 0
    for text in reversed(texts):
        cost = _tokens(text)
        if shown and used + cost > budget:
            break
        shown.append(text)
        used += cost
    for n, text in enumerate(shown):  # newest first
        turn = turns[len(turns) - 1 - n]
        more = _tokens(turn) - _tokens(text)
        if used + more > budget + spare:
            break
        shown[n] = turn
        used += more
    return shown[::-1]


def _spoken(said: Said) -> bool:
    """Whether ``said`` is a turn's text: a question, or something the assistant said."""
    return said.role is Speaker.USER or (said.role is Speaker.ASSISTANT and bool(said.content))


def _tokens(said: Sequence[Said]) -> int:
    from langchain_core.messages.utils import count_tokens_approximately  # noqa: PLC0415

    from trellis.harness.adapters.langgraph import langchain_message  # noqa: PLC0415

    return count_tokens_approximately([langchain_message(s) for s in said])


def text_of(value: Any) -> str:
    """A run's input or output as text: itself, or the question it holds."""
    from trellis.harness.adapters.base import query_of  # noqa: PLC0415 - it imports the runtime

    return value if isinstance(value, str) else query_of(value) or str(value)


def rendered(history: Sequence[Said]) -> str:
    """Earlier turns as text, for a framework that takes them in its context."""
    lines = [f"{s.role.value}: {s.content}" for s in history if s.content]
    return "## Earlier in this conversation\n" + "\n".join(lines)


#: The heading of the latest turns a rendered window does not hold yet (:func:`latest`).
LATEST: Final = "## The latest turns of this conversation (after those above)"


def latest(history: Sequence[Said]) -> str:
    """The conversation's latest turns, which memory's window does not hold yet, as text after
    it (``Agent.unwritten_said``)."""
    lines = [f"{s.role.value}: {s.content}" for s in history if s.content]
    return f"{LATEST}\n" + "\n".join(lines)


# --------------------------------------------------------------------------- busy conversations
@dataclass(eq=False, slots=True)
class Steer:
    """A message given to a working run: its text, and the run it was sent as."""

    text: str
    run_id: str
    #: the run's framework took it in (at one of its steps)
    taken: bool = False


@dataclass(eq=False, slots=True)
class Live:
    """The run holding a conversation's turn in this process."""

    run_id: str
    #: its target takes a message between two of its steps (``Adapter.steers``)
    steers: bool
    inbox: list[Steer] = field(default_factory=list)
    #: set as it ends, with how it ended
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    #: what waits for it to let go of the conversation's turn: each run then, in order, by the
    #: run's own task (``background.delivered``: an outcome it was too late to read)
    later: list[Callable[[], Awaitable[None]]] = field(default_factory=list)
    result: Any = None
    #: the conversation's line it took its turn in (none: a run outside any)
    line: Line | None = None

    async def steered(self, text: str, run_id: str) -> bool:
        """``text`` (sent as run ``run_id``) given to this run; once it ends, whether its
        framework took it in."""
        steer = Steer(text, run_id)
        self.inbox.append(steer)
        await self.ended.wait()
        return steer.taken


class Turns:
    """The conversations' line in this process (``line``: the run store keeps the order): the
    messages of a conversation recorded in the order they were sent (:meth:`accepting`), the
    runs waiting their turn or holding it here (:meth:`taken`), and the run holding each
    conversation's turn here, :class:`Live`, which a message sent with ``mode="interrupt"``
    cancels and one sent with ``mode="steer"`` reaches."""

    def __init__(self) -> None:
        self._live: dict[str, Live] = {}
        #: the runs in their conversation's line here, waiting their turn or holding it
        self._here: dict[str, Here] = {}
        #: the messages of a conversation being recorded here, one at a time (:meth:`accepting`)
        self._accepting: dict[str, tuple[asyncio.Lock, int]] = {}
        #: what the lines of this process read of the runs in them (each run read once)
        self.seen: Cache = LRU()

    @property
    def here(self) -> Mapping[str, Here]:
        """The runs in their conversation's line here, waiting their turn or holding it."""
        return self._here

    @contextlib.asynccontextmanager
    async def accepting(self, key: str) -> AsyncIterator[None]:
        """A message of the conversation ``key`` recorded in the run store while no other of
        it is, in the order they were sent here (a lock is first come, first served): the
        store places each after the one before, and their turns follow that order (``line``)
        however long each start takes to answer."""
        lock, waiting = self._accepting.get(key) or (asyncio.Lock(), 0)
        self._accepting[key] = (lock, waiting + 1)
        try:
            async with lock:
                yield
        finally:
            lock, waiting = self._accepting[key]
            if waiting == 1:
                del self._accepting[key]
            else:
                self._accepting[key] = (lock, waiting - 1)

    @contextlib.asynccontextmanager
    async def taken(
        self, key: str, run_id: str, *, steers: bool = False, line: Line | None = None
    ) -> AsyncIterator[Live | None]:
        """Run ``run_id`` holding the turn of its conversation ``key`` while the block runs,
        once its ``line`` says it is its turn (a run with none — started by a release before the
        line, or outside a conversation — at once). ``None``: it takes no turn (cancelled while
        it waited, :meth:`cancel`, or ended in the run store)."""
        mine = self._here[run_id] = Here()
        try:
            if line is not None and not await line.turn(self._here, mine):
                yield None
                return
            mine.holding = True
            live = self._live[key] = Live(run_id, steers, line=line)
            try:
                yield live
            finally:
                if self._live.get(key) is live:  # (runs with no line may hold a turn together)
                    del self._live[key]
                live.ended.set()
                for then in live.later:
                    await then()
        finally:
            del self._here[run_id]
            mine.left.set_result(None)

    def cancel(self, run_id: str, reason: str) -> asyncio.Future[None] | None:
        """Run ``run_id``, waiting its turn here, is cancelled for ``reason``: it takes no
        turn. What is done once it left the line; ``None`` when it does not wait here. One
        that holds its turn and whose attempt has not begun yet (``Agent.running`` names it
        not) is marked: that attempt ends it ``CANCELLED`` as it begins (:meth:`cancelled`),
        and nothing waits for it — it may wait on the very caller (a slow memory read)."""
        mine = self._here.get(run_id)
        if mine is None:
            return None
        mine.cancelled = reason
        if mine.holding:
            return None
        mine.again.set()
        return mine.left

    async def interrupted(self, run_id: str) -> bool:
        """Whether run ``run_id`` holds its conversation's turn here and a newer message of the
        conversation, sent to another process with ``mode="interrupt"``, asks for it
        (``Line.interrupted``)."""
        for live in self._live.values():
            if live.run_id == run_id and live.line is not None:
                return await live.line.interrupted()
        return False

    def cancelled(self, run_id: str) -> str | None:
        """Why run ``run_id``, in line here, was cancelled while it waited or before its
        attempt began, if it was (``None`` too for a run not in a line here)."""
        mine = self._here.get(run_id)
        return None if mine is None else mine.cancelled

    def live(self, key: str) -> Live | None:
        """The run holding ``key``'s turn in this process, if one does."""
        return self._live.get(key)

    def steered(self, key: str, run_id: str) -> list[Steer]:
        """The messages given to run ``run_id`` since it last looked, now taken."""
        live = self._live.get(key)
        if live is None or live.run_id != run_id:
            return []
        fresh = [s for s in live.inbox if not s.taken]
        for s in fresh:
            s.taken = True
        return fresh


def steering(agent_id: str, framework: str) -> None:
    """A message sent with ``mode="steer"`` to a target that takes none waits its turn: said
    once per agent."""
    _said_unsteered(agent_id, framework)


def steering_elsewhere(agent_id: str) -> None:
    """A message sent with ``mode="steer"`` while the conversation's turn is held in another
    process waits its turn: nothing carries a message to a run working elsewhere. Said once per
    agent."""
    _said_elsewhere(agent_id)


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent, of the most recent
def _said_elsewhere(agent_id: str) -> None:
    log.warning(
        "%s: the conversation's run works in another process, which no message reaches "
        "between its steps, so a message sent with mode='steer' waits for it to end, as "
        "mode='queue' does",
        agent_id,
        extra={"agent_id": agent_id},
    )


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent, of the most recent
def _said_unsteered(agent_id: str, framework: str) -> None:
    log.warning(
        "%s: a %s target takes no message between its steps, so a message sent with "
        "mode='steer' waits for the working run to end, as mode='queue' does",
        agent_id,
        framework,
        extra={"agent_id": agent_id, "framework": framework},
    )


__all__ = [
    "ANSWERED",
    "ASKED",
    "EARLIER_PAGE",
    "EARLIER_TOKENS",
    "ENDED",
    "INTERRUPTED",
    "STEERED_INTO",
    "WAITING",
    "WAIT_ENDED",
    "Ended",
    "Live",
    "Mode",
    "Steer",
    "Turns",
    "answer_id",
    "awaited",
    "earlier",
    "ended",
    "identified",
    "message_id",
    "question_id",
    "rendered",
    "replay_budget",
    "result_id",
    "steering",
    "steering_elsewhere",
    "text_of",
    "waits_said",
]
