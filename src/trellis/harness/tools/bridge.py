"""Every harness tool call, whichever framework makes it: replay, governance, execution,
record.

1. **replay** — a call the journal already has (a resumed run re-planning the same step)
   returns its recorded output and runs nothing, and is not announced again (the attempt that
   ran it did: its events are in the run's log); a tool of a feature the run is without
   (``without=``: a graph's tools are bound when it is built) is an error the model reads, and
   so are arguments that do not fit the tool's schema (``tools.base.arguments_problem``: a
   required field missing, a basic type wrong, an unknown field where none are allowed) —
   whichever framework made the call, the tool does not run and the model can correct it;
2. **hooks** — the run's ``before_tool`` hooks (``trellis.harness.hooks``) may deny the call,
   rewrite its arguments or ask a person about it; their decision is journaled;
3. **governance** — the run's tenant's :class:`~trellis.harness.governance.Governance` decides,
   by the tool's name, as the catalog says at the time of the call: ``run`` runs, ``announce``
   is announced on the run's stream, ``ask`` pauses the run for approval (an approver may edit
   the arguments, or reject);
4. **execution** — inside a span, with ``TOOL_CALL_*`` events around it (the stream gets the
   arguments and a preview of the output; the span masks credentials); the
   ``after_tool`` hooks may change the outcome the model reads;
5. **record** — journaled for a later resume (and on the run's trajectory, which evaluators
   read; in a worker, saved as the run's progress checkpoint: at once after a call with side
   effects), counted, and (memory on) sent to the memory service's tool records in
   the background.

Execution is bounded: a call takes at most its tool's ``timeout`` and what is left of the
run's time; a call that only reads (or is idempotent) is tried again after an error that may
pass, within that time; the tool reads its idempotency key from ``trellis.current()``. A call
that does more than read is marked started, and saved, before it runs: one that times out, or
was running when its worker died, has an unknown effect — the model is told so, the journal
keeps what it was told, and it is never run again blind (unless its tool is idempotent, or
continues where it was: a sub-agent's run).

Calls may come at once (a ``ReAct`` step's, the frameworks that run tools concurrently): their
steps are numbered as they arrive, or as the caller numbered them (``step=``, or
:func:`numbered` around the call: a LangGraph tool node's calls of one model step are numbered
with the step's other calls, in the model's order); identical calls take their turn
(``Replay.exclusive``), and the journal's progress saves go one at a time.

A model step that makes the same call more than once (the same tool, the same arguments: a
small model repeating itself) runs it once: where the harness reads the step's calls
(:func:`firsts`), each repeat is :func:`same` — nothing runs, nothing is asked, charged,
hooked or journaled — and the model reads, under the repeat's own call id, that the result is
the first call's.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import time
import types
import weakref
from collections.abc import Hashable, Iterable, Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Final

from trellis.contracts import (
    InterruptDecision,
    InterruptResolution,
    Option,
    RunEventType,
    ToolCall,
    ToolError,
    ToolNotFoundError,
    ToolOutcome,
    ToolSpec,
    ToolStatus,
    is_pause_signal,
)
from trellis.harness import budget, snapshots, views
from trellis.harness.asking import RunCancelled, answer_of
from trellis.harness.bounded import LRU, SAID_ONCE, LRUSet
from trellis.harness.clients.memory import Permissions, grants
from trellis.harness.conversation import allowed, result_id
from trellis.harness.events import DECISION, NOTICE, preview
from trellis.harness.governance.decision import Decision, choices, reach
from trellis.harness.hooks import Ask, Deny, denied, noted, read
from trellis.harness.journal import OUTCOME, RECORD, Made, call_key, content_key, spec_digest
from trellis.harness.runtime import Paused, Runtime, current, reason_of
from trellis.harness.telemetry import failed, metrics, shell_ended, tool_span
from trellis.harness.telemetry import output as span_output
from trellis.harness.tools import actions, bound
from trellis.harness.tools.base import (
    META,
    META_TRUNCATED,
    OUTCOME_UNKNOWN,
    UNKNOWN,
    Tool,
    arguments_problem,
    execute,
    failed_output,
    interrupted,
    may_pass,
    not_run,
    retries_of,
)
from trellis.harness.tools.convert import NO_TOOL

log = logging.getLogger("trellis.run")
#: The key of an observed call's metadata saying who of its framework's own made it (a Claude
#: workflow's agent: its ``agent_id`` and ``agent_type``), kept on its result's event.
MADE_BY: Final = "made_by"
#: The key of a sub-agent call's metadata naming the child run it started (``trail.py``).
CHILD_RUN: Final = "child_run"
#: The tenants whose tool permissions could not be read, said once each (of the most recent).
_UNREAD: LRUSet[str] = LRUSet(maxsize=SAID_ONCE)
#: The number the caller gave the call about to run (:func:`numbered`), until a call takes it.
_NUMBER: ContextVar[list[int] | None] = ContextVar("trellis_call_number", default=None)


@contextlib.contextmanager
def numbered(step: int) -> Iterator[None]:
    """The first call made inside the block numbered ``step`` — one call of a model step its
    caller numbered with the step's other calls — whatever runs it (the bridge, a reader, a call
    its framework ran: :func:`next_number`); a call after it (one the tool itself makes, a try
    after the first) the run's next."""
    token = _NUMBER.set([step])
    try:
        yield
    finally:
        _NUMBER.reset(token)


def next_number(runtime: Runtime, step: int | None = None) -> int:
    """The number of the call about to run: ``step`` where its caller gave it, else the one
    :func:`numbered` gave it, else the run's next (``Runtime.next_step``). Either way the
    number :func:`numbered` gave is taken: a call made after this one is not given it."""
    given = _NUMBER.get()
    taken = given.pop() if given else None
    if step is not None:
        return step
    return taken if taken is not None else runtime.next_step()


#: Why a person is asked about a call its framework asks about (:func:`asked`).
FRAMEWORK_ASKS: Final = "{framework} asks before it runs this call."
#: What the model reads of a call of a framework's own tool that reaches the network, which
#: the tool catalog says nothing of (:func:`outbound`).
OUTBOUND: Final = (
    "{tool} was not run: it reaches the network outside this deployment, and the tool catalog "
    "does not allow it (an administrator gives {tool} a risk, or an approve_when, there)."
)
#: Why a call that did more than read asks again in a run rewound past it (``Journal.repeats``).
REWOUND_PAST: Final = (
    "{tool} already ran with these arguments before the rewind: running it again is a second "
    "effect."
)
#: The ``error_class`` of a call whose arguments did not fit the tool's schema.
INVALID_ARGUMENTS: Final = "InvalidArguments"
#: The ``TOOL_CALL_RESULT`` ``status`` of a call that asked a person, and ended with its
#: attempt (the other calls cut short: ``cancelled``, ``timeout``; docs/observability.md).
PAUSED: Final = "paused"
CANCELLED: Final = ToolStatus.CANCELLED.value
#: What that result's ``output`` says, by its ``status``.
CUT: Final = {
    PAUSED: "{tool} paused: the run waits on a person, and the call runs again when it resumes",
    CANCELLED: "{tool} was cut short: the run was cancelled",
    ToolStatus.TIMEOUT.value: "{tool} was cut short: the run ran out of time",
}
#: What a framework's own call made again reads, when the same call already ran for the run
#: (:func:`permitted`): its framework begins work again that it did before (a subagent paused
#: in its work, started again) — the call is not run a second time.
RAN_BEFORE: Final = "{tool} was not run again: this same call already ran. Its result: {output}"
#: What the model reads for a call that repeats an earlier one of its model step (:func:`same`).
SAME_CALL: Final = "Same call as {first} above (the same tool, the same arguments): see its result."
#: What a model that stalled — the same call with the same arguments over and over — is told,
#: for its one answer without tools (``middleware.StallGuard``; every adapter's loop).
STALLED: Final = (
    "You called {tool} with the same arguments {times} times in a row and it did not give you "
    "what you need: do not call it again. Do not call tools: answer now with what you have, and "
    "say what went wrong."
)
#: What a model whose call failed each time it made it is told at its stall: that tool is held
#: back for the rest of the run, the others are still offered (:func:`_repeated`;
#: ``middleware._elsewhere`` in ``ReAct``'s own loop) — another source may give what it could
#: not (a 503, a scan timing out).
STALLED_ELSEWHERE: Final = (
    "You called {tool} with the same arguments {times} times in a row and it failed each time: "
    "do not call it again. If another tool can give what you need, use it; otherwise answer now "
    "with what you have, and say what went wrong."
)
#: The same, told in a framework's session that the conversation's next turn continues (Kimi
#: Code over ACP, whose own repeat breaker ended the turn with no answer): as
#: ``budget.TURN_LIMIT``, for this turn only.
TURN_STALLED: Final = (
    "This turn was stopped: the same tool call was made over and over and it did not give you "
    "what you need. Do not call tools now: answer with what you have, and say what went wrong. "
    "This is for this turn only: the user's next message starts a new turn, with your tools."
)
#: The times in a row one call (the same tool, the same arguments) is made before it is not run
#: again (:func:`_repeated`, the model reading :data:`STALLED` instead of its result): a model
#: looping on one call, whatever its framework.
MAX_REPEATS: Final = 3
#: What a schedule tool answers in a run a schedule fired: such a run does its task, no more
#: (``Agent.tools_for`` offers it none; a graph built with them bound, ``h.harness_tools()``,
#: is refused at the call: :func:`_off`).
FIRED: Final = "{tool} is not for a run a schedule started: do its task, no more"
#: What the harness's own ``ask_user`` answers in a run that may not ask (``Runtime.may_ask``),
#: where a graph built with it bound (``h.harness_tools()``) calls it: such a run never pauses
#: on a question nobody is there to answer (:func:`_off`).
UNASKED: Final = (
    "{tool} was not run: nobody is here to answer a question in this run. Act on the likeliest "
    "reading and say the assumption in your reply; what only the user can decide, leave undone "
    "and say so."
)
#: The ``error_class`` of that call, and the warning on the run's stream (once).
REPEATED: Final = "Repeated"
#: The error class of a call not run because its start could not be saved (:func:`_unsaved`).
UNSAVED: Final = "StartUnsaved"
#: The outcomes the run's ``after_tool`` hooks changed (:func:`hooked`), by id, while they live.
_HOOKED: weakref.WeakValueDictionary[int, ToolOutcome] = weakref.WeakValueDictionary()


async def call(
    tool: Tool,
    args: dict[str, Any],
    *,
    call_id: str | None = None,
    step: int | None = None,
    decision: Hashable | None = None,
) -> ToolOutcome:
    """Run ``tool`` for the current run (``step``: the call's number, when the caller numbered
    the calls it makes at once; ``decision``: the model decision the call is part of, when the
    caller knows it — :func:`_deciding`). Pauses propagate; every other failure is an outcome
    the framework shows its model (``ERROR``, or ``TIMEOUT``)."""
    runtime = current()
    if runtime is None:
        raise ToolError(
            f"{tool.name} is a trellis tool: it runs inside a Harness run (agent.run/stream)",
            source="tools",
        )
    tool = as_listed(runtime, tool)
    made = runtime.replay.made(tool.name, args)  # the paused call made again runs as it was
    key = call_key(tool.name, made.args)
    step = next_number(runtime, step)
    # the call's identity: its framework's id (given, or said before its MCP request came)
    ident = call_id or runtime.replay.claimed(call_key(tool.name, args))
    async with runtime.replay.exclusive(key):
        with runtime.replay.calling(key, ident=ident):
            outcome = await _called(
                runtime, tool, made, key=key, step=step, call_id=call_id, decision=decision
            )
    runtime.replay.ended(made)
    _failing(runtime, key, outcome)
    return outcome


def _failing(runtime: Runtime, key: str, outcome: ToolOutcome) -> None:
    """How often in a row the call ``key`` failed, this ``outcome`` of it counted."""
    if outcome.error_class != REPEATED:  # a refusal as a loop is no result of the call's
        failed = outcome.status is ToolStatus.ERROR
        runtime.failing = (key, runtime.failing[1] + 1 if runtime.failing[0] == key else 1)
        if not failed:
            runtime.failing = (key, 0)


def as_listed(runtime: Runtime, tool: Tool) -> Tool:
    """``tool`` as the run's toolbox lists it now (its spec there: its schema, its side
    effects), which a framework holding the tool as it was listed when its graph was built
    (``h.harness_tools()``, ``native_tools``) does not follow; its runner and how its framework
    tries it stay. Only a source's tool changes so (an MCP server's, an OpenAPI app's, an A2A
    agent's): a local one, another tool of the same name (another source, another server), and
    one the toolbox does not hold (a framework's own, one given to the graph alone, one its
    server lists no more: :func:`_gone`) are as they were given."""
    spec = tool.spec
    if spec.source == "local":
        return tool
    found = runtime.toolbox.get(tool.name)
    if found is None:
        return tool
    held = found.spec
    same = held is spec or (held.source, held.server) != (spec.source, spec.server)
    return tool if same else dataclasses.replace(tool, spec=held)


def _gone(runtime: Runtime, tool: Tool) -> str | None:
    """Why a call of a source's tool is not run: the run lists its server (another of the
    server's tools is in the run's toolbox) and the server lists the tool no more — one log
    line with the run's id. ``None`` for any other (:func:`as_listed`)."""
    server = tool.spec.server
    if tool.feature is None or server is None or tool.spec.source == "local":
        return None
    if tool.name in runtime.toolbox or not runtime.uses(tool.feature):
        return None
    if not any(t.spec.server == server for t in runtime.toolbox.values()):
        return None
    log.info("run %s: %s: its server %s lists it no more", runtime.run_id, tool.name, server)
    return NO_TOOL.format(name=tool.name)


def hooked(outcome: ToolOutcome) -> bool:
    """Whether the run's ``after_tool`` hooks changed this outcome of :func:`call` (what the
    call says, or how it ended). The model then reads the hooks' outcome, whatever its framework
    makes of the call otherwise: a failure a hook turned into a result is that result, and a
    failure it worded otherwise says the hook's words — still delivered as its framework
    delivers a failed call (``middleware.governed_call``, ``tools.convert``)."""
    return _HOOKED.get(id(outcome)) is outcome


def firsts(calls: Iterable[tuple[str, str, Any]]) -> dict[str, str]:
    """The calls of one model step — ``(call id, tool, arguments)``, in the model's order —
    that repeat an earlier one of it (the same tool, the same arguments in any key order), by
    id: the id of the first, the one that runs."""
    first: dict[str, str] = {}
    repeats: dict[str, str] = {}
    for call_id, tool, args in calls:
        earlier = first.setdefault(call_key(tool, args), call_id)
        if earlier != call_id:
            repeats[call_id] = earlier
    return repeats


def same(
    runtime: Runtime, tool: str, args: dict[str, Any], *, call_id: str, first: str
) -> ToolOutcome:
    """A call that repeats ``first``, an earlier call of its model step (:func:`firsts`): not
    run — no hooks, governance, budget, journal or record: ``first`` is the call that runs —
    and what the model reads says whose result it is. On the run's stream as every call is,
    its result naming the call it repeats (``same_as``)."""
    outcome = ToolOutcome(tool=tool, output=SAME_CALL.format(first=first))
    _started(runtime, call_id, tool, args)
    _ended(
        runtime, call_id, tool, status=outcome.status.value, output=outcome.output, same_as=first
    )
    return outcome


def unoffered(
    runtime: Runtime,
    name: str,
    args: dict[str, Any],
    *,
    call_id: str,
    said: str,
    answered: bool = False,
) -> ToolOutcome:
    """A model's call (its framework's ``call_id``) of a tool the run does not offer — one it
    made up, one an earlier turn had —, which its framework refuses in its own words
    (``said``: they name what it may call, where the framework does): refused here as every call
    of the decision point's is (:func:`_refused`) — no hook sees it, it is not counted — typed
    ``ToolNotFoundError``, on the run's stream and its record. The outcome is what the model is
    to read: ``said``, unless the run's budget is spent or it is a loop. ``answered``: the
    framework told its model already (a CLI, inside itself), so what it said is what is kept."""
    call = ToolCall(
        tool=name, args=args, task=runtime.task, step=next_number(runtime), idempotency_key=call_id
    )
    spec, key = ToolSpec(name=name), call_key(name, args)
    with runtime.replay.calling(key, ident=call_id):
        runtime.replay.began(call)
        refused = None
        if not answered:
            deciding = _deciding(runtime, call_id, None)
            refused = _over_budget(runtime, spec) or _repeated(runtime, spec, key, deciding)
        outcome = refused or not_offered(name, said)
        _failing(runtime, key, outcome)
        _events(runtime, call_id, call, outcome)
        return _on_record(runtime, spec, call, outcome, key=key)


def not_offered(name: str, said: str) -> ToolOutcome:
    """The refusal of a call of a tool the run does not offer, as its model reads it (``said``)."""
    return ToolOutcome(
        tool=name,
        status=ToolStatus.ERROR,
        output=said,
        error_class=ToolNotFoundError.__name__,
    )


def _framework_call(spec: ToolSpec, args: dict[str, Any]) -> tuple[Runtime, str, ToolCall]:
    """The run a framework's call is made in (it asks inside the run it works for), the
    call's key, and the call."""
    runtime = current()
    assert runtime is not None
    key = call_key(spec.name, args)
    return runtime, key, ToolCall(tool=spec.name, args=args, task=runtime.task, idempotency_key=key)


async def permitted(
    spec: ToolSpec,
    args: dict[str, Any],
    *,
    framework: str | None = None,
    call_id: str | None = None,
    kept: bool = False,
) -> ToolCall | ToolOutcome:
    """A call its framework runs itself (Claude Code's built-in tools, through its permission
    callback), decided as a harness call is — the run's ``before_tool`` hooks, then governance,
    and a person when it asks — but not run, journaled or recorded here: the call to let
    through (its arguments rewritten or edited, perhaps), or the outcome of one that is not
    (denied, rejected). A pause propagates. ``framework``: the framework asks its own user
    about this call too (:func:`asked`, its name in the question) — asked here once the call
    is let through as it was made, unless a person was just asked about it (governance's
    question, a hook's): one call, one question. The same call made again after it ran for
    the run (:func:`observed`: its framework began that work again — a subagent paused in its
    work, started again) is not let through: its result is what it reads. ``call_id``: the
    framework's id of the call, whose answers are its own (``Replay.calling``). ``kept``: the
    framework can keep an approval of the call for its own session (Kimi Code's "Approve for
    this session", Claude Code's "don't ask again"), so the person picks as for a call the
    harness runs — once, for this conversation, always (with a memory service), deny — and one
    allowed for the conversation is (:func:`remembered`). A call that makes again the one an
    answered pause came from within (``Replay.paused_call``: a framework's own question its
    model asks again after the resume, in other words perhaps) is that call, decided once: its
    hooks decided it before it paused (its arguments as they decided), not asked again; its
    decision said with the first — and let through in its framework's words, the call it maps
    onto being the paused one (``Runtime.asking_within``). Past the run's budget a call is
    refused as a harness call is (``BUDGET_EXCEEDED``, the model reading why), but the paused
    one, which the person answered."""
    runtime, key, call = _framework_call(spec, args)
    paused = runtime.replay.paused_call(spec.name, args)
    if paused is not None:
        log.debug("run %s: %s is the paused call made again", runtime.run_id, spec.name)
        runtime, key, call = _framework_call(spec, paused.args)
    with runtime.replay.calling(key, ident=call_id):
        replayed, output = runtime.replay.call(key)  # it ran for the run (:func:`observed`)
        if replayed:
            said = journal_outcome(spec.name, output).output
            return ToolOutcome(
                tool=spec.name,
                status=ToolStatus.REJECTED,
                output=RAN_BEFORE.format(tool=spec.name, output=said),
                cached=True,
            )
        # the run's budget, as for a harness call: not a paused call, which the person answered
        over = None if paused is not None else _over_budget(runtime, spec)
        if over is not None:
            return _on_record(runtime, spec, call, over, key=key)
        verdict = None
        if paused is None:  # a paused call's hooks decided it before it paused
            call, verdict = await _hooked(runtime, call, key)
        if isinstance(verdict, Deny):
            return _on_record(runtime, spec, call, denied(call, verdict), key=key)
        # a hook's question is asked as a hook's, whatever the framework can keep
        lasting = kept and verdict is None
        decision, call, rejected = await _decided(
            runtime, spec, call, verdict, again=paused is not None, kept=lasting
        )
    if rejected is not None:
        return _on_record(runtime, spec, call, rejected, key=key)
    if paused is not None and call.args == paused.args:
        call = call.model_copy(update={"args": args})  # as its framework makes it
    runtime.governed[call_key(spec.name, call.args)] = decision.action.value
    if framework is None or decision.asks or call.args != args:
        return call
    return await asked(spec, args, framework, call_id=call_id, kept=kept)


async def hooked_only(
    spec: ToolSpec, args: dict[str, Any], *, call_id: str | None = None
) -> ToolCall | ToolOutcome:
    """A call that changes only its run's own state (a graph's state tools: Deep Agents'
    ``write_todos`` and its files in the graph's state), which governance's risk leaves to its
    framework, decided by the run's ``before_tool`` hooks alone, as every call is: the call to
    let through (its arguments a hook's ``Rewrite``), the outcome of one a hook denied, or —
    a hook's ``Ask`` — asked of a person (rejected: its outcome); past the run's budget,
    refused as a harness call is (``BUDGET_EXCEEDED``). Not run, journaled or recorded here; a
    pause propagates."""
    runtime, key, call = _framework_call(spec, args)
    over = _over_budget(runtime, spec)  # the run's budget, as for a harness call
    if over is not None:
        return _on_record(runtime, spec, call, over, key=key)
    with runtime.replay.calling(key, ident=call_id):
        call, verdict = await _hooked(runtime, call, key)
        if isinstance(verdict, Deny):
            return _on_record(runtime, spec, call, denied(call, verdict), key=key)
        if verdict is None:  # its framework's to run: said as decided, the run's state alone
            runtime.events.custom(DECISION, tool=spec.name, decision="APPROVE", state=True)
            return call
        _, call, rejected = await _decided(runtime, spec, call, verdict)
    return call if rejected is None else _on_record(runtime, spec, call, rejected, key=key)


async def asked(
    spec: ToolSpec,
    args: dict[str, Any],
    framework: str,
    *,
    call_id: str | None = None,
    kept: bool = False,
    always: bool = False,
    said: str | None = None,
) -> ToolCall | ToolOutcome:
    """A call ``framework`` asks its user about before it runs it (its own permission check:
    Claude Code's ``can_use_tool``, Kimi Code's ``session/request_permission``), once
    :func:`permitted` let it through: a person is asked, as governance asks — answered from the
    journal when the run resumes, not asked again when the tool was approved for the rest of the
    run — and the call to let through (perhaps edited), or the outcome of one rejected. The
    tool catalog's word on the tool decides first, as for any call (:func:`_catalog_decides`),
    unless the question is ``always`` a person's (a plan to approve). The person reads why in
    the framework's own words when it gives them (``said``: Claude Code's prompt), else
    :data:`FRAMEWORK_ASKS`. A pause propagates."""
    runtime, key, call = _framework_call(spec, args)
    if not always and await _catalog_decides(runtime, spec, args):
        return call
    why = said or FRAMEWORK_ASKS.format(framework=framework)
    with runtime.replay.calling(key, again=True, ident=call_id):  # the call permitted
        decision, call, rejected = await _decided(runtime, spec, call, Ask(why), kept=kept)
    if rejected is not None:
        return _on_record(runtime, spec, call, rejected, key=key)
    runtime.governed[call_key(spec.name, call.args)] = decision.action.value
    return call


async def outbound(spec: ToolSpec) -> str | None:
    """For a framework's own tool that reaches the network outside the deployment (Claude
    Code's ``WebFetch``, ``WebSearch``; Kimi Code's ``FetchURL``, ``WebSearch``): the
    administrator's policy, never a question to the run's user. With the tool catalog's word on
    it — a risk or an ``approve_when`` — ``None``: governance decides the call by that word, as
    for any tool. With none (memory off, the catalog unread, or nothing set for the tool), what
    the model reads of the call it refuses (:data:`OUTBOUND`): the default is closed."""
    runtime = current()
    assert runtime is not None  # a framework asks inside the run it works for
    return None if await _let_out(runtime, spec.name) else OUTBOUND.format(tool=spec.name)


async def offline(runtime: Runtime, names: Iterable[str]) -> list[str]:
    """Of a framework's own tools that reach the network outside the deployment, those
    :func:`outbound` refuses every call of in ``runtime``: it decides by the tool alone, never
    by a call's arguments, so this is known before the model is called. Its adapter does not
    offer them — the model is never offered a tool that cannot run; a call made all the same
    (a process started before the catalog changed) is refused as ever."""
    return [name for name in names if not await _let_out(runtime, name)]


async def _let_out(runtime: Runtime, name: str) -> bool:
    """Whether the tool catalog has a word on ``name`` — a risk or an ``approve_when`` — that
    governance then decides its calls by (:func:`outbound`)."""
    governance = runtime.agent.harness._governance(runtime.tenant)
    rule = (await governance.rules([name], agent_id=runtime.agent_id))[name]
    return rule is not None and (rule.risk is not None or rule.approve_when is not None)


async def _catalog_decides(runtime: Runtime, spec: ToolSpec, args: dict[str, Any]) -> bool:
    """Whether the tool catalog has a word on the tool (a risk, an approval rule) that lets
    this call run without a person: an administrator's risk wins over a framework's own
    question as over the tool's own declaration. With none, the framework's question is
    asked."""
    governance = runtime.agent.harness._governance(runtime.tenant)
    rules = await governance.rules([spec.name], agent_id=runtime.agent_id)
    return rules.get(spec.name) is not None and not (await _checked(runtime, spec, args)).asks


async def _checked(runtime: Runtime, spec: ToolSpec, args: dict[str, Any]) -> Decision:
    """Governance's decision on a call a framework holds at a gate of its own; a rule that
    could not be evaluated is recorded on the run."""
    governance = runtime.agent.harness._governance(runtime.tenant)
    decision = await governance.check(
        spec.name, args, side_effects=spec.side_effects, agent_id=runtime.agent_id
    )
    if decision.error is not None:
        runtime.events.warning(decision.error.code, decision.error.message)
    return decision


async def unasked(spec: ToolSpec, args: dict[str, Any]) -> bool:
    """For a framework that asks its own user about a call at a gate of its own (OpenAI
    Agents' ``needs_approval``): whether the call runs without that question, because its tool
    was allowed beyond one call (:func:`_allowed`: for the rest of the run, the conversation,
    its schedule, or always) — never an ``irreversible`` tool, which asks every call."""
    runtime = current()
    assert runtime is not None  # a framework asks inside the run it works for
    decision = await _checked(runtime, spec, args)
    return await _allowed(runtime, decision, spec, ours=True) is not None


def remembered(runtime: Runtime, tool: str) -> bool:
    """Whether ``tool``'s calls were allowed beyond one call in this run (an approval
    answered "for this conversation"): what a framework that keeps approvals for its own
    session is answered with the call's (Kimi Code's "Approve for this session")."""
    return reach(tool, None) in runtime.replay.journal.remembered


async def asks_first(
    spec: ToolSpec, args: dict[str, Any], *, confined: bool = False, call_id: str | None = None
) -> bool:
    """For a framework that holds a call at its own approval gate before it runs it (OpenAI
    Agents' ``needs_approval``): whether governance asks a person about this call, as it would
    when the call runs — and if so, asked now (the run's pause, governance's question), so the
    framework keeps its run where it paused and its resume runs the call, instead of a new
    attempt that asks the model again. Not for a call the bridge refuses before anything
    decides it (:func:`_refused`: the run's budget spent, arguments that do not fit the tool's
    schema), a call governance lets run, one allowed for the conversation (or its schedule), or
    one already approved or answered: the call decides those as ever. A ``confined`` tool (a
    sandbox's shell) asks only where its rule or its risk past a write does, as when it runs
    (``Decision.unasked``). The run's ``before_tool`` hooks decide first, as at the call (their
    decision journaled, and read there): one that denies, rewrites or asks leaves the call to
    decide as ever. ``call_id``: the framework's id of the call — an answer is the call's it
    answered (``Replay.calling``), so the same call made again after a rejection asks again."""
    runtime = current()
    assert runtime is not None  # a framework asks inside the run it works for
    problem = arguments_problem(spec.input_schema or {}, args)
    if budget.reached(runtime) is not None or problem is not None:
        return False  # made, it is refused: nobody is asked about a call that will not run
    key = call_key(spec.name, args)
    with runtime.replay.calling(key, ident=call_id):
        decision = await _checked(runtime, spec, args)
        if confined:
            decision = decision.unasked()
        journal = runtime.replay.journal
        if (
            not decision.asks
            or await _allowed(runtime, decision, spec, ours=True) is not None
            or content_key("approved", spec.name, args) in journal.approved
            or runtime.replay.answered(content_key("approve", spec.name, args))
        ):
            return False
        call = ToolCall(tool=spec.name, args=args, task=runtime.task, idempotency_key=key)
        hooked, verdict = await _hooked(runtime, call, key)
        runtime.replay.read_again()  # the call reads the hooks' decision when it runs
        if verdict is not None or hooked.args != args:
            return False
        shaped = call.model_copy(update={SPEC_DIGEST: spec_digest(spec)})  # what is approved
        try:
            await runtime.approve(shaped, decision, await _offered(runtime, decision))
        except Paused:
            return True
    raise AssertionError("an approval not answered yet pauses")  # pragma: no cover


async def observed(
    runtime: Runtime,
    spec: ToolSpec,
    args: dict[str, Any],
    outcome: ToolOutcome,
    *,
    ref: str,
    started: float,
    decided: dict[str, Any] | None = None,
) -> None:
    """A call its framework ran itself and reported once it ran — a provider's hosted tool (an
    OpenAI agent's file search, web search, code interpreter: run inside the model's step),
    Claude Code's built-ins (after its ``PreToolUse`` decision, ``permitted``): one decided
    before it ran (``permitted``: its ``before_tool`` hooks) has its ``after_tool`` hooks too,
    whose outcome is the one kept here (the model read its framework's); then on the run's
    stream, counted, traced with its duration (``started``: ``time.time()`` when it began) and
    recorded in the memory service, as a harness call is. Nothing is run here. A call that
    ended well is journaled, as a harness call is — a tool the run used in every attempt after
    (``Journal.used``) — so that made again it is not run twice (:func:`permitted`): whole
    while a subagent works in the foreground (``Helpers.begun_again``: started again after a
    pause, it makes its calls again and reads their results), else as the stream previews it
    (``events.preview``: bounded) — the transcript has the rest. ``decided``: the arguments
    it was decided with before it ran, where its framework showed them otherwise than it
    reports them (a Kimi sub-agent's call, decided with what Kimi shows its own user of it)."""
    call = ToolCall(
        tool=spec.name, args=args, task=runtime.task, step=next_number(runtime), idempotency_key=ref
    )
    key = call_key(spec.name, args)
    # governance's word on it before it ran (``permitted``), its hooks' after it ran; a call
    # nothing decided before it ran (a provider's hosted tool, inside the model's step) ran as
    # its framework ran it, and no hook saw it begin
    action = runtime.governed.pop(call_key(spec.name, decided) if decided else key, None)
    if action is not None:
        outcome = await _after_it_ran(runtime, call, outcome)
    action = action or "run"
    outcome.latency_ms = round(max(0.0, time.time() - started) * 1000, 3)
    runtime.replay.record_observed(call, outcome, started)  # a step of the run's record
    start_time = int(started * 1e9)
    with tool_span(
        spec.name, ref, args, source=spec.source, action=action, start_time=start_time
    ) as span:
        span_output(span, outcome.output, key="gen_ai.tool.call.result")
        failed(span, outcome)
        shell_ended(span, outcome, outcome.latency_ms)
    runtime.used.add(spec.name)
    if spec.side_effects != "read":  # the reads before it are not answered across it
        runtime.replay.wrote()
    if outcome.ok:  # made again (its framework begins that work again), it is not run twice
        helpers = runtime.helpers
        replays = helpers is not None and helpers.begun_again() is not None
        kept = (
            outcome if replays else outcome.model_copy(update={"output": preview(outcome.output)})
        )
        runtime.replay.record_call(key, journal_record(kept), tool=spec.name, scope=key)
        if spec.side_effects == "read":
            runtime.replay.read(key)
    _events(runtime, ref, call, outcome)
    metrics.tool_called(spec.name, outcome.status.value)
    await runtime.agent.record_tool(runtime, call, outcome)


async def _after_it_ran(runtime: Runtime, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
    """The outcome of a call that ran outside :func:`call` (its framework ran it, or the
    harness answered a reader) as the run's ``after_tool`` hooks leave it. One that raises
    fails the call, as at a call the harness runs: kept as failed with the hook's error (the
    ``on_error`` hooks told) — what a reader's model reads; a framework already has its own
    call's result —, and the run goes on. A cancellation or a pause it raises propagates."""
    hooks = runtime.agent.hooks
    try:
        return await hooks.done(call, outcome)
    except Exception as exc:
        if isinstance(exc, RunCancelled) or is_pause_signal(exc):
            raise  # the run is cancelled, or pauses: not the call's failure
        log.warning(
            "run %s: an after_tool hook raised %s on %s, which ran: kept as failed",
            runtime.run_id,
            type(exc).__name__,
            call.tool,
        )
        await hooks.failed("tool", exc)
        update = {
            "status": ToolStatus.ERROR,
            "output": failed_output(call.tool, exc),
            "error_class": type(exc).__name__,
        }
        return outcome.model_copy(update=update)


async def _called(
    runtime: Runtime,
    tool: Tool,
    made: Made,
    *,
    key: str,
    step: int,
    call_id: str | None,
    decision: Hashable | None = None,
) -> ToolOutcome:
    args = made.args
    deciding = _deciding(runtime, call_id, decision)
    # what the tool hands its service: this run's n-th such call, in every attempt (the
    # call's own key, the same for the same call anywhere, is what feedback is filed under)
    idempotency_key = f"{runtime.run_id}:{key}:{runtime.replay.occurrence(key)}"
    tool_call = ToolCall(
        tool=tool.name, args=args, task=runtime.task, step=step, idempotency_key=call_id or key
    )
    runtime.replay.began(tool_call)  # when its step began (``Replay.record_step``)
    # its id on the stream and in the transcript: its framework's, else what the call is (not
    # when in its attempt it ran: an attempt that goes on from a checkpoint counts from 0 again)
    # and which of its kind, a failed one counted too (``Replay.stream_id``)
    ref = call_id or f"{runtime.run_id}:{key}:{runtime.replay.stream_id(key)}"
    replayed, output = runtime.replay.call(key)
    if replayed:  # on the stream already: the attempt that ran it said it, in the run's log
        return journal_outcome(tool.name, output)
    # a try again of a framework's own tool (``Tool.deferring``): an attempt of the call that
    # began with its first — refused, counted, started and announced then, not again
    again = tool.deferring is not None and tool.deferring.tried > 0
    refused = None if again else _refused(runtime, tool, args, key, deciding)
    if refused is not None:
        _events(runtime, ref, tool_call, refused)
        return _on_record(runtime, tool.spec, tool_call, refused, key=key)
    if runtime.replay.interrupted(key) and not (tool.spec.idempotent or tool.resumable):
        # its worker died while it ran: it is not run again blind (an idempotent tool is,
        # with the same key, below, and so is one that continues where it was)
        return await _interrupted(runtime, ref, tool_call, key)

    tool_call, verdict = await _hooked(runtime, tool_call, key)
    if isinstance(verdict, Deny):
        refused = denied(tool_call, verdict)
        _events(runtime, ref, tool_call, refused)
        return _on_record(runtime, tool.spec, tool_call, refused, key=key)
    decision, tool_call, rejected = await _decided(
        runtime, tool.spec, tool_call, verdict, tool=tool, deciding=deciding, again=again
    )
    # the budget again, then counted at once: the calls of one step are decided together
    rejected = rejected or (None if again else _over_budget(runtime, tool))
    # decided on what the model wrote; run with the rows its data references stand for
    rows, rejected = await _with_rows(runtime, tool, tool_call.args, rejected)
    if rejected is not None:
        _events(runtime, ref, tool_call, rejected)
        return _on_record(runtime, tool.spec, tool_call, rejected, key=key)
    if not again:
        budget.count_tool_call(runtime)
        await _begun(runtime, ref, tool.name, tool_call.args, rows)
        if decision.risk != "read":  # what a rewind past this step would make again
            runtime.replay.effected(call_key(tool.name, tool_call.args))
    try:
        outcome, owed = await _ran(
            runtime,
            tool,
            tool_call,
            decision,
            key=key,
            ref=ref,
            idem=idempotency_key,
            made=made,
            args=None if rows is None else rows[0],
        )
        if (child := runtime.children_made.pop(idempotency_key, None)) is not None:
            outcome.metadata[CHILD_RUN] = child  # the sub-agent's run, named by its step
    except asyncio.CancelledError:
        # the run was cancelled, or ran out of time, while the call was under way
        out = runtime.cancelled is None and runtime.remaining() == 0
        _cut(runtime, ref, tool.name, ToolStatus.TIMEOUT.value if out else CANCELLED)
        raise
    except Exception as cut:
        # it asked a person (the harness's pause, or LangGraph's), or the run was cancelled
        cancelled = isinstance(cut, RunCancelled)
        if cancelled or is_pause_signal(cut):
            _cut(runtime, ref, tool.name, CANCELLED if cancelled else PAUSED)
        if is_pause_signal(cut) and not again:  # not over: made again on the resume
            budget.count_tool_call(runtime, times=-1)
        raise
    await _ended_or_owed(
        runtime, tool, tool_call, outcome, decision=decision, owed=owed, key=key, ref=ref
    )
    return outcome


Rows = tuple[dict[str, Any], dict[str, Any], dict[str, Any]]


async def _with_rows(
    runtime: Runtime, tool: Tool, args: dict[str, Any], rejected: ToolOutcome | None
) -> tuple[Rows | None, ToolOutcome | None]:
    """A call's arguments with the rows its data references stand for in their place, each
    one's binding and page (``bound.expanded``; ``None``: it holds none) — or, a reference
    bad or the arguments filled not fitting the tool's schema (as the tool receives them), the
    call's refusal, naming it. A call already ``rejected`` stays so."""
    if rejected is not None:
        return None, rejected
    try:
        rows = await bound.expanded(runtime, args)
    except views.BadView as exc:
        return None, _not_fit(tool.name, str(exc), type(exc).__name__)
    problem = None if rows is None else arguments_problem(tool.spec.input_schema or {}, rows[0])
    if problem is not None:
        return None, _not_fit(tool.name, problem, INVALID_ARGUMENTS)
    return rows, None


def _not_fit(tool: str, problem: str, error_class: str) -> ToolOutcome:
    """The refusal of a call ``tool`` that is not run: ``problem``, as the model reads it."""
    said = not_run(tool, problem)
    return ToolOutcome(tool=tool, status=ToolStatus.ERROR, output=said, error_class=error_class)


async def _begun(
    runtime: Runtime, ref: str, tool: str, args: dict[str, Any], rows: Rows | None
) -> None:
    """A call's start on the stream, with the rows its data references stand for (the screen
    told each one's place, binding and page: ``bound.said_bound``) — and, in a run a front end
    started, the call kept as one that put stored rows on its screen, whose events reach the
    agent's tools by it (``actions.keep_call``)."""
    _started(runtime, ref, tool, args if rows is None else rows[0])
    if rows is not None:
        bound.said_bound(runtime, ref, rows[1], rows[2])
        if runtime.frontend is not None:
            await actions.keep_call(runtime, ref, tool)


async def _ran(
    runtime: Runtime,
    tool: Tool,
    tool_call: ToolCall,
    decision: Decision,
    *,
    key: str,
    ref: str,
    idem: str,
    made: Made,
    args: dict[str, Any] | None = None,
) -> tuple[ToolOutcome, Exception | None]:
    """The call, started on the stream, under way: saved as started (one that does more than
    read), executed (``idem``: the key the tool hands its service; ``made``: the call as the
    model made it, which a pause from within it keeps), and its outcome as the ``after_tool``
    hooks leave it — and, of a framework's own tool (``Tool.deferring``), the error it is to
    be tried again after, around its framework's handling. A pause (it asked a person) or a
    cancellation propagates. ``args``: what it runs with, where its data references stood
    (``bound.expanded``); else its call's."""
    if tool.feature == "code_mode":
        runtime.code_mode_scripts.append((datetime.now(UTC), tool_call.step))
    runtime.used.add(tool.name)
    reads = decision.risk == "read"
    if reads:  # the model's spending saved first: a worker that dies in the call has it said
        await runtime.spent_saved()
    else:
        # saved before it runs: the attempt after a crash knows it was running
        runtime.replay.start(key)
        if not await runtime.saved_start():
            runtime.replay.unstart(key)
            return _unsaved(tool), None
    started = time.perf_counter()
    action = decision.action.value
    run_args = tool_call.args if args is None else args
    with tool_span(tool.name, ref, tool_call.args, source=tool.spec.source, action=action) as span:
        within = runtime.limited(tool.timeout, key=idem, ref=ref, made=made)
        outcome, error = await execute(tool, run_args, reads=reads, within=within)
        if isinstance(error, RunCancelled) or (error is not None and is_pause_signal(error)):
            if not reads:
                runtime.replay.unstart(key)  # it asked a person: it runs again on resume
            raise error
        span_output(span, outcome.output, key="gen_ai.tool.call.result")
        failed(span, outcome)
        shell_ended(span, outcome, round((time.perf_counter() - started) * 1000, 3))
    hooks = runtime.agent.hooks
    # a framework's own tool's error it may be tried again after: its failure is the call's
    # only if no try follows (the ``on_error`` hooks are told then: ``_ended_or_owed``)
    owed = None
    if tool.deferring is not None and error is not None and retries_of(tool.spec, reads=reads):
        owed = error if may_pass(error) else None
    if error is not None and owed is None:
        await hooks.failed("tool", error)
    before = outcome.model_dump() if hooks else None
    outcome = await hooks.done(tool_call, outcome)
    if before is not None and outcome.model_dump() != before:
        _HOOKED[id(outcome)] = outcome  # the hooks' word on the call (:func:`hooked`)
    outcome.latency_ms = round((time.perf_counter() - started) * 1000, 3)
    return outcome, owed


async def _ended_or_owed(
    runtime: Runtime,
    tool: Tool,
    tool_call: ToolCall,
    outcome: ToolOutcome,
    *,
    decision: Decision,
    owed: Exception | None,
    key: str,
    ref: str,
) -> None:
    """A call that ran: ended on the stream and recorded — or, a try of a framework's own tool
    to be tried again (``owed``; not when the ``after_tool`` hooks made it a result), handed
    with what ends it to where its tries are made (``Tool.deferring``), which ends it when no
    try follows — its error the ``on_error`` hooks' then. The attempts of a try again count the
    tries before it."""
    deferring = tool.deferring
    if deferring is not None:
        outcome.attempts += deferring.tried

    async def finish() -> None:
        if owed is not None:  # the failure of the call's last try: the call's
            await runtime.agent.hooks.failed("tool", owed)
        # what a later turn's replay says it is from: by the call's ref, and by the key its
        # record has (a call a graph's tool node ran knows no call id: the two differ)
        runtime.fetched[ref] = runtime.fetched[tool_call.idempotency_key or ref] = snapshots.now()
        status = outcome.status.value
        _ended(
            runtime, ref, tool.name, status=status, output=outcome.output, **_for_screen(outcome)
        )
        await _record(runtime, tool_call, outcome, decision, key=key, spec=tool.spec)

    if owed is None or deferring is None or outcome.status is not ToolStatus.ERROR:
        await finish()
        return
    await deferring.owe(owed, retries_of(tool.spec, reads=decision.risk == "read"), finish)


def _unsaved(tool: Tool) -> ToolOutcome:
    """A call that does more than read, not run: its start could not be saved (agent-runs could
    not be reached), so after a crash another worker would not know it ran and could run it
    again (``Runtime.saved_start``)."""
    return ToolOutcome(
        tool=tool.name,
        status=ToolStatus.ERROR,
        output=(
            f"{tool.name} was not run: its start could not be saved (the run store cannot be "
            "reached), and run unsaved it could be done twice after a crash. Try it again "
            "later."
        ),
        error_class=UNSAVED,
    )


def _over_budget(runtime: Runtime, tool: Tool | ToolSpec) -> ToolOutcome | None:
    """A call refused because the run's budget is spent (``budget.checked``), as the model
    reads it — a harness tool's, or a framework's own its framework runs (:func:`permitted`,
    :func:`hooked_only`): typed ``BUDGET_EXCEEDED``."""
    spent = budget.checked(runtime)
    if spent is None:
        return None
    return ToolOutcome(
        tool=tool.name,
        status=ToolStatus.ERROR,
        output=f"{tool.name} was not run: {budget.SPENT} ({spent})",
        error_class=budget.BUDGET_EXCEEDED,
    )


def _deciding(runtime: Runtime, call_id: str | None, given: Hashable | None) -> Hashable | None:
    """The model decision a call is part of — the same each time its framework makes that call
    again, and for each call that one decision makes —: ``given`` by the caller (an OpenAI
    computer call's id, for each of its actions), else the framework's own (``Runtime.deciding``:
    a LangGraph task, the same for each run its ``RetryPolicy`` makes) with the call's id;
    ``None`` when neither says."""
    if given is not None:
        return given
    deciding = runtime.deciding() if runtime.deciding is not None else None
    return None if deciding is None else (deciding, call_id)


def _repeated(
    runtime: Runtime, tool: Tool | ToolSpec, key: str, decision: Hashable | None
) -> ToolOutcome | None:
    """The call, refused when it is the same call (the same tool, the same arguments) the run
    made the :data:`MAX_REPEATS` - 1 calls before it: a model looping on one call is told to
    answer with what it has (:data:`STALLED`), whatever its framework — the harness's tools
    are where every adapter's calls meet, so a graph without the harness's middleware, a Deep
    Agent, OpenAI Agents and the Claude CLI are stopped as ``ReAct``'s ``StallGuard`` stops its
    own loop (which acts before its step's calls reach here). Said once on the run's stream.

    A repeat is a decision made again: a call of the decision that made the call before it
    (:func:`_deciding`) — its framework running that decision again (a LangGraph task its
    ``RetryPolicy`` runs again, a tool node's call a wrapper tries again, the same call id in
    the same task), or another action of the same OpenAI computer call (a batch of three
    ``Down`` presses, and the screenshot after them) — is part of it: neither counted nor
    starting a count of its own, and refused when that decision was. So is the same call made
    again in the same step of its framework (``Replay.here``: a checkpointed graph's step, whose
    tool node runs each identical call of the model's reply): one step's calls, not a model
    making the call step after step."""
    if tool.name in runtime.withheld:  # held back at its stall, and called all the same
        runtime.repeating = (key, MAX_REPEATS, decision, runtime.replay.here())
        return _stall(tool, STALLED, MAX_REPEATS)
    last, times, made_by, stepped = runtime.repeating
    step = runtime.replay.here()
    again = (decision is not None and decision == made_by) or (
        step is not None and step == stepped and key == last
    )
    if again:
        key = last  # the decision is counted by the call it began with
    times = times if again else times + 1 if key == last else 1
    runtime.repeating = (key, times, decision, step)
    if times < MAX_REPEATS:
        return None
    if times == MAX_REPEATS and not again:
        said = f"stopped {tool.name}: the same call {times} times in a row (a stall)"
        log.warning("run %s %s", runtime.run_id, said)
        runtime.events.warning("stalled", said)
        if runtime.failing == (key, MAX_REPEATS - 1):
            # it failed each time: that tool is held back, the run goes on with the others
            runtime.withheld.add(tool.name)
            runtime.repeating = ("", 0, None, None)
            return _stall(tool, STALLED_ELSEWHERE, times)
    return _stall(tool, STALLED, times)


def _stall(tool: Tool | ToolSpec, told: str, times: int) -> ToolOutcome:
    return ToolOutcome(
        tool=tool.name,
        status=ToolStatus.ERROR,
        output=told.format(tool=tool.name, times=times),
        error_class=REPEATED,
    )


def stalled(runtime: Runtime) -> bool:
    """Whether the run's latest harness tool call was refused as a loop (:func:`_repeated`): a
    framework that offers its tools per turn offers none until another call is made, so the
    model's reply to :data:`STALLED` is its answer (OpenAI Agents' ``FunctionTool.is_enabled``,
    as ``StallGuard``'s last call is offered no tool)."""
    return runtime.repeating[1] >= MAX_REPEATS


def _refused(
    runtime: Runtime, tool: Tool, args: dict[str, Any], key: str, decision: Hashable | None
) -> ToolOutcome | None:
    """Why a call is not run at all, as the model reads it: the run's budget is spent, the
    same call made :data:`MAX_REPEATS` times in a row, a tool the framework was built with of a
    feature this run is without (:func:`_off`) or that its server lists no more
    (:func:`_gone`), or arguments that do not fit its schema
    (nothing runs, nothing is journaled: the model corrects them)."""
    over = _over_budget(runtime, tool) or _repeated(runtime, tool, key, decision)
    if over is not None:
        return over
    off = _off(runtime, tool)
    if off is not None:
        return ToolOutcome(
            tool=tool.name, status=ToolStatus.ERROR, output=off, error_class="FeatureOff"
        )
    gone = _gone(runtime, tool)
    if gone is not None:
        return not_offered(tool.name, gone)
    problem = arguments_problem(tool.spec.input_schema or {}, args)
    return None if problem is None else _not_fit(tool.name, problem, INVALID_ARGUMENTS)


def _off(runtime: Runtime, tool: Tool) -> str | None:
    """Why a tool the framework was built with is not this run's (``h.harness_tools()``, bound
    when a graph is built): a part the run is without, a schedule tool in a run a schedule
    fired, or in a child run working for one (:data:`FIRED`: every other target is offered
    none there), or ``ask_user`` in a run that may not ask (:data:`UNASKED`: every other target
    is offered none there)."""
    if tool.feature is None:
        return None
    if not runtime.uses(tool.feature):
        return f"{tool.name} is off in this run (without {tool.feature})"
    if tool.feature == "runs" and runtime.fired is not None:
        return FIRED.format(tool=tool.name)
    if tool.feature == "ask" and not runtime.asks_with_ask_user:
        return UNASKED.format(tool=tool.name)
    return None


#: What a journaled call names the shape of the tool it ran by (a field the contract's
#: ``ToolCall`` allows beside its own): :func:`spec_digest`.
SPEC_DIGEST: Final = "spec_digest"


async def _record(
    runtime: Runtime,
    call: ToolCall,
    outcome: ToolOutcome,
    decision: Decision,
    *,
    key: str,
    spec: ToolSpec,
) -> None:
    """A call that ran (and ended on the stream): journaled (or, failed, run again by a later
    attempt), saved, counted and recorded — its step on the trajectory naming the shape of the
    tool it ran (:func:`spec_digest`)."""
    if decision.risk != "read":  # what a framework read itself before it is read anew
        runtime.replay.wrote()
    if outcome.status in (ToolStatus.OK, ToolStatus.TIMEOUT):
        runtime.replay.record_call(key, journal_record(outcome), tool=call.tool, stepped=True)
    else:
        runtime.replay.fail(key)  # its stream id taken: the call made again has its own
        if decision.risk != "read":
            runtime.replay.unstart(key)  # it failed: a later attempt runs it again
    shaped = call.model_copy(update={SPEC_DIGEST: spec_digest(spec)})
    runtime.replay.record_step(shaped, outcome)
    metrics.tool_called(call.tool, outcome.status.value)
    # queued before the save, so it is on its way while the save is: a worker killed right
    # after the call (which the journal then keeps from running again) leaves its record
    await runtime.agent.record_tool(runtime, call, outcome)
    # a call with side effects is saved at once: a crash after it does not repeat it
    await runtime.progress(now=not decision.runs)


#: The key of a refused step's outcome on the trajectory saying it was refused, and why: the
#: refusal's reason code (its ``error_class``: ``InvalidArguments``, ``Denied``,
#: ``ApprovalRejected``, ``BUDGET_EXCEEDED``...; else its status).
REFUSED: Final = "refused"


def _on_record(
    runtime: Runtime,
    spec: ToolSpec,
    call: ToolCall,
    outcome: ToolOutcome,
    *,
    key: str,
    occurrence: int | None = None,
) -> ToolOutcome:
    """A call the decision point refused (not run: its arguments, its tool gone or off, the
    budget, a loop, a hook's denial, a person's or a schedule's rejection), on the run's record
    as a call that ran is (:func:`_record`): one step of the trajectory naming its tool's shape,
    its outcome saying why (:data:`REFUSED`) — once per occurrence of the call however often a
    resumed attempt makes it again (a mark journaled by content, as the hooks' decision is).
    Nothing else is journaled: the call made again is decided again. One log line with the run
    id. The outcome, as the model reads it. ``occurrence``: which of the call's occurrences it
    is, when known otherwise (one refused as its session resumes), else counted now."""
    with runtime.replay.by_content():
        which = runtime.replay.occurrence(key) if occurrence is None else occurrence
        mark = content_key("refused", key, which)
        replayed, _ = runtime.replay.call(mark)
        if not replayed:
            runtime.replay.record_call(mark, True, stepped=True)
    if replayed:
        return outcome
    why = outcome.error_class or outcome.status.value
    log.info("run %s: %s refused at the decision point (%s)", runtime.run_id, call.tool, why)
    step = outcome.model_copy(update={"metadata": {**outcome.metadata, REFUSED: why}})
    runtime.replay.record_step(call.model_copy(update={SPEC_DIGEST: spec_digest(spec)}), step)
    return outcome


def _rejection(tool: str, reason: str | None) -> ToolOutcome:
    """The outcome of a call a person rejected (``reason``: why, when they said)."""
    return ToolOutcome(
        tool=tool,
        status=ToolStatus.REJECTED,
        output=f"{tool} was not run: the approver rejected it" + (f" ({reason})" if reason else ""),
        error_class="ApprovalRejected",
    )


def rejected_on_resume(call: ToolCall, reason: str | None, occurrence: int | None) -> None:
    """A call a person rejected whose rejection its framework applies as its session resumes
    (told so, it does not make the call again: an ACP agent's session, Claude Code's resumed
    without its live one) — on the run's record as the decision point records a call it
    refuses (:func:`_on_record`: the same mark, of the call's occurrence by its content), so
    the call made again all the same is on it once: ``occurrence`` its own, as it paused
    (``Pending.occurrence``; ``None``, counted now). Its tool's shape is the run's tool's, else
    the framework's own's as the run knows it, else its name's."""
    runtime = current()
    assert runtime is not None
    held = runtime.toolbox.get(call.tool)
    spec = held.spec if held is not None else runtime.native.get(call.tool)
    spec = spec or ToolSpec(name=call.tool)
    key = call_key(call.tool, call.args)
    with runtime.replay.calling(key):
        rejected = _rejection(call.tool, reason)
        _on_record(runtime, spec, call, rejected, key=key, occurrence=occurrence)
        runtime.replay.read_again()  # the call made again all the same reads its mark


async def _hooked(runtime: Runtime, call: ToolCall, key: str) -> tuple[ToolCall, Deny | Ask | None]:
    """What the run's ``before_tool`` hooks decide about this occurrence of the call: its
    arguments (rewritten, perhaps) and a denial or a question. Journaled: a re-run reads it
    rather than asking the hooks again. A denial is the call's decision: its ``decision``
    entry on the run's stream, said when the hooks decide it."""
    call = await _informed(runtime, call)
    hooks = runtime.agent.hooks
    if not hooks:
        return call, None
    with runtime.replay.by_content():  # the call's id may change across a resume (Kimi's)
        journaled = content_key("hooks", key, runtime.replay.occurrence(key))
        replayed, kept = runtime.replay.call(journaled)
    if not replayed:
        hooked, verdict = await hooks.tool(call)
        kept = {"args": hooked.args, "verdict": noted(verdict)}
        with runtime.replay.by_content():
            runtime.replay.record_call(journaled, kept, stepped=True)
        if isinstance(verdict, Deny):  # what was refused and why, as a notice says its call
            # as every decision entry, without the call's arguments (kept past the run's end)
            why = {"reason": verdict.reason}
            runtime.events.custom(DECISION, tool=call.tool, decision="REJECT", hook=True, **why)
    return call.model_copy(update={"args": kept["args"]}), read(kept["verdict"])


async def _informed(runtime: Runtime, call: ToolCall) -> ToolCall:
    """``call`` with what the data references in its arguments place (``bound.PLACED``: whose
    rows, which table, how many), for its hooks, governance and an approval to decide on; as it
    is when it holds none."""
    placed = await bound.rows_placed(runtime, call.args)
    return call if placed is None else call.model_copy(update={bound.PLACED: placed})


async def _decided(
    runtime: Runtime,
    spec: ToolSpec,
    call: ToolCall,
    asked: Ask | None,
    *,
    tool: Tool | None = None,
    deciding: Hashable | None = None,
    again: bool = False,
    kept: bool = False,
) -> tuple[Decision, ToolCall, ToolOutcome | None]:
    """Governance's decision, as the catalog says now, by name (a graph's tools were built
    before) — asking a person whenever a hook ``asked`` (whose it is, on which screen), and not
    when the tool was allowed beyond one call (:func:`_allowed`) — and what came of it: the
    call (with an approver's edited arguments), announced when it is to be, or the outcome of a
    call the approver rejected. ``tool``: a call the harness runs — a write asks (unless the
    tool is ``confined``), and the person picks one of ``governance.decision.choices`` (Always
    allow kept in the memory service: :func:`_kept_always`); none: a call its framework runs
    under its own permission flow — a write is announced, and an approval reaches the rest of
    the run only (``remember="run"``). ``deciding``: the model decision the call is part of
    (:func:`_deciding`) — the person's answer about the call covers its framework's own tries
    of it again (a ``ToolRetryMiddleware`` retrying a failed irreversible call: the same
    decision, the same arguments), so one call is one question; an edited call, or the same
    call of a new model step, is asked about anew. ``again``: a try again of a call decided
    already, whose decision is not said on the run's stream a second time. ``kept``: a call
    its framework runs whose approval that framework can keep for its session
    (:func:`permitted`): the person picks as for a call the harness runs — the choices of its
    risk (``governance.decision.choices``), Always allow among them where it applies — and
    what they allow for the conversation, or always, covers the tool's later calls as a
    harness call's does: one rule, whoever runs the tool."""
    governance = runtime.agent.harness._governance(runtime.tenant)
    decision = await governance.check(
        spec.name, call.args, side_effects=spec.side_effects, agent_id=runtime.agent_id
    )
    shape = _shape(runtime, spec, decision)
    if tool is None or tool.confined:
        decision = decision.unasked()
    events = _SILENT if again else runtime.events  # a try again: said with its first
    if decision.error is not None:  # a rule that could not be evaluated: recorded on the run
        events.warning(decision.error.code, decision.error.message)
    if asked is not None:
        decision = decision.asking(
            asked.question, assignee=asked.assignee, component=asked.component, props=asked.props
        )
    ours = tool is not None
    decision, repeat = _rewound_past(runtime, spec, call, decision)
    _ran_unasked(events, spec, decision)
    # a call answered already in this run keeps its answer: a denial stays the call's (a new
    # call its framework names by another id is asked: ``Replay.answer``)
    answered = runtime.replay.answered(content_key("approve", spec.name, call.args))
    lasts = ours or kept  # what is allowed for the conversation covers its later runs
    # a hook's ``Ask`` is your rule in code; the question of a framework that keeps an
    # approval for its session is its own, and no rule (:func:`asked`)
    hooked = asked is not None and not kept
    if (
        decision.asks
        and not answered
        and repeat is None
        and (why := await _allowed(runtime, decision, spec, ours=lasts, hooked=hooked)) is not None
    ):
        decision = decision.approved(why)
        events.custom(DECISION, tool=spec.name, decision="APPROVE", remembered=True)
    gated = content_key("approved", spec.name, call.args)
    approved = runtime.replay.journal.approved
    if decision.asks and decision.assignee is None and gated in approved:
        approved.remove(gated)  # one approval, one call
        decision = decision.approved(f"{spec.name} was approved in the framework's own gate.")
        events.custom(DECISION, tool=spec.name, decision="APPROVE", framework=True)
    if decision.asks and (skipped := _unattended(runtime, spec.name)) is not None:
        events.custom(DECISION, tool=spec.name, decision="REJECT", unattended=True)
        outcome = ToolOutcome(
            tool=spec.name, status=ToolStatus.REJECTED, output=skipped, error_class="NotApproved"
        )
        return decision, call, outcome
    if decision.asks:
        shaped = call.model_copy(update={SPEC_DIGEST: shape})  # the shape the person approves
        resolution = await _answered(runtime, shaped, decision, hooked=hooked, deciding=deciding)
        runtime.replay.journal.asked_again(repeat)
        answer = answer_of(resolution)  # raises RunCancelled on CANCEL
        await _remember(runtime, decision, resolution, shape, lasts=lasts, hooked=hooked)
        if resolution.decision is InterruptDecision.REJECT or answer is False:
            return decision, call, _rejection(spec.name, reason_of(resolution))
        if resolution.decision is InterruptDecision.EDIT and isinstance(answer, dict):
            call = call.model_copy(update={"args": answer})
    elif decision.announces:
        events.custom(NOTICE, tool=spec.name, args=call.args, side_effects=decision.risk)
    return decision, call, None


async def _remember(
    runtime: Runtime,
    decision: Decision,
    resolution: InterruptResolution,
    shape: str,
    *,
    lasts: bool,
    hooked: bool,
) -> None:
    """What a person's answer allows beyond the call, kept: for the run, the conversation
    (``lasts``) or always (in the memory service too) — in the journal, with the shape of the
    tool it was given for (``Journal.shapes``: a later answer about another shape replaces
    it)."""
    journal = runtime.replay.journal
    covered = reach(decision.tool, decision.assignee)
    always = (
        resolution.remember == "always"
        and lasts
        and _keeps(runtime, decision, hooked=hooked)
        and (await _always(runtime)).grants is not False  # unread: kept, or spooled
    )
    if not (always or (resolution.remember == "run" and decision.risk != "irreversible")):
        return
    journal.shapes[covered] = shape
    if covered not in journal.remembered:
        journal.remembered.append(covered)  # in the journal: later calls of it are not asked
        if always:  # once: a replayed answer finds it remembered
            await _kept_always(runtime, decision, resolution.reviewer)


def _ran_unasked(events: Any, spec: ToolSpec, decision: Decision) -> None:
    """A call its risk and the rules let run, neither asked nor announced (a read): its
    decision entry on the run's stream, as a write's ``tool_notice`` and a person's
    ``decision`` are the others' — every call the harness decides has one."""
    if decision.runs:
        events.custom(DECISION, tool=spec.name, decision="APPROVE", side_effects=decision.risk)


#: What the model of an unattended run reads of a call nobody approved, which its schedule
#: skips (``schedules.UNAPPROVED``): it does the rest and tells its user.
UNATTENDED: Final = (
    "{tool} was not run: nobody is here to approve it, and this schedule skips a step nobody "
    "approved. Do the rest of the task, and say in your reply what was not done and that the "
    "user can approve it to have it done."
)


def _unattended(runtime: Runtime, tool: str) -> str | None:
    """What a call that would ask a person says instead, in a run its schedule fired that
    skips what nobody approved (its ``unapproved``); ``None``: it asks."""
    fired = runtime.fired  # a child run works for its parent's schedule
    if fired is None or getattr(fired, "unapproved", None) != "skip":
        return None
    return UNATTENDED.format(tool=tool)


def _rewound_past(
    runtime: Runtime, spec: ToolSpec, call: ToolCall, decision: Decision
) -> tuple[Decision, str | None]:
    """A call the run it continues made past the checkpoint it was rewound to
    (``Journal.repeats``) and that does more than read: a second effect in the world, so the
    decision asks a person whatever was allowed for the run or the conversation — with the
    call's key there; any other call: its decision as it is, and no key."""
    repeats = runtime.replay.journal.repeats
    key = call_key(spec.name, call.args) if repeats else None
    if decision.risk == "read" or key not in repeats:
        return decision, None
    return decision.asking(REWOUND_PAST.format(tool=spec.name)), key


def _said_before(*_args: Any, **_kwargs: Any) -> None:
    """What a try again of a decided call says on the run's stream of its decision: nothing
    (its first try said it)."""


#: The run's stream as a try again of a decided call speaks to it (:func:`_said_before`).
_SILENT: Final = types.SimpleNamespace(warning=_said_before, custom=_said_before)


async def _answered(
    runtime: Runtime,
    call: ToolCall,
    decision: Decision,
    *,
    hooked: bool,
    deciding: Hashable | None,
) -> InterruptResolution:
    """A person's answer about a call that asks: asked now (the run's pause; its choices those
    of its risk, whoever runs the call — the harness or its framework — Always allow among them
    where it applies: not for a hook's question, ``hooked``, :func:`_offered`) — or, for a
    call of a model decision already answered (``deciding``: its framework trying the same
    call again), that answer."""
    held = None if deciding is None else (deciding, content_key("approve", call.tool, call.args))
    if held is not None and held in runtime.decided:
        return runtime.decided[held]
    offered = await _offered(runtime, decision, hooked=hooked)
    resolution = await runtime.approve(call, decision, offered)
    if held is not None:
        runtime.decided[held] = resolution
    return resolution


async def _allowed(
    runtime: Runtime, decision: Decision, spec: ToolSpec, *, ours: bool, hooked: bool = False
) -> str | None:
    """Why a call that asks runs without asking, or ``None``: its tool was allowed beyond one
    call — in this run (the journal), and, for a call the harness runs (``ours``), by the
    schedule that fired the run (``schedules.ALLOWED``) or in an earlier run of the conversation
    (``conversation.allowed``), or always, by its user (:func:`_always`) unless its
    ``approve_when`` decides the call. Never an ``irreversible`` tool: it asks every call; and
    never a call a hook's ``Ask`` asks about (``hooked``): your rule in code is asked whatever
    was allowed, as a PreToolUse "ask" is in Claude Code. Each allow covers the shape of the
    tool it was given for (:func:`_fits`)."""
    if decision.risk == "irreversible" or hooked:
        return None
    covered = reach(decision.tool, decision.assignee)
    journal = runtime.replay.journal
    if covered in journal.remembered and _fits(journal.shapes.get(covered), spec):
        reached = "this conversation" if ours else "the rest of the run"
        return f"{decision.tool} was approved for {reached}."
    return await _allowed_beyond(runtime, decision, spec, covered) if ours else None


async def _allowed_beyond(
    runtime: Runtime, decision: Decision, spec: ToolSpec, covered: str
) -> str | None:
    """Why a call the harness runs is allowed beyond this run: by its schedule, for its
    conversation, or always (the memory service keeps no shape: :func:`_fits` of none)."""
    fired = runtime.fired  # a child run works for its parent's schedule
    if fired is not None and covered in fired.allowed and _fits(fired.shapes.get(covered), spec):
        return f"{decision.tool} was allowed for this schedule."
    conversation = await allowed(runtime)
    if covered in conversation and _fits(conversation[covered], spec):
        return f"{decision.tool} was approved for this conversation."
    if decision.rule is None and covered in (await _always(runtime)).tools and _fits(None, spec):
        return f"{decision.tool} is always allowed for you."
    return None


def _fits(shape: str | None, spec: ToolSpec) -> bool:
    """Whether an allow given for a tool of ``shape`` (its :func:`spec_digest`) covers a call
    of the tool as it is now (``spec``): the same shape — a description changed is the same
    shape. An allow kept with no shape (a record from before shapes were kept, the memory
    service's Always allow) covers any but a destructive tool (``irreversible``, whatever the
    catalog's risk says): that asks."""
    if shape is None:
        return spec.side_effects != "irreversible"
    return shape == spec_digest(spec)


def _shape(runtime: Runtime, spec: ToolSpec, decision: Decision) -> str:
    """The shape of the tool a call is decided for (:func:`spec_digest`) — said when a catalog
    rule decides it and its shape changed (:func:`_ruled_reshaped`)."""
    shape = spec_digest(spec)
    if decision.declared or decision.rule is not None:
        _ruled_reshaped(runtime, spec.name, shape)
    return shape


#: The shape each tool a catalog rule names had at its last call, by tenant and tool, of the
#: most recent (:func:`_ruled_reshaped`).
_RULED: LRU[tuple[str, str], str] = LRU(SAID_ONCE)


def _ruled_reshaped(runtime: Runtime, tool: str, shape: str) -> None:
    """A tool the catalog has a rule for (keyed by its name: the administrator's) whose shape
    changed since its last call in this process: the rule still decides it — said in one
    warning log line, with the run's id, for the administrator to look at the rule again."""
    key = (runtime.tenant, tool)
    before, _RULED[key] = _RULED.get(key), shape
    if before is not None and before != shape:
        log.warning(
            "run %s: %s changed its shape (schema or side effects) since its last call; the "
            "catalog's rule for it, kept by name, still decides it",
            runtime.run_id,
            tool,
        )


def _keeps(runtime: Runtime, decision: Decision, *, hooked: bool) -> bool:
    """Whether Always allow applies to the call: a memory service keeps it, the tool is not
    ``irreversible`` and no rule decides the call (its ``approve_when``, or a hook's ``Ask``:
    ``hooked``)."""
    return (
        runtime.run_memory is not None
        and decision.risk != "irreversible"
        and decision.rule is None
        and not hooked
    )


async def _offered(
    runtime: Runtime, decision: Decision, *, hooked: bool = False
) -> tuple[Option, ...]:
    """What a person asked about a call the harness runs picks from: Always allow too where it
    applies (:func:`_keeps`) and a grant would be kept — this attempt read the user's
    permissions, and the key may grant — so a pick is never silently lost."""
    keeps = _keeps(runtime, decision, hooked=hooked) and (await _always(runtime)).grants is True
    return choices(decision.risk, always=keeps)


async def _kept_always(runtime: Runtime, decision: Decision, reviewer: str | None) -> None:
    """The person's Always allow for the call's tool (asked of the same person or role), kept
    in the memory service's tool permissions for the run's user — in the background, spooled
    when it cannot be delivered, and stored once however often it is sent."""
    memory = runtime.run_memory
    assert memory is not None  # offered only with one
    args = {
        "tool": decision.tool,
        "assignee": decision.assignee,
        "allowed_by": reviewer or runtime.user,
    }
    await runtime.agent.harness.writes.submit(
        "memory.tool_permission",
        lambda: memory.allow_always(**args),
        events=runtime.events,
        record=memory.record("allow_always", **args),
    )


async def _always(runtime: Runtime) -> Permissions:
    """What the run's user allowed always (``reach`` of each kept permission) and whether a
    grant is kept: read once per attempt, and only when a call asks, so a revoke counts from
    the next run; none without a memory service, and none while it cannot be read — the call
    asks (failing closed), Always allow is not offered, and a warning is logged once."""
    if runtime.always is None:
        runtime.always = await _always_read(runtime)
    return runtime.always


async def _always_read(runtime: Runtime) -> Permissions:
    memory = runtime.run_memory
    if memory is None:
        return Permissions(grants=False)
    try:
        kept = await memory.always_allowed()
        key = await runtime.agent.harness._key_info()
    except Exception as exc:
        if runtime.tenant not in _UNREAD:
            _UNREAD.add(runtime.tenant)
            log.warning(
                "the tool permissions could not be read (%s): until they can, a tool allowed "
                "always asks again",
                type(exc).__name__,
                extra={"tenant": runtime.tenant, "run_id": runtime.run_id},
            )
        return Permissions()
    _UNREAD.discard(runtime.tenant)  # a later outage is said again
    return Permissions(frozenset(reach(p.tool, p.assignee) for p in kept), grants(key))


async def _interrupted(runtime: Runtime, ref: str, call: ToolCall, key: str) -> ToolOutcome:
    """A call that was running when its worker died, in an earlier attempt: its effect is
    unknown — what the model reads, journaled (and saved) like an outcome."""
    outcome = ToolOutcome(
        tool=call.tool,
        status=ToolStatus.CANCELLED,
        output=interrupted(call.tool),
        error_class=OUTCOME_UNKNOWN,
        metadata={UNKNOWN: True},
    )
    runtime.replay.record_call(key, journal_record(outcome), tool=call.tool, stepped=True)
    runtime.replay.record_step(call, outcome)
    await runtime.progress(now=True)
    _events(runtime, ref, call, outcome)
    await runtime.agent.record_tool(runtime, call, outcome)
    return outcome


#: What the journal keeps of a call, and all a replay reads of it.
_KEPT: Final = frozenset({"status", "output", "metadata"})
_STATUSES: Final = frozenset(status.value for status in ToolStatus)


def journal_record(outcome: ToolOutcome) -> dict[str, Any]:
    """What the journal keeps of a call: its status, its output and — when it has any — its
    metadata, always in the envelope :data:`RECORD`, so a re-run tells the model the same and
    an output is never read as a record, whatever a tool shapes it like
    (:func:`journal_outcome`)."""
    kept = outcome.model_dump(mode="json", include={"metadata"}, exclude_defaults=True)
    return {RECORD: {"status": outcome.status.value, "output": outcome.output, **kept}}


def journal_outcome(tool: str, recorded: Any) -> ToolOutcome:
    """The outcome of ``tool``'s call the journal kept (:func:`journal_record`), from its three
    fields and no other. A journal the release before wrote kept an output bare and an
    outcome that was none under :data:`OUTCOME`: both are read. What is filed under either
    key and is no record — a status that is none of a call's, another field — was an output
    (a tool's, shaped like one) and is replayed as that."""
    kept = _filed(recorded, RECORD) or _filed(recorded, OUTCOME)
    if kept is None:
        return ToolOutcome(tool=tool, output=recorded, cached=True)
    return ToolOutcome(
        tool=tool,
        status=ToolStatus(kept["status"]),
        output=kept.get("output"),
        metadata=kept.get("metadata", {}),
        cached=True,
    )


def _filed(recorded: Any, key: str) -> dict[str, Any] | None:
    """The record filed under ``key`` in ``recorded``; ``None`` when it holds none."""
    kept = recorded.get(key) if isinstance(recorded, dict) and set(recorded) == {key} else None
    if (
        isinstance(kept, dict)
        and set(kept) <= _KEPT
        and kept.get("status") in _STATUSES
        and isinstance(kept.get("metadata", {}), dict)
    ):
        return kept
    return None


async def answered(
    runtime: Runtime, ref: str, call: ToolCall, outcome: ToolOutcome, *, after: bool = False
) -> ToolOutcome:
    """A call that ran outside :func:`call` — a reader of a result the run keeps, which the
    harness answered itself (``tools.results.decided``), or a framework's own state tool,
    which ran its own way (``middleware._scratch_recorded``) — recorded as every call is: on
    the stream (:func:`_events`), a step of the trajectory (what its conversation's later
    turns are told), counted and recorded in memory; ``after``: as the run's ``after_tool``
    hooks leave it (:func:`_after_it_ran`). Nothing is journaled for a resume to replay: a
    read is made again, the same, and a state tool's work is the graph's checkpoint. The
    outcome recorded."""
    if after:
        outcome = await _after_it_ran(runtime, call, outcome)
    _events(runtime, ref, call, outcome)
    runtime.replay.record_step(call, outcome)
    metrics.tool_called(call.tool, outcome.status.value)
    await runtime.agent.record_tool(runtime, call, outcome)
    return outcome


def _events(runtime: Runtime, ref: str, call: ToolCall, outcome: ToolOutcome) -> None:
    """A call that did not run here (refused, rejected, its effect unknown, run by its
    framework) still appears on the stream, so a UI sees every step — with who made it, when
    its framework said (:data:`MADE_BY`)."""
    _started(runtime, ref, call.tool, call.args)
    by = {MADE_BY: outcome.metadata[MADE_BY]} if MADE_BY in outcome.metadata else {}
    _ended(
        runtime,
        ref,
        call.tool,
        status=outcome.status.value,
        cached=outcome.cached,
        output=outcome.output,
        **by,
        **_for_screen(outcome),
    )


def _for_screen(outcome: ToolOutcome) -> dict[str, Any]:
    """What a call's ``TOOL_CALL_RESULT`` carries for a screen beside its preview: where the
    whole result is kept (``artifacts``) and what it carries for a screen only (:data:`META`)."""
    shown: dict[str, Any] = {}
    if outcome.artifacts:
        shown["artifacts"] = [
            a.model_dump(mode="json", exclude_none=True) for a in outcome.artifacts
        ]
    shown.update({k: outcome.metadata[k] for k in (META, META_TRUNCATED) if k in outcome.metadata})
    return shown


def _cut(runtime: Runtime, ref: str, tool: str, status: str) -> None:
    """A call cut short — it asked a person (``paused``: it runs again on resume), the run was
    ``cancelled``, or ran out of time (``timeout``) — still ends on the stream; it has no
    output of its own: its result says why — and is not completed (``Runtime.cut``)."""
    made = runtime.open_calls.get(ref)
    _ended(runtime, ref, tool, status=status, output=CUT[status].format(tool=tool))
    if made is not None:  # (a call made again ended earlier: it was not started again)
        runtime.cut.append(made)


def unended(runtime: Runtime, *, timed_out: bool) -> None:
    """The calls still under way as the attempt ends, ended on its stream before it does
    (:func:`_cut`): a framework that runs its tools in tasks of its own (an MCP server's
    handler, Claude's) may stop them only later, and their end is not the stream's then."""
    status = ToolStatus.TIMEOUT.value if timed_out else CANCELLED
    for ref, (tool, _) in list(runtime.open_calls.items()):
        _cut(runtime, ref, tool, PAUSED if runtime.pending is not None else status)


def _started(runtime: Runtime, ref: str, tool: str, args: dict[str, Any]) -> None:
    """A call's start on the stream: ``TOOL_CALL_START``, then its ``TOOL_CALL_ARGS``."""
    runtime.open_calls[ref] = (tool, args)
    runtime.events.tool(RunEventType.TOOL_CALL_START, ref, tool=tool)
    runtime.events.tool(RunEventType.TOOL_CALL_ARGS, ref, args=args)


def _ended(runtime: Runtime, ref: str, tool: str, **result: Any) -> None:
    """A call's end on the stream, once: ``TOOL_CALL_END``, then its ``TOOL_CALL_RESULT``
    (nothing for one the attempt's end has ended already: :func:`unended`)."""
    if runtime.open_calls.pop(ref, None) is None:
        return
    runtime.events.tool(RunEventType.TOOL_CALL_END, ref, tool=tool)
    said = result_id(runtime.conversation, ref)  # the id the result has in the transcript
    runtime.events.tool(RunEventType.TOOL_CALL_RESULT, ref, said, tool=tool, **result)
