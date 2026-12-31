"""A wrapped agent as a tool another agent calls — a sub-agent:

    research = h.wrap(ReAct("You research.", model, tools=[search]), id="research")
    writer = h.wrap(ReAct("You write.", model, subagents=[research]), id="writer")

Either side may be any target (ReAct, a function, LangGraph, OpenAI Agents, Claude): a ``ReAct``
names its sub-agents (``subagents=``), and any agent's code calls another with ``agent.run``,
which is the same child run (:func:`child_run`). The model decides when to delegate, and what
to delegate at once. Calling the tool runs a *child run* of the sub-agent, inside the call:

* its id is derived from the parent's call (the parent run, the call, its occurrence: the
  call's ``idempotency_key``), so the parent's re-run finds it again; its record names its
  parent (``parent_run_id``), and its memory scope is derived from the parent's
  (``MemoryContext.agent``): it reads the parent's hand-off notes (``RUN`` visibility), its
  own go up to the parent, and the runs of one delegation tree share an agent group, named
  by the run at its top (``memory_remember(scope="group")``); it inherits the parent's
  tenant, user and thread, the documents its context draws on (``document_ids=``), its
  deadline and what is left of its time (a child never works past its parent), and its spans
  are in the parent's trace; its agent version is its own, and so is its agent's
  ``without=`` (what the parent's run is without, it is without too);
* while it works its journal is kept in the parent's, so the parent's progress saves it: after
  a crash the parent's next attempt continues the child where it was (the tool is
  ``resumable``), repeating none of its side effects;
* a child that finished answers with its output (a re-run reads it from the child's record);
  one that failed is an error the parent's model reads; one that pauses pauses the parent with
  its question — the interrupt's payload names the child (``asking.SUBAGENT``) — and the parent's
  ``resume`` hands the answer to the child and continues both;
* cancelling the parent cancels its children (``children.end_children``).

``agent.run(...)`` called inside a run — from a tool, a node, a function target's code — is the
same child run (:func:`child_run`): its id derived from where the parent called it (the tool
call, else the run) and how many runs of that agent it started there.

The tool only reads — and so runs beside the parent's other reads — when every tool the child
declares only reads and it has none the harness does not run (a framework's own tools, whose
effects are not known); otherwise it writes, and runs one at a time. Its name is the agent's
id, its description the agent's (``h.wrap(description=)``, else its function's docstring).
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import (
    Interrupt,
    InterruptResolution,
    RunRecord,
    RunStatus,
    ToolError,
    ToolSpec,
    stable_id,
)
from trellis.harness import admission, pipeline
from trellis.harness.admission import Branch
from trellis.harness.asking import SUBAGENT, asked_by
from trellis.harness.journal import Journal, content_key
from trellis.harness.result import Result
from trellis.harness.runtime import Runtime, current
from trellis.harness.tools.base import SideEffects, Tool
from trellis.harness.tools.convert import text_of
from trellis.harness.tools.mcp import side_effects_of
from trellis.harness.tools.stored import PREFIX as FILES
from trellis.harness.tools.toolbox import listed

if TYPE_CHECKING:
    from trellis.harness.agent import Agent
    from trellis.harness.budget import Budget

log = logging.getLogger("trellis.run")

#: What a nested run's id is derived from, besides where its parent is (``child_run``).
CHILD: Final = "child"
#: What a sub-agent's tool takes: the task, in words.
INPUT: Final = {
    "type": "object",
    "properties": {
        "message": {
            "type": "string",
            "description": "the task, with everything the agent needs to know to do it",
        }
    },
    "required": ["message"],
    "additionalProperties": False,
}
#: What a child's question carries over to its parent's interrupt.
ASKED: Final = (
    "reason",
    "question",
    "ui",
    "expects",
    "options",
    "multiple",
    "ui_schema",
    "component",
    "props",
    "payload_ref",
    "tool_call",
    "assignee",
    "deadline",
    "escalate_to",
)


class SubAgent:
    """A wrapped agent as a tool source (a ``ReAct``'s ``subagents=``)."""

    def __init__(
        self,
        agent: Agent,
        *,
        name: str | None,
        description: str | None,
        side_effects: SideEffects | None,
    ) -> None:
        self.agent = agent
        self.name = name or agent.id
        self.description = description or described(agent)
        self.side_effects = side_effects

    async def resolve(self) -> list[Tool]:
        spec = ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=INPUT,
            source="local",
            side_effects=self.side_effects or await _side_effects(self.agent),
        )
        return [Tool(spec, self._run, resumable=True, confined=True)]

    async def _run(self, args: dict[str, Any]) -> Any:
        """The child run for this call (:func:`child_run`, its id the call's): its output — that
        of a run stopped at a limit too, said to be cut short (:data:`STOPPED_SHORT`) — or its
        failure as the tool's error the parent's model reads."""
        parent = current()
        assert parent is not None  # the bridge runs a tool inside a run
        child = self.agent
        run_id = stable_id(parent.idempotency_key, prefix="run_")
        parent.children_made[str(parent.idempotency_key)] = run_id  # its step names it
        watched = _watched(parent)
        before = {id(f) for f in watched.replay.journal.files}
        result = await child_run(child, parent, args["message"], user=parent.user, run_id=run_id)
        why = f": {result.error.message}" if result.error is not None else ""
        stopped = result.status is RunStatus.PARTIAL and result.answer is not None
        if result.status is not RunStatus.SUCCESS and not stopped:
            raise ToolError(
                f"the {child.id} agent's run ended {result.status.value}{why}",
                source="tools",
                retryable=False,
            )
        answer = pipeline.jsonable(result.answer)
        if stopped:
            answer = f"{text_of(answer)}\n\n{STOPPED_SHORT.format(why=why)}"
        kept = [f for f in watched.replay.journal.files if id(f) not in before]
        if not kept:
            return answer
        run = watched.files_folder().rsplit("/", 1)[-1]
        named = ", ".join(f"{FILES}/{run}/{f['name']}" for f in kept)
        return f"{text_of(answer)}\n\n{KEPT_FILES.format(files=named)}"


#: What the answer of a sub-agent's run that stopped at a limit (``PARTIAL``) adds.
STOPPED_SHORT: Final = "The agent stopped before it was done{why}."
#: What a sub-agent's answer adds when its run kept files for the user (``Runtime.save_file``:
#: the run the user watches keeps them): the paths its parent's readers take them by.
KEPT_FILES: Final = "Files it kept for the user: {files}."


def _watched(runtime: Runtime) -> Runtime:
    """The run the user watches, where a sub-agent's files are kept (``Runtime.save_file``)."""
    while runtime.parent is not None:
        runtime = runtime.parent
    return runtime


async def child_run(
    agent: Agent,
    parent: Runtime,
    input: Any,
    *,
    user: str,
    run_id: str | None = None,
    thread: str | None = None,
    tenant: str | None = None,
    timeout: float | None = None,  # noqa: ASYNC109 - the run's limit, kept across attempts
    deadline: datetime | None = None,
    budget: Budget | None = None,
    without: Collection[str] = (),
    framework_options: Mapping[str, Any] | None = None,
    document_ids: Sequence[str] | None = None,
) -> Result:
    """A run of ``agent`` inside ``parent``'s — a sub-agent's call, or ``agent.run`` called
    from the parent's code — as the parent's child: started (its record names the parent and
    takes what it inherits: ``Agent._start``), or found again by its id and continued; it works
    at most what is left of the parent's time (and its own ``timeout``); a question it asks
    pauses the parent, and the parent's answer resumes it. ``run_id``: the call's, else one
    derived from where the parent is (its tool call, or its run) and how many children of this
    agent it started there, so the parent's re-run finds each again. Its result, however it
    ended.

    It is one of the parent's children at once (``admission.branch``: it waits for a slot
    under the adaptive limit, and is on the parent's task tree)."""
    if run_id is None:
        place = parent.idempotency_key or parent.run_id
        run_id = stable_id(
            place, CHILD, agent.id, parent.child_number(place, agent.id), prefix="run_"
        )
    async with admission.branch(parent, run_id, agent.id) as branch:
        left = parent.remaining()
        own = agent.timeout if timeout is None else timeout  # the call's, else the agent's
        limits = [t for t in (own, left) if t is not None]
        start = await agent._start(
            input,
            user=user,
            thread=thread,
            tenant=tenant,
            run_id=run_id,
            record_input=True,
            timeout=min(limits) if limits else None,
            deadline=deadline,
            budget=budget,
            parent=parent,
            without=without,
            framework_options=framework_options,
            document_ids=document_ids,
        )
        record = await agent.harness.runs.start(start)
        lost = record.status is RunStatus.PAUSED and run_id not in parent.replay.journal.prefixes
        with_engines(parent, await _found_paused(agent, parent, record) if lost else [])
        result = await _continued(agent, parent, record, branch)
        while result.status is RunStatus.PAUSED:
            assert result.interrupt is not None
            asked = result.interrupt
            answered = await asked_through(parent, asked, agent_id=agent.id, run_id=asked.run_id)
            result = await _answered(agent, parent, asked, answered, branch)
        branch.ended(result.status.value.lower(), error=_why(result))
        return result


async def _found_paused(agent: Agent, parent: Runtime, record: RunRecord) -> list[tuple[str, str]]:
    """The engines (``Journal.began_on``) of a child found paused that the parent's journal does
    not know as its own: a worker died after the child's pause and before the parent's. Read from
    the child's journal, unless the parent's holds a copy and the child asks its own question. One
    that cannot be read stops no recovery: its engine is unknown (``""``, on which no agent is),
    so the answer has the runs themselves read (``pipeline.engine_changed``)."""
    assert record.awaiting is not None
    journal = parent.replay.journal
    kept = journal.children.get(record.run_id)
    if kept is None or asked_by(record.awaiting):
        artifacts = agent.harness.runs.artifacts
        try:
            kept = await Journal.read(record.checkpoint, artifacts, tenant=record.tenant_id)
        except Exception as exc:
            log.warning("run %s: the engine it began on is not read: %s", record.run_id, exc)
            kept = Journal(engine="")
    journal.prefixes[record.run_id] = ""  # known now; its tables' is in its own journal
    return kept.began_on(agent.id)


def with_engines(turn: Runtime, began: Iterable[tuple[str, str]]) -> None:
    """``turn``'s run goes on with another run from here: to the engines its journal knows its
    harness's agents were on (``Journal.engines``) are added those of now, and what is known of
    those that run ``began`` on."""
    journal, now = turn.replay.journal, turn.agent.harness._engines()
    seen = journal.engines = journal.engines or {}
    for agent_id, engine in [*began, *now.items()]:
        seen[agent_id] = list(dict.fromkeys([*seen.get(agent_id, []), engine]))


async def asked_through(
    turn: Runtime, asked: Interrupt, *, agent_id: str, run_id: str, background: bool = False
) -> InterruptResolution:
    """``asked`` — the question the run ``run_id`` of ``agent_id`` waits on — asked in
    ``turn``'s run, which pauses with it (``background``: the run is a background one's, not a
    call of this turn's): the answer the turn is given."""
    named: dict[str, Any] = {
        "agent_id": agent_id,
        "run_id": run_id,
        "interrupt_id": asked.interrupt_id,
        **({"background": True} if background else {}),
    }
    return await turn.interrupt(
        content_key("subagent", run_id, asked.interrupt_id),
        payload={**(asked.payload or {}), SUBAGENT: named},
        **{name: getattr(asked, name) for name in ASKED},
    )


async def asked_for_background(
    turn: Runtime, asked: Interrupt, *, agent_id: str, run_id: str
) -> InterruptResolution:
    """A background run's question asked through ``turn`` (:func:`asked_through`), and its
    answer as one to hand that run: addressed to its question, not to the turn's."""
    answered = await asked_through(turn, asked, agent_id=agent_id, run_id=run_id, background=True)
    return answered.model_copy(update={"interrupt_id": asked.interrupt_id, "run_id": run_id})


def _why(result: Result) -> str | None:
    return result.error.message if result.error is not None else None


async def _continued(agent: Agent, parent: Runtime, record: RunRecord, branch: Branch) -> Result:
    """The child as its record says: paused or ended as it is, else run — new, or cut by a
    crash (its journal is the copy the parent's progress saved)."""
    if record.status is RunStatus.PAUSED or record.final:
        return Result.of(record)
    journal = parent.replay.journal.children.get(record.run_id)
    if journal is None:  # one of another harness's is not known here by its id: none recorded
        ours = parent.root().agent.harness.agents.get(agent.id) is agent
        journal = Journal(engine=agent.adapter.name if ours else None)
    return await _attempt(agent, parent, record, journal, None, branch=branch)


async def _answered(
    agent: Agent,
    parent: Runtime,
    asked: Interrupt,
    answer: InterruptResolution,
    branch: Branch,
) -> Result:
    """The parent's answer to the child's question, the child's own: resumed with it (in this
    process: a child is never queued, and a cancel never reaches it this way — the parent's
    ends the parent, and ``children.end_children`` the child)."""
    record = await agent.harness.runs.get(asked.run_id, tenant=parent.tenant)
    assert record is not None
    resolution = answer.model_copy(
        update={"interrupt_id": asked.interrupt_id, "run_id": asked.run_id}
    )
    journal, resumed = await agent._resumed(record, resolution, handed_on=True)
    return await _attempt(agent, parent, resumed, journal, resolution, branch=branch)


async def _attempt(
    agent: Agent,
    parent: Runtime,
    record: RunRecord,
    journal: Journal,
    resolution: InterruptResolution | None,
    *,
    branch: Branch,
) -> Result:
    """One attempt of the child inside the parent's call, its journal kept in the parent's
    meanwhile, its time what is left of the parent's; what it has spent on its ``branch``."""
    children = parent.replay.journal.children
    journal.table_prefix = journal.table_prefix or _prefix(parent.replay.journal, agent, record)
    children[record.run_id] = journal
    try:
        return await pipeline.attempt(
            agent,
            record,
            record.input,
            journal=journal,
            resolution=resolution,
            remaining=_left(parent, record),
            parent=parent,
        )
    finally:
        del children[record.run_id]
        branch.spent = dict(journal.spent)
        _kept_up(parent.replay.journal, journal)
        with_engines(parent, journal.began_on(agent.id))  # it may have found a run of its own so


def _prefix(parent: Journal, agent: Agent, record: RunRecord) -> str:
    """What a sub-agent run's tables' names begin with: its parent's own prefix (a sub-agent's
    sub-agent), its agent, and which of the parent's runs of that agent it is — kept in the
    parent's journal by the child's run id, the same on a resume."""
    if record.run_id not in parent.prefixes:
        base = "_".join(p for p in (parent.table_prefix, agent.id) if p)
        runs = sum(1 for p in parent.prefixes.values() if p.rsplit("_", 1)[0] == base)
        parent.prefixes[record.run_id] = f"{base}_{runs + 1}"
    return parent.prefixes[record.run_id]


def _kept_up(parent: Journal, child: Journal) -> None:
    """The large results the child kept (its journal's, whole or stored by reference), its
    parent's own from now on: the child keeps no checkpoint of its own (``pipeline``'s
    ``_kept_state``), so the parent reads, binds, pages and hands them on by the ref the child
    answered with, through the one resolver every reader uses (``tools.query.saved``,
    ``tools.results.stored``) and in its sandbox (``SandboxSource.with_results``)."""
    for path, text in child.results.items():
        parent.results.setdefault(path, text)
    for path, ref in child.stored.items():
        parent.stored.setdefault(path, ref)
    for path, name in child.named.items():  # the names the child was told them by
        parent.named.setdefault(path, name)


def _left(parent: Runtime, record: RunRecord) -> float | None:
    """What the child may still work: what is left of the parent's time, and of its own limit
    (``None``: neither limits it)."""
    own = record.timeout_seconds
    limits = [parent.remaining(), None if own is None else own - record.worked_seconds]
    found = [t for t in limits if t is not None]
    return max(0.0, min(found)) if found else None


async def _side_effects(agent: Agent) -> SideEffects:
    """``read`` when every tool ``agent`` declares (its own, and the MCP tools its key allows)
    only reads and none escapes the harness (its framework's own tools, whose effects the
    harness does not know: ``Adapter.own_tools``); else ``write``."""
    if agent.adapter.own_tools(agent.target, agent.sources):
        return "write"
    listing = await listed(agent.sources, gateway=agent.harness.gateway)
    effects = [t.spec.side_effects for t in listing.local]
    effects.extend(side_effects_of(d.annotations) for d in listing.defs)
    return "read" if all(effect == "read" for effect in effects) else "write"


def described(agent: Agent) -> str:
    """What the agent does: its own description (``h.wrap(description=)``), else a function
    target's docstring (its first paragraph), else what the tool is for."""
    if agent.description:
        return agent.description
    target = agent.target
    doc = inspect.getdoc(target) if inspect.isfunction(target) else None
    first = (doc or "").split("\n\n")[0]
    return first or (
        f"Ask the {agent.id} agent to do a task: give it the task in `message`; it answers "
        "when it is done, or asks a person first."
    )
