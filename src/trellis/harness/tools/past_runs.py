"""What an earlier run of the user's produced, read by a later run at the same addresses on every
adapter, with ``read_file`` (pages) and ``query_result`` (SQL, where it is a table):

* ``/runs/<run>`` — its manifest: how it started (a message in a chat, a schedule's fire, a
  sub-agent's call, a background task), its agent and chat, when, how it ended, what it spent,
  the skills it used, and every address below that holds something;
* ``/runs/<run>/answer`` — its whole answer (its record's ``output``);
* ``/runs/<run>/steps`` — its tool calls in order: each one's kind, arguments, how it ended,
  how long it took, its result's size (a short one shown) and the child run it started;
* ``/runs/<run>/results/<n>`` — step ``n``'s whole result;
* ``/files/<chat>/<run>/<name>`` — a file it kept for the user (``tools.stored``).

Nothing is stored for this: the answer and how the run started are its record's, the rest what
it kept of itself as it ended (``trail.py``), both kept as long as the run store keeps the run.
Read only within the reading run's tenant and user (``identity.turn_user``: a schedule's fire
is its owner's): another's run, or none, reads as not kept — never its content; a run whose
record outlived what it kept says so.
"""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Mapping
from typing import Any, Final

from trellis.contracts import RunRecord, ToolSpec
from trellis.harness import snapshots, trail
from trellis.harness.bounded import LRU
from trellis.harness.conversation import BACKGROUND, text_of
from trellis.harness.history import notification_in
from trellis.harness.identity import run_user
from trellis.harness.journal import OBSERVED, RAN
from trellis.harness.redaction import DEFAULT as REDACTOR
from trellis.harness.runtime import Runtime, current
from trellis.harness.tools import query, results, stored

#: Where the model reads an earlier run's.
PREFIX: Final = "/runs"
_PATH: Final = re.compile(
    r"^/runs/(?P<run>[\w-]+)(?:/(?P<what>question|answer|steps|results/(?P<n>\d+)))?/?$"
)
#: The most runs a child run's address is followed up to one the reader may read.
PARENTS: Final = 4
#: The most characters of a step's result shown in ``/runs/<run>/steps`` (its address holds it
#: whole), and of its decisions in the manifest.
SHOWN: Final = 300
DECISIONS_CHARS: Final = 2_000
NOT_KEPT: Final = (
    "Error: no run {run} of yours is kept: it is not yours, it never was, or the run store let "
    "go of it (past its retention). list_runs lists your runs."
)
NO_PATH: Final = (
    "Error: {path} is no run's address: /runs/<run>, /runs/<run>/question, /runs/<run>/answer, "
    "/runs/<run>/steps or /runs/<run>/results/<n>."
)
NOT_ENDED: Final = "Error: run {run} has not ended: what it did is kept once it ends."
NO_RECORD: Final = (
    "Error: run {run} keeps no record of its steps (a sub-agent's call is its parent's step; "
    "else it is no longer kept)."
)
NO_ANSWER: Final = "Error: run {run} ended with no answer."
NO_STEP: Final = "Error: run {run} has no step {n}: it made {count} tool calls."
DROPPED: Final = (
    "Error: step {n}'s result of run {run} was not kept: past that run's history budget of "
    "{budget} characters (its earlier steps' results came first)."
)
#: The most tools a run's record names as offered to it.
OFFERED: Final = 200
#: The most large results of a chat's earlier turns a later turn is told of (:func:`earlier`),
#: the newest; the rest counted.
EARLIER_NOTED: Final = 10
EARLIER_HEAD: Final = (
    "Large results this chat's earlier turns kept, newest first (a data reference names one by "
    "the last part of its path):"
)
#: The harness's readers, offered beside a run's own tools (``results.READERS``).
_READERS: Final = frozenset(r[0] for r in results.READERS)
#: What :func:`kind_of` reads of a tool of the run's toolbox: with the names, a tool set's key
#: in :data:`_OFFERED` (read in C, a tuple per tool)
_KIND_READS: Final = operator.attrgetter(
    "spec.name", "spec.source", "spec.server", "resumable", "feature", "confined"
)
#: Each tool set's offered tools as a run's record holds them (JSON), how many past
#: :data:`OFFERED`, and each name's kind (:func:`_tool_set`): the same for every run given the
#: same tools, whose objects a run builds anew (the schedule tools say when it is)
_OFFERED: LRU[tuple[Any, ...], tuple[str, int, dict[str, str]]] = LRU()
#: How each step's time is known, said after it (``journal.Seen.timing``).
TIMED: Final = {RAN: "", OBSERVED: " (seen by the harness from its call to its result)"}
#: What a run's record holds to explain it from, and what it does not.
WHY: Final = (
    "Its model's reasoning is not kept: why it did something is read from what it did — its "
    "steps, their results, what it was offered and what was approved or refused."
)
HOW_READ: Final = (
    'Each address is read with read_file(file_path="..."); a result or file that is a table '
    'is also queried with query_result(file_path="...", sql=...), another run\'s beside it '
    'with results=["..."] (the tables t1, t2...).'
)


def about(runtime: Runtime, read: set[str]) -> dict[str, Any]:
    """What a run's record (``trail.record_of``) says of it beyond its journal, from where the
    run knows it: the tools it was offered (its own and its framework's, the first
    :data:`OFFERED` by name) and each one's kind (:func:`kind_of`), the skills it was given and
    their versions, those its model ``read`` (``sandbox.skills_read``), and its conversation
    (where its files are kept). The tools are read once per tool set (:data:`_OFFERED`: by
    every name and what :func:`kind_of` reads of it); ``kinds`` names every tool the run could
    call, ``offered`` is the list as JSON."""
    toolbox, native = runtime.toolbox, runtime.native
    key = (tuple(toolbox), tuple(map(_KIND_READS, toolbox.values())), tuple(native))
    known = _OFFERED.get(key)
    if known is None:
        known = _OFFERED[key] = _tool_set(runtime)
    offered, left, kinds = known
    return {
        "kinds": kinds,
        "offered": offered,
        "offered_left": left,
        "skills": dict(runtime.skill_versions),
        "read": sorted(read),
        "conversation": runtime.conversation,
    }


def _tool_set(runtime: Runtime) -> tuple[str, int, dict[str, str]]:
    """The tools ``runtime``'s run is offered, the first :data:`OFFERED` by name with their kinds,
    as JSON; how many more; and the kind of each tool it could call (:func:`kind_of`): its
    own, its framework's and the harness's readers."""
    names = sorted({*runtime.toolbox, *runtime.native})
    kinds = {n: kind_of(runtime, n) for n in {*_READERS, *names}}
    offered = json.dumps([{"tool": n, "kind": kinds[n]} for n in names[:OFFERED]])
    return offered, max(0, len(names) - OFFERED), kinds


def kind_of(runtime: Runtime, name: str) -> str:
    """What tool ``name`` is in ``runtime``'s run, from its spec: an MCP server's tool (the
    server and its own name for it), an OpenAPI operation (its operation id), another agent
    over A2A, the memory service's, a sub-agent, one of the harness's own, the framework's
    own, else the agent's own."""
    tool = runtime.toolbox.get(name)
    if tool is None:
        if name in runtime.native:
            return "framework's own"
        return "harness" if name in _READERS else trail.UNKNOWN
    if tool.spec.source != "local":
        return _sourced(tool.spec)
    if tool.resumable:
        return "sub-agent"
    return "harness" if tool.feature is not None or tool.confined else "agent's own"


def _sourced(spec: ToolSpec) -> str:
    """The kind of a tool from elsewhere: an MCP server's (the server, and its own name for the
    tool), an OpenAPI operation (its operation id), another agent's over A2A, memory's."""
    if spec.source == "mcp" and spec.server:
        return f"mcp (server {spec.server}, tool {spec.name.removeprefix(f'{spec.server}-')})"
    if spec.source == "openapi":
        return f"openapi (operation {spec.name})"
    return str(spec.source)


def is_run_path(path: str) -> bool:
    """Whether ``path`` (with its leading ``/``) is an earlier run's address."""
    return path == PREFIX or path.startswith(f"{PREFIX}/")


def told(runtime: Runtime, said: str | None) -> None:
    """The run told ``said`` (``own_runs.note``: its schedule's previous fire) in its context,
    after the files it is told of (``tools.stored.told``)."""
    if said is not None:
        runtime.context = "\n\n".join(p for p in (runtime.pushed_context, said) if p)


def earlier(runtime: Runtime) -> str | None:
    """What a turn is told of the large results its chat's earlier turns kept (handed on by
    reference, held in this process, saved in its graph's state): a line each — its path, the
    tool that returned it, when — the newest :data:`EARLIER_NOTED`; ``None`` for none. Said
    where the turns are replayed without their calls: not where the framework holds them
    (``Agent.keeps_turns``), nor where memory replays them."""
    journal = runtime.replay.journal
    known: dict[str, None] = dict.fromkeys([*journal.result_refs, *runtime.earlier_results])
    paths = [p for p in reversed(known) if p not in journal.results]
    if not paths or runtime.run_memory is not None or runtime.agent.keeps_turns(runtime):
        return None
    lines = [EARLIER_HEAD, *(_earlier_line(runtime, p) for p in paths[:EARLIER_NOTED])]
    if len(paths) > EARLIER_NOTED:
        lines.append(f"- and {len(paths) - EARLIER_NOTED} more")
    return "\n".join(lines)


def _earlier_line(runtime: Runtime, path: str) -> str:
    """One kept result of an earlier turn: its path, its tool, when it was fetched."""
    ref = runtime.replay.journal.result_refs.get(path)
    at = getattr(ref, "fetched_at", None) or runtime.kept_at.get(path)
    tool = query.returned_by(runtime, path) or "a tool"
    return f"- {path}: {tool}'s result, fetched {stored.when(at)}"  # unknown: said so


def readable(runtime: Runtime) -> bool:
    """Whether the run can read an earlier run's addresses: it is offered ``read_file``
    (``tools.stored.readers``: a graph built by hand only where it binds it)."""
    return results.READ_FILE in stored.readers(runtime)


def addresses(run_id: str) -> dict[str, str]:
    """A run's addresses, as ``list_runs`` and a starting note give them."""
    return {"run": f"{PREFIX}/{run_id}", "answer": f"{PREFIX}/{run_id}/answer",
            "steps": f"{PREFIX}/{run_id}/steps"}  # fmt: skip


async def record_of(runtime: Runtime, run_id: str) -> RunRecord | None:
    """Run ``run_id`` when the reading run may read it, as ``list_runs`` lists runs
    (:func:`ours`), or it is a child run (a sub-agent's call's) of one it may read, followed up
    at most :data:`PARENTS` runs; else ``None``."""
    if runtime.user is None:
        return None
    runs = runtime.agent.harness.runs
    found = above = await runs.get(run_id, tenant=runtime.tenant)
    for _ in range(PARENTS + 1):
        if above is None:
            return None
        if ours(runtime, above):
            return found
        if above.parent_run_id is None or not _users(runtime, above):
            return None
        above = await runs.get(above.parent_run_id, tenant=runtime.tenant)
    return None


def ours(runtime: Runtime, record: RunRecord) -> bool:
    """Whether ``record`` is the reading run's user's, of its tenant, and a run of its agent no
    other run started or a background task its agent started (:func:`task_of`): a run
    ``list_runs`` lists."""
    if not _users(runtime, record):
        return False
    own = record.agent_id == runtime.agent.id and record.parent_run_id is None
    return own or task_of(runtime, record) is not None


def _users(runtime: Runtime, record: RunRecord) -> bool:
    """Whether ``record`` is the reading run's user's (whom it acts for), of its tenant."""
    return record.tenant_id == runtime.tenant and run_user(record) == runtime.user


def task_of(runtime: Runtime, record: RunRecord) -> Mapping[str, Any] | None:
    """Where the background task ``record`` came from (its :data:`BACKGROUND`: the sub-agent's
    name, the chat), when this agent started it; ``None`` for any other run."""
    origin = record.metadata.get(BACKGROUND)
    started = isinstance(origin, Mapping) and origin.get("agent") == runtime.agent.id
    return origin if started else None


async def text(path: str) -> tuple[str, dict[str, Any]] | str:
    """What ``path`` holds, as text, and where it came from (a kept file's record's shape:
    ``tools.stored.made``); or what is wrong, as the model reads it."""
    found = await _ended(path)
    if isinstance(found, str):
        return found
    runtime, record, what = found
    run_id = record.run_id
    made = {"run": run_id, "saved_at": record.updated_at.isoformat()}
    if what == "question":
        return question(record.input), {**made, "source": "what it was asked"}
    if what == "answer":
        if record.output is None:
            return NO_ANSWER.format(run=run_id)
        return trail.text_of(record.output), {**made, "source": "its answer"}
    return await _kept(runtime, record, what, made)


async def _kept(
    runtime: Runtime, record: RunRecord, what: str | None, made: dict[str, Any]
) -> tuple[str, dict[str, Any]] | str:
    """What run ``record`` kept of itself (``trail.read``), at ``what``: its manifest, its
    steps, a step's result; or why it is not there."""
    run_id = record.run_id
    kept = await trail.read(runtime.agent.harness.runs.artifacts, record)
    if what is None:
        return manifest(runtime, record, kept), {**made, "source": "its manifest"}
    if kept is None:
        return NO_RECORD.format(run=run_id)
    if what == "steps":
        return _steps(run_id, kept), {**made, "source": "its steps"}
    return _result(run_id, kept, int(what.rsplit("/", 1)[1]), made)


async def _ended(path: str) -> tuple[Runtime, RunRecord, str | None] | str:
    """The reading run, the ended run of its user's ``path`` names, and what of it (``None``:
    its manifest); or what is wrong."""
    runtime = current()
    found = _PATH.match(path)
    if runtime is None or found is None:
        return NO_PATH.format(path=path)
    record = await record_of(runtime, found["run"])
    if record is None:
        return NOT_KEPT.format(run=found["run"])
    if not record.final:
        return NOT_ENDED.format(run=found["run"])
    return runtime, record, found["what"]


def _result(
    run_id: str, kept: dict[str, Any], number: int, made: dict[str, Any]
) -> tuple[str, dict[str, Any]] | str:
    """Step ``number``'s whole result of what run ``run_id`` kept; or why it is not there."""
    steps = kept["steps"]
    if not 1 <= number <= len(steps):
        return NO_STEP.format(run=run_id, n=number, count=len(steps))
    step = steps[number - 1]
    if "output" not in step:
        return DROPPED.format(n=number, run=run_id, budget=kept.get("budget"))
    return step["output"], {**made, "source": step["tool"]}


async def read(path: str, offset: int = 0, limit: int = results.READ_LINES) -> str:
    """``read_file`` of an earlier run's address: its lines from ``offset``."""
    found = await text(path)
    if isinstance(found, str):
        return found
    return results.page(found[0], path, offset, limit)


def question(given: Any) -> str:
    """What the user asked a run (a notification's own text), masked as every kept value is,
    whole."""
    told = notification_in(given)
    asked = told.content if told is not None else text_of(given)
    return str(REDACTOR.redact_whole(asked))


def started(record: RunRecord) -> str:
    """How a run started, from its record: a schedule's fire (named, and when), a sub-agent's
    call (its parent run), a background task, or a message."""
    schedule = record.metadata.get("schedule_id")
    if isinstance(schedule, str):
        name = record.metadata.get("schedule_name") or schedule
        return f"a fire of the schedule {name} ({schedule})"
    if record.parent_run_id is not None:
        return f"a sub-agent's call in run {record.parent_run_id} ({PREFIX}/{record.parent_run_id})"
    task = record.metadata.get(BACKGROUND)
    if isinstance(task, dict):
        return f"a background task ({task.get('name')})"
    return "a message in a chat"


def manifest(runtime: Runtime, record: RunRecord, kept: dict[str, Any] | None) -> str:
    """A run in a few lines: what it is and every address that holds something of it."""
    asked = question(record.input)
    clipped = asked if len(asked) <= SHOWN else f"{asked[:SHOWN]}…"
    lines = [_header(runtime, record), f"It was asked: {clipped}"]
    if record.error is not None:
        lines.append(f"Its error: {record.error.message[:SHOWN]}")
    if kept is not None:
        lines.extend(_facts(kept))
    lines.append("Its addresses:")
    lines.extend(_addressed(record, kept))
    lines.extend((WHY, HOW_READ))
    return "\n".join(lines)


def _header(runtime: Runtime, record: RunRecord) -> str:
    """Whose run it is, where, how it started and ended, and how long it worked."""
    zone = snapshots.zone(runtime)
    here = " (this chat)" if record.thread_id == runtime.thread else ""
    return (
        f"Run {record.run_id} of the agent {record.agent_id}, in the chat "
        f"{record.thread_id or '(none)'}{here}: started "
        f"{snapshots.said_at(record.created_at, zone)} by {started(record)}; ended "
        f"{snapshots.said_at(record.updated_at, zone)}, {record.status.value.lower()}, after "
        f"{round(record.worked_seconds)} s of work."
    )


def _facts(kept: dict[str, Any]) -> list[str]:
    """What the run kept of itself said: its spend, the skills it used, its approvals."""
    spent = kept.get("spent") or {}
    skills = ", ".join(f"{s['name']} (version {s['version']})" for s in kept.get("skills", []))
    lines = [
        f"Spent: {int(spent.get('tokens') or 0)} tokens, "
        f"${round(float(spent.get('cost') or 0.0), 6)}.",
        f"Skills it used (as the harness saw them read): {skills or 'none'}.",
        _offered(kept),
    ]
    if kept.get("decisions"):
        decided = json.dumps(kept["decisions"], default=str)[:DECISIONS_CHARS]
        lines.append(f"Decisions on its calls (approvals): {decided}")
    return lines


def _offered(kept: dict[str, Any]) -> str:
    """The tools the run was offered, each with its kind, and those it did not call."""
    offered, used = kept.get("offered") or [], {s["tool"] for s in kept["steps"]}
    named = ", ".join(f"{o['tool']} [{o['kind']}]" for o in offered)
    left = f" and {kept['offered_left']} more" if kept.get("offered_left") else ""
    unused = ", ".join(o["tool"] for o in offered if o["tool"] not in used)
    return (
        f"Tools it was offered: {named or 'none recorded'}{left}. Not called: {unused or 'none'}."
    )


def _addressed(record: RunRecord, kept: dict[str, Any] | None) -> list[str]:
    """Each address that holds something of the run, and what was not kept."""
    run = record.run_id
    lines = [f"- {PREFIX}/{run}/question: what it was asked, whole"]
    if record.output is None:
        lines.append("- no answer")
    else:
        chars = len(trail.text_of(record.output))
        lines.append(f"- {PREFIX}/{run}/answer: its whole answer ({chars} chars)")
    if kept is None:
        return [*lines, f"- its steps are not kept ({NO_RECORD.format(run=run)[7:]})"]
    steps = kept["steps"]
    lines.append(f"- {PREFIX}/{run}/steps: its {len(steps)} tool calls, in order")
    lines.extend(f"- {_result_line(run, n, s)}" for n, s in enumerate(steps, start=1))
    lines.extend(
        f"- {f['path']}: a file it kept ({f.get('type')}, {f.get('size')} bytes; {_maker(f)})"
        for f in kept.get("files", [])
    )
    return [*lines, *_cut(kept)]


def _maker(kept_file: dict[str, Any]) -> str:
    """Which step made a file the run kept, where the harness knows it."""
    step = kept_file.get("step")
    return "the step that made it is not known" if step is None else f"made by step {step}"


def _result_line(run: str, n: int, step: dict[str, Any]) -> str:
    where = f"{PREFIX}/{run}/results/{n}"
    if "output" not in step:
        return f"{where}: step {n}'s result ({step['tool']}): not kept, past the budget"
    return f"{where}: step {n}'s whole result ({step['tool']}, {step.get('size', 0)} chars)"


def _cut(kept: dict[str, Any]) -> list[str]:
    """What the record left out, said: steps past its bound, results past its budget."""
    said = []
    if kept.get("steps_dropped"):
        said.append(f"- {kept['steps_dropped']} later steps were not kept (past its bound)")
    if kept.get("results_dropped"):
        said.append(
            f"- {kept['results_dropped']} results were not kept: past its history budget of "
            f"{kept.get('budget')} characters"
        )
    return said


def _steps(run: str, kept: dict[str, Any]) -> str:
    """A run's steps, one block each (:func:`_block`), and what was not kept."""
    files = kept.get("files", [])
    blocks = [
        _block(run, n, s, kept.get("budget"), [f["path"] for f in files if f.get("step") == n])
        for n, s in enumerate(kept["steps"], start=1)
    ]
    blocks.extend(_cut(kept))
    return "\n".join(blocks) if blocks else "It made no tool calls."


def _block(run: str, n: int, step: dict[str, Any], budget: Any, files: list[str]) -> str:
    """Step ``n``: its tool and kind, how it ended, when it started and how long it took (and
    how that is known), its arguments, its result (its address; a short one shown), the files
    it made and the child run it started."""
    lines = [
        f"{n}. {step['tool']} [{step.get('kind', trail.UNKNOWN)}] {step['status']}, {_took(step)}",
        f"   arguments: {json.dumps(step['args'], default=str, ensure_ascii=False)}",
    ]
    if "output" in step:
        output = step["output"]
        shown = output if len(output) <= SHOWN else f"{output[:SHOWN]}…"
        lines.append(f"   result ({step.get('size', 0)} chars, whole at "
                     f"{PREFIX}/{run}/results/{n}): {shown}")  # fmt: skip
        if step.get("preview_only"):
            lines.append(f"   (only its first {len(output) - 1} characters were kept)")
    else:
        lines.append(f"   result: not kept (past the history budget of {budget})")
    lines.extend(f"   made the file {path}" for path in files)
    if step.get("child_run"):
        lines.append(f"   started the run {step['child_run']}: {PREFIX}/{step['child_run']}")
    return "\n".join(lines)


def _took(step: dict[str, Any]) -> str:
    """When a step started and how long it took, and how the harness knows it
    (``journal.Seen.timing``): timed as it ran it, or seen from its call to its result."""
    took = step.get("latency_ms")
    if took is None:
        return "time unknown"
    how = TIMED.get(step.get("timing") or RAN, "")
    at = f"started {step['started_at']}, " if step.get("started_at") else ""
    return f"{at}{took} ms{how}"
