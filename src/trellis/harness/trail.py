"""What a run did, kept past its end for every agent: its tool calls in order (each one's
kind, arguments, how it ended, how long it took, its whole result, the child run a sub-agent's
call started), the decisions on them (what decided: a rule's risk, a hook, a framework's gate,
a person — and who), the skills it used (name and version), the files it kept for its user
(their paths), what it spent and what stopped it. Written once as the run ends, as one artifact
of the run in the run store (kept as long as the run is: its retention), named by the
checkpoint the run keeps (``Journal.trail``), every value passed through the redactor first.
What a later run reads of it (``tools.past_runs``: ``/runs/<run>/...``) comes from it and from
the run's record (its answer, how it started).

Bounded: each argument is the redactor's (:data:`~trellis.harness.redaction.MAX_VALUE_CHARS`),
each result whole (credentials masked): the results at most the deployment's
``history_chars`` together (``Settings``, :data:`BUDGET` by default) — its earliest steps'
first, a later result past it dropped and said so (``dropped``) — and the steps' own facts at
most :data:`STEPS_CHARS`, a later step counted (``steps_dropped``). A record the store does
not take is said in the log; the run is never failed for it."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

from trellis.harness.events import PREVIEW_CHARS, TRUNCATED
from trellis.harness.files import part
from trellis.harness.journal import RAN, UNTIMED, Journal, Seen, call_key
from trellis.harness.redaction import DEFAULT as REDACTOR

if TYPE_CHECKING:
    from trellis.contracts import ArtifactRef, RunRecord, ToolCall, ToolOutcome
    from trellis.harness.runs import RunArtifacts

log = logging.getLogger("trellis.harness")

#: What the record is stored as.
MEDIA_TYPE: Final = "application/json"
#: The most characters of results the record holds by default (``Settings.history_chars``):
#: its steps' results whole up to it, a later one dropped (said so).
BUDGET: Final = 4_000_000
#: The most characters of a step's own facts (its arguments cut by the redactor), however many
#: steps: past it the later steps are counted, not kept (``steps_dropped``).
STEPS_CHARS: Final = 80_000
#: The tools a skill is loaded with, by the harness or a framework's own (Claude Code's).
SKILL_LOADERS: Final = frozenset({"load_skill", "Skill"})
#: A skill's ``SKILL.md`` named in a step's arguments: the skill's name.
_SKILL_MD: Final = re.compile(r"([a-z0-9][a-z0-9-]{0,63})/SKILL\.md")
#: The kind of a step whose tool the run did not know.
UNKNOWN: Final = "unknown"


def masked(value: Any) -> Any:
    """``value`` as the redactor gives a tool's input or output: a copy, credentials masked."""
    return REDACTOR.redact_output(value)


def text_of(value: Any) -> str:
    """A result as text: a string as it is, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


def _used(
    skills: Mapping[str, str],
    read: Sequence[str],
    steps: list[dict[str, Any]],
    opening: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """The skills a run used, with their versions where it was given them (``skills``; else
    ``unknown``): read by its model where the harness serves them (``read``:
    ``sandbox.read_skill``), loaded by a loader naming it (:data:`SKILL_LOADERS`: the harness's,
    Claude Code's ``Skill``), or its ``SKILL.md`` opened by a step of the framework's own (of
    ``opening``: the steps whose record names a ``SKILL.md``) — each by a step that ended ok."""
    done = [s for s in steps if s["status"] == "ok"]
    loaded = {
        str(s["args"].get(key)).removeprefix("trellis:")
        for s in done
        if s["tool"] in SKILL_LOADERS
        for key in ("name", "skill")
        if s["args"].get(key)
    }
    opened = {
        m
        for s in opening
        if s["status"] == "ok"
        for m in _SKILL_MD.findall(json.dumps(s["args"], default=str))
    }
    names = dict.fromkeys([*read, *sorted(loaded | opened)])
    return [{"name": n, "version": skills.get(n, UNKNOWN)} for n in names]


def record_of(
    journal: Journal,
    stopped: Mapping[str, Any],
    spent: Mapping[str, float],
    *,
    run_id: str = "",
    facts: Mapping[str, Any] | None = None,
    budget: int = BUDGET,
) -> bytes:
    """The record of the run ``journal`` holds, ended as ``stopped`` says, as stored: with
    ``facts`` (``tools.past_runs.about``), each tool's kind, the tools it was offered (as
    JSON, written as it is), the skills used and the files' paths (each with the step that made
    it, where known)."""
    facts = facts or {}
    said: dict[str, Any] = {  # the record before what it was offered, then the rest
        "stopped": masked(dict(stopped)),
        "spent": dict(spent),
        "decisions": masked(journal.decisions),
        "budget": budget,
    }
    rest: dict[str, Any] = {"offered_left": facts.get("offered_left", 0), "steps": []}
    size = steps_size = dropped = 0  # the results' characters, the steps' own
    seen = journal.seen_so_far  # read once: a pydantic private attribute's every read costs
    taken, kinds, opening = steps_of(journal, seen), facts.get("kinds", {}), []
    named = {id(whole): call_id for call_id, whole in seen.shown.items()}
    for index, (call, outcome) in enumerate(taken):
        step = _step(call, outcome, kinds.get(call.tool, UNKNOWN), seen)
        output = seen.whole.get(id(outcome), outcome.output)
        if id(output) in named:  # its event's preview was cut: the call it named
            step["call_id"] = named[id(output)]
            step["artifacts"] += _kept_as(journal, step["call_id"])
        result, step["size"] = _result(output, budget - size)
        own = json.dumps(step, default=str)
        steps_size += len(own)
        if steps_size > STEPS_CHARS:
            rest["steps_dropped"] = len(taken) - index
            break
        if result is None:
            step["dropped"] = True
            dropped += 1
        else:
            step["output"] = result
            size += len(result)
        rest["steps"].append(step)
        if "/SKILL.md" in own:  # it may have opened a skill (:func:`_used`)
            opening.append(step)
    if dropped:
        rest["results_dropped"] = dropped
    rest["skills"] = _used(facts.get("skills", {}), facts.get("read", ()), rest["steps"], opening)
    named = taken[: len(rest["steps"])] if journal.files else []  # the steps a file may name
    made = {call_key(c.tool, c.args): n for n, (c, _) in enumerate(named, 1)}
    rest["files"] = _files(journal, str(facts.get("conversation", run_id)), run_id, made)
    head, tail = json.dumps(said, default=str), json.dumps(rest, default=str)
    return f'{head[:-1]}, "offered": {facts.get("offered", "[]")}, {tail[1:]}'.encode()


def _kept_as(journal: Journal, call_id: str) -> list[str]:
    """The content name call ``call_id``'s whole result is kept under (``Journal.cut_refs``),
    when the run kept it — by any engine, at its own limit: a later reader pages it by that."""
    ref = journal.cut_refs.get(call_id)
    kept = {p.rsplit("/", 1)[-1] for p in (*journal.results, *journal.stored)}
    return [ref] if ref in kept else []


def steps_of(journal: Journal, seen: Seen | None = None) -> list[tuple[ToolCall, ToolOutcome]]:
    """The run's steps in order: its trajectory, and the calls its framework ran itself
    (``Seen.observed``, this process's: ``seen``, when its caller read it already) each after
    the steps the trajectory held then."""
    taken = list(journal.trajectory)
    for at, call, outcome in reversed((seen or journal.seen_so_far).observed):
        taken.insert(at, (call, outcome))
    return taken


def _step(call: ToolCall, outcome: ToolOutcome, kind: str, seen: Seen) -> dict[str, Any]:
    """A step's own facts, masked: its tool and kind, arguments, how it ended, when it started
    and how long it took (and how that is known: ``journal.Seen.timing``; a step of an earlier
    attempt, as its outcome says), its artifacts, the child run it started, and whether only
    its preview is kept (a step of an earlier attempt)."""
    step = masked(
        {
            "tool": call.tool,
            "kind": kind,
            "args": call.args,
            "status": outcome.status.value,
            "error_class": outcome.error_class,
            "artifacts": [a.artifact_id for a in outcome.artifacts],
        }
    )
    untimed = (None, outcome.latency_ms, UNTIMED if outcome.latency_ms is None else RAN)
    started, step["latency_ms"], step["timing"] = seen.timing.get(id(outcome), untimed)
    step["started_at"] = (
        None if started is None else datetime.fromtimestamp(started, UTC).isoformat()
    )
    if (child := outcome.metadata.get("child_run")) is not None:
        step["child_run"] = child
    if id(outcome) not in seen.whole and _previewed(outcome):
        step["preview_only"] = True
    return step


def _result(output: Any, room: int) -> tuple[str | None, int]:
    """A step's whole result masked, and its size, when it fits in ``room`` characters; else
    ``None`` and its size (a result past the budget is not masked: it is not read)."""
    if output is None:
        return "", 0
    result = text_of(output)
    if len(result) > room:
        return None, len(result)
    if isinstance(output, int | float):  # nothing in a number is masked: encoded once
        return result, len(result)
    result = text_of(REDACTOR.redact_whole(output))
    return result, len(result)


def _files(
    journal: Journal, conversation: str, run_id: str, made: Mapping[str, int]
) -> list[dict[str, Any]]:
    """The files the run kept, each at its address (``/files/<chat>/<run>/<name>``) and with
    the step that made it (``made``: each step by its call's key), where the harness knows it
    (``Runtime.save_file``); ``None`` where it does not."""
    return [
        {
            "path": f"/files/{part(conversation)}/{run_id}/{f['name']}",
            "type": f.get("content_type"),
            "size": f.get("size"),
            "step": made.get(f.get("call") or ""),
        }
        for f in journal.files
    ]


def _previewed(outcome: ToolOutcome) -> bool:
    """Whether ``outcome`` keeps the stream's preview of a longer result (``events.preview``):
    marked so (:data:`~trellis.harness.events.TRUNCATED`), or — kept before it was marked — a
    cut text."""
    if outcome.metadata.get(TRUNCATED) is True:
        return True
    output = outcome.output
    return isinstance(output, str) and len(output) == PREVIEW_CHARS + 1 and output[-1] == "…"


async def kept(
    artifacts: RunArtifacts,
    run_id: str,
    journal: Journal,
    *,
    stopped: Mapping[str, Any],
    spent: Mapping[str, float],
    worker_id: str | None,
    tenant: str,
    facts: Mapping[str, Any] | None = None,
    budget: int = BUDGET,
) -> ArtifactRef | None:
    """The run's record stored as its artifact; ``None`` when the store did not take it."""
    try:
        return await artifacts.upload(
            run_id,
            record_of(journal, stopped, spent, run_id=run_id, facts=facts, budget=budget),
            mime_type=MEDIA_TYPE,
            worker_id=worker_id,
            tenant=tenant,
        )
    except Exception as exc:  # the run has ended: its record is not worth failing it
        log.warning("run %s: what it did was not kept: %s", run_id, type(exc).__name__)
        return None


async def read(artifacts: RunArtifacts, record: RunRecord) -> dict[str, Any] | None:
    """What an ended run did, as it kept it; ``None`` when it kept none, or it is gone."""
    if not record.final or not record.checkpoint:
        return None
    try:
        journal = await Journal.read(record.checkpoint, artifacts, tenant=record.tenant_id)
        if journal.trail is None:
            return None
        data = await artifacts.download(journal.trail.artifact_id, tenant=record.tenant_id)
    except Exception as exc:
        log.warning("run %s: what it did was not read: %s", record.run_id, type(exc).__name__)
        return None
    return None if data is None else json.loads(data)
