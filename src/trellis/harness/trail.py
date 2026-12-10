"""What a run did, kept past its end for every agent: its tool calls in order (each one's
arguments, how it ended, its result or the artifact holding it), the decisions on them (what
decided: a rule's risk, a hook, a framework's gate, a person — and who), what it spent and
what stopped it. Written once as the run ends, as one artifact of the run in the run store
(where its large results are kept, and kept as long), named by the checkpoint the run keeps
(``Journal.trail``), every value passed through the redactor first.

Bounded: each value is the redactor's (:data:`~trellis.harness.redaction.MAX_VALUE_CHARS`),
and the whole record at most :data:`~trellis.harness.tools.results.MAX_CHARS` — the size past
which a tool's result is kept aside — its earliest steps first, the rest counted
(``steps_dropped``). A record the store does not take is said in the log; the run is never
failed for it."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from trellis.harness.redaction import DEFAULT as REDACTOR

if TYPE_CHECKING:
    from trellis.contracts import ArtifactRef, RunRecord
    from trellis.harness.journal import Journal
    from trellis.harness.runs import RunArtifacts

log = logging.getLogger("trellis.harness")

#: What the record is stored as.
MEDIA_TYPE: Final = "application/json"
#: The most decisions a run's journal holds (each a short event's fields).
DECISIONS: Final = 500


def decided(decisions: list[dict[str, Any]], data: Mapping[str, Any]) -> None:
    """A ``decision`` event's fields, kept in the run's journal (``Journal.decisions``): one
    the attempt says again (a replayed call) is kept once, and no more than
    :data:`DECISIONS`."""
    entry = dict(data)
    if len(decisions) < DECISIONS and entry not in decisions:
        decisions.append(entry)


def masked(value: Any) -> Any:
    """``value`` as the redactor gives a tool's input or output: a copy, credentials masked."""
    return REDACTOR.redact_output(value)


def record_of(journal: Journal, stopped: Mapping[str, Any], spent: Mapping[str, float]) -> bytes:
    """The record of the run ``journal`` holds, ended as ``stopped`` says, as stored."""
    from trellis.harness.tools.results import MAX_CHARS  # noqa: PLC0415 - it imports events

    said: dict[str, Any] = {
        "stopped": masked(dict(stopped)),
        "spent": dict(spent),
        "decisions": masked(journal.decisions),
        "steps": [],
    }
    size = len(json.dumps(said, default=str))
    for index, (call, outcome) in enumerate(journal.trajectory):
        step = masked(
            {
                "tool": call.tool,
                "args": call.args,
                "status": outcome.status.value,
                "output": outcome.output,
                "error_class": outcome.error_class,
                "artifacts": [a.artifact_id for a in outcome.artifacts],
            }
        )
        size += len(json.dumps(step, default=str))
        if size > MAX_CHARS:
            said["steps_dropped"] = len(journal.trajectory) - index
            break
        said["steps"].append(step)
    return json.dumps(said, default=str).encode()


async def kept(
    artifacts: RunArtifacts,
    run_id: str,
    journal: Journal,
    *,
    stopped: Mapping[str, Any],
    spent: Mapping[str, float],
    worker_id: str | None,
    tenant: str,
) -> ArtifactRef | None:
    """The run's record stored as its artifact; ``None`` when the store did not take it."""
    try:
        return await artifacts.upload(
            run_id,
            record_of(journal, stopped, spent),
            mime_type=MEDIA_TYPE,
            worker_id=worker_id,
            tenant=tenant,
        )
    except Exception as exc:  # the run has ended: its record is not worth failing it
        log.warning("run %s: what it did was not kept: %s", run_id, type(exc).__name__)
        return None


async def read(artifacts: RunArtifacts, record: RunRecord) -> dict[str, Any] | None:
    """What an ended run did, as it kept it; ``None`` when it kept none, or it is gone."""
    from trellis.harness.journal import Journal  # noqa: PLC0415 - it imports the runs store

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
