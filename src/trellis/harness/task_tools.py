"""The five background-task tools — Deep Agents' async sub-agent tools, by name — in one table:
what each does, and what its result is. One interface, governed one way wherever the task runs:
on a server of yours (Deep Agents' own tools: ``bridges.async_tasks``) or in the harness
(``background``, ``bridges.background_tasks``). And the source a task's notification is marked
with."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from trellis.harness.tools.base import FRESHNESS, STATIC, SideEffects

START: Final = "start_async_task"
CHECK: Final = "check_async_task"
UPDATE: Final = "update_async_task"
CANCEL: Final = "cancel_async_task"
LIST: Final = "list_async_tasks"
#: What each tool does: a task started, sent new instructions or cancelled is a write — the
#: sub-agent's own calls are governed in its run, so the write is announced on the run's
#: stream and nobody is asked, unless the tool catalog says more; its status and the list of
#: tasks are reads.
TOOLS: Final[Mapping[str, SideEffects]] = {
    START: "write",
    CHECK: "read",
    UPDATE: "write",
    CANCEL: "write",
    LIST: "read",
}
#: The notification source of a task's outcome (Deep Agents' ``lc_source``): its data is the
#: ``TaskEvent``.
SOURCE: Final = "async_subagent"
#: The statuses of a task that has not ended (Deep Agents' ``AsyncTask.status``), in the order
#: a task goes through them.
UNFINISHED: Final = ("pending", "running", "waiting")


def result_of(name: str) -> Mapping[str, Any]:
    """What the tool ``name`` says of its result: a write's is the record of what was done
    (the task's id, that it was sent or stopped), no value that changes — an earlier one is
    never marked out of date with the advice to call the tool again, which would start a
    second task. A status and the list are values that change: live, as any tool's by default
    (it says nothing)."""
    return {FRESHNESS: STATIC} if TOOLS[name] == "write" else {}


#: The fields of a task's record (Deep Agents' ``AsyncTask``, as the harness keeps it) naming
#: the earlier runs of the task a follow-up (``update_async_task``) replaced (``interrupt``, or
#: one that had ended) or queued behind (``enqueue``): the record of a later run.
EARLIER: Final = ("replaced_run_ids", "superseded_run_ids")


def earlier_runs(task: Mapping[str, Any]) -> set[str]:
    """The runs of the task ``task`` (a record) says a follow-up came after."""
    return {str(run_id) for name in EARLIER for run_id in task.get(name) or ()}


def outdated(kept: Mapping[str, Any], given: Mapping[str, Any]) -> bool:
    """Whether ``given``, a record of a task, is of a run that ``kept``, another record of it,
    says a follow-up came after: read before the follow-up was known (a check in the same model
    step as the update, a turn that overlapped it), it never stands over ``kept``."""
    run_id = given.get("run_id")
    return run_id != kept.get("run_id") and str(run_id) in earlier_runs(kept)


def merged_tasks(existing: Mapping[str, Any] | None, update: Mapping[str, Any]) -> dict[str, Any]:
    """Deep Agents' merge of the task list (``_tasks_reducer``: each update's records over the
    list's), but for a record of a run a follow-up came after (:func:`outdated`): the record of
    the follow-up stays."""
    found = dict(existing or {})
    for key, task in update.items():
        before = found.get(key)
        if not (isinstance(before, Mapping) and outdated(before, task)):
            found[key] = task
    return found
