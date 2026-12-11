"""Where an A2A task lives: the SDK's in-process store, with the run store behind it.

The task id *is* the run id, so a paused or finished task this process does not hold (a
restart, another replica, a caller returning tomorrow) is rebuilt from the run record — its
state, input, result and open question — when the caller is the run's own user. No run
transitions are written here: the pipeline records the run.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Final

from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore, TaskStore
from a2a.types import (
    ListTasksRequest,
    ListTasksResponse,
    Message,
    Role,
    Task,
    TaskState,
    TaskStatus,
)

from trellis.contracts import RunRecord, RunStatus
from trellis.harness.a2a.identity import UserResolver
from trellis.harness.a2a.translate import RESULT_ARTIFACT, asked, value_part
from trellis.harness.identity import IdentityRefused, run_user
from trellis.harness.runs import RunStore

#: The owner a refused call is scoped to: no real caller can be it.
REFUSED_OWNER: Final = "\x00refused"
#: How long a new task's run waits for the SDK to save the task it announced.
OPEN_SECONDS: Final = 5.0

TASK_STATES: Final[dict[RunStatus, TaskState]] = {
    RunStatus.QUEUED: TaskState.TASK_STATE_SUBMITTED,
    RunStatus.RUNNING: TaskState.TASK_STATE_WORKING,
    RunStatus.PAUSED: TaskState.TASK_STATE_INPUT_REQUIRED,
    RunStatus.SUCCESS: TaskState.TASK_STATE_COMPLETED,
    RunStatus.PARTIAL: TaskState.TASK_STATE_COMPLETED,
    RunStatus.ERROR: TaskState.TASK_STATE_FAILED,
    RunStatus.TIMEOUT: TaskState.TASK_STATE_FAILED,
    RunStatus.CANCELLED: TaskState.TASK_STATE_CANCELED,
    RunStatus.REJECTED: TaskState.TASK_STATE_REJECTED,
}


def owner(user_of: UserResolver) -> UserResolver:
    """The SDK owner scope: the caller's user, so one caller never reads another's tasks."""

    def resolve(context: ServerCallContext) -> str:
        try:
            return user_of(context)
        except IdentityRefused:
            return REFUSED_OWNER

    return resolve


class RunTaskStore(TaskStore):
    def __init__(
        self,
        runs: RunStore,
        *,
        agent_id: str,
        user_of: UserResolver,
        tenant: Callable[[], Awaitable[str]],
    ) -> None:
        self._runs = runs
        self._agent_id = agent_id
        #: the tenant the runs are read in (the harness's: ``Harness.tenant``)
        self._tenant = tenant
        self._owner = owner(user_of)
        self._store = InMemoryTaskStore(owner_resolver=self._owner)
        #: tasks this process is creating (their run is being opened, not rebuilt), each set
        #: once it is saved
        self._opening: dict[str, asyncio.Event] = {}

    def opening(self, task_id: str) -> None:
        """This process is starting ``task_id``: until its first save, a lookup finds nothing
        (the run exists already, but the task is the new one the executor announces)."""
        self._opening[task_id] = asyncio.Event()

    async def opened(self, task_id: str) -> None:
        """Wait until ``task_id``, announced, is saved (the SDK saves what the executor
        announces; at most :data:`OPEN_SECONDS`): its run starts then, so a caller that knows
        its id (``tasks/cancel``) finds it."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(OPEN_SECONDS):
                await self._opening[task_id].wait()
        del self._opening[task_id]

    async def save(self, task: Task, context: ServerCallContext) -> None:
        await self._store.save(task, context)
        saved = self._opening.get(task.id)
        if saved is not None:
            saved.set()

    async def get(self, task_id: str, context: ServerCallContext) -> Task | None:
        found = await self._store.get(task_id, context)
        if found is not None or task_id in self._opening:
            return found
        record = await self._runs.get(task_id, tenant=await self._tenant())
        if (
            record is None
            or record.agent_id != self._agent_id
            or run_user(record) != self._owner(context)  # a schedule's fire: its owner's
            or not (record.final or record.status is RunStatus.PAUSED)
        ):
            # a live run is this process's own task (or another replica's): nothing to rebuild
            return None
        rebuilt = task_from_run(record)
        await self._store.save(rebuilt, context)
        return rebuilt

    async def list(self, params: ListTasksRequest, context: ServerCallContext) -> ListTasksResponse:
        return await self._store.list(params, context)

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        await self._store.delete(task_id, context)


def task_from_run(record: RunRecord) -> Task:
    """The A2A view of a run record."""
    context_id = record.thread_id or record.run_id
    task = Task(
        id=record.run_id,
        context_id=context_id,
        status=TaskStatus(state=TASK_STATES.get(record.status, TaskState.TASK_STATE_UNSPECIFIED)),
    )
    if record.input is not None:
        task.history.append(
            Message(
                message_id=f"{record.run_id}-input",
                context_id=context_id,
                task_id=record.run_id,
                role=Role.ROLE_USER,
                parts=[value_part(record.input)],
            )
        )
    if record.awaiting is not None:
        task.status.message.CopyFrom(
            Message(
                message_id=record.awaiting.interrupt_id,
                context_id=context_id,
                task_id=record.run_id,
                role=Role.ROLE_AGENT,
                parts=[
                    value_part(record.awaiting.question),
                    value_part(asked(record.awaiting.awaiting())),
                ],
            )
        )
    elif record.error is not None:
        task.status.message.CopyFrom(
            Message(
                message_id=f"{record.run_id}-error",
                context_id=context_id,
                task_id=record.run_id,
                role=Role.ROLE_AGENT,
                parts=[value_part(record.error.message)],
            )
        )
    if record.output is not None:
        artifact = task.artifacts.add()
        artifact.artifact_id = f"{record.run_id}-{RESULT_ARTIFACT}"
        artifact.name = RESULT_ARTIFACT
        artifact.parts.append(value_part(record.output))
    return task
