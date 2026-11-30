"""The OpenAI Agents SDK's conversation (``Session``), read from the memory service's thread.

An agent run without a session of its own (``framework_options={"session": ...}``, or a
conversation OpenAI's servers keep) is given a :class:`MemorySession` while memory is on for
the run: the SDK reads the conversation's earlier turns from it, as from its own sessions —
and they are the messages of the run's thread in the memory service, which every agent of the
user's learns from. Memory owns the history (``history.MEMORY_THREAD``) and the session is
how the SDK reads it, so the memory service leaves the recent conversation out of the pushed
context, and each run's turns are written before it returns: the next run reads them — or,
a write past its wait (queued), from the turns this process keeps until memory has them
(``Agent.still_unwritten``), each message said once whichever of the two holds it.

The memory service is the source of truth: every turn is recorded there by the harness (the
run's transcript), so what the SDK adds to the session is not written a second time, and the
turns of the run itself (an earlier attempt's, before a pause) are not read back — the SDK
holds them. The thread only grows: removing an item through the session is refused
(:class:`ThreadReadOnly`). A read returns at most :data:`HISTORY_LIMIT` messages, the newest.
The calls are the run's, made in its memory scope. A read the service cannot answer for want of
it (down, its circuit open: ``DependencyUnavailableError``) does not fail the run: it is a
warning, and the earlier turns are the run store's, as for a run with memory unreachable; any
other failure is the SDK's (the run fails).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import ErrorCategory, HarnessError
from trellis.harness import conversation, snapshots
from trellis.harness.history import MESSAGE_ID, Said, Speaker, answered, recorded, said_of
from trellis.memory.errors import DependencyUnavailableError, NotFoundError

if TYPE_CHECKING:
    from trellis.harness.runtime import Runtime

#: The newest messages a read of the thread returns (the service's largest page).
HISTORY_LIMIT: Final = 500
#: The thread's roles the SDK reads: the chat, and the results of the tool calls made in it.
ROLES: Final = frozenset({"USER", "ASSISTANT", "TOOL"})


class ThreadReadOnly(HarnessError):
    """An item was to be removed from a conversation the memory service keeps: its thread is
    the record of what was said, and only grows."""

    code = "THREAD_READ_ONLY"
    category = ErrorCategory.MEMORY


class MemorySession:
    """The SDK's ``Session`` for one attempt of one run."""

    session_settings = None

    def __init__(self, runtime: Runtime) -> None:
        assert runtime.run_memory is not None
        self.runtime = runtime
        self.session_id = runtime.conversation

    async def get_items(self, limit: int | None = None) -> list[Any]:
        """The thread's earlier turns, oldest first (``limit``: the newest that many), as the
        SDK's input items (:func:`thread`): the messages with the tool calls made in them and
        their results, a call and its result never parted (``history.answered``)."""
        try:
            said = await thread(self.runtime)
        except DependencyUnavailableError as exc:
            said = await _from_run_store(self.runtime, exc)
        # an earlier value of a live tool is out of date, as the memory window's replay says,
        # and its tool stays offered: the model fetches it again
        said, stale = snapshots.out_of_date(
            said, lambda name: snapshots.declared_max_age(self.runtime, name)
        )
        if stale and self.runtime.offered is not None:
            self.runtime.offered |= set(stale)
        items = [item for s in answered(said) for item in input_items(s)]
        return items if limit is None else items[-limit:] if limit > 0 else []

    async def add_items(self, items: list[Any]) -> None:
        """Nothing: the harness records the run's turns in the thread itself."""

    async def pop_item(self) -> Any | None:
        raise ThreadReadOnly("the conversation is the memory service's thread: it only grows")

    async def clear_session(self) -> None:
        raise ThreadReadOnly("the conversation is the memory service's thread: it only grows")


async def thread(runtime: Runtime) -> list[Said]:
    """The earlier turns of ``runtime``'s conversation as the memory service's thread holds
    them, oldest first — the chat and the results of the tool calls made in it, the run's own
    left out —, then the turns this process said that are still on their way there
    (``Agent.still_unwritten``: a quick follow-up starts before the turn before it is written),
    as :class:`MemorySession` replays them and ``Agent.earlier_stale`` reads which tools'
    results are out of date: read once for the attempt (``Runtime.thread_read``). A thread the
    service does not have yet (``404``: nothing was said in it) has none; one it cannot read
    (``DependencyUnavailableError``) is the caller's to say."""
    if runtime.thread_read is None:
        # taken before memory is asked: a turn landing meanwhile is in one of the two
        on_its_way = runtime.agent.still_unwritten(runtime)
        runtime.thread_read = await _read(runtime, on_its_way)
    if isinstance(runtime.thread_read, DependencyUnavailableError):
        raise runtime.thread_read
    return list(runtime.thread_read)


async def _read(
    runtime: Runtime, on_its_way: Mapping[str, Sequence[Said]]
) -> list[Said] | DependencyUnavailableError:
    """Memory's thread, then each message of the turns ``on_its_way`` it does not hold yet —
    by the message's harness id (the service stores a message once, under it), else by its
    run — so a turn is said once however far its write got: in memory, on its way, or part in
    each (a long transcript is written in parts, ``RunMemory.record_messages``)."""
    assert runtime.run_memory is not None
    try:
        messages = await runtime.run_memory.ctx.history(limit=HISTORY_LIMIT, include_internal=True)
    except NotFoundError:
        messages = []
    except DependencyUnavailableError as exc:
        return exc
    stored = [
        {"role": m.role, "content": m.content, "kind": m.kind, **(m.model_extra or {})}
        for m in messages
    ]
    stored += _not_held(stored, on_its_way)
    return [
        said_of(m)
        for m in stored
        if m["role"] in ROLES
        and (m["kind"] == "VISIBLE" or m.get("tool_call_id"))
        and m.get("agent_run_id") != runtime.run_id
    ]


def _not_held(
    stored: Sequence[Mapping[str, Any]], on_its_way: Mapping[str, Sequence[Said]]
) -> list[dict[str, Any]]:
    """The messages of the turns ``on_its_way`` that memory's ``stored`` thread does not hold
    yet, as stored messages of their run — by the message's harness id (the service stores a
    message once, under it), else by its run."""
    held = {(m.get("custom_metadata") or {}).get(MESSAGE_ID) for m in stored} - {None}
    runs = {m.get("agent_run_id") for m in stored}
    return [
        {"kind": "VISIBLE", **recorded(s), "agent_run_id": run_id}
        for run_id, said in on_its_way.items()
        for s in said
        if not ((s.id in held) if s.id is not None else (run_id in runs))
    ]


async def _from_run_store(runtime: Runtime, down: DependencyUnavailableError) -> list[Said]:
    """The memory service unreachable: the run goes on as any run does without memory —
    the conversation's earlier turns as the run store keeps them (``conversation.earlier``),
    and a warning that memory's thread could not be read (none at all when neither can)."""
    runtime.events.warning("earlier_turns", f"the conversation's earlier turns: {down}")
    try:
        return await conversation.earlier(runtime)
    except Exception as exc:
        runtime.events.warning("earlier_turns", f"the conversation's earlier turns: {exc}")
        return []


def input_items(said: Said) -> list[dict[str, Any]]:
    """``said`` as the SDK's input items: a message, then one ``function_call`` per call it
    made; a tool's result as its ``function_call_output``."""
    if said.role is Speaker.TOOL:
        return [
            {"type": "function_call_output", "call_id": said.tool_call_id, "output": said.content}
        ]
    items: list[dict[str, Any]] = (
        [{"role": said.role.value, "content": said.content}]
        if said.content or not said.tool_calls
        else []
    )
    items += [
        {
            "type": "function_call",
            "call_id": c.id,
            "name": c.name,
            "arguments": json.dumps(dict(c.arguments), default=str),
        }
        for c in said.tool_calls
    ]
    return items


__all__ = [
    "HISTORY_LIMIT",
    "MemorySession",
    "ThreadReadOnly",
    "input_items",
    "thread",
]
