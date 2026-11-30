"""A user's runs in other chats, made in a run store as the harness keeps them: one at work, one
paused on an approval, one done (``list_runs``'s tests: ``tests/integration/test_list_runs.py``
and the matrix's F96)."""

from __future__ import annotations

from typing import Any, Final

from trellis.contracts import (
    Interrupt,
    InterruptReason,
    RunRecord,
    RunStart,
    RunStatus,
    ToolCall,
)

#: What each of the three runs was asked, the chat it was asked in, and how it stands.
WORKING: Final = ("Rebuild the quarterly stock report", "chat-report")
WAITING: Final = ("Refund order 1001 to Ada", "chat-refund")
DONE: Final = ("Summarise last week's tickets", "chat-tickets")
#: The approval the waiting run asks, and the done run's answer.
APPROVAL: Final = "Refund 40 EUR on order 1001?"
ANSWERED: Final = "Twelve tickets last week, nine closed."


async def started(
    runs: Any, *, tenant: str, agent_id: str, user: str, asked: str, thread: str, **more: Any
) -> RunRecord:
    """A run of ``agent_id`` for ``user`` in ``thread``, at work (kept in its caller's process)."""
    return await runs.start(
        RunStart(
            tenant_id=tenant,
            agent_id=agent_id,
            user_id=user,
            thread_id=thread,
            input=asked,
            **more,
        )
    )


async def three(runs: Any, *, tenant: str, agent_id: str, user: str) -> dict[str, RunRecord]:
    """The user's three runs in three chats: ``working``, ``waiting`` (an approval of
    ``refund``) and ``done`` — by how each stands, as the store has them."""
    scope = {"tenant": tenant, "agent_id": agent_id, "user": user}
    working = await started(runs, asked=WORKING[0], thread=WORKING[1], **scope)
    waiting = await started(runs, asked=WAITING[0], thread=WAITING[1], **scope)
    await runs.pause(
        Interrupt(
            tenant_id=tenant,
            run_id=waiting.run_id,
            reason=InterruptReason.APPROVAL,
            question=APPROVAL,
            tool_call=ToolCall(tool="refund", args={"order": "1001", "amount": 40}),
        )
    )
    done = await started(runs, asked=DONE[0], thread=DONE[1], **scope)
    await runs.finish(done.run_id, RunStatus.SUCCESS, output=ANSWERED, tenant=tenant)
    return {
        "working": working,
        "waiting": await runs.get(waiting.run_id, tenant=tenant),
        "done": await runs.get(done.run_id, tenant=tenant),
    }
