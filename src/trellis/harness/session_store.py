"""Where a conversation's framework session is kept between its turns: the one seam the
continuation (``pipeline``) reads it through and writes it through, so nothing else knows where
a session lives (ADR 0005).

A session is a journal holding it alone (:func:`session_of`): a Claude Agent SDK or ACP
session and its transcripts, or a LangGraph conversation graph's latest state with memory off.
It is written as a turn ends — the fields :meth:`SessionStore.written` returns go with the
turn's ending in the run store, in the same call — and read by the conversation's next turn on
a worker that kept none of it in its process (a restart, another replica's turn).

:class:`RunCheckpoints` is how it is kept now: each turn keeps its session as its run's
checkpoint past the run's end (``keep_checkpoint``), and the next turn reads the last ended
turn's. (Provisional: one session per conversation rather than one per turn is the change the
owner is deciding on.)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Protocol

from trellis.contracts import RunRecord, RunStatus
from trellis.harness.journal import Journal, collapsed

if TYPE_CHECKING:
    from trellis.harness.agent import Agent
    from trellis.harness.identity import Identity

log = logging.getLogger("trellis.run")

#: The most a turn's kept session may take, as JSON: what agent-runs takes as one checkpoint
#: segment (its ``MAX_PAYLOAD_DECODED_BYTES``: 64 MiB decompressed), a whole save being one.
SESSION_BYTES: Final = 64 * 1024 * 1024
#: What is said of a session too large to keep (past :data:`SESSION_BYTES`), or that the run
#: store did not take: the turn ends as it would have, and the next one starts a new session.
SESSION_UNKEPT: Final = (
    "run %s: the conversation's session (%s) is not kept for its next turn: %s; the turn ends "
    "as it would have, and the next turn starts a new session, given the conversation's turns"
)


class SessionStore(Protocol):
    """Where conversations' sessions are kept between turns."""

    async def read(self, agent: Agent, identity: Identity, asked: datetime) -> Journal | None:
        """The session of ``identity``'s conversation that its turn (asked at ``asked``)
        continues; ``None``: none is kept (the turn starts a new one). A read that fails is a
        warning, and ``None``."""
        ...

    async def written(
        self, agent: Agent, identity: Identity, worker_id: str | None, session: Journal
    ) -> dict[str, Any] | None:
        """``session``, ending ``identity``'s turn, written: the fields its ending sends the
        run store with it. ``None``: it cannot be kept (said in the log); the turn ends as it
        would have."""
        ...


class RunCheckpoints:
    """Each turn's session kept as its run's checkpoint past the run's end
    (``keep_checkpoint``); a turn reads the session of the conversation's last turn that
    ended before it was asked."""

    async def read(self, agent: Agent, identity: Identity, asked: datetime) -> Journal | None:
        """The session the conversation's last ended turn before this one ended in. A turn
        still waiting for a person (``PAUSED``) is passed over: the turn continues the session
        of the last one that ended, and is told what still waits (``conversation.waiting``).
        Only that turn's: an older one never saw the turns after it, so a last turn that kept
        none (one that failed for good, or ran on an older server, or whose session was too
        large to keep) gives none. The listing is newest first: its first page is read, and
        the turns on it until the last one."""
        runs, tenant = agent.harness.runs, identity.tenant
        try:
            async for summary in runs.iterate(
                thread_id=identity.thread, agent_id=identity.agent_id, tenant=tenant, max_pages=1
            ):
                if summary.run_id == identity.run_id or summary.status is RunStatus.QUEUED:
                    continue
                turn = await runs.get(summary.run_id, tenant=tenant)
                if not _before(turn, identity, asked):
                    continue
                if not turn.status.final or not turn.checkpoint:
                    return None
                kept = await Journal.read(turn.checkpoint, runs.artifacts, tenant=tenant)
                return session_of(kept, anywhere=True)
        except Exception as exc:
            log.warning("run %s: the last turn's session: %s", identity.run_id, exc)
        return None

    async def written(
        self, agent: Agent, identity: Identity, worker_id: str | None, session: Journal
    ) -> dict[str, Any] | None:
        """``session`` saved as the run's checkpoint, kept past its end — not past
        :data:`SESSION_BYTES`, nor when the run store does not take it."""
        size = len(json.dumps(session.dump(), separators=(",", ":"), default=str).encode())
        if size > SESSION_BYTES:
            why = f"{size} bytes, past the {SESSION_BYTES} a run's checkpoint takes"
            log.warning(SESSION_UNKEPT, identity.run_id, identity.conversation, why)
            return None
        try:
            checkpoint = await session.checkpoint(
                agent.harness.runs.artifacts,
                identity.run_id,
                worker_id=worker_id,
                tenant=identity.tenant,
            )
        except Exception as exc:
            log.warning(SESSION_UNKEPT, identity.run_id, identity.conversation, exc)
            return None
        return {"keep_checkpoint": True, "checkpoint": checkpoint}


def _before(turn: RunRecord | None, identity: Identity, asked: datetime) -> bool:
    """Whether ``turn`` is an earlier turn of ``identity``'s conversation (its user's, asked
    before ``asked``) whose session the turn may continue: not one waiting for a person."""
    return (
        turn is not None
        and turn.parent_run_id is None
        and turn.user_id == identity.user
        and turn.created_at < asked
        and turn.status is not RunStatus.PAUSED
    )


#: Where sessions are kept.
SESSIONS: SessionStore = RunCheckpoints()


def session_of(journal: Journal, *, anywhere: bool) -> Journal | None:
    """The session ``journal`` ended in, alone, as the conversation's next turn continues
    it: a graph's state, as its latest checkpoint (``journal.collapsed``: one record, not the
    turn's history); else the framework's session and what a resume restores with it
    (:func:`session_only`) — ``anywhere``: only where any worker can resume it (its transcript
    is in the journal: Claude's, kept as the SDK's session store; an ACP agent's lives on its
    own machine). ``None``: none."""
    if journal.graph and journal.graph.get(""):
        return Journal(graph=collapsed(journal.graph))
    if journal.session and (not anywhere or journal.transcripts.get(journal.session)):
        return session_only(journal)
    return None


def session_only(journal: Journal) -> Journal:
    """``journal``'s session and the transcripts a resume restores with it (its own and its
    subagents', ``JournalSessions``), and the background runs at work in it the session was
    not told the end of (:func:`in_background`): nothing of the run's calls, which are its
    own."""
    session = journal.session
    assert session is not None
    return Journal(
        session=session,
        transcripts={
            name: list(entries)
            for name, entries in journal.transcripts.items()
            if name == session or name.startswith(f"{session}/")
        },
        in_background=in_background(journal),
    )


def in_background(journal: Journal) -> list[str]:
    """The background runs a conversation's next turn is to know of: those its earlier turns
    handed on, and this turn's."""
    return list(dict.fromkeys([*journal.in_background, *journal.handed_on]))


__all__ = [
    "SESSIONS",
    "SESSION_BYTES",
    "RunCheckpoints",
    "SessionStore",
    "in_background",
    "session_of",
    "session_only",
]
