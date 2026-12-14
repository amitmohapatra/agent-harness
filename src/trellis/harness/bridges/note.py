"""The run's note as a framework's own session takes it — Claude Code's, an ACP agent's (Kimi
Code's) — with memory off: each part once.

Each keeps what a turn is given in its own transcript: Claude Code a hook's context, Kimi a
prompt's blocks, as the user's words. So a note said whole every turn is in every later
request as many times as it was said. The session is given what the last note it took did not
hold. The note is split into parts: its paragraphs, and the conversation's list
(``chats.HEADING``) line by line, each turn adding one. A part the last note held is left out,
and one that is new, or came back, is given. What the session last took
(:class:`~trellis.harness.journal.SessionNote`) is the note's parts whole, recorded when it
takes them (:func:`taken`: Claude Code's prompt hook ran, an ACP prompt was sent), never when
they are built. An attempt that fails before then loses nothing. The record follows the
session: the run's journal holds it (and the session kept for the conversation's next turn,
``pipeline._session_only``, here or in the run store), and the agent the latest copy of each
session it saw (``Agent.session_notes``) — a turn paused in a session and one served in it
since take their notes in turn; of two copies, the one that counts more notes taken is the
later. The list numbers its turns from its oldest, and holds a long conversation's latest: a
line is matched to what the session holds by its turn (``chats.listed``) and numbered as the
session was given it — a turn new to it the next number it has —, so a list that moves on
gives each turn once. A session that is not the one recorded (new, forked, re-run) is given
the whole note; so is one that dropped what it held of its user's messages since — summarized
it (Claude Code's compaction: :func:`compacted`), or did by its framework's own count (Kimi's
log: a compaction that did not keep them whole, a clear, an undo) —, its list numbered as it
holds it; and one whose framework keeps no such count the harness reads, every turn. A
Claude Code turn resumed after a pause (``resumed``) is given the note whole, as the run lists
it then, its list numbered as the session holds it: the session may be the one the pause saved,
which holds none of what turns served since were given. A wait the session was told of that no
longer waits is said to have ended (``conversation.WAIT_ENDED``), once: a wait left unsaid would
still wait there. With memory on nothing here applies: the note is memory's, new each question,
and goes as it always did. The day and the hour it is are a part of the note where the run is
offered ``schedule_task`` (``schedules.now_said``), memory on or off, and of a run whose session
was told them (a run its schedule fired in a chat's session), memory off: a session is told them
again only once the hour has changed, memory off.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from trellis.harness import chats, conversation
from trellis.harness.journal import SessionNote
from trellis.harness.schedules import SCHEDULE_TOOLS, USE_THIS, now_said, told

if TYPE_CHECKING:
    from trellis.harness.runtime import Runtime

#: How the conversation's list starts: a paragraph that is given line by line.
_LISTED: Final = f"{chats.HEADING}\n"


@dataclass(frozen=True, slots=True)
class Note:
    """What a session is given of the run's note now (``context``: ``None``, nothing), and what
    it will have taken once it takes it: the note's parts whole (``parts``), the waits it is
    told of (``waited``) and how many times it had dropped what it held (``dropped``).
    ``held``: the parts the last note it took held, that it holds still; ``basis``: how many
    notes it had taken then. ``parts`` ``None``: nothing is recorded (memory on: the note as it
    always was)."""

    context: str | None
    parts: tuple[str, ...] | None = None
    waited: tuple[str, ...] = ()
    held: frozenset[str] = frozenset()
    dropped: int = 0
    basis: int = 0

    def keeps(self, part: str) -> bool:
        """Whether the session holds ``part`` from the last note it took."""
        return part in self.held

    def with_part(self, part: str) -> Note:
        """The note with ``part`` (said beside its context, in a block of its own) among the
        parts the session takes with it."""
        return self if self.parts is None else replace(self, parts=(*self.parts, part))


def given(
    runtime: Runtime,
    context: str | None,
    session: str | None,
    *,
    resumed: bool = False,
    dropped: int | None = 0,
) -> Note:
    """What the session ``session`` (``None``: a new one) is given of the run's ``context``:
    each part the last note it took did not hold — the conversation's list numbered as the
    session holds it (:func:`_numbered`) — then each wait it was told of that no longer waits
    (:data:`conversation.WAIT_ENDED`). All of it with memory on, to a session that took no
    note, and to one that dropped what it held since: ``dropped``, how many times it had by its
    framework's own count (``None``: not known — every turn), and to a turn ``resumed`` after a
    pause. A run offered ``schedule_task``, or whose session was told the hour, is told the day
    and the hour with it (:func:`_dated`)."""
    last = session_note(runtime, session) if runtime.run_memory is None else None
    recorded = last.parts if last is not None else []
    context = _dated(runtime, context, hour_held=any(p.endswith(USE_THIS) for p in recorded))
    if runtime.run_memory is not None:
        return Note(context)
    groups = _numbered(_parts(context), recorded)
    held = _held(last, dropped, resumed=resumed)
    said = ["\n".join(p for p in group if p not in held) for group in groups]
    ended, waited = _waits(runtime, last)
    text = "\n\n".join(s for s in [*said, *ended] if s)
    parts = tuple(p for group in groups for p in group)
    basis = last.taken if last is not None else 0
    return Note(text or None, parts, waited, held, dropped or 0, basis)


def _held(last: SessionNote | None, dropped: int | None, *, resumed: bool) -> frozenset[str]:
    """What the session still holds of the last note it took (``last``): all of it, unless it
    dropped what it held since (``dropped``, its framework's count, not the note's) or the turn
    is ``resumed`` after a pause — then none, as to a session that took no note."""
    if last is None or not last.holds or dropped != last.dropped or resumed:
        return frozenset()
    return frozenset(last.parts)


def _dated(runtime: Runtime, context: str | None, *, hour_held: bool = False) -> str | None:
    """``context`` and, where the run is offered a schedule tool, what it is told of schedules
    (``schedules.told``: a paragraph of its own, given once a session) — and, where it is
    offered ``schedule_task``, the day and the hour it is after it (``schedules.now_said``):
    the frameworks say the date themselves, and the tool's definition says no time. A session
    told the hour "to use" (``hour_held``) is told it whatever the run is offered (a run its
    schedule fired, days on, offered no schedule tool), so what it holds is never stale."""
    offered = SCHEDULE_TOOLS[0] in runtime.toolbox
    hour = now_said(runtime) if offered or hour_held else None
    return "\n\n".join(p for p in (context, told(runtime), hour) if p) or context


def _waits(runtime: Runtime, last: SessionNote | None) -> tuple[list[str], tuple[str, ...]]:
    """What the session is told of the waits on a person it was told of (``last``) that no
    longer wait (:data:`conversation.WAIT_ENDED`), and the waits it is told of once it takes
    the note: those the run lists (``Runtime.awaited``) — none ended, and those it was told of
    still told, when the run lists none (the store could not say)."""
    waited = tuple(last.waited) if last is not None else ()
    waits = runtime.awaited
    if waits is None:
        return [], waited
    return [conversation.WAIT_ENDED.format(ended=w) for w in waited if w not in waits], tuple(waits)


def session_note(runtime: Runtime, session: str | None) -> SessionNote | None:
    """What the session ``session`` last took of the run's note: the later of the agent's
    copy and the run's journal's — ``None`` for a session that took none (or none at all)."""
    if not session:
        return None
    kept = runtime.replay.journal.session_note
    found = [
        record
        for record in (runtime.agent.session_notes.get(session), kept)
        if record is not None and record.session == session
    ]
    return max(found, key=lambda record: record.taken, default=None)


def taken(runtime: Runtime, session: str | None, note: Note) -> None:
    """``note`` taken by the session ``session``: what the next note is compared with — held
    by the session unless its record changed since the note was built (it summarized what it
    held between: what it was given is not all it holds, so the next note is given whole)."""
    if note.parts is None or not session:
        return
    last = session_note(runtime, session)
    count = last.taken if last is not None else 0
    _record(
        runtime,
        SessionNote(
            session=session,
            parts=list(note.parts),
            waited=list(note.waited),
            taken=count + 1,
            dropped=note.dropped,
            holds=count == note.basis,
        ),
    )


def compacted(runtime: Runtime, session: str | None) -> None:
    """The session ``session`` summarized what it held (Claude Code's compaction): the note is
    given whole again next turn, its list numbered as the session holds it; the waits it was
    told of stay told (one that ends is said to)."""
    last = session_note(runtime, session)
    if last is not None:
        _record(runtime, last.model_copy(update={"holds": False, "taken": last.taken + 1}))


def _record(runtime: Runtime, record: SessionNote) -> None:
    """``record`` the run's, and the agent's latest of its session."""
    runtime.replay.journal.session_note = record
    runtime.agent.session_notes[record.session] = record


def _numbered(groups: list[list[str]], recorded: list[str]) -> list[list[str]]:
    """``groups`` with each line of the conversation's list numbered as the session holds its
    turn (``recorded``: the parts it took last; a line of the same turn said alike), a turn new
    to it the next number it has. The list numbers from its oldest turn, which moves on in a
    long conversation: the session's numbers stay."""
    numbers = {found.turn: found.number for found in map(chats.listed, recorded) if found}
    following = max(numbers.values(), default=0) + 1
    numbered: list[list[str]] = []
    for group in groups:
        lines = group
        if group[0] == chats.HEADING:
            lines = []
            for line in group:
                found = chats.listed(line)
                if found is None:
                    lines.append(line)
                    continue
                if found.turn not in numbers:
                    numbers[found.turn], following = following, following + 1
                lines.append(chats.NUMBERED.format(n=numbers[found.turn], said=found.said))
        numbered.append(lines)
    return numbered


def _parts(context: str | None) -> list[list[str]]:
    """``context``'s parts, by paragraph: a paragraph is one part, the conversation's list a
    part a line."""
    return [
        paragraph.split("\n") if paragraph.startswith(_LISTED) else [paragraph]
        for paragraph in (context or "").split("\n\n")
        if paragraph
    ]
