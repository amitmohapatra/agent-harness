"""The run's note as a framework's own session takes it (``bridges.note``): with memory off,
each part once a session — a paragraph whole, the conversation's list a line at a time — what
the session last took recorded when it takes it (the later of two copies standing), the note
whole to a Claude Code turn resumed after a pause, and a wait it was told of that ended said to
have, once; with memory on, the note as it always was."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from trellis.harness import chats, conversation, pipeline
from trellis.harness.bridges import note
from trellis.harness.journal import Journal, SessionNote

ASKING = "## Asking the user\nAsk only when it matters."
LISTED = f'{chats.HEADING}\nIts earlier turns, oldest first.\n1. Mon 09:00 UTC "a?"'
MORE = f'{LISTED}\n2. Mon 09:05 UTC "b?"'
WAIT = 'Approve pay? pay({"amount": 11}) (asked Mon 09:06 UTC)'


def runtime(*, memory: bool = False, awaited: list[str] | None = None) -> Any:
    return SimpleNamespace(
        run_memory=object() if memory else None,
        replay=SimpleNamespace(journal=Journal(session="s1")),
        agent=SimpleNamespace(session_notes={}),
        awaited=awaited,
        toolbox={},  # no ``schedule_task``: no hour said with the note
    )


def took(run: Any, context: str, session: str = "s1") -> note.Note:
    """``context`` given to ``session`` and taken by it."""
    given = note.given(run, context, session)
    note.taken(run, session, given)
    return given


def test_with_memory_on_the_note_goes_as_it_always_did_and_nothing_is_recorded() -> None:
    run = runtime(memory=True)
    run.replay.journal.session_note = SessionNote(session="s1", parts=[ASKING])
    given = note.given(run, f"{ASKING}\n\n{LISTED}", "s1")
    assert given == note.Note(f"{ASKING}\n\n{LISTED}")
    assert not given.keeps(ASKING) and given.with_part("x") is given
    note.taken(run, "s1", given)
    assert run.replay.journal.session_note.parts == [ASKING]  # untouched


def test_a_session_is_given_each_paragraph_once_and_the_list_a_line_at_a_time() -> None:
    run = runtime()
    first = took(run, f"{ASKING}\n\n{LISTED}")
    assert first.context == f"{ASKING}\n\n{LISTED}"  # a session that took none: all of it
    second = took(run, f"{ASKING}\n\n{MORE}")
    assert second.context == '2. Mon 09:05 UTC "b?"'
    assert second.keeps(ASKING) and not second.keeps('2. Mon 09:05 UTC "b?"')
    # the baseline is the note whole, not what was given of it; the agent's copy the same
    kept = run.replay.journal.session_note
    assert kept == SessionNote(session="s1", parts=[ASKING, *MORE.split("\n")], taken=2)
    assert run.agent.session_notes["s1"] == kept


def test_a_note_whose_every_part_the_session_holds_gives_nothing_but_is_still_taken() -> None:
    run = runtime()
    took(run, ASKING)
    again = took(run, ASKING)
    assert again.context is None and again.parts == (ASKING,)
    assert run.replay.journal.session_note.parts == [ASKING]


def test_a_part_that_left_the_note_and_came_back_is_given_again() -> None:
    # (the app's state went A, B, A: the session's latest is B, so A is news again)
    run = runtime()
    took(run, "cart: 2 items")
    assert took(run, "cart: 3 items").context == "cart: 3 items"
    assert took(run, "cart: 2 items").context == "cart: 2 items"


def test_another_session_or_a_new_one_is_given_the_whole_note() -> None:
    run = runtime()
    took(run, f"{ASKING}\n\n{LISTED}")
    assert note.given(run, ASKING, "s2").context == ASKING  # forked, re-run: not s1
    assert note.given(run, ASKING, None).context == ASKING  # a session to begin
    note.taken(run, None, note.given(run, ASKING, None))  # no session: nothing recorded
    assert run.replay.journal.session_note.session == "s1"


def test_a_wait_the_session_was_told_of_that_ended_is_said_to_have_once() -> None:
    run = runtime(awaited=[WAIT])
    told = took(run, conversation.waits_said([WAIT]) or "")
    assert told.waited == (WAIT,)
    run.awaited = []  # listed: none waits now
    ended = took(run, ASKING)
    assert ended.context == f"{ASKING}\n\n{conversation.WAIT_ENDED.format(ended=WAIT)}"
    assert took(run, ASKING).context is None  # once


def test_waits_not_listed_say_nothing_ended_and_stay_told() -> None:
    run = runtime(awaited=[WAIT])
    took(run, conversation.waits_said([WAIT]) or "")
    run.awaited = None  # the store could not say
    unsaid = took(run, ASKING)
    assert unsaid.context == ASKING and unsaid.waited == (WAIT,)
    run.awaited = []
    assert conversation.WAIT_ENDED.format(ended=WAIT) in (took(run, ASKING).context or "")


def test_a_wait_told_to_another_session_is_not_said_to_have_ended_to_this_one() -> None:
    run = runtime(awaited=[WAIT])
    took(run, conversation.waits_said([WAIT]) or "")
    run.awaited = []
    assert note.given(run, ASKING, "s2").context == ASKING


def test_a_compacted_session_is_given_the_note_whole_again_its_waits_still_told() -> None:
    run = runtime(awaited=[WAIT])
    took(run, f"{ASKING}\n\n{conversation.waits_said([WAIT])}")
    note.compacted(run, "s2")  # another session's: not this one's
    before = run.replay.journal.session_note
    assert before.holds
    note.compacted(run, "s1")
    # what it took is kept, no longer held: its numbers stay the session's
    compacted = before.model_copy(update={"taken": 2, "holds": False})
    assert run.replay.journal.session_note == compacted == run.agent.session_notes["s1"]
    assert took(run, ASKING).context == ASKING
    assert run.replay.journal.session_note.holds
    note.compacted(runtime(), "s1")  # a session that took none: nothing to clear


LATEST = f"{chats.HEADING}\nIts latest turns, oldest first."


def test_a_list_that_moves_on_gives_each_turn_once_numbered_as_the_session_holds_it() -> None:
    run = runtime()
    took(run, MORE)
    # the list holds its latest turns, numbered from its oldest: "b?" is its first now
    moved = took(run, f'{LATEST}\n1. Mon 09:05 UTC "b?"\n2. Mon 09:10 UTC "c?"')
    assert moved.context == 'Its latest turns, oldest first.\n3. Mon 09:10 UTC "c?"'
    held = [chats.HEADING, "Its latest turns, oldest first."]
    held += ['2. Mon 09:05 UTC "b?"', '3. Mon 09:10 UTC "c?"']
    assert run.replay.journal.session_note.parts == held
    # a turn said otherwise now (how it ended): said again, with the number the session has
    ended = took(run, f'{LATEST}\n1. Mon 09:05 UTC "b?" — failed\n2. Mon 09:10 UTC "c?"')
    assert ended.context == '2. Mon 09:05 UTC "b?" — failed'
    # summarized since: the note whole, its list numbered as the session holds it
    note.compacted(run, "s1")
    whole = took(run, f'{LATEST}\n1. Mon 09:10 UTC "c?"\n2. Mon 09:15 UTC "d?"')
    assert whole.context == f'{LATEST}\n3. Mon 09:10 UTC "c?"\n4. Mon 09:15 UTC "d?"'


def test_a_session_that_dropped_what_it_held_by_its_frameworks_count_is_given_it_whole() -> None:
    """Kimi's log counts what its session dropped of its user's messages (``dropped``): a
    count that is not the one the session took its last note at, or no count at all, is a
    session given the note whole."""
    run = runtime()
    note.taken(run, "s1", note.given(run, ASKING, "s1", dropped=1))
    assert run.replay.journal.session_note.dropped == 1
    assert note.given(run, ASKING, "s1", dropped=1).context is None  # held
    assert note.given(run, ASKING, "s1", dropped=2).context == ASKING  # dropped since
    assert note.given(run, ASKING, "s1", dropped=None).context == ASKING  # not known
    note.taken(run, "s1", note.given(run, ASKING, "s1", dropped=2))
    assert run.replay.journal.session_note.dropped == 2
    assert note.given(run, ASKING, "s1", dropped=2).context is None


def test_a_part_said_beside_the_note_rides_with_it() -> None:
    run = runtime()
    given = note.given(run, ASKING, "s1").with_part("outputs/ note")
    note.taken(run, "s1", given)
    assert note.given(run, ASKING, "s1").keeps("outputs/ note")


def test_a_kept_session_carries_what_it_took_of_the_note_only_while_it_is_that_sessions() -> None:
    journal = Journal(session="s1", session_note=SessionNote(session="s1", parts=[ASKING]))
    kept = pipeline._session_only(journal)
    assert (
        kept.session_note == journal.session_note and kept.session_note is not journal.session_note
    )
    journal.session = "s2"  # the session was forked or begun again since
    assert pipeline._session_only(journal).session_note is None
    resumed = Journal()
    pipeline._continue(resumed, kept)
    assert (
        resumed.session_note == kept.session_note and resumed.session_note is not kept.session_note
    )
    pipeline._continue(resumed, Journal(session="s3"))
    assert resumed.session_note is None


def test_of_two_copies_of_a_sessions_record_the_later_stands() -> None:
    # a turn paused in s1 took a note; a turn served in s1 since took another (the agent's
    # copy); the paused turn's journal holds the older one
    run = runtime()
    took(run, ASKING)
    older = run.replay.journal.session_note
    took(run, f"{ASKING}\n\n{LISTED}")
    run.replay.journal.session_note = older
    assert note.session_note(run, "s1") == run.agent.session_notes["s1"]
    assert note.given(run, f"{ASKING}\n\n{LISTED}", "s1").context is None
    # the run store's copy (another worker went on in s1 since) counts more: it stands
    later = SessionNote(session="s1", parts=[ASKING, "cart: 3 items"], taken=5)
    run.replay.journal.session_note = later
    assert note.session_note(run, "s1") == later
    assert note.session_note(run, "s2") is None and note.session_note(run, None) is None


def test_a_resumed_turn_is_given_the_note_whole_numbered_as_its_session_holds_it() -> None:
    """A Claude Code turn resumed after a pause: its session may be the one the pause saved,
    which holds none of what turns served since were given. It is given the note whole, as the
    run lists it then — its list numbered as the session holds it —, a wait it was told of that
    ended said to have, and what it takes is recorded as any turn's."""
    run = runtime(awaited=[WAIT])
    took(run, f"{ASKING}\n\n{conversation.waits_said([WAIT])}\n\n{MORE}")
    run.awaited = []  # answered: the run waits no more
    # the list moved on: its oldest turn left it, and the one the session holds as 2 is its 1
    moved = f'{chats.HEADING}\nIts earlier turns, oldest first.\n1. Mon 09:05 UTC "b?"'
    moved += '\n2. Mon 09:07 UTC "c?"'
    resumed = note.given(run, f"{ASKING}\n\n{moved}", "s1", resumed=True)
    numbered = f'{chats.HEADING}\nIts earlier turns, oldest first.\n2. Mon 09:05 UTC "b?"'
    numbered += '\n3. Mon 09:07 UTC "c?"'
    ended = conversation.WAIT_ENDED.format(ended=WAIT)
    assert resumed.context == f"{ASKING}\n\n{numbered}\n\n{ended}"
    assert resumed.held == frozenset() and resumed.waited == ()
    note.taken(run, "s1", resumed)
    kept = run.replay.journal.session_note
    assert kept.parts == [ASKING, *numbered.split("\n")] and kept.taken == 2 and kept.holds
    # the turn after it is given what is new alone: here, nothing
    assert took(run, f"{ASKING}\n\n{moved}").context is None
    memory = runtime(memory=True)
    assert note.given(memory, ASKING, "s1", resumed=True) == note.Note(ASKING)


def test_a_compaction_frame_that_names_no_session_is_the_runs_sessions() -> None:
    """Claude Code's ``compact_boundary`` names its session; one that does not is the run's
    (``Journal.session``)."""
    from claude_agent_sdk import SystemMessage

    from trellis.harness.adapters import claude

    run = runtime()
    run.events = SimpleNamespace(warning=lambda *_: None)
    took(run, ASKING)
    frame = {"type": "system", "subtype": claude.COMPACTED, "trigger": "auto"}
    claude._noticed(run, SystemMessage(subtype=claude.COMPACTED, data=frame))
    assert not run.replay.journal.session_note.holds
    assert took(run, ASKING).context == ASKING


def test_a_session_that_summarized_before_it_took_the_note_is_given_it_whole_next() -> None:
    """Claude Code compacted the session after the turn's note was built and before its hook
    took it (a live session's frame read first): what the session was given is not all it
    holds, so the next note is given whole."""
    run = runtime()
    took(run, ASKING)
    built = note.given(run, f"{ASKING}\n\nnew", "s1")
    assert built.context == "new"
    note.compacted(run, "s1")
    note.taken(run, "s1", built)
    assert not run.replay.journal.session_note.holds
    assert took(run, f"{ASKING}\n\nnew").context == f"{ASKING}\n\nnew"


def test_a_session_told_the_hour_is_told_it_again_once_it_changes_whatever_the_run_offers() -> None:
    """A turn offered ``schedule_task`` tells the session the day and the hour "to use"; a later
    turn of the same session offered none (a run its schedule fired, days on) is told the day
    it runs on: a session never holds a stale "date and hour to use"."""
    from datetime import UTC, datetime

    from trellis.harness import schedules

    run = runtime()
    run.toolbox = {"schedule_task": None}
    run.started_at = datetime(2026, 12, 14, 11, 5, tzinfo=UTC)
    run.frontend = run.scheduled = run.schedule_limits = None
    took(run, ASKING)
    run.toolbox = {}  # fired: offered no schedule tool
    run.started_at = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
    later = took(run, ASKING).context
    assert later is not None and later.startswith("It is now Thu 2026-12-17"), later
    assert later.endswith(schedules.USE_THIS)
    fresh = runtime()  # a session never told the hour is told none: its framework says the date
    assert took(fresh, ASKING).context == ASKING
