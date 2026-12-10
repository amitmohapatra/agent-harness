"""With memory off, a framework's own session — Claude Code's, Kimi's — keeps each turn's note in
its transcript (``bridges.note``): each part of it is given once a session — across a turn
paused on a write, a new message while it waits, the answer that resumes it (Claude Code's
given the note whole: its session may be the one the pause saved) and the turns after — and a
wait the session was told of that ended is said to have, once."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support import paying
from tests.support.kimi import text_of
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness import chats, conversation
from trellis.harness.bounded import LRU
from trellis.harness.history import MARKED_HEADS, NOTED_WITH

#: the lines that mark a note off for Kimi (``history.NOTED_WITH``): one set a note
MARKS: Final = {line for line in NOTED_WITH.format(context="").splitlines() if line.strip()}
WAITS: Final = conversation.WAITING.split("{", 1)[0]
ENDED: Final = conversation.WAIT_ENDED.split("{", 1)[0]
#: the conversation's list starts: a part a session holds once given
HEADING: Final = f"{chats.HEADING}\n"
#: the replay of the conversation's earlier turns a resumed Claude Code turn is given first
REPLAYED: Final = conversation.rendered(())


@pytest.fixture(autouse=True)
def _paid() -> None:
    paying.PAID.clear()


def _claude_given(record: Path) -> dict[str, list[str]]:
    """Each Claude Code session's hook contexts, turn by turn (the stand-in's record)."""
    given: dict[str, list[str]] = {}
    for line in Path(f"{record}.turns").read_text().splitlines():
        turn = json.loads(line)
        given.setdefault(turn["session"], []).append(turn.get("context") or "")
    return given


@contextmanager
def _kimi_given(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, list[str]]]:
    """Each Kimi session's notes, prompt by prompt (``""``: a prompt with none) — the block
    before the user's words that marks a note off, as the harness sends it over ACP."""
    from acp.client.connection import ClientSideConnection

    given: dict[str, list[str]] = {}
    prompt = ClientSideConnection.prompt

    def kept(self: Any, *args: Any, **kwargs: Any) -> Any:
        blocks = [text_of([b.model_dump()]) for b in kwargs["prompt"]]
        notes = [b for b in blocks[:-1] if b.startswith(MARKED_HEADS)]
        given.setdefault(kwargs["session_id"], []).append(notes[0] if notes else "")
        return prompt(self, *args, **kwargs)

    monkeypatch.setattr(ClientSideConnection, "prompt", kept)
    yield given


def _lines(notes: list[str]) -> Counter[str]:
    """How often each line of ``notes`` was given (those that mark a Kimi note off aside: once
    with each)."""
    return Counter(
        line.strip() for n in notes for line in n.splitlines() if line.strip() and line not in MARKS
    )


def _once(given: dict[str, list[str]]) -> list[str]:
    """Every note line given once to its session, which every turn went on in. The session's
    notes, in order."""
    assert len(given) == 1, json.dumps(given, indent=1)
    [notes] = given.values()
    counted = _lines(notes)
    assert counted and {line: n for line, n in counted.items() if n != 1} == {}, notes
    return notes


def _unreplayed(note: str) -> str:
    """``note`` without the replay of the conversation's earlier turns it starts with."""
    return note.split("\n\n", 1)[1] if note.startswith(REPLAYED) else note


def _given_once(given: dict[str, list[str]]) -> list[str]:
    """:func:`_once`, and the waiting line once, and once that it ended."""
    notes = _once(given)
    assert sum(WAITS in n for n in notes) == 1 and sum(ENDED in n for n in notes) == 1, notes
    return notes


async def test_claude_codes_session_is_given_each_note_line_once_and_the_note_whole_at_a_resume(
    harness: Harness, tmp_path: Path
) -> None:
    """The resume (the fourth turn) is given what it always was: the conversation's earlier
    turns replayed (``Agent.keeps_turns``) and the note whole — its session may be the one the
    pause saved, which holds none of the turns served since. Each note line once up to it, and
    once from it on."""
    agent, record = await paying.payer("claude_agent_sdk", harness, tmp_path)
    await paying.paused_and_answered(agent)
    given = _claude_given(record)
    assert len(given) == 1, json.dumps(given, indent=1)
    [session] = given
    notes = given[session]
    _once({session: notes[:3]})
    _once({session: [_unreplayed(n) for n in notes[3:]]})
    assert sum(WAITS in n for n in notes) == 1 and sum(ENDED in n for n in notes) == 1, notes
    resume = notes[3]
    assert resume.startswith(f"{REPLAYED}user: hello\n") and "user: is it paid?" in resume, notes
    before = {found.turn for found in map(chats.listed, _lines(notes[:3])) if found}
    whole = {found.turn for found in map(chats.listed, _lines([resume])) if found}
    assert _unreplayed(resume).startswith(HEADING) and before < whole and ENDED in resume, notes
    assert any(turn.endswith('"is it paid?"') for turn in whole), whole


@pytest.mark.host_execution
async def test_kimis_session_is_given_each_note_line_once_across_a_pause(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _kimi_given(monkeypatch) as given:
        agent, endpoint = await paying.payer("kimi", harness, tmp_path)
        await paying.paused_and_answered(agent)
    notes = _given_once(given)
    assert notes[3] == ""  # the resume: told of the answer alone
    # as Kimi keeps them: each line once in what its model is sent last
    stored = "\n".join(text_of(m.get("content")) for m in endpoint.requests[-1]["messages"])
    lines = _lines(notes)
    assert {line: stored.count(line) for line in lines} == dict.fromkeys(lines, 1)


async def test_a_claude_session_the_cli_no_longer_holds_is_begun_again_given_the_whole_note(
    harness: Harness, tmp_path: Path
) -> None:
    import os
    import tempfile

    agent, record = await paying.payer("claude_agent_sdk", harness, tmp_path)
    await agent.run("hello", user="ada", thread=paying.THREAD)
    [session] = _claude_given(record)
    held = Path(os.environ.get("FAKE_CLAUDE_SESSIONS") or tempfile.gettempdir()) / "fake-claude"
    (held / f"{session}.json").unlink()  # the machine's CLI lost it
    events: list[Any] = []
    async for event in agent.stream("thanks", user="ada", thread=paying.THREAD):
        events.append(event)
    assert any(e.data.get("code") == "claude_session" for e in events)
    given = _claude_given(record)
    [again] = [notes for s, notes in given.items() if s != session]
    # the attempt that tried the lost session was given what it did not hold of the note
    assert HEADING not in given[session][1]
    assert again[0].startswith("## Earlier in this conversation\nuser: hello\n")
    assert HEADING in again[0]


@pytest.mark.host_execution
async def test_a_kimi_session_the_agent_no_longer_holds_is_begun_again_given_the_whole_note(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.kimi import kimi_home_of

    with _kimi_given(monkeypatch) as given:
        agent, _ = await paying.payer("kimi", harness, tmp_path)
        await agent.run("hello", user="ada", thread=paying.THREAD)
        [session] = given
        for kept in kimi_home_of("ada").rglob("state.json"):
            kept.unlink()  # the agent lost it
        events: list[Any] = []
        async for event in agent.stream("thanks", user="ada", thread=paying.THREAD):
            events.append(event)
    assert any(e.data.get("code") == "acp_session" for e in events)
    [again] = [notes for s, notes in given.items() if s != session]
    assert len(given[session]) == 1 and HEADING in again[0]


async def test_a_worker_that_kept_no_session_goes_on_from_what_the_run_store_kept(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code's session, kept in the run store past its turn (``pipeline._history_kept``),
    carries what it took of the note: a worker that kept neither goes on in it given only what
    is new. (An ACP agent's session is kept by its worker alone: another begins a new one,
    given the note whole.)"""
    agent, record = await paying.payer("claude_agent_sdk", harness, tmp_path)
    for said in ("hello", "thanks"):
        await agent.run(said, user="ada", thread=paying.THREAD)
    # as on another worker: no session of the conversation kept, nor a record of one
    agent.sessions, agent.session_notes, agent.turned = LRU(), LRU(), LRU()
    await agent.aclose()
    done = await agent.run("bye", user="ada", thread=paying.THREAD)
    assert done.status is RunStatus.SUCCESS, done.error
    notes = _once(_claude_given(record))
    assert len(notes) == 3 and notes[2]  # the new list line alone


async def test_a_claude_session_that_compacted_is_given_the_whole_note_again(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code summarized the session (its ``compact_boundary``) after the turn took its
    note: what it held of it is a summary now, so the next turn is given the note whole."""
    import dataclasses

    from tests.support.adapters import BUILDERS
    from tests.support.arm import arm

    seen: list[Any] = []
    target, tools = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [], seen=seen)
    compacted = {"frame": {"type": "system", "subtype": "compact_boundary", "trigger": "auto"}}
    turns = [[compacted, {"text": "ok"}], [{"text": "ok"}]]
    target = dataclasses.replace(target, env={**target.env, "FAKE_CLAUDE_TURNS": json.dumps(turns)})
    agent = arm(harness.wrap(target, id="compacted", without={"memory"}), tools)
    for said in ("hello", "thanks"):
        done = await agent.run(said, user="ada", thread=paying.THREAD)
        assert done.status is RunStatus.SUCCESS, done.error
    [notes] = _claude_given(seen[-1]).values()
    assert HEADING in notes[0] and HEADING in notes[1]  # given whole again


async def test_a_list_that_slides_gives_each_turn_once_numbered_as_the_session_holds_them(
    harness: Harness, tmp_path: Path
) -> None:
    """A long conversation's list holds its latest turns, numbered from its oldest: as it
    slides, a turn the session holds keeps its line, numbered as the session was given it, and
    each new turn is the next number the session has."""
    agent, record = await paying.payer("claude_agent_sdk", harness, tmp_path)
    long = " ".join(f"word{i}" for i in range(2500))  # the replay holds a few such turns
    for n in range(8):
        done = await agent.run(f"turn {n} {long}", user="ada", thread=paying.THREAD)
        assert done.status is RunStatus.SUCCESS, done.error
    notes = _once(_claude_given(record))
    listed = [line for n in notes for line in n.splitlines() if line[:1].isdigit()]
    assert [line.split(". ", 1)[0] for line in listed] == [str(n) for n in range(1, 8)], listed
    assert [line.split('"turn ', 1)[1][:1] for line in listed] == [str(n) for n in range(7)]


def _numbered(notes: list[str]) -> dict[str, set[int]]:
    """The numbers each turn of the conversation's list was given under in ``notes``."""
    numbers: dict[str, set[int]] = {}
    for line in (line for n in notes for line in n.splitlines()):
        if (found := chats.listed(line)) is not None:
            numbers.setdefault(found.turn, set()).add(found.number)
    return numbers


async def test_a_list_that_slid_and_then_compacted_keeps_each_turns_number(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code summarized the session after its list moved on: the note given whole again
    numbers each turn as the session was given it, and goes on from there."""
    import dataclasses

    from tests.support.adapters import BUILDERS
    from tests.support.arm import arm

    seen: list[Any] = []
    target, tools = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [], seen=seen)
    compacted = {"frame": {"type": "system", "subtype": "compact_boundary", "trigger": "auto"}}
    turns = [[{"text": "ok"}]] * 5 + [[compacted, {"text": "ok"}]] + [[{"text": "ok"}]] * 2
    target = dataclasses.replace(target, env={**target.env, "FAKE_CLAUDE_TURNS": json.dumps(turns)})
    agent = arm(harness.wrap(target, id="slid", without={"memory"}), tools)
    long = " ".join(f"word{i}" for i in range(2500))  # the replay holds a few such turns
    for n in range(8):
        done = await agent.run(f"turn {n} {long}", user="ada", thread=paying.THREAD)
        assert done.status is RunStatus.SUCCESS, done.error
    [notes] = _claude_given(seen[-1]).values()
    assert HEADING in notes[6]  # given whole after the compaction
    numbers = _numbered(notes)
    assert sorted(n for ns in numbers.values() for n in ns) == list(range(1, 8)), numbers
    assert all(len(ns) == 1 for ns in numbers.values()), numbers


@pytest.mark.host_execution
@pytest.mark.parametrize("words", [10, 5000], ids=["kept-whole", "elided"])
async def test_kimis_own_compaction_keeps_the_note_given_once_or_it_is_given_whole(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: int
) -> None:
    """Kimi summarizes its session's history (its ``/compact``, as when it nears its window):
    the user's messages — the note given with them among them — kept word for word up to its
    limit, past it their start and end, the middle elided (its log says which:
    ``UsageLog.dropped``). Kept whole, each line is given once still; elided, the next turn is
    given the note whole, each turn numbered as the session holds it."""
    import dataclasses

    from tests.support.adapters import BUILDERS
    from tests.support.arm import arm
    from tests.support.kimi import compacted, kimi_home_of
    from trellis.harness.adapters.acp import _kept_whole

    with _kimi_given(monkeypatch) as given:
        seen: list[Any] = []
        target, tools = await BUILDERS["kimi"](harness, [], tmp_path, [], seen=seen)
        # its window wide: only its /compact summarizes
        env = {**target.env, "KIMI_MODEL_MAX_CONTEXT_SIZE": "400000"}
        target = dataclasses.replace(target, env=env)
        agent = arm(harness.wrap(target, id="compacting", without={"memory"}), tools)
        long = " ".join(f"word{i}" for i in range(words))
        for n in range(7):
            if n == 5:
                entry = await compacted(target, kimi_home_of("ada"))
                # what Kimi logged of it, which the next turn reads: elided, or kept whole
                assert _kept_whole(entry) is (words == 10), entry
            done = await agent.run(f"turn {n} {long}", user="ada", thread=paying.THREAD)
            assert done.status is RunStatus.SUCCESS, done.error
    [notes] = given.values()
    assert notes[5] == ""  # the /compact: its own prompt, no note
    notes = notes[:5] + notes[6:]
    stored = "\n".join(text_of(m.get("content")) for m in seen[-1].requests[-1]["messages"])
    numbers = _numbered(notes)
    assert all(len(ns) == 1 for ns in numbers.values()), numbers
    if words == 10:  # kept whole: the session holds every line it was given, once
        assert HEADING not in notes[5]
        lines = _lines(notes)
        assert set(lines.values()) == {1}, notes
        assert {line: stored.count(line) for line in lines} == dict.fromkeys(lines, 1)
    else:  # elided: the note whole again, all of it in what Kimi's model is sent last
        assert HEADING in notes[5]
        lines = _lines(notes[5:])
        assert all(stored.count(line) >= 1 for line in lines), lines
