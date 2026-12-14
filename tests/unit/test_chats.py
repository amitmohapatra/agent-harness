"""``chats`` at its edges: a store or memory that cannot say, a turn nothing recorded the steps
of, a long conversation, a notification's turn, an event log read in part, a person's decisions
read a page at a time, a list past its budget."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.memory import FakeMemoryService
from tests.support.runlog import LoggedRuns
from trellis import Harness, Runtime, Settings
from trellis.contracts import InterruptDecision, RunEvent, RunEventType, RunStatus, ToolStatus
from trellis.harness import chats, conversation, snapshots
from trellis.harness.bounded import LRU
from trellis.harness.history import Said, Speaker
from trellis.harness.runs import LocalRuns
from trellis.harness.tools.bridge import CUT
from trellis.runs import RunEventEntry

#: What the run's end says of a call it cut short (its result: no output of its own).
CUT_SHORT = CUT["cancelled"].format(tool="audit")


def _reader(seen: list[str | None]) -> Any:
    async def answer(input: Any, agent: Runtime) -> str:
        seen.append(agent.context)
        return "ok"

    return answer


@pytest.mark.parametrize(
    ("without", "said"), [(set(), chats.UNREADABLE_LISTED), ({"runs"}, chats.UNREADABLE)]
)
async def test_memory_off_tells_the_other_conversations_cannot_be_read_but_by_list_runs(
    without: set[str], said: str
) -> None:
    """Offered ``list_runs`` (the user's runs in any chat), the run is told the other chats are
    read only through it — not that they cannot be read, which the tool contradicts; without
    it (the ``runs`` feature off), that they cannot be read."""
    seen: list[str | None] = []
    async with Harness(config=Settings()) as h:
        agent = h.wrap(_reader(seen), id="off", without=without)
        await agent.run("Which carrier?", user="ada", thread="a")
        await agent.run("what was my previous question?", user="ada", thread="b")
    assert seen[1] == "\n".join((chats.HEADING, chats.FIRST, said))


def test_the_tool_said_to_read_other_chats_is_list_runs() -> None:
    from trellis.harness.own_runs import LIST_RUNS

    assert chats.RUNS_TOOL == LIST_RUNS and LIST_RUNS in chats.UNREADABLE_LISTED


async def test_memory_that_cannot_be_searched_says_earlier_chats_cannot_be_read() -> None:
    service = FakeMemoryService(failures={"call_agent_tool": 422})
    seen: list[str | None] = []
    async with Harness(config=Settings(), memory=service.client()) as h:
        agent = h.wrap(_reader(seen), id="unsearched")
        await agent.run("hello", user="ada", thread="a")
    said = chats.UNREADABLE_LISTED  # (``list_runs`` is offered)
    assert seen[-1] is not None and seen[-1].endswith(f"{chats.FIRST}\n{said}")


async def test_a_message_memory_cannot_read_now_is_said_with_its_day() -> None:
    service = FakeMemoryService(failures={"message": 404})
    seen: list[str | None] = []
    async with Harness(config=Settings(), memory=service.client()) as h:
        agent = h.wrap(_reader(seen), id="unread")
        await agent.run("Which carrier?", user="ada", thread="a")
        await h.writes.drain()
        await agent.run("what was my previous question?", user="ada", thread="b")
        # a later message here, memory on: memory's context says the conversation
        await agent.run("and before?", user="ada", thread="b")
    previous = chats.PREVIOUS.format(at="2026-10-01", said='"Which carrier?"')
    assert seen[1] is not None and seen[1].endswith(previous)
    assert seen[2] is not None and chats.HEADING not in seen[2]


async def test_memory_on_a_later_message_in_another_process_is_told_nothing_more() -> None:
    service, runs = FakeMemoryService(), LocalRuns()
    seen: list[str | None] = []
    async with Harness(config=Settings(), memory=service.client(), runs=runs) as h:
        await h.wrap(_reader(seen), id="two").run("one", user="ada", thread="a")
    async with Harness(config=Settings(), memory=service.client(), runs=runs) as h:
        await h.wrap(_reader(seen), id="two").run("two", user="ada", thread="a")
    assert seen[1] is not None and chats.HEADING not in seen[1]


async def test_a_long_conversation_says_its_latest_turns_and_what_was_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The turns said are those the replay holds (``conversation.ended``): with older ones past
    the conversation's budget, its latest — as many as fit it, not a count."""
    runs = LocalRuns()
    seen: list[str | None] = []
    async with Harness(config=Settings(), runs=runs) as h:
        agent = h.wrap(_reader(seen), id="long")
        for n in range(12):
            await agent.run(f"question {n} " + "x" * chats.QUOTE_CHARS, user="ada", thread="a")
        await agent.run("and before?", user="ada", thread="a")
    assert seen[-1] is not None and chats.TURNS.format(which="earlier") in seen[-1]  # all fit
    turn = [
        Said(Speaker.USER, "question 10 " + "x" * chats.QUOTE_CHARS),
        Said(Speaker.ASSISTANT, "ok"),
    ]
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 7 * conversation._tokens(turn))
    async with Harness(config=Settings(), runs=runs) as h:  # another process, no event log
        await h.wrap(_reader(seen), id="long").run("and now?", user="ada", thread="a")
    said = seen[-1]
    assert said is not None
    assert chats.TURNS.format(which="latest") in said
    assert said.count(chats.UNRECORDED) == 7  # "and before?" and the newest six questions
    assert "question 6 " in said and "question 5 " not in said
    assert "…" in said  # a long question is said in part


@pytest.mark.parametrize(
    ("without", "said"),
    [
        (set(), chats.NOT_SHOWN_LISTED.format(read=chats.QUESTION_READ)),
        ({"runs"}, chats.NOT_SHOWN),
    ],
)
async def test_a_list_that_leaves_earlier_turns_out_says_they_are_not_shown(
    monkeypatch: pytest.MonkeyPatch, without: set[str], said: str
) -> None:
    """Older turns past the replay are said to be left out, plainly — not only "its latest
    turns" —, and how they are read where the run can ("what was my first question?"):
    ``list_runs`` of this chat, oldest first, and a run's question whole at its address; with no
    ``list_runs``, that they cannot be seen. A list that holds every turn says nothing of it."""
    runs = LocalRuns()
    seen: list[str | None] = []
    async with Harness(config=Settings(), runs=runs) as h:
        agent = h.wrap(_reader(seen), id="left", without=without)
        for n in range(12):
            await agent.run(f"question {n} " + "x" * chats.QUOTE_CHARS, user="ada", thread="a")
        await agent.run("and before?", user="ada", thread="a")
    assert seen[-1] is not None and said not in seen[-1]  # all fit
    turn = [
        Said(Speaker.USER, "question 10 " + "x" * chats.QUOTE_CHARS),
        Said(Speaker.ASSISTANT, "ok"),
    ]
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 7 * conversation._tokens(turn))
    async with Harness(config=Settings(), runs=runs) as h:
        await h.wrap(_reader(seen), id="left", without=without).run(
            "and now?", user="ada", thread="a"
        )
    found = seen[-1]
    assert found is not None and chats.TURNS.format(which="latest") in found
    assert said in found, found


def _runtime(**given: Any) -> Any:
    agent = SimpleNamespace(results=SimpleNamespace(steps=LRU()), harness=given.pop("harness"))
    return SimpleNamespace(agent=agent, tenant="t", conversation="conv_b", **given)


async def test_memory_that_answers_no_list_has_no_earlier_message() -> None:
    async def nothing(name: str, args: Any) -> Any:
        return {"unexpected": True}

    runtime = _runtime(harness=None, run_memory=SimpleNamespace(call_agent_tool=nothing), task="hi")
    assert await chats.previous(runtime) is None


def _entry(n: int, kind: RunEventType, call: str, **data: Any) -> RunEventEntry:
    event = RunEvent(type=kind, tenant_id="t", run_id="r", sequence=n, tool_call_id=call, data=data)
    return RunEventEntry(position=n + 1, event=event)


class _Log(LoggedRuns):
    def __init__(self, entries: list[RunEventEntry] | None, decided: Sequence[Any] = ()) -> None:
        super().__init__()
        self.entries = entries
        self.decided = list(decided)

    async def resolutions(  # type: ignore[override]
        self, run_id: str, *, cursor: str | None = None, limit: int = 50, tenant: str | None = None
    ) -> Any:
        """Each answered interrupt a page of its own: the pages are read to the last."""
        at = int(cursor or 0)
        more = str(at + 1) if at + 1 < len(self.decided) else None
        return SimpleNamespace(items=self.decided[at : at + 1], next_cursor=more)

    async def stream_events(  # type: ignore[override]
        self, run_id: str, *, after: int = 0, tenant: str | None = None
    ) -> AsyncIterator[RunEventEntry]:
        if self.entries is None:
            raise ConnectionError("the log is not there now")
        for entry in self.entries:
            yield entry


def _decision(tool: str | None, decision: InterruptDecision, **args: Any) -> Any:
    """An answered interrupt as the run store keeps it (``resolutions``)."""
    call = None if tool is None else SimpleNamespace(tool=tool, args=args)
    return SimpleNamespace(
        interrupt=SimpleNamespace(tool_call=call),
        resolution=SimpleNamespace(decision=decision, payload=None),
    )


async def test_an_event_log_read_in_part_says_what_it_holds_and_one_unread_nothing() -> None:
    """A call with no result is said not completed, and so is one the run's end cut short (its
    result the harness's note of it); a person's decisions are read a page at a time, an
    answered question that approves no call left out."""
    entries = [
        _entry(0, RunEventType.TOOL_CALL_ARGS, "c0", args={"x": 1}),  # a call it never started
        _entry(1, RunEventType.TOOL_CALL_START, "c1", tool="stock"),
        _entry(2, RunEventType.TOOL_CALL_START, "c2", tool="price"),
        _entry(3, RunEventType.TOOL_CALL_ARGS, "c2"),
        _entry(4, RunEventType.TOOL_CALL_RESULT, "c2", status="error"),
        _entry(5, RunEventType.TOOL_CALL_RESULT, "c9", status="ok"),
        _entry(6, RunEventType.TOOL_CALL_START, "c3", tool="pay"),
        _entry(7, RunEventType.TOOL_CALL_RESULT, "c3", status="rejected"),
        _entry(8, RunEventType.TOOL_CALL_START, "c4", tool="audit"),
        _entry(9, RunEventType.TOOL_CALL_RESULT, "c4", status="cancelled", output=CUT_SHORT),
        _entry(10, RunEventType.TOOL_CALL_START, "c5", tool="slow"),
        _entry(11, RunEventType.TOOL_CALL_RESULT, "c5", status="timeout", output="slow: 30 s"),
    ]
    decided = [
        _decision(None, InterruptDecision.ANSWER),  # a question it asked: no call
        _decision("price", InterruptDecision.APPROVE),
        _decision("pay", InterruptDecision.REJECT),
    ]
    runtime = _runtime(harness=SimpleNamespace(runs=_Log(entries, decided)))
    assert await chats.steps_of(runtime, "r") == (
        f"stock() {chats.NOT_COMPLETED}",
        f"price() error ({chats.APPROVED})",
        f"pay() rejected ({chats.REJECTED})",
        f"audit() {chats.NOT_COMPLETED}",
        'slow() timeout, returned "slow: 30 s"',  # the tool's own time limit: its error
    )
    unread = _runtime(harness=SimpleNamespace(runs=_Log(None)))
    assert await chats.steps_of(unread, "r") is None


async def test_the_decisions_of_a_run_nobody_answered_are_not_asked_for() -> None:
    """A run no person answered (its record's ``last_resolution`` none: ``Turn.answered``) has
    no decisions: its steps are read from its event log alone, no ``resolutions`` request."""
    entries = [
        _entry(0, RunEventType.TOOL_CALL_START, "c1", tool="stock"),
        _entry(1, RunEventType.TOOL_CALL_RESULT, "c1", status="ok"),
    ]
    log = _Log(entries)

    async def refused(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("resolutions read for a run nobody answered")

    log.resolutions = refused  # type: ignore[method-assign]
    runtime = _runtime(harness=SimpleNamespace(runs=log))
    assert await chats.steps_of(runtime, "r", answered=False) == ("stock() ok",)


@pytest.mark.parametrize("given", [[{"role": "user", "content": "hi"}], "hi"])
def test_a_turns_question_is_its_text(given: Any) -> None:
    assert chats._question(given) == "hi"


class _Unreadable(LocalRuns):
    """A run store that cannot list a conversation's runs now (agent-runs unreachable)."""

    def iterate(self, **given: Any) -> AsyncIterator[Any]:  # type: ignore[override]
        if given.get("thread_id") is not None and given.get("status") is not None:
            raise ConnectionError("the run store is not there now")
        return super().iterate(**given)


async def test_a_run_store_that_cannot_list_the_conversation_tells_nothing() -> None:
    seen: list[str | None] = []
    async with Harness(config=Settings(), runs=_Unreadable()) as h:
        result = await h.wrap(_reader(seen), id="unreadable").run("hi", user="ada", thread="a")
    assert result.status is RunStatus.SUCCESS and seen == [None]


async def test_memorys_marks_say_which_message_is_another_conversations_and_when() -> None:
    """Where memory marks each item as this conversation's or not (``here``) and gives its time
    (``said_at``), those decide: this conversation's own is passed over whatever thread it
    names, and the message is not read again for its time."""
    read: list[str] = []

    async def search(name: str, args: Any) -> Any:
        return [
            {"id": "m1", "text": "USER: said here", "thread_id": "elsewhere", "here": True},
            {
                "id": "m2",
                "text": "USER: said before",
                "thread_id": "conv_b",
                "here": False,
                "said_at": "2026-11-27T18:02:05+00:00",
            },
        ]

    async def past_result(message_id: str) -> Any:
        read.append(message_id)
        raise AssertionError("not read: the search gave its time")

    memory = SimpleNamespace(call_agent_tool=search, past_result=past_result)
    runtime = _runtime(harness=None, run_memory=memory, task="hi")
    found = await chats.previous(runtime)
    assert found is not None and found.said == "said before" and read == []
    assert found.at is not None and found.at.isoformat() == "2026-11-27T18:02:05+00:00"


@pytest.mark.parametrize(
    ("steps", "shown", "done"),
    [
        (tuple(f"s{n}() ok" for n in range(30)), None, "; ".join(f"s{n}() ok" for n in range(30))),
        (
            tuple(f"s{n}() ok" for n in range(30)),
            12,
            "; ".join(f"s{n}() ok" for n in range(12)) + "; 18 steps left out here for space",
        ),
        (tuple(f"s{n}() ok" for n in range(30)), 0, "30 steps left out here for space"),
        ((), None, "no tool calls"),
        (None, None, "steps not recorded here"),
    ],
)
def test_a_turn_says_all_its_steps_or_its_first_ones_and_how_many_are_left_out(
    steps: tuple[str, ...] | None, shown: int | None, done: str
) -> None:
    """A turn's steps are all said — never cut by a count — unless the list shortened it for
    space (``shown``: :func:`chats._within`), then its first ones and how many it left out —
    whatever source they were read from (joined in ``said``)."""
    turn = chats.EarlierTurn("q", datetime(2026, 11, 29, 9, 0, tzinfo=UTC), steps, shown=shown)
    said = chats.said(chats.Facts(first=False, turns=(turn,)), "UTC")
    assert said.splitlines()[-1].endswith(f'"q": {done}'), said


AT = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)


def test_a_turn_the_history_holds_says_no_step_but_those_a_person_decided() -> None:
    """A turn the run's history holds whole (its framework's session or checkpointer, or the
    replay with its results) has its steps there: the list says when it was asked and only the
    steps a person decided — no step said twice, and never "no tool calls" for a turn whose
    calls the framework made itself (Claude's and Kimi's own tools)."""
    plain = chats.EarlierTurn("q1", AT, chats.Steps(()), held=True)
    decided = chats.EarlierTurn(
        "q2", AT, chats.Steps(("pay(amount=5) ok (a person approved it)",)), decided=True, held=True
    )
    said = chats.said(chats.Facts(first=False, turns=(plain, decided)), "UTC")
    lines = said.splitlines()
    assert lines[:3] == [chats.HEADING, chats.TIMES.format(which="earlier"), chats.DECISIONS]
    assert lines[3] == f'1. {snapshots.said_at(AT, "UTC")} "q1"'
    assert lines[4].endswith('"q2": pay(amount=5) ok (a person approved it)')
    assert chats.NO_CALLS not in said and chats.TURNS.split(":", 1)[0] not in said


def test_a_list_of_turns_held_and_not_says_which_say_their_steps() -> None:
    """Turns the history holds and turns it does not (a replay without their results): the
    list's first line says what each step tells, and that a held turn says only the decided."""
    held = chats.EarlierTurn("q1", AT, chats.Steps(()), held=True)
    listed = chats.EarlierTurn("q2", AT, chats.Steps(('stock(sku="S") ok',)))
    lines = chats.said(chats.Facts(first=False, turns=(held, listed)), None).splitlines()
    assert lines[1:3] == [chats.TURNS.format(which="earlier"), chats.HELD_TOO]
    assert lines[3].endswith('"q1"') and lines[4].endswith('"q2": stock(sku="S") ok')


def test_the_lists_heading_is_counted_as_said() -> None:
    """The list's budget counts the heading it says (``_head``: the lines ``_heading``
    chooses) and each turn's line: what is said never takes more than they count; before the
    turns are read, the most a heading takes is counted."""
    held = chats.EarlierTurn("q", AT, chats.Steps(()), held=True)
    marked = chats.EarlierTurn("q", AT, chats.Steps(("pay() ok (x)",)), decided=True, held=True)
    listed = chats.EarlierTurn("q", AT, ())
    lists = ((held,), (listed,), (held, listed), (marked, listed), (held, marked))
    for turns in lists:
        said = chats.said(chats.Facts(first=False, turns=turns, latest=True), None)
        counted = chats._head(turns) + sum(chats._cost(len(turns), t, None) for t in turns)
        assert chats.tokens(said) <= counted, said
    assert chats._head(()) >= max(chats._head(t) for t in lists)


def test_a_rejected_call_with_no_step_and_none_decided_before_it_is_said_last() -> None:
    """A rejected call never ran: where the journal keeps the run's calls it has no step, and
    with no decided call before it, it is said after the steps; a call approved with changes
    is not the call made (its arguments differ): nothing is said of it."""
    steps = [chats._Step("stock", {}, "ok"), chats._Step("price", {}, "ok")]
    decided = [
        ("pay", {"amount": 5}, InterruptDecision.EDIT),
        ("pay", {"amount": 6}, InterruptDecision.REJECT),
    ]
    found = chats._decided(steps, decided)
    assert [chats._said(s) for s in found] == [
        "stock() ok",
        "price() ok",
        f"pay(amount=6) rejected ({chats.REJECTED})",
    ]


def test_a_call_whose_run_a_person_cancelled_when_asked_is_said_never_run() -> None:
    """A person cancelled the run at a call's approval: the call never ran and has no step; it
    is said as a rejected one is, cancelled — in the steps read from the store and in those
    this process kept (``chats.cancelled``); with no call asked about, or no steps kept,
    nothing is added."""
    steps = [chats._Step("stock", {}, "ok")]
    found = chats._decided(steps, [("retire", {"sku": "S1"}, InterruptDecision.CANCEL)])
    said = f'retire(sku="S1") cancelled ({chats.CANCELLED})'
    assert [chats._said(s) for s in found] == ["stock() ok", said]
    call = SimpleNamespace(tool="retire", args={"sku": "S1"})
    record = SimpleNamespace(run_id="r", awaiting=SimpleNamespace(tool_call=call))
    agent = SimpleNamespace(results=SimpleNamespace(steps={"r": chats._as_said(steps)}))
    chats.cancelled(agent, record)
    kept = agent.results.steps["r"]
    assert list(kept) == ["stock() ok", said] and kept.decided and kept.marked == (said,)
    for other in (
        SimpleNamespace(run_id="r2", awaiting=record.awaiting),
        SimpleNamespace(run_id="r", awaiting=None),
    ):
        chats.cancelled(agent, other)
    assert agent.results.steps == {"r": kept}


class _NoResolutions(LocalRuns):
    """A run store that cannot list a run's answered interrupts now."""

    async def resolutions(self, run_id: str, **given: Any) -> Any:  # type: ignore[override]
        raise ConnectionError("the run store is not there now")


async def test_a_resumed_runs_steps_are_kept_without_decisions_the_store_cannot_say() -> None:
    call = SimpleNamespace(tool="pay", args={"amount": 5}, idempotency_key=None)
    runtime = _runtime(
        harness=SimpleNamespace(runs=_NoResolutions()),
        fetched={},
        run_id="r",
        attempt=2,
        cut=[("audit", {"part": 3})],
        replay=SimpleNamespace(
            journal=SimpleNamespace(
                trajectory=[(call, SimpleNamespace(status=ToolStatus.OK, output=None))]
            )
        ),
    )
    await chats.ran(runtime)
    assert runtime.agent.results.steps["r"] == (
        "pay(amount=5) ok",
        f"audit(part=3) {chats.NOT_COMPLETED}",
    )


def test_a_list_past_its_budget_with_every_step_left_out_leaves_out_its_oldest_turns() -> None:
    """Shortening every turn's steps is not enough: the oldest turns are left out, the newest
    always said (a list with no gap) — the list within its budget."""
    at = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
    # the oldest turn's steps not recorded here, the next with none: nothing to shorten
    turns = [chats.EarlierTurn("q" * 200, at, None), chats.EarlierTurn("q" * 200, at, ())]
    turns += [chats.EarlierTurn("q" * 200, at, ("s() ok",) * 40) for _ in range(5)]
    # a person decided a step of the newest: the list says so, its line counted too
    turns += [chats.EarlierTurn("q" * 200, at, ("s() ok",) * 40, decided=True)]
    budget = 200
    said = chats._within(list(turns), budget, "UTC")
    assert 0 < len(said) < len(turns)
    assert all(turn.shown == 0 for turn in said[:-1] if turn.steps)
    text = chats.said(chats.Facts(first=False, turns=said, latest=True), "UTC")
    assert chats.DECISIONS in text and chats.tokens(text) <= budget, text


async def test_a_failed_turn_older_than_the_oldest_replayed_one_is_not_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed turn is said only when it is not older than the oldest turn the replay holds:
    one before them is past the list, as the older answered ones are (its *latest* turns)."""
    seen: list[str | None] = []

    async def answer(input: Any, agent: Runtime) -> str:
        if input == "fail":
            raise RuntimeError("the model is not there now")
        seen.append(agent.context)
        return "ok"

    turn = [Said(Speaker.USER, "question 0 " + "x" * 200), Said(Speaker.ASSISTANT, "ok")]
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 3 * conversation._tokens(turn))
    async with Harness(config=Settings()) as h:
        agent = h.wrap(answer, id="failed-old")
        assert (await agent.run("fail", user="ada", thread="a")).status is RunStatus.ERROR
        for n in range(5):
            await agent.run(f"question {n} " + "x" * 200, user="ada", thread="a")
        await agent.run("and now?", user="ada", thread="a")
    said = seen[-1]
    assert said is not None and chats.TURNS.format(which="latest") in said
    assert '"fail"' not in said and "question 4 " in said and "question 0 " not in said


@pytest.mark.parametrize(
    "turn",
    [
        chats.EarlierTurn("q1", AT, ()),
        chats.EarlierTurn('he said "hi": — ok\nnext', AT, ("a(1): ok",), RunStatus.ERROR),
        chats.EarlierTurn("「天気」は?", AT, None, RunStatus.TIMEOUT, held=True),
    ],
)
def test_a_list_line_is_read_back_as_its_number_and_its_turn(turn: chats.EarlierTurn) -> None:
    """A line of the list is read back (``chats.listed``) as the number it was said with, what
    it says after it, and its turn: when it was asked and its question, as said — whatever
    the question holds and whatever is said of the turn after it."""
    line = chats._line(12, turn, "Asia/Kolkata")
    found = chats.listed(line)
    asked = json.dumps(turn.asked, ensure_ascii=False)
    assert found is not None
    assert found == chats.Listed(
        12, line.removeprefix("12. "), f"{snapshots.said_at(AT, 'Asia/Kolkata')} {asked}"
    )
    assert chats.NUMBERED.format(n=found.number, said=found.said) == line


@pytest.mark.parametrize(
    "line", [chats.HEADING, chats.TIMES.format(which="earlier"), "12. no question", '3. x "cut']
)
def test_a_line_that_says_no_turn_is_not_read_as_one(line: str) -> None:
    assert chats.listed(line) is None
