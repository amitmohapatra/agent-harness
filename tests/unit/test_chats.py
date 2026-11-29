"""``chats`` at its edges: a store or memory that cannot say, a turn nothing recorded the steps
of, a long conversation, a notification's turn, an event log read in part."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.memory import FakeMemoryService
from tests.support.runlog import LoggedRuns
from trellis import Harness, Runtime, Settings
from trellis.contracts import RunEvent, RunEventType, RunStatus
from trellis.harness import chats, conversation
from trellis.harness.bounded import LRU
from trellis.harness.history import Said, Speaker
from trellis.harness.runs import LocalRuns
from trellis.runs import RunEventEntry


def _reader(seen: list[str | None]) -> Any:
    async def answer(input: Any, agent: Runtime) -> str:
        seen.append(agent.context)
        return "ok"

    return answer


async def test_memory_off_tells_the_other_conversations_cannot_be_read() -> None:
    seen: list[str | None] = []
    async with Harness(config=Settings()) as h:
        agent = h.wrap(_reader(seen), id="off")
        await agent.run("Which carrier?", user="ada", thread="a")
        await agent.run("what was my previous question?", user="ada", thread="b")
    assert seen[1] == "\n".join((chats.HEADING, chats.FIRST, chats.UNREADABLE))


async def test_memory_that_cannot_be_searched_says_earlier_chats_cannot_be_read() -> None:
    service = FakeMemoryService(failures={"call_agent_tool": 422})
    seen: list[str | None] = []
    async with Harness(config=Settings(), memory=service.client()) as h:
        agent = h.wrap(_reader(seen), id="unsearched")
        await agent.run("hello", user="ada", thread="a")
    assert seen[-1] is not None and seen[-1].endswith(f"{chats.FIRST}\n{chats.UNREADABLE}")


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
    def __init__(self, entries: list[RunEventEntry] | None) -> None:
        super().__init__()
        self.entries = entries

    async def stream_events(  # type: ignore[override]
        self, run_id: str, *, after: int = 0, tenant: str | None = None
    ) -> AsyncIterator[RunEventEntry]:
        if self.entries is None:
            raise ConnectionError("the log is not there now")
        for entry in self.entries:
            yield entry


async def test_an_event_log_read_in_part_says_what_it_holds_and_one_unread_nothing() -> None:
    entries = [
        _entry(0, RunEventType.TOOL_CALL_ARGS, "c0", args={"x": 1}),  # a call it never started
        _entry(1, RunEventType.TOOL_CALL_START, "c1", tool="stock"),
        _entry(2, RunEventType.TOOL_CALL_START, "c2", tool="price"),
        _entry(3, RunEventType.TOOL_CALL_ARGS, "c2"),
        _entry(4, RunEventType.TOOL_CALL_RESULT, "c2", status="error"),
        _entry(5, RunEventType.TOOL_CALL_RESULT, "c9", status="ok"),
    ]
    runtime = _runtime(harness=SimpleNamespace(runs=_Log(entries)))
    assert await chats.steps_of(runtime, "r") == ("stock()", "price() error")
    unread = _runtime(harness=SimpleNamespace(runs=_Log(None)))
    assert await chats.steps_of(unread, "r") is None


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
    ("steps", "done"),
    [
        (tuple(f"s{n}() ok" for n in range(12)), "; ".join(f"s{n}() ok" for n in range(12))),
        (
            tuple(f"s{n}() ok" for n in range(30)),
            "; ".join(f"s{n}() ok" for n in range(12)) + "; and 18 more",
        ),
        ((), "no tool calls"),
        (None, "steps not recorded here"),
    ],
)
def test_a_turn_says_at_most_its_first_twelve_steps_then_how_many_more(
    steps: tuple[str, ...] | None, done: str
) -> None:
    """One turn's steps take at most about 600 tokens: its first ``MAX_STEPS`` in order, then
    the count of the rest — whatever source they were read from (joined in ``said``)."""
    from datetime import UTC, datetime

    turn = chats.EarlierTurn("q", datetime(2026, 11, 29, 9, 0, tzinfo=UTC), steps)
    said = chats.said(chats.Facts(first=False, turns=(turn,)), "UTC")
    assert said.splitlines()[-1].endswith(f'"q": {done}'), said
