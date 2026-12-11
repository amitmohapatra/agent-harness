"""A long chat with memory off, where the harness itself replays the conversation from the run
store (ADR 0005): what it replays is bounded by what the model's window holds — the
conversation's budget, ``EARLIER_TOKENS`` where the window is not known — never by a count of
turns. The newest turns always, no gap, the oldest off first; a chat longer than one page of
the run store is listed past it; and a turn of a long chat reads the store a bounded number of
times (the agent's cache of the runs it read, and no listing past the budget)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from tests.support.models import ScriptedChat
from tests.support.runlog import LoggedRuns
from trellis import Harness, ReAct, Runtime, Settings
from trellis.contracts import RunStatus
from trellis.harness import conversation
from trellis.harness.history import Said, Speaker
from trellis.harness.runs import LocalRuns
from trellis.runs import RunSummary

THREAD = "chat-long"
#: a chat's first turn: the question, and the answer a later turn asks about
QUOTE = ("Quote freight for order 7 to Lyon.", "Freight for order 7 to Lyon is 412 EUR.")
#: the turns of the chat: the first, the ones after it, and the question about the first
LONG = 15
QUESTIONS = [QUOTE[0], *(f"Note item {n}." for n in range(2, LONG)), "What freight did I get?"]
ANSWERS = [QUOTE[1], *(f"Noted item {n}." for n in range(2, LONG)), "412 EUR."]


def _target(kind: str) -> tuple[Any, Any]:
    """The target of ``kind`` with a scripted model answering :data:`ANSWERS`, and the model."""
    if kind == "openai_agents":
        from agents import Agent as OpenAIAgent

        from tests.support.openai_model import ScriptedModel

        model: Any = ScriptedModel(list(ANSWERS))
        return OpenAIAgent(name="worker", instructions="You work.", model=model), model
    model = ScriptedChat(list(ANSWERS))
    if kind == "react_deepagents":
        from trellis.harness.automatic import JournalBackend

        return ReAct(system_prompt="You work.", model=model, backend=JournalBackend()), model
    window = 128_000 if kind == "react_window" else None
    return ReAct(system_prompt="You work.", model=model, context_window=window), model


def _last_request(kind: str, model: Any) -> str:
    """The last request the model was sent, as text."""
    if kind == "openai_agents":
        return json.dumps(model.inputs[-1], default=str)
    return json.dumps(model.requests[-1]["messages"])


@pytest.mark.parametrize("kind", ["react", "react_window", "react_deepagents", "openai_agents"])
async def test_with_memory_off_turn_15_still_has_turn_1(harness: Harness, kind: str) -> None:
    """The fault: 10 turns after a freight quote the chat had forgotten it, on a request of
    about 6,600 tokens. Nothing about size forced it: every turn of this chat is replayed."""
    target, model = _target(kind)
    agent = harness.wrap(target, id=f"long-{kind}", without={"memory"})
    for question in QUESTIONS:
        done = await agent.run(question, user="ada", thread=THREAD)
        assert done.status is RunStatus.SUCCESS, done.error
    sent = _last_request(kind, model)
    assert QUOTE[0] in sent and QUOTE[1] in sent  # turn 1's question and answer
    for question, answer in zip(QUESTIONS[1:-1], ANSWERS[1:-1], strict=True):  # no gap
        assert question in sent and answer in sent


def _cost(question: str) -> int:
    """What one turn of :func:`_echo` costs of the budget: its question and answer."""
    return conversation._tokens(
        [Said(Speaker.USER, question), Said(Speaker.ASSISTANT, f"re: {question}")]
    )


def _echo(seen: list[list[Said]]) -> Any:
    async def answer(input: str, agent: Runtime) -> str:
        seen.append(list(agent.history or []))
        return f"re: {input}"

    return answer


async def test_a_budget_that_holds_part_of_the_chat_keeps_its_newest_turns_by_size(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no window known, the replay's bound is :data:`~conversation.EARLIER_TOKENS`: the
    newest turns that fit it, oldest first, no gap — as many as their size allows, not a
    count (the turns here differ in size)."""
    seen: list[list[Said]] = []
    agent = harness.wrap(_echo(seen), id="fn-sized")
    asked = [f"question {n} " + "word " * (8 * (n % 4 + 1)) for n in range(LONG)]
    for question in asked:
        await agent.run(question, user="ada", thread=THREAD)
    costs = [_cost(q) for q in asked]
    for kept in (6, 3):
        # room for the newest ``kept`` turns, and half of the one before them
        monkeypatch.setattr(
            conversation, "EARLIER_TOKENS", sum(costs[-kept:]) + costs[-kept - 1] // 2
        )
        await agent.run("and now?", user="ada", thread=THREAD)
        replayed = [s.content for s in seen[-1] if s.role is Speaker.USER]
        assert replayed == asked[-kept:], kept
        answers = [s.content for s in seen[-1] if s.role is Speaker.ASSISTANT]
        assert answers == [f"re: {q}" for q in asked[-kept:]]
        asked.append("and now?")
        costs.append(_cost("and now?"))


async def test_a_chat_longer_than_a_page_of_the_run_store_is_replayed_past_it(
    harness: Harness,
) -> None:
    """60 earlier turns — more than one listing of the run store (``EARLIER_PAGE``, 50) — that
    the budget holds are all replayed: the listing pages on until the budget is spent or the
    conversation's start is reached."""
    seen: list[list[Said]] = []
    agent = harness.wrap(_echo(seen), id="fn-paged")
    asked = [f"question {n}" for n in range(60)]
    assert len(asked) > conversation.EARLIER_PAGE
    for question in asked:
        await agent.run(question, user="ada", thread=THREAD)
    await agent.run("and now?", user="ada", thread=THREAD)
    assert [s.content for s in seen[-1] if s.role is Speaker.USER] == asked


async def test_past_the_listings_page_cap_the_older_turns_are_not_replayed(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listing stops at ``EARLIER_PAGES`` pages of an ending whatever the budget (a bound on
    one turn's reading): the turns past it are not replayed, and ``## This conversation`` says
    its latest turns."""
    from trellis.harness import chats

    monkeypatch.setattr(conversation, "EARLIER_PAGES", 1)  # 50 runs of an ending
    seen: list[list[Said]] = []
    told: list[str | None] = []

    async def answer(input: str, agent: Runtime) -> str:
        seen.append(list(agent.history or []))
        told.append(agent.context)
        return f"re: {input}"

    agent = harness.wrap(answer, id="fn-capped")
    asked = [f"question {n}" for n in range(60)]
    for question in asked:
        await agent.run(question, user="ada", thread=THREAD)
    await agent.run("and now?", user="ada", thread=THREAD)
    assert [s.content for s in seen[-1] if s.role is Speaker.USER] == asked[-50:]
    assert told[-1] is not None and chats.TURNS.format(which="latest") in told[-1]


class Counted(LocalRuns):
    """A run store that counts what reading a conversation's earlier turns asks of it: each
    listing's pages (of ``limit`` summaries, as agent-runs pages them) of the endings that are
    turns, and each run read."""

    def __init__(self) -> None:
        super().__init__()
        self.pages = 0
        self.gets: list[str] = []

    async def iterate(self, **kwargs: Any) -> AsyncIterator[RunSummary]:  # type: ignore[override]
        counted = kwargs.get("status") in conversation.ASKED
        limit = kwargs.get("limit", 50)
        self.pages += counted
        listed = 0
        async for summary in super().iterate(**kwargs):
            if counted and listed and listed % limit == 0:
                self.pages += 1  # the next page
            listed += 1
            yield summary

    async def get(self, run_id: str, *, tenant: str | None = None) -> Any:
        self.gets.append(run_id)
        return await super().get(run_id, tenant=tenant)

    def reset(self) -> None:
        self.pages, self.gets = 0, []


async def test_a_turn_of_a_100_turn_chat_reads_the_run_store_a_bounded_number_of_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn of a 100-turn chat lists each ending a page of 50 at a time (two pages of
    answered turns, one each of cut-short and cancelled ones: 4) and reads only the runs this
    agent has neither read before nor ended itself (none: it ended every one). In a new
    process, every run of the chat once; and where the budget holds part of the chat, the
    listing stops once it is spent: the older runs are never read."""
    runs = Counted()
    seen: list[list[Said]] = []
    async with Harness(config=Settings(), runs=runs) as h:
        agent = h.wrap(_echo(seen), id="fn-hundred")
        earlier = [(await agent.run(f"q{n}", user="ada", thread=THREAD)).run_id for n in range(100)]
        runs.reset()
        await agent.run("and now?", user="ada", thread=THREAD)
        assert len(seen[-1]) == 200
        assert runs.pages == 4
        assert [r for r in runs.gets if r in earlier] == []
    async with Harness(config=Settings(), runs=runs) as h:  # another process: nothing read yet
        agent = h.wrap(_echo(seen), id="fn-hundred")
        runs.reset()
        await agent.run("and again?", user="ada", thread=THREAD)
        assert len(seen[-1]) == 202
        assert runs.pages == 5  # 101 answered turns: three pages of them
        assert len([r for r in runs.gets if r in earlier]) == 100
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 10 * _cost("q10"))
    async with Harness(config=Settings(), runs=runs) as h:  # a budget of about ten turns
        agent = h.wrap(_echo(seen), id="fn-hundred")
        runs.reset()
        await agent.run("and once more?", user="ada", thread=THREAD)
        assert 0 < len(seen[-1]) <= 22
        assert runs.pages == 3  # one page of each ending
        assert len([r for r in runs.gets if r in earlier]) < 15  # the older ones never read


#: what a listing is of: a run's children, a conversation's line, a thread's runs
LISTED_BY = ("parent_run_id", "concurrency_key", "thread_id", "top_level")


class Asked(LoggedRuns):
    """A run store with an event log, as agent-runs keeps one, that counts every request a
    turn makes of it by what is asked: what ``tests/live/test_live_chat_order.py`` bounds."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []
        self.got: list[str] = []  # the runs read, by id
        names = ("start", "claim", "heartbeat", "release", "pause", "resume", "finish")
        for name in (*names, "resolutions", "append_events"):
            setattr(self, name, self._counted(name, getattr(self, name)))
        for name in ("upload", "download", "put_payload", "get_payloads"):
            art = self.artifacts
            setattr(art, name, self._counted(f"artifacts.{name}", getattr(art, name)))

    def _counted(self, name: str, call: Any) -> Any:
        async def counted(*args: Any, **kwargs: Any) -> Any:
            self.asked.append(name)
            return await call(*args, **kwargs)

        return counted

    def iterate(self, **kwargs: Any) -> AsyncIterator[RunSummary]:
        status = kwargs.get("status")
        by = ",".join(k for k in sorted(kwargs) if k in LISTED_BY and kwargs[k])
        self.asked.append(f"iterate {status.value if status else 'any'} by {by}")
        return super().iterate(**kwargs)

    async def get(self, run_id: str, *, tenant: str | None = None) -> Any:
        self.asked.append("get")
        self.got.append(run_id)
        return await super().get(run_id, tenant=tenant)

    def stream_events(self, run_id: str, **kwargs: Any) -> AsyncIterator[Any]:
        self.asked.append("stream_events")
        return super().stream_events(run_id, **kwargs)


async def test_a_chats_turn_asks_the_run_store_the_same_few_requests_however_long_it_is() -> None:
    """Each message of a chat answered on two servers in turn (two harnesses, one store with an
    event log: what one server ran the other reads) asks the run store the same requests at its
    5th message as at its 20th, and none of them for what was not there: a run that keeps
    nothing but what it did saves no journal for it, nor does the next turn read one (its
    record's name is in the checkpoint its ending sends: ``Journal.trail``), the decisions of
    an earlier turn nobody answered are not asked for (``chats.steps_of``), and a turn a
    server ended itself is not read back (``conversation.ended_here``)."""
    runs = Asked()
    asked: dict[int, list[str]] = {}
    async with (
        Harness(config=Settings(), runs=runs) as one,
        Harness(config=Settings(), runs=runs) as two,
    ):
        servers = [h.wrap(_echo([]), id="fn-asked") for h in (one, two)]
        turns: list[str] = []
        for n in range(20):
            runs.asked, runs.got = [], []
            done = await servers[n % 2].run(f"m{n}", user="ada", thread=THREAD)
            assert done.status is RunStatus.SUCCESS, done.error
            asked[n + 1] = sorted(runs.asked)
            turns.append(done.run_id)
    # of the earlier turns, only the one the other server ended is read (by the harness, and by
    # this store's event log for its stream): not the one this server ended itself, which it
    # holds as it wrote it
    assert {r for r in runs.got if r in turns[:-1]} == set(turns[-2:-1]), runs.got
    assert asked[5] == asked[20], (asked[5], asked[20])
    assert "stream_events" in asked[20]  # the other server's turn: its steps read from its log
    for needless in ("artifacts.put_payload", "artifacts.get_payloads", "resolutions"):
        assert needless not in asked[20], asked[20]


#: a chat past a 32,000-token window: its turns, and each question's words (170: about 850
#: tokens a turn; 50: about 250; 20: about 100, and a long list in ``## This conversation``)
PAST_THE_WINDOW = [
    ("react_deepagents", 40, 170),
    ("react_deepagents", 80, 50),
    ("react_deepagents", 150, 20),
    ("deepagents", 40, 170),
    ("deepagents", 80, 50),
    ("deepagents", 200, 20),
    ("react", 40, 170),
    ("react", 80, 50),
    ("openai_agents", 40, 170),
]


@pytest.mark.parametrize(("kind", "turns", "words"), PAST_THE_WINDOW)
async def test_a_chat_past_the_window_costs_one_model_call_a_turn(
    harness: Harness, kind: str, turns: int, words: int
) -> None:
    """Replayed by size, a chat past the window fills what the window leaves every turn — and
    no more model calls for it. ReAct with a Deep Agents capability summarizes its own older
    turns from 85% of the window (Deep Agents' default) and keeps the summary in the run, which
    ends with it: its graph's own tools are counted in what the request holds
    (``summarized_at``), and ``## This conversation`` within the context's budget,
    so it never sets the summarization off (before: one summary call every turn from the 68th
    of the 250-token turns without the tools counted, the 110th of the 100-token turns without
    the facts within their budget). A Deep Agents graph of the developer's own, with the same
    summarization and tools and no word from ``ReAct``, the same (before: one summary call
    every turn from the 79th of the 250-token turns): a graph without the harness's middleware
    holds none of its tools back, so all of them are counted. Plain ``ReAct`` (``FitWindow``) and the OpenAI
    Agents adapter (no window known: ``EARLIER_TOKENS``) the same: one call a turn."""
    from tests.support.planned import SUMMARIZE, PlannedChat
    from trellis.harness.adapters.base import summarized_at
    from trellis.harness.automatic import JournalBackend

    if kind == "openai_agents":
        from agents import Agent as OpenAIAgent

        from tests.support.openai_model import ScriptedModel

        model: Any = ScriptedModel(["Noted."] * turns)
        target: Any = OpenAIAgent(name="worker", instructions="You work.", model=model)
    elif kind == "deepagents":  # a Deep Agents graph of the developer's own, its window said
        from deepagents import create_deep_agent

        model = PlannedChat([])
        model.profile = {"max_input_tokens": 32_000}
        target = create_deep_agent(model=model, tools=[], system_prompt="You work.")
    else:
        model = PlannedChat([])
        backend = JournalBackend() if kind == "react_deepagents" else None
        target = ReAct(
            system_prompt="You work.", model=model, context_window=32_000, backend=backend
        )
    agent = harness.wrap(target, id=f"bulky-{kind}-{words}", without={"memory"})
    assert (summarized_at(agent.target) == 0.85) is (kind == "react_deepagents")
    calls: list[int] = []
    for n in range(turns):
        before = len(model.inputs if kind == "openai_agents" else model.requests)
        done = await agent.run(
            f"turn {n}: " + "freight lane detail " * words, user="ada", thread=THREAD
        )
        assert done.status is RunStatus.SUCCESS, done.error
        made = (model.inputs if kind == "openai_agents" else model.requests)[before:]
        assert not any(SUMMARIZE in json.dumps(m, default=str) for m in made), n
        calls.append(len(made))
    assert calls == [1] * turns
    sent = _last_request(kind, model)
    assert (
        f"turn {turns - 2}: " in sent and "turn 0: " not in sent
    )  # the newest kept, the oldest off
