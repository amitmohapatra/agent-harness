"""An agent's engine changed between two turns of a conversation (its adapter's name:
``function``, ``langgraph``, ``openai_agents``, ``claude_agent_sdk``, ``acp``): the same agent id
wrapped over another target, on another server of the same run store.

A session an engine kept is continued by that engine only: the next turn on another one is given
the earlier turns, questions and answers, from the harness's own record."""

from __future__ import annotations

import contextlib
import itertools
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final

import pytest
from agents import SQLiteSession

from tests.integration.test_fired_runs_everywhere import _read
from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from tests.support.planned import Call
from trellis import Harness, Runtime, Settings, tool
from trellis.contracts import RunStatus
from trellis.harness.journal import Journal
from trellis.harness.runs import LocalRuns

#: One arm of each of the five engines, and every ordered pair of them.
FIVE: Final = ("function", "react", "openai_agents", "claude_agent_sdk", "kimi")
PAIRS: Final = [pytest.param((a, b), id=f"{a}-{b}") for a, b in itertools.permutations(FIVE, 2)]
CLAUDE: Final = "claude_agent_sdk"
ASKED: Final = "What is the stock of SKU-22?"


@tool(side_effects="read")
def count(n: int) -> str:
    """Count."""
    return f"{n} counted"


@pytest.fixture
def runs() -> LocalRuns:
    return LocalRuns()


def _function(plan: list[Call], heard: list[Any]) -> Any:
    async def follow(input: Any, agent: Runtime) -> str:
        heard.append(f"{agent.history} {input} {agent.context}")
        results = [str(await agent.tools.call(name, **args)) for name, args in plan]
        return "Done. " + (results[-1] if results else "")

    return follow


@contextlib.asynccontextmanager
async def on(
    engine: str,
    runs: LocalRuns,
    tmp: Path,
    plan: list[Call],
    heard: list[Any] | None = None,
    *,
    options: dict[str, Any] | None = None,
    memory: FakeMemoryService | None = None,
) -> AsyncIterator[Any]:
    """The agent ``desk`` on ``engine``, on a server of its own; ``heard``: what it was given."""
    heard = [] if heard is None else heard
    client = None if memory is None else memory.client()
    async with Harness(config=Settings(host_execution="allow"), runs=runs, memory=client) as h:
        if engine == "function":
            yield arm(h.wrap(_function(plan, heard), id="desk"), [count])
            return
        target, given = await ARMS[engine](h, [count], tmp, plan, seen=heard)
        framework = {**options_of(target), **(options or {})}
        yield arm(h.wrap(target, id="desk", framework_options=framework), given)


async def turn(agent: Any, question: str) -> Any:
    done = await agent.run(question, user="ada", thread="t")
    assert done.status is RunStatus.SUCCESS, done.error
    return done


async def counted(agent: Any, question: str, n: int, engine: str) -> list[str]:
    """A turn whose plan counts ``n``: its question and its answer, as a later turn is given
    them. The planned models make a call only where the history they are given holds no result
    of one yet, so past the first turn only a function's and Claude's answers name ``n``."""
    answer = str((await turn(agent, question)).answer).splitlines()[-1]
    if engine in ("function", CLAUDE):
        assert answer == f"Done. {n} counted"
    assert answer.endswith(" counted")
    return [question, answer]


def said(heard: list[Any]) -> str:
    """Everything the turn's function or model was given."""
    return "".join(h if isinstance(h, str) else _read(h) for h in heard)


def missing(told: list[str], heard: list[Any]) -> list[str]:
    given = said(heard)
    return [text for text in told if text not in given]


async def kept_by(runs: LocalRuns, run_id: str) -> Journal:
    """What the run store keeps of the turn past its end."""
    record = await runs.get(run_id)
    assert record is not None
    return await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)


def as_an_older_release(patch: pytest.MonkeyPatch) -> None:
    """What a turn keeps is saved as a release that recorded no engine saved it."""
    dump = Journal.dump
    patch.setattr(Journal, "dump", lambda j: {k: v for k, v in dump(j).items() if k != "engine"})


@pytest.mark.parametrize("memory_on", [False, True], ids=["memory-off", "memory-on"])
@pytest.mark.parametrize("pair", PAIRS)
async def test_the_next_turn_on_another_engine_is_given_the_earlier_turns(
    runs: LocalRuns,
    tmp_path: Path,
    memory_service: FakeMemoryService,
    pair: tuple[str, str],
    memory_on: bool,
) -> None:
    (before, after), memory = pair, memory_service if memory_on else None
    told: list[str] = []
    for n, question in ((41, ASKED), (42, "And of SKU-23?")):
        async with on(before, runs, tmp_path, [("count", {"n": n})], memory=memory) as agent:
            told += await counted(agent, question, n, before)
            await agent.harness.writes.drain()
    heard: list[Any] = []
    async with on(after, runs, tmp_path, [], heard, memory=memory) as agent:
        await turn(agent, "And now?")
    assert told[1] == "Done. 41 counted" and missing([*told, "And now?"], heard) == []


async def test_a_chat_through_every_engine_and_back_loses_no_turn(
    runs: LocalRuns, tmp_path: Path
) -> None:
    told: list[str] = []
    engines = [CLAUDE, "react", "kimi", "openai_agents", "function", CLAUDE, "kimi", CLAUDE]
    for n, engine in enumerate(engine for engine in engines for _ in range(2)):
        heard: list[Any] = []
        async with on(engine, runs, tmp_path, [("count", {"n": 100 + n})], heard) as agent:
            asked = await counted(agent, f"question {100 + n}", 100 + n, engine)
        if n % 2 == 0:  # its engine's own next turn goes on in the session that one kept
            assert missing(told, heard) == [], (n, engine)
        told += asked


@pytest.mark.parametrize(
    ("one", "other"), [(CLAUDE, "kimi"), ("kimi", CLAUDE), (CLAUDE, "react"), ("kimi", "function")]
)
async def test_two_servers_on_two_engines_take_turns_in_one_chat(
    runs: LocalRuns, tmp_path: Path, one: str, other: str
) -> None:
    """Both still up, each with the session it kept: neither goes on in one that missed a turn."""
    mine: list[Any] = []
    theirs: list[Any] = []
    async with (
        on(one, runs, tmp_path, [("count", {"n": 41})], mine) as a,
        on(other, runs, tmp_path, [("count", {"n": 42})], theirs) as b,
    ):
        await turn(a, "first")
        await turn(b, "second")
        assert missing(["first", "Done. 41 counted"], theirs) == []
        await turn(a, "third")
        assert missing(["second", "Done. 42 counted"], mine) == []
        await turn(b, "fourth")
        assert missing(["third"], theirs) == []


async def test_a_failed_claude_turns_session_is_not_continued_by_kimi(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn that failed leaves its session for Claude's next turn: Claude's alone."""
    monkeypatch.setenv("FAKE_CLAUDE_COST", "0.02")
    async with on(CLAUDE, runs, tmp_path, [("count", {"n": 41})]) as agent:
        await turn(agent, ASKED)
    spent = {"max_budget_usd": 0.01}
    async with on(CLAUDE, runs, tmp_path, [("count", {"n": 42})], options=spent) as agent:
        failed = await agent.run("count them all", user="ada", thread="t")
        assert failed.status is RunStatus.ERROR
    assert (await kept_by(runs, failed.run_id)).session is not None
    heard: list[Any] = []
    async with on("kimi", runs, tmp_path, [], heard) as agent:
        await turn(agent, "And now?")
    assert missing([ASKED, "Done. 41 counted", "count them all"], heard) == []


@pytest.mark.parametrize("older", [False, True], ids=["recorded", "not-recorded"])
async def test_a_claude_session_is_continued_by_claude_on_another_server(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, older: bool
) -> None:
    """The engine unchanged, and one an older release kept with no engine recorded: the session
    is resumed, with nothing replayed over it."""
    with monkeypatch.context() as patch:
        if older:
            as_an_older_release(patch)
        async with on(CLAUDE, runs, tmp_path, [("count", {"n": 41})]) as agent:
            first = await turn(agent, ASKED)
    kept = await kept_by(runs, first.run_id)
    assert kept.session is not None
    assert kept.dump().get("engine") == (None if older else CLAUDE)
    heard: list[Any] = []
    async with on(CLAUDE, runs, tmp_path, [], heard) as agent:
        await turn(agent, "And now?")
    started = json.loads(heard[0].read_text())
    assert started["resume"] == kept.session
    assert "Done. 41 counted" not in started["context"]


@pytest.mark.parametrize("memory_on", [False, True], ids=["memory-off", "memory-on"])
async def test_a_claude_session_with_no_engine_recorded_is_continued_once_by_kimi(
    runs: LocalRuns,
    tmp_path: Path,
    memory_service: FakeMemoryService,
    monkeypatch: pytest.MonkeyPatch,
    memory_on: bool,
) -> None:
    """As on the release that kept it: the first Kimi turn is given the list of the earlier
    questions alone (with memory on, not even that), the next one everything."""
    memory = memory_service if memory_on else None
    with monkeypatch.context() as patch:
        as_an_older_release(patch)
        async with on(CLAUDE, runs, tmp_path, [("count", {"n": 41})], memory=memory) as agent:
            await turn(agent, ASKED)
            await agent.harness.writes.drain()
    lost = []
    for question in ("second", "third"):
        heard: list[Any] = []
        async with on("kimi", runs, tmp_path, [], heard, memory=memory) as agent:
            await turn(agent, question)
            await agent.harness.writes.drain()
        lost.append(missing([ASKED, "Done. 41 counted"], heard))
    assert lost == [[ASKED, "Done. 41 counted"] if memory_on else ["Done. 41 counted"], []]


@pytest.mark.parametrize("engine", FIVE)
async def test_the_engine_is_recorded_beside_a_kept_session_alone(
    runs: LocalRuns, tmp_path: Path, engine: str
) -> None:
    async with on(engine, runs, tmp_path, [("count", {"n": 41})]) as agent:
        kept = await kept_by(runs, (await turn(agent, ASKED)).run_id)
    assert (kept.session is not None, kept.dump().get("engine")) == (
        (True, CLAUDE) if engine == CLAUDE else (False, None)
    )


@pytest.mark.parametrize("own", ["session", "conversation"])
async def test_a_store_of_the_users_own_holds_its_engines_turns_and_no_others(
    runs: LocalRuns, tmp_path: Path, own: str
) -> None:
    """An OpenAI Agents ``session`` or ``conversation_id`` is not replayed over: a turn in it is
    given the other engine's questions, never its answers; the other engine is given it all."""
    kept: dict[str, Any] = {"conversation_id": "conv_own"}
    if own == "session":
        kept = {"session": SQLiteSession("own", tmp_path / "own.db")}
    given: list[list[Any]] = []
    for n, engine in enumerate(["openai_agents", "function", "openai_agents"], 1):
        heard: list[Any] = []
        options = kept if engine == "openai_agents" else None
        async with on(
            engine, runs, tmp_path, [("count", {"n": n})], heard, options=options
        ) as agent:
            await turn(agent, f"question {n}")
        given.append(heard)
    assert missing(["question 1", "Done. 1 counted"], given[1]) == []
    assert missing(["question 1", "question 2"], given[2]) == []
    assert missing(["Done. 2 counted"], given[2]) == ["Done. 2 counted"]
    # a ``session`` holds its own turns here; a ``conversation_id``'s are the provider's to send
    assert (missing(["Done. 1 counted"], given[2]) == []) is (own == "session")
