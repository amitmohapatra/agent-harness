"""An agent's engine changed between deployments (its adapter: ``function``, ``langgraph``,
``openai_agents``, ``claude_agent_sdk``, ``acp``): the same agent id wrapped over another target,
on another server of the same run store.

Between turns a conversation goes on: the next turn, on the new engine, is given the earlier
turns from the harness's own record. A run begun on one engine and paused, or cut by a crash, is
refused on another (``pipeline.engine_changed``, ``ENGINE_CHANGED``) before its answer is taken
and before any tool runs: it is still paused, can be cancelled, and goes on once the engine is
the one it began on again. A run with no engine recorded goes on as it always did."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
import respx
from agents import Agent as OpenAIAgent
from agents import SQLiteSession, handoff
from fastapi import FastAPI

from tests.integration.test_a2a_server import (
    URL,
    asgi,
    connect,
    send,
    states,
    status_texts,
    task_id_of,
)
from tests.integration.test_acp import fake, recorded
from tests.integration.test_fired_runs_everywhere import _read
from tests.integration.test_react_handoffs import team
from tests.integration.test_results_across_turns import COUNT, PATH, SQL, stock_list
from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm, native_tools
from tests.support.memory import FakeMemoryService
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from tests.support.planned import Call
from trellis import Harness, ReAct, Runtime, Settings, current, mcp, openapi, stdio, tool
from trellis.contracts import RunRecord, RunStatus, ScheduleSpec
from trellis.harness.adapters.function import FunctionAdapter
from trellis.harness.journal import EngineChanged, Journal
from trellis.harness.runs import LocalRuns
from trellis.runs import Job

#: One arm of each of the five engines, and every ordered pair of them.
FIVE: Final = ("function", "react", "openai_agents", "claude_agent_sdk", "kimi")
PAIRS: Final = [pytest.param(a, b, id=f"{a}-{b}") for a, b in itertools.permutations(FIVE, 2)]
ASKED: Final = "What is the stock of SKU-22?"

paid: list[int] = []
crashes: list[BaseException] = []


class Crash(BaseException):
    """The worker process dies: nothing more is written, its lease lapses."""


@tool(side_effects="irreversible")
def pay(amount: int) -> str:
    """Pay an invoice."""
    paid.append(amount)
    return f"paid {amount}"


@tool(side_effects="write")
def book(amount: int) -> str:
    """Book an amount."""
    paid.append(amount)
    return f"booked {amount}"


@tool(side_effects="read")
def look() -> str:
    """Look at the stock (the worker dies here, when it is to)."""
    if crashes:
        raise crashes.pop()
    return "140 units"


@tool(side_effects="read")
def count(n: int) -> str:
    """Count."""
    return f"{n} counted"


PAY: Final[list[Call]] = [("pay", {"amount": 5})]
TOOLS: Final = [pay, book, look]


@pytest.fixture(autouse=True)
def _reset() -> None:
    paid.clear()
    crashes.clear()


@pytest.fixture
def runs() -> LocalRuns:
    return LocalRuns()


@contextlib.asynccontextmanager
async def on(
    engine: str,
    runs: LocalRuns,
    tmp: Path,
    plan: list[Call],
    *,
    heard: list[Any] | None = None,
    tools: list[Any] | None = None,
    options: dict[str, Any] | None = None,
    memory: FakeMemoryService | None = None,
) -> AsyncIterator[Any]:
    """The agent ``desk`` on ``engine``, on a server of its own; ``heard``: what it was given."""
    heard, tools = [] if heard is None else heard, TOOLS if tools is None else tools
    client = None if memory is None else memory.client()
    async with Harness(config=Settings(host_execution="allow"), runs=runs, memory=client) as h:
        if engine == "function":
            yield arm(h.wrap(_function(plan, heard), id="desk"), tools)
            return
        target, given = await ARMS[engine](h, tools, tmp, plan, seen=heard)
        yield arm(
            h.wrap(target, id="desk", framework_options={**options_of(target), **(options or {})}),
            given,
        )


def _function(plan: list[Call], heard: list[Any]) -> Any:
    async def follow(input: Any, agent: Runtime) -> str:
        heard.append(f"{agent.history} {input} {agent.context}")
        results = [str(await agent.tools.call(name, **args)) for name, args in plan]
        return "Done. " + (results[-1] if results else "")

    return follow


def said(heard: list[Any]) -> str:
    """Everything the turn's function or model was given."""
    return "".join(h if isinstance(h, str) else _read(h) for h in heard)


async def paused_on(engine: str, runs: LocalRuns, tmp: Path, thread: str | None = "t") -> str:
    async with on(engine, runs, tmp, PAY) as agent:
        paused = await agent.run("pay it", user="ada", thread=thread)
        assert paused.status is RunStatus.PAUSED, paused
        return paused.run_id


async def crashed_on(engine: str, runs: LocalRuns, tmp: Path) -> str:
    """A run whose worker died after its write was made and saved; its lease has lapsed."""
    crashes[:] = [Crash()]
    async with on(engine, runs, tmp, [("book", {"amount": 5}), ("look", {})]) as agent:
        handle = await agent.start("book it", user="ada", thread="t")
        claimed = await runs.claim("dying", ["desk"])
        assert claimed is not None
        with contextlib.suppress(BaseException):  # the crash, as the engine passes it on
            await agent.execute(
                Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
            )
    crashes.clear()
    runs._leases[handle.id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
    assert paid == [5]
    return handle.id


async def record_of(runs: Any, run_id: str) -> RunRecord:
    record = await runs.get(run_id)
    assert record is not None
    return record


async def refused(agent: Any, runs: LocalRuns, run_id: str, decision: str = "approve") -> str:
    """The run's answer refused: nothing recorded, saved or run, the run as it was."""
    before, objects = await record_of(runs, run_id), _stored(runs)
    answers = (await runs.resolutions(run_id)).items
    with pytest.raises(EngineChanged) as told:
        await agent.resume(run_id, decision, reviewer="ada")
    assert told.value.code == "ENGINE_CHANGED"
    assert await record_of(runs, run_id) == before
    assert before.status is RunStatus.PAUSED and before.awaiting is not None
    assert (await runs.resolutions(run_id)).items == answers
    assert _stored(runs) == objects
    return str(told.value)


def _stored(runs: LocalRuns) -> list[Path]:
    return sorted(p for p in runs._payload_root.rglob("*") if p.is_file())


# --------------------------------------------------------------------------- between turns
@pytest.mark.parametrize(("before", "after"), PAIRS)
async def test_the_next_turn_on_another_engine_sees_the_earlier_turn(
    runs: LocalRuns, tmp_path: Path, before: str, after: str
) -> None:
    async with on(before, runs, tmp_path, [("look", {})]) as agent:
        first = await agent.run(ASKED, user="ada", thread="t")
        assert first.answer == "Done. 140 units", first.error
    heard: list[Any] = []
    async with on(after, runs, tmp_path, [], heard=heard) as agent:
        second = await agent.run("And now?", user="ada", thread="t")
    assert second.status is RunStatus.SUCCESS, second.error
    assert ASKED in said(heard) and "Done. 140 units" in said(heard)


@pytest.mark.host_execution
@pytest.mark.usefixtures("writes_unasked")
@pytest.mark.parametrize("crashed", [False, True], ids=["ended", "cut by a crash"])
async def test_an_engine_that_keeps_sessions_is_not_given_anothers(
    runs: LocalRuns, tmp_path: Path, crashed: bool
) -> None:
    """Claude's session is not the ACP agent's to go on in, nor after it refused the turn that
    a crash cut: its next turn is one of its own, given what was said before."""
    if crashed:
        await crashed_on("claude_agent_sdk", runs, tmp_path)
    else:
        async with on("claude_agent_sdk", runs, tmp_path, [("look", {})]) as agent:
            await agent.run(ASKED, user="ada", thread="t")
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as h:
        agent = h.wrap(fake(tmp_path, [{"text": "It is."}]), id="desk")
        if crashed:
            assert await h.worker([agent]).run_once()
        done = await agent.run("And now?", user="ada", thread="t")
        assert done.answer == "It is.", done.error
    record = recorded(tmp_path)
    assert [session["how"] for session in record["sessions"]] == ["new"]
    [prompt] = record["prompts"]
    assert ("book it" if crashed else ASKED) in prompt
    assert ("booked 5" if crashed else "140 units") in prompt


@pytest.mark.host_execution
async def test_a_session_no_engine_was_recorded_of_is_handed_on_as_it_was(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kept by an older release: the next turn is given the questions, not what was answered."""
    whole = Journal.dump
    with monkeypatch.context() as older:
        older.setattr(
            Journal, "dump", lambda j: {k: v for k, v in whole(j).items() if k != "engine"}
        )
        async with on("claude_agent_sdk", runs, tmp_path, [("look", {})]) as agent:
            await agent.run(ASKED, user="ada", thread="t")
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as h:
        agent = h.wrap(fake(tmp_path, [{"text": "It is."}]), id="desk")
        done = await agent.run("And now?", user="ada", thread="t")
        assert done.answer == "It is.", done.error
    [prompt] = recorded(tmp_path)["prompts"]
    assert ASKED in prompt and "140 units" not in prompt


@pytest.mark.parametrize("own", ["session", "conversation"])
async def test_a_store_of_the_users_own_holds_its_engines_turns_and_no_others(
    runs: LocalRuns, tmp_path: Path, own: str
) -> None:
    """An OpenAI Agents ``session`` or ``conversation_id`` is not replayed over: a turn in it is
    given the other engine's questions, never its steps; the other engine is given it all."""
    kept: dict[str, Any] = {"conversation_id": "conv_own"}
    if own == "session":
        kept = {"session": SQLiteSession("own", tmp_path / "own.db")}
    given: list[str] = []
    for n, engine in enumerate(["openai_agents", "function", "openai_agents"], 1):
        heard: list[Any] = []
        plan: list[Call] = [("count", {"n": n})]
        options = kept if engine == "openai_agents" else None
        async with on(
            engine, runs, tmp_path, plan, heard=heard, tools=[count], options=options
        ) as a:
            done = await a.run(f"question {n}", user="ada", thread="t")
        assert done.status is RunStatus.SUCCESS, done.error
        given.append(said(heard))
    assert "question 1" in given[1] and "1 counted" in given[1]
    assert "question 1" in given[2] and "question 2" in given[2] and "2 counted" not in given[2]
    assert ("1 counted" in given[2]) is (own == "session")  # the provider holds the other's


async def test_a_claude_turn_no_engine_was_recorded_of_costs_the_first_kimi_turn_its_steps(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kept by an older release, as that release would: the questions alone, for one turn."""
    whole = Journal.dump
    with monkeypatch.context() as older:
        older.setattr(
            Journal, "dump", lambda j: {k: v for k, v in whole(j).items() if k != "engine"}
        )
        async with on("claude_agent_sdk", runs, tmp_path, [("look", {})]) as agent:
            await agent.run(ASKED, user="ada", thread="t")
    seen = []
    for question in ("second", "third"):
        heard: list[Any] = []
        async with on("kimi", runs, tmp_path, [], heard=heard) as agent:
            assert (await agent.run(question, user="ada", thread="t")).status is RunStatus.SUCCESS
        assert ASKED in said(heard)
        seen.append("140 units" in said(heard))
    assert seen == [False, True]


@pytest.mark.parametrize(("before", "after"), PAIRS)
async def test_with_memory_on_the_next_turn_on_another_engine_sees_the_earlier_turn(
    runs: LocalRuns, tmp_path: Path, memory_service: FakeMemoryService, before: str, after: str
) -> None:
    async with on(before, runs, tmp_path, [("look", {})], memory=memory_service) as agent:
        first = await agent.run(ASKED, user="ada", thread="t")
        assert first.answer == "Done. 140 units", first.error
        await agent.harness.writes.drain()
    heard: list[Any] = []
    async with on(after, runs, tmp_path, [], heard=heard, memory=memory_service) as agent:
        second = await agent.run("And now?", user="ada", thread="t")
    assert second.status is RunStatus.SUCCESS, second.error
    assert ASKED in said(heard) and "Done. 140 units" in said(heard)


@pytest.mark.parametrize("after", ["function", "react", "claude_agent_sdk", "kimi"])
async def test_a_turn_that_ended_with_the_agent_handed_to_is_seen_on_another_engine(
    runs: LocalRuns, tmp_path: Path, after: str
) -> None:
    async with Harness(config=Settings(), runs=runs) as h:
        model = ScriptedModel([("transfer_to_billing", {}), "Billing here: order 77."])
        billing = OpenAIAgent(name="billing", model=model)
        desk = OpenAIAgent(name="desk", model=model, handoffs=[handoff(billing)])
        first = await h.wrap(desk, id="desk").run(ASKED, user="ada", thread="t")
        assert first.answer == "Billing here: order 77.", first.error
    heard: list[Any] = []
    async with on(after, runs, tmp_path, [], heard=heard) as agent:
        second = await agent.run("And now?", user="ada", thread="t")
    assert second.status is RunStatus.SUCCESS, second.error
    assert ASKED in said(heard) and "Billing here: order 77." in said(heard)


async def test_a_swarms_turn_that_ended_after_a_handoff_is_seen_on_another_engine(
    runs: LocalRuns,
) -> None:
    async with Harness(config=Settings(), runs=runs) as h:
        swarm, _, _ = team(h, [("transfer_to_billing", {})], ["Billing here."])
        first = await swarm.run(ASKED, user="ada", thread="t")
        assert first.answer == "Billing here.", first.error
    heard: list[Any] = []
    async with Harness(config=Settings(), runs=runs) as h:
        await h.wrap(_function([], heard), id="support").run("And now?", user="ada", thread="t")
    assert ASKED in said(heard) and "Billing here." in said(heard)


async def test_three_changes_in_one_chat_lose_no_turn(runs: LocalRuns, tmp_path: Path) -> None:
    questions: list[str] = []
    for n, engine in enumerate(["claude_agent_sdk", "react", "kimi", "openai_agents", "function"]):
        for turn in ("first", "second"):  # its own next turn too
            heard: list[Any] = []
            async with on(engine, runs, tmp_path, [], heard=heard) as agent:
                asked = f"question {n} {turn} {engine}"
                done = await agent.run(asked, user="ada", thread="t")
            assert done.status is RunStatus.SUCCESS, done.error
            assert [q for q in questions if q not in said(heard)] == [], engine
            questions.append(asked)
    heard = []
    async with on("claude_agent_sdk", runs, tmp_path, [], heard=heard) as agent:  # back again
        await agent.run("last", user="ada", thread="t")
    assert [q for q in questions if q not in said(heard)] == []


@pytest.mark.parametrize("after", FIVE)
async def test_a_chat_of_every_kind_of_turn_goes_on_on_another_engine(
    runs: LocalRuns, tmp_path: Path, after: str
) -> None:
    """Calls of a function's, an MCP server's and an OpenAPI document's tool, a sub-agent's
    answer, an approval given and one refused, a question answered, a turn that failed, one
    cancelled, a long result, a run refused for its engine and cancelled then."""
    doc = {
        "openapi": "3.1.0",
        "info": {"title": "Stock", "version": "1"},
        "servers": [{"url": "http://stock.test"}],
        "paths": {"/level": {"get": {"operationId": "level", "responses": {"200": {}}}}},
    }

    holding = asyncio.Event()

    async def chat(input: str, agent: Runtime) -> str:
        if input == "fail":
            raise RuntimeError("the depot is closed")
        if input == "hold":
            holding.set()
            await asyncio.sleep(60)
        if input == "ask":
            return f"you said {await agent.ask('Which depot?')}"
        if input == "child":
            return f"child: {(await helper.run('sub', user='ada')).answer}"
        if input == "long":
            return "row " * 3_000 + "the last row"
        name, _, value = input.partition(" ")
        args = (
            {"path": value}
            if name == "notes_box-read_note"
            else {"amount": 7}
            if name == "pay"
            else {}
        )
        return f"{input}: {await agent.tools.call(name, **args)}"

    async def help_out(input: str, agent: Runtime) -> str:
        return "the helper answers"

    notes = Path(__file__).parents[1] / "support" / "mcp_server.py"
    sources = [*TOOLS, mcp(stdio(sys.executable, str(notes))), openapi(doc)]
    with respx.mock(assert_all_mocked=False, assert_all_called=False) as router:
        router.get("http://stock.test/level").mock(return_value=httpx.Response(200, json={"n": 41}))
        async with Harness(config=Settings(), runs=runs) as h:
            helper = h.wrap(help_out, id="helper")
            agent = arm(h.wrap(chat, id="desk"), sources)

            async def asked(text: str) -> Any:
                return await agent.run(text, user="ada", thread="t")

            for text in ("notes_box-read_note tea", "level", "child", "long"):
                done = await asked(text)
                assert done.status is RunStatus.SUCCESS, done.error
            for text, decision, answer in (
                ("pay yes", "approve", None),
                ("pay no", "reject", None),
                ("ask", "answer", "Lyon"),
            ):
                waits = await asked(text)
                assert waits.status is RunStatus.PAUSED, waits
                await agent.resume(waits.run_id, decision, answer=answer, reviewer="ada")
            assert (await asked("fail")).status is RunStatus.ERROR
            held = asyncio.create_task(asked("hold"))
            await holding.wait()
            await agent.cancel(next(iter(agent.running)))
            assert (await held).status is RunStatus.CANCELLED
    other = "react" if after == "function" else "function"
    stuck = await paused_on(other, runs, tmp_path)
    heard: list[Any] = []
    async with on(after, runs, tmp_path, [], heard=heard) as agent:
        await refused(agent, runs, stuck)
        await agent.cancel(stuck)
        done = await agent.run("And now?", user="ada", thread="t")
    assert done.status is RunStatus.SUCCESS, done.error
    told = ["note at tea", "41", "the helper answers", "the last row", "paid 7", "pay no"]
    told += ["you said Lyon", "fail", "hold", "pay it"]
    assert [t for t in told if t not in said(heard)] == []
    assert paid == [7]


async def test_the_first_turn_of_a_new_chat_is_given_no_other_turn(
    runs: LocalRuns, tmp_path: Path
) -> None:
    async with on("claude_agent_sdk", runs, tmp_path, []) as agent:
        await agent.run(ASKED, user="ada", thread="t")
    heard: list[Any] = []
    async with on("kimi", runs, tmp_path, [], heard=heard) as agent:
        done = await agent.run("Hello", user="ada", thread="another")
    assert done.status is RunStatus.SUCCESS and ASKED not in said(heard)


async def test_a_long_chat_is_replayed_as_far_as_the_window_holds(
    runs: LocalRuns, tmp_path: Path
) -> None:
    async def talk(input: str, agent: Runtime) -> str:
        return "word " * 6_000

    async with Harness(config=Settings(), runs=runs) as h:
        agent = h.wrap(talk, id="desk")
        for n in range(30):
            await agent.run(f"question-{n:02d}", user="ada", thread="t")
    heard: list[Any] = []
    async with on("openai_agents", runs, tmp_path, [], heard=heard) as agent:
        await agent.run("And now?", user="ada", thread="t")
    kept = [n for n in range(30) if f"question-{n:02d}" in str(heard[0].inputs)]
    assert 0 < len(kept) < 30 and kept == list(range(30 - len(kept), 30))  # the newest, no gap


@pytest.mark.parametrize(("before", "after"), list(itertools.permutations(FIVE[1:], 2)))
async def test_a_large_kept_result_is_read_by_the_next_turn_on_another_engine(
    runs: LocalRuns, tmp_path: Path, before: str, after: str
) -> None:
    """A ``function`` is given a result whole, and reads none by a path: no model of its own."""
    async with on(before, runs, tmp_path, [("stock_list", {})], tools=[stock_list]) as agent:
        first = await agent.run("fetch it", user="ada", thread="t")
        assert first.status is RunStatus.SUCCESS, first.error
    query = ("query_result", {"file_path": PATH, "sql": SQL})
    async with on(after, runs, tmp_path, [query], tools=[stock_list]) as agent:
        second = await agent.run("count it", user="ada", thread="t")
    assert second.status is RunStatus.SUCCESS and str(COUNT) in second.answer, second


async def test_a_turn_sent_while_the_old_engine_answers_waits_and_sees_it(
    runs: LocalRuns, tmp_path: Path
) -> None:
    started, go = asyncio.Event(), asyncio.Event()

    async def slow(input: str, agent: Runtime) -> str:
        started.set()
        await go.wait()
        return "the old engine's answer"

    heard: list[Any] = []
    async with Harness(config=Settings(), runs=runs) as h:
        old = h.wrap(slow, id="desk")
        async with on("react", runs, tmp_path, [], heard=heard) as new:
            first = asyncio.create_task(old.run(ASKED, user="ada", thread="t"))
            await started.wait()
            second = asyncio.create_task(new.run("And now?", user="ada", thread="t"))
            await asyncio.sleep(0.1)
            assert not second.done()
            go.set()
            assert (await first).status is (await second).status is RunStatus.SUCCESS
    assert "the old engine's answer" in said(heard)


# --------------------------------------------------------------------------- paused
@pytest.mark.parametrize(("before", "after"), PAIRS)
async def test_a_paused_run_is_refused_on_another_engine_and_goes_on_on_its_own(
    runs: LocalRuns, tmp_path: Path, before: str, after: str
) -> None:
    run_id = await paused_on(before, runs, tmp_path)
    async with on(after, runs, tmp_path, PAY) as agent:
        why = await refused(agent, runs, run_id)
    assert paid == []
    async with on(before, runs, tmp_path, PAY) as agent:  # changed back
        done = await agent.resume(run_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS and done.answer == "Done. paid 5", done.error
    assert paid == [5]
    names = {"react": "langgraph", "kimi": "acp"}
    assert f"on the engine {names.get(before, before)}," in why
    assert f"is on {names.get(after, after)} now" in why


async def test_a_run_refused_by_a_second_engine_is_refused_by_a_third(
    runs: LocalRuns, tmp_path: Path
) -> None:
    run_id = await paused_on("function", runs, tmp_path)
    for engine in ("openai_agents", "react"):
        async with on(engine, runs, tmp_path, PAY) as agent:
            assert "on the engine function," in await refused(agent, runs, run_id)


async def test_an_answer_sent_twice_and_at_once_is_refused_each_time_and_logged_once(
    runs: LocalRuns, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run_id = await paused_on("function", runs, tmp_path)
    async with on("react", runs, tmp_path, PAY) as agent:
        with caplog.at_level(logging.WARNING, logger="trellis"):
            await refused(agent, runs, run_id)
        told = [m for m in caplog.messages if "on the engine" in m]
        assert len(told) == 1 and told[0].startswith(f"run {run_id}: its answer is not taken")
        await refused(agent, runs, run_id, "reject")
        before = await record_of(runs, run_id)
        answers = [agent.resume(run_id, "approve", reviewer="ada") for _ in range(5)]
        found = await asyncio.gather(*answers, return_exceptions=True)
        assert [type(f) for f in found] == [EngineChanged] * 5
        assert await record_of(runs, run_id) == before


@pytest.mark.parametrize("how", ["cancel", "answer"])
async def test_a_refused_run_is_cancelled_and_takes_no_answer_then(
    runs: LocalRuns, tmp_path: Path, how: str
) -> None:
    run_id = await paused_on("react", runs, tmp_path)
    async with on("openai_agents", runs, tmp_path, PAY) as agent:
        await refused(agent, runs, run_id)
        if how == "cancel":
            assert (await agent.cancel(run_id, reason="moved")).status is RunStatus.CANCELLED
        else:  # the person's own cancel
            done = await agent.resume(run_id, "cancel", reviewer="ada")
            assert done.status is RunStatus.CANCELLED
        with pytest.raises(Exception, match="is CANCELLED, not paused"):
            await agent.resume(run_id, "approve", reviewer="ada")
    assert paid == []


async def test_a_refused_question_past_its_deadline_ends_as_any_does(runs: LocalRuns) -> None:
    async def asks(input: str, agent: Runtime) -> str:
        soon = datetime.now(UTC) + timedelta(milliseconds=300)
        return str(await agent.ask("Which?", deadline=soon))

    async with Harness(config=Settings(), runs=runs) as h:
        run_id = (await h.wrap(asks, id="desk").run("go", user="ada")).run_id
    async with Harness(config=Settings(), runs=runs) as h:
        agent = h.wrap(ReAct("You work.", ScriptedChat([])), id="desk")
        with pytest.raises(EngineChanged):
            await agent.resume(run_id, "answer", answer="a", reviewer="ada")
        await asyncio.sleep(0.35)
        assert await runs.claim("w", ["desk"]) is None
    ended = await record_of(runs, run_id)
    assert ended.status is RunStatus.TIMEOUT and ended.error is not None
    assert ended.error.code == "interrupt_deadline"


async def test_a_run_waiting_on_several_answers_is_refused_whole(
    runs: LocalRuns, tmp_path: Path
) -> None:
    @tool(side_effects="read")
    async def which() -> str:
        """Ask which one."""
        runtime = current()
        assert runtime is not None
        return str(await runtime.ask("Which one?"))

    two: list[Call] = [("pay", {"amount": 5}), ("pay", {"amount": 6})]
    asks: list[Call] = [*PAY, ("which", {})]
    for calls, both in ((two, [5, 6]), (asks, [5])):
        model = ScriptedChat([calls, "all done"])
        async with Harness(config=Settings(), runs=runs) as h:
            agent = arm(h.wrap(ReAct("You work.", model), id="desk"), [pay, which])
            paused = await agent.run("both", user="ada")
            assert paused.status is RunStatus.PAUSED
        async with on("function", runs, tmp_path, PAY) as agent:
            await refused(agent, runs, paused.run_id)
        assert paid == []
        async with Harness(config=Settings(), runs=runs) as h:
            agent = arm(h.wrap(ReAct("You work.", model), id="desk"), [pay, which])
            while paused.status is RunStatus.PAUSED:
                assert paused.interrupt is not None
                approval = paused.interrupt.tool_call is not None
                given = ("approve", None) if approval else ("answer", "this")
                paused = await agent.resume(
                    paused.run_id, given[0], answer=given[1], reviewer="ada"
                )
        assert paused.answer == "all done" and sorted(paid) == both
        paid.clear()


async def test_a_run_paused_in_a_swarms_member_or_after_a_handoff_is_refused(
    runs: LocalRuns, tmp_path: Path
) -> None:
    async with Harness(config=Settings(), runs=runs) as h:
        swarm, _, _ = team(h, [("transfer_to_billing", {})], [("refund", {"order": "o1"})])
        member = await swarm.run("refund o1", user="ada", thread="s")
        model = ScriptedModel([("transfer_to_billing", {}), ("pay", {"amount": 5})])
        billing = OpenAIAgent(
            name="billing", model=model, tools=await native_tools(h, pay, framework="openai_agents")
        )
        desk = OpenAIAgent(name="desk", model=model, handoffs=[handoff(billing)])
        handed = await arm(h.wrap(desk, id="desk"), TOOLS).run("pay", user="ada", thread="h")
    assert member.status is handed.status is RunStatus.PAUSED, (member, handed)
    async with Harness(config=Settings(), runs=runs) as h:
        for run, ident in ((member, "support"), (handed, "desk")):
            await refused(h.wrap(_function(PAY, []), id=ident), runs, run.run_id)
    assert paid == []


# --------------------------------------------------------------------------- sub-agents
def _family(h: Harness, lead: Any, child: Any) -> Any:
    """``lead`` calls ``middle``, which calls ``child``, whose call asks a person."""

    async def middle(input: str, agent: Runtime) -> str:
        return str((await kid.run("pay", user="ada")).answer)

    async def leads(input: str, agent: Runtime) -> str:
        return str((await mid.run("go", user="ada")).answer)

    kid = arm(h.wrap(child, id="child"), TOOLS)
    mid = h.wrap(middle, id="middle")
    return h.wrap(leads if lead is None else lead, id="lead")


@pytest.mark.parametrize("changed", ["lead", "child", "neither"])
async def test_a_question_asked_through_a_parent_is_refused_when_either_changed(
    runs: LocalRuns, changed: str
) -> None:
    """The child's engine is its own: the parent's answer is its child's, two runs down."""

    def react() -> Any:
        return ReAct("You pay.", ScriptedChat([("pay", {"amount": 5}), "paid it"]))

    async with Harness(config=Settings(), runs=runs) as h:
        paused = await _family(h, None, _function(PAY, [])).run("go", user="ada")
        assert paused.status is RunStatus.PAUSED, paused
    if changed != "neither":
        async with Harness(config=Settings(), runs=runs) as h:
            kid = react() if changed == "child" else _function(PAY, [])
            lead = _family(h, react() if changed == "lead" else None, kid)
            assert f"with agent {changed} on" in await refused(lead, runs, paused.run_id)
        assert paid == []
    async with Harness(config=Settings(), runs=runs) as h:
        lead = _family(h, None, _function(PAY, []))
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.answer == "Done. paid 5" and paid == [5]


@pytest.mark.usefixtures("writes_unasked")
async def test_a_family_cut_by_a_crash_ends_refused_on_its_childs_new_engine(
    runs: LocalRuns,
) -> None:
    crashes[:] = [Crash()]
    plan: list[Call] = [("book", {"amount": 5}), ("look", {})]
    heard: list[Any] = []

    def lead(h: Harness, child: Any) -> Any:
        async def leads(input: str, agent: Runtime) -> str:
            result = await kid.run("book", user="ada")
            return result.error.code if result.error is not None else str(result.answer)

        kid = arm(h.wrap(child, id="child"), TOOLS)
        return h.wrap(leads, id="lead")

    async with Harness(config=Settings(), runs=runs) as h:
        agent = lead(h, _function(plan, heard))
        handle = await agent.start("go", user="ada")
        claimed = await runs.claim("dying", ["lead"])
        assert claimed is not None
        with pytest.raises(Crash):
            await agent.execute(
                Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
            )
    runs._leases[handle.id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
    async with Harness(config=Settings(), runs=runs) as h:
        model = ScriptedChat([("book", {"amount": 5}), "booked it"])
        assert await h.worker([lead(h, ReAct("You book.", model))]).run_once()
    ended = await record_of(runs, handle.id)
    assert ended.error is not None and ended.error.code == "ENGINE_CHANGED"
    assert [s.status.final async for s in runs.iterate()] == [True, True]
    assert paid == [5] and model.requests == []


@pytest.mark.usefixtures("writes_unasked")
async def test_a_child_whose_spending_alone_was_saved_is_refused_on_its_new_engine(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last whole save of its parent's journal is from before it began."""

    def lead(h: Harness, model: ScriptedChat) -> Any:
        async def leads(input: str, agent: Runtime) -> str:
            await agent.tools.call("book", amount=5)
            result = await kid.run("look", user="ada")
            return result.error.code if result.error is not None else str(result.answer)

        kid = arm(h.wrap(ReAct("You look.", model), id="child"), TOOLS)
        return arm(h.wrap(leads, id="lead"), TOOLS)

    async with Harness(config=Settings(), runs=runs) as h:
        agent = lead(h, ScriptedChat([("look", {}), "140"]))
        handle = await agent.start("go", user="ada")
        claimed = await runs.claim("dying", ["lead"])
        assert claimed is not None
        crashes[:] = [Crash()]
        with contextlib.suppress(BaseException):
            await agent.execute(
                Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
            )
    runs._leases[handle.id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
    record = await record_of(runs, handle.id)
    saved = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
    [child] = saved.children.values()
    assert child.spent and not child.trajectory and saved.engines is None
    async with Harness(config=Settings(), runs=runs) as h:
        model = ScriptedChat([("look", {}), "140"])
        agent = lead(h, model)
        monkeypatch.setattr(h.agents["child"].adapter, "name", "another")
        assert await h.worker([agent]).run_once()
    assert (await record_of(runs, handle.id)).output == "ENGINE_CHANGED"
    assert paid == [5] and model.requests == []


# --------------------------------------------------------------------------- crashed, queued
@pytest.mark.usefixtures("writes_unasked")
@pytest.mark.parametrize(("before", "after"), PAIRS)
async def test_a_run_cut_by_a_crash_ends_refused_on_another_engine_and_runs_nothing_again(
    runs: LocalRuns, tmp_path: Path, before: str, after: str
) -> None:
    run_id = await crashed_on(before, runs, tmp_path)
    heard: list[Any] = []
    async with on(after, runs, tmp_path, [("book", {"amount": 5})], heard=heard) as agent:
        worker = agent.harness.worker([agent])
        assert await worker.run_once() is True
        ended = await record_of(runs, run_id)
        assert ended.status is RunStatus.ERROR and ended.error is not None, ended
        assert ended.error.code == "ENGINE_CHANGED" and not ended.error.retryable
        assert await worker.run_once() is False and ended.attempt == 2  # not queued again
        assert paid == [5]
        # the conversation goes on on the new engine, in no session of the old one's: it is given
        # what the turn did, which one in a session its engine keeps is not
        done = await agent.run("And now?", user="ada", thread="t")
        assert done.status is RunStatus.SUCCESS, done.error
        assert "book it" in said(heard) and 'returned "booked 5"' in said(heard).replace("\\", "")


@pytest.mark.usefixtures("writes_unasked")
async def test_a_worker_still_on_the_old_engine_takes_the_run_over(
    runs: LocalRuns, tmp_path: Path
) -> None:
    run_id = await crashed_on("function", runs, tmp_path)
    plan: list[Call] = [("book", {"amount": 5}), ("look", {})]
    async with (
        on("function", runs, tmp_path, plan) as old,
        on("react", runs, tmp_path, plan) as new,
    ):
        assert await old.harness.worker([old]).run_once() is True
        assert await new.harness.worker([new]).run_once() is False
    ended = await record_of(runs, run_id)
    assert ended.status is RunStatus.SUCCESS and paid == [5]


async def test_an_answer_the_old_engine_took_ends_refused_on_a_new_worker(
    runs: LocalRuns, tmp_path: Path, spans: Any, caplog: pytest.LogCaptureFixture
) -> None:
    async with on("function", runs, tmp_path, PAY) as old:
        handle = await old.start("pay it", user="ada", thread="t")
        assert await old.harness.worker([old]).run_once()
        queued = await old.resume(handle.id, "approve", reviewer="ada")
        assert queued.status is RunStatus.QUEUED
    spans.clear()
    caplog.clear()
    async with on("react", runs, tmp_path, PAY) as new:
        with caplog.at_level(logging.WARNING, logger="trellis"):
            assert await new.harness.worker([new]).run_once()
    ended = await record_of(runs, handle.id)
    assert ended.status is RunStatus.ERROR and paid == []
    assert ended.error is not None and ended.error.code == "ENGINE_CHANGED"
    assert len([r for r in caplog.records if "began with agent" in r.getMessage()]) == 1
    [span] = [s for s in spans.get_finished_spans() if s.name.startswith("invoke_agent")]
    assert span.status.status_code.name == "ERROR"
    assert "began with agent" in (span.status.description or "")


@pytest.mark.usefixtures("writes_unasked")
async def test_a_run_whose_worker_died_inside_its_first_write_is_refused(
    runs: LocalRuns, tmp_path: Path
) -> None:
    """The write is recorded, the run's engine with it, before it is made."""

    @tool(side_effects="write")
    def send(amount: int) -> str:
        """Send an amount."""
        paid.append(amount)
        raise Crash

    async with on("function", runs, tmp_path, [("send", {"amount": 5})], tools=[send]) as old:
        handle = await old.start("send it", user="ada")
        claimed = await runs.claim("dying", ["desk"])
        assert claimed is not None
        with pytest.raises(Crash):
            await old.execute(
                Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
            )
    runs._leases[handle.id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
    async with on("react", runs, tmp_path, [("send", {"amount": 5})], tools=[send]) as new:
        assert await new.harness.worker([new]).run_once()
    ended = await record_of(runs, handle.id)
    assert ended.error is not None and ended.error.code == "ENGINE_CHANGED"
    assert paid == [5]


async def test_a_run_whose_worker_died_before_its_first_save_starts_again_on_the_new_engine(
    runs: LocalRuns, tmp_path: Path
) -> None:
    """Nothing is recorded of it, its engine neither: it was in its first read."""
    crashes[:] = [Crash()]
    async with on("function", runs, tmp_path, [("look", {})]) as old:
        handle = await old.start("go", user="ada")
        claimed = await runs.claim("dying", ["desk"])
        assert claimed is not None
        with pytest.raises(Crash):
            await old.execute(
                Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
            )
    runs._leases[handle.id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
    assert not (await record_of(runs, handle.id)).checkpoint
    async with on("react", runs, tmp_path, [("look", {})]) as new:
        assert await new.harness.worker([new]).run_once()
    ended = await record_of(runs, handle.id)
    assert (ended.status, ended.output, ended.attempt) == (RunStatus.SUCCESS, "Done. 140 units", 2)


async def test_a_queued_run_not_begun_runs_on_the_new_engine(
    runs: LocalRuns, tmp_path: Path
) -> None:
    async with on("function", runs, tmp_path, []) as old:
        handle = await old.start("go", user="ada")
    async with on("react", runs, tmp_path, [("look", {})]) as new:
        assert await new.harness.worker([new]).run_once()
    assert (await record_of(runs, handle.id)).output == "Done. 140 units"


async def test_a_schedules_paused_run_is_refused_and_its_next_runs_on_the_new_engine(
    runs: LocalRuns, tmp_path: Path
) -> None:
    async with on("function", runs, tmp_path, PAY) as old:
        spec = ScheduleSpec(
            tenant_id="default", agent_id="desk", name="n", cadence="0 9 * * *",
            on_behalf_of="ada", input="pay it",
        )  # fmt: skip
        schedule = await runs.schedules.create(spec)
        fired = await runs.schedules.fire(schedule.schedule_id)
        assert await old.harness.worker([old]).run_once()
    async with on("react", runs, tmp_path, [("look", {})]) as new:
        await refused(new, runs, fired.run_id)
        after = await runs.schedules.fire(schedule.schedule_id)
        assert await new.harness.worker([new]).run_once()
    assert (await record_of(runs, after.run_id)).output == "Done. 140 units"
    assert paid == []


@pytest.mark.usefixtures("writes_unasked")
async def test_a_schedules_run_cut_by_a_crash_ends_refused_and_its_next_runs_on_the_new_engine(
    runs: LocalRuns, tmp_path: Path
) -> None:
    crashes[:] = [Crash()]
    async with on("react", runs, tmp_path, [("book", {"amount": 5}), ("look", {})]) as old:
        spec = ScheduleSpec(
            tenant_id="default", agent_id="desk", name="n", cadence="0 9 * * *",
            on_behalf_of="ada", input="book it",
        )  # fmt: skip
        schedule = await runs.schedules.create(spec)
        fired = await runs.schedules.fire(schedule.schedule_id)
        claimed = await runs.claim("dying", ["desk"])
        assert claimed is not None and claimed.run.run_id == fired.run_id
        with contextlib.suppress(BaseException):  # the crash, as the engine passes it on
            await old.execute(
                Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
            )
    crashes.clear()
    runs._leases[fired.run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
    async with on("function", runs, tmp_path, [("look", {})]) as new:
        worker = new.harness.worker([new])
        assert await worker.run_once() is True
        ended = await record_of(runs, fired.run_id)
        assert ended.status is RunStatus.ERROR and ended.error is not None, ended
        assert ended.error.code == "ENGINE_CHANGED" and paid == [5]
        after = await runs.schedules.fire(schedule.schedule_id)
        assert await worker.run_once() is True
    assert (await record_of(runs, after.run_id)).output == "Done. 140 units"


# --------------------------------------------------------------------------- what is recorded
async def test_a_rewound_run_begins_on_the_engine_that_rewinds_it(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new run, though of a run no engine is recorded of (it began on an older release)."""
    whole = Journal.dump
    with monkeypatch.context() as older:
        older.setattr(
            Journal, "dump", lambda j: {k: v for k, v in whole(j).items() if k != "engine"}
        )
        run_id = await paused_on("react", runs, tmp_path)
    async with on("react", runs, tmp_path, PAY) as agent:
        states = [state async for state in agent.checkpoints(run_id, reader="ada")]
        first = states[-1].config["configurable"]["checkpoint_id"]
        rewound = await agent.rewind(run_id, first, reviewer="ada")
        assert rewound.status is RunStatus.PAUSED, rewound.error
    async with on("function", runs, tmp_path, PAY) as agent:
        assert "on the engine langgraph," in await refused(agent, runs, rewound.run_id)


@pytest.mark.parametrize(
    ("engine", "options"),
    [
        ("react", {"recursion_limit": 77}),
        ("openai_agents", {"max_turns": 7}),
        ("claude_agent_sdk", {"max_turns": 7}),
        ("kimi", {"env": {"KIMI_TWO": "2"}}),
    ],
)
async def test_other_framework_options_are_no_engine_change(
    runs: LocalRuns, tmp_path: Path, engine: str, options: dict[str, Any]
) -> None:
    run_id = await paused_on(engine, runs, tmp_path)
    async with on(engine, runs, tmp_path, PAY, options=options) as agent:
        done = await agent.resume(run_id, "approve", reviewer="ada")
    assert done.answer == "Done. paid 5" and paid == [5], done.error


@pytest.mark.parametrize("after", ["openai_agents", "function"])
async def test_a_run_with_no_engine_recorded_goes_on_as_before(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after: str
) -> None:
    """Begun on an older release: the journal answers on the new engine, the call made once."""
    whole = Journal.dump
    with monkeypatch.context() as older:
        older.setattr(
            Journal, "dump", lambda j: {k: v for k, v in whole(j).items() if k != "engine"}
        )
        run_id = await paused_on("function", runs, tmp_path)
    async with on(after, runs, tmp_path, PAY) as agent:
        done = await agent.resume(run_id, "approve", reviewer="ada")
    assert done.answer == "Done. paid 5" and paid == [5]


async def test_a_run_with_no_engine_recorded_takes_its_later_answers_too(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Begun on an older release, it asks again on this one: still none is recorded."""
    two: list[Call] = [("pay", {"amount": 5}), ("pay", {"amount": 6})]
    whole = Journal.dump
    with monkeypatch.context() as older:
        older.setattr(
            Journal, "dump", lambda j: {k: v for k, v in whole(j).items() if k != "engine"}
        )
        async with on("function", runs, tmp_path, two) as agent:
            run_id = (await agent.run("pay both", user="ada")).run_id
    async with on("function", runs, tmp_path, two) as agent:
        again = await agent.resume(run_id, "approve", reviewer="ada")
        assert again.status is RunStatus.PAUSED and paid == [5], again
    async with on("react", runs, tmp_path, two) as agent:
        done = await agent.resume(run_id, "approve", reviewer="ada")
    assert done.answer == "Done. paid 6" and paid == [5, 6], done.error


async def test_a_run_of_an_engine_there_is_no_more_is_refused(
    runs: LocalRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as older:
        older.setattr(FunctionAdapter, "name", "retired")
        run_id = await paused_on("function", runs, tmp_path)
    async with on("function", runs, tmp_path, PAY) as agent:
        assert "on the engine retired," in await refused(agent, runs, run_id)
        assert (await agent.cancel(run_id)).status is RunStatus.CANCELLED


GRAPHS: Final = ("react", "langgraph", "middleware", "graph", "deepagents", "react-deep")
#: those of them the harness gives a checkpointer
OWN_THREADS: Final = ("react", "middleware", "react-deep")


@pytest.mark.usefixtures("writes_unasked")
@pytest.mark.parametrize(
    ("before", "after"),
    [
        *itertools.permutations(GRAPHS, 2),
        ("openai_agents", "openai-sandbox"),
        ("openai-sandbox", "openai_agents"),
        ("openai_agents", "session"),
        ("session", "openai_agents"),
        ("openai_agents", "conversation"),
        ("conversation", "openai_agents"),
    ],
)
async def test_another_shape_on_one_engine_is_no_engine_change(
    runs: LocalRuns, tmp_path: Path, before: str, after: str
) -> None:
    def shape(name: str) -> tuple[str, dict[str, Any]]:
        if name == "conversation":
            return "openai_agents", {"conversation_id": "conv_own"}
        own = {"session": SQLiteSession("own", tmp_path / "own.db")}
        return ("openai_agents", own) if name == "session" else (name, {})

    engine, options = shape(before)
    async with on(engine, runs, tmp_path, PAY, options=options) as agent:
        paused = await agent.run("pay it", user="ada", thread="t")
        assert paused.status is RunStatus.PAUSED, paused
    engine, options = shape(after)
    async with on(engine, runs, tmp_path, PAY, options=options) as agent:
        if before in OWN_THREADS and after not in OWN_THREADS:
            # a graph with no checkpointer of its own holds no thread to go on in: as ever
            with pytest.raises(ValueError, match="No checkpointer set"):
                await agent.resume(paused.run_id, "approve", reviewer="ada")
            assert paid == []
            return
        done = await agent.resume(paused.run_id, "approve", reviewer="ada")
    assert done.answer == "Done. paid 5" and paid == [5], done.error


# --------------------------------------------------------------------------- the surfaces
async def test_the_chat_surface_says_the_code_and_the_run_still_waits(
    runs: LocalRuns, tmp_path: Path
) -> None:
    run_id = await paused_on("function", runs, tmp_path)
    awaiting = (await record_of(runs, run_id)).awaiting
    assert awaiting is not None
    app = FastAPI()
    async with on("react", runs, tmp_path, PAY) as agent:
        agent.serve_chat(app, identity=lambda request: "ada")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://agui") as http:
            resume = [{"interruptId": awaiting.interrupt_id, "payload": True}]
            body = {"threadId": "t", "messages": [], "resume": resume}
            told = (await http.post("/agui/run", json=body)).text
    assert "ENGINE_CHANGED" in told and "RUN_ERROR" in told
    assert (await record_of(runs, run_id)).status is RunStatus.PAUSED and paid == []


async def test_an_a2a_task_refused_for_its_engine_still_takes_an_answer(runs: LocalRuns) -> None:
    async def asks(input: str, agent: Runtime) -> str:
        return f"to {await agent.ask('Which region?')}"

    served = (asks, ReAct("You work.", ScriptedChat([])), asks)
    task_id, told = "", []
    for target in served:
        async with Harness(config=Settings(), runs=runs) as h:
            app = FastAPI()
            h.wrap(target, id="greeter").serve_a2a(app, URL)
            async with asgi(app) as http:
                context = None if not task_id else told[0][1]
                got = await send(
                    await connect(http), "eu", task_id=task_id, context_id=context, user="u1"
                )
                task_id = task_id or task_id_of(got)
                told.append((got, got[0].task.context_id or context))
    asked, refusal, done = (got for got, _ in told)
    assert states(asked)[-1] == states(refusal)[-1]  # it needs input still
    assert any("ENGINE_CHANGED" in text for text in status_texts(refusal))
    assert (await record_of(runs, task_id)).output == "to eu", done
