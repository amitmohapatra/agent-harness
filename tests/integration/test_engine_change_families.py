"""An answer is handed on: to a sub-agent's run its question came from, at any depth, to the
runs beside it that go on with it, and to a background task's. It is refused, before anything is
recorded of it, when any of them began on another engine than its agent is on now
(``pipeline.engine_changed``); each run then waits as it did, is cancelled as any is, and goes on
once the engine is the one it began on again. A family whose engines did not change is answered
as ever, with not one read of the run store more."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tests.integration.test_react_async_subagent import Model
from tests.integration.test_react_background import PUBLISH, USER, _busy, chatted, publish, until
from tests.support.arm import arm
from tests.support.models import ScriptedChat
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.contracts import HarnessError, RunRecord, RunStatus
from trellis.harness import background
from trellis.harness import runtime as runtime_module
from trellis.harness.journal import EngineChanged, Journal
from trellis.harness.runs import LocalArtifacts, LocalRuns
from trellis.memory import KeyInfo
from trellis.runs import Job

paid: list[int] = []
steps: list[int] = []
gate: list[asyncio.Event] = []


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
def rows(n: int) -> str:
    """More rows than a model is shown."""
    return json.dumps([{"sku": f"S{i}", "n": n} for i in range(6000)])


@tool(side_effects="read")
async def step(n: int) -> str:
    """A step of a longer piece of work: the second waits."""
    steps.append(n)
    if n == 2:
        await gate[-1].wait()
    return f"step {n}"


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    paid.clear()
    steps.clear()
    gate[:] = [asyncio.Event()]
    yield
    for event in gate:
        event.set()


def another_server() -> None:
    """A step waits no more, but for the one the first server's worker is in still."""
    gate.append(asyncio.Event())
    gate[-1].set()


@pytest.fixture
def runs() -> LocalRuns:
    return LocalRuns()


# --------------------------------------------------------------------------- the engines
def pays(amount: int = 5) -> Any:
    """An agent on the engine ``function``: it pays, which a person approves."""

    async def follow(input: Any, agent: Runtime) -> str:
        return str(await agent.tools.call("pay", amount=amount))

    return follow


def works() -> Any:
    async def follow(input: Any, agent: Runtime) -> str:
        return " ".join([str(await agent.tools.call("step", n=n)) for n in (1, 2, 3)])

    return follow


def react(*turns: Any) -> Any:
    """The same agent on another engine, ``langgraph``."""
    return ReAct("You work.", ScriptedChat(list(turns) or [("pay", {"amount": 5}), "paid it"]))


def middle(kid: Any) -> Any:
    async def follow(input: str, agent: Runtime) -> str:
        return str((await kid.run("go", user="ada")).answer)

    return follow


type Server = Callable[..., contextlib.AbstractAsyncContextManager[Any]]


@contextlib.asynccontextmanager
async def deep(runs: LocalRuns, **changed: Any) -> AsyncIterator[Any]:
    """``lead`` calls ``middle``, which calls ``child``, which pays: ``changed`` ones on
    another engine, on a server of their own."""
    async with Harness(config=Settings(), runs=runs) as h:
        kid = arm(h.wrap(changed.get("child") or pays(), id="child"), [pay])
        mid = h.wrap(changed.get("middle") or middle(kid), id="middle")
        yield h.wrap(changed.get("lead") or middle(mid), id="lead")


@contextlib.asynccontextmanager
async def beside(
    runs: LocalRuns,
    *,
    inside: bool = False,
    all_of: bool = False,
    other: Any = None,
    **changed: Any,
) -> AsyncIterator[Any]:
    """``lead`` calls ``asks``, which pays, and ``other`` at once; ``inside``: one run further
    down, ``middle`` does; ``all_of``: a question of one does not cut the other's call."""
    async with Harness(config=Settings(), runs=runs) as h:
        first = arm(h.wrap(changed.get("asks") or pays(), id="asks"), [pay])
        second = arm(h.wrap(changed.get("other") or other or works(), id="other"), [pay, step])

        async def both(input: str, agent: Runtime) -> str:
            calls = first.run("go", user="ada"), second.run("go", user="ada")
            done: Any = await asyncio.gather(*calls, return_exceptions=all_of)
            return " | ".join(str(d.answer) for d in done)

        if inside:
            yield h.wrap(middle(h.wrap(both, id="middle")), id="lead")
        else:
            yield h.wrap(both, id="lead")


# --------------------------------------------------------------------------- what is asked
async def record_of(runs: LocalRuns, run_id: str) -> RunRecord:
    record = await runs.get(run_id)
    assert record is not None
    return record


async def saved_of(runs: LocalRuns, run_id: str) -> Journal:
    record = await record_of(runs, run_id)
    return await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)


def everything(runs: LocalRuns) -> tuple[Any, ...]:
    """All the run store holds of its runs: their records, answers and payloads."""
    objects = sorted(p for p in runs._payload_root.rglob("*") if p.is_file())
    return dict(runs._runs), {k: list(v) for k, v in runs._resolutions.items()}, objects


async def refused(agent: Any, runs: LocalRuns, run_id: str, *, who: str) -> None:
    """The answer refused for ``who``'s engine: not one thing changed in the run store."""
    before = everything(runs)
    for decision in ("approve", "reject"):
        with pytest.raises(EngineChanged, match=f"with agent {who} on the engine"):
            await agent.resume(run_id, decision, reviewer="ada")
    assert everything(runs) == before
    assert (await record_of(runs, run_id)).status is RunStatus.PAUSED


def asked_about(result: Any) -> Any:
    """The arguments of the call a run waits for an approval of."""
    return result.interrupt.tool_call.args


async def open_runs(runs: LocalRuns) -> dict[str, str]:
    return {s.agent_id: s.status.value async for s in runs.iterate() if not s.status.final}


async def cancelled_whole(agent: Any, runs: LocalRuns, run_id: str) -> None:
    done = await agent.resume(run_id, "cancel", reviewer="ada")
    assert done.status is RunStatus.CANCELLED
    assert await open_runs(runs) == {}


async def crashes(
    agent: Any, runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, *, after: int
) -> str:
    """A run of ``agent`` whose worker died once ``after`` runs of its family had paused."""
    handle = await agent.start("go", user="ada")
    await dies_at_work(agent, runs, monkeypatch, after=after)
    assert (await record_of(runs, handle.id)).status is RunStatus.RUNNING
    return str(handle.id)


async def dies_at_work(
    agent: Any, runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, *, after: int
) -> None:
    """The next run of ``agent`` claimed by a worker that dies so."""
    pause, count = LocalRuns.pause, iter(range(100))

    async def dies(self: LocalRuns, *args: Any, **kwargs: Any) -> Any:
        if next(count) == after:
            raise Crash
        return await pause(self, *args, **kwargs)

    claimed = await runs.claim("dying", ["lead"])
    assert claimed is not None
    with monkeypatch.context() as died:
        died.setattr(LocalRuns, "pause", dies)
        with contextlib.suppress(BaseException):  # as the engine passes the crash on
            await agent.execute(
                Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
            )
    runs._leases[claimed.run.run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))


async def cut_at_work(agent: Any, runs: LocalRuns, monkeypatch: pytest.MonkeyPatch) -> str:
    """A run of ``agent`` whose worker died while a run of its family waited in its step 2."""
    run_id = str((await agent.start("go", user="ada")).id)
    await dies_in_step_2(agent, runs, monkeypatch, lambda saved: saved.children)
    return run_id


async def dies_in_step_2(
    agent: Any, runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, saved: Callable[[Journal], Any]
) -> None:
    """The next run of ``agent`` claimed by a worker that dies so, once that is ``saved``."""

    async def cut(*args: Any, **kwargs: Any) -> Any:
        raise Crash

    async def at_work() -> bool:
        return 2 in steps and bool(saved(await saved_of(runs, run_id)))

    claimed = await runs.claim("dying", [agent.id])
    assert claimed is not None
    run_id = claimed.run.run_id
    job = Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
    working = asyncio.ensure_future(agent.execute(job))
    await until(at_work)
    with monkeypatch.context() as died:
        for write in ("heartbeat", "finish", "pause"):
            died.setattr(LocalRuns, write, cut)
        working.cancel()
        with contextlib.suppress(BaseException):
            await working
    runs._leases[run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))


@contextlib.contextmanager
def an_older_release(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """What is saved meanwhile names no engine."""
    whole, begun = Journal.dump, background._started

    def unnamed(dumped: dict[str, Any]) -> dict[str, Any]:  # nor do its copies of its sub-agents'
        kept = {k: v for k, v in dumped.items() if k not in ("engine", "engines")}
        if "children" in kept:
            kept["children"] = {run: unnamed(child) for run, child in kept["children"].items()}
        return kept

    async def started_(*args: Any, **kwargs: Any) -> RunRecord:
        record = await begun(*args, **kwargs)
        record.metadata[background.BACKGROUND].pop(background.ENGINES)
        return record

    with monkeypatch.context() as older:
        older.setattr(Journal, "dump", lambda journal: unnamed(whole(journal)))
        older.setattr(background, "_started", started_)
        yield


# --------------------------------------------------------------------------- paused, in a line
@pytest.mark.parametrize("who", ["child", "middle", "lead"])
async def test_an_answer_for_a_run_two_down_is_refused_when_any_on_the_way_changed(
    runs: LocalRuns, who: str
) -> None:
    async with deep(runs) as lead:
        paused = await lead.run("go", user="ada")
    async with deep(runs, **{who: react()}) as lead:
        await refused(lead, runs, paused.run_id, who=who)
    assert await open_runs(runs) == {"lead": "PAUSED", "middle": "PAUSED", "child": "PAUSED"}
    async with deep(runs) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.answer == "paid 5" and paid == [5]


@pytest.mark.parametrize("who", ["child", "middle", "lead"])
async def test_a_family_refused_is_cancelled_whole(runs: LocalRuns, who: str) -> None:
    async with deep(runs) as lead:
        paused = await lead.run("go", user="ada")
    async with deep(runs, **{who: react()}) as lead:
        await cancelled_whole(lead, runs, paused.run_id)
    assert paid == []


@pytest.mark.parametrize(("after", "who"), [(1, "child"), (2, "child"), (2, "middle")])
async def test_a_worker_that_died_between_two_pauses_costs_no_answer(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, after: int, who: str
) -> None:
    """``after`` of the three runs had paused as it died; the next worker finds them so, asks
    again, and then the engine changes."""
    async with deep(runs) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=after)
        assert await lead.harness.worker([lead]).run_once()
    assert await open_runs(runs) == {"lead": "PAUSED", "middle": "PAUSED", "child": "PAUSED"}
    async with deep(runs, **{who: react()}) as lead:
        await refused(lead, runs, run_id, who=who)
    async with deep(runs) as lead:
        assert (await lead.resume(run_id, "approve", reviewer="ada")).status is RunStatus.QUEUED
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "paid 5" and paid == [5]


@pytest.mark.parametrize("again", [False, True], ids=["one crash", "another as it is answered"])
@pytest.mark.parametrize("after", [1, 2])
async def test_a_child_found_paused_on_another_engine_goes_on_as_before_engines_were_recorded(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, after: int, again: bool
) -> None:
    """Its engine changed before the dead worker's run is taken over: nothing recorded says so,
    so nobody refuses. The answer is honoured, and what it approved is done once; it is asked
    once more where a second worker dies as it hands the answer on."""
    async with deep(runs) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=after)
    async with deep(runs, child=react()) as lead:
        assert await lead.harness.worker([lead]).run_once()
        assert await open_runs(runs) == {"lead": "PAUSED", "middle": "PAUSED", "child": "PAUSED"}
        await lead.resume(run_id, "approve", reviewer="ada")
        if again:
            await dies_handing_on(lead, runs, monkeypatch)
            assert await lead.harness.worker([lead]).run_once()
            assert paid == []
            await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "paid it" and paid == [5]


async def test_a_graphs_child_found_paused_on_an_engine_that_cannot_go_on_ends_its_run(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As it did before engines were recorded: the failure is the run's, and nothing is paid."""

    @contextlib.asynccontextmanager
    async def family(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [pay])

            async def steps_first(input: str, agent: Runtime) -> str:
                await agent.tools.call("step", n=1)  # its last save, which knows no child
                return str((await kid.run("go", user="ada")).answer)

            yield arm(h.wrap(steps_first, id="lead"), [step])

    async with family(react()) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=1)
    async with family(pays()) as lead:
        assert await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    ended = await record_of(runs, run_id)
    assert ended.error is not None and ended.error.code == "AttributeError" and paid == []


@pytest.mark.parametrize("delay", [0.0, 0.05])
async def test_runs_at_work_beside_one_found_paused_end_as_ever_while_journals_are_read(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, delay: float
) -> None:
    """No engine changed. Two runs had paused as the worker died; the next calls the second as the
    first has asked again and the lead pauses, and every journal takes ``delay`` to read."""
    step, at_work = "dies", list[asyncio.Future[Any]]()

    @contextlib.asynccontextmanager
    async def server() -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            first, second = (arm(h.wrap(pays(n), id=f"kid{n}"), [pay]) for n in (5, 6))

            async def both(input: str, agent: Runtime) -> str:
                if step == "answered":  # one after the other: nothing here is a race
                    done = [await kid.run("go", user="ada") for kid in (first, second)]
                    return " | ".join(str(one.answer) for one in done)
                one = asyncio.ensure_future(first.run("go", user="ada"))

                async def later() -> Any:
                    if step == "taken over":
                        await asyncio.wait({one})
                    return await second.run("go", user="ada")

                at_work[:] = one, asyncio.ensure_future(later())
                await asyncio.gather(*at_work, return_exceptions=step == "dies")
                raise AssertionError("both had a question")

            yield h.wrap(both, id="lead")

    read = Journal.read

    async def slowly(checkpoint: Any, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(delay if checkpoint else 0)
        return await read(checkpoint, *args, **kwargs)

    async with server() as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=2)
    monkeypatch.setattr(Journal, "read", slowly)
    async with server() as lead:
        step = "taken over"
        assert await lead.harness.worker([lead]).run_once()
        await asyncio.wait(at_work)
        step = "answered"
        for _ in range(2):
            assert (await record_of(runs, run_id)).status is RunStatus.PAUSED
            await lead.resume(run_id, "approve", reviewer="ada")
            assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "paid 5 | paid 6" and sorted(paid) == [5, 6]


async def test_of_two_runs_paused_as_the_worker_died_each_is_refused_as_its_own_question_is_asked(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lead asks for ``asks`` first: of ``other``, which waits too, it knows nothing then."""
    async with beside(runs, all_of=True, other=pays(6)) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=2)
        assert await lead.harness.worker([lead]).run_once()
    assert await open_runs(runs) == {"lead": "PAUSED", "asks": "PAUSED", "other": "PAUSED"}
    async with beside(runs, all_of=True, other=pays(6), asks=react()) as lead:
        await refused(lead, runs, run_id, who="asks")
    async with beside(runs, all_of=True, other=react()) as lead:
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
        assert paid == [5]
        await refused(lead, runs, run_id, who="other")
    each = {"asks": ["function"], "other": ["function", "langgraph"], "lead": ["function"]}
    assert (await saved_of(runs, run_id)).engines == each  # once, however often it was called
    async with beside(runs, all_of=True, other=pays(6)) as lead:
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "paid 5 | paid 6" and paid == [5, 6]


@pytest.mark.parametrize("who", ["asks", "other"])
async def test_one_of_two_runs_changed_before_the_dead_workers_is_taken_over(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, who: str
) -> None:
    """Both are answered, and each pays once."""
    async with beside(runs, all_of=True, other=pays(6)) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=2)
    amount = {"asks": 5, "other": 6}[who]
    now = {who: react(("pay", {"amount": amount}), f"paid {amount}")}
    async with beside(runs, all_of=True, **{"other": pays(6), **now}) as lead:
        assert await lead.harness.worker([lead]).run_once()
        for _ in range(2):
            await lead.resume(run_id, "approve", reviewer="ada")
            assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "paid 5 | paid 6" and sorted(paid) == [5, 6]


async def test_a_family_partly_begun_on_an_older_release_goes_on_as_it_did(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``middle`` began on it, ``child`` here, whose engine changes as the worker dies: nobody
    can say so before the answer is taken, so nobody refuses it after."""

    @contextlib.asynccontextmanager
    async def family(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [pay])

            async def asks_first(input: str, agent: Runtime) -> str:
                return f"{await agent.ask('Go on?')} {(await kid.run('go', user='ada')).answer}"

            yield h.wrap(middle(h.wrap(asks_first, id="middle")), id="lead")

    with an_older_release(monkeypatch):
        async with family(pays()) as lead:
            run_id = (await lead.start("go", user="ada")).id
            assert await lead.harness.worker([lead]).run_once()
    async with family(pays()) as lead:
        await lead.resume(run_id, "answer", answer="yes", reviewer="ada")
        await dies_at_work(lead, runs, monkeypatch, after=2)
        assert await open_runs(runs) == {"lead": "RUNNING", "middle": "PAUSED", "child": "PAUSED"}
    async with family(react()) as lead:
        assert await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "yes paid it" and paid == [5]


async def test_a_run_beside_an_answer_taken_on_an_older_releases_run_goes_on_as_it_did(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``other`` still worked as ``asks`` asked: it is on another engine as the answer is taken."""

    @contextlib.asynccontextmanager
    async def family(other: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            first = arm(h.wrap(pays(), id="asks"), [pay])
            second = arm(h.wrap(other, id="other"), [step])

            async def asks_first(input: str, agent: Runtime) -> str:
                await agent.ask("Go on?")
                calls = first.run("go", user="ada"), second.run("go", user="ada")
                return " | ".join(str(d.answer) for d in await asyncio.gather(*calls))

            yield h.wrap(asks_first, id="lead")

    with an_older_release(monkeypatch):
        async with family(works()) as lead:
            paused = await lead.run("go", user="ada")
    async with family(works()) as lead:
        await lead.resume(paused.run_id, "answer", answer="yes", reviewer="ada")
    assert await open_runs(runs) == {"lead": "PAUSED", "asks": "PAUSED", "other": "RUNNING"}
    another_server()
    async with family(react("done")) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.answer == "paid 5 | done", done.error


@pytest.mark.parametrize("in_a_chat", [False, True], ids=["code", "a chat with a task"])
@pytest.mark.parametrize("calls", [2, 3])
async def test_the_first_called_asks_first_after_a_crash(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, calls: int, in_a_chat: bool
) -> None:
    """All of them waited as the worker died, and a background task of the chat with them; no
    engine changed: the run that called them is run again, and asks in the order of its calls,
    however long each one's journal takes to read."""
    kids = [f"kid{n}" for n in range(calls)]
    tasks = ["publisher"] if in_a_chat else []

    @contextlib.asynccontextmanager
    async def family() -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            called = [arm(h.wrap(pays(n), id=kid), [pay]) for n, kid in enumerate(kids)]

            async def at_once(input: str, agent: Runtime) -> str:
                done = await asyncio.gather(*(kid.run("go", user="ada") for kid in called))
                return " ".join(str(one.answer) for one in done)

            if in_a_chat:
                inner = h.wrap(at_once, id="inner", description="Pays what is due.")
                task = arm(h.wrap(publisher(), id="publisher"), [publish])
                turns = [PUBLISH, ("inner", {"message": "go"}), *["Done."] * 9]
                yield h.wrap(ReAct("Lead.", Model(turns=turns), subagents=[inner, task]), id="lead")
            else:
                yield h.wrap(at_once, id="lead")

    async def all_wait() -> bool:
        waiting = await open_runs(runs)
        return all(waiting.get(who) == "PAUSED" for who in [*kids, *tasks])

    pause, read = LocalRuns.pause, Journal.read

    async def dies(self: LocalRuns, interrupt: Any, **kwargs: Any) -> Any:
        if (await record_of(runs, interrupt.run_id)).agent_id in ("lead", "inner"):
            await until(all_wait)
            raise Crash
        return await pause(self, interrupt, **kwargs)

    async def reads(checkpoint: Any, *args: Any, **kwargs: Any) -> Any:
        whose = [r.agent_id for r in runs._runs.values() if checkpoint == r.checkpoint]
        if checkpoint and whose[0] in kids:  # the first called takes longest
            await asyncio.sleep(0.05 * (calls - kids.index(whose[0])))
        return await read(checkpoint, *args, **kwargs)

    gate[-1].set()
    async with family() as lead:
        run_id = (await lead.start("go", user="ada")).id
        claimed = await runs.claim("dying", ["lead"])
        assert claimed is not None
        job = Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
        with monkeypatch.context() as died:
            died.setattr(LocalRuns, "pause", dies)
            with contextlib.suppress(BaseException):
                await lead.execute(job)
    runs._leases[run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
    assert await all_wait() and (await record_of(runs, run_id)).status is RunStatus.RUNNING
    monkeypatch.setattr(Journal, "read", reads)
    async with family() as lead:
        assert await lead.harness.worker([lead]).run_once()
    asked = (await record_of(runs, run_id)).awaiting
    assert asked is not None and asked.tool_call is not None
    assert asked.tool_call.args == {"amount": 0}


async def test_a_waiting_run_its_parent_knows_is_neither_read_nor_named_again(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent pauses again, on the other's question; no engine changed, and nobody died."""
    read = Journal.read
    whose: list[str] = []

    async def reads(checkpoint: Any, *args: Any, **kwargs: Any) -> Any:
        kept = runs._runs.values()
        whose.extend(r.agent_id for r in kept if checkpoint and r.checkpoint == checkpoint)
        return await read(checkpoint, *args, **kwargs)

    async with beside(runs, all_of=True, other=pays(6)) as lead:
        first = await lead.run("go", user="ada")
        named = (await saved_of(runs, first.run_id)).prefixes
        assert sorted(named.values()) == ["asks_1", "other_1"]
        assert first.interrupt is not None and first.interrupt.payload is not None
        asked = first.interrupt.payload["subagent"]["agent_id"]
        monkeypatch.setattr(Journal, "read", reads)
        second = await lead.resume(first.run_id, "approve", reviewer="ada")
        assert second.status is RunStatus.PAUSED and whose == ["lead", asked]
        saved = await saved_of(runs, first.run_id)
        assert saved.prefixes == named and saved.children == {}


async def test_each_calls_rows_stay_its_own_after_a_crash(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second of three calls had paused as the worker died: the third's rows are kept in a
    table of their own, no engine changed."""
    turns: list[Any] = [("rows", {"n": 1}), "1", ("rows", {"n": 2}), ("pay", {"amount": 5}), "2"]
    asks = ScriptedChat([("inner", {"message": "go"})])
    named: dict[str, str] = {}

    async def inner(input: str, agent: Runtime) -> str:
        for n in range(1, 4):
            await kid.run(str(n), user="ada")
        named.update(agent.replay.journal.named)
        sql = "SELECT DISTINCT n FROM {}"
        read = [{"file_path": p, "sql": sql.format(t)} for p, t in named.items()]
        asks.turns[:] = [*(("query_result", args) for args in read), "done"]
        return "looked"

    async with Harness(config=Settings(), runs=runs) as h:
        model = ScriptedChat([*turns, ("rows", {"n": 3}), "3"])
        kid = arm(h.wrap(ReAct("You look.", model), id="child"), [rows, pay])
        lead = h.wrap(ReAct("You lead.", asks, subagents=[h.wrap(inner, id="inner")]), id="lead")
        run_id = await crashes(lead, runs, monkeypatch, after=1)
        assert await h.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await h.worker([lead]).run_once()
    ended = await record_of(runs, run_id)
    assert ended.output == "done", ended.error
    # the names they always had: the parent's record of the first call went with the worker
    assert list(named.values()) == ["inner_1_child_2_rows", "inner_1_child_1_rows"]
    told = [str(m["content"]) for m in asks.requests[-1]["messages"] if m["role"] == "tool"]
    assert told[1:] == ["n\n2", "n\n3"]


def unreadable(failing: pytest.MonkeyPatch, saved: Any) -> None:
    """The journal the checkpoint ``saved`` lists is gone from the run store."""
    read = Journal.read

    async def unread(checkpoint: Any, *args: Any, **kwargs: Any) -> Any:
        if checkpoint == saved:
            raise HarnessError("the run's journal is gone")
        return await read(checkpoint, *args, **kwargs)

    failing.setattr(Journal, "read", unread)


async def dies_handing_on(agent: Any, runs: LocalRuns, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next run of ``agent`` claimed by a worker that dies as a child has its answer."""
    resume = LocalRuns.resume

    async def dies(self: LocalRuns, *args: Any, **kwargs: Any) -> Any:
        await resume(self, *args, **kwargs)
        raise Crash

    with monkeypatch.context() as died:
        died.setattr(LocalRuns, "resume", dies)
        await dies_at_work(agent, runs, monkeypatch, after=9)
    assert (await open_runs(runs))["lead"] == "RUNNING"


async def test_a_waiting_childs_table_keeps_its_name_when_the_next_worker_dies_too(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No engine changed. A worker died between the child's pause and its parent's; the next asked
    again, and died as it had handed the answer on: the child, begun once more, is told its rows'
    table by the name the parent has for it."""
    named: list[str] = []
    models: list[ScriptedChat] = []

    @contextlib.asynccontextmanager
    async def server() -> AsyncIterator[Any]:
        turns: list[Any] = [("pay", {"amount": 1}), ("rows", {"n": 1}), "looked"]
        models.append(ScriptedChat(turns))
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(ReAct("You look.", models[-1]), id="child"), [rows, pay])

            async def looks(input: str, agent: Runtime) -> str:
                await agent.tools.call("step", n=1)  # its last save, which knows no child
                done = await kid.run("go", user="ada")
                named[:] = agent.replay.journal.named.values()
                return str(done.answer)

            yield arm(h.wrap(looks, id="lead"), [step])

    async with server() as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=1)
    async with server() as lead:
        assert await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        await dies_handing_on(lead, runs, monkeypatch)
    async with server() as lead:
        assert await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "looked" and paid == [1]
    told = [str(m["content"]) for m in models[-1].requests[-1]["messages"] if m["role"] == "tool"]
    assert named == ["child_1_rows"] and "FROM child_1_rows" in told[-1]


async def test_what_a_waiting_child_spent_stays_known_as_its_parent_asks_again(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All the parent's last save knew of it, as their worker died; no engine changed."""

    async def spent() -> list[dict[str, Any]]:
        return [dict(kept.spent) for kept in (await saved_of(runs, run_id)).children.values()]

    async with Harness(config=Settings(), runs=runs) as h:
        kid = arm(h.wrap(react(), id="child"), [pay])

        async def steps_first(input: str, agent: Runtime) -> str:
            await agent.tools.call("step", n=1)
            return str((await kid.run("go", user="ada")).answer)

        lead = arm(h.wrap(steps_first, id="lead"), [step])
        run_id = await crashes(lead, runs, monkeypatch, after=1)
        before = await spent()
        assert await h.worker([lead]).run_once()
        assert before and all(before) and await spent() == before


@pytest.mark.parametrize("answered", [False, True], ids=["found", "answered once"])
async def test_a_waiting_child_begun_once_more_is_refused_on_another_engine_still(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, answered: bool
) -> None:
    """Two workers died, as it paused and as it had its answer (``answered once``: its second);
    it asks again, and then its engine changes."""

    async def pays_twice(input: Any, agent: Runtime) -> str:
        return (
            f"{await agent.tools.call('pay', amount=5)} {await agent.tools.call('pay', amount=6)}"
        )

    @contextlib.asynccontextmanager
    async def server(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            yield h.wrap(middle(arm(h.wrap(child, id="child"), [pay])), id="lead")

    async with server(pays_twice) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=1)
        assert await lead.harness.worker([lead]).run_once()
        if answered:
            await lead.resume(run_id, "approve", reviewer="ada")
            assert await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        await dies_handing_on(lead, runs, monkeypatch)
        assert await lead.harness.worker([lead]).run_once()
    async with server(react()) as lead:
        await refused(lead, runs, run_id, who="child")


async def test_a_child_that_cannot_be_read_hides_no_change_of_another(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with beside(runs, all_of=True, other=pays(6)) as lead:
        run_id = (await lead.run("go", user="ada")).run_id
    for away, changed in (("asks", "other"), ("other", "asks")):  # whichever is looked at first
        [gone] = [s.run_id async for s in runs.iterate(agent_id=away)]
        saved = (await record_of(runs, gone)).checkpoint
        with monkeypatch.context() as failing:
            unreadable(failing, saved)
            async with beside(runs, all_of=True, **{"other": pays(6), changed: react()}) as lead:
                await refused(lead, runs, run_id, who=changed)


@pytest.mark.parametrize("away", ["its journal", "its record"])
@pytest.mark.parametrize("changed", [False, True], ids=["no engine changed", "changed"])
async def test_a_child_that_stays_unreadable_stops_no_answer(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, changed: bool, away: str
) -> None:
    """Nor as the parent is taken over, nor at the answer: what it began on is not known, which
    refuses nothing and fails nobody's answer."""
    async with deep(runs) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=1)
    [child] = [s.run_id async for s in runs.iterate(agent_id="child")]
    get = LocalRuns.get

    async def ungot(self: LocalRuns, wanted: str, **kwargs: Any) -> Any:
        if wanted == child:
            raise HarnessError("the store is away")
        return await get(self, wanted, **kwargs)

    async with deep(runs, **({"child": react()} if changed else {})) as lead:
        with monkeypatch.context() as failing:
            unreadable(failing, (await record_of(runs, child)).checkpoint)
            assert await lead.harness.worker([lead]).run_once()
            if away == "its record":
                failing.setattr(LocalRuns, "get", ungot)
            answered = await lead.resume(run_id, "approve", reviewer="ada")
            assert answered.status is RunStatus.QUEUED
            assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).status is not RunStatus.PAUSED


async def test_what_a_dead_worker_saved_of_the_spending_alone_costs_no_answer(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``lead``'s journal holds what ``middle`` spent, but not that it called ``child``, whose
    engine changed before ``lead`` was taken over."""

    @contextlib.asynccontextmanager
    async def family(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [pay])
            thinks = h.wrap(ReAct("You think.", ScriptedChat(["Hm."])), id="thinks")

            async def thinks_first(input: str, agent: Runtime) -> str:
                await thinks.run("go", user="ada")
                return str((await kid.run("go", user="ada")).answer)

            mid = h.wrap(thinks_first, id="middle")

            async def steps_first(input: str, agent: Runtime) -> str:
                await agent.tools.call("step", n=1)
                return str((await mid.run("go", user="ada")).answer)

            yield arm(h.wrap(steps_first, id="lead"), [step])

    async with family(pays()) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=2)
    record = await record_of(runs, run_id)
    saved = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
    assert not saved.prefixes and [c.engine for c in saved.children.values()] == ["function"]
    async with family(react()) as lead:
        assert await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "paid it" and paid == [5]


async def test_a_run_at_work_as_the_worker_died_is_refused_alone_when_only_its_spending_is_known(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its parent is run again, and given that as its failure. No answer is involved."""

    @contextlib.asynccontextmanager
    async def family(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [pay, step])

            async def steps_first(input: str, agent: Runtime) -> str:
                await agent.tools.call("step", n=1)
                done = await kid.run("go", user="ada")
                return f"{done.status.value} {done.error and done.error.code}"

            yield arm(h.wrap(steps_first, id="lead"), [step])

    async with family(react(("step", {"n": 2}), "done")) as lead:
        run_id = await cut_at_work(lead, runs, monkeypatch)
    assert (await saved_of(runs, run_id)).engines is None
    another_server()
    async with family(works()) as lead:
        assert await lead.harness.worker([lead]).run_once()
    ended = await record_of(runs, run_id)
    assert (ended.status, ended.output) == (RunStatus.SUCCESS, "ERROR ENGINE_CHANGED")
    assert steps == [1, 2]


@pytest.mark.parametrize("changed", [False, True], ids=["no engine changed", "changed"])
async def test_a_paused_child_that_cannot_be_read_stops_no_recovery(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    """The store fails as the parent is taken over: it asks again, as if nothing had."""
    async with deep(runs) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=1)
    now = {"child": react()} if changed else {}
    read = Journal.read
    async with deep(runs, **now) as lead:
        with monkeypatch.context() as failing:

            async def fails(checkpoint: Any, *args: Any, **kwargs: Any) -> Any:
                if checkpoint:
                    raise HarnessError("the store is away")
                return await read(checkpoint, *args, **kwargs)

            failing.setattr(Journal, "read", fails)
            assert await lead.harness.worker([lead]).run_once()
        assert await open_runs(runs) == {"lead": "PAUSED", "middle": "PAUSED", "child": "PAUSED"}
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    told = "paid it" if changed else "paid 5"
    assert (await record_of(runs, run_id)).output == told and paid == [5]


async def test_a_waiting_child_that_is_gone_stops_no_answer(
    runs: LocalRuns, caplog: pytest.LogCaptureFixture
) -> None:
    """Deleted from the store: it is not refused for, whatever engine it began on, and the log
    says nothing of an engine not known."""
    async with deep(runs) as lead:
        paused = await lead.run("go", user="ada")
    [gone] = [s.run_id async for s in runs.iterate(agent_id="child")]
    del runs._runs[gone]
    async with deep(runs, child=react()) as lead:
        asked = await lead.resume(paused.run_id, "approve", reviewer="ada")
        assert asked.status is RunStatus.SUCCESS, asked.error
    assert "is not known" not in caplog.text


async def test_a_paused_child_that_is_gone_stops_no_recovery(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is begun again, by the parent that is taken over."""
    async with deep(runs) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=1)
    [gone] = [s.run_id async for s in runs.iterate(agent_id="child")]
    del runs._runs[gone]
    async with deep(runs) as lead:
        assert await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "paid 5" and paid == [5]


async def test_a_worker_that_died_after_its_last_save_costs_no_answer(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy of ``middle``'s journal in ``lead``'s last save is from before it had a child."""

    @contextlib.asynccontextmanager
    async def family(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [pay])

            async def steps_first(input: str, agent: Runtime) -> str:
                await agent.tools.call("step", n=1)
                return str((await kid.run("go", user="ada")).answer)

            yield h.wrap(middle(arm(h.wrap(steps_first, id="middle"), [step])), id="lead")

    async with family(pays()) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=2)
        assert await lead.harness.worker([lead]).run_once()
    record = await record_of(runs, run_id)
    saved = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
    assert [c.engines for c in saved.children.values()] == [None]
    async with family(react()) as lead:
        await refused(lead, runs, run_id, who="child")


async def test_a_change_before_a_run_that_knows_its_children_is_taken_over_ends_it_unasked(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent had saved its progress since it called ``child``: what it has recorded says
    that the engine changed, before anybody is asked and before anything is done."""

    @contextlib.asynccontextmanager
    async def family(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [pay, step])
            yield h.wrap(middle(kid), id="lead")

    async def steps_then_pays(input: Any, agent: Runtime) -> str:
        await agent.tools.call("step", n=1)
        return str(await agent.tools.call("pay", amount=5))

    async with family(steps_then_pays) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=1)
    async with family(react()) as lead:
        assert await lead.harness.worker([lead]).run_once()
    ended = await record_of(runs, run_id)
    assert ended.error is not None and ended.error.code == "ENGINE_CHANGED"
    assert await open_runs(runs) == {} and paid == []


async def test_a_family_whose_worker_died_is_cancelled_whole_after_a_refusal(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with deep(runs) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=2)
        assert await lead.harness.worker([lead]).run_once()
    async with deep(runs, child=react()) as lead:
        await refused(lead, runs, run_id, who="child")
        await cancelled_whole(lead, runs, run_id)
    assert paid == []


# --------------------------------------------------------------------------- side by side
@pytest.mark.parametrize("inside", [False, True], ids=["one down", "two down"])
async def test_an_answer_is_refused_when_a_run_still_working_beside_it_changed(
    runs: LocalRuns, inside: bool
) -> None:
    async with beside(runs, inside=inside) as lead:
        paused = await lead.run("go", user="ada")
        assert paused.status is RunStatus.PAUSED, paused
    waiting = await open_runs(runs)
    assert waiting["other"] == "RUNNING" and waiting["asks"] == "PAUSED"
    another_server()
    async with beside(runs, inside=inside, other=react(("step", {"n": 1}), "done")) as lead:
        await refused(lead, runs, paused.run_id, who="other")
    assert await open_runs(runs) == waiting and paid == []
    async with beside(runs, inside=inside) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.answer == "paid 5 | step 1 step 2 step 3" and paid == [5]
    assert steps == [1, 2, 2, 3]  # the step it was cut in, again: as ever


@pytest.mark.parametrize("who", ["asks", "other"])
async def test_an_answer_is_refused_for_either_of_two_runs_paused_as_their_parent_did(
    runs: LocalRuns, who: str
) -> None:
    """The parent asked once both waited: it holds neither one's journal."""
    async with beside(runs, all_of=True, other=pays(6)) as lead:
        paused = await lead.run("go", user="ada")
    assert await open_runs(runs) == {"lead": "PAUSED", "asks": "PAUSED", "other": "PAUSED"}
    assert (await saved_of(runs, paused.run_id)).children == {}
    async with beside(runs, all_of=True, **{"other": pays(6), who: react()}) as lead:
        await refused(lead, runs, paused.run_id, who=who)


async def test_a_run_refused_for_one_beside_it_is_cancelled_whole(runs: LocalRuns) -> None:
    async with beside(runs) as lead:
        paused = await lead.run("go", user="ada")
    async with beside(runs, other=react("done")) as lead:
        await cancelled_whole(lead, runs, paused.run_id)
    assert paid == []


async def test_an_answer_is_refused_when_a_run_paused_beside_it_changed(runs: LocalRuns) -> None:
    """Two questions wait, and the parent asks one, whichever came first."""
    amounts = {"asks": 5, "other": 6}
    async with beside(runs, other=pays(6)) as lead:
        first = await lead.run("go", user="ada")
    [one] = [who for who in amounts if asked_about(first) == {"amount": amounts[who]}]
    [two] = amounts.keys() - {one}

    async def all_wait() -> bool:
        return set((await open_runs(runs)).values()) == {"PAUSED"}

    await until(all_wait)
    for who in (one, two):
        async with beside(runs, **{"other": pays(6), who: react()}) as lead:
            await refused(lead, runs, first.run_id, who=who)
    async with beside(runs, other=pays(6)) as lead:
        second = await lead.resume(first.run_id, "approve", reviewer="ada")
        assert asked_about(second) == {"amount": amounts[two]}, second
    assert paid == [amounts[one]]
    async with beside(runs, **{"other": pays(6), one: react()}) as lead:  # it ended: its own now
        assert (await record_of(runs, first.run_id)).status is RunStatus.PAUSED
        done = await lead.resume(first.run_id, "approve", reviewer="ada")
    assert done.answer == "paid 5 | paid 6" and paid == [amounts[one], amounts[two]]


# --------------------------------------------------------------------------- whose child it is
@pytest.mark.parametrize("ours", [("react", "pays"), ("pays", "react"), ("react", "react")])
async def test_a_child_of_another_harness_is_not_the_agent_of_its_id_here(
    runs: LocalRuns, ours: tuple[str, str]
) -> None:
    """The child is a second harness's; the first has an agent of its id, which it is not."""

    @contextlib.asynccontextmanager
    async def two(unrelated: str) -> AsyncIterator[Any]:
        async with (
            Harness(config=Settings(), runs=runs) as h,
            Harness(config=Settings(), runs=runs) as second,
        ):
            kid = arm(second.wrap(pays(), id="child"), [pay])
            h.wrap({"react": react, "pays": pays}[unrelated](), id="child")
            yield h.wrap(middle(kid), id="lead")

    async with two(ours[0]) as lead:
        paused = await lead.run("go", user="ada")
    async with two(ours[1]) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS and paid == [5], done.error


async def test_a_child_of_another_harness_goes_on_on_another_engine_as_it_did(
    runs: LocalRuns,
) -> None:
    """Nothing here says which agent it is before its parent calls it: no engine is recorded of
    it, nor of a run of its own, and its answer is never taken and then refused."""

    @contextlib.asynccontextmanager
    async def two(child: Any) -> AsyncIterator[Any]:
        async with (
            Harness(config=Settings(), runs=runs) as h,
            Harness(config=Settings(), runs=runs) as second,
        ):
            kid = arm(second.wrap(child, id="child"), [pay])
            yield h.wrap(middle(second.wrap(middle(kid), id="middle")), id="lead")

    async with two(pays()) as lead:
        paused = await lead.run("go", user="ada")
    async with two(react()) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS and paid == [5], done.error


async def test_a_child_first_wrapped_in_its_parents_code_takes_its_answer(runs: LocalRuns) -> None:
    """The server the answer reaches has no agent of its id yet."""

    @contextlib.asynccontextmanager
    async def server(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:

            async def wraps(input: str, agent: Runtime) -> str:
                kid = arm(h.wrap(child, id="child"), [pay])
                return str((await kid.run("go", user="ada")).answer)

            yield h.wrap(wraps, id="lead")

    async with server(pays()) as lead:
        paused = await lead.run("go", user="ada")
    async with server(react()) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.answer == "paid it" and paid == [5], done.error


async def test_a_run_of_another_harness_at_work_as_the_worker_died_goes_on_as_it_did(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nor is an engine recorded of a run its own harness's agent called."""

    @contextlib.asynccontextmanager
    async def two(child: Any) -> AsyncIterator[Any]:
        async with (
            Harness(config=Settings(), runs=runs) as h,
            Harness(config=Settings(), runs=runs) as second,
        ):
            kid = arm(second.wrap(child, id="child"), [step])
            yield h.wrap(middle(second.wrap(middle(kid), id="middle")), id="lead")

    async with two(works()) as lead:
        run_id = await cut_at_work(lead, runs, monkeypatch)
    another_server()
    async with two(react("done")) as lead:
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "done"


async def test_a_child_that_ended_says_nothing_of_the_parents_own_question(
    runs: LocalRuns,
) -> None:
    @contextlib.asynccontextmanager
    async def asking(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [pay])

            async def lead(input: str, agent: Runtime) -> str:
                ended = await kid.run("go", user="ada")
                return f"{ended.status.value} {await agent.ask('And you?')}"

            yield h.wrap(lead, id="lead")

    async with asking(pays()) as lead:
        paused = await lead.run("go", user="ada")
        [kid] = [s async for s in runs.iterate(agent_id="child")]
        await runs.cancel(kid.run_id, reason="stopped by the operator")
        own = await lead.resume(paused.run_id, "approve", reviewer="ada")
        assert own.interrupt.question == "And you?"
    async with asking(react()) as lead:
        done = await lead.resume(paused.run_id, "answer", answer="yes", reviewer="ada")
    assert done.answer == "CANCELLED yes" and paid == []


async def test_a_child_that_ended_before_a_crash_says_nothing_of_the_parents_question(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy of its journal its parent's last save holds is from while it worked."""

    @contextlib.asynccontextmanager
    async def asking(child: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(child, id="child"), [step])

            async def lead(input: str, agent: Runtime) -> str:
                return f"{(await kid.run('go', user='ada')).answer} {await agent.ask('And you?')}"

            yield h.wrap(lead, id="lead")

    another_server()
    async with asking(works()) as lead:
        run_id = await crashes(lead, runs, monkeypatch, after=0)
        assert await lead.harness.worker([lead]).run_once()
    record = await record_of(runs, run_id)
    saved = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
    assert record.status is RunStatus.PAUSED and len(saved.children) == 1
    async with asking(react()) as lead:
        await lead.resume(run_id, "answer", answer="yes", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "step 1 step 2 step 3 yes"


async def test_a_parent_without_the_child_now_takes_its_answer(
    runs: LocalRuns, caplog: pytest.LogCaptureFixture
) -> None:
    """Whatever engine another agent of the harness, none of its runs', is on now."""
    async with deep(runs) as lead:
        lead.harness.wrap(pays(), id="aside")
        paused = await lead.run("go", user="ada")

    async def alone(input: str, agent: Runtime) -> str:
        return "alone"

    async with Harness(config=Settings(), runs=runs) as h:
        h.wrap(react(), id="aside")
        done = await h.wrap(alone, id="lead").resume(paused.run_id, "approve", reviewer="ada")
    assert done.answer == "alone" and paid == [] and "is not known" not in caplog.text


async def test_a_child_of_an_engine_there_is_no_more_is_refused(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with deep(runs) as lead:
        with monkeypatch.context() as older:
            older.setattr(lead.harness.agents["child"].adapter, "name", "retired")
            paused = await lead.run("go", user="ada")
    async with deep(runs) as lead:
        await refused(lead, runs, paused.run_id, who="child")
        await cancelled_whole(lead, runs, paused.run_id)


async def test_a_familys_runs_are_read_in_their_tenant(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a platform key, which agent-runs refuses a read that names no tenant."""

    def named(read: Any) -> Any:
        async def asked(self: Any, wanted: Any, *, tenant: str | None = None) -> Any:
            if tenant is None:
                raise HarnessError("a platform key names the tenant")
            return await read(self, wanted, tenant=tenant)

        return asked

    async def platform(self: Harness) -> KeyInfo:
        return KeyInfo(key_id="p", tenant_id=None, principal="p", role="platform")

    monkeypatch.setattr(Harness, "_whoami", platform)
    monkeypatch.setattr(LocalRuns, "get", named(LocalRuns.get))
    monkeypatch.setattr(LocalArtifacts, "get_payloads", named(LocalArtifacts.get_payloads))
    async with deep(runs) as lead:
        paused = await lead.run("go", user="ada", tenant="acme")
    async with deep(runs, child=react()) as lead:
        with pytest.raises(EngineChanged, match="with agent child on the engine"):
            await lead.resume(paused.run_id, "approve", reviewer="ada", tenant="acme")
    async with deep(runs) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada", tenant="acme")
    assert done.answer == "paid 5" and paid == [5]


async def test_children_begun_on_an_older_release_are_answered_as_it_did(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is recorded of their engines: the journal answers, the payment is made once."""
    with an_older_release(monkeypatch):
        async with deep(runs) as lead:
            paused = await lead.run("go", user="ada")
    async with deep(runs, child=react()) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS and paid == [5]


@contextlib.asynccontextmanager
async def once_booked(runs: LocalRuns, child: Any) -> AsyncIterator[Any]:
    """``lead`` books, which is saved at once, and then calls ``child``."""
    async with Harness(config=Settings(), runs=runs) as h:
        kid = arm(h.wrap(child, id="child"), [step])

        async def books_first(input: str, agent: Runtime) -> str:
            booked = await agent.tools.call("book", amount=5)
            done = await kid.run("go", user="ada")
            return f"{booked}, {done.status.value} {done.error.code if done.error else done.answer}"

        yield arm(h.wrap(books_first, id="lead"), [book])


@pytest.mark.usefixtures("writes_unasked")
async def test_a_family_cut_at_work_on_an_older_release_goes_on_as_it_did(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``lead``'s copy of ``child``'s journal names no engine either: nobody refuses it."""
    monkeypatch.setattr(runtime_module, "PROGRESS_SECONDS", 0.0)
    with an_older_release(monkeypatch):
        async with once_booked(runs, works()) as lead:
            run_id = await cut_at_work(lead, runs, monkeypatch)
    another_server()
    async with once_booked(runs, react("done")) as lead:
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output == "booked 5, SUCCESS done" and paid == [5]


@pytest.mark.parametrize("answered", [False, True], ids=["cut by a crash", "answered"])
async def test_a_child_begun_here_for_a_run_of_an_older_release_is_refused_when_cut_at_work(
    runs: LocalRuns,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    answered: bool,
) -> None:
    """``lead`` began there, and is refused nothing; ``child``'s engine is recorded: cut at work,
    it ends ``ENGINE_CHANGED``, and ``lead`` is given that as its failure. Where ``lead`` goes on
    with a person's answer, that is honoured: ``child`` goes on too."""
    monkeypatch.setattr(runtime_module, "PROGRESS_SECONDS", 0.0)
    if not answered:  # else a person approves the booking
        request.getfixturevalue("writes_unasked")

    async def dies(*args: Any, **kwargs: Any) -> Any:
        raise Crash

    with an_older_release(monkeypatch):
        async with once_booked(runs, works()) as lead:
            run_id = (await lead.start("go", user="ada")).id
            with monkeypatch.context() as died, contextlib.suppress(Crash):
                died.setattr(LocalRuns, "start", dies)  # booked, as it calls ``child``
                claimed = await runs.claim("old", ["lead"])
                assert claimed is not None
                await lead.execute(
                    Job(record=claimed.run, worker_id="old", lease_seconds=60, store=runs)
                )
    if not answered:
        runs._leases[run_id] = ("old", datetime.now(UTC) - timedelta(seconds=1))
    async with once_booked(runs, works()) as lead:
        if answered:
            await lead.resume(run_id, "approve", reviewer="ada")
        await dies_in_step_2(lead, runs, monkeypatch, lambda saved: saved.children)
    saved = await saved_of(runs, run_id)
    assert (saved.engine, [c.engine for c in saved.children.values()]) == (None, ["function"])
    another_server()
    model = ScriptedChat([("step", {"n": 1}), "done"])
    async with once_booked(runs, ReAct("You work.", model)) as lead:
        assert await lead.harness.worker([lead]).run_once()
    ended = await record_of(runs, run_id)
    [child] = [await record_of(runs, s.run_id) async for s in runs.iterate(agent_id="child")]
    assert ended.status is RunStatus.SUCCESS and paid == [5] and steps == [1, 2]
    if answered:
        assert ended.output == "booked 5, SUCCESS done" and child.status is RunStatus.SUCCESS
    else:
        assert ended.output == "booked 5, ERROR ENGINE_CHANGED" and model.requests == []
        assert child.status is RunStatus.ERROR and child.error is not None
        assert child.error.code == "ENGINE_CHANGED"


# --------------------------------------------------------------------------- what it costs
@pytest.mark.parametrize("shape", [deep, beside])
async def test_an_answer_with_no_engine_changed_reads_nothing_more(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, shape: Server
) -> None:
    """Before the answer is recorded the run store is asked for the run and its journal alone;
    an agent there is no more changed none."""
    async with shape(runs) as lead:
        lead.harness.wrap(pays(), id="aside")
        paused = await lead.run("go", user="ada")
    another_server()
    asked: list[str] = []
    got, resumed = LocalRuns.get, LocalRuns.resume

    async def get(self: LocalRuns, run_id: str, **kwargs: Any) -> Any:
        asked.append(run_id)
        return await got(self, run_id, **kwargs)

    async def resume(self: LocalRuns, *args: Any, **kwargs: Any) -> Any:
        asked.append("answered")
        return await resumed(self, *args, **kwargs)

    monkeypatch.setattr(LocalRuns, "get", get)
    monkeypatch.setattr(LocalRuns, "resume", resume)
    async with shape(runs) as lead:
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert set(asked[: asked.index("answered")]) == {paused.run_id}


@pytest.mark.parametrize("cut", ["no crash", "its copy kept", "its spending kept", "nothing kept"])
async def test_a_run_found_paused_is_read_as_it_is_answered_and_not_before(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    """Whose journals are read, engines unchanged, to the end of the run."""

    @contextlib.asynccontextmanager
    async def family() -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            targets = {"its copy kept": steps_then_pays, "its spending kept": react()}
            kid = arm(h.wrap(targets.get(cut) or pays(), id="child"), [pay, step])

            async def steps_first(input: str, agent: Runtime) -> str:
                await agent.tools.call("step", n=1)
                return str((await kid.run("go", user="ada")).answer)

            leads = steps_first if cut == "its spending kept" else middle(kid)
            yield arm(h.wrap(leads, id="lead"), [step])

    async def steps_then_pays(input: Any, agent: Runtime) -> str:
        await agent.tools.call("step", n=1)
        return str(await agent.tools.call("pay", amount=5))

    read = Journal.read
    whose: list[str] = []

    async def reads(checkpoint: Any, *args: Any, **kwargs: Any) -> Any:
        kept = runs._runs.values()
        whose.extend(r.agent_id for r in kept if checkpoint and r.checkpoint == checkpoint)
        return await read(checkpoint, *args, **kwargs)

    async with family() as lead:
        if cut == "no crash":
            run_id = (await lead.start("go", user="ada")).id
        else:
            run_id = await crashes(lead, runs, monkeypatch, after=1)
        monkeypatch.setattr(Journal, "read", reads)
        assert await lead.harness.worker([lead]).run_once()
        found = [] if cut in ("no crash", "nothing kept") else ["lead"]  # as it is taken over
        assert whose == found
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await lead.harness.worker([lead]).run_once()
    assert (await record_of(runs, run_id)).output in ("paid 5", "paid it") and paid == [5]
    assert whose == [*found, "lead", "lead", "child"]  # the answer's, the worker's, its own


# --------------------------------------------------------------------------- background tasks
def publisher(kid: Any = None) -> Any:
    async def follow(input: str, agent: Runtime) -> str:
        """Publish a report."""
        await gate[-1].wait()  # until the turn that started it has ended (``started``)
        if kid is not None:
            return f"DONE: {(await kid.run(input, user=USER)).answer}"
        return f"DONE: {await agent.tools.call(publish, topic=input)}"

    return follow


def publishes() -> Any:
    return react(("publish", {"topic": "tides"}), "DONE")


@contextlib.asynccontextmanager
async def chat(
    runs: LocalRuns, turns: list[Any], *, nested: bool = False, changed: Any = None
) -> AsyncIterator[Any]:
    """A chat whose sub-agent publishes in the background (``nested``: a sub-agent of its own
    does); ``changed``: the agent that publishes on another engine."""
    async with Harness(config=Settings(), runs=runs) as h:
        if nested:
            kid = arm(h.wrap(changed or publisher(), id="printer"), [publish])
            task = h.wrap(publisher(kid), id="publisher")
        else:
            task = arm(h.wrap(changed or publisher(), id="publisher"), [publish])
        yield h.wrap(ReAct("You help.", Model(turns=turns), subagents=[task]), id="chat")


async def task_of(runs: LocalRuns) -> RunRecord:
    [found] = [s async for s in runs.iterate(agent_id="publisher")]
    return await record_of(runs, found.run_id)


async def started(runs: LocalRuns, agent: Any) -> None:
    first = await chatted(agent, "publish the tides report")
    assert first.status is RunStatus.SUCCESS, first
    gate[-1].set()

    async def paused() -> bool:
        return (await task_of(runs)).status is RunStatus.PAUSED

    await until(paused)


async def asking(runs: LocalRuns) -> str:
    """The turn of the chat that asks the task's question."""

    async def asked() -> bool:
        return bool([s async for s in runs.iterate(agent_id="chat", status=RunStatus.PAUSED)])

    await until(asked)
    [found] = [s async for s in runs.iterate(agent_id="chat", status=RunStatus.PAUSED)]
    return found.run_id


async def ended(runs: LocalRuns) -> bool:
    return (await task_of(runs)).status.final


@pytest.mark.parametrize("nested", [False, True], ids=["the task", "its own sub-agent"])
@pytest.mark.parametrize("asked", ["by the user's turn", "by the chat's own", "after the change"])
async def test_a_background_tasks_answer_is_refused_before_the_chat_takes_it(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch, asked: str, nested: bool
) -> None:
    """The chat's turn asks the task's question, its own engine unchanged: the refusal leaves
    both as they were, and the engine changed back, one answer completes both."""
    if asked != "by the chat's own":
        monkeypatch.setattr(background, "idle", _busy)
    async with chat(runs, [PUBLISH, "Started.", *["Noted."] * 6], nested=nested) as agent:
        await started(runs, agent)
        waits = (await task_of(runs)).awaiting
        assert waits is not None and "trellis_engines" not in (waits.payload or {})
        if asked == "by the user's turn":
            await chatted(agent, "How is it going?")
        if asked != "after the change":
            await asking(runs)
    who = "printer" if nested else "publisher"
    async with chat(runs, ["Noted."] * 6, nested=nested, changed=publishes()) as agent:
        if asked == "after the change":
            assert "PAUSED" not in {s.status async for s in runs.iterate(agent_id="chat")}
            await chatted(agent, "How is it going?")
        turn = await asking(runs)
        await refused(agent, runs, turn, who=who)
        assert (await task_of(runs)).status is RunStatus.PAUSED
    async with chat(runs, ["Noted."] * 6, nested=nested) as agent:
        done = await agent.resume(turn, "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS, done.error
        await until(lambda: ended(runs))
    assert (await task_of(runs)).output == ("DONE: " * (1 + nested)) + "published tides"


@contextlib.asynccontextmanager
async def drafts(runs: LocalRuns, turns: list[Any], printer: Any) -> AsyncIterator[Any]:
    """A chat whose sub-agent asks to publish a draft in the background, then has ``printer``
    publish."""
    async with Harness(config=Settings(), runs=runs) as h:
        kid = arm(h.wrap(printer, id="printer"), [publish])

        async def twice(input: str, agent: Runtime) -> str:
            """Publish a report."""
            await gate[-1].wait()
            first = await agent.tools.call(publish, topic="draft")
            return f"{first}, {(await kid.run(input, user=USER)).answer}"

        task = arm(h.wrap(twice, id="publisher"), [publish])
        yield h.wrap(ReAct("You help.", Model(turns=turns), subagents=[task]), id="chat")


async def draft_approved(runs: LocalRuns, agent: Any) -> None:
    """The draft approved in the chat: the task goes on, and ``printer`` asks."""
    await chatted(agent, "How is it going?")
    await agent.resume(await asking(runs), "approve", reviewer=USER)

    async def printing() -> bool:
        found = [s async for s in runs.iterate(agent_id="printer", status=RunStatus.PAUSED)]
        return bool(found) and await _paused(runs)

    await until(printing)


async def test_a_background_task_first_run_between_two_changes_takes_its_answer(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its server died before it ran; a worker of the next begins it, on another engine, and the
    third is on the first's again: nobody there knows. Its answer is taken, and honoured."""
    monkeypatch.setattr(background, "idle", _busy)
    again = react("DONE")
    async with chat(runs, [PUBLISH, "Started."], changed=again) as agent:
        with monkeypatch.context() as died:
            died.setattr(agent.harness.background, "run", lambda *_, **__: None)
            assert (await chatted(agent, "publish the tides report")).status is RunStatus.SUCCESS
    lapsed = datetime.now(UTC) - timedelta(seconds=1)
    runs._leases[(await task_of(runs)).run_id] = ("died", lapsed)
    async with chat(runs, []) as agent:
        gate[-1].set()
        assert await agent.harness.worker([agent.harness.agents["publisher"]]).run_once()
        assert await _paused(runs)
    async with chat(runs, ["Noted."] * 6, changed=again) as agent:
        await chatted(agent, "How is it going?")
        done = await agent.resume(await asking(runs), "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS, done.error
        assert await agent.harness.worker([agent.harness.agents["publisher"]]).run_once()
    assert (await task_of(runs)).output == "DONE"


async def test_a_background_task_a_crash_cut_is_refused(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody answered it: no answer is lost."""

    @contextlib.asynccontextmanager
    async def server(task: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(task, id="publisher", description="Publish a report."), [step])
            model = Model(turns=[PUBLISH, "Started."])
            yield h.wrap(ReAct("You help.", model, subagents=[kid]), id="chat")

    async with server(works()) as agent:
        with monkeypatch.context() as died:
            died.setattr(agent.harness.background, "run", lambda *_, **__: None)
            assert (await chatted(agent, "publish the tides report")).status is RunStatus.SUCCESS
        lapsed = datetime.now(UTC) - timedelta(seconds=1)
        runs._leases[(await task_of(runs)).run_id] = ("died", lapsed)
        task = agent.harness.agents["publisher"]
        await dies_in_step_2(task, runs, monkeypatch, lambda saved: saved.engine)
    another_server()
    async with server(react("done")) as agent:
        assert await agent.harness.worker([agent.harness.agents["publisher"]]).run_once()
    ended = await task_of(runs)
    assert ended.error is not None and ended.error.code == "ENGINE_CHANGED"


async def test_a_background_task_its_chat_starts_again_after_a_crash_is_refused(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their worker died once the task's run was started, before the chat's call that started it
    was recorded: the chat, run again, finds that run, begun on the old engine."""
    monkeypatch.setattr(background, "idle", _busy)

    @contextlib.asynccontextmanager
    async def server(task: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            kid = arm(h.wrap(task, id="publisher", description="Publish a report."), [step])
            model = Model(turns=[PUBLISH, *["Started."] * 3])  # told at once, it says so again
            yield h.wrap(ReAct("You help.", model, subagents=[kid]), id="lead")

    def dies(*args: Any, **kwargs: Any) -> None:
        raise Crash

    async with server(works()) as lead:
        run_id = (await lead.start("go", user=USER, thread="t")).id
        with monkeypatch.context() as died:
            died.setattr(lead.harness.background, "run", dies)
            await dies_at_work(lead, runs, monkeypatch, after=0)
    assert await open_runs(runs) == {"lead": "RUNNING", "publisher": "RUNNING"}
    async with server(react(("step", {"n": 1}), "done")) as lead:
        assert await lead.harness.worker([lead]).run_once()
        await until(lambda: ended(runs))
    task = await task_of(runs)
    assert task.error is not None and task.error.code == "ENGINE_CHANGED", task
    assert steps == [] and (await record_of(runs, run_id)).output == "Started."


async def test_a_background_tasks_answer_is_refused_after_a_change_the_chat_has_seen(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``printer`` began on the second server, whose chat asks its question; the third is on the
    first's engines again."""
    monkeypatch.setattr(background, "idle", _busy)
    async with drafts(runs, [PUBLISH, "Started."], react("DONE")) as agent:
        await started(runs, agent)
    async with drafts(runs, ["Noted."] * 6, publisher()) as agent:
        await draft_approved(runs, agent)
        if "chat" not in await open_runs(runs):  # the turn had ended as the task asked again
            await chatted(agent, "And now?")
        turn = await asking(runs)
    async with drafts(runs, ["Noted."] * 6, react("DONE")) as agent:
        await refused(agent, runs, turn, who="printer")
        assert await _paused(runs)


async def test_a_background_task_begun_on_an_older_release_goes_on_as_it_did(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its own sub-agent began here, and changed since."""
    monkeypatch.setattr(background, "idle", _busy)
    with an_older_release(monkeypatch):
        async with drafts(runs, [PUBLISH, "Started."], react("DONE")) as agent:
            await started(runs, agent)
    async with drafts(runs, ["Noted."] * 6, publisher()) as agent:
        await draft_approved(runs, agent)
    async with drafts(runs, ["Noted."] * 6, react("DONE")) as agent:
        await chatted(agent, "And now?")
        turn = await asking(runs)
        done = await agent.resume(turn, "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS, done.error
        await until(lambda: ended(runs))
    assert (await task_of(runs)).output == "published draft, DONE"


async def test_a_task_asked_about_on_an_older_release_goes_on_on_its_new_engine(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chat's turn that holds its question knows no engine: the answer is honoured, and the
    next one too, on the engine the task went on on."""
    monkeypatch.setattr(background, "idle", _busy)
    async with chat(runs, [PUBLISH, "Started."]) as agent:
        await started(runs, agent)
    with an_older_release(monkeypatch):
        async with chat(runs, ["Noted."] * 6) as agent:
            await chatted(agent, "How is it going?")
            turn = await asking(runs)
    twice = react(("publish", {"topic": "tides"}), ("publish", {"topic": "errata"}), "DONE")
    async with chat(runs, ["Noted."] * 6, changed=twice) as agent:
        done = await agent.resume(turn, "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS, done.error
        await until(lambda: _paused(runs))
        await chatted(agent, "And now?")
        done = await agent.resume(await asking(runs), "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS, done.error
        await until(lambda: ended(runs))
    assert (await task_of(runs)).output == "DONE"


async def test_a_question_says_nothing_of_the_engines(runs: LocalRuns) -> None:
    """Of a task that wraps its sub-agent in its own code, no engine changed."""
    async with Harness(config=Settings(), runs=runs) as h:

        async def wraps(input: str, agent: Runtime) -> str:
            """Publish a report."""
            await gate[-1].wait()
            kid = arm(h.wrap(publisher(), id="late"), [publish])
            return str((await kid.run(input, user=USER)).answer)

        model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 6])
        task = h.wrap(wraps, id="publisher")
        agent = h.wrap(ReAct("You help.", model, subagents=[task]), id="chat")
        await started(runs, agent)
        await asking(runs)
        waiting = [s async for s in runs.iterate(status=RunStatus.PAUSED)]
        assert {s.agent_id for s in waiting} >= {"publisher", "chat"}
        for found in waiting:
            awaiting = (await record_of(runs, found.run_id)).awaiting
            assert awaiting is not None and "engine" not in awaiting.model_dump_json()


async def test_a_background_task_refused_is_cancelled_with_the_turn_that_asks(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with chat(runs, [PUBLISH, "Started.", *["Noted."] * 6]) as agent:
        await started(runs, agent)
        turn = await asking(runs)
    async with chat(runs, ["Noted."] * 6, changed=publishes()) as agent:
        await refused(agent, runs, turn, who="publisher")
        await cancelled_whole(agent, runs, turn)


@pytest.mark.parametrize(
    ("changed", "nested"), [("here", False), ("theirs", False), ("here", True)]
)
async def test_a_task_of_another_harness_is_not_the_agent_of_its_id_here(
    runs: LocalRuns, changed: str, nested: bool
) -> None:
    """Its answer is handed on whatever engine either is on, as it was before."""

    @contextlib.asynccontextmanager
    async def two(turns: list[Any], here: Any, theirs: Any) -> AsyncIterator[Any]:
        async with (
            Harness(config=Settings(), runs=runs) as h,
            Harness(config=Settings(), runs=runs) as second,
        ):
            h.wrap(here, id="printer" if nested else "publisher")
            if nested:
                h.wrap(publisher(), id="publisher")
                kid = arm(second.wrap(theirs, id="printer"), [publish])
                task = second.wrap(publisher(kid), id="publisher")
            else:
                task = arm(second.wrap(theirs, id="publisher"), [publish])
            yield h.wrap(ReAct("You help.", Model(turns=turns), subagents=[task]), id="chat")

    async with two([PUBLISH, "Started.", *["Noted."] * 6], pays(), publisher()) as agent:
        await started(runs, agent)
        turn = await asking(runs)
    now = (react(), publisher()) if changed == "here" else (pays(), publishes())
    async with two(["Noted."] * 6, *now) as agent:
        done = await agent.resume(turn, "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS, done.error
        await until(lambda: ended(runs))
    assert str((await task_of(runs)).output).startswith("DONE")


async def test_a_chats_other_question_is_answered_whatever_its_tasks_engine(
    runs: LocalRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task's question no turn of this run holds: the run's own answer is not the task's."""
    monkeypatch.setattr(background, "idle", _busy)
    turns = [PUBLISH, ("publish", {"topic": "own"}), "Noted.", "Noted."]

    @contextlib.asynccontextmanager
    async def own(turns: list[Any], task: Any) -> AsyncIterator[Any]:
        async with Harness(config=Settings(), runs=runs) as h:
            worker = arm(h.wrap(task, id="publisher"), [publish])
            model = Model(turns=turns)
            yield arm(h.wrap(ReAct("You help.", model, subagents=[worker]), id="chat"), [publish])

    async with own(turns, publisher()) as agent:
        first = await chatted(agent, "publish the tides report, and your own")
        assert asked_about(first) == {"topic": "own"}
        gate[-1].set()
        await until(lambda: _paused(runs))
    async with own(["Noted."] * 4, publishes()) as agent:
        done = await agent.resume(first.run_id, "approve", reviewer=USER)
        assert done.error is None and done.status is not RunStatus.ERROR
    assert (await record_of(runs, first.run_id)).last_resolution is not None


async def _paused(runs: LocalRuns) -> bool:
    return (await task_of(runs)).status is RunStatus.PAUSED
