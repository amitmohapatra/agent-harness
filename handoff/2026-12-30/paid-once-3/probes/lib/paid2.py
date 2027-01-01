"""A run's code calls sub-agents at once (``asyncio.gather``, a task group, a graph's node, a
model's calls of one reply), each doing what a person approves: one question and one payment a
sub-agent, however the answers fall. A question waits, where it is asked, for the sub-agents at
work on a person's answer (``Runtime.answering``), so the run never pauses beside one; and one a
crash cut off goes on from what the run store holds of it, never from its start.

The run store (:class:`Slow`) keeps an answered sub-agent at work for as long as its run would
go on without it: only a run that does not wait is caught, whatever the machine's speed."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Final

import agents
import anyio
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import interrupt

from tests.support.arm import arm
from tests.support.openai_model import ScriptedModel
from trellis import Agent, Harness, Runtime, Settings, current, tool
from trellis.contracts import InterruptResolution, RunRecord, RunStatus
from trellis.harness import admission, budget
from trellis.harness.journal import Journal
from trellis.harness.middleware import RunCheckpointer
from trellis.harness.runs import LocalRuns
from trellis.runs import Job

#: The most an answered sub-agent is held, in seconds: a run that waits for it is not seen
#: to, and one that does not has long gone on.
HELD: Final = 0.2
#: How long what should happen may take, in seconds, on a busy machine.
SOON: Final = 30
#: What was paid, in order (each test starts with none).
PAID: list[int] = []


class Killed(BaseException):
    """The worker's process ends."""


@pytest.fixture(autouse=True)
def _each(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing paid, and a slot for each sub-agent, however busy the machine: one waiting for a
    slot asks nothing."""
    PAID.clear()
    monkeypatch.setattr(admission, "ADMISSION", admission.Admission())


async def _until(met: Callable[[], bool], within: float = SOON) -> None:
    """Until ``met``, or ``within`` seconds."""
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(within):
            while not met():  # noqa: ASYNC110 - what the store holds, no event
                await asyncio.sleep(0)


class Slow(LocalRuns):
    """A run store slow to say it took a sub-agent's answer: once the parent's next attempt has
    ended, where the parent went on meanwhile."""

    def __init__(self) -> None:
        super().__init__()
        self.answered = 0  # the sub-agents' questions

    async def resume(
        self, resolution: InterruptResolution, *, tenant: str | None = None
    ) -> RunRecord:
        found = await super().resume(resolution, tenant=tenant)
        if found.parent_run_id is not None:
            self.answered += 1
            began = self._runs[found.parent_run_id].attempt
            await _until(lambda: self._ended_after(began, str(found.parent_run_id)), HELD)
        return found

    def _ended_after(self, attempt: int, run_id: str) -> bool:
        run = self._runs[run_id]
        return run.attempt > attempt and run.status is not RunStatus.RUNNING


@tool(side_effects="irreversible")
def pay(amount: int) -> str:
    """Pay an amount (amount: whole units, such as 5)."""
    PAID.append(amount)
    return f"paid {amount}"


def payers(h: Harness, calls: int) -> list[Agent]:
    """``calls`` agents, each paying its number."""

    def pays(n: int) -> Any:
        async def kid(input: str, agent: Runtime) -> str:
            return str(await agent.tools.call("pay", amount=n))

        return kid

    return [arm(h.wrap(pays(n), id=f"kid{n}"), [pay]) for n in range(calls)]


async def asks(input: str, agent: Runtime) -> str:
    """Ask a person."""
    return str(await agent.ask("Which?"))


def gathering(h: Harness, kids: list[Agent]) -> Agent:
    """An agent whose code calls ``kids`` at once: the others go on when one raises."""

    async def lead(input: str, agent: Runtime) -> str:
        done = await asyncio.gather(*(kid.run("go", user="ada") for kid in kids))
        return " ".join(str(one.answer) for one in done)

    return h.wrap(lead, id="lead")


def grouping(h: Harness, kids: list[Agent]) -> Agent:
    """An agent whose code calls ``kids`` in a task group: it cancels the others when one
    raises."""

    async def lead(input: str, agent: Runtime) -> str:
        async with asyncio.TaskGroup() as group:
            done = [group.create_task(kid.run("go", user="ada")) for kid in kids]
        return " ".join(str(one.result().answer) for one in done)

    return h.wrap(lead, id="lead")


class CallsAll(ScriptedModel):
    """A model that calls every tool it is offered in one reply, then answers what they said."""

    def _next(self, input: Any, system: str | None) -> list[Any]:
        said = [i["output"] for i in input if i.get("type") == "function_call_output"]
        self.turns = [" ".join(said) or [(name, {"message": "go"}) for name in self.tools[-1]]]
        return super()._next(input, system)


def modelled(h: Harness, kids: list[Agent]) -> Agent:
    """An OpenAI Agents SDK agent whose model calls ``kids`` in one reply: the SDK runs the
    calls at once, and cancels the others when one raises."""
    lead = agents.Agent(name="lead", model=CallsAll([]))
    return arm(h.wrap(lead, id="lead", without={"runs"}), kids)


def _runs(h: Harness) -> list[RunRecord]:
    """Every run the harness's store holds."""
    return list(h.runs._runs.values())  # type: ignore[attr-defined]


def _current() -> Runtime:
    found = current()
    assert found is not None
    return found


def _graph(*nodes: Any, keeps: bool = True) -> Any:
    """A graph of ``nodes`` at once, that keeps checkpoints (``keeps``)."""
    graph = StateGraph(MessagesState)
    for n, node in enumerate(nodes):
        graph.add_node(f"node{n}", node)
        graph.add_edge(START, f"node{n}")
    return graph.compile(checkpointer=InMemorySaver() if keeps else None)


def graphed(h: Harness, kids: list[Agent]) -> Agent:
    """A LangGraph graph that keeps checkpoints, one node of which calls ``kids`` at once."""

    async def node(state: MessagesState) -> dict[str, Any]:
        done = await asyncio.gather(*(kid.run("go", user="ada") for kid in kids))
        return {"messages": [AIMessage(" ".join(str(one.answer) for one in done))]}

    return h.wrap(_graph(node), id="lead")


def nesting(h: Harness, kids: list[Agent]) -> Agent:
    """An agent that calls each of ``kids`` through an agent between them."""

    def through(kid: Agent) -> Agent:
        async def within(input: str, agent: Runtime) -> str:
            return str((await kid.run("go", user="ada")).answer)

        return h.wrap(within, id=f"of-{kid.id}")

    return gathering(h, [through(kid) for kid in kids])


@pytest.mark.parametrize("calls", [2, 3])
@pytest.mark.parametrize("calling", [gathering, grouping, modelled, graphed, nesting])
async def test_sub_agents_called_at_once_each_ask_and_pay_once(
    calling: Callable[[Harness, list[Agent]], Agent], calls: int
) -> None:
    runs = Slow()
    async with Harness(config=Settings(), runs=runs) as h:
        lead = calling(h, payers(h, calls))
        result = await lead.run("go", user="ada")
        asked = []
        while result.interrupt is not None and len(asked) < 4 * calls:
            assert result.interrupt.tool_call is not None
            asked.append(result.interrupt.tool_call.args["amount"])
            result = await lead.resume(result.interrupt.interrupt_id, "approve", reviewer="ada")
            await _until(lambda: runs.answered >= len(asked), HELD)
    assert sorted(asked) == sorted(PAID) == list(range(calls))
    assert result.answer == " ".join(f"paid {n}" for n in range(calls))


@pytest.mark.parametrize("keeps", [True, False])
async def test_sub_agents_called_from_nodes_in_threads_each_ask_and_pay_once(keeps: bool) -> None:
    """LangGraph runs a graph's sync nodes in threads, each calling its sub-agent in an event
    loop of its own: a question in one waits for a sub-agent at work in another. ``keeps``: the
    graph keeps checkpoints."""
    runs = Slow()
    async with Harness(config=Settings(), runs=runs) as h:

        def called(kid: Agent) -> Any:
            def node(state: MessagesState) -> dict[str, Any]:
                done = asyncio.run(kid.run("go", user="ada"))
                return {"messages": [AIMessage(str(done.answer))]}

            return node

        graph = _graph(*(called(kid) for kid in payers(h, 3)), keeps=keeps)
        lead = h.wrap(graph, id="lead")
        async with asyncio.timeout(SOON):
            result = await lead.run("go", user="ada")
            asked = []
            while result.interrupt is not None and len(asked) < 9:
                assert result.interrupt.tool_call is not None
                asked.append(result.interrupt.tool_call.args["amount"])
                result = await lead.resume(result.run_id, "approve", reviewer="ada")
    assert result.status is RunStatus.SUCCESS
    assert sorted(asked) == sorted(PAID) == [0, 1, 2]


# ------------------------------------------------------------------ a worker that dies
async def _dies(runs: LocalRuns, lead: Agent, run_id: str) -> None:
    """A worker takes the run, and dies in it (``Killed``): its lease has run out."""
    claimed = await runs.claim("dying", [lead.id])
    assert claimed is not None and claimed.run.run_id == run_id
    job = Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
    with pytest.raises(Killed):
        await lead.execute(job)
    runs._leases[run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))


async def _question(h: Harness, lead: Agent, run_id: str) -> str | None:
    """A worker takes the run as far as it goes: what it asks then."""
    assert await h.worker([lead]).run_once()
    found = await h.runs.get(run_id)
    assert found is not None
    return None if found.awaiting is None else found.awaiting.question


async def _output(h: Harness, run_id: str) -> Any:
    found = await h.runs.get(run_id)
    assert found is not None and found.status is RunStatus.SUCCESS
    return found.output


@pytest.mark.parametrize("calls", [2, 3])
async def test_sub_agents_paused_as_their_worker_died_each_ask_and_pay_once(
    monkeypatch: pytest.MonkeyPatch, calls: int
) -> None:
    """The worker dies with every sub-agent paused, before the parent's own pause is recorded:
    another takes the run over, and each answer goes back to a worker."""
    runs = Slow()
    pause = LocalRuns.pause

    def paused() -> int:
        return sum(run.status is RunStatus.PAUSED for run in runs._runs.values())

    async def dies(self: LocalRuns, interrupt: Any, **kwargs: Any) -> Any:
        if interrupt.run_id == run_id:
            await _until(lambda: paused() == calls)
            raise Killed
        return await pause(self, interrupt, **kwargs)

    async with Harness(config=Settings(), runs=runs) as h:
        lead = gathering(h, payers(h, calls))
        run_id = (await lead.start("go", user="ada")).id
        with monkeypatch.context() as died:
            died.setattr(LocalRuns, "pause", dies)
            await _dies(runs, lead, run_id)
        asked = 0
        while await _question(h, lead, run_id) is not None:
            asked += 1
            assert asked <= calls, f"asked again, paid {PAID}"
            await lead.resume(run_id, "approve", reviewer="ada")
        assert await _output(h, run_id) == " ".join(f"paid {n}" for n in range(calls))
    assert asked == calls and sorted(PAID) == list(range(calls))


class Dying(LocalRuns):
    """A run store whose worker dies just after it took a sub-agent's answer, while ``armed``."""

    armed = False

    async def resume(
        self, resolution: InterruptResolution, *, tenant: str | None = None
    ) -> RunRecord:
        found = await super().resume(resolution, tenant=tenant)
        if self.armed and found.parent_run_id is not None:
            raise Killed
        return found


def _calling(h: Harness, kid: Agent, id: str) -> Agent:
    async def calls(input: str, agent: Runtime) -> str:
        return str((await kid.run("go", user="ada")).answer)

    return h.wrap(calls, id=id)


def calling_one(h: Harness, kid: Agent) -> Agent:
    return _calling(h, kid, "lead")


@pytest.mark.parametrize("spending", [False, True])
async def test_a_sub_agent_whose_worker_died_as_it_was_answered_repeats_nothing(
    spending: bool,
) -> None:
    """It paid, asked again and was answered; the worker dies before the next save of the run's
    journal, or just after one of what was spent alone. It goes on from its own last pause."""
    runs, given, dies = Dying(), [], spending

    async def kid(input: str, agent: Runtime) -> str:
        nonlocal dies
        done = await agent.tools.call("pay", amount=1)
        given.append(await agent.ask("Sure?"))
        if dies:
            dies = False
            budget.account(agent, model="m", input_tokens=5, output_tokens=2)
            await agent.spent_saved()
            raise Killed
        return f"{done} {given[-1]} {agent.replay.journal.spent.get('tokens', 0):g}"

    async with Harness(config=Settings(), runs=runs) as h:
        lead = calling_one(h, arm(h.wrap(kid, id="kid"), [pay]))
        run_id = (await lead.start("go", user="ada")).id
        assert "pay" in str(await _question(h, lead, run_id))
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await _question(h, lead, run_id) == "Sure?"
        await lead.resume(run_id, "answer", answer="yes", reviewer="ada")
        runs.armed = not spending
        await _dies(runs, lead, run_id)
        runs.armed = False
        found = await runs.get(run_id)
        assert found is not None
        held = await Journal.read(found.checkpoint, runs.artifacts, tenant=found.tenant_id)
        assert [copy.whole for copy in held.children.values()] == ([False] if spending else [])
        assert await _question(h, lead, run_id) is None  # not asked again
        assert await _output(h, run_id) == f"paid 1 yes {7 if spending else 0}"
    assert PAID == [1] and set(given) == {"yes"}


async def test_a_copy_from_before_a_sub_agents_pause_is_not_gone_on_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker saved what the sub-agent had done before it paused, and died as the run was to
    pause with it. Answered, and its worker dead again before a save, the sub-agent goes on
    from its pause, its answer with it: never from that copy."""
    runs = Dying()

    async def kid(input: str, agent: Runtime) -> str:
        return f"{await agent.tools.call('pay', amount=1)} {await agent.ask('Sure?')}"

    pause = LocalRuns.pause

    async def dies(self: LocalRuns, interrupt: Any, **kwargs: Any) -> Any:
        if interrupt.run_id == run_id:
            raise Killed
        return await pause(self, interrupt, **kwargs)

    async with Harness(config=Settings(), runs=runs) as h:
        lead = calling_one(h, arm(h.wrap(kid, id="kid"), [pay]))
        run_id = (await lead.start("go", user="ada")).id
        assert "pay" in str(await _question(h, lead, run_id))
        await lead.resume(run_id, "approve", reviewer="ada")
        with monkeypatch.context() as died:
            died.setattr(LocalRuns, "pause", dies)
            await _dies(runs, lead, run_id)
        found = await runs.get(run_id)
        assert found is not None
        held = await Journal.read(found.checkpoint, runs.artifacts, tenant=found.tenant_id)
        assert [copy.whole for copy in held.children.values()] == [True]
        assert await _question(h, lead, run_id) == "Sure?"
        await lead.resume(run_id, "answer", answer="yes", reviewer="ada")
        runs.armed = True
        await _dies(runs, lead, run_id)
        runs.armed = False
        assert await _question(h, lead, run_id) is None
        assert await _output(h, run_id) == "paid 1 yes"
    assert PAID == [1]


class Refusing(LocalRuns):
    """A run store that refuses once what ``refuses`` names of a sub-agent's run, once it paid."""

    refuses = ""

    def _refused(self, what: str, run_id: str) -> None:
        if self.refuses == what and PAID and self._runs[run_id].parent_run_id is not None:
            self.refuses = ""
            raise OSError("the store is down")

    async def finish(self, run_id: str, *args: Any, **kwargs: Any) -> RunRecord:
        self._refused("end", run_id)
        return await super().finish(run_id, *args, **kwargs)

    async def pause(self, interrupt: Any, **kwargs: Any) -> RunRecord:
        self._refused("pause", interrupt.run_id)
        return await super().pause(interrupt, **kwargs)


@pytest.mark.parametrize("refused", ["end", "pause"])
async def test_a_sub_agent_whose_end_was_refused_does_not_pay_again(refused: str) -> None:
    """The store refuses what its run came to once it paid; the run's code goes on without it,
    and asks. The next attempt calls it again."""
    runs = Refusing()
    runs.refuses = refused

    async def kid(input: str, agent: Runtime) -> str:
        done = await agent.tools.call("pay", amount=1)
        return f"{done} {await agent.ask('Sure?')}" if refused == "pause" else str(done)

    async with Harness(config=Settings(), runs=runs) as h:
        payer = arm(h.wrap(kid, id="kid"), [pay])

        async def lead(input: str, agent: Runtime) -> str:
            try:
                return str((await payer.run("go", user="ada")).answer)
            except OSError:
                return str(await agent.ask("Go on?"))

        agent = h.wrap(lead, id="lead")
        paused = await agent.run("go", user="ada")
        paused = await agent.resume(paused.run_id, "approve", reviewer="ada")
        assert paused.interrupt is not None and paused.interrupt.question == "Go on?"
        done = await agent.resume(paused.run_id, "answer", answer="yes", reviewer="ada")
        if refused == "pause":  # it never reached its person
            assert done.interrupt is not None and done.interrupt.question == "Sure?"
            done = await agent.resume(paused.run_id, "answer", answer="yes", reviewer="ada")
        assert done.answer == ("paid 1 yes" if refused == "pause" else "paid 1")
    assert PAID == [1]


async def test_a_rewindable_run_keeps_no_journal_of_a_sub_agent_whose_end_was_refused() -> None:
    """Its own is kept past its end for a rewind, its calls' arguments masked; the sub-agent's,
    whole in it while the run may call it again, is not."""
    runs = Refusing()
    runs.refuses = "end"
    async with Harness(config=Settings(), runs=runs) as h:
        [kid], held = payers(h, 1), []

        async def node(state: MessagesState) -> dict[str, Any]:
            with contextlib.suppress(OSError):
                await kid.run("go", user="ada")
            held.append(len(_current().replay.journal.children))
            return {}

        graph = StateGraph(MessagesState)
        graph.add_node("node", node)
        graph.add_edge(START, "node")
        target = graph.compile(checkpointer=RunCheckpointer())
        lead = h.wrap(target, id="lead", rewindable=True)
        paused = await lead.run("go", user="ada")
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
        assert PAID == [0] and held == [1]
        found = await h.runs.get(done.run_id)
        assert found is not None and found.status is RunStatus.SUCCESS
        kept = await Journal.read(found.checkpoint, h.runs.artifacts, tenant=found.tenant_id)
        assert kept.graph and not kept.children


@tool(side_effects="read")
def look(secret: str) -> str:
    """Look something up (secret: what opens it, such as a password)."""
    return "found"


@pytest.mark.parametrize("how", ["limited", "sibling failed", "cancelled", "out of time", "failed"])
@pytest.mark.parametrize("answered", [False, True])
async def test_a_run_keeps_no_journal_of_a_sub_agent_whose_end_is_recorded(
    how: str, answered: bool
) -> None:
    """However it ended — its caller's ``wait_for``, a task group another's error stops, a cancel
    of its own run, its own time limit, an error — and answered by a person or not: what the
    paused run saves holds nothing of it, its calls' arguments least of all."""
    began = asyncio.Event()

    async def works(input: str, agent: Runtime) -> None:
        if answered:
            await agent.ask("Go?")
        await agent.tools.call("look", secret="password=hunter2")
        began.set()
        if how == "failed":
            raise ValueError("no")
        if how == "cancelled":
            await kid.cancel(agent.run_id, reason="not needed")
        await asyncio.Event().wait()

    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        kid = arm(
            h.wrap(works, id="kid", run_timeout=0.2 if how == "out of time" else None), [look]
        )

        async def fails() -> None:
            await began.wait()
            raise ValueError("no")

        async def lead(input: str, agent: Runtime) -> str:
            if how == "limited":
                calling = asyncio.create_task(kid.run("go", user="ada"))
                beginning = asyncio.create_task(began.wait())
                await asyncio.wait({calling, beginning}, return_when=asyncio.FIRST_COMPLETED)
                beginning.cancel()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(calling, 0.01)
            elif how == "sibling failed":
                with contextlib.suppress(ValueError):
                    await _grouped(kid.run("go", user="ada"), fails())
            else:
                await kid.run("go", user="ada")
            return str(await agent.ask("Go on?"))

        agent = h.wrap(lead, id="lead")
        async with asyncio.timeout(SOON):
            result = await agent.run("go", user="ada")
            if answered:
                result = await agent.resume(result.run_id, "answer", answer="yes", reviewer="ada")
        assert result.interrupt is not None and result.interrupt.question == "Go on?"
        assert all(r.status.final for r in _runs(h) if r.agent_id == "kid")
        found = await h.runs.get(result.run_id)
        assert found is not None
        held = await Journal.read(found.checkpoint, h.runs.artifacts, tenant=found.tenant_id)
        assert held.children == {} and "hunter2" not in str(held.dump())


# ------------------------------------------------------------------ what a question waits for
async def _grouped(*calls: Any) -> list[Any]:
    """``calls`` in a task group, as ``asyncio.gather`` runs them."""
    async with asyncio.TaskGroup() as group:
        done = [group.create_task(call) for call in calls]
    return [one.result() for one in done]


class Beside:
    """A run of two sub-agents: ``first``, once answered, pays and is at work until ``may_end``;
    then, in the run's attempt ``asks_at``, ``second`` asks (``alone``: nothing does).
    ``at_once``: how its code calls them."""

    def __init__(
        self,
        h: Harness,
        *,
        alone: bool = False,
        limit: float | None = None,
        asks_at: int = 2,
        at_once: Callable[..., Awaitable[list[Any]]] = asyncio.gather,
    ) -> None:
        self.h = h
        self.saw: list[Exception] = []  # the errors its code was given
        self.began, self.asked, self.may_end = (asyncio.Event() for _ in range(3))

        async def first(input: str, agent: Runtime) -> str:
            done = str(await agent.tools.call("pay", amount=1))
            self.began.set()
            await self.may_end.wait()
            return done

        async def second(input: str, agent: Runtime) -> str:
            self.asked.set()
            return str(await agent.ask("Second?"))

        kid, asker = arm(h.wrap(first, id="first"), [pay]), h.wrap(second, id="second")

        async def lead(input: str, agent: Runtime) -> str:
            async def later() -> str:
                if agent.attempt < asks_at:
                    return ""
                await self.began.wait()
                if alone:
                    self.asked.set()
                    return ""
                try:
                    return str((await asyncio.wait_for(asker.run("go", user="ada"), limit)).answer)
                except TimeoutError:
                    self.may_end.set()
                    return "no time"

            try:
                done, said = await at_once(kid.run("go", user="ada"), later())
            except Exception as exc:
                self.saw.append(exc)
                raise
            return f"{done.status.value} {done.answer} {said}"

        self.lead = h.wrap(lead, id="lead")

    async def waiting(self, **run: Any) -> tuple[str, asyncio.Task[Any]]:
        """The run and its second attempt: ``first`` at work, and ``second``'s question asked of
        the run — which waits, or has gone on."""
        paused = await self.lead.run("go", user="ada", **run)
        assert paused.interrupt is not None and paused.interrupt.tool_call is not None
        answering = self.lead.resume(paused.run_id, "approve", reviewer="ada")
        resumed = asyncio.create_task(answering)
        await self.at_the_question()
        return paused.run_id, resumed

    async def at_the_question(self) -> None:
        await self.asked.wait()
        await _until(lambda: self._status("second") in (None, RunStatus.PAUSED))
        await asyncio.sleep(0.02)

    def _status(self, agent_id: str) -> RunStatus | None:
        return next((r.status for r in _runs(self.h) if r.agent_id == agent_id), None)

    @property
    def came_to(self) -> tuple[RunStatus | None, RunStatus | None]:
        """How the run and ``first`` are."""
        return self._status("lead"), self._status("first")


async def test_a_question_waits_for_the_answered_sub_agent() -> None:
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        beside = Beside(h)
        run_id, resumed = await beside.waiting()
        await asyncio.wait({resumed}, timeout=0.05)
        assert not resumed.done() and beside.came_to == (RunStatus.RUNNING, RunStatus.RUNNING)
        beside.may_end.set()
        paused = await resumed
        assert paused.interrupt.question == "Second?"
        assert beside.came_to == (RunStatus.PAUSED, RunStatus.SUCCESS)
        done = await beside.lead.resume(run_id, "answer", answer="that one", reviewer="ada")
        assert done.answer == "SUCCESS paid 1 that one"
    assert PAID == [1]


async def test_a_graphs_own_interrupt_is_asked_beside_an_answered_sub_agent() -> None:
    """A graph stops on LangGraph's own ``interrupt()`` beside a sub-agent at work on a person's
    answer: that question is asked then, and only its own answer reaches it. Were the run to
    wait, the sub-agent would ask again, and the graph's interrupt be given that answer: a
    payment made on a "yes" to something else."""
    began = asyncio.Event()
    async with Harness(config=Settings(), runs=LocalRuns()) as h:

        async def kid(input: str, agent: Runtime) -> str:
            first = await agent.ask("First?")
            if agent.attempt == 2:
                began.set()
                lead_run = h.runs._runs[str(agent.parent and agent.parent.run_id)]  # type: ignore[attr-defined]
                await _until(lambda: lead_run.status is not RunStatus.RUNNING, HELD)
            return f"{first} {await agent.ask('Second?')}"

        async def payment(state: MessagesState) -> dict[str, Any]:
            await began.wait()
            if "yes" in str(interrupt("Pay 1000?")):
                PAID.append(1000)
            return {}

        asker, paying = h.wrap(kid, id="kid"), _graph(payment, keeps=False)

        async def node(state: MessagesState) -> dict[str, Any]:
            done, _ = await asyncio.gather(
                asker.run("go", user="ada"), paying.ainvoke({"messages": []})
            )
            return {"messages": [AIMessage(str(done.answer))]}

        lead = h.wrap(_graph(node), id="lead")
        result = await lead.run("go", user="ada")
        asked: list[str] = []
        while result.interrupt is not None and len(asked) < 6:
            asked.append(str(result.interrupt.question))
            await _until(lambda: all(r.status is not RunStatus.RUNNING for r in _runs(h)))
            answer = "no" if "Pay" in asked[-1] else "yes"
            result = await lead.resume(result.run_id, "answer", answer=answer, reviewer="ada")
        assert asked == ["First?", "Pay 1000?", "Second?"] and PAID == []
        assert result.answer == "yes yes"


async def test_a_question_waits_for_every_answered_sub_agent() -> None:
    """Two answered are at work (the second asked before the first was handed its answer): the
    question comes after both."""
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        began, may_end = ([asyncio.Event() for _ in range(2)] for _ in range(2))

        def working(n: int) -> Agent:
            async def kid(input: str, agent: Runtime) -> str:
                done = str(await agent.tools.call("pay", amount=n))
                began[n].set()
                await may_end[n].wait()
                return done

            return arm(h.wrap(kid, id=f"kid{n}"), [pay])

        one, other = _once_paused(working(0), working(1), [])
        asker = h.wrap(asks, id="asker")

        async def lead(input: str, agent: Runtime) -> str:
            async def third() -> str:
                if agent.attempt < 3:
                    return ""
                for event in began:
                    await event.wait()
                return str((await asker.run("go", user="ada")).answer)

            return " ".join(await asyncio.gather(one(agent), other(agent), third()))

        agent = h.wrap(lead, id="lead")
        run_id = (await agent.run("go", user="ada")).run_id
        await agent.resume(run_id, "approve", reviewer="ada")
        resumed = asyncio.create_task(agent.resume(run_id, "approve", reviewer="ada"))
        for event in may_end:
            await asyncio.wait({resumed}, timeout=0.05)
            assert not resumed.done()
            event.set()
        paused = await resumed
        assert paused.interrupt is not None and paused.interrupt.question == "Which?"
        done = await agent.resume(run_id, "answer", answer="that one", reviewer="ada")
        assert done.answer == "paid 0 paid 1 that one"
    assert sorted(PAID) == [0, 1]


async def test_a_question_waits_for_a_sub_agent_answered_as_it_waited() -> None:
    """One more is handed its answer as the question waits for the first: it waits for that one
    too."""
    runs = LocalRuns()
    async with Harness(config=Settings(), runs=runs) as h:
        began, may_end = ([asyncio.Event() for _ in range(2)] for _ in range(2))

        def working(n: int) -> Agent:
            async def kid(input: str, agent: Runtime) -> str:
                done = str(await agent.tools.call("pay", amount=n))
                began[n].set()
                await may_end[n].wait()
                return done

            return arm(h.wrap(kid, id=f"kid{n}"), [pay])

        one, other = _once_paused(working(0), working(1), [])
        asker, waits = h.wrap(asks, id="asker"), asyncio.Event()

        async def lead(input: str, agent: Runtime) -> str:
            async def late() -> str:
                if agent.attempt == 3:
                    await waits.wait()
                return str(await other(agent))

            async def third() -> str:
                if agent.attempt < 3:
                    return ""
                await began[0].wait()
                return str((await asker.run("go", user="ada")).answer)

            return " ".join(await asyncio.gather(one(agent), late(), third()))

        def asked() -> bool:
            return any(r.agent_id == "asker" and r.status is RunStatus.PAUSED for r in _runs(h))

        agent = h.wrap(lead, id="lead")
        run_id = (await agent.run("go", user="ada")).run_id
        await agent.resume(run_id, "approve", reviewer="ada")
        resumed = asyncio.create_task(agent.resume(run_id, "approve", reviewer="ada"))
        await _until(asked)
        await asyncio.sleep(0.02)
        waits.set()
        await began[1].wait()
        for event in may_end:
            await asyncio.wait({resumed}, timeout=0.05)
            assert not resumed.done()
            event.set()
        paused = await resumed
        assert paused.interrupt is not None and paused.interrupt.question == "Which?"
        done = await agent.resume(run_id, "answer", answer="that one", reviewer="ada")
        assert done.answer == "paid 0 paid 1 that one"
    assert sorted(PAID) == [0, 1]


@pytest.mark.parametrize("between", [0, 1, 2])
async def test_an_answered_sub_agent_that_asks_through_its_parent_does_not_wait_for_itself(
    between: int,
) -> None:
    """Its code asks with the run's own ``Runtime``, as a closure holds it, at work on an answer
    itself and under ``between`` agents, each handing it on: the question is asked."""
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        asked_of: list[Runtime] = []

        async def kid(input: str, agent: Runtime) -> str:
            first = await agent.ask("First?")
            return f"{first} {await asked_of[-1].ask('Through the run?')}"

        called = h.wrap(kid, id="kid")
        for n in range(between):
            called = _calling(h, called, f"between{n}")

        async def lead(input: str, agent: Runtime) -> str:
            asked_of.append(agent)
            return str((await called.run("go", user="ada")).answer)

        agent = h.wrap(lead, id="lead")
        asked: list[str] = []
        async with asyncio.timeout(SOON):
            result = await agent.run("go", user="ada")
            while result.interrupt is not None and len(asked) < 6:
                asked.append(str(result.interrupt.question))
                result = await agent.resume(result.run_id, "answer", answer="yes", reviewer="ada")
        assert asked == ["First?", "Through the run?"]
        assert result.status is RunStatus.SUCCESS


@pytest.mark.parametrize("limit", [None, 1.0])
async def test_sub_agents_that_wait_for_each_others_approval_wait_until_the_time_limit(
    limit: float | None,
) -> None:
    """Each, once answered, waits for the other to be: the other's question waits for it. No
    limit is set by default (``None``): the run goes on until someone stops it. At its limit it
    ends, its sub-agents with it, and the agent's next run is as any other."""
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        approved = [asyncio.Event() for _ in range(2)]

        def in_step(n: int) -> Agent:
            async def kid(input: str, agent: Runtime) -> str:
                done = str(await agent.tools.call("pay", amount=n))
                approved[n].set()
                await approved[1 - n].wait()
                return done

            return arm(h.wrap(kid, id=f"kid{n}"), [pay])

        kids = [in_step(n) for n in range(2)]

        async def both(input: str, agent: Runtime) -> str:
            async def second() -> str:  # asks with the first at work on its answer
                if agent.attempt == 1:
                    return ""
                await approved[0].wait()
                return str((await kids[1].run("go", user="ada")).answer)

            first, said = await asyncio.gather(kids[0].run("go", user="ada"), second())
            return f"{first.answer} {said}"

        lead = h.wrap(both, id="lead")
        paused = await lead.run("go", user="ada", run_timeout=limit)
        found = await h.runs.get(paused.run_id)
        assert found is not None and found.timeout_seconds == limit
        resumed = asyncio.create_task(lead.resume(paused.run_id, "approve", reviewer="ada"))
        if limit is None:
            await asyncio.wait({resumed}, timeout=0.3)
            assert not resumed.done()
            await lead.cancel(paused.run_id, reason="stuck")
        async with asyncio.timeout(SOON):
            ended = await resumed
        assert ended.status is (RunStatus.CANCELLED if limit is None else RunStatus.TIMEOUT)
        await asyncio.sleep(0.05)
        assert len(PAID) == 1 and len(_runs(h)) == 3
        assert all(r.status.final for r in _runs(h)), [(r.agent_id, r.status) for r in _runs(h)]
        PAID.clear()
        for event in approved:  # as if approved elsewhere: nothing to wait for
            event.set()
        result = await lead.run("go", user="ada", run_timeout=limit)
        for _ in range(2):
            result = await lead.resume(result.run_id, "approve", reviewer="ada")
        assert result.answer == "paid 0 paid 1" and sorted(PAID) == [0, 1]


async def test_a_question_waits_for_a_sub_agent_gone_on_with_after_a_crash() -> None:
    """The worker dies with ``first`` at work on its answer, what it did saved: the next one
    goes on with it, and a question waits for it then too."""
    runs = LocalRuns()
    async with Harness(config=Settings(), runs=runs) as h:
        beside = Beside(h, asks_at=3)
        run_id = (await beside.lead.start("go", user="ada")).id
        assert await _question(h, beside.lead, run_id) is not None
        await beside.lead.resume(run_id, "approve", reviewer="ada")
        claimed = await runs.claim("dying", ["lead"])
        assert claimed is not None
        job = Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
        dead = asyncio.create_task(beside.lead.execute(job))
        await beside.began.wait()
        runs._leases[run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
        beside.began.clear()
        working = asyncio.create_task(h.worker([beside.lead]).run_once())
        await beside.at_the_question()
        await asyncio.wait({working}, timeout=0.05)
        assert not working.done()
        beside.may_end.set()
        await working
        assert beside.came_to == (RunStatus.PAUSED, RunStatus.SUCCESS)
        await asyncio.gather(dead, return_exceptions=True)
        await beside.lead.resume(run_id, "answer", answer="that one", reviewer="ada")
        assert await _question(h, beside.lead, run_id) is None
        assert await _output(h, run_id) == "SUCCESS paid 1 that one"
    assert PAID == [1]


@pytest.mark.parametrize("how", ["cancelled", "out of time", "left", "scope", "released"])
@pytest.mark.parametrize("alone", [False, True])
async def test_a_run_stopped_as_a_question_waits_ends_as_one_that_only_calls_the_sub_agent(
    how: str, alone: bool
) -> None:
    """``alone``: nothing asked beside it, as it always ended."""
    runs = LocalRuns()
    ends = {"cancelled": RunStatus.CANCELLED, "out of time": RunStatus.TIMEOUT}
    async with Harness(config=Settings(), runs=runs) as h:
        beside = Beside(h, alone=alone)
        if how == "released":
            run_id = (await beside.lead.start("go", user="ada")).id
            worker = h.worker([beside.lead])
            assert await worker.run_once()
            await beside.lead.resume(run_id, "approve", reviewer="ada")
            working = asyncio.create_task(worker.run())
            await beside.at_the_question()
            worker.stop()
            worker.stop()  # at once
            await working
            assert beside.came_to == (RunStatus.QUEUED, RunStatus.CANCELLED)
        elif how == "scope":
            paused = await beside.lead.run("go", user="ada")
            scope = anyio.CancelScope()

            async def leaves() -> None:
                await beside.at_the_question()
                scope.cancel()

            leaving = asyncio.create_task(leaves())
            with scope:
                await beside.lead.resume(paused.run_id, "approve", reviewer="ada")
            await leaving
            assert scope.cancelled_caught
            assert beside.came_to == (RunStatus.CANCELLED, RunStatus.CANCELLED)
        else:
            run: dict[str, Any] = {"run_timeout": 2} if how == "out of time" else {}
            run_id, resumed = await beside.waiting(**run)
            if how == "cancelled":
                await beside.lead.cancel(run_id, reason="not needed")
            if how == "left":
                resumed.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await resumed
            else:
                assert (await resumed).status is ends[how]
            ended = ends.get(how, RunStatus.CANCELLED)
            assert beside.came_to == (ended, ended)
    assert PAID == [1]


async def test_a_callers_limit_around_a_question_includes_its_wait() -> None:
    """``asyncio.wait_for(second.run())``: the limit is reached as the question waits."""
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        beside = Beside(h, limit=0.1)
        _, resumed = await beside.waiting()
        async with asyncio.timeout(SOON):
            done = await resumed
        assert done.answer == "SUCCESS paid 1 no time"
    assert PAID == [1]


@pytest.mark.parametrize("how", ["alone", "grouped", "gathered"])
async def test_the_runs_code_is_given_the_error_of_a_sub_agent_a_question_waits_for(
    how: str,
) -> None:
    """The store refuses the sub-agent's end: the run fails with it as where nothing was asked
    beside it (a task group cancels the question), or — ``asyncio.gather`` leaves the question
    be — pauses, and its next attempt goes on from what the sub-agent did."""
    runs = Refusing()
    runs.refuses = "end"
    async with Harness(config=Settings(), runs=runs) as h:
        at_once = _grouped if how == "grouped" else asyncio.gather
        beside = Beside(h, alone=how == "alone", at_once=at_once)
        run_id, resumed = await beside.waiting()
        beside.may_end.set()
        ended = await resumed
        assert "the store is down" in repr(beside.saw[-1])
        assert ended.status is (RunStatus.PAUSED if how == "gathered" else RunStatus.ERROR)
        if how == "gathered":
            done = await beside.lead.resume(run_id, "answer", answer="that one", reviewer="ada")
            assert done.answer == "SUCCESS paid 1 that one"
    assert PAID == [1]


@pytest.mark.parametrize("how", ["cancelled", "limited", "left"])
@pytest.mark.parametrize("direct", [True, False])
async def test_a_question_waits_for_no_sub_agent_still_at_its_first_work(
    how: str, direct: bool
) -> None:
    """A sub-agent nobody answered, at work beside the question (asked by the run itself, or by
    another sub-agent): a monitor the run's code cancels, one under a limit of its caller's, one
    left alone. The question is not delayed by it, and it is cancelled as its caller says."""
    began, stopped, may_end = (asyncio.Event() for _ in range(3))

    async def works(input: str, agent: Runtime) -> str:
        began.set()
        try:
            await may_end.wait()
        except asyncio.CancelledError:
            stopped.set()
            raise
        return "done"

    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        asker, worker = h.wrap(asks, id="asker"), h.wrap(works, id="worker")

        async def lead(input: str, agent: Runtime) -> str:
            beside: asyncio.Task[Any] = asyncio.create_task(worker.run("go", user="ada"))
            await began.wait()
            if how == "limited":
                beside = asyncio.create_task(asyncio.wait_for(beside, 0.05))
            try:
                if direct:
                    return str(await agent.ask("Which?"))
                return str((await asker.run("go", user="ada")).answer)
            finally:
                if how == "cancelled":
                    beside.cancel()
                if how != "left":
                    await asyncio.gather(beside, return_exceptions=True)

        async with asyncio.timeout(SOON):
            paused = await h.wrap(lead, id="lead").run("go", user="ada")
        assert paused.interrupt is not None and paused.interrupt.question == "Which?"
        assert stopped.is_set() is (how != "left")
        may_end.set()


async def test_a_sub_agent_that_asks_again_does_not_wait_for_itself() -> None:
    """Two sub-agents, each asking twice, the second question of each while the other may be at
    work on its answer: every question is asked once."""
    runs = Slow()

    async def twice(input: str, agent: Runtime) -> str:
        first = await agent.ask(f"{agent.agent_id} one?")
        return f"{first} {await agent.ask(f'{agent.agent_id} two?')}"

    async with Harness(config=Settings(), runs=runs) as h:
        lead = gathering(h, [h.wrap(twice, id=name) for name in ("a", "b")])
        asked: list[str] = []
        async with asyncio.timeout(SOON):
            result = await lead.run("go", user="ada")
            while result.interrupt is not None and len(asked) < 8:
                asked.append(str(result.interrupt.question))
                result = await lead.resume(
                    result.run_id, "answer", answer=str(len(asked)), reviewer="ada"
                )
                await _until(lambda: runs.answered >= len(asked), HELD)
    assert sorted(asked) == ["a one?", "a two?", "b one?", "b two?"]
    given = [str(asked.index(q) + 1) for q in ("a one?", "a two?", "b one?", "b two?")]
    assert result.answer == " ".join(given)


# ------------------------------------------------------------------ an answer not handed on
def _once_paused(answered: Agent, asker: Agent, cut: list[str]) -> Any:
    """What calls ``answered`` and ``asker``: on the second attempt ``answered`` once the run has
    paused on ``asker``'s question, whose caller goes on a while past ``answered``'s (``cut``:
    it was stopped there)."""
    over = asyncio.Event()

    async def one(agent: Runtime) -> str:
        if agent.attempt == 2:
            await _until(lambda: agent.pending is not None)
        try:
            return str((await answered.run("go", user="ada")).answer)
        finally:
            if agent.attempt == 2:
                over.set()

    async def other(agent: Runtime) -> str:
        if agent.attempt == 1:
            await _until(lambda: agent.pending is not None)
        try:
            return str((await asker.run("go", user="ada")).answer)
        finally:
            if agent.attempt == 2:
                await over.wait()
                try:
                    await asyncio.sleep(0.02)
                except asyncio.CancelledError:
                    cut.append("asker's caller")
                    raise

    return one, other


@pytest.mark.parametrize("parent", ["function", "node", "nodes"])
async def test_an_answer_the_run_did_not_hand_on_waits_for_its_next_attempt(parent: str) -> None:
    """The run had paused on another question already: the sub-agent does not start, and its
    answer, kept, is given to it once — in a function, in one node of a graph that keeps
    checkpoints, and in a node of its own (a pause LangGraph knows, which asks nothing, and
    stops no node beside it)."""
    runs, cut = LocalRuns(), []
    async with Harness(config=Settings(), runs=runs) as h:
        answered, asker = payers(h, 2)
        one, other = _once_paused(answered, asker, cut)

        async def both(input: str, agent: Runtime) -> str:
            return " ".join(await asyncio.gather(one(agent), other(agent)))

        def node(*calls: Any) -> Any:
            async def called(state: MessagesState) -> dict[str, Any]:
                agent = _current()
                said = await asyncio.gather(*(call(agent) for call in calls))
                return {"messages": [AIMessage(" ".join(said))]}

            return called

        targets: dict[str, Callable[[], Any]] = {
            "function": lambda: both,
            "node": lambda: _graph(node(one, other)),
            "nodes": lambda: _graph(node(one), node(other)),
        }
        lead = h.wrap(targets[parent](), id="lead")
        paused = await lead.run("go", user="ada", thread="t")
        assert paused.interrupt is not None and paused.interrupt.tool_call is not None
        assert paused.interrupt.tool_call.args == {"amount": 0}
        paused = await lead.resume(paused.run_id, "approve", reviewer="ada")
        assert paused.interrupt is not None and paused.interrupt.tool_call is not None
        assert paused.interrupt.tool_call.args == {"amount": 1}
        assert PAID == []
        [refused] = [r for r in runs._runs.values() if r.agent_id == "kid0"]
        assert refused.status is RunStatus.PAUSED
        done = await lead.resume(paused.run_id, "approve", reviewer="ada")
        assert done.status is RunStatus.SUCCESS, done.error
        assert str(done.answer).endswith("paid 1")
    assert sorted(PAID) == [0, 1] and cut == []
    assert all(len(runs._resolutions[r]) == 1 for r in runs._resolutions if r != done.run_id)


async def test_sub_agents_one_at_a_time_in_a_graph_each_ask_and_pay_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One slot, and the graph's node calls its three sub-agents from another one each attempt:
    the one answered gets the slot once the next has asked, and runs as the graph resumes."""
    monkeypatch.setattr(admission, "ADMISSION", admission.Admission(start=1, ceiling=1))
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        kids = payers(h, 3)
        paid_at: list[int] = []

        async def node(state: MessagesState) -> dict[str, Any]:
            first = _current().attempt - 1
            order = [kids[(first + n) % 3] for n in range(3)]
            done = await asyncio.gather(
                *(kid.run("go", user="ada") for kid in order), return_exceptions=True
            )
            for one in done:
                if isinstance(one, BaseException):
                    raise one
            said = sorted(str(one.answer) for one in done if not isinstance(one, BaseException))
            return {"messages": [AIMessage(" ".join(said))]}

        lead = h.wrap(_graph(node), id="lead")
        result = await lead.run("go", user="ada", thread="t")
        asked = []
        while result.interrupt is not None and len(asked) < 9:
            assert result.interrupt.tool_call is not None
            asked.append(result.interrupt.tool_call.args["amount"])
            result = await lead.resume(result.run_id, "approve", reviewer="ada")
            paid_at.append(len(PAID))
        assert result.answer == "paid 0 paid 1 paid 2"
    assert asked == [0, 1, 2] and sorted(PAID) == [0, 1, 2]
    assert paid_at[0] == 0  # the one answered waited for the resume
