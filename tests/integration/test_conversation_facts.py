"""What every run is told of where its message stands among its user's chats (``chats``), on
every adapter, memory on or off: a conversation's first message is told it is the first, and
what the user's previous conversation ended with and when; a later message with memory off is
told when each earlier turn was asked and the steps it took, from the run store — kept in this
process, or read from the run's event log in another. Never another user's conversation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import deployment
from tests.integration.test_conversation import forget, told
from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.memory import NOW, FakeMemoryService
from tests.support.planned import PlannedChat
from tests.support.runlog import LoggedRuns
from trellis import Harness, Hooks, ReAct, Runtime, ask_user, tool
from trellis.contracts import RunStatus
from trellis.harness import chats, history, snapshots

#: memory on; memory off (the run store in this process); and memory off with the turn asked in
#: another process (a harness of its own on the same run store, which keeps runs' events)
SETUPS = ["memory", "off", "store"]
#: The adapters whose framework keeps a session of the conversation that a later turn
#: continues, holding the earlier turns' calls (``Runtime.continued``): with the setups where it
#: is continued — Claude's in another process too (its session is kept past a turn's end in the
#: run store), Kimi's in the process that kept it. The list says those turns' times, not their
#: steps: the session has them (its contract tests: ``test_native_*``).
CONTINUED = {"claude_agent_sdk": {"off", "store"}, "kimi": {"off"}}
STOCK = ("stock", {"sku": "SKU-22"})


@tool(side_effects="read")
def stock(sku: str) -> str:
    """The units of a SKU in stock (sku: a SKU, such as SKU-22)."""
    return f"{sku}: 140 units in Hartford"


def unreadable(framework: str) -> str:
    """What a run with memory off is told of the user's other chats: read only through
    ``list_runs``, which every arm here has — a graph built by hand (``graph``) binds it with
    the harness's tools."""
    return chats.UNREADABLE_LISTED


async def _context_reader(h: Harness, tools: list[Any], tmp: Path, plan: Any, **_: Any) -> Any:
    """A function target that keeps the context it was given, as its model would read it."""
    seen: list[str] = []

    async def follow(input: Any, agent: Runtime) -> str:
        for name, args in plan:
            await agent.tools.call(name, **args)
        seen.append(f"{agent.context or ''}\n{input}")
        return "Done."

    follow.seen = seen  # type: ignore[attr-defined]
    return follow, tools


class _Read:
    """What a function target read (as :func:`told` reads a model)."""

    def __init__(self, target: Any) -> None:
        self.target = target

    def said(self) -> str:
        return "\n".join(self.target.seen)

    @property
    def seen(self) -> list[Any]:
        return self.target.seen


class Chats:
    """One setup's harnesses, and an agent of ``framework`` in each (built with ``plan``)."""

    def __init__(self, request: pytest.FixtureRequest, setup: str, tmp: Path) -> None:
        self.request, self.setup, self.tmp = request, setup, tmp
        # the memory service is deployed in every setup; memory off is the agent's
        # ``without={"memory"}``
        self.memory = FakeMemoryService()
        self.store = LoggedRuns()
        self.seen: list[Any] = []
        self.made: list[Harness] = []

    def harness(self) -> Harness:
        made = Harness(
            config=deployment(self.request), memory=self.memory.client(), runs=self.store
        )
        self.made.append(made)
        return made

    async def agent(self, h: Harness, framework: str, plan: list[Any], **bound: Any) -> Any:
        if framework == "function":
            target, tools = await _context_reader(h, [stock], self.tmp, plan)
            self.seen.append(_Read(target))
        else:
            target, tools = await BUILDERS[framework](
                h, [stock], self.tmp, plan, seen=self.seen, **bound
            )
        without = set() if self.setup == "memory" else {"memory"}
        return arm(h.wrap(target, id=f"chats-{framework}", without=without), tools)

    async def aclose(self) -> None:
        for h in self.made:
            await h.aclose()


@pytest.fixture
async def setting(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Any]:
    made: list[Chats] = []

    def make(setup: str) -> Chats:
        made.append(Chats(request, setup, tmp_path))
        return made[-1]

    yield make
    for chats_ in made:
        await chats_.aclose()


def _said_in(said: str, sent: str) -> bool:
    """Whether ``sent`` (what the model read, :func:`told`) holds ``said``: as it is, or as a
    string in JSON (an adapter's request, recorded)."""
    return said in sent or json.dumps(said)[1:-1] in sent


async def _asked(agent: Any, text: str, *, user: str, thread: str) -> Any:
    result = await agent.run(text, user=user, thread=thread)
    assert result.status is RunStatus.SUCCESS, result.error
    await agent.harness.writes.drain()
    return result


@pytest.mark.host_execution
@pytest.mark.parametrize("setup", SETUPS)
@pytest.mark.parametrize("framework", sorted(BUILDERS))
async def test_a_new_conversations_first_message_is_told_it_is_first_and_the_last_one(
    setting: Any, framework: str, setup: str
) -> None:
    """Report 1 and 2: in a new conversation, "what was my previous question?" is answered from
    what the run is told — with memory, the last message of the user's previous conversation and
    when; with memory off, that the other conversations cannot be read (each thread sees only
    itself) — and "what was my previous question in this thread?" from being told this is its
    first."""
    world = setting(setup)
    h = world.harness()
    agent = await world.agent(h, framework, [])
    await _asked(agent, "How many units of SKU-22 are in stock?", user="ada", thread="a")
    last = await _asked(agent, "Which carrier should I use for Boston?", user="ada", thread="a")
    forget(world.seen)
    await _asked(agent, "what was my previous question?", user="ada", thread="b")
    sent = told(world.seen)
    assert chats.FIRST in sent
    if setup == "memory":
        assert "Which carrier should I use for Boston?" in sent
        assert snapshots.said_at(datetime.fromisoformat(NOW), None) in sent
    else:  # memory off: thread b sees only itself, and is told the rest is list_runs'
        assert unreadable(framework) in sent and "Which carrier" not in sent
    assert last.status is RunStatus.SUCCESS
    # another user's conversations are never theirs to be told
    forget(world.seen)
    await _asked(agent, "what was my previous question?", user="bob", thread="b")
    sent = told(world.seen)
    nothing = chats.NONE_BEFORE if setup == "memory" else unreadable(framework)
    assert chats.FIRST in sent and "Which carrier" not in sent and nothing in sent
    # a later message of the conversation is not its first (Kimi's session replays the turn
    # before, with what it was told then: only what came after it is this turn's)
    forget(world.seen)
    await _asked(agent, "and before that?", user="ada", thread="b")
    assert chats.FIRST not in told(world.seen).rpartition("what was my previous question?")[2]


@pytest.mark.parametrize("binds", [False, True])
async def test_a_graph_built_by_hand_is_told_list_runs_reads_other_chats_where_it_binds_it(
    setting: Any, binds: bool
) -> None:
    """H2: a graph built by hand binds its tools as it is built: one that binds ``list_runs``
    (the harness's tools, as ``h.harness_tools()`` has them) is told the user's other
    conversations are read through it — as it is told how to read this chat's turns past the
    list —; one that does not bind it is told they cannot be read here."""
    world = setting("off")
    h = world.harness()
    agent = await world.agent(h, "graph", [], **({} if binds else {"unbound": ["runs"]}))
    await _asked(agent, "what was my previous question?", user="ada", thread="b")
    sent = told(world.seen)
    said = chats.UNREADABLE_LISTED if binds else chats.UNREADABLE
    assert _said_in(said, sent), sent[-1500:]


@pytest.mark.host_execution
@pytest.mark.parametrize("setup", ["off", "store"])
@pytest.mark.parametrize("framework", sorted(BUILDERS))
async def test_with_memory_off_a_later_message_is_told_each_earlier_turns_time_and_steps(
    setting: Any, framework: str, setup: str
) -> None:
    """Report 3 with memory off: "what steps did you follow?" — for the last answer or an
    earlier one — is answered from what was recorded: each earlier turn's question, when it was
    asked and its tool calls, in this process (its transcript) or another (the event log)."""
    world = setting(setup)
    h = world.harness()
    agent = await world.agent(h, framework, [STOCK])
    first = await _asked(agent, "How many units of SKU-22 are in stock?", user="ada", thread="a")
    if setup == "store":  # the next turn runs in another process: nothing of it kept there
        h = world.harness()
        agent = await world.agent(h, framework, [])
    forget(world.seen)
    await _asked(agent, "what steps did you follow?", user="ada", thread="a")
    sent = told(world.seen)
    record = await h.runs.get(first.run_id)
    assert record is not None
    assert snapshots.said_at(record.created_at, None) in sent
    step = 'stock(sku="SKU-22")'
    listed = _said_in(step, sent)
    if setup in CONTINUED.get(framework, ()):  # the session holds the step: not said twice
        assert not listed and chats.TIMES.format(which="earlier") in sent
    else:
        assert listed
    # with memory off, nothing the run notes is called memory's: marked off as the run's own,
    # where the adapter marks it (a function reads it as given; Claude's hook adds it as is)
    assert history.ASKED_WITH.partition("\n")[0] not in sent and "What memory holds" not in sent
    if framework not in UNMARKED:
        assert _said_in(history.NOTED_WITH.partition("{context}")[0], sent)


#: The adapters whose context is not marked off before the question: a function's, read as it
#: is given (``Runtime.context``); Claude's, which its ``UserPromptSubmit`` hook adds as it is; a
#: graph built by hand, whose model calls no middleware of the harness's sees (a system message).
UNMARKED = {"function", "claude_agent_sdk", "graph"}


async def test_with_memory_a_functions_tool_calls_are_its_turns_steps(setting: Any) -> None:
    """Report 3 with memory, a function target: the calls it made through ``agent.tools`` are
    written with its turn, as any framework's reported calls are, so memory's steps list of the
    turn names them in a later turn ("what steps did you follow?")."""
    world = setting("memory")
    h = world.harness()
    agent = await world.agent(h, "function", [STOCK])
    await _asked(agent, "How many units of SKU-22 are in stock?", user="ada", thread="a")
    [said] = world.memory.threads.values()
    calls = [c for m in said for c in m.get("tool_calls") or ()]
    assert [(c["name"], c["arguments"]) for c in calls] == [("stock", {"sku": "SKU-22"})]
    assert [m["role"] for m in said] == ["USER", "ASSISTANT", "TOOL", "ASSISTANT"]


#: Memory on, and memory off (the agent's ``without={"memory"}``, the memory service still
#: deployed and the run store on).
CONFIGURATIONS = ["memory", "off"]
#: The adapters that ask with a question tool of their own (``AskUserQuestion``), not
#: ``ask_user``: their questions are covered by their own suites.
OWN_QUESTION_TOOL = {"claude_agent_sdk", "kimi"}
#: The graphs built here binding their tools as they are built, without the harness's middleware:
#: they get no memory tool (``h.harness_tools()`` gives one; ``docs/frameworks``).
BOUND_AT_BUILD = {"langgraph", "graph", "deepagents"}
CALLED: list[str] = []
PAID: list[int] = []


@tool(side_effects="read")
def counted_stock(sku: str) -> str:
    """The units of a SKU in stock (sku: a SKU, such as SKU-22)."""
    CALLED.append(sku)
    return f"{sku}: 140 units in Hartford"


@tool(side_effects="write")
def pay(amount: int) -> str:
    """Pay an amount (amount: whole units, such as 5)."""
    PAID.append(amount)
    return f"paid {amount}"


class _Offered(Hooks):
    """The harness tools each run is offered, by run."""

    def __init__(self) -> None:
        self.offered: dict[str, set[str]] = {}

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.offered[run.run_id] = set(run.toolbox)


@pytest.mark.host_execution
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("framework", sorted(BUILDERS))
async def test_every_adapter_with_memory_on_and_off(
    request: pytest.FixtureRequest, tmp_path: Path, framework: str, configuration: str
) -> None:
    """Everything works with memory off, as with it on, on every adapter: a plain answer with a
    tool call; an approval that pauses and resumes (allowed once; allowed for the
    conversation); ``ask_user`` and its answer; the thread's earlier turns ("what was my
    previous question?" in its middle, "is this my first question?" at its start); "what steps
    did you follow?"; the agent's tools offered, and no memory tool with memory off. No error,
    no hang."""
    memory = FakeMemoryService()
    seen: list[Any] = []
    offered = _Offered()
    without = set() if configuration == "memory" else {"memory"}
    async with Harness(config=deployment(request), memory=memory.client()) as h:

        async def built(name: str, plan: list[Any], *more: Any) -> Any:
            tools = [counted_stock, pay, *more]
            if framework == "function":
                target, tools = await _context_reader(h, tools, tmp_path, plan)
                seen.append(_Read(target))
            else:
                target, tools = await BUILDERS[framework](h, tools, tmp_path, plan, seen=seen)
            wrapped = h.wrap(target, id=f"cfg-{framework}-{name}", without=without, hooks=[offered])
            return arm(wrapped, tools)

        async def asked(agent: Any, text: str, thread: str) -> tuple[Any, str]:
            forget(seen)
            result = await asyncio.wait_for(agent.run(text, user="ada", thread=thread), 120)
            assert result.status in (RunStatus.SUCCESS, RunStatus.PAUSED), result.error
            await h.writes.drain()
            return result, told(seen)

        async def resumed(agent: Any, result: Any, *args: Any, **given: Any) -> Any:
            assert result.status is RunStatus.PAUSED and result.interrupt is not None, result
            done = await asyncio.wait_for(
                agent.resume(result.interrupt.interrupt_id, *args, reviewer="ada", **given), 120
            )
            await h.writes.drain()
            return done

        # a plain answer with a tool call; the agent's tools offered, no memory tool when off
        CALLED.clear()
        agent = await built("stock", [("counted_stock", {"sku": "SKU-22"})])
        first, sent = await asked(agent, "How many units of SKU-22 are in stock?", "a")
        assert first.status is RunStatus.SUCCESS and CALLED == ["SKU-22"]
        tools = offered.offered[first.run_id]
        assert {"counted_stock", "pay"} <= tools
        memory_tools = any(t.startswith("memory_") for t in tools)
        if configuration == "off":
            assert not memory_tools
        elif framework not in BOUND_AT_BUILD:  # a graph that binds its tools as it is built
            assert memory_tools  # takes the harness's only through ``h.harness_tools()``
        # "is this my first question?" at the start: told it is the first
        assert chats.FIRST in sent
        # in its middle: "what was my previous question?" — the earlier question is there
        mid, sent = await asked(agent, "what was my previous question?", "a")
        assert mid.status is RunStatus.SUCCESS
        assert "How many units of SKU-22 are in stock?" in sent
        assert chats.FIRST not in sent.rpartition("How many units of SKU-22")[2]
        # "what steps did you follow?" — with memory off, from the run store's record (with
        # memory on, memory's steps list: the service's, which this fake does not render)
        steps, sent = await asked(agent, "what steps did you follow?", "a")
        assert steps.status is RunStatus.SUCCESS
        if configuration == "off":
            step = 'counted_stock(sku="SKU-22") ok'
            listed = _said_in(step, sent)
            # where the session holds the step it is not said twice: its time is
            assert listed is ("off" not in CONTINUED.get(framework, ())), sent
        # another thread with memory off: it cannot know thread a, and is told to say so
        if configuration == "off":
            _, sent = await asked(agent, "what was my previous question?", "b")
            assert unreadable(framework) in sent and "How many units" not in sent
        # an approval allowed for the conversation: the second payment is not asked
        PAID.clear()
        payer = await built("conv", [("pay", {"amount": 5}), ("pay", {"amount": 6})])
        paused, _ = await asked(payer, "pay 5 then 6", "c")
        done = await resumed(payer, paused, "approve", remember="run")
        assert done.status is RunStatus.SUCCESS and PAID == [5, 6], done
        # allowed once: the second payment is asked again
        PAID.clear()
        payer = await built("once", [("pay", {"amount": 7}), ("pay", {"amount": 8})])
        paused, _ = await asked(payer, "pay 7 then 8", "d")
        again = await resumed(payer, paused, "approve")
        done = await resumed(payer, again, "approve")
        assert done.status is RunStatus.SUCCESS and PAID == [7, 8], done
        # ask_user and its answer
        if framework not in OWN_QUESTION_TOOL:
            # (a run started from code is read by nobody: the app gives it ``ask_user()``)
            asker = await built("ask", [("ask_user", {"question": "Which size?"})], ask_user())
            paused, _ = await asked(asker, "order a shirt", "e")
            done = await resumed(asker, paused, "answer", answer="M")
            assert done.status is RunStatus.SUCCESS, done


@pytest.mark.parametrize("timed", [False, True])
async def test_a_first_messages_read_of_the_last_chat_overlaps_the_context_call(
    request: pytest.FixtureRequest, timed: bool
) -> None:
    """A conversation's first message reads what the user's previous conversation ended with
    while memory builds its context, not after it; and reads the message itself for its time
    only when the search does not give it (``said_at``)."""
    memory = FakeMemoryService(said_at_on_search=timed)
    seen: list[str | None] = []

    async def answer(input: Any, agent: Runtime) -> str:
        seen.append(agent.context)
        return "ok"

    async with Harness(config=deployment(request), memory=memory.client()) as h:
        agent = h.wrap(answer, id="overlap")
        await agent.run("Which carrier?", user="ada", thread="a")
        await h.writes.drain()
        memory.timeline.clear()
        memory.slow = {"context": 0.2}
        await agent.run("what was my previous question?", user="ada", thread="b")
    calls = [t for t in memory.timeline if t[1:] in ("context", "call_agent_tool", "message")]
    # the search began before the context call was answered
    assert calls.index("+call_agent_tool") < calls.index("-context"), calls
    assert ("+message" in calls) is not timed, calls  # the time read only where not given
    assert seen[-1] is not None and '"Which carrier?"' in seen[-1]


async def test_memorys_window_without_the_latest_turn_gets_it_from_the_run_store_elsewhere(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ReAct, memory on: a turn whose transcript is still on its way to memory (its write past
    the turn's deadline, queued) is the latest of the conversation; the next turn, run by
    another process, gets memory's window and that turn after it from the run store — so
    "what was my previous question?" is sent the turn just before, not an older one."""
    from trellis.harness import agent as agent_module

    monkeypatch.setattr(agent_module, "TURN_WRITE_SECONDS", 0.05)
    memory, runs = FakeMemoryService(), LoggedRuns()
    first_model = PlannedChat([])
    async with Harness(config=deployment(request), memory=memory.client(), runs=runs) as one:
        agent = one.wrap(ReAct(system_prompt="s", model=first_model), id="late")
        await agent.run("Q1: how many units of SKU-22?", user="ada", thread="a")
        await one.writes.drain()
        memory.slow = {"messages": 0.5}  # the next turn's write lands after the turn returns
        await agent.run("Q2: and the lead time?", user="ada", thread="a")
        model = PlannedChat([])
        async with Harness(config=deployment(request), memory=memory.client(), runs=runs) as two:
            other = two.wrap(ReAct(system_prompt="s", model=model), id="late")  # elsewhere
            await other.run("what was my previous question?", user="ada", thread="a")
        await one.writes.drain()
    # the later turn's context was asked while Q2's write was still on its way
    timeline = memory.timeline
    asked = max(n for n, t in enumerate(timeline) if t == "-context")
    assert asked < max(n for n, t in enumerate(timeline) if t == "-messages"), timeline
    sent = [m["content"] for m in model.requests[-1]["messages"] if m["role"] == "user"]
    texts = [c if isinstance(c, str) else c[-1]["text"] for c in sent]
    assert texts == [
        "Q1: how many units of SKU-22?",
        "Q2: and the lead time?",
        "what was my previous question?",
    ], texts
