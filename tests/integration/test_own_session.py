"""With memory off, a conversation on ReAct, ReAct with a Deep Agents capability, a Deep Agents
graph and the OpenAI Agents SDK continues its framework's own session from turn to turn, as
Claude's and Kimi's sessions are continued (``Adapter.sessions``, ``Runtime.continued``): the
next turn's model is sent what the framework itself kept of the conversation — every turn,
every tool call with its result, the call a person approved — in this process and after a
restart (a fresh harness on the same run store), and a Deep Agents conversation grown past its
summarization trigger carries Deep Agents' own summary to the next turn.

Each test reads what the scripted model is SENT at the later turn (its recorded requests), never
the wording of an answer. They fail on ``main`` (the owner's decision of 2026-11-29: "with memory
off, whatever Claude and Kimi can do"), and are marked ``xfail(strict=True)`` until the change
that makes them pass lands.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Final

import pytest
from agents import Agent as OpenAIAgent
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tests.integration.test_conversation import forget, requests
from tests.support.adapters import SYSTEM
from tests.support.arm import arm, native_tools
from tests.support.chat_model import SAVED, KeyedChatModel
from tests.support.planned import (
    SUMMARIZE,
    PlannedChat,
    PlannedChatModel,
    PlannedModel,
    _Planned,
)
from tests.support.runlog import LoggedRuns
from trellis import Harness, ReAct, Settings, tool
from trellis.contracts import RunEventType, RunStatus
from trellis.harness import figures, snapshots
from trellis.harness.automatic import JournalBackend
from trellis.harness.identity import conversation_key
from trellis.harness.tools import bridge

THREAD: Final = "own-7"
#: ReAct; ReAct with a Deep Agents capability (``backend=``: Deep Agents from its first step);
#: a Deep Agents graph (``create_deep_agent``); the OpenAI Agents SDK
FRAMEWORKS: Final = ["react", "react_deep", "deepagents", "openai_agents"]
#: more steps than the 24-call turn needs, on every framework (ReAct's ``max_steps`` is 12 by
#: default, the SDK's ``max_turns`` 10)
STEPS: Final = 80
#: turns of the long conversation: past ``conversation.EARLIER_RUNS`` (10)
TURNS: Final = 25
LOCKER: Final = "LOCKER-4242-ZETA"
#: the model's context window, known as a real model's is (ReAct's ``context_window``, the
#: Deep Agents stand-in's LangChain profile): the harness then replays each earlier turn whole
#: where it kept it, fitted to the window (``Agent.recalled``) — the best it does today
KNOWN_WINDOW: Final = 128_000
CALLS: Final = 24

OWN_SESSION = pytest.mark.xfail(
    strict=True,
    reason="with memory off OpenAI Agents gets the harness's shortened replay of the run store, "
    "not the SDK's own session (own-session step 2)",
)
#: Each framework in this process and after a restart; OpenAI Agents marked until step 2.
CASES: Final = [
    pytest.param(
        framework,
        restart,
        id=f"{framework}-{'restarted' if restart else 'same-process'}",
        marks=(OWN_SESSION,) if framework == "openai_agents" else (),
    )
    for framework in FRAMEWORKS
    for restart in (False, True)
]


@tool(side_effects="read")
def quote(n: int) -> str:
    """The current quote of item n (n: a whole number from 1 to 24)."""
    return f"QT{n:02d}=price {n * 7}"


@tool(side_effects="write")
def pay(amount: int) -> str:
    """Pay an amount (amount: whole units, such as 5)."""
    return f"paid {amount}"


class _Summarizing(PlannedChatModel):
    """The Deep Agents stand-in, answering a summarization request (Deep Agents' own
    middleware's) with a summary that names itself: ``SUMMARY-<n>``, n counting the summaries
    it wrote — so a later request shows which one it carries."""

    summaries: int = 0

    def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        if messages and SUMMARIZE in str(messages[-1].content):
            self.summaries += 1
            self.turns = [f"SUMMARY-{self.summaries}: the user told facts."]
            self.seen.append(list(messages))
            self.requests.append(kwargs)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(self.turns[0]))])
        return super()._generate(messages, *args, **kwargs)


async def _built(
    h: Harness,
    framework: str,
    plan: list[Any],
    tools: list[Any],
    seen: list[Any],
    *,
    profile: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """The target of ``framework`` following ``plan`` with the existing planned stand-ins
    (``tests.support.planned``), its model put in ``seen``, and its framework options."""
    if framework in ("react", "react_deep"):
        model = PlannedChat(plan)
        seen.append(model)
        deep = {"backend": JournalBackend()} if framework == "react_deep" else {}
        window = (profile or {}).get("max_input_tokens", KNOWN_WINDOW)
        react = ReAct(
            system_prompt=SYSTEM, model=model, max_steps=STEPS, context_window=window, **deep
        )
        return react, {}
    if framework == "deepagents":
        model = _Summarizing(plan=plan, profile=profile or {"max_input_tokens": KNOWN_WINDOW})
        seen.append(model)
        built = await native_tools(h, *tools, framework="deepagents")
        return create_deep_agent(model=model, tools=built, system_prompt=SYSTEM), {}
    model = PlannedModel(plan)
    seen.append(model)
    return OpenAIAgent(name="worker", instructions=SYSTEM, model=model), {"max_turns": STEPS}


class _Conversation:
    """One conversation (user ``ada``, thread :data:`THREAD`) of an agent of ``framework``,
    memory off; :meth:`restarted` makes the next turn run in a fresh harness on the same run
    store, as a restarted process (or another replica) runs it."""

    def __init__(
        self, h: Harness, framework: str, plan: list[Any], tools: list[Any], **build: Any
    ) -> None:
        self.h, self.framework, self.plan, self.tools, self.build = h, framework, plan, tools, build
        self.seen: list[Any] = []
        self.made: list[Harness] = []
        self.agent: Any = None

    async def wrapped(self, h: Harness) -> Any:
        target, options = await _built(
            h, self.framework, self.plan, self.tools, self.seen, **self.build
        )
        agent = h.wrap(
            target,
            id=f"own-{self.framework}",
            without={"memory"},
            framework_options=options or None,
        )
        return arm(agent, self.tools)

    async def started(self) -> _Conversation:
        self.agent = await self.wrapped(self.h)
        return self

    async def restarted(self) -> None:
        """A fresh harness on the same run store, and a fresh agent (its model new too)."""
        await self.agent.aclose()
        fresh = Harness(config=Settings(), runs=self.h.runs)
        self.made.append(fresh)
        self.agent = await self.wrapped(fresh)

    async def said(self, text: str, *, paused: bool = False) -> tuple[Any, list[str]]:
        """``text`` asked as the conversation's next turn: its result, and what its model was
        sent in each call of the turn."""
        forget(self.seen)
        result = await asyncio.wait_for(self.agent.run(text, user="ada", thread=THREAD), 120)
        allowed = (RunStatus.SUCCESS, RunStatus.PAUSED) if paused else (RunStatus.SUCCESS,)
        assert result.status in allowed, result.error
        return result, requests(self.seen)

    async def close(self) -> None:
        await self.agent.aclose()
        for h in self.made:
            await h.aclose()


# --------------------------------------------------------------------------- a. 25 turns
@pytest.mark.parametrize(("framework", "restart"), CASES)
async def test_a_value_said_at_turn_one_reaches_the_model_at_turn_25(
    harness: Harness, framework: str, restart: bool
) -> None:
    """The user says a value at turn 1; 23 turns follow; at turn 25 (past the 10 turns the
    harness's replay holds) the model is sent it — the framework's own session holds every
    turn, as Claude's continued session does."""
    chat = await _Conversation(harness, framework, [], []).started()
    try:
        await chat.said(f"Remember this: my locker code is {LOCKER}.")
        for n in range(2, TURNS):
            await chat.said(f"Note {n}: nothing important.")
        if restart:
            await chat.restarted()
        _, sent = await chat.said("What is my locker code?")
        assert LOCKER in sent[0], f"turn 25's first request lacks turn 1: {sent[0][:600]}"
    finally:
        await chat.close()


# --------------------------------------------------------------------------- b. 24 calls
@pytest.mark.parametrize(("framework", "restart"), CASES)
async def test_after_a_turn_of_24_calls_the_next_turn_holds_every_call_and_result(
    harness: Harness, framework: str, restart: bool
) -> None:
    """A turn makes 24 tool calls; the next turn's first model request holds all 24 calls with
    their results (``QT01``..``QT24``), not the first 12 of a steps list and "13 more"."""
    plan = [("quote", {"n": n}) for n in range(1, CALLS + 1)]
    chat = await _Conversation(harness, framework, plan, [quote]).started()
    try:
        await chat.said("Check the quote of every item, 1 to 24.")
        if restart:
            await chat.restarted()
        _, sent = await chat.said("Which tools did you call, and how many steps was that?")
        missing = [n for n in range(1, CALLS + 1) if f"QT{n:02d}=price" not in sent[0]]
        assert not missing, f"results missing from the next turn's input: {missing}"
    finally:
        await chat.close()


# --------------------------------------------------------------------------- c. an approval
#: A call named with a mention of its approval within this many characters, either way.
NEAR: Final = 300


def _approval_of(call: str, sent: str) -> bool:
    """Whether ``sent`` names ``call`` and its approval together (within :data:`NEAR`)."""
    near = rf"{call}.{{0,{NEAR}}}approv|approv.{{0,{NEAR}}}{call}"
    return re.search(near, sent, re.IGNORECASE | re.DOTALL) is not None


@pytest.mark.parametrize(("framework", "restart"), CASES)
async def test_the_next_turn_can_tell_which_call_waited_for_a_persons_approval(
    harness: Harness, framework: str, restart: bool
) -> None:
    """A turn's call to ``pay`` waits for a person's approval and is approved; the next
    turn's first model request names that call with its approval (as Claude's session holds
    "Waiting for a person's approval." as the call's first result and the resume note), so
    the model can say which step needed the approval. The question asked does not use the
    words itself."""
    chat = await _Conversation(harness, framework, [("pay", {"amount": 5})], [pay]).started()
    try:
        paused, _ = await chat.said("Settle invoice 9 for 5.", paused=True)
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused
        done = await asyncio.wait_for(
            chat.agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada"), 120
        )
        assert done.status is RunStatus.SUCCESS, done.error
        if restart:
            await chat.restarted()
        # (a model that no longer sees the result makes the call again: that turn pauses)
        _, sent = await chat.said("At which of your steps did I have to sign off?", paused=True)
        assert "paid 5" in sent[0], (
            f"the approved call's result is not in the input: {sent[0][:600]}"
        )
        assert _approval_of("pay", sent[0]), f"no approval named with pay: {sent[0][:1500]}"
    finally:
        await chat.close()


# --------------------------------------------------------------------------- e. summarization
#: The stand-in's window: Deep Agents' own summarization middleware takes its trigger from it
#: (``compute_summarization_defaults``: 85% of it) — a Deep Agents graph's LangChain profile;
#: ReAct's ``context_window``, which places Deep Agents' summarization only from
#: ``automatic.MIN_WINDOW`` (32 000) up.
WINDOW: Final = {"deepagents": 12_000, "react_deep": 40_000}
#: One turn's message: a fact and filler (about 1 500 tokens; three times that for ReAct).
FILLER: Final = {"deepagents": "filler " * 850, "react_deep": "filler " * 2_550}
LONG_TURNS: Final = 12
#: The summaries written, across processes (a restarted agent's model counts on).
TALLY: list[int] = [0]


_PLANNED_NEXT: Final = _Planned.next


def _numbered_next(self: _Planned, body: dict[str, Any]) -> Any:
    """ReAct's planned script, answering a summarization request with ``SUMMARY-<n>``."""
    messages = body.get("messages") or []
    if messages and SUMMARIZE in str(messages[-1].get("content")):
        TALLY[0] += 1
        return f"SUMMARY-{TALLY[0]}: the user told facts."
    return _PLANNED_NEXT(self, body)


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "restarted"])
@pytest.mark.parametrize("framework", ["deepagents", "react_deep"])
async def test_deep_agents_own_summary_is_carried_to_the_next_turn(
    harness: Harness, framework: str, restart: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Deep Agents conversation grows past its summarization trigger: Deep Agents' own
    middleware summarizes it once (``SUMMARY-1``), and the next turn — in this process, or
    after a restart — is sent that summary and is not summarized again from the whole chat:
    the summary is the conversation's state, carried as Deep Agents carries it in its thread
    (``_summarization_event``). ``FitWindow`` stays the guard it is (it leaves the turns to
    the summarization)."""
    TALLY[0] = 0
    if framework == "react_deep":  # the summaries numbered in ReAct's script too
        monkeypatch.setattr(_Planned, "next", _numbered_next)
    build = {"profile": {"max_input_tokens": WINDOW[framework]}}
    chat = await _Conversation(harness, framework, [], [], **build).started()
    summaries: list[list[str]] = []  # per turn: the summaries asked for in it
    carried: list[list[str]] = []  # per turn: the summaries its first answering request held
    try:
        for n in range(1, LONG_TURNS + 1):
            _, sent = await chat.said(f"Fact {n}: the code word is WORD-{n}. {FILLER[framework]}")
            asked = [s for s in sent if SUMMARIZE in s]
            answering = [s for s in sent if SUMMARIZE not in s]
            summaries.append([s[:40] for s in asked])
            carried.append(sorted(set(re.findall(r"SUMMARY-\d+", answering[0]))))
            if restart and asked and len([t for t in summaries if t]) == 1:
                await chat.restarted()  # the turn after the first summary: another process
        trace = json.dumps({"summarized": [len(s) for s in summaries], "carried": carried})
        made = [n for n, asked in enumerate(summaries) if asked]
        assert made, f"Deep Agents never summarized the conversation: {trace}"
        first = made[0]
        assert first + 1 < LONG_TURNS, trace
        # the turn after the first summary is sent that summary...
        assert "SUMMARY-1" in carried[first + 1], trace
        # ...and is not summarized again from the whole chat at once
        assert not summaries[first + 1], trace
    finally:
        await chat.close()


# --------------------------------------------------------------------------- the turn's time
LANGGRAPH: Final = ["react", "react_deep", "deepagents"]


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "restarted"])
@pytest.mark.parametrize("framework", LANGGRAPH)
async def test_the_session_holds_when_each_turn_was_asked(
    harness: Harness, framework: str, restart: bool
) -> None:
    """At turn 25 a model asked "on what day did I ask about the locker?" is sent turn 1's
    time, as ``chats`` says a turn's time — the session holds it with the question, written
    once — while the run's recorded input stays the user's own words."""
    chat = await _Conversation(harness, framework, [], []).started()
    try:
        asked = f"Remember this: my locker code is {LOCKER}."
        first, _ = await chat.said(asked)
        record = await harness.runs.get(first.run_id, tenant="default")
        assert record is not None and record.input == asked  # as the user said it
        for n in range(2, TURNS):
            await chat.said(f"Note {n}: nothing important.")
        if restart:
            await chat.restarted()
        _, sent = await chat.said("On what day did I ask you to remember the locker code?")
        when = snapshots.said_at(record.created_at, None)
        assert f"[asked {when}]" in sent[0] and LOCKER in sent[0], sent[0][:800]
    finally:
        await chat.close()


# --------------------------------------------------------------------------- the approval line
ROWS: Final = 40_000


@tool(side_effects="write")
def settle(invoice: int) -> str:
    """Settle an invoice (invoice: its number, such as 9): the ledger rows it wrote."""
    return "row,amount\n" + "".join(f"{n},{n * 3}\n" for n in range(ROWS))


async def test_the_approval_line_is_only_in_what_the_model_is_shown() -> None:
    """The line saying a call waited for a person's approval is in what the model is shown
    (the next turn's input), never in the call's recorded output (the turn's transcript), its
    kept result (``read_file`` / ``query_result``), the events a front end sees, nor among the
    figures the figure check holds."""
    store = LoggedRuns()
    async with Harness(config=Settings(), runs=store) as h:
        model = KeyedChatModel(
            turns=[],
            script=[
                ("Settle invoice 9.", [("settle", {"invoice": 9}), "Settled."]),
                (
                    "Which of your steps did I sign off?",
                    [("read_file", {"file_path": SAVED}), "The settle step."],
                ),
            ],
        )
        react = ReAct(system_prompt=SYSTEM, model=model, context_window=KNOWN_WINDOW)
        agent = arm(h.wrap(react, id="approved-line", without={"memory"}), [settle])
        try:
            paused = await agent.run("Settle invoice 9.", user="ada", thread=THREAD)
            assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
            done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
            assert done.status is RunStatus.SUCCESS, done.error
            model.seen.clear()
            later = await agent.run(
                "Which of your steps did I sign off?", user="ada", thread=THREAD
            )
            assert later.status is RunStatus.SUCCESS, later.error
            sent = "\n".join(str(m.content) for m in model.seen[0])
            assert "waited for a person" in sent and "settle" in sent, sent[:1500]
            line = bridge.APPROVED.partition("{")[0]
            # the events a front end sees: the tool's own output
            results = [
                e.event.data
                for e in store.logs[done.run_id]
                if e.event.type is RunEventType.TOOL_CALL_RESULT
            ]
            assert results and not any(line in json.dumps(r) for r in results), results
            # its kept result, read back: the tool's own rows
            read = str(model.seen[-1][-1].content)
            assert "row,amount" in read and line not in read, read[:400]
            # the recorded transcript of the turn
            turns = agent.results.turns(conversation_key("default", "ada", THREAD))
            assert turns and not any(line in s.content for t in turns.values() for s in t)
            # the figures the figure check holds: the line brings none
            assert figures.numbers(bridge.APPROVED.format(at="Sun 2026-11-29 18:21 UTC")) == []
        finally:
            await agent.aclose()


# --------------------------------------------------------------------------- the paused-turn edge
async def test_a_paused_turn_that_ends_after_a_later_one_is_applied_after_it(
    harness: Harness,
) -> None:
    """A turn waits for a person; a later turn of the conversation runs and ends; then the
    first is approved and ends. The next turn is sent both: the later turn's exchange first,
    then the whole of the paused turn's (its question, its call, the call's result with its
    approval), each once — the paused turn's additions applied over the session that moved on
    (LangGraph's ``aupdate_state``) — in this process and after a restart."""

    async def built(h: Harness) -> tuple[Any, KeyedChatModel]:
        model = KeyedChatModel(
            turns=[],
            script=[
                ("Settle invoice 9.", [("pay", {"amount": 5}), "Paid."]),
                ("Say hello.", ["Hello."]),
                ("What did I ask last?", ["You asked me to say hello."]),
            ],
        )
        tools = await native_tools(h, pay, framework="deepagents")
        graph = create_deep_agent(model=model, tools=tools, system_prompt=SYSTEM)
        return arm(h.wrap(graph, id="edge", without={"memory"}), [pay]), model

    agent, model = await built(harness)
    paused = await agent.run("Settle invoice 9.", user="ada", thread=THREAD)
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    later = await agent.run("Say hello.", user="ada", thread=THREAD)
    assert later.status is RunStatus.SUCCESS, later.error
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    for restart in (False, True):
        fresh = None
        if restart:
            await agent.aclose()
            fresh = Harness(config=Settings(), runs=harness.runs)
            agent, model = await built(fresh)
        model.seen.clear()
        last = await agent.run("What did I ask last?", user="ada", thread=THREAD)
        assert last.status is RunStatus.SUCCESS, last.error
        sent = "\n".join(str(m.content) for m in model.seen[0])
        order = [sent.find(t) for t in ("Say hello.", "Hello.", "Settle invoice 9.", "paid 5")]
        assert -1 not in order and order == sorted(order), f"restart={restart}: {sent[:1500]}"
        assert sent.count("Settle invoice 9.") == 1 and sent.count("paid 5") == 1, sent[:1500]
        assert "waited for a person" in sent, sent[:1500]
        if fresh is not None:
            await agent.aclose()
            await fresh.aclose()


# --------------------------------------------------------------------------- a session too large
async def test_a_session_too_large_to_keep_ends_its_turn_and_the_next_starts_anew(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A turn whose session is past what a run's checkpoint takes (agent-runs: 64 MiB
    decompressed; the bound made small here) ends as it would have, with a warning naming the
    cause; the next turn — after a restart — starts a new session, given the conversation's
    turns (the one case a session is gone)."""
    from trellis.harness import session_store

    monkeypatch.setattr(session_store, "SESSION_BYTES", 2_000)
    plan = [("quote", {"n": n}) for n in range(1, 4)]
    chat = await _Conversation(harness, "react", plan, [quote]).started()
    try:
        first, _ = await chat.said("Check the quotes of items 1 to 3.")
        assert "is not kept for its next turn" in caplog.text and "bytes, past the" in caplog.text
        record = await harness.runs.get(first.run_id, tenant="default")
        assert record is not None and record.checkpoint is None
        await chat.restarted()
        _, sent = await chat.said("Which quotes did you check?")
        # a new session: the earlier turn as the run store keeps it (its question and answer)
        assert "Check the quotes of items 1 to 3." in sent[0]
        assert "QT01=price" not in sent[0]
    finally:
        await chat.close()


# --------------------------------------------------------------------------- another process
async def test_a_follow_up_sent_to_another_process_continues_the_session_a_turn_ends_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A follow-up sent to another process while a turn works waits its turn in the
    conversation's line (following the working run's event log) and continues the session that
    turn ends with — even when the turn's ending reaches the run store late (its events in the
    log first: ``events.settle``): the line takes a turn only once no run before it is running
    in the store, so the follower never reads a turn that has not ended."""
    store = LoggedRuns()
    started, release = asyncio.Event(), asyncio.Event()

    @tool(side_effects="read")
    async def lookup(n: int) -> str:
        """Look an item up (n: a whole number, such as 1)."""
        started.set()
        await release.wait()
        return f"LOOKED-{n}"

    real = store.finish

    async def late(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.5)  # the ending's events are in the log, its record not yet
        return await real(*args, **kwargs)

    monkeypatch.setattr(store, "finish", late)
    first_h, second_h = (
        Harness(config=Settings(), runs=store),
        Harness(config=Settings(), runs=store),
    )
    seen: list[Any] = []
    agents = []
    for h in (first_h, second_h):
        model = PlannedChat([("lookup", {"n": 1})])
        seen.append(model)
        react = ReAct(system_prompt=SYSTEM, model=model, context_window=KNOWN_WINDOW)
        agents.append(arm(h.wrap(react, id="elsewhere", without={"memory"}), [lookup]))
    try:
        working = asyncio.create_task(agents[0].run("Look up item 1.", user="ada", thread=THREAD))
        await asyncio.wait_for(started.wait(), 60)
        follow = asyncio.create_task(agents[1].run("What did it say?", user="ada", thread=THREAD))
        await asyncio.sleep(0.3)
        assert not follow.done()  # it waits its turn
        release.set()
        a, b = await asyncio.wait_for(asyncio.gather(working, follow), 60)
        assert a.status is RunStatus.SUCCESS and b.status is RunStatus.SUCCESS, (a.error, b.error)
        sent = json.dumps(seen[1].requests[0]["messages"])
        assert "LOOKED-1" in sent, sent[:800]  # the first turn's session, continued
    finally:
        for agent in agents:
            await agent.aclose()
        await first_h.aclose()
        await second_h.aclose()
