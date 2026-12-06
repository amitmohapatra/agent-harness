"""The OpenAI Agents bridges: the agent's conversation read from the memory service's thread
through the SDK's own ``Session`` (``bridges.session.MemorySession``), used only when the run
has no thread of its own; the SDK's saved ``RunState`` kept with the run, so a resume on another
worker continues it; and an agent called as a tool (``Agent.as_tool``) a governed child run."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from agents import Agent, SQLiteSession, Usage, function_tool

from tests.support.arm import arm, with_governance
from tests.support.catalog import FakeCatalog
from tests.support.memory import FakeMemoryService
from tests.support.openai_model import ScriptedModel
from trellis import Budget, Harness, Settings, tool
from trellis.contracts import RunEventType, RunOutcome, RunStatus, ToolSpec
from trellis.harness import budget, snapshots
from trellis.harness.adapters.openai_agents import _said_inside
from trellis.harness.bridges.session import HISTORY_LIMIT, MemorySession, ThreadReadOnly
from trellis.harness.governance import Governance
from trellis.harness.governance.catalog import Rule
from trellis.harness.history import ASKED_WITH
from trellis.harness.runs import LocalRuns
from trellis.memory.models import MessageInfo


def said_to_model(model: ScriptedModel, turn: int) -> list[tuple[str, str]]:
    """The messages the model was given on ``turn``, as ``(role, text)``: a message in parts
    (the user's turn the memory context is marked off in) as its last part, the question."""
    return [
        (item["role"], c if isinstance(c, str) else c[-1]["text"])
        for item in model.inputs[turn]
        if isinstance(item, dict) and isinstance(c := item.get("content"), (str, list)) and c
    ]


async def test_the_thread_in_memory_is_the_agents_session(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    model = ScriptedModel(["noted", "you said tides"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="sess")
    await agent.run("remember tides", user="u1", thread="t1")
    await memory_harness.writes.drain()  # the turn recorded (the harness writes in the background)
    await agent.run("what did I say?", user="u1", thread="t1")
    await memory_harness.writes.drain()
    # the earlier turn came from the memory service's thread, through the SDK's session
    told = said_to_model(model, 1)
    assert ("user", "remember tides") in told and ("assistant", "noted") in told
    assert told[-1] == ("user", "what did I say?")
    # the session owns the history: memory's window is not sent beside it
    assert [c.body.get("window") for c in memory_service.named("context")] == [False, False]
    # every turn is recorded once, by the harness (the session adds nothing of its own)
    kept = await memory_harness.conversation(user="u1", thread="t1")
    texts = [m["content"] for m in memory_service.threads[kept]]
    assert texts.count("remember tides") == 1 and texts.count("what did I say?") == 1


async def test_with_memory_down_the_run_answers_from_the_run_stores_turns(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The memory service down mid-chat (its context and its thread both unreachable): the
    run goes on as every adapter's does — the earlier turns from the run store, a warning
    for what memory could not give — instead of failing in the SDK's session read."""
    model = ScriptedModel(["noted", "you said tides"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="down")
    await agent.run("remember tides", user="u1", thread="t1")
    await memory_harness.writes.drain()
    memory_service.fail |= {"context", "thread_messages"}
    events = [e async for e in agent.stream("what did I say?", user="u1", thread="t1")]
    finished = events[-1]
    assert finished.type is RunEventType.RUN_FINISHED
    assert finished.outcome is RunOutcome.SUCCESS, finished.data
    said = [e.data["message"] for e in events if e.data.get("name") == "warning"]
    assert any("the conversation's earlier turns" in s for s in said), said
    told = " ".join(text for _, text in said_to_model(model, 1))
    assert "remember tides" in told and "noted" in told  # the run store's turn


async def test_with_memory_and_the_run_store_unreadable_the_run_answers_without_earlier_turns(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unreadable(runtime: object) -> list[object]:
        raise ConnectionError("the run store is unreachable")

    model = ScriptedModel(["noted", "I do not know"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="down2")
    await agent.run("remember tides", user="u1", thread="t1")
    await memory_harness.writes.drain()
    memory_service.fail |= {"context", "thread_messages"}
    monkeypatch.setattr("trellis.harness.bridges.session.conversation.earlier", unreadable)
    events = [e async for e in agent.stream("what did I say?", user="u1", thread="t1")]
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1].data
    said = [e.data["message"] for e in events if e.data.get("name") == "warning"]
    assert any("the run store is unreachable" in s for s in said), said
    assert said_to_model(model, 1)[-1] == ("user", "what did I say?")
    assert "remember tides" not in " ".join(text for _, text in said_to_model(model, 1))


async def test_a_session_of_the_teams_own_is_kept(memory_harness: Harness) -> None:
    model = ScriptedModel(["one", "two"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="own")
    own = SQLiteSession("mine")
    for _ in range(2):
        await agent.run("hi", user="u1", thread="t1", framework_options={"session": own})
    items: list[dict[str, Any]] = [dict(i) for i in await own.get_items()]
    asked = [i["content"] for i in items if i.get("role") == "user"]
    assert asked == ["hi", "hi"]  # the SDK kept its own session, as it was given


async def test_without_memory_the_sdk_has_no_session_and_reads_the_run_stores_turns(
    memory_harness: Harness,
) -> None:
    model = ScriptedModel(["one", "two"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="off", without={"memory"})
    await agent.run("remember tides", user="u1", thread="t1")
    await agent.run("what did I say?", user="u1", thread="t1")
    # no session: the earlier turn is the run store's question and answer, as input items
    assert said_to_model(model, 1) == [
        ("user", "remember tides"),
        ("assistant", "one"),
        ("user", "what did I say?"),
    ]


async def test_the_run_does_not_read_back_its_own_turns_and_the_thread_only_grows() -> None:
    def message(role: str, content: str, run: str, **extra: Any) -> MessageInfo:
        return MessageInfo.model_validate(
            {
                "message_id": content,
                "role": role,
                "kind": extra.pop("kind", "VISIBLE"),
                "sequence": 1,
                "content": content,
                "agent_run_id": run,
                **extra,
            }
        )

    call = {"id": "c1", "name": "lookup", "arguments": {"q": "a"}}
    thread = [
        message("USER", "earlier", "run_0"),
        message("ASSISTANT", "", "run_0", tool_calls=[call]),
        message("TOOL", "found a", "run_0", kind="INTERNAL", tool_call_id="c1"),
        message("TOOL", "a result of no call", "run_0"),
        message("AGENT", "an internal step", "run_0", kind="INTERNAL"),
        message("ASSISTANT", "said earlier", "run_0"),
        message("USER", "this run's question", "run_1"),  # an earlier attempt recorded it
    ]

    async def history(*, limit: int, include_internal: bool) -> list[MessageInfo]:
        assert limit == HISTORY_LIMIT and include_internal
        return thread

    memory = SimpleNamespace(ctx=SimpleNamespace(history=history))
    runtime = SimpleNamespace(
        run_memory=memory,
        conversation="conv_t1",
        run_id="run_1",
        toolbox={},
        native={},
        bound={},
        thread_read=None,  # the attempt's read of the thread (Runtime.thread_read): none yet
        agent=SimpleNamespace(still_unwritten=lambda runtime: {}),  # no turn on its way
    )
    session = MemorySession(runtime)  # type: ignore[arg-type]
    assert session.session_id == "conv_t1"  # the run's conversation (Runtime.conversation)
    assert await session.get_items() == [
        {"role": "user", "content": "earlier"},
        {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": '{"q": "a"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "found a"},
        {"role": "assistant", "content": "said earlier"},
    ]
    assert await session.get_items(limit=1) == [{"role": "assistant", "content": "said earlier"}]
    assert await session.get_items(limit=0) == []
    await session.add_items([{"role": "user", "content": "x"}])  # the harness records it
    assert len(await session.get_items()) == 4
    with pytest.raises(ThreadReadOnly):
        await session.pop_item()
    with pytest.raises(ThreadReadOnly):
        await session.clear_session()


async def test_an_earlier_live_value_in_the_thread_reads_as_out_of_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread's tool result carries when it was fetched in its run record (its text is not
    stamped); read back as the SDK's session, a live tool's earlier value is marked out of date
    (as the memory window's replay is)."""
    fetched = {"run_record": {"status": "ok", "fetched": "2026-10-30T09:00:00Z", "max_age": 0}}
    thread = [
        MessageInfo.model_validate(m)
        for m in (
            {"message_id": "1", "role": "USER", "kind": "VISIBLE", "sequence": 1,
             "content": "stock?", "agent_run_id": "run_0"},
            {"message_id": "2", "role": "ASSISTANT", "kind": "VISIBLE", "sequence": 2,
             "content": "", "agent_run_id": "run_0",
             "tool_calls": [{"id": "c1", "name": "stock", "arguments": {}}]},
            {"message_id": "3", "role": "TOOL", "kind": "INTERNAL", "sequence": 3,
             "content": "40", "agent_run_id": "run_0", "tool_call_id": "c1",
             "custom_metadata": fetched},
        )
    ]  # fmt: skip

    async def history(*, limit: int, include_internal: bool) -> list[MessageInfo]:
        return thread

    monkeypatch.setattr(snapshots, "now", lambda: datetime(2026, 10, 30, 10, tzinfo=UTC))
    live = SimpleNamespace(spec=ToolSpec(name="stock", description="d"))
    runtime = SimpleNamespace(
        run_memory=SimpleNamespace(ctx=SimpleNamespace(history=history)),
        conversation="conv_t1", run_id="run_1", toolbox={"stock": live}, native={},
        bound={}, thread_read=None,
        agent=SimpleNamespace(still_unwritten=lambda runtime: {}),
    )  # fmt: skip
    items = await MemorySession(runtime).get_items()  # type: ignore[arg-type]
    told = next(i["output"] for i in items if i.get("type") == "function_call_output")
    assert told == f"{snapshots.STALE.format(tool='stock')}\n40"


async def test_the_sdks_saved_run_state_resumes_on_another_worker() -> None:
    shipped: list[str] = []

    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        shipped.append(order)
        return "sent"

    runs = LocalRuns()  # agent-runs, as two workers share it
    model = ScriptedModel([("send", {"order": "o9"}), "sent it"])
    async with Harness(config=Settings(), runs=runs) as first:
        paused = await first.wrap(Agent(name="s", model=model, tools=[send]), id="s").run(
            "send o9", user="u1"
        )
    assert paused.interrupt is not None
    record = await runs.get(paused.run_id)
    assert record is not None and record.status is RunStatus.PAUSED
    async with Harness(config=Settings(), runs=runs) as second:
        agent = second.wrap(Agent(name="s", model=model, tools=[send]), id="s")
        finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "sent it"
    assert shipped == ["o9"] and len(model.inputs) == 2  # the saved state, not a re-run


# ---------------------------------------------------------------------- agent tools
async def test_an_agent_tools_spending_counts_toward_the_runs_budget(harness: Harness) -> None:
    inner = ScriptedModel(["o1 is fine"], usage=Usage(input_tokens=40, output_tokens=10))
    checker = Agent(name="checker", model=inner)
    model = ScriptedModel([("check", {"input": "check o1"}), ("check", {"input": "again"}), "ok"])
    target = Agent(name="desk", model=model, tools=[checker.as_tool("check", "Check.")])
    agent = harness.wrap(target, id="desk", budget=Budget(max_tokens=30))
    result = await agent.run("check o1", user="u")
    assert result.status is RunStatus.PARTIAL  # only the agent tool's own run spent
    assert result.error is not None and result.error.code == budget.BUDGET_EXCEEDED
    assert "50 spent" in result.error.message


async def test_an_agent_tools_own_tools_are_governed_as_the_runs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The agent an agent tool runs (``Agent.as_tool``) runs as a governed copy of its own: its
    tools' calls are the run's — the catalog's rule asks a person about ``peek`` — and nothing
    is said about tools the harness cannot reach."""
    _said_inside.cache_clear()
    peeked: list[str] = []

    @function_tool
    def peek(order: str) -> str:
        peeked.append(order)
        return "fine"

    checker = Agent(
        name="checker",
        model=ScriptedModel([("peek", {"order": "o1"}), "checked"], ids="checker_"),
        tools=[peek],
    )
    model = ScriptedModel([("check", {"input": "o1"}), "done"])
    target = Agent(name="desk", model=model, tools=[checker.as_tool("check", "Check.")])
    governance = Governance(FakeCatalog({"peek": Rule(risk="irreversible")}))
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        async with with_governance(Harness(config=Settings()), governance) as h:
            paused = await h.wrap(target, id="desk").run("check o1", user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.tool == "peek"
    assert peeked == []  # not run before a person approves it
    assert not [r for r in caplog.records if "agent called as a tool" in r.getMessage()]


async def test_an_agent_tools_call_asks_as_the_catalog_rules() -> None:
    checker = Agent(name="checker", model=ScriptedModel(["fine"], ids="checker_"))
    model = ScriptedModel([("check", {"input": "o1"}), "ok"])
    governance = Governance(FakeCatalog({"check": Rule(risk="irreversible")}))
    async with with_governance(Harness(config=Settings()), governance) as h:
        target = Agent(name="desk", model=model, tools=[checker.as_tool("check", "Check.")])
        paused = await h.wrap(target, id="desk").run("check o1", user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None


# ------------------------------------------------- the turns still on their way to memory
def sent_to_model(model: ScriptedModel, call: int) -> list[tuple[str, str]]:
    """What the model was sent on its ``call``-th request, in order: each message as
    ``(role, text)`` (a message in parts as its parts after the per-turn context, a blank line
    between them: the question, then any note after it), each tool call as ``("call", name)``
    and each result as ``("result", output)``."""
    sent: list[tuple[str, str]] = []
    for item in model.inputs[call]:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call":
            sent.append(("call", item["name"]))
        elif item.get("type") == "function_call_output":
            sent.append(("result", str(item["output"])))
        elif isinstance(c := item.get("content"), (str, list)) and c:
            sent.append((item["role"], c if isinstance(c, str) else asked(c)))
    return sent


#: How the per-turn context part begins.
CONTEXT_TAG = ASKED_WITH.partition("\n")[0]


def asked(parts: list[dict[str, Any]]) -> str:
    """A message in parts as the model reads the person's: the per-turn context left out
    (``history.ASKED_WITH``), the question and what follows it."""
    texts = [str(part["text"]) for part in parts]
    return "\n\n".join(t for t in texts if not t.startswith(CONTEXT_TAG))


class HeldWrites:
    """The memory service's writes of the conversation's turns held back (``release``): a run
    waits :data:`TURN_WRITE_SECONDS` (here 0.05 s) for its turn's write, then queues it, and
    the turn is on its way to memory (``Agent.unwritten``) while the next turn starts — a
    person's quick follow-up. ``kept``: held after the write landed, before it answers (the
    service stored the turn; the harness does not know yet)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, kept: bool = False) -> None:
        from trellis.harness import agent as agent_module
        from trellis.harness.clients.memory import RunMemory

        self.release, self.landed = asyncio.Event(), asyncio.Event()
        plain = RunMemory.record_messages

        async def held(self_: RunMemory, messages: Any, run_id: str, attempt: int) -> None:
            if not kept:
                await self.release.wait()
            await plain(self_, messages, run_id, attempt)
            self.landed.set()
            if kept:
                await self.release.wait()

        monkeypatch.setattr(RunMemory, "record_messages", held)
        monkeypatch.setattr(agent_module, "TURN_WRITE_SECONDS", 0.05)


async def test_a_quick_follow_up_is_sent_the_turn_still_on_its_way_to_memory(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-31: the first turn's transcript not in memory's thread yet when the second turn
    starts (its write queued). The model is sent the first turn's question and its answer,
    once each, in order, then the new question — not the question alone."""
    held = HeldWrites(monkeypatch)
    model = ScriptedModel(["The dock code is DK-4417.", "The Harbor account."])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="quick")
    await agent.run("What is the dock code for Harbor?", user="u1", thread="t1")
    assert agent.unwritten, "the first turn's write is still on its way"
    await agent.run("And which account was that for?", user="u1", thread="t1")
    assert sent_to_model(model, 1) == [
        ("user", "What is the dock code for Harbor?"),
        ("assistant", "The dock code is DK-4417."),
        ("user", "And which account was that for?"),
    ]
    held.release.set()
    await memory_harness.writes.drain()
    kept = await memory_harness.conversation(user="u1", thread="t1")
    texts = [m["content"] for m in memory_service.threads[kept]]
    assert texts.count("What is the dock code for Harbor?") == 1


async def test_a_quick_follow_up_is_sent_the_tool_calls_of_the_turn_on_its_way(
    memory_harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The turn still on its way made a tool call: the next turn is sent it whole — the
    question, the call, its result, the answer, a call and its result never parted — and
    exactly as it is sent once memory holds the turn (a second conversation, its first turn's
    write landed before its second turn: a live value marked out of date the same way)."""

    @tool(side_effects="read")
    def dock_code(account: str) -> str:
        """An account's dock code."""
        return "DK-4417"

    held = HeldWrites(monkeypatch)
    turns: list[Any] = [
        ("dock_code", {"account": "Harbor"}),
        "The dock code is DK-4417.",
        "Harbor.",
    ]
    model = ScriptedModel(turns * 2)
    agent = arm(memory_harness.wrap(Agent(name="s", model=model), id="quicktool"), [dock_code])
    await agent.run("What is the dock code for Harbor?", user="u1", thread="t1")
    await agent.run("And which account was that for?", user="u1", thread="t1")
    quick = sent_to_model(model, 2)
    assert [kind for kind, _ in quick] == ["user", "call", "result", "assistant", "user"]
    assert quick[0] == ("user", "What is the dock code for Harbor?")
    assert quick[1] == ("call", "dock_code") and quick[2][1].endswith("DK-4417")
    assert quick[3] == ("assistant", "The dock code is DK-4417.")
    assert quick[4][1].startswith("And which account was that for?")
    held.release.set()
    await agent.run("What is the dock code for Harbor?", user="u1", thread="t2")
    await memory_harness.writes.drain()  # this time memory holds the turn
    await agent.run("And which account was that for?", user="u1", thread="t2")
    assert quick == sent_to_model(model, 5)


async def test_three_quick_turns_each_read_the_ones_still_on_their_way(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = HeldWrites(monkeypatch)
    model = ScriptedModel(["A1", "A2", "A3"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="three")
    for question in ("Q1", "Q2", "Q3"):
        await agent.run(question, user="u1", thread="t1")
    assert sent_to_model(model, 1) == [("user", "Q1"), ("assistant", "A1"), ("user", "Q2")]
    assert sent_to_model(model, 2) == [
        ("user", "Q1"),
        ("assistant", "A1"),
        ("user", "Q2"),
        ("assistant", "A2"),
        ("user", "Q3"),
    ]
    held.release.set()
    await memory_harness.writes.drain()
    kept = await memory_harness.conversation(user="u1", thread="t1")
    assert [m["content"] for m in memory_service.threads[kept]] == [
        "Q1", "A1", "Q2", "A2", "Q3", "A3"
    ]  # fmt: skip


async def test_a_turn_memory_stored_but_still_on_its_way_here_is_sent_once(
    memory_harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hand-over, one side: the service stored the first turn, its answer not back yet
    (the turn still on its way here) when the next turn reads memory's thread — in both, and
    sent once."""
    held = HeldWrites(monkeypatch, kept=True)
    model = ScriptedModel(["A1", "A2"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="once")
    await agent.run("Q1", user="u1", thread="t1")
    await asyncio.wait_for(held.landed.wait(), 5)
    assert agent.unwritten, "stored, and still on its way here"
    await agent.run("Q2", user="u1", thread="t1")
    assert sent_to_model(model, 1) == [("user", "Q1"), ("assistant", "A1"), ("user", "Q2")]
    held.release.set()
    await memory_harness.writes.drain()


async def test_a_turn_landing_while_the_thread_is_read_is_sent_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hand-over, the other side: memory's thread is read without the first turn, and the
    turn lands (and is on its way here no more) before the read answers — in neither, unless
    what is on its way is taken before memory is asked. Sent once."""
    held = HeldWrites(monkeypatch)
    service = FakeMemoryService()
    served = service._served
    armed, reads = False, 0

    async def landing_while_read(http: Any) -> Any:
        nonlocal reads
        answer = await served(http)
        path = http.url.path
        if armed and http.method == "GET" and "/threads/" in path and path.endswith("/messages"):
            reads += 1
            if not held.release.is_set():  # the read answered without it; now it lands
                held.release.set()
                await asyncio.wait_for(held.landed.wait(), 5)
                for _ in range(5):  # the queue is told: on its way no more
                    await asyncio.sleep(0)
        return answer

    service._served = landing_while_read  # type: ignore[method-assign]
    model = ScriptedModel(["A1", "A2"])
    async with Harness(config=Settings(), memory=service.client()) as h:
        agent = h.wrap(Agent(name="s", model=model), id="landing")
        await agent.run("Q1", user="u1", thread="t1")
        assert agent.unwritten, "the first turn's write is still on its way"
        armed = True
        await agent.run("Q2", user="u1", thread="t1")
        assert reads >= 1 and held.landed.is_set() and not any(agent.unwritten.values())
        await h.writes.drain()
    assert sent_to_model(model, 1) == [("user", "Q1"), ("assistant", "A1"), ("user", "Q2")]
