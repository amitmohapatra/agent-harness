"""A user with two threads open at once, on every adapter, memory on and off: what one thread
said reaches the other only as the user's other chat (memory), never as this thread's history;
each thread waits on its own paused call; with memory off each thread sees only itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.conftest import deployment
from tests.integration.test_conversation import forget, told
from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from trellis import Harness, tool
from trellis.contracts import RunStatus
from trellis.harness import chats, conversation
from trellis.harness.history import MARKED_OFF
from trellis.harness.identity import conversation_key

CONFIGURATIONS = ["memory", "off"]
#: The function target has no model to read what it is sent: its context is its own suite's.
MODELLED = sorted(set(BUILDERS) - {"function"})
PAID: list[int] = []


@tool(side_effects="write")
def pay(amount: int) -> str:
    """Pay an amount (amount: whole units, such as 5)."""
    PAID.append(amount)
    return f"paid {amount}"


async def _agent(
    request: pytest.FixtureRequest, tmp: Path, framework: str, configuration: str, plan: Any
) -> tuple[Harness, Any, FakeMemoryService, list[Any]]:
    memory, seen = FakeMemoryService(), []
    h = Harness(config=deployment(request), memory=memory.client())
    target, tools = await BUILDERS[framework](h, [pay], tmp, plan, seen=seen)
    without = set() if configuration == "memory" else {"memory"}
    return h, arm(h.wrap(target, id=f"two-{framework}", without=without), tools), memory, seen


async def _said(h: Harness, agent: Any, seen: list[Any], text: str, thread: str) -> str:
    forget(seen)
    result = await agent.run(text, user="ada", thread=thread)
    assert result.status is RunStatus.SUCCESS, result.error
    await h.writes.drain()
    return told(seen)


def unreadable(framework: str) -> str:
    """What a run with memory off is told of the user's other chats: read only through
    ``list_runs`` where it is offered — not to a graph built with its tools bound (``graph``)."""
    return chats.UNREADABLE if framework == "graph" else chats.UNREADABLE_LISTED


@pytest.mark.host_execution
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("framework", MODELLED)
async def test_two_threads_at_once_keep_their_own_history(
    request: pytest.FixtureRequest, tmp_path: Path, framework: str, configuration: str
) -> None:
    """(a) a fact said in thread A is in memory when A's run returns, before B is asked (memory
    on), in A's own thread; (b) interleaved A1, B1, A2, B2: "what was my previous question?" in
    A is sent A's turns as this thread's, never B's; (d) with memory off B sees nothing of A and
    is told the other conversations cannot be read."""
    h, agent, memory, seen = await _agent(request, tmp_path, framework, configuration, [])
    async with h:
        await _said(h, agent, seen, "A1: our reorder threshold for SKU-22 is 75 units.", "A")
        a_key = conversation_key("acme", "ada", "A")
        if configuration == "memory":  # (a) written with the turn, before the run returned
            assert any("75 units" in m["content"] for m in memory.threads[a_key])
        b1 = await _said(h, agent, seen, "B1: which carrier ships to Boston?", "B")
        if configuration == "off":  # (d) thread B sees only itself, and is told where the rest is
            assert "75 units" not in b1 and unreadable(framework) in b1
        await _said(h, agent, seen, "A2: and the lead time for SKU-22?", "A")
        await _said(h, agent, seen, "B2: and to Hartford?", "B")
        asked_in_a = await _said(h, agent, seen, "what was my previous question?", "A")
        assert "A2: and the lead time" in asked_in_a
        assert "B1:" not in asked_in_a and "B2:" not in asked_in_a  # never as A's history
        asked_in_b = await _said(h, agent, seen, "what was my previous question?", "B")
        assert "B2: and to Hartford?" in asked_in_b
        # A's words reach B only as the user's other chat, in a run's context (B1's first
        # message, told what the previous conversation ended with; Kimi's session replays it),
        # never as B's history: what a run's note marks off is not the history
        history_b = MARKED_OFF.sub("", asked_in_b)
        assert "A1:" not in history_b and "A2:" not in history_b
        if configuration == "memory":  # each thread's turns in its own memory thread
            b_key = conversation_key("acme", "ada", "B")
            said = {k: " ".join(m["content"] for m in memory.threads[k]) for k in (a_key, b_key)}
            assert "B1:" not in said[a_key] and "A1:" not in said[b_key]


@pytest.mark.host_execution
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("framework", sorted(BUILDERS))
async def test_two_threads_each_wait_on_their_own_paused_call(
    request: pytest.FixtureRequest, tmp_path: Path, framework: str, configuration: str
) -> None:
    """(c) both threads have a run paused for approval: a new message in A is told only A's
    waiting call; resuming B finishes B and leaves A waiting; then A resumes."""
    PAID.clear()
    h, _, _, _ = await _agent(request, tmp_path, framework, configuration, [])
    async with h:
        a_target, tools = await BUILDERS[framework](h, [pay], tmp_path, [("pay", {"amount": 11})])
        b_target, _ = await BUILDERS[framework](h, [pay], tmp_path, [("pay", {"amount": 22})])
        without = set() if configuration == "memory" else {"memory"}
        payer_a = arm(h.wrap(a_target, id=f"pa-{framework}", without=without), tools)
        payer_b = arm(h.wrap(b_target, id=f"pb-{framework}", without=without), tools)
        a = await payer_a.run("pay 11", user="ada", thread="A")
        b = await payer_b.run("pay 22", user="ada", thread="B")
        assert a.status is RunStatus.PAUSED and b.status is RunStatus.PAUSED and PAID == []
        assert a.interrupt is not None and b.interrupt is not None
        # each thread is told only its own waiting call
        runtime_a = await _waiting_line(payer_a, "A")
        assert runtime_a is not None and '"amount": 11' in runtime_a
        assert '"amount": 22' not in runtime_a  # (a bare 22 may be the time it was asked)
        runtime_b = await _waiting_line(payer_b, "B")
        assert runtime_b is not None and '"amount": 22' in runtime_b
        assert '"amount": 11' not in runtime_b
        done_b = await payer_b.resume(b.interrupt.interrupt_id, "approve", reviewer="ada")
        assert done_b.status is RunStatus.SUCCESS and PAID == [22], done_b
        still = await h.runs.get(a.run_id)
        assert still is not None and still.status is RunStatus.PAUSED  # A undisturbed
        done_a = await payer_a.resume(a.interrupt.interrupt_id, "approve", reviewer="ada")
        assert done_a.status is RunStatus.SUCCESS and PAID == [22, 11], done_a


async def _waiting_line(agent: Any, thread: str) -> str | None:
    """What a new message in ``thread`` would be told it still waits on
    (``conversation.waits_said``), for the agent's user."""

    class _Runtime:
        parent = None
        tenant = "acme"
        user = "ada"
        run_id = "run_none"

        def __init__(self) -> None:
            self.agent = agent
            self.agent_id = agent.id
            self.thread = thread
            self.conversation = conversation_key("acme", "ada", thread)
            self.frontend = None  # no app said the user's zone

    found = await conversation.awaited(_Runtime())  # type: ignore[arg-type]
    return conversation.waits_said(found)


async def test_a_paused_run_gone_or_a_childs_is_not_said_to_wait() -> None:
    """A paused run listed for the thread that is gone by the time its record is read, or that
    is a child's (its parent's run asks it), is not among what the thread waits on: nothing
    is, and the conversation is not listed again next turn."""
    from types import SimpleNamespace

    from trellis.contracts import Interrupt

    asks = Interrupt(tenant_id="acme", run_id="r", question="Pay?")
    child = SimpleNamespace(user_id="ada", parent_run_id="run_parent", metadata={})
    records = {"run_gone": None, "run_child": child}

    class _Runs:
        async def iterate(self, **_: Any) -> Any:
            for run_id in records:
                yield SimpleNamespace(run_id=run_id, awaiting=asks)

        async def get(self, run_id: str, **_: Any) -> Any:
            return records[run_id]

    key = conversation_key("acme", "ada", "A")
    agent = SimpleNamespace(id="pa", harness=SimpleNamespace(runs=_Runs()), waiting_in={key})
    runtime = SimpleNamespace(
        parent=None,
        tenant="acme",
        user="ada",
        run_id="run_now",
        thread="A",
        agent=agent,
        agent_id="pa",
        conversation=key,
    )
    assert await conversation.awaited(runtime) == []  # type: ignore[arg-type]
    assert agent.waiting_in == set()
