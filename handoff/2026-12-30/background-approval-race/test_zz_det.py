import asyncio
import pytest
from tests.integration.test_react_async_subagent import Model
from tests.integration.test_react_background import PUBLISH, USER, _final, chatted, publishing, asked_in_the_chat, _busy
from tests.integration.test_react_background_approval import Publisher, gated, started, waits
from trellis.contracts import RunStatus
from trellis.harness import background
def both_ask(monkeypatch):
    """The two turns look whether the question is asked already before either has asked it."""
    looks, met, whole = [], asyncio.Event(), background.asked_elsewhere
    async def look(runtime, record):
        found = await whole(runtime, record)
        if len(looks) < 2:
            looks.append(runtime.run_id)
            if len(looks) == 2: met.set()
            await asyncio.wait_for(met.wait(), 5)
        return found
    monkeypatch.setattr(background, "asked_elsewhere", look)
async def test_det_plain(harness, monkeypatch):
    """No failure, no engine change: the user's approval reaches the task."""
    publisher = Publisher()
    agent = gated(harness, Model(turns=[PUBLISH, "Started.", *["Noted."] * 8]), publisher)
    task = await started(harness, agent)
    both_ask(monkeypatch)
    await waits(harness, publisher, task)      # the chat's own turn begins, to ask it
    asks = await chatted(agent, "And now?")   # the user's message at the same moment
    assert asks.interrupt is not None
    await agent.resume(asks.interrupt.interrupt_id, "approve", reviewer=USER)
    await asyncio.sleep(0.5)
    found = await harness.runs.get(task.run_id)
    assert found.last_resolution is not None, f"the approval was dropped: the task is {found.status}"
async def test_det_engine(harness, monkeypatch):
    """The turn that started the task is refused (ENGINE_CHANGED); changed back, a later turn's approval reaches it."""
    model = Model(turns=[PUBLISH, "Started.", *["Noted."] * 8]); agent = publishing(harness, model)
    holds, n = model._agenerate, []
    async def after_it_waits(*a, **k):
        n.append(1)
        while len(n) == 2 and not [r async for r in harness.runs.iterate(agent_id="publisher", status=RunStatus.PAUSED)]: await asyncio.sleep(0.01)
        return await holds(*a, **k)
    object.__setattr__(model, "_agenerate", after_it_waits)
    first = await chatted(agent, "publish the tides report"); assert first.interrupt is not None
    both_ask_after = monkeypatch
    with monkeypatch.context() as changed:
        changed.setattr(harness.agents["publisher"].adapter, "name", "another")
        told = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer=USER)
        assert told.error.code == "ENGINE_CHANGED", told.error
    [task] = [r async for r in harness.runs.iterate(agent_id="publisher")]
    asks = await chatted(agent, "And now?"); assert asks.interrupt is not None
    waiting = [r async for r in harness.runs.iterate(agent_id="chat", status=RunStatus.PAUSED)]
    await agent.resume(asks.interrupt.interrupt_id, "approve", reviewer=USER); await asyncio.sleep(0.5)
    found = await harness.runs.get(task.run_id)
    assert found.last_resolution is not None, f"dropped: {found.status}; {len(waiting)} chat turns were paused on it"
