"""A kept "allow beyond one call" binds to the shape of the tool it was given for (finding E2):
an allow the harness recorded with the tool at hand — for the run (``Journal.remembered``),
for the conversation (the question's call names the shape: ``spec_digest``), for a schedule
(``schedules.ALLOWED_SHAPES``) — applies only while the tool has that shape (its schema, side
effects, idempotency: ``bridge.spec_digest``); a tool its source reshaped is asked about again,
and that answer replaces the allow. A description is no part of the shape. An allow with no
shape (an older record, the memory service's Always allow) is as before, except for a tool
that is now destructive: that asks. No model is called."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_tools_as_listed import NAMED, Shelf, built
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness import fresh
from trellis.harness.bounded import LRU, SAID_ONCE
from trellis.harness.tools import bridge, toolbox


@pytest.fixture
def now(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The toolbox's clock: moved past the TTL, the source is listed again."""
    clock = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: clock[0])
    return clock


def reshaped(shelf: Shelf, now: list[float], **spec: Any) -> None:
    """``box-lookup`` as its source lists it after the TTL: its spec with ``spec`` changed."""
    shelf.tools = [
        dataclasses.replace(t, spec=t.spec.model_copy(update=spec)) if t.name == NAMED else t
        for t in shelf.tools
    ]
    now[0] += toolbox.TOOLS_TTL_SECONDS + 1


#: ``box-lookup``'s schema with an optional field more: the call's arguments still fit
WIDER: dict[str, Any] = {
    "type": "object",
    "properties": {"q": {"type": "string"}, "all": {"type": "boolean"}},
    "required": ["q"],
}


async def allowed(agent: Any, shelf: Shelf, thread: str = "t") -> None:
    """``box-lookup`` asked about, and allowed for the conversation."""
    ran = len(shelf.ran)
    paused = await agent.run("look it up", user="u", thread=thread, run_timeout=30)
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    done = await agent.resume(
        paused.interrupt.interrupt_id, "approve", reviewer="u", remember="run"
    )
    assert done.status is RunStatus.SUCCESS and len(shelf.ran) == ran + 1, done.error


async def runs_unasked(agent: Any, shelf: Shelf, thread: str = "t") -> bool:
    ran = len(shelf.ran)
    done = await agent.run("look it up again", user="u", thread=thread, run_timeout=30)
    assert done.status in (RunStatus.SUCCESS, RunStatus.PAUSED), done.error
    return done.status is RunStatus.SUCCESS and len(shelf.ran) == ran + 1


async def test_a_conversations_allow_does_not_carry_to_a_reshaped_tool_of_the_same_name(
    harness: Harness, tmp_path: Path, now: list[float]
) -> None:
    """Mirrors the strict xfail of ``test_tools_change_at_source`` (another ``purge``, the
    same arguments): here the server's new tool takes another field — its schema changed. It
    asks again; allowed again, the new answer is what holds."""
    shelf = Shelf()
    shelf.set(lookup=True, side_effects="write")
    agent = await built(harness, "react", tmp_path, shelf)
    await allowed(agent, shelf)
    assert await runs_unasked(agent, shelf)  # the same shape: allowed
    reshaped(shelf, now, input_schema=WIDER)
    await allowed(agent, shelf)  # asked again, and allowed again
    assert await runs_unasked(agent, shelf)


async def test_a_conversations_allow_carries_across_a_description_change(
    harness: Harness, tmp_path: Path, now: list[float]
) -> None:
    """By design: a tool's description is no part of its shape (``spec_digest``)."""
    shelf = Shelf()
    shelf.set(lookup=True, side_effects="write")
    agent = await built(harness, "react", tmp_path, shelf)
    await allowed(agent, shelf)
    reshaped(shelf, now, description="Look a thing up, and more.")
    assert await runs_unasked(agent, shelf)


async def test_an_allow_with_no_shape_does_not_carry_to_a_tool_made_destructive(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path, now: list[float]
) -> None:
    """Mirrors the catalog's strict xfail: an Always allow, kept by name in the memory service
    (no shape), for a tool the administrator declared a write. Its server makes it
    destructive: the catalog's risk still names it a write, but the allow with no shape does
    not reach a destructive tool — it asks."""
    memory_service.catalog = {NAMED: {"side_effects": "write"}}
    shelf = Shelf()
    shelf.set(lookup=True, side_effects="write")
    agent = await built(memory_harness, "react", tmp_path, shelf)
    paused = await agent.run("look it up", user="u", thread="t1", run_timeout=30)
    assert paused.interrupt is not None, paused.error
    done = await agent.resume(
        paused.interrupt.interrupt_id, "approve", reviewer="u", remember="always"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    assert await runs_unasked(agent, shelf, thread="t2")  # always allowed
    reshaped(shelf, now, side_effects="irreversible")
    assert not await runs_unasked(agent, shelf, thread="t3")


@pytest.fixture
def ruled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tools the catalog rules whose shape was seen: none yet, as in a process of its own."""
    monkeypatch.setattr(bridge, "_RULED", LRU(SAID_ONCE))


@pytest.mark.usefixtures("ruled")
async def test_a_catalog_rule_keyed_by_name_still_decides_a_reshaped_tool_said_once(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    tmp_path: Path,
    now: list[float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pinned, as decided: the catalog is the administrator's, keyed by name — a risk declared
    for ``box-lookup`` still decides it once its server made it destructive (it runs, as
    declared). The harness says so once in its log when the shape a rule names changes."""
    memory_service.catalog = {NAMED: {"side_effects": "read"}}
    shelf = Shelf()
    shelf.set(lookup=True, side_effects="write")  # the catalog's read is the administrator's
    agent = await built(memory_harness, "react", tmp_path, shelf)
    assert await runs_unasked(agent, shelf, thread="t1")
    reshaped(shelf, now, side_effects="irreversible")
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        assert await runs_unasked(agent, shelf, thread="t2")
        assert await runs_unasked(agent, shelf, thread="t3")
    said = [r for r in caplog.records if "changed its shape" in r.getMessage()]
    assert len(said) == 1, [r.getMessage() for r in caplog.records]


async def test_a_schedules_allow_does_not_carry_to_a_reshaped_tool_of_the_same_name() -> None:
    """The writes a user allowed a schedule's runs when they confirmed it keep their shape
    (``schedules.ALLOWED_SHAPES``): its fired run calls ``pay`` unasked while ``pay`` is as it
    was; once ``pay`` takes another argument, the fired run waits for its user on it."""
    from tests.integration.test_write_asks import WAIT, Chat, fired, refund, wire
    from tests.integration.test_write_asks import done as paid
    from tests.integration.test_write_asks import pay as paying
    from trellis import Settings, tool
    from trellis.harness.schedules import ALLOWED_SHAPES

    @tool(name="pay", side_effects="write")
    def pay(amount: int, note: str = "") -> str:
        """Pay an amount."""
        paid.append(f"pay {amount}")
        return f"paid {amount}"

    paid.clear()
    async with Harness(config=Settings()) as h:
        agent = arm(h.wrap(Chat(("pay", 1)), id="desk"), [paying, refund, wire])
        asked = await agent.run("pay my rent monthly", user="ada", thread="t")
        assert asked.interrupt is not None, asked
        await agent.resume(asked.interrupt.interrupt_id, "answer", answer=WAIT, reviewer="ada")
        [schedule] = h.runs._schedules.values()  # type: ignore[attr-defined]
        assert schedule.metadata[ALLOWED_SHAPES] == {"pay": bridge.spec_digest(paying.spec)}
        run = await fired(h, agent)
        assert run.status is RunStatus.SUCCESS and paid == ["pay 1"], run
        # the app deployed again, its ``pay`` reshaped (a harness of its own, the same store)
        async with Harness(config=Settings(), runs=h.runs) as later:
            reshaped = arm(later.wrap(Chat(("pay", 2)), id="desk"), [pay, refund, wire])
            run = await fired(later, reshaped)
        assert run.status is RunStatus.PAUSED and run.awaiting is not None, run
        assert run.awaiting.tool_call is not None and run.awaiting.tool_call.tool == "pay"
        assert paid == ["pay 1"]  # not run unasked
