"""The harness's own read of what the user's previous conversation ended with (``chats.previous``,
a ``memory_search`` on a conversation's first message) is not the agent's: it is no tool call on
the run's stream or its AG-UI translation, no step of its trajectory (what a later turn is told),
and no tool call memory records for the agent — on every adapter family."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from trellis import Harness, Hooks, Runtime
from trellis.contracts import RunEventType
from trellis.harness import chats
from trellis.harness.agui.translate import translate

TOOL_EVENTS = {
    RunEventType.TOOL_CALL_START,
    RunEventType.TOOL_CALL_ARGS,
    RunEventType.TOOL_CALL_END,
    RunEventType.TOOL_CALL_RESULT,
}


class _Ran(Hooks):
    """Each run's trajectory, by run."""

    def __init__(self) -> None:
        self.steps: dict[str, list[Any]] = {}

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.steps[run.run_id] = list(run.replay.journal.trajectory)


@pytest.mark.parametrize("framework", sorted(BUILDERS))
async def test_the_previous_conversation_read_is_no_step_of_the_agent(
    memory_harness: Harness, memory_service: FakeMemoryService, framework: str, tmp_path: Path
) -> None:
    target, own = await BUILDERS[framework](memory_harness, [], tmp_path, [])
    ran = _Ran()
    agent = arm(memory_harness.wrap(target, id=f"first-{framework}", hooks=[ran]), own)
    events = [e async for e in agent.stream("hello", user="u1", thread="t1")]
    # the read was made: the conversation's first message, memory on
    reads = [
        c
        for c in memory_service.named("call_agent_tool")
        if c.body["args"].get("query") == chats.LAST_SAID
    ]
    assert len(reads) == 1, memory_service.named("call_agent_tool")
    assert memory_service.agent_tool_calls() == []  # the agent made none
    # ... and is none of the run's tool calls: not on its stream, nor on AG-UI's
    assert [e for e in events if e.type in TOOL_EVENTS] == []
    translated = [a for a in map(translate, events) if a is not None]
    assert not any(a.type.value.startswith("TOOL_CALL") for a in translated), translated
    # nor a step of its trajectory, nor in what the next turn is told of its steps
    [steps] = ran.steps.values()
    assert steps == [], steps
    noted = await chats.steps_of(_runtime(agent), next(iter(ran.steps)))
    assert not noted, noted
    # nor a tool call memory records for the agent
    await memory_harness.writes.drain()
    assert memory_service.named("record_tool") == []


def _runtime(agent: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(agent=agent, tenant="default")
