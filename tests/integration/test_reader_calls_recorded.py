"""A call reading a kept result (``read_file``, ``query_result``) is the run's tool call like
any harness tool: on the run's stream, on its trajectory (the steps a later turn is told) and
in memory's record of its calls — on every adapter family. Read-only: nothing asks first."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_large_data import KEPT, QUESTIONS, inventory
from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from trellis import Harness, Hooks, Runtime
from trellis.contracts import RunEventType
from trellis.harness import chats


class _Ran(Hooks):
    """Each run's trajectory, by run."""

    def __init__(self) -> None:
        self.steps: dict[str, list[str]] = {}

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.steps[run.run_id] = [c.tool for c, _ in run.replay.journal.trajectory]


@pytest.mark.parametrize(
    "framework",
    ["react", "middleware", "langgraph", "deepagents", "openai_agents", "claude_agent_sdk", "kimi"],
)
async def test_a_query_result_call_is_the_runs_tool_call(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    _, sql, _ = QUESTIONS[0]
    plan: list[Any] = [("inventory", {}), ("query_result", {"file_path": KEPT, "sql": sql})]
    target, own = await BUILDERS[framework](harness, [inventory], tmp_path, plan)
    ran = _Ran()
    agent = arm(harness.wrap(target, id=f"reads-{framework}", hooks=[ran]), own)
    events = [e async for e in agent.stream("q", user="u", thread="t")]
    started = [
        e.data.get("tool") for e in events if e.type is RunEventType.TOOL_CALL_START and e.data
    ]
    assert "query_result" in started, started
    ended = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT and e.data]
    assert any(e.data.get("tool") == "query_result" for e in ended)
    [steps] = ran.steps.values()
    assert steps == ["inventory", "query_result"], steps
    # the next turn is told the step (memory off: the run store's earlier turns)
    noted = await chats.steps_of(_runtime(agent), next(iter(ran.steps)))
    assert noted is not None and any(s.startswith("query_result(") for s in noted), noted
    assert all(e.type is not RunEventType.INTERRUPT for e in events)  # nothing asked


def _runtime(agent: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(agent=agent, tenant="default")


async def test_a_reader_run_as_a_langchain_tool_inside_a_run_is_its_tool_call(
    harness: Harness,
) -> None:
    """A tool node holding the reader itself (``h.harness_tools()``) runs it inside a run: its
    answer, recorded as the run's step like any reader's."""
    from trellis.harness import middleware as ours

    async def reads(input: str, agent: Runtime) -> str:
        return str(await ours.READERS["read_file"].ainvoke({"file_path": "/x"}))

    ran = _Ran()
    agent = harness.wrap(reads, id="reads-tool", hooks=[ran])
    assert (await agent.run("q", user="u", thread="t")).answer == "Error: File '/x' not found"
    [steps] = ran.steps.values()
    assert steps == ["read_file"], steps
