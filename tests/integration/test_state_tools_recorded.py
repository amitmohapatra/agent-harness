"""A framework's own state tool (Deep Agents' file tools and ``write_todos``, working on the
graph's own state: ``middleware.STATE_TOOLS``) runs its own way, ungoverned, and is recorded as
the run's call as every framework's own tool is (``middleware._scratch_recorded``): on the
stream once, under the model's id of it, a step of the trajectory, in memory's record — failed
where its result is (a failed message, or an ``Error`` it answered). Nothing is journaled for a
resume to replay: the graph's checkpoint keeps the state. On Deep Agents and on ``ReAct`` with
a backend of the graph's state."""

from __future__ import annotations

from typing import Any, Final

import pytest
from deepagents import create_deep_agent

from tests.support.arm import arm, native_tools
from tests.support.memory import FakeMemoryService
from tests.support.planned import PlannedChat, PlannedChatModel
from trellis import Harness, Hooks, ReAct, Runtime, tool
from trellis.contracts import RunEventType, RunStatus, ToolStatus
from trellis.harness.agui.translate import translate
from trellis.harness.automatic import JournalBackend
from trellis.harness.history import RUN_RECORD

KINDS: Final = ["deepagents", "react"]
NOTES: Final = {"file_path": "/notes.txt", "content": "alpha\nbeta\n"}
#: every state tool once, the file they work on written first
EVERY: Final[list[Any]] = [
    ("write_todos", {"todos": [{"content": "look", "status": "in_progress"}]}),
    ("write_file", NOTES),
    ("read_file", {"file_path": "/notes.txt"}),
    ("edit_file", {"file_path": "/notes.txt", "old_string": "beta", "new_string": "gamma"}),
    ("ls", {"path": "/"}),
    ("glob", {"pattern": "*.txt"}),
    ("grep", {"pattern": "alpha"}),
    ("delete", {"file_path": "/notes.txt"}),
]


def _every(kind: str) -> list[Any]:
    """:data:`EVERY` as ``kind`` has the tools: a Deep Agents graph has no ``write_todos`` of
    its own (``ReAct``'s is the harness's planning: ``automatic.Planning``)."""
    return [c for c in EVERY if kind == "react" or c[0] != "write_todos"]


def _target(kind: str, plan: list[Any], tools: list[Any] | None = None) -> Any:
    if kind == "deepagents":  # its tools built in (``tools``: as the harness converts them)
        model = PlannedChatModel(plan=plan)
        return create_deep_agent(model=model, tools=tools or [], system_prompt="s")
    return ReAct(system_prompt="s", model=PlannedChat(plan), backend=JournalBackend())


class _Ran(Hooks):
    """Each run's trajectory: its calls and outcomes."""

    def __init__(self) -> None:
        self.steps: list[tuple[str, ToolStatus]] = []

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.steps = [(c.tool, o.status) for c, o in run.replay.journal.trajectory]


def _results(events: list[Any]) -> list[tuple[str, str, str]]:
    return [
        (e.data["tool"], e.data["status"], e.tool_call_id)
        for e in events
        if e.type is RunEventType.TOOL_CALL_RESULT
    ]


@pytest.mark.parametrize("kind", KINDS)
async def test_a_read_of_the_graphs_own_file_says_whether_it_succeeded(
    memory_harness: Harness, memory_service: FakeMemoryService, kind: str
) -> None:
    """The framework's own ``read_file`` of a file it holds is a result that succeeded, of a
    missing file one that failed, in memory's run record of the turn — what its evidence line
    counts (a read with no status was counted as a call that did not succeed)."""
    plan = [
        ("write_file", NOTES),
        ("read_file", {"file_path": "/notes.txt"}),
        ("read_file", {"file_path": "/missing.txt"}),
    ]
    agent = memory_harness.wrap(_target(kind, plan), id=f"reads-{kind}")
    result = await agent.run("q", user="u1", thread="t1")
    assert result.status is RunStatus.SUCCESS, result.error
    await memory_harness.writes.drain()
    written = [m for c in memory_service.named("messages") for m in c.body["messages"]]
    tools = [m for m in written if m["role"] == "TOOL"]
    facts = [(m.get("custom_metadata") or {}).get(RUN_RECORD) or {} for m in tools]
    assert [f.get("status") for f in facts[1:3]] == ["ok", "error"], tools


@pytest.mark.parametrize("kind", KINDS)
async def test_every_state_tool_is_recorded_once_under_the_models_id(
    memory_harness: Harness, memory_service: FakeMemoryService, kind: str
) -> None:
    ran = _Ran()
    every = _every(kind)
    agent = memory_harness.wrap(_target(kind, every), id=f"every-{kind}", hooks=[ran])
    events = [e async for e in agent.stream("q", user="u1", thread="t1")]
    names = [name for name, _ in every]
    results = _results(events)
    assert [(t, s) for t, s, _ in results] == [(n, "ok") for n in names], results
    ids = [i for _, _, i in results]
    assert len(set(ids)) == len(ids) and not any(i.startswith("run_") for i in ids), ids
    for kind_ in (RunEventType.TOOL_CALL_START, RunEventType.TOOL_CALL_END):
        assert [e.tool_call_id for e in events if e.type is kind_] == ids
    assert ran.steps == [(n, ToolStatus.OK) for n in names]
    await memory_harness.writes.drain()
    recorded = [(c.body["tool"], c.body["status"]) for c in memory_service.named("record_tool")]
    assert recorded == [(n, "ok") for n in names], recorded
    # the AG-UI stream of the run: each call started, its arguments, ended and its result
    agui = [a for a in map(translate, events) if a is not None]
    calls = [a for a in agui if a.type.value.startswith("TOOL_CALL")]
    assert [a.type.value for a in calls] == [
        "TOOL_CALL_START",
        "TOOL_CALL_ARGS",
        "TOOL_CALL_END",
        "TOOL_CALL_RESULT",
    ] * len(names)


@pytest.mark.parametrize("kind", KINDS)
async def test_a_failed_write_is_a_failed_call(harness: Harness, kind: str) -> None:
    ran = _Ran()
    edit = {"file_path": "/none.txt", "old_string": "a", "new_string": "b"}
    agent = harness.wrap(_target(kind, [("edit_file", edit)]), id=f"fails-{kind}", hooks=[ran])
    events = [e async for e in agent.stream("q", user="u", thread="t")]
    assert [(t, s) for t, s, _ in _results(events)] == [("edit_file", "error")]
    assert ran.steps == [("edit_file", ToolStatus.ERROR)]


@tool(side_effects="irreversible")
def wire(amount: int) -> str:
    """Wire an amount."""
    return f"wired {amount}"


@pytest.mark.parametrize("kind", KINDS)
async def test_a_resumed_run_records_a_state_call_once(
    memory_harness: Harness, memory_service: FakeMemoryService, kind: str
) -> None:
    """A run paused after its state calls goes on from its checkpoint: they are not made again,
    and recorded once — on its trajectory and in memory's record."""
    plan = [*_every(kind)[:-7], ("write_file", NOTES), ("wire", {"amount": 5})]
    ran = _Ran()
    built = await native_tools(memory_harness, wire, framework="deepagents")
    target = _target(kind, plan, built)
    agent = arm(memory_harness.wrap(target, id=f"resumed-{kind}", hooks=[ran]), [wire])
    first = await agent.run("q", user="u1", thread="t1")
    assert first.status is RunStatus.PAUSED and first.interrupt is not None, first.error
    done = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer="lee")
    assert done.status is RunStatus.SUCCESS, done.error
    names = [name for name, _ in plan]
    assert [t for t, _ in ran.steps] == names
    await memory_harness.writes.drain()
    recorded = [c.body["tool"] for c in memory_service.named("record_tool")]
    assert recorded == names, recorded
