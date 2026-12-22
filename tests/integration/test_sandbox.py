"""The run's sandbox, whichever framework calls its tools: ``sandbox_exec``, ``sandbox_read`` and
``sandbox_write`` go through the bridge (governed, journaled, recorded, redacted, at most their
timeout); the sandbox is made at the run's first call, named after the run and recorded before
any call uses it; a later attempt — after a pause, after a crash — attaches to it, makes it again
from the snapshot of the last pause while that still holds, and never replaces it blindly; the
run's end deletes it, and the reaper deletes what a dead process left."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, cast

import pytest

import trellis
from tests.integration.test_progress import Crash, crash_once
from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm, with_governance
from tests.support.catalog import FakeCatalog
from tests.support.journals import journal_of
from tests.support.models import ScriptedChat
from tests.support.planned import Call
from tests.support.sandbox import FakeSandboxes, PausingSandboxes
from trellis import Harness, ReAct, Runtime, Settings
from trellis.contracts import (
    AgentError,
    ConfigurationError,
    RunEvent,
    RunEventType,
    RunRecord,
    RunStatus,
    ToolError,
)
from trellis.harness.governance import Governance, governed
from trellis.harness.governance.catalog import Rule
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox import (
    DockerSandbox,
    ExecResult,
    SandboxRef,
    SandboxSpec,
    SharedDockerSandbox,
    card_of,
    ended,
    paused,
    reap,
    ref_of,
    sandbox,
)
from trellis.harness.sandbox.base import RUN, TENANT
from trellis.harness.sandbox.docker import DEFAULT_IMAGE

PLAN: Final[list[Call]] = [
    ("sandbox_write", {"path": "notes.txt", "content": "hello"}),
    ("sandbox_exec", {"command": "echo hi"}),
    ("sandbox_read", {"path": "notes.txt"}),
]
UNKNOWN: Final = "it may or may not have taken effect: check before calling it again"


def custom(events: list[RunEvent], name: str) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in e.data.items() if k != "name"}
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("name") == name
    ]


def results(events: list[RunEvent]) -> list[tuple[str, Any]]:
    return [
        (e.data["tool"], e.data["output"])
        for e in events
        if e.type is RunEventType.TOOL_CALL_RESULT
    ]


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_every_adapter_works_in_its_runs_sandbox_governed_and_deleted_at_the_end(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    provider = FakeSandboxes()
    target, tools = await ARMS[framework](harness, [sandbox(provider).tools()], tmp_path, PLAN)
    agent = arm(
        harness.wrap(target, id=f"coder-{framework}", framework_options=options_of(target)), tools
    )
    events = [e async for e in agent.stream("take notes", user="u")]
    finished = events[-1]
    assert finished.outcome is not None and finished.outcome.value == "success", finished
    assert finished.data["result"] == "Done. hello"  # the model read the file
    assert results(events) == [
        (
            "sandbox_write",
            "wrote 5 bytes to notes.txt\n"
            "Not in /workspace/outputs/, so given to the user only if your answer names it: "
            "notes.txt.",
        ),
        ("sandbox_exec", {"exit_code": 0, "stdout": "hi", "stderr": ""}),
        ("sandbox_read", "hello"),
    ]
    # a write and a command are announced; a read runs
    assert [n["tool"] for n in custom(events, "tool_notice")] == ["sandbox_write", "sandbox_exec"]
    name = f"trellis-{finished.run_id}"
    assert custom(events, "sandbox") == [{"action": "created", "sandbox": name}]
    assert provider.calls == [("create", name), ("delete", name)]
    assert provider.commands == ["echo hi"] and provider.boxes == {}


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_file_a_command_writes_outside_its_folder_is_said_not_to_be_the_users(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """The harness's shell, on every arm: a command that writes a file by a path outside its
    working directory (``/tmp/sales-report.html``) is told with its result that the file is
    not the user's, once — a model told nothing gave the user that path, and no file was
    delivered. A command that only reads that file again, lists a folder or calculates is
    told nothing."""
    from trellis.harness.sandbox import OUTPUTS_BESIDE
    from trellis.harness.sandbox.local import LocalFolders

    report = tmp_path / "elsewhere" / "sales-report.html"
    report.parent.mkdir()
    plan: list[Call] = [
        ("sandbox_exec", {"command": f"echo '<p>sales</p>' > {report}"}),
        ("sandbox_exec", {"command": f"cat {report}; ls /; echo $((6 * 7))"}),
    ]
    provider = LocalFolders(tmp_path / "runs")
    target, tools = await ARMS[framework](harness, [sandbox(provider).tools()], tmp_path, plan)
    agent = arm(
        harness.wrap(target, id=f"outside-{framework}", framework_options=options_of(target)),
        tools,
    )
    events = [e async for e in agent.stream("give me the sales report as HTML", user="u")]
    assert events[-1].outcome is not None and events[-1].outcome.value == "success", events[-1]
    wrote, read = [str(output) for tool, output in results(events) if tool == "sandbox_exec"]
    assert "not given to the user: " + str(report) in wrote, wrote
    assert wrote.count(OUTPUTS_BESIDE.split("{")[0]) == 1, wrote
    assert "not given to the user" not in read and "42" in read, read


@pytest.mark.host_execution
async def test_only_a_file_a_command_names_and_changed_outside_its_folder_is_said(
    harness: Harness, tmp_path: Path
) -> None:
    """What a command names outside its working directory is looked at, nothing else: a file
    it wrote by its whole path is said once, as written; a file it reads that was not changed
    lately, a folder, a path that is no file, the kept folder by its whole path and a file in
    the working directory named by its whole path (said as the listing says it) are not."""
    import os

    from langchain_core.messages import ToolMessage

    from tests.support.chat_model import ScriptedChatModel
    from trellis.harness.sandbox import OUTPUTS_BESIDE
    from trellis.harness.sandbox.local import LocalFolders

    home = tmp_path / "home"
    (home / "reports").mkdir(parents=True)
    old = tmp_path / "old.csv"
    old.write_text("a,b\n")
    os.utime(old, (0, 0))
    report = f"{home}/reports/q3.html"  # ``~`` is the run's folder: this one is outside it
    steps = [
        ("execute", {"command": "echo first"}),
        ("execute", {"command": f"echo '<p/>' > {report} && cat {report}"}),
        ("execute", {"command": f"cat {old} {report}; ls {tmp_path} /nowhere/x.txt"}),
        ("execute", {"command": 'echo x > "$PWD"/here.txt; echo y > "$PWD/outputs/r.txt"'}),
        "done",
    ]
    model = ScriptedChatModel(turns=steps)
    provider = LocalFolders(tmp_path / "runs")
    agent = arm(harness.wrap(ReAct("s", model, backend=sandbox(provider)), id="outside"), [])
    assert (await agent.run("make the report", user="u")).answer == "done"
    told = [m.text for m in model.seen[-1] if isinstance(m, ToolMessage)]
    beside = OUTPUTS_BESIDE.split("{")[0]
    assert "not given to the user" not in told[0], told[0]
    assert told[1].count(beside) == 1 and f"the user: {report}." in told[1], told[1]
    assert "not given to the user" not in told[2], told[2]
    assert told[3].count(beside) == 1 and "names it: here.txt." in told[3], told[3]


@pytest.mark.parametrize(
    "path",
    [
        "q3.csv",
        "reports/q3.csv",
        "a/b/c/q3.csv",
        "outputs/q3.csv",
        "outputs/reports/q3.csv",
        "outputs/a/b/q3.csv",
    ],
)
async def test_a_file_a_command_leaves_at_any_depth_is_known_to_be_the_users_or_not(
    harness: Harness, path: str
) -> None:
    """A command leaves a new file somewhere under the working directory: in the kept folder,
    at any depth, it is the user's, and anywhere else — beside the folder, in a folder of its
    own — the model is told, with the command's result, that only its answer gives it.
    Only files directly in the working directory were looked at, so one written a folder
    down was neither: the answer said it was delivered."""
    from langchain_core.messages import ToolMessage

    from tests.support.chat_model import ScriptedChatModel
    from trellis.harness.sandbox import OUTPUTS_BESIDE, OUTPUTS_HOLD

    provider = FakeSandboxes()
    steps = [
        ("execute", {"command": "echo first"}),  # the first look: nothing is new yet
        ("execute", {"command": f"touch {path}"}),
        "done",
    ]
    model = ScriptedChatModel(turns=steps)
    target = ReAct("s", model, backend=sandbox(provider))
    agent = arm(harness.wrap(target, id=f"depth-{path.count('/')}-{path[:3]}"), [])
    assert (await agent.run("make the file", user="u")).answer == "done"
    told = [m.text for m in model.seen[-1] if isinstance(m, ToolMessage)][-1]
    folder = "/workspace/outputs"
    beside = OUTPUTS_BESIDE.format(folder=folder, files=path)
    if path.startswith("outputs/"):  # in the kept folder: the user's
        below = path.removeprefix("outputs/")
        assert OUTPUTS_HOLD.format(folder=folder, files=f"{below} (0 bytes)") in told, told
        assert "not given to the user" not in told
    else:
        assert beside in told, told


async def test_twenty_new_files_beside_the_folder_are_named_and_the_rest_counted(
    harness: Harness,
) -> None:
    """One command leaves new files beside the kept folder: up to 20 are named, with no
    count; past 20, the first 20 and how many more."""
    from langchain_core.messages import ToolMessage

    from tests.support.chat_model import ScriptedChatModel
    from trellis.harness.sandbox import OUTPUTS_BESIDE

    twenty = [f"a{n:02}.csv" for n in range(20)]
    more = [f"b{n:02}.csv" for n in range(21)]
    steps = [
        ("execute", {"command": "echo first"}),
        ("execute", {"command": "touch " + " ".join(twenty)}),
        ("execute", {"command": "touch " + " ".join(more)}),
        "done",
    ]
    model = ScriptedChatModel(turns=steps)
    agent = arm(harness.wrap(ReAct("s", model, backend=sandbox(FakeSandboxes())), id="many"), [])
    assert (await agent.run("make the files", user="u")).answer == "done"
    told = [m.text for m in model.seen[-1] if isinstance(m, ToolMessage)]
    folder = "/workspace/outputs"
    assert OUTPUTS_BESIDE.format(folder=folder, files=", ".join(twenty)) in told[1], told[1]
    named = ", ".join(more[:20]) + " and 1 more"
    assert OUTPUTS_BESIDE.format(folder=folder, files=named) in told[2], told[2]


async def test_a_function_targets_own_sandbox_is_its_runs_and_deleted_at_the_end(
    harness: Harness,
) -> None:
    """A function target's code adds the sandbox (``agent.tools.use``): its run's, paused and
    deleted as a builder's would be."""
    provider = PausingSandboxes()
    box = sandbox(provider)

    async def work(input: str, agent: Runtime) -> Any:
        assert await agent.tools.use(box.tools()) == [
            "sandbox_exec",
            "sandbox_read",
            "sandbox_write",
        ]
        assert await agent.tools.use(box.tools()) == [
            "sandbox_exec",
            "sandbox_read",
            "sandbox_write",
        ]
        current = trellis.current()
        assert current is not None and len(current.added) == 1  # joined once, however often
        await agent.tools.call("sandbox_write", path="a.txt", content="hi")
        await agent.ask("Go on?")
        return await agent.tools.call("sandbox_read", path="a.txt")

    agent = harness.wrap(work, id="own-box")
    paused = await agent.run("x", user="u")
    assert paused.interrupt is not None
    name = f"trellis-{paused.run_id}"
    assert ("pause", name) in provider.calls  # snapshotted and paused with the run
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="y", reviewer="u")
    assert done.answer == "hi" and provider.calls[-1] == ("delete", name)


async def test_a_sandbox_is_given_as_its_tools_the_same_source_every_time(
    harness: Harness,
) -> None:
    box = sandbox(FakeSandboxes())
    assert box.tools() is box.tools() and box.tools().source is box

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.use(box)

    result = await harness.wrap(work, id="bare").run("x", user="u")
    assert result.error is not None and "sandbox().tools()" in result.error.message


async def test_the_first_calls_made_at_once_make_one_sandbox_named_and_labelled_after_the_run(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    spec = SandboxSpec(files={"a.txt": "A", "b.txt": b"B"})
    reads = [("sandbox_read", {"path": "a.txt"}), ("sandbox_read", {"path": "b.txt"})]
    model = ScriptedChat([reads, "read both"])
    agent = arm(
        harness.wrap(ReAct(system_prompt="s", model=model), id="reader"),
        [sandbox(provider, spec=spec).tools()],
    )
    result = await agent.run("read", user="u")
    assert result.answer == "read both"
    assert provider.made() == [f"trellis-{result.run_id}"]  # one, however many came at once
    told = [m["content"] for m in model.requests[1]["messages"] if m["role"] == "tool"]
    assert told == ["A", "B"]  # the files it was made with
    assert provider.boxes == {}


async def test_a_pause_snapshots_and_pauses_the_sandbox_and_the_resume_attaches_to_it(
    harness: Harness,
) -> None:
    provider = PausingSandboxes()

    async def work(input: str, agent: Runtime) -> list[Any]:
        first = await agent.tools.call("sandbox_exec", command="echo one")
        await agent.ask("Go on?")
        second = await agent.tools.call("sandbox_exec", command="echo two")
        return [first["stdout"], second["stdout"]]

    agent = arm(harness.wrap(work, id="worker"), [sandbox(provider).tools()])
    waiting = await agent.run("go", user="u")
    assert waiting.status is RunStatus.PAUSED and waiting.interrupt is not None
    name = f"trellis-{waiting.run_id}"
    record = await harness.runs.get(waiting.run_id, tenant="default")
    assert record is not None and record.checkpoint is not None
    assert (await journal_of(harness.runs, record)).sandbox == {
        "provider": "fake",
        "id": name,
        "labels": {RUN: waiting.run_id, TENANT: "default", "trellis.agent_id": "worker"},
        "snapshot": f"{name}@0",
    }
    assert provider.boxes[name].paused
    done = await agent.resume(waiting.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    assert done.answer == ["one", "two"]
    assert provider.commands == ["echo one", "echo two"]  # the first replayed, not run again
    assert provider.calls == [
        ("create", name),
        ("snapshot", name),
        ("pause", name),
        ("attach", name),
        ("delete", name),
    ]
    assert provider.snapshots == {}  # deleted with it


async def test_a_sandbox_lost_while_its_run_waited_is_made_again_from_its_snapshot(
    harness: Harness,
) -> None:
    provider = PausingSandboxes()

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_write", path="a.txt", content="kept")
        await agent.ask("Go on?")
        return await agent.tools.call("sandbox_read", path="a.txt")

    agent = arm(harness.wrap(work, id="restorer"), [sandbox(provider).tools()])
    waiting = await agent.run("go", user="u")
    assert waiting.interrupt is not None
    provider.boxes.clear()  # the provider lost it (expired, a host restarted)
    done = await agent.resume(waiting.interrupt.interrupt_id, "answer", answer="y", reviewer="u")
    assert done.answer == "kept"
    name = f"trellis-{waiting.run_id}"
    assert [call for call, _ in provider.calls] == [
        "create",
        "snapshot",
        "pause",
        "attach",
        "restore",
        "delete",
    ]
    assert provider.calls[-1] == ("delete", name)


async def test_a_sandbox_lost_after_a_call_changed_it_is_lost_never_replaced(
    harness: Harness,
) -> None:
    provider = PausingSandboxes()
    crashes = [Crash()]

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_write", path="a.txt", content="1")
        await agent.ask("Go on?")
        await agent.tools.call("sandbox_write", path="b.txt", content="2")  # past the snapshot
        if crashes:
            raise crashes.pop()
        return await agent.tools.call("sandbox_read", path="b.txt")

    store = harness.runs
    assert isinstance(store, LocalRuns)
    agent = arm(harness.wrap(work, id="careful"), [sandbox(provider).tools()])
    handle = await agent.start("go", user="u")
    assert await harness.worker([agent]).run_once()
    paused_record = await handle.status()
    assert paused_record.awaiting is not None
    await agent.resume(paused_record.awaiting.interrupt_id, "answer", answer="yes", reviewer="u")
    await crash_once(store, agent, handle)
    provider.boxes.clear()
    assert await harness.worker([agent]).run_once()
    done = await handle.result(wait=5)
    name = f"trellis-{handle.id}"
    assert done.answer == f"sandbox_read failed: the sandbox {name} is gone"
    assert ("restore", name) not in provider.calls and provider.made() == [name]


async def test_a_crash_right_after_the_sandbox_was_made_adopts_it_in_the_next_attempt(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    provider.crash, provider.crash_after_create = Crash(), True

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_read", path="seed.txt")

    store = harness.runs
    assert isinstance(store, LocalRuns)
    seeded = sandbox(provider, spec=SandboxSpec(files={"seed.txt": "seeded"}))
    agent = arm(harness.wrap(work, id="adopter"), [seeded.tools()])
    handle = await agent.start("go", user="u")
    await crash_once(store, agent, handle)  # made, but not yet recorded
    assert (await handle.status()).checkpoint is None
    assert await harness.worker([agent]).run_once()
    done = await handle.result(wait=5)
    name = f"trellis-{handle.id}"
    assert done.answer == "seeded"
    assert provider.calls == [("create", name), ("adopt", name), ("delete", name)]


async def test_a_crash_replays_the_commands_that_ran_and_attaches_for_the_next(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    crashes = [Crash()]

    async def work(input: str, agent: Runtime) -> list[str]:
        said = [(await agent.tools.call("sandbox_exec", command="echo one"))["stdout"]]
        if crashes:
            raise crashes.pop()
        said.append((await agent.tools.call("sandbox_exec", command="echo two"))["stdout"])
        return said

    store = harness.runs
    assert isinstance(store, LocalRuns)
    agent = arm(harness.wrap(work, id="replayer"), [sandbox(provider).tools()])
    handle = await agent.start("go", user="u")
    await crash_once(store, agent, handle)
    record = await handle.status()
    sandboxed = (await journal_of(store, record)).sandbox
    assert sandboxed is not None and sandboxed["id"] == f"trellis-{handle.id}"
    assert await harness.worker([agent]).run_once()
    assert (await handle.result(wait=5)).answer == ["one", "two"]
    assert provider.commands == ["echo one", "echo two"]
    assert [call for call, _ in provider.calls] == ["create", "attach", "delete"]


async def test_a_command_running_when_its_worker_died_is_of_unknown_effect_never_run_again(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    provider.crash = Crash()

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command="crash")

    store = harness.runs
    assert isinstance(store, LocalRuns)
    agent = arm(harness.wrap(work, id="crasher"), [sandbox(provider).tools()])
    handle = await agent.start("go", user="u")
    await crash_once(store, agent, handle)
    assert await harness.worker([agent]).run_once()
    done = await handle.result(wait=5)
    assert done.answer == f"sandbox_exec was interrupted by a crash; {UNKNOWN}"
    assert provider.commands == ["crash"]


async def test_a_command_out_of_time_is_killed_and_its_effect_is_unknown(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command="sleep 5")

    agent = arm(harness.wrap(work, id="slow"), [sandbox(provider, call_timeout=0.05).tools()])
    result = await agent.run("go", user="u")
    assert result.answer == f"sandbox_exec timed out after 0.05s; {UNKNOWN}"
    assert provider.killed == ["sleep 5"]


async def test_the_catalog_governs_the_sandbox_tools_like_any_other() -> None:
    governance = Governance(FakeCatalog({"sandbox_exec": Rule(risk="irreversible")}))
    provider = FakeSandboxes()

    async def work(input: str, agent: Runtime) -> Any:
        return (await agent.tools.call("sandbox_exec", command="echo approved"))["stdout"]

    async with with_governance(Harness(config=Settings()), governance) as h:
        agent = arm(h.wrap(work, id="governed"), [sandbox(provider).tools()])
        waiting = await agent.run("go", user="u")
        assert waiting.interrupt is not None and waiting.interrupt.tool_call is not None
        assert waiting.interrupt.tool_call.tool == "sandbox_exec" and provider.calls == []
        done = await agent.resume(waiting.interrupt.interrupt_id, "approve", reviewer="cfo")
    assert done.answer == "approved"


async def test_what_a_command_prints_reaches_the_stream_and_memory_as_it_is(
    memory_harness: Harness, memory_service: Any
) -> None:
    secret = "sk-live0123456789abcdef"
    provider = FakeSandboxes()
    keyed = sandbox(provider, spec=SandboxSpec(files={"key.txt": secret}))

    async def work(input: str, agent: Runtime) -> Any:
        return (await agent.tools.call("sandbox_exec", command="cat key.txt"))["stdout"]

    agent = arm(memory_harness.wrap(work, id="leaky"), [keyed.tools()])
    events = [e async for e in agent.stream("go", user="u")]
    assert events[-1].data["result"] == secret  # the model and the tool had it as it is
    [(_, shown)] = results(events)
    assert shown["stdout"] == secret  # an on_output hook masks what a user sees
    await memory_harness.writes.drain()
    [recorded] = memory_service.named("record_tool")
    assert recorded.body["output"]["stdout"] == secret


async def test_a_run_that_fails_times_out_or_is_cancelled_deletes_its_sandbox(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    started = asyncio.Event()

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_exec", command="echo made")
        if input == "fail":
            raise ValueError("broken")
        started.set()
        await asyncio.sleep(5)

    agent = arm(harness.wrap(work, id="ender"), [sandbox(provider).tools()])
    failed = await agent.run("fail", user="u")
    late = await agent.run("wait", user="u", run_timeout=0.2)
    assert (failed.status, late.status) == (RunStatus.ERROR, RunStatus.TIMEOUT)
    started.clear()
    running = asyncio.create_task(agent.run("wait", user="u"))
    await started.wait()
    [run_id] = list(agent.running)
    await agent.cancel(run_id, reason="not needed")
    assert (await running).status is RunStatus.CANCELLED
    stream, streamed = agent.stream("wait", user="u"), ""
    async for event in stream:
        if event.type is RunEventType.TOOL_CALL_RESULT:
            streamed = event.run_id
            break
    await stream.aclose()  # the caller went away: the run ends CANCELLED
    async with asyncio.timeout(10):  # its attempt ends after the stream did, however slowly
        while streamed in agent.running:  # noqa: ASYNC110 - the attempt's task is the run's own
            await asyncio.sleep(0.01)
    asked = arm(harness.wrap(_asking, id="asker"), [sandbox(provider).tools()])
    for decided in ("cancel", "resume"):
        waiting = await asked.run("x", user="u")  # paused: no attempt ends it when cancelled
        assert waiting.interrupt is not None
        if decided == "cancel":
            await asked.cancel(waiting.run_id, reason="not needed")
        else:
            await asked.resume(waiting.interrupt.interrupt_id, "cancel", reviewer="u")
    # one a worker elsewhere runs is that worker's to stop (at its next heartbeat), and so is
    # its sandbox
    handle = await asked.start("x", user="u")
    assert await harness.runs.claim("w-elsewhere", [asked.id]) is not None
    assert (await asked.cancel(handle.id)).status is RunStatus.RUNNING
    made, deleted = provider.made(), [n for c, n in provider.calls if c == "delete"]
    assert len(made) == 6 and deleted == made and provider.boxes == {}


async def test_a_queued_run_agent_runs_again_goes_on_in_its_sandbox() -> None:
    provider = FakeSandboxes()
    busy = [ToolError("the service is busy", retryable=True)]

    async def work(input: str, agent: Runtime) -> Any:
        said = (await agent.tools.call("sandbox_exec", command="echo made"))["stdout"]
        if busy:
            raise busy.pop()
        return said

    async with Harness(config=Settings(), runs=Retrying()) as h:
        agent = arm(h.wrap(work, id="retried"), [sandbox(provider).tools()])
        handle = await agent.start("go", user="u")
        assert await h.worker([agent]).run_once()
        await h.writes.drain()  # the reaper too: the run is queued again, not ended
        assert (await handle.status()).status is RunStatus.QUEUED
        assert [call for call, _ in provider.calls] == ["create"]
        assert await h.worker([agent]).run_once()
        assert (await handle.result(wait=5)).answer == "made"
    # the attempt that ended the run ran nothing in the sandbox (its command was replayed): it
    # attached the run's sandbox all the same, to keep what the run left for its user
    assert [call for call, _ in provider.calls] == ["create", "attach", "delete"]
    assert provider.commands == ["echo made"]  # replayed in the next attempt


class Retrying(LocalRuns):
    """Queues a run that failed with an error that may pass again, as agent-runs does."""

    async def finish(
        self,
        run_id: str,
        status: RunStatus,
        *,
        error: AgentError | None = None,
        worker_id: str | None = None,
        **fields: Any,
    ) -> RunRecord:
        if error is not None and error.retryable and worker_id is not None:
            return await self.release(run_id, worker_id, tenant=fields.get("tenant"))
        return await super().finish(run_id, status, error=error, worker_id=worker_id, **fields)


async def test_a_sandbox_its_runs_end_and_the_reaper_delete_at_once_is_deleted_once(
    harness: Harness,
) -> None:
    """The reaper (in the background, when a process makes a sandbox) lists a sandbox whose
    run has just ended in this process while that run's end deletes it: one of them deletes
    it, the other passes it over — never two deletes of one sandbox at once (a provider may
    refuse the second, which would stop the reaper's round and log the run's end as not
    deleted)."""

    async def work(input: str, agent: Runtime) -> Any:
        return "done"

    provider = FakeSandboxes()
    agent = arm(harness.wrap(work, id="ended"), [sandbox(provider).tools()])
    ended_run = await agent.run("x", user="u")
    ref = SandboxRef(
        provider="fake",
        id=f"trellis-{ended_run.run_id}",
        labels={RUN: ended_run.run_id, TENANT: "default"},
    )
    await provider.create(ref, SandboxSpec())  # its run ends now, its sandbox not deleted yet
    await asyncio.gather(
        reap(provider, harness.runs, tenant="default"),
        ended(agent, ref.model_dump(), ended_run.run_id),
    )
    assert [c for c in provider.calls if c == ("delete", ref.id)] == [("delete", ref.id)]
    assert provider.boxes == {}


async def test_the_reaper_deletes_what_ended_runs_left_and_nothing_else(
    harness: Harness,
) -> None:
    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command="echo hi")

    finished = await arm(harness.wrap(work, id="done"), [sandbox(FakeSandboxes()).tools()]).run(
        "x", user="u"
    )
    provider = FakeSandboxes()
    waiting = await arm(harness.wrap(_asking, id="asking"), [sandbox(provider).tools()]).run(
        "x", user="u"
    )
    left = SandboxRef(provider="fake", id="left", labels={RUN: finished.run_id, TENANT: "default"})
    unknown = SandboxRef(provider="fake", id="unknown", labels={RUN: "run_gone", TENANT: "default"})
    other = SandboxRef(provider="fake", id="other", labels={RUN: finished.run_id, TENANT: "t2"})
    for ref in (left, unknown, other):
        await provider.create(ref, SandboxSpec())
    deleted = await reap(provider, harness.runs, tenant="default")
    assert [r.id for r in deleted] == ["left"]  # a paused run's, an unknown run's: left alone
    assert sorted(provider.boxes) == sorted(["unknown", "other", f"trellis-{waiting.run_id}"])
    # a process reaps in the background when it makes a sandbox: once, then every 10 minutes
    again = FakeSandboxes()
    source = sandbox(again)
    late = arm(harness.wrap(work, id="late"), [source.tools()])
    for _ in range(2):
        await again.create(left, SandboxSpec())
        await late.run("x", user="u")
        await harness.writes.drain()
    assert sorted(again.boxes) == ["left"]  # reaped the first time, not the second
    # within 10 minutes of the last (a minute to spare for this test's own time): not again
    source._reaped["default"] = time.monotonic() - 540
    await again.create(left, SandboxSpec())
    await late.run("x", user="u")
    await harness.writes.drain()
    assert sorted(again.boxes) == ["left"]
    source._reaped["default"] = time.monotonic() - 600
    await late.run("x", user="u")
    await harness.writes.drain()
    assert again.boxes == {}


async def _asking(input: str, agent: Runtime) -> Any:
    await agent.tools.call("sandbox_exec", command="echo hi")
    return await agent.ask("Go on?")


def test_a_sandbox_name_is_at_most_63_characters_else_the_run_ids_digest() -> None:
    from types import SimpleNamespace

    from trellis.harness.sandbox import ref_of

    def named(run_id: str) -> str:
        run: Any = SimpleNamespace(run_id=run_id, tenant="t", agent_id="a")
        return ref_of(run, "fake").id

    assert named("r" * 55) == "trellis-" + "r" * 55  # 63 characters: the run's own id
    longer = named("r" * 56)
    assert longer.startswith("trellis-") and "r" * 56 not in longer and len(longer) <= 63
    assert named("r/1") != "trellis-r/1"  # not a name every provider takes: its digest too


def test_without_a_provider_a_sandbox_is_dockers_of_the_image_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Docker's, in the tenant's shared container (``SharedDockerSandbox``), where its daemon
    answers (else the run's own folder on this machine: ``test_host_default``)."""
    from trellis.harness import sandbox as sandbox_module

    monkeypatch.setattr(sandbox_module, "docker_answers", lambda: True)
    chosen = sandbox(image="registry.test/img:1").provider_for()
    assert isinstance(chosen, SharedDockerSandbox) and chosen.image == "registry.test/img:1"
    assert isinstance(chosen.docker, DockerSandbox)
    assert cast(SharedDockerSandbox, sandbox().provider_for()).image == DEFAULT_IMAGE
    given = FakeSandboxes()
    assert sandbox(given).provider_for() is given
    with pytest.raises(ConfigurationError, match="sandbox_exec: a timeout is a number of seconds"):
        sandbox(call_timeout=0)


async def test_a_large_file_is_read_in_parts_and_a_sandbox_of_another_provider_is_lost(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    files: dict[str, str | bytes] = {
        "big.txt": "x" * (256 * 1024 + 1),
        "fits.txt": "y" * (256 * 1024),
    }
    source = sandbox(provider, spec=SandboxSpec(files=files))

    async def reads(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_read", path=input)

    fits = await arm(harness.wrap(reads, id="fits"), [source.tools()]).run("fits.txt", user="u")
    assert fits.answer == "y" * (256 * 1024)  # 256 KiB: read at once

    big = await arm(harness.wrap(reads, id="big"), [source.tools()]).run("big.txt", user="u")
    assert big.answer == (
        "sandbox_read failed: big.txt is 262145 bytes, more than the 262144 "
        "read at once: read a part of it with sandbox_exec (head -c, tail -c, sed -n)"
    )
    agent = arm(harness.wrap(_asking, id="moved"), [source.tools()])
    waiting = await agent.run("x", user="u")
    assert waiting.interrupt is not None
    source.provider = Renamed()  # the deployment changed its provider while the run waited

    async def again(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command="echo later")

    agent.target = again  # the same run continues in code that calls the sandbox again
    done = await agent.resume(waiting.interrupt.interrupt_id, "answer", answer="y", reviewer="u")
    assert done.answer == (
        f"sandbox_exec failed: the run's sandbox trellis-{waiting.run_id} is a fake sandbox, "
        "and its tools make renamed sandboxes now"
    )


class Renamed(FakeSandboxes):
    name = "renamed"


async def test_a_sandbox_that_cannot_be_paused_is_a_warning_and_one_no_source_holds_is_left(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    provider = Unpausable()
    plain = harness.wrap(_asking, id="plain")  # an agent without the sandbox's source

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_exec", command="echo hi")
        await paused(dataclasses.replace(agent, agent=plain))  # nothing: not its source
        await ended(plain, agent.replay.journal.sandbox, agent.run_id)
        return await agent.ask("Go on?")

    agent = arm(harness.wrap(work, id="stubborn"), [sandbox(provider).tools()])
    with caplog.at_level(logging.INFO, logger="trellis.sandbox"):
        events = [e async for e in agent.stream("x", user="u")]
        run_id = events[-1].run_id
        name = f"trellis-{run_id}"
        [warning] = custom(events, "warning")
        assert warning == {
            "code": "sandbox",
            "message": f"the sandbox {name} was not snapshotted and paused: the daemon is gone",
        }
        assert f"the sandbox {name} of run {run_id} is left to the reaper" in caplog.text
        assert provider.boxes  # still there
        await agent.resume(events[-1].data["interrupt"]["interrupt_id"], "cancel", reviewer="u")
    assert f"the sandbox {name} of run {run_id} was deleted" in caplog.text
    assert provider.boxes == {}


async def test_an_agent_whose_sandbox_is_another_providers_leaves_a_runs_sandbox_to_the_reaper(
    harness: Harness,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The sandbox a run's journal names is deleted only through the provider that made it. An
    agent whose own sandbox is of another provider — the shell a deployment gives every agent
    by itself (``TRELLIS_HOST_EXECUTION=allow``), as a handoff's router has while its
    specialist's sandbox is the run's — leaves it to the reaper and says so: it does not ask
    its own provider to delete it and log it deleted while it is still there."""
    from trellis.harness import sandbox as sandbox_module
    from trellis.harness.sandbox.local import LocalFolders

    given = sandbox(LocalFolders(tmp_path / "runs"))
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", given)
    provider = FakeSandboxes()
    router = harness.wrap(_asking, id="router")  # the deployment's shell: another provider
    left: list[str] = []

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_exec", command="echo hi")
        await ended(router, agent.replay.journal.sandbox, agent.run_id)
        left.extend(provider.boxes)
        return "done"

    specialist = arm(harness.wrap(work, id="specialist"), [sandbox(provider).tools()])
    with caplog.at_level(logging.INFO, logger="trellis.sandbox"):
        result = await specialist.run("x", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    name = f"trellis-{result.run_id}"
    assert left == [name]  # the router's end deleted nothing
    assert f"the sandbox {name} of run {result.run_id} is left to the reaper" in caplog.text
    deleted = f"the sandbox {name} of run {result.run_id} was deleted"
    assert caplog.text.count(deleted) == 1 and provider.boxes == {}  # by its own run's end


class Unpausable(PausingSandboxes):
    async def pause(self, ref: SandboxRef) -> None:
        raise ConnectionError("the daemon is gone")


async def test_a_sandbox_whose_delete_fails_is_left_to_the_reaper(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    provider = Undeletable()

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command="echo hi")

    agent = arm(harness.wrap(work, id="sticky"), [sandbox(provider).tools()])
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        result = await agent.run("x", user="u")
    assert result.status is RunStatus.SUCCESS
    assert f"the sandbox trellis-{result.run_id} of run {result.run_id} was not deleted" in (
        caplog.text
    )


class Undeletable(FakeSandboxes):
    async def delete(self, ref: SandboxRef) -> None:
        raise ConnectionError("the daemon is gone")


def test_a_run_id_no_provider_takes_as_a_name_is_named_by_its_digest() -> None:
    def runtime(run_id: str) -> Runtime:
        return cast(Runtime, SimpleNamespace(run_id=run_id, tenant="t", agent_id="a"))

    assert ref_of(runtime("run_1"), "fake").id == "trellis-run_1"
    for odd in ("task:42/7", "run_" + "x" * 60):
        name = ref_of(runtime(odd), "fake").id
        assert name.startswith("trellis-") and len(name) == len("trellis-") + 32
    assert ref_of(runtime("task:42/7"), "fake").labels == {
        RUN: "task:42/7",
        TENANT: "t",
        "trellis.agent_id": "a",
    }


async def test_way_2_a_provider_and_governed_without_a_harness() -> None:
    provider = FakeSandboxes()
    box = await provider.create(SandboxRef(provider="fake", id="mine"), SandboxSpec())

    async def sandbox_exec(command: str) -> dict[str, Any]:
        return (await box.exec(command, timeout=10, env={"TOKEN": "t"})).model_dump()

    run = governed(sandbox_exec, Governance(), side_effects="write", on_ask=lambda decision: True)
    assert await run(command="echo hi") == {"exit_code": 0, "stdout": "hi TOKEN=t", "stderr": ""}
    await provider.delete(box.ref)
    assert provider.boxes == {}


CARD = (
    "Its environment: Python 3.12.7; installed: numpy 2.1.0, openpyxl 3.1.5. It has no "
    "network: nothing else can be installed."
)


async def test_sandbox_exec_is_described_with_the_images_environment_read_once() -> None:
    """The card is read in a sandbox made for it alone, deleted at once, once per process."""
    provider = FakeSandboxes()
    box = sandbox(provider)
    first, again = await box.tools().resolve(), await box.tools().resolve()
    assert first[0].spec.description.endswith(CARD)
    assert again[0].spec.description == first[0].spec.description
    assert [t.spec.description for t in first[1:]] == [t.spec.description for t in box._tools[1:]]
    [made, deleted] = provider.probes
    assert made[0] == "create" and deleted == ("delete", made[1]) and provider.boxes == {}
    assert provider.calls == []  # no run's sandbox was made for it


async def test_the_card_says_what_it_can_and_a_probe_that_fails_leaves_the_tool_as_it_was(
    caplog: pytest.LogCaptureFixture,
) -> None:
    open_box = FakeSandboxes()
    open_box.environment = "3.13.1\n" + " ".join(f"p{n:03}==1" for n in range(85))
    card = await sandbox(open_box, spec=SandboxSpec(network="open")).card()
    assert card.startswith("Its environment: Python 3.13.1; installed: p000 1, p001 1")
    assert card.endswith("p079 1 and 5 more.")  # no network sentence: it has one
    open_box.environment = "3.13.1\n" + " ".join(f"p{n:03}==1" for n in range(80))
    eighty = await sandbox(open_box, spec=SandboxSpec(network="open")).card()
    assert eighty.endswith("p079 1.")  # 80: each named, no count
    bare = FakeSandboxes()
    bare.environment = "3.12.7"
    assert await sandbox(bare).card() == (
        "Its environment: Python 3.12.7; installed: the standard library only. It has no "
        "network: nothing else can be installed."
    )
    assert card_of(ExecResult(exit_code=127, stderr="python3: not found"), offline=True) == (
        "The sandbox has no Python (python3): run shell commands only."
    )
    broken = FakeSandboxes()

    async def unreachable(ref: SandboxRef, spec: SandboxSpec) -> Any:
        raise ToolError("Docker is not reachable", source="tools")

    broken.create = unreachable  # type: ignore[method-assign]
    source = sandbox(broken)
    with caplog.at_level("WARNING", logger="trellis.sandbox"):
        tools = await source.tools().resolve()
    assert tools[0].spec.description == source._tools[0].spec.description
    assert "environment card was not read: Docker is not reachable" in caplog.text


@pytest.mark.host_execution
@pytest.mark.usefixtures("writes_unasked")
async def test_the_run_own_folder_is_never_said_to_have_no_network(
    harness: Harness, tmp_path: Path
) -> None:
    """A sandbox on this machine with no isolation (``LocalFolders``: what ``sandbox()`` falls
    back to with no Docker daemon) confines no network, whatever its spec says: neither its
    card nor a missing module's hint tells the model it has none."""
    from trellis.harness.sandbox.local import LocalFolders

    plain = sandbox(LocalFolders(tmp_path / "runs"))
    card = await plain.card()
    assert card.startswith("Its environment: Python "), card
    assert "network" not in card, card

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command="python3 -c 'import no_such_mod_x'")

    agent = arm(harness.wrap(work, id="plain"), [plain.tools()])
    result = await agent.run("x", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    said = str(result.answer)
    assert "no_such_mod_x is not installed in the sandbox: install it" in said, said
    assert "network" not in said, said


async def test_outputs_written_before_a_pause_are_kept_by_the_attempt_that_ends_the_run() -> None:
    """The run's sandbox is the one its journal names, whichever attempt worked in it: a file
    written in ``outputs/`` before the run paused for a person is kept when the run succeeds,
    though the attempt that ends it ran nothing in the sandbox. A sandbox that is gone by
    then is a warning, and the run's success stands."""
    harness = Harness(config=Settings(files_url=f"memory://paused-outputs-{id(object())}"))
    provider = FakeSandboxes()
    box = sandbox(provider)
    seen: dict[str, Any] = {}

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.use(box.tools())
        await agent.tools.call("sandbox_write", path="outputs/report.csv", content="n\n1\n")
        seen["runtime"] = trellis.current()
        await agent.ask("Go on?")
        return "done"

    agent = harness.wrap(work, id="paused-outputs")
    for lost in (False, True):
        paused = await agent.run("go", user="u")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        if lost:  # deleted behind the run's back, and it left no snapshot
            provider.boxes.clear()
        watching: list[Any] = []

        async def watch(run_id: str = paused.run_id, into: list[Any] = watching) -> None:
            async for event in agent.events(run_id):
                into.append(event)

        watcher = asyncio.create_task(watch())
        await asyncio.sleep(0)  # following the run before it goes on
        interrupt = paused.interrupt.interrupt_id
        done = await agent.resume(interrupt, "answer", answer="yes", reviewer="u")
        await watcher
        assert done.status is RunStatus.SUCCESS, done.error
        size = await harness.files.size(seen["runtime"].files_folder(), "report.csv")
        warned = [w["message"] for w in custom(watching, "warning") if w["code"] == "sandbox"]
        if lost:
            assert size is None and len(warned) == 1
            assert warned[0].startswith("the run's sandbox was not read for its files: ")
        else:
            assert size == 4 and not warned
            assert [f["file"] for f in custom(watching, "file")] == ["report.csv"]


async def test_what_the_runs_code_writes_in_outputs_is_kept_for_its_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On success each file in outputs/ goes to the file store (named in the journal,
    announced) — one in a folder inside it by its path's parts — one of exactly the most kept
    too; one it cannot keep is a warning; a run that fails keeps none."""
    monkeypatch.setattr(trellis.harness.sandbox, "OUTPUT_MAX_BYTES", 4)  # report.csv's size
    harness = Harness(config=Settings(files_url=f"memory://outputs-{id(object())}"))
    provider = FakeSandboxes()
    box = sandbox(provider)
    seen: dict[str, Any] = {}

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.use(box.tools())
        for path in ("outputs/report.csv", "outputs/a b.csv", "outputs/sub/x.txt", "notes.txt"):
            await agent.tools.call("sandbox_write", path=path, content="n\n1\n")
        await agent.tools.call("sandbox_write", path="outputs/big.csv", content="x" * 9)
        seen["runtime"] = trellis.current()
        if input == "fail":
            raise RuntimeError("no answer")
        return "done"

    agent = harness.wrap(work, id="outputs")
    events = [e async for e in agent.stream("go", user="u")]
    runtime = seen["runtime"]
    assert runtime.replay.journal.files == [
        {"name": "report.csv", "size": 4, "content_type": "text/csv", "source": "sandbox_exec"},
        {"name": "sub-x.txt", "size": 4, "content_type": "text/plain", "source": "sandbox_exec"},
    ]
    assert custom(events, "file") == [
        {"file": "report.csv", "size": 4, "content_type": "text/csv", "source": "sandbox_exec"},
        {"file": "sub-x.txt", "size": 4, "content_type": "text/plain", "source": "sandbox_exec"},
    ]
    warned = sorted(w["message"] for w in custom(events, "warning") if w["code"] == "sandbox")
    assert warned[0].startswith("the output a b.csv was not kept: 'a b.csv' is not a file")
    assert warned[1] == "the output big.csv was not kept: 9 bytes, past the 4 kept"
    folder = runtime.files_folder()
    assert await harness.files.size(folder, "report.csv") == 4
    assert provider.calls[-1][0] == "delete"  # kept before the sandbox went
    listed = provider.listed
    failed = [e async for e in agent.stream("fail", user="u")]
    assert custom(failed, "file") == [] and provider.listed == listed
    await harness.aclose()


MISSING: Final = "exits 1 ModuleNotFoundError: No module named 'polars'"


@pytest.mark.parametrize(
    ("spec", "command", "hint"),
    [
        (
            SandboxSpec(memory=256),
            "exits 137 ",
            "Killed (exit 137): the command went past the sandbox's memory limit (256 MiB), or "
            "was killed. Work on the data in parts (read it in chunks, keep only the columns "
            "needed) rather than running it again as it is.",
        ),
        (
            SandboxSpec(),
            "exits 1 MemoryError",
            "Out of memory: the command went past the sandbox's memory limit (the provider's). "
            "Work on the data in parts (read it in chunks, keep only the columns needed) rather "
            "than running it again as it is.",
        ),
        (
            SandboxSpec(),
            MISSING,
            "The module polars is not installed in the sandbox, and the sandbox has no network "
            "to install it: use the standard library (csv, json, statistics, sqlite3) or a "
            "module that is installed.",
        ),
        (
            SandboxSpec(network="open"),
            MISSING,
            "The module polars is not installed in the sandbox: install it (pip install), then "
            "run the command again.",
        ),
        (SandboxSpec(), "exits 2 usage: no such option", None),
        (SandboxSpec(), "echo fine", None),
    ],
)
async def test_a_failed_command_says_what_the_sandbox_knows_about_why(
    harness: Harness, spec: SandboxSpec, command: str, hint: str | None
) -> None:
    """Facts the command's own output lacks: the memory limit it went past, whether a missing
    module can be installed there."""

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command=command)

    agent = arm(harness.wrap(work, id="hints"), [sandbox(FakeSandboxes(), spec=spec).tools()])
    result = await agent.run("x", user="u")
    assert result.answer.get("hint") == hint, result.error


def test_the_rule_of_which_files_are_given_is_one_text_on_every_adapter() -> None:
    """What Claude Code and Kimi Code are told of their ``outputs/`` starts from the one rule
    every shell's text says (``sandbox.GIVEN``): only a file directly there is given."""
    from trellis.harness.sandbox import DELIVERED, DELIVERS_HERE, GIVEN

    assert DELIVERS_HERE.startswith(GIVEN) and GIVEN in DELIVERED


async def test_a_file_past_the_size_kept_is_said_not_to_be_the_users(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A command leaves a file directly in the kept folder past the size kept
    (``OUTPUT_MAX_BYTES``): the model is told, with the command's result, that it is not given
    to the user and why — once — and it is not among the files held for them."""
    from langchain_core.messages import ToolMessage

    import trellis.harness.sandbox as boxes
    from tests.support.chat_model import ScriptedChatModel
    from trellis.harness.sandbox.local import LocalFolders

    monkeypatch.setattr(boxes, "OUTPUT_MAX_BYTES", 8)
    steps = [
        ("execute", {"command": "echo first"}),
        ("execute", {"command": "head -c 9 /dev/zero > outputs/big.bin; echo 1 > outputs/a.csv"}),
        ("execute", {"command": "ls outputs"}),
        "done",
    ]
    model = ScriptedChatModel(turns=steps)
    agent = arm(
        harness.wrap(ReAct("s", model, backend=sandbox(LocalFolders(tmp_path))), id="big"), []
    )
    assert (await agent.run("make the file", user="u")).answer == "done"
    made, listed = [m.text for m in model.seen[-1] if isinstance(m, ToolMessage)][1:]
    over = boxes.OUTPUTS_OVER.format(files="big.bin")
    held = "/outputs/ for the user: a.csv (2 bytes)."
    assert over in made and held in made, made
    assert over not in listed and held in listed, listed
