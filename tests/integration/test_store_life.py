"""What a run leaves on disk and in its stores, and what it keeps: its outputs reach the file
store before its working data goes; a store that does not answer fails the run and leaves its
outputs where a later attempt finds them; working data is removed however the run ends, and
the reaper removes what a dead process left, only on proof its owner is gone."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.integration.test_sandbox import Retrying
from tests.support.arm import arm
from tests.support.journals import journal_of
from tests.support.sandbox import FakeSandboxes
from tests.support.shared_runs import FileRuns
from trellis import Harness, Runtime, Settings, sandbox, tool
from trellis.contracts import RunEventType, RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness import trail
from trellis.harness.files import scope
from trellis.harness.journal import content_key
from trellis.harness.sandbox import (
    ExecResult,
    Limits,
    OutputsNotKept,
    SandboxRef,
    SandboxSpec,
    reap,
)
from trellis.harness.sandbox.base import (
    IDLE_DAYS,
    LIMIT_HINTS,
    RUN,
    TENANT,
    hint,
    within_budget,
)
from trellis.harness.sandbox.isolation import limit_of
from trellis.harness.sandbox.local import LABELS, LocalFolders
from trellis.harness.tools.query import KEPT_FOLDER


def _store_down(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The harness's file store does not answer until the list it returns is cleared."""
    put, down = harness.files.put, [OSError("the bucket did not answer")]

    async def putting(*args: Any, **more: Any) -> Any:
        if down:
            raise down[0]
        return await put(*args, **more)

    monkeypatch.setattr(harness.files, "put", putting)
    return down


async def _writes_an_output(input: str, agent: Runtime) -> Any:
    await agent.tools.call("sandbox_write", path="outputs/report.csv", content="n\n1\n")
    return "saved"


async def test_a_store_that_does_not_answer_fails_the_run_never_raising_into_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file store unreachable when a run that succeeded keeps its outputs: the run is not
    raised into, nor left running — it ends ``ERROR``, its error typed and saying the store did
    not keep the file (retryable: the store may answer again)."""
    harness = Harness(config=Settings(files_url=f"memory://down-{id(monkeypatch)}"))
    _store_down(harness, monkeypatch)
    agent = arm(harness.wrap(_writes_an_output, id="down"), [sandbox(FakeSandboxes()).tools()])
    result = await agent.run("save", user="u")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert (result.error.code, result.error.retryable) == (OutputsNotKept.code, True)
    assert "report.csv" in result.error.message and "did not answer" in result.error.message
    record = await harness.runs.get(result.run_id)
    assert record is not None and record.status is RunStatus.ERROR
    assert record.error is not None and record.error.code == OutputsNotKept.code
    await harness.aclose()


async def test_a_store_that_does_not_answer_leaves_the_outputs_for_the_attempt_that_keeps_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued run whose outputs the store did not take is run again by agent-runs: its sandbox
    is not deleted meanwhile, and the next attempt, the store answering, keeps the file."""
    provider = FakeSandboxes()
    async with Harness(
        config=Settings(files_url=f"memory://again-{id(provider)}"), runs=Retrying()
    ) as h:
        down = _store_down(h, monkeypatch)
        agent = arm(h.wrap(_writes_an_output, id="again"), [sandbox(provider).tools()])
        handle = await agent.start("save", user="u")
        assert await h.worker([agent]).run_once()
        await h.writes.drain()
        assert (await handle.status()).status is RunStatus.QUEUED
        assert [call for call, _ in provider.calls] == ["create"]  # not deleted
        down.clear()
        assert await h.worker([agent]).run_once()
        done = await handle.result(wait=5)
        assert done.answer == "saved"
        record = await h.runs.get(handle.id)
        assert record is not None
        folder = scope("default", "u", record.thread_id or handle.id, handle.id)
        assert await h.files.read(folder, "report.csv") == b"n\n1\n"
    assert [call for call, _ in provider.calls] == ["create", "attach", "delete"]


class _FirstUndeletable(FakeSandboxes):
    """Its first delete fails (the daemon did not answer); the others pass."""

    def __init__(self) -> None:
        super().__init__()
        self.failed = False

    async def delete(self, ref: SandboxRef) -> None:
        if not self.failed:
            self.failed = True
            raise ConnectionError("the daemon did not answer")
        await super().delete(ref)


async def _ended_runs(harness: Harness, count: int) -> list[str]:
    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("sandbox_exec", command="echo hi")

    agent = arm(harness.wrap(work, id="ended"), [sandbox(FakeSandboxes()).tools()])
    return [(await agent.run("x", user="u")).run_id for _ in range(count)]


async def test_a_sandbox_the_reaper_cannot_delete_does_not_stop_it_deleting_the_others(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """One ended run's sandbox whose delete fails is logged and left for the next pass; the
    reaper goes on to the tenant's other ended runs' — never raising into the run whose
    sandbox started it."""
    one, two = await _ended_runs(harness, 2)
    provider = _FirstUndeletable()
    for run_id in (one, two):
        await provider.create(_left(run_id), SandboxSpec())
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        deleted = await reap(provider, harness.runs, tenant="default")
    assert len(deleted) == 1 and len(provider.boxes) == 1
    assert "was not reaped: ConnectionError" in caplog.text
    assert len(await reap(provider, harness.runs, tenant="default")) == 1  # the next pass
    assert provider.boxes == {}


async def test_a_label_the_local_reaper_cannot_read_is_passed_over(
    harness: Harness, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A run's folder on this machine whose label file is not JSON (a write a crash cut short)
    is passed over, said in the log; the tenant's other ended runs' folders are reaped."""
    [ended] = await _ended_runs(harness, 1)
    folders = LocalFolders(tmp_path / "runs")
    await folders.create(_left(ended), SandboxSpec())
    cut = folders.root / LABELS / "trellis-cut.json"
    cut.write_text('{"trellis.run_id": "r', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        deleted = await reap(folders, harness.runs, tenant="default")
    assert [r.id for r in deleted] == [f"trellis-{ended}"]
    assert not (folders.root / f"trellis-{ended}").exists() and cut.exists()
    assert "trellis-cut" in caplog.text


async def test_the_local_reaper_reads_its_tenants_labels_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """D (5c): a tenant's folders' labels are kept in a folder of that tenant's, so a listing
    for one tenant reads none of another's (bounded by the tenant, not the machine); a label
    an older version wrote flat is still read; a tenant's id names no path of its own."""
    folders = LocalFolders(tmp_path / "runs")

    def made(run_id: str, tenant: str) -> SandboxRef:
        return SandboxRef(
            provider="local", id=f"trellis-{run_id}", labels={RUN: run_id, TENANT: tenant}
        )

    await folders.create(made("a1", "acme"), SandboxSpec())
    await folders.create(made("b1", "../beta"), SandboxSpec())
    other = next((folders.root / LABELS).glob("t-*beta/trellis-b1.json"))
    other.write_text("not json", encoding="utf-8")  # read, it would be said in the log
    old = folders.root / LABELS / "trellis-a0.json"
    old.write_text(json.dumps({RUN: "a0", TENANT: "acme"}), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        found = await folders.labelled({TENANT: "acme"})
    assert sorted(r.id for r in found) == ["trellis-a0", "trellis-a1"]
    assert "trellis-b1" not in caplog.text
    assert other.parent.parent == folders.root / LABELS
    await folders.delete(made("a1", "acme"))
    assert [r.id for r in await folders.labelled({TENANT: "acme"})] == ["trellis-a0"]


def _left(run_id: str) -> SandboxRef:
    return SandboxRef(
        provider="fake", id=f"trellis-{run_id}", labels={RUN: run_id, TENANT: "default"}
    )


def test_a_full_disk_is_said_as_the_disks_limit() -> None:
    """A command that failed because the workspaces' volume is full (``ENOSPC``) is told so as
    the disk's limit, with its hint to delete what the run no longer needs — not a bare
    failure (the real daemon: ``tests/live/test_live_store_life.py``)."""
    said = "head: error writing 'standard output': No space left on device\n"
    assert limit_of(1, said) == "disk"
    assert hint(1, said, SandboxSpec(), "disk", offline=True) == LIMIT_HINTS["disk"]
    assert limit_of(0, said) is None


@pytest.mark.parametrize("failures", [2, 3])
async def test_a_direct_runs_output_write_is_tried_again_then_the_run_fails_typed(
    monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """B4, a run nobody queued (no worker makes its attempt again): the store's write of its
    output is tried again, bounded (``READ_RETRIES``: 3 tries in all); the store answering
    within them, the output is kept and the run succeeds; past them, the run ends with the
    typed ``OUTPUTS_NOT_KEPT``. Its sandbox is not held either way (documented)."""
    from trellis.harness.tools import base as tool_base

    monkeypatch.setattr(tool_base, "backoff", lambda attempt, error: 0.0)
    harness = Harness(config=Settings(files_url=f"memory://direct-{id(monkeypatch)}"))
    put, tries = harness.files.put, []

    async def putting(*args: Any, **more: Any) -> Any:
        tries.append(1)
        if len(tries) <= failures:
            raise OSError("the bucket did not answer")
        return await put(*args, **more)

    monkeypatch.setattr(harness.files, "put", putting)
    provider = FakeSandboxes()
    agent = arm(harness.wrap(_writes_an_output, id="direct"), [sandbox(provider).tools()])
    result = await agent.run("save", user="u")
    await harness.aclose()
    assert [call for call, _ in provider.calls] == ["create", "delete"]
    if failures == 2:
        assert result.status is RunStatus.SUCCESS, result.error
        assert len(tries) == 3
    else:
        assert result.status is RunStatus.ERROR and result.error is not None
        assert result.error.code == "OUTPUTS_NOT_KEPT" and len(tries) == 3


async def test_a_sandbox_gone_before_its_outputs_are_read_is_a_warning_and_the_run_ends(
    harness: Harness,
) -> None:
    """The run's sandbox lost (deleted by another, its daemon gone) between its last call and
    the reading of its outputs: the run is not raised into; it ends, the loss said."""
    provider = FakeSandboxes()

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_write", path="outputs/report.csv", content="n\n1\n")
        await agent.wrote_file(Path("/workspace/named.md"), boxed=True)  # a file the user named
        provider.boxes.clear()  # gone before the run's end reads it
        return "saved"

    agent = arm(harness.wrap(work, id="lost"), [sandbox(provider).tools()])
    events = [e async for e in agent.stream("save", user="u")]
    warned = [e.data["message"] for e in events if e.data.get("code") == "sandbox"]
    assert any("is gone" in w for w in warned), warned
    assert events[-1].type is RunEventType.RUN_FINISHED
    assert not [e for e in events if e.data.get("name") == "file"]


# ------------------------------------------------- 6b: a CLI given no folder works in its chat's
def _folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LocalFolders:
    """The runs' folders on this machine, under the test's own folder (the default's, which
    the tests turn off: ``no_code_sandbox_here``)."""
    folders = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(folders))
    return folders


def _idle(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clock past the days a conversation's folder outlives its last turn."""
    later = time.time() + (IDLE_DAYS + 1) * 86_400
    monkeypatch.setattr(sandbox_module, "_clock", lambda: later)


def _cli(kind: str, tmp_path: Path) -> Any:
    """Claude Code (the fake CLI) or Kimi Code (the fake ACP agent), given no ``cwd``."""
    from tests.integration.test_acp import fake
    from tests.integration.test_claude import options

    if kind == "claude":
        return options(tmp_path, [{"text": "ok"}])
    return fake(tmp_path, [{"text": "ok"}], cwd=None)


def _resolved(path: str) -> Path:
    return Path(path).resolve()


def _names(path: str) -> list[str]:
    return [p.name for p in Path(path).iterdir()]


def _is_dir(path: str) -> bool:
    return Path(path).is_dir()


def _cwd(kind: str, tmp_path: Path) -> str:
    from tests.integration.test_acp import recorded
    from tests.integration.test_claude import started_with

    if kind == "claude":
        return started_with(tmp_path)["cwd"]
    return recorded(tmp_path)["started"][-1]["cwd"]


@pytest.mark.parametrize("kind", ["claude", "kimi"])
async def test_a_cli_given_no_folder_works_in_its_conversations_own(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code and Kimi Code given no ``cwd`` work in a folder of their conversation's own
    (tenant, user, thread) on this machine, under the runs' folders (``LocalFolders``) — never
    the service's own working directory, which every user's runs shared (6b). The same
    conversation's next turn works in the same folder: both CLIs key a session by its folder."""
    root = _folders(monkeypatch, tmp_path).root.resolve()
    async with Harness(config=Settings(host_execution="allow")) as h:
        agent = h.wrap(_cli(kind, tmp_path), id=f"cli-{kind}")
        seen = []
        for user, thread in (("ada", "t1"), ("ada", "t1"), ("ada", "t2"), ("bob", "t1")):
            done = await agent.run("hi", user=user, thread=thread)
            assert done.status is RunStatus.SUCCESS, done.error
            seen.append(_cwd(kind, tmp_path))
    first, again, other_thread, other_user = seen
    assert first == again and len({first, other_thread, other_user}) == 3
    assert {_resolved(cwd).parent for cwd in seen} == {root}, seen
    assert _resolved(".") not in {_resolved(cwd) for cwd in seen}


async def test_a_cli_given_a_folder_works_there_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``cwd`` the developer gave is the CLI's, as it is: nothing is made or reaped there."""
    from tests.integration.test_claude import options, started_with

    folders = _folders(monkeypatch, tmp_path)

    work = tmp_path / "mine"
    work.mkdir()
    async with Harness(config=Settings(host_execution="allow")) as h:
        agent = h.wrap(options(tmp_path, [{"text": "ok"}], cwd=str(work)), id="given")
        assert (await agent.run("hi", user="ada", thread="t1")).status is RunStatus.SUCCESS
    assert started_with(tmp_path)["cwd"] == str(work) and not folders.root.exists()


async def test_a_conversations_folder_is_reaped_once_idle_and_its_next_turn_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversation's folder is reaped once its latest run ended (the run store says so)
    and it has been idle the days it outlives its last turn. Its next turn makes it again at
    the same path and continues the same Claude session (resumed by its id: the session is
    the journal's and the CLI's config folder's, not the working folder's)."""
    from tests.integration.test_claude import options, started_with

    folders = _folders(monkeypatch, tmp_path)
    async with Harness(config=Settings(host_execution="allow")) as h:
        agent = h.wrap(options(tmp_path, [{"text": "ok"}]), id="reaped")
        assert (await agent.run("hi", user="ada", thread="t1")).status is RunStatus.SUCCESS
        first = started_with(tmp_path)
        _idle(monkeypatch)
        reaped = await reap(folders, h.runs, tenant="default")
        assert [r.id for r in reaped] == [Path(first["cwd"]).name]
        assert not _is_dir(first["cwd"])
        done = await agent.run("go on", user="ada", thread="t1")
        assert done.status is RunStatus.SUCCESS, done.error
        second = started_with(tmp_path)
    assert second["cwd"] == first["cwd"] and _is_dir(second["cwd"])
    assert second["session"] == first["session"]


async def test_a_conversations_files_outside_its_outputs_outlive_the_reaper_between_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D (5a): a file the first turn left in its conversation's folder (not an output, not
    named) is there for its second turn, the reaper having run between them; once the
    conversation was idle the days its folder outlives its last turn, the reaper takes it."""
    folders = _folders(monkeypatch, tmp_path)

    async def work(input: str, agent: Runtime) -> Any:
        notes = Path(agent.framework_options["cwd"]) / "notes.txt"
        if input == "write":
            notes.write_text("step one done")
            return "written"
        return notes.read_text() if notes.exists() else "gone"

    work.cwd = None  # type: ignore[attr-defined] - a target that names a working folder
    async with Harness(config=Settings()) as h:
        agent = h.wrap(work, id="notes")
        assert (await agent.run("write", user="ada", thread="t1")).answer == "written"
        assert await reap(folders, h.runs, tenant="default") == []
        assert (await agent.run("read", user="ada", thread="t1")).answer == "step one done"
        _idle(monkeypatch)
        assert len(await reap(folders, h.runs, tenant="default")) == 1
        assert (await agent.run("read", user="ada", thread="t1")).answer == "gone"


async def test_a_target_naming_no_folder_with_no_sessions_kept_gets_its_chats_folder_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any target with a ``cwd`` it leaves unset gets its conversation's folder, made again
    after the reaper took it; a framework that keeps no live session has none to close."""
    folders = _folders(monkeypatch, tmp_path)

    async def work(input: str, agent: Runtime) -> Any:
        return agent.framework_options["cwd"]

    work.cwd = None  # type: ignore[attr-defined] - a target that names a working folder
    async with Harness(config=Settings()) as h:
        agent = h.wrap(work, id="named")
        first = (await agent.run("x", user="ada", thread="t1")).answer
        _idle(monkeypatch)
        assert [r.id for r in await reap(folders, h.runs, tenant="default")] == [Path(first).name]
        again = (await agent.run("x", user="ada", thread="t1")).answer
    assert again == first and _is_dir(again)


async def test_a_turn_keeps_its_folder_from_a_pass_that_listed_its_chats_last_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reaper's pass began as the turn waited for room in the write queue, and listed the
    chat's idle folder under its last turn's label: by its delete the folder is the turn's."""
    folders = _folders(monkeypatch, tmp_path)
    listed, goes_on, passes = asyncio.Event(), asyncio.Event(), []

    async def work(input: str, agent: Runtime) -> Any:
        folder = Path(agent.framework_options["cwd"])
        (folder / f"{input}.txt").write_text(input)
        return str(folder)

    work.cwd = None  # type: ignore[attr-defined]
    async with Harness(config=Settings()) as h:

        class Slow:
            async def get(self, run_id: str, *, tenant: str) -> Any:
                listed.set()
                await goes_on.wait()
                return await h.runs.get(run_id, tenant=tenant)

        async def waits(self: Any, provider: Any, runtime: Runtime) -> None:
            passes.append(asyncio.create_task(reap(provider, Slow(), tenant=runtime.tenant)))  # type: ignore[arg-type]
            await listed.wait()

        agent = h.wrap(work, id="named")
        await agent.run("old", user="ada", thread="t1")
        await h.writes.drain()
        _idle(monkeypatch)
        monkeypatch.setattr(sandbox_module.SandboxSource, "_reaping", waits)
        again = await agent.run("new", user="ada", thread="t1")
        goes_on.set()
        await asyncio.gather(*passes)
    assert again.status is RunStatus.SUCCESS, again.error
    assert "new.txt" in _names(again.answer)
    [label] = await folders.labelled({TENANT: "default"})
    assert label.labels[RUN] == again.run_id


async def test_a_turn_that_begins_while_its_chats_idle_folder_is_deleted_keeps_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reaper's removal of the old files goes on beside the chat's next turn: the folder the
    turn made meanwhile, its file and its label are not the reaper's."""
    folders = _folders(monkeypatch, tmp_path)
    deleting, goes_on, remove = threading.Event(), threading.Event(), shutil.rmtree

    def slowly(path: Any, **options: Any) -> None:
        deleting.set()
        goes_on.wait(10)
        remove(path, **options)

    async def work(input: str, agent: Runtime) -> Any:
        folder = Path(agent.framework_options["cwd"])
        (folder / f"{input}.txt").write_text(input)
        return str(folder)

    work.cwd = None  # type: ignore[attr-defined]
    async with Harness(config=Settings()) as h:
        agent = h.wrap(work, id="named")
        first = await agent.run("old", user="ada", thread="t1")
        await h.writes.drain()  # the reaper's pass the turn began is over
        _idle(monkeypatch)
        monkeypatch.setattr(shutil, "rmtree", slowly)
        reaping = asyncio.create_task(reap(folders, h.runs, tenant="default"))
        assert await asyncio.to_thread(deleting.wait, 10)
        again = await agent.run("new", user="ada", thread="t1")
        goes_on.set()
        assert [r.id for r in await reaping] == [Path(first.answer).name]
    assert (again.status, again.answer) == (RunStatus.SUCCESS, first.answer), again.error
    assert sorted(name for name in _names(again.answer) if name.endswith(".txt")) == ["new.txt"]
    [label] = await folders.labelled({TENANT: "default"})
    assert label.labels[RUN] == again.run_id


async def test_a_runs_folder_on_this_machine_is_counted_in_a_disk_budget(tmp_path: Path) -> None:
    """D (5b): the runs' folders given a budget say a command that leaves one past it failed,
    as the isolation layer's workspace does (``limit: "disk"``); under it, as it ran."""
    folders = LocalFolders(tmp_path / "runs", limits=Limits(workspace_mib=1))
    box = await folders.create(_left("r1"), SandboxSpec())
    ran = ExecResult(exit_code=0, stdout="", stderr="")
    assert (await within_budget(box, ran)).limit is None
    (box.home / "big.bin").write_bytes(b"x" * (2 * 1024 * 1024))
    result = await within_budget(box, ran)
    assert result.limit == "disk" and "past the 1 MiB the run may keep" in result.stderr
    assert await LocalFolders(tmp_path / "runs").attach(_left("r1")) is not None


async def test_a_conversation_folder_past_its_budget_fails_its_turn_and_the_next_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D (5b): a turn that leaves its conversation's folder past its budget ends with the typed
    ``DISK_BUDGET`` error and the folder is cleared; the next turn starts in an empty one and
    succeeds."""
    folders = LocalFolders(tmp_path / "runs", limits=Limits(workspace_mib=1))
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(folders))

    def held(home: Path, fill: bool) -> list[str]:
        if fill:
            (home / "big.bin").write_bytes(b"x" * (2 * 1024 * 1024))
        return sorted(p.name for p in home.iterdir())

    async def work(input: str, agent: Runtime) -> Any:
        return held(Path(agent.framework_options["cwd"]), input == "fill")

    work.cwd = None  # type: ignore[attr-defined] - a target that names a working folder
    async with Harness(config=Settings()) as h:
        agent = h.wrap(work, id="filler")
        full = await agent.run("fill", user="ada", thread="t1")
        assert full.status is RunStatus.ERROR and full.error is not None
        assert full.error.code == "DISK_BUDGET", full.error
        assert "past the 1 MiB" in full.error.message
        again = await agent.run("look", user="ada", thread="t1")
    assert again.status is RunStatus.SUCCESS, again.error
    assert "big.bin" not in again.answer


async def test_a_turn_in_a_folder_of_its_own_is_not_measured_against_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D (5b): a turn of a CLI that works in a folder the developer gave (its ``cwd``) is not
    measured as its conversation's: with no conversation's folder (none made), and beside one
    an earlier turn of the conversation filled past its budget, which is left as it is."""
    folders = LocalFolders(tmp_path / "runs", limits=Limits(workspace_mib=1))
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(folders))
    given = tmp_path / "mine"
    given.mkdir()
    runtime: Any = SimpleNamespace(
        tenant="acme",
        user="ada",
        conversation="acme/ada/t1",
        run_id="run_own",
        framework_options={"cwd": str(given)},
    )
    await sandbox_module.folder_within_budget(runtime)  # no conversation's folder
    ref = SandboxRef(provider=folders.name, id=sandbox_module._conversation_id(runtime))
    box = await folders.create(ref, SandboxSpec())
    (box.home / "big.bin").write_bytes(b"x" * (2 * 1024 * 1024))
    await sandbox_module.folder_within_budget(runtime)
    assert (box.home / "big.bin").exists()


async def test_a_folder_that_cannot_be_measured_is_said_and_not_cleared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """D (5b): a run's folder whose size ``du`` cannot say is not past its budget: a warning
    names it, and it is kept as it is."""
    folders = LocalFolders(tmp_path / "runs", limits=Limits(workspace_mib=1))
    box = await folders.create(_left("r1"), SandboxSpec())
    failed = ExecResult(exit_code=1, stdout="", stderr="du: cannot read")
    monkeypatch.setattr(box, "exec", lambda *_, **__: asyncio.sleep(0, failed))
    with caplog.at_level(logging.WARNING):
        assert await box.over_budget() is None
    assert any("was not measured: exit 1" in r.getMessage() for r in caplog.records)


# ------------------------------------------- 6c: kept results' files in a CLI's own folder
@pytest.mark.usefixtures("writes_unasked")
async def test_a_kept_results_file_in_a_given_folder_goes_once_its_runs_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C (6c): in a folder the developer gave, the kept result's file the run made there (a
    copy of what the run store keeps) is removed as the run ends; nothing else there is
    touched — the developer's files, another run's kept result."""
    from tests.integration.test_claude import options
    from tests.integration.test_cli_told_paths import stock_list
    from trellis.harness.tools import query

    work = tmp_path / "given"
    (work / KEPT_FOLDER).mkdir(parents=True)
    (work / "notes.txt").write_text("mine")
    (work / KEPT_FOLDER / "another-runs").write_text("theirs")
    made: list[str] = []
    writing = query.on_disk

    def written(path: str, text: str, runtime: Any = None) -> None:
        writing(path, text, runtime)
        made.append(path)

    monkeypatch.setattr(query, "on_disk", written)
    script = [{"tool": "stock_list", "args": {}}, {"text": "done"}]
    async with Harness(config=Settings(host_execution="allow")) as h:
        agent = arm(h.wrap(options(tmp_path, script, cwd=str(work)), id="kept"), [stock_list])
        assert (await agent.run("stock?", user="ada", thread="t1")).status is RunStatus.SUCCESS
    assert made  # the CLI was told the file there
    assert _files_in(work / KEPT_FOLDER) == ["another-runs"]
    assert (work / "notes.txt").read_text() == "mine"


def _files_in(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


# ------------------------------------- E: what happened, from the stores alone after a restart
#: A key-shaped value a tool's result carries (``redaction``: never kept in clear).
KEY = "sk-live-0123456789abcdef0123456789abcdef"


@tool(side_effects="read")
def lookup(q: str) -> str:
    """Look a thing up."""
    return f"found {q}; api_key={KEY}"


def _rewindable(model: Any) -> Any:
    from langchain.agents import create_agent

    from trellis import middleware
    from trellis.harness.middleware import RunCheckpointer

    return create_agent(model, tools=[], middleware=middleware(), checkpointer=RunCheckpointer())


async def _asked_and_failed(runs: Any) -> tuple[str, str, datetime, datetime]:
    """One process: ada's answered turn (a graph kept ``rewindable``) and her failed one, in
    thread t1, and bob's turn; the window around them."""
    from tests.support.chat_model import ScriptedChatModel

    async def broken(input: str, agent: Runtime) -> Any:
        raise ValueError("the ledger is closed")

    started = datetime.now(UTC)
    async with Harness(config=Settings(), runs=runs) as h:
        model = ScriptedChatModel(turns=[("lookup", {"q": "tea"}), "tea is green", "hello bob"])
        graph = arm(h.wrap(_rewindable(model), id="asker", rewindable=True), [lookup])
        answered = await graph.run("what is tea?", user="ada", thread="t1")
        assert answered.status is RunStatus.SUCCESS, answered.error
        failed = await h.wrap(broken, id="ledger").run("close the books", user="ada", thread="t1")
        assert failed.status is RunStatus.ERROR
        await graph.run("hi", user="bob", thread="t1")
    return answered.run_id, failed.run_id, started, datetime.now(UTC)


async def test_after_a_restart_a_users_runs_on_a_date_say_what_was_asked_and_how_each_ended(
    tmp_path: Path,
) -> None:
    """E1, E6, E7: the run store alone (``RUNS_URL``; ``FileRuns`` stands in, read by another
    process after the first is gone, its workspace and sandbox with it): a user's runs in a
    thread over a date range (listed by user and thread, the range read from each record),
    each with its question, its answer or what stopped it (a typed error, its source), its
    status and times — never another tenant's or user's."""
    answered, failed, since, until = await _asked_and_failed(FileRuns(tmp_path / "runs"))
    runs = FileRuns(tmp_path / "runs")  # the service restarted: only the store is left
    with runs.synced():  # (the double reads its file per call it shares: a listing too)
        listed = [s async for s in runs.iterate(user="ada", thread_id="t1", tenant="default")]
        bobs = [s.run_id async for s in runs.iterate(user="bob", tenant="default")]
    records = [await runs.get(s.run_id, tenant="default") for s in listed]
    on_the_day = [r for r in records if r is not None and since <= r.created_at <= until]
    assert {r.run_id for r in on_the_day} == {answered, failed}
    found = {r.run_id: r for r in on_the_day}
    ok, broke = found[answered], found[failed]
    assert (ok.input, ok.output, ok.status) == ("what is tea?", "tea is green", RunStatus.SUCCESS)
    assert ok.created_at <= ok.updated_at and ok.worked_seconds > 0
    assert broke.status is RunStatus.ERROR and broke.error is not None
    assert "the ledger is closed" in broke.error.message and broke.error.source == "function"
    assert await runs.get(answered, tenant="globex") is None  # another tenant's: none
    assert answered not in bobs and failed not in bobs and len(bobs) == 1


async def test_after_a_restart_an_agent_kept_rewindable_says_each_tool_call_in_order(
    tmp_path: Path,
) -> None:
    """E2: an agent wrapped ``rewindable`` keeps its journal past the run's end: each tool
    call in order, its arguments, its outcome and result."""
    answered, _, _, _ = await _asked_and_failed(FileRuns(tmp_path / "runs"))
    runs = FileRuns(tmp_path / "runs")
    journal = await journal_of(runs, await runs.get(answered, tenant="default"))
    calls = [(c.tool, c.args, o.status.value) for c, o in journal.trajectory]
    assert calls == [("lookup", {"q": "tea"}, "ok")]
    [(_, outcome)] = journal.trajectory
    assert str(outcome.output).startswith("found tea")


async def test_a_key_in_a_tool_result_is_not_kept_in_clear_past_the_run(tmp_path: Path) -> None:
    """E9: a rewindable agent's journal kept past its end holds its calls' arguments and
    results as the redactor gives them: a key in a result is not kept in clear."""
    answered, _, _, _ = await _asked_and_failed(FileRuns(tmp_path / "runs"))
    runs = FileRuns(tmp_path / "runs")
    journal = await journal_of(runs, await runs.get(answered, tenant="default"))
    assert KEY not in journal.model_dump_json()


async def test_a_key_in_a_hook_denied_calls_arguments_is_not_kept_in_clear_past_the_run(
    tmp_path: Path,
) -> None:
    """E9 for a call a hook denies: its decision is kept past the run's end, its arguments,
    which may hold a key, are not (the stream's call arguments are redacted as they are)."""
    from tests.support.chat_model import ScriptedChatModel
    from trellis import Deny, Hooks

    class Denies(Hooks):
        async def before_tool(self, call: Any) -> Deny | None:
            return Deny("not today")

    runs = FileRuns(tmp_path / "runs")
    async with Harness(config=Settings(), runs=runs) as h:
        model = ScriptedChatModel(turns=[("lookup", {"q": KEY}), "no"])
        wrapped = h.wrap(_rewindable(model), id="denied", rewindable=True, hooks=[Denies()])
        done = await arm(wrapped, [lookup]).run("look it up", user="ada", thread="t1")
    assert done.status is RunStatus.SUCCESS, done.error
    runs = FileRuns(tmp_path / "runs")
    journal = await journal_of(runs, await runs.get(done.run_id, tenant="default"))
    assert [d.get("decision") for d in journal.decisions if d.get("hook")] == ["REJECT"]
    assert KEY not in journal.model_dump_json()


async def test_an_expired_result_is_a_typed_error_for_a_reader_and_plain_words_for_the_model(
    tmp_path: Path,
) -> None:
    """E3: a large result a conversation kept by reference whose run the store let go of is,
    for a reader that is not the model (``query.kept_result``), ``ResultGone`` naming the tool
    that returned it; the model reads the same as before, in words (``query.GONE``). One kept
    reads back."""
    from trellis.contracts import ArtifactRef
    from trellis.harness.journal import Journal, ResultRef
    from trellis.harness.runs import LocalRuns
    from trellis.harness.tools.query import GONE, ResultGone, kept_result, not_found

    runs = LocalRuns()
    gone = ArtifactRef(artifact_id="a1", type="text/plain")
    refs = {"/r/gone": ResultRef(run_id="run_forgotten", artifact=gone, tool="stock_list")}
    runtime = SimpleNamespace(
        replay=SimpleNamespace(journal=Journal(result_refs=refs, results={"/r/own": "rows"})),
        results_gone={},
        earlier_results={},
        agent=SimpleNamespace(harness=SimpleNamespace(runs=runs)),
        tenant="default",
    )
    assert await kept_result(runtime, "/r/own") == "rows"
    with pytest.raises(ResultGone) as said:
        await kept_result(runtime, "/r/gone")
    assert said.value.code == "RESULT_GONE" and "stock_list" in str(said.value)
    assert not_found("/r/gone", runtime) == GONE.format(path="/r/gone", tool="stock_list")
    with pytest.raises(ResultGone, match="not kept here"):
        await kept_result(runtime, "/r/never")


@pytest.mark.usefixtures("writes_unasked")
async def test_a_kept_result_is_read_by_its_told_path_after_its_folder_was_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E3 after clean-up: the conversation's folder reaped (its ``.results/`` with it), the next
    turn reads the large result by the path its model was told: the run store's reference
    writes the file again, and ``read_file`` reads it."""
    from tests.integration.test_claude import options, started_with
    from tests.integration.test_cli_told_paths import ROWS, stock_list

    folders = _folders(monkeypatch, tmp_path)
    key = content_key("result", ROWS)
    script = [{"tool": "stock_list", "args": {}}, {"text": "saved"}]
    async with Harness(config=Settings(host_execution="allow")) as h:
        agent = arm(h.wrap(options(tmp_path, script), id="reread"), [stock_list])
        assert (await agent.run("stock?", user="ada", thread="t1")).status is RunStatus.SUCCESS
        told = f"{started_with(tmp_path)['cwd']}/{KEPT_FOLDER}/{key}"
        assert _is_dir(told.rsplit("/", 1)[0])
        _idle(monkeypatch)
        assert len(await reap(folders, h.runs, tenant="default")) == 1
        assert not _is_dir(told.rsplit("/", 1)[0])
        again = [{"tool": "read_file", "args": {"file_path": told}}, {"text": "{last}"}]
        agent.target = options(tmp_path, again)
        done = await agent.run("show it", user="ada", thread="t1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "S0021,0" in str(done.answer), done.answer


@pytest.mark.xfail(
    strict=True,
    reason="blocked on agent-runs: a run's metadata is written at its start only (RunStart); "
    "its finish takes status, output, error and checkpoint, no metadata (trellis.runs "
    "client.finish), and no other call changes it. What a run spent is kept in its record of "
    "what it did instead (trail.py; test_what_any_agent_did_is_kept_past_its_end_and_a_restart)"
    ". Options: agent-runs takes metadata at finish; a run-store field (contracts change)",
)
async def test_after_a_restart_a_runs_record_says_what_it_spent(tmp_path: Path) -> None:
    answered, _, _, _ = await _asked_and_failed(FileRuns(tmp_path / "runs"))
    record = await FileRuns(tmp_path / "runs").get(answered, tenant="default")
    assert record is not None and "spent" in record.metadata


@tool(side_effects="irreversible")
def refund(order: str) -> str:
    """Refund an order."""
    return f"refunded {order}; token={KEY}"


async def _kept_of(runs: FileRuns, run_id: str) -> dict[str, Any]:
    record = await runs.get(run_id, tenant="default")
    assert record is not None
    kept = await trail.read(runs.artifacts, record)
    assert kept is not None
    return kept


async def test_what_any_agent_did_is_kept_past_its_end_and_a_restart(tmp_path: Path) -> None:
    """E2, E1, E9: an agent not kept rewindable — its journal goes with its end — keeps what
    it did: each call in order with its arguments and how it ended, each decision (a read let
    run by its risk; the person's approval, and who), what it spent and how it stopped,
    redacted. ``list_runs`` reads it where the store keeps no event log."""
    from tests.support.chat_model import ScriptedChatModel
    from trellis.harness.own_runs import details

    turns = [("lookup", {"q": "tea"}), ("refund", {"order": "7"}), "refunded"]
    async with Harness(config=Settings(), runs=FileRuns(tmp_path / "runs")) as h:
        agent = arm(
            h.wrap(_rewindable(ScriptedChatModel(turns=turns)), id="plain"), [lookup, refund]
        )
        paused = await agent.run("tea, then refund 7", user="ada", thread="t1")
        assert paused.interrupt is not None, paused.error
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
        assert done.status is RunStatus.SUCCESS, done.error
    runs = FileRuns(tmp_path / "runs")
    kept = await _kept_of(runs, done.run_id)
    reader = SimpleNamespace(agent=SimpleNamespace(harness=SimpleNamespace(runs=runs)))
    record = await runs.get(done.run_id, tenant="default")
    assert record is not None  # its approvals are read from the store's interrupts, as ever
    unasked = record.model_copy(update={"last_resolution": None})
    said = await details(reader, unasked)  # type: ignore[arg-type]
    assert said["steps_taken"] == ["lookup: ok", "refund: ok"] and "spent" in said, said
    assert [(s["tool"], s["args"], s["status"]) for s in kept["steps"]] == [
        ("lookup", {"q": "tea"}, "ok"),
        ("refund", {"order": "7"}, "ok"),
    ]
    assert {
        "name": "decision",
        "tool": "lookup",
        "decision": "APPROVE",
        "side_effects": "read",
    } in [{"name": "decision", **d} for d in kept["decisions"]], kept["decisions"]
    [approved] = [d for d in kept["decisions"] if d.get("reviewer")]
    assert (approved["decision"], approved["reviewer"]) == ("APPROVE", "ada"), approved
    assert kept["stopped"] == {"status": "SUCCESS", "error": None}
    assert kept["spent"]["model_calls"] >= 3 and "cost" in kept["spent"], kept["spent"]
    assert KEY not in json.dumps(kept) and "refunded 7" in json.dumps(kept)


async def test_how_a_failed_timed_out_or_cancelled_run_stopped_is_kept(tmp_path: Path) -> None:
    """E6: a run that failed, ran out of time or was cancelled (its caller went away) keeps
    what stopped it."""
    started = asyncio.Event()

    async def work(input: str, agent: Runtime) -> Any:
        if input == "fail":
            raise ValueError("the ledger is closed")
        started.set()
        await asyncio.sleep(5)

    runs = FileRuns(tmp_path / "runs")
    async with Harness(config=Settings(), runs=runs) as h:
        agent = h.wrap(work, id="ender")
        failed = await agent.run("fail", user="u")
        late = await agent.run("wait", user="u", run_timeout=0.2)
        stream, streamed = agent.stream("wait", user="u"), ""
        async for event in stream:
            streamed = event.run_id
            break
        await started.wait()
        await stream.aclose()  # the caller went away: the run ends CANCELLED
        async with asyncio.timeout(10):
            while streamed in agent.running:  # noqa: ASYNC110 - the attempt's task is its own
                await asyncio.sleep(0.01)
    stopped = [(await _kept_of(FileRuns(tmp_path / "runs"), r))["stopped"]
               for r in (failed.run_id, late.run_id, streamed)]  # fmt: skip
    assert stopped[0]["status"] == "ERROR" and "the ledger is closed" in stopped[0]["error"]
    assert stopped[1]["status"] == "TIMEOUT" and stopped[1]["error"]
    assert stopped[2]["status"] == "CANCELLED", stopped[2]


async def test_what_a_run_did_is_bounded_and_a_store_that_refuses_it_never_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The record is bounded (each argument the redactor's cut, each result whole within the
    history budget, a later one dropped and said so, the steps' own facts at most
    ``trail.STEPS_CHARS``, the rest counted); a store that does not take it is a warning, and
    the run ends as it would."""
    from trellis.contracts import ToolCall, ToolOutcome
    from trellis.harness.journal import Journal
    from trellis.harness.redaction import MAX_VALUE_CHARS

    big = "x" * (MAX_VALUE_CHARS * 2)
    journal = Journal(
        trajectory=[(ToolCall(tool="t", args={"a": big}), ToolOutcome(tool="t", output=big))] * 100
    )
    budget = 50_000
    said = json.loads(trail.record_of(journal, {"status": "SUCCESS"}, {}, budget=budget))
    assert len(json.dumps(said)) <= budget + trail.STEPS_CHARS + MAX_VALUE_CHARS
    assert said["steps"] and said["steps_dropped"] == 100 - len(said["steps"])
    kept = [s for s in said["steps"] if "output" in s]
    assert kept and all(s["output"] == big for s in kept)  # whole, not cut
    assert said["results_dropped"] == len(said["steps"]) - len(kept) > 0
    cut = len(f"...[truncated {MAX_VALUE_CHARS} chars]")
    assert all(len(s["args"]["a"]) <= MAX_VALUE_CHARS + cut for s in said["steps"])
    many = json.loads(trail.record_of(journal, {"status": "SUCCESS"}, {}))
    assert (
        len(json.dumps([{k: v for k, v in s.items() if k != "output"} for s in many["steps"]]))
        <= trail.STEPS_CHARS
    )

    runs = FileRuns(tmp_path / "runs")

    async def refused(*args: Any, **more: Any) -> Any:
        raise OSError("the bucket did not answer")

    monkeypatch.setattr(runs.artifacts, "upload", refused)
    async with Harness(config=Settings(), runs=runs) as h:
        with caplog.at_level(logging.WARNING, logger="trellis.harness"):
            done = await h.wrap(_answers, id="plain").run("hi", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert f"run {done.run_id}: what it did was not kept: OSError" in caplog.text


async def _answers(input: str, agent: Runtime) -> Any:
    return "hello"


async def test_a_sandbox_listed_without_its_runs_label_is_passed_over_by_the_reaper(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """A sandbox a provider lists with the tenant's label but no run's (made by hand, by an
    older version) is passed over, said in the log; the reaper goes on to the others."""
    [ended] = await _ended_runs(harness, 1)
    provider = FakeSandboxes()
    stray = SandboxRef(provider="fake", id="stray", labels={TENANT: "default"})
    for ref in (stray, _left(ended)):
        await provider.create(ref, SandboxSpec())
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        deleted = await reap(provider, harness.runs, tenant="default")
    assert [r.id for r in deleted] == [f"trellis-{ended}"] and "stray" in provider.boxes
    assert "stray" in caplog.text


def test_kimi_sessions_idle_past_the_keep_days_are_removed_as_a_run_of_the_user_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E8: a Kimi session a restart left on the worker (no process holds it) goes once nothing
    wrote in it for ``IDLE_DAYS``, as the user's next run starts — the days Claude Code keeps
    a transcript; a fresh one, and what Kimi keeps for every session, stay."""
    import os

    from trellis.harness.adapters.acp import kimi_home

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    home = Path(kimi_home({"KIMI_CODE_HOME": str(tmp_path / "team")}, str(tmp_path), ("t", "u")))
    old, fresh = home / "sessions" / "ws" / "s-old", home / "sessions" / "ws" / "s-new"
    for folder in (old, fresh):
        (folder / "agents" / "main").mkdir(parents=True)
        (folder / "agents" / "main" / "wire.jsonl").write_text("{}\n")
    long_ago = time.time() - (IDLE_DAYS + 1) * 86_400
    for path in (old, *old.rglob("*")):
        os.utime(path, (long_ago, long_ago))
    assert kimi_home({"KIMI_CODE_HOME": str(tmp_path / "team")}, str(tmp_path), ("t", "u")) == str(
        home
    )
    assert not old.exists() and fresh.is_dir() and (home / "config.toml").exists()


def test_a_kimi_session_that_cannot_be_read_is_left_for_the_next_start(tmp_path: Path) -> None:
    """A session a file of which cannot be read as the user's run starts (one gone while it
    was looked at: a link to nothing) is not removed: left for the next start."""
    import os

    from trellis.harness.adapters.acp import stale_sessions_removed

    old = tmp_path / "sessions" / "ws" / "s-old"
    old.mkdir(parents=True)
    (old / "gone").symlink_to(tmp_path / "nowhere")
    long_ago = time.time() - (IDLE_DAYS + 1) * 86_400
    os.utime(old, (long_ago, long_ago))
    stale_sessions_removed(tmp_path)
    assert old.is_dir()
