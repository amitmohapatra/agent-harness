"""What a run leaves on disk and in its stores, and what it keeps: its outputs reach the file
store before its working data goes; a store that does not answer fails the run and leaves its
outputs where a later attempt finds them; working data is removed however the run ends, and
the reaper removes what a dead process left, only on proof its owner is gone."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_sandbox import Retrying
from tests.support.arm import arm
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, Runtime, Settings, sandbox
from trellis.contracts import RunEventType, RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness.files import scope
from trellis.harness.sandbox import (
    ExecResult,
    Limits,
    OutputsNotKept,
    SandboxRef,
    SandboxSpec,
    reap,
)
from trellis.harness.sandbox.base import LIMIT_HINTS, RUN, TENANT, hint, within_budget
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


@pytest.mark.xfail(
    strict=True,
    reason="product decision: a run no worker runs again has no retry owner, so its sandbox "
    "is deleted with its outputs when the store did not take them. Options: a bounded retry "
    "of the store's write within the run; hold the workspace until a later delivery (a "
    "redeliver API, the reaper skipping it); accept the loss for runs nobody queued "
    "(documented)",
)
async def test_a_direct_runs_outputs_the_store_did_not_take_are_not_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = Harness(config=Settings(files_url=f"memory://direct-{id(monkeypatch)}"))
    _store_down(harness, monkeypatch)
    provider = FakeSandboxes()
    agent = arm(harness.wrap(_writes_an_output, id="direct"), [sandbox(provider).tools()])
    result = await agent.run("save", user="u")
    await harness.aclose()
    assert result.status is RunStatus.ERROR
    assert [call for call, _ in provider.calls] == ["create"]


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


def _cli(kind: str, tmp_path: Path) -> Any:
    """Claude Code (the fake CLI) or Kimi Code (the fake ACP agent), given no ``cwd``."""
    from tests.integration.test_acp import fake
    from tests.integration.test_claude import options

    if kind == "claude":
        return options(tmp_path, [{"text": "ok"}])
    return fake(tmp_path, [{"text": "ok"}], cwd=None)


def _resolved(path: str) -> Path:
    return Path(path).resolve()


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


async def test_a_conversations_folder_is_reaped_once_its_turn_ended_and_its_next_turn_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversation's folder is reaped by the one rule: its latest run ended (the run
    store says so). Its next turn makes it again at the same path and continues the same
    Claude session (resumed by its id: the session is the journal's and the CLI's config
    folder's, not the working folder's)."""
    from tests.integration.test_claude import options, started_with

    folders = _folders(monkeypatch, tmp_path)
    async with Harness(config=Settings(host_execution="allow")) as h:
        agent = h.wrap(options(tmp_path, [{"text": "ok"}]), id="reaped")
        assert (await agent.run("hi", user="ada", thread="t1")).status is RunStatus.SUCCESS
        first = started_with(tmp_path)
        reaped = await reap(folders, h.runs, tenant="default")
        assert [r.id for r in reaped] == [Path(first["cwd"]).name]
        assert not _is_dir(first["cwd"])
        done = await agent.run("go on", user="ada", thread="t1")
        assert done.status is RunStatus.SUCCESS, done.error
        second = started_with(tmp_path)
    assert second["cwd"] == first["cwd"] and _is_dir(second["cwd"])
    assert second["session"] == first["session"]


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
        assert [r.id for r in await reap(folders, h.runs, tenant="default")] == [Path(first).name]
        again = (await agent.run("x", user="ada", thread="t1")).answer
    assert again == first and _is_dir(again)


@pytest.mark.xfail(
    strict=True,
    reason="product decision: a CLI's own Bash and Write on this machine pass no harness seam "
    "after each command, and the runs' folders (LocalFolders) have no budget "
    "(Limits.workspace_mib is the isolation layer's). Options: measure the conversation's "
    "folder after each built-in call the PostToolUse hook sees (du, as the layer does) and "
    "fail the next call past the budget; give LocalFolders a Limits and check at each turn's "
    "start and end; run the CLIs' folders on a volume of a fixed size (deployment only)",
)
async def test_a_clis_conversation_folder_is_counted_in_a_disk_budget(tmp_path: Path) -> None:
    folders = LocalFolders(tmp_path / "runs", limits=Limits(workspace_mib=1))  # type: ignore[call-arg]
    box = await folders.create(_left("r1"), SandboxSpec())
    (box.home / "big.bin").write_bytes(b"x" * (2 * 1024 * 1024))
    result = await within_budget(box, ExecResult(exit_code=0, stdout="", stderr=""))
    assert result.limit == "disk"


# ------------------------------------------- 6c: kept results' files in a CLI's own folder
@pytest.mark.xfail(
    strict=True,
    reason="product decision: a kept result's file in a folder the developer gave "
    "(<cwd>/.results/<content key>) is named by its content, so several runs, of any "
    "conversation working there, may hold one file, and no record says which runs wrote it: "
    "nothing proves its owners are gone. In the conversation's own folder (no cwd given) it "
    "goes with the folder. Options: each run removes at its end the files it wrote that no "
    "unfinished run of this process holds (a crash's are left); keep them under "
    ".results/<run>/ (changes the told paths: tools.query.kept_path); a label per file "
    "naming its runs, for the reaper",
)
@pytest.mark.usefixtures("writes_unasked")
async def test_a_kept_results_file_in_a_given_folder_goes_once_its_runs_ended(
    tmp_path: Path,
) -> None:
    from tests.integration.test_claude import options
    from tests.integration.test_cli_told_paths import stock_list

    work = tmp_path / "given"
    work.mkdir()
    script = [{"tool": "stock_list", "args": {}}, {"text": "done"}]
    async with Harness(config=Settings(host_execution="allow")) as h:
        agent = arm(h.wrap(options(tmp_path, script, cwd=str(work)), id="kept"), [stock_list])
        assert (await agent.run("stock?", user="ada", thread="t1")).status is RunStatus.SUCCESS
        assert _files_in(work / KEPT_FOLDER)  # the CLI was told the file there
        reaped = await reap(LocalFolders(tmp_path / "runs"), h.runs, tenant="default")
    assert reaped == [] and _files_in(work / KEPT_FOLDER) == []


def _files_in(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
