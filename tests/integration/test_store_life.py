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
from trellis.harness.files import scope
from trellis.harness.sandbox import OutputsNotKept, SandboxRef, SandboxSpec, reap
from trellis.harness.sandbox.base import LIMIT_HINTS, RUN, TENANT, hint
from trellis.harness.sandbox.isolation import limit_of
from trellis.harness.sandbox.local import LABELS, LocalFolders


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
