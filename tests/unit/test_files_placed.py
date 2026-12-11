"""The edges of placing a chat's kept files where a run's commands run
(``tools.query.files_on_disk``, ``SandboxSource.with_files``) and of letting them go
(``tools.query.let_go``): each one said in the log, none raised into the run."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.sandbox import FakeSandboxes
from trellis import sandbox
from trellis.harness import trail
from trellis.harness.journal import Journal
from trellis.harness.sandbox import Limits, SandboxRef, SandboxSpec
from trellis.harness.tools import query


class Store:
    """A file store that gives what it holds; ``None`` for a file it lost; raises for ``bad``."""

    def __init__(self, held: dict[str, bytes], bad: str = "") -> None:
        self.held, self.bad = held, bad

    async def read(self, folder: str, name: str) -> bytes | None:
        if name == self.bad:
            raise OSError("the bucket did not answer")
        return self.held.get(name)


def _runtime(store: Store, workdir: Path | None) -> Any:
    adapter = SimpleNamespace(workdir=lambda target, options: workdir)
    return Run(
        run_id="run_b",
        agent=SimpleNamespace(harness=SimpleNamespace(files=store), adapter=adapter, target=None),
        framework_options={},
        replay=SimpleNamespace(journal=Journal()),
    )


class Run:
    """A run, as far as placing its files reads one (a runtime: weakly referenced, by itself)."""

    def __init__(self, **given: Any) -> None:
        self.__dict__.update(given)


FILES = [
    ("/files/run_a/a.png", "t/u/c/run_a", "a.png"),
    ("/files/run_a/gone.csv", "t/u/c/run_a", "gone.csv"),
    ("/files/run_a/bad.pdf", "t/u/c/run_a", "bad.pdf"),
]


async def test_a_clis_copies_are_the_ones_the_store_gives_and_go_with_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    runtime = _runtime(Store({"a.png": b"png"}, bad="bad.pdf"), tmp_path)
    query.to_place(runtime, FILES)
    await query.files_on_disk(runtime)
    await query.files_on_disk(runtime)  # each once
    placed = tmp_path / query.FILES_FOLDER / "run_a"
    assert sorted(p.name for p in placed.iterdir()) == ["a.png"]
    assert runtime.replay.journal.results_made == [str(placed / "a.png")]
    said = " ".join(r.message for r in caplog.records)
    assert "gone.csv is gone" in said and "bad.pdf was not placed" in said
    query.let_go(runtime.replay.journal, runtime.run_id)
    assert not (tmp_path / query.FILES_FOLDER).exists()  # .files emptied goes with them
    assert runtime.replay.journal.results_made == []


async def test_a_copy_that_cannot_be_written_is_said_and_the_run_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / query.FILES_FOLDER).write_text("a file where the folder goes")
    runtime = _runtime(Store({"a.png": b"png"}), tmp_path)
    query.to_place(runtime, FILES[:1])
    await query.files_on_disk(runtime)
    assert runtime.replay.journal.results_made == []
    assert any("could not be written" in r.message for r in caplog.records)


async def test_an_agent_with_no_folder_here_gets_no_copy_and_none_is_let_go(
    tmp_path: Path,
) -> None:
    runtime = _runtime(Store({"a.png": b"png"}), None)
    query.to_place(runtime, FILES[:1])
    await query.files_on_disk(runtime)
    assert runtime.replay.journal.results_made == []
    query.let_go(None, "run_b")  # a run with no journal: nothing to do


async def test_a_sandbox_takes_the_files_within_its_own_budgets_share(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    store = Store({"a.png": b"x" * 300_000, "b.png": b"y" * 10})
    runtime = _runtime(store, None)
    files = [("/files/run_a/a.png", "f", "a.png"), ("/files/run_a/b.png", "f", "b.png")]
    query.to_place(runtime, files)
    provider = FakeSandboxes()
    box: Any = await provider.create(SandboxRef(provider=provider.name, id="sb"), SandboxSpec())
    box.limits = Limits(workspace_mib=1)  # a quarter: 262,144 bytes
    await sandbox(provider).with_files(runtime, box)
    held = provider.boxes["sb"].files
    assert "/files/run_a/a.png" not in held and held["/files/run_a/b.png"] == b"y" * 10
    assert any("past the disk's share" in r.message for r in caplog.records)


async def test_a_record_that_cannot_be_read_is_none_said_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Gone:
        async def download(self, *args: Any, **kwargs: Any) -> bytes:
            raise OSError("gone")

    record = SimpleNamespace(final=True, checkpoint={"x": 1}, tenant_id="t", run_id="run_c")
    assert await trail.read(Gone(), record) is None  # type: ignore[arg-type]
    assert any("was not read" in r.message for r in caplog.records)
