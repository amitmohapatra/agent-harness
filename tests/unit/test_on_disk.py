"""``tools.on_disk``: the kept results' files of an agent's own shell — where they are, who may
read them, what the agent is told of them, and what it is told when they cannot be written."""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trellis.harness import runtime as runtime_module
from trellis.harness.journal import Journal, content_key
from trellis.harness.tools import on_disk, query, results
from trellis.harness.tools.on_disk import OwnShell

TEXT = "sku,units\n" + "\n".join(f"S{n},{n}" for n in range(results.TABLE_ROWS))
KEPT = f"{results.PREFIX}/{content_key('result', TEXT)}"


def read(path: str) -> str:
    return Path(path).read_text()


def mode(path: str | Path) -> int:
    return stat.S_IMODE(Path(path).stat().st_mode)


@pytest.fixture
def run() -> Iterator[SimpleNamespace]:
    """A run in progress whose agent has no shell of its own yet."""
    journal = Journal()
    run = SimpleNamespace(
        replay=SimpleNamespace(journal=journal),
        toolbox={},
        native={},
        earlier_results={},
        results_gone={},
        own_shell=None,
    )
    token = runtime_module._current.set(run)  # type: ignore[arg-type]
    yield run
    runtime_module._current.reset(token)


def test_a_folder_per_user_and_conversation_under_the_xdg_data_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    ada = on_disk.folder_for("t", "ada", "c1")
    assert (
        ada.parent
        == on_disk.user_folder("t", "ada")
        == tmp_path / "trellis" / "results" / ada.parent.name
    )
    assert (
        ada != on_disk.folder_for("t", "ada", "c2")
        and ada.parent != on_disk.folder_for("t", "bob", "c1").parent
    )
    monkeypatch.delenv("XDG_DATA_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert on_disk.user_folder("t", "ada").is_relative_to(tmp_path / "home" / ".local" / "share")


def test_with_no_home_the_folder_is_the_users_own_in_the_temporary_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)

    def homeless() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", homeless)
    assert f"trellis-{os.getuid()}" in str(on_disk.user_folder("t", "ada"))


def test_a_folder_another_user_made_first_is_refused(
    run: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "u" / "c"
    folder.mkdir(parents=True)
    real = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real + 1)  # as if another user had made it
    shell = on_disk.own_shell(run, "Bash", folder)
    assert shell.problem is not None and "another user's folder" in shell.problem
    assert on_disk.told(KEPT, run) == KEPT and on_disk.reads(run) == []


def test_the_users_folders_no_turn_wrote_to_for_a_week_are_removed(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    old, recent = tmp_path / "u" / "c_old", tmp_path / "u" / "c_recent"
    for folder in (old, recent):
        folder.mkdir(parents=True)
    week = time.time() - on_disk.KEPT_DAYS * 86_400 - 60
    os.utime(old, (week, week))
    on_disk.own_shell(run, "Bash", tmp_path / "u" / "c_now")
    assert not old.exists() and recent.exists()


async def test_each_result_the_run_reads_is_a_file_and_one_it_no_longer_holds_is_removed(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    folder = tmp_path / "u" / "c"
    on_disk.own_shell(run, "Bash", folder)
    (folder / "stale").write_text("a result the conversation no longer holds")
    run.replay.journal.results[KEPT] = TEXT
    run.earlier_results[f"{results.PREFIX}/earlier"] = "an earlier turn's"
    run.replay.journal.results["/elsewhere/x"] = "not a kept result's name"
    await on_disk.materialised(run)
    assert sorted(p.name for p in folder.iterdir()) == ["earlier", KEPT.rsplit("/", 1)[1]]
    file = on_disk.told(KEPT, run)
    assert read(file) == TEXT and mode(file) == 0o600
    os.unlink(file)  # gone between two calls: written again
    await on_disk.materialised(run)
    assert read(file) == TEXT


async def test_a_file_that_cannot_be_written_is_said_so_to_the_call_that_names_it(
    run: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "u" / "c"
    on_disk.own_shell(run, "Bash", folder)
    run.replay.journal.results[KEPT] = TEXT

    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    await on_disk.materialised(run)
    told = on_disk.told(KEPT, run)
    assert list(folder.iterdir()) == []  # no half-written file left
    said = on_disk.refused(run, {"command": f"wc -l {told}"})
    assert said == on_disk.UNWRITTEN.format(tool="Bash", path=told, cause="No space left on device")
    assert on_disk.refused(run, {"command": "ls"}) is None
    monkeypatch.undo()
    await on_disk.materialised(run)  # written once it can be
    assert on_disk.refused(run, {"command": f"wc -l {told}"}) is None


async def test_a_run_whose_agent_has_no_shell_of_its_own_writes_nothing(
    run: SimpleNamespace,
) -> None:
    await on_disk.materialised(run)
    assert on_disk.refused(run, {"command": "ls"}) is None and on_disk.reads(run) == []
    assert on_disk.told(KEPT) == KEPT and on_disk.virtual("/x/y") == "/x/y"
    assert on_disk.tool(run) is None and on_disk.note(KEPT, results.CODE, None) is None


def test_the_path_told_is_read_back_as_the_results_name(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    on_disk.own_shell(run, "Bash", tmp_path / "u" / "c")
    told = on_disk.told(KEPT, run)
    assert told == str(tmp_path / "u" / "c" / KEPT.rsplit("/", 1)[1])
    assert on_disk.virtual(told, run) == KEPT and on_disk.virtual(KEPT, run) == KEPT
    assert on_disk.virtual(f"{tmp_path}/u/c/a/b", run) == f"{tmp_path}/u/c/a/b"
    assert on_disk.virtual(f"{tmp_path}/u/c/..", run) == f"{tmp_path}/u/c/.."
    assert on_disk.told(f"{results.PREFIX}/../x", run) == f"{results.PREFIX}/../x"


def test_the_note_says_what_the_agents_own_shell_opens(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    assert on_disk.note(KEPT, results.CODE, "execute") == results.CODE.format(
        path=KEPT, tool="execute"
    )
    run.own_shell = OwnShell("Bash", None)  # its shell is the run's sandbox: the result's name
    assert on_disk.note(KEPT, results.CODE, None) == results.CODE.format(path=KEPT, tool="Bash")
    assert on_disk.tool(run) == "Bash" and on_disk.told(KEPT, run) == KEPT
    on_disk.own_shell(run, "Bash", tmp_path / "c")
    told = on_disk.told(KEPT, run)
    assert on_disk.note(KEPT, results.CODE, None) == on_disk.ON_THIS_MACHINE.format(
        path=told, tool="Bash"
    )
    run.own_shell.problem = "Permission denied: /x"
    assert on_disk.note(KEPT, results.CODE, None) == on_disk.UNWRITTEN.format(
        tool="Bash", path=tmp_path / "c", cause="Permission denied: /x"
    )
    assert on_disk.tool(run) is None


def test_readers_take_the_path_told_as_the_results_name(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    on_disk.own_shell(run, "Bash", tmp_path / "c")
    whole = results.tabled(TEXT, tool="sales")
    told = whole.split("also saved at ")[1].split(". ")[0]
    assert told == on_disk.told(KEPT, run)
    assert results.read_file(told).startswith("1  sku,units")


async def test_a_query_of_the_path_told_answers_and_names_its_rows_file(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    run.agent = SimpleNamespace(harness=SimpleNamespace(runs=None))
    run.kept_from, run.past_results, run.files_note = {}, (), None
    on_disk.own_shell(run, "Bash", tmp_path / "c")
    run.replay.journal.results[KEPT] = TEXT
    told = on_disk.told(KEPT, run)
    answer = await query.query({"file_path": told, "sql": "SELECT sku FROM result"})
    assert "S4" in answer and "on this machine" in answer and str(tmp_path / "c") in answer


async def test_what_is_not_rows_is_said_with_the_file_its_own_shell_opens(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    run.agent = SimpleNamespace(harness=SimpleNamespace(runs=None))
    run.kept_from, run.past_results, run.files_note = {}, (), None
    on_disk.own_shell(run, "Bash", tmp_path / "c")
    told = on_disk.told(KEPT, run)
    assert f"run code over the file {told} with Bash." in query.not_rows(told, "a PDF")
    page = "<table>" + "".join(f"<tr><td>{n}</td></tr>" for n in range(9)) + "</table>"
    marked = f"{results.PREFIX}/{content_key('result', page)}"
    run.replay.journal.results[marked] = page
    answer = await query.query({"file_path": on_disk.told(marked, run), "sql": "SELECT 1"})
    assert answer.startswith(query.MARKED.format(path=on_disk.told(marked, run)))
