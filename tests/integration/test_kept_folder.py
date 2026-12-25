"""Where a CLI that opens files itself (``Adapter.opens_files``) finds its run's kept results: a
folder of its conversation's own under the one it works in (``tools.query.kept_folder``), which
two users of one working folder do not share, for its owner's eyes alone, each file there whole
or not there. An earlier turn's path — an older release's too, straight under ``.results/`` —
is still answered by the harness's readers. Scripted CLIs only; no model, no real CLI."""

from __future__ import annotations

import logging
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest

from tests.integration.test_cli_told_paths import (
    INSIDE,
    LONG,
    ROWS,
    claude,
    dump,
    kimi,
    stock_list,
)
from tests.support.arm import arm
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness.journal import Journal, content_key
from trellis.harness.tools import query
from trellis.harness.tools.query import FILES_FOLDER, KEPT_FOLDER

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

KEY: Final = content_key("result", LONG)
TARGETS: Final = {"claude": claude, "kimi": kimi}
STEPS: Final[list[dict[str, Any]]] = [{"tool": "dump", "args": {}}, {"text": "{last}"}]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def copies(monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Each run's kept result as it was told, by the run's user: its modes checked there while
    the run works, for its owner alone."""
    found: dict[str, Path] = {}
    writing = query.on_disk

    def written(path: str, text: str, runtime: Any = None) -> None:
        writing(path, text, runtime)
        told = Path(query.told_path(path, runtime))
        assert told.read_text() == text
        assert _mode(told) == 0o600
        assert _mode(told.parent) == _mode(told.parent.parent) == 0o700
        assert [p.name for p in told.parent.iterdir()] == [told.name]  # no part left
        found[runtime.user] = told

    monkeypatch.setattr(query, "on_disk", written)
    return found


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_two_users_of_one_folder_each_have_their_own_copy(
    harness: Harness, tmp_path: Path, copies: dict[str, Path], cli: str
) -> None:
    """The same result kept for two users who share a working folder: two files, each owner-only,
    under that folder's ``.results/``, both gone, with their folders, as the runs end."""
    agent = arm(harness.wrap(TARGETS[cli](tmp_path, STEPS), id="shared"), [dump])
    for user in ("ada", "bob"):
        result = await agent.run("dump", user=user, thread="t1")
        assert result.status is RunStatus.SUCCESS, result.error
        assert str(copies[user]) in str(result.answer)
    kept = tmp_path / "work" / KEPT_FOLDER
    assert copies["ada"] != copies["bob"]
    assert all(c.is_relative_to(kept) and c.name == KEY for c in copies.values())
    assert list(kept.iterdir()) == []


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_conversations_turns_have_one_folder(
    harness: Harness, tmp_path: Path, copies: dict[str, Path], cli: str
) -> None:
    """Its next turn finds the result at the path its first was told, and another conversation
    of the same user's does not."""
    agent = arm(harness.wrap(TARGETS[cli](tmp_path, STEPS), id="turns"), [dump])
    told = []
    for thread in ("t1", "t1", "t2"):
        assert (await agent.run("dump", user="ada", thread=thread)).status is RunStatus.SUCCESS
        told.append(copies["ada"])
    assert told[0] == told[1] != told[2]


def _runtime(work: Path, **who: str) -> Any:
    ids = {"tenant": "acme", "user": "ada", "agent_id": "a", "conversation": "c1", **who}
    replay = SimpleNamespace(journal=Journal())
    runtime = SimpleNamespace(replay=replay, **ids)
    runtime.results_folder = query.kept_folder(work, runtime)
    return runtime


@pytest.mark.parametrize("other", ["tenant", "user", "agent_id", "conversation"])
def test_one_runs_end_leaves_anothers_file(tmp_path: Path, other: str) -> None:
    """Whoever else keeps the same content in the folder — another tenant's, user's, agent's or
    conversation's run — keeps its file when this one ends."""
    path = f"{query.KEPT_PREFIX}{KEY}"
    mine, theirs = _runtime(tmp_path), _runtime(tmp_path, **{other: "another"})
    for runtime in (mine, theirs):
        query.on_disk(path, LONG, runtime)
    told = Path(query.told_path(path, theirs))
    gone = Path(query.told_path(path, mine))
    query.let_go(mine.replay.journal, "mine")
    assert told.read_text() == LONG and not gone.parent.parent.exists()
    assert query.kept_path(str(told)) == path  # as its readers take it
    query.let_go(theirs.replay.journal, "theirs")
    assert list((tmp_path / KEPT_FOLDER).iterdir()) == []


def test_a_copy_not_written_whole_is_not_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A write that stops part-way (a full disk) leaves no file at the told path and no part of
    one: the result is told by its own name, and the log says why."""

    def full(*_: Any) -> None:
        raise OSError("no space left on device")

    runtime = _runtime(tmp_path)
    monkeypatch.setattr(query.os, "replace", full)
    path = f"{query.KEPT_PREFIX}{KEY}"
    with caplog.at_level(logging.WARNING):
        query.on_disk(path, LONG, runtime)
    assert query.told_path(path, runtime) == path
    assert list(Path(runtime.results_folder).iterdir()) == []
    assert "no space left" in caplog.text and runtime.replay.journal.results_made == []


async def test_a_placed_file_is_its_owners_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat's kept file placed in the CLI's folder (``.files/<run>/<name>``) is owner-only."""
    runtime = _runtime(tmp_path)
    runtime.agent = SimpleNamespace(
        adapter=SimpleNamespace(workdir=lambda target, options: tmp_path), target=None
    )
    runtime.framework_options = {}

    async def bytes_of(*_: Any) -> bytes:
        return b"sku\n"

    monkeypatch.setattr(query, "placed_files", lambda run: [("/files/r1/a.csv", "f", "a.csv")])
    monkeypatch.setattr(query, "fetched", bytes_of)
    await query.files_on_disk(runtime)
    file = tmp_path / FILES_FOLDER / "r1" / "a.csv"
    assert file.read_bytes() == b"sku\n"
    assert (_mode(file), _mode(file.parent)) == (0o600, 0o700)


@pytest.mark.parametrize("cli", ["claude", "kimi"])
@pytest.mark.parametrize("reader", ["read_file", "query_result"])
async def test_an_older_sessions_path_is_answered_by_the_harness_readers(
    harness: Harness, tmp_path: Path, cli: str, reader: str
) -> None:
    """A session from before a conversation had its own folder names ``<cwd>/.results/<id>``:
    no file is written there again, and ``read_file`` and ``query_result`` answer that path from
    what the conversation keeps."""
    old = tmp_path / "work" / KEPT_FOLDER / content_key("result", ROWS)
    args: dict[str, Any] = {"file_path": str(old)}
    if reader == "query_result":
        args["sql"] = "SELECT * FROM result WHERE sku = 'S0021'"
    first: list[dict[str, Any]] = [{"tool": "stock_list", "args": {}}, {"text": "ok"}]
    if cli == "kimi":  # the fake agent's turn ends at a stop
        first.append({"stop": "end_turn"})
    steps = [*first, {"tool": reader, "args": args}, {"text": "{last}"}]
    agent = arm(harness.wrap(TARGETS[cli](tmp_path, steps), id="older"), [stock_list])
    assert (await agent.run("look", user="ada", thread="t1")).status is RunStatus.SUCCESS
    result = await agent.run("again", user="ada", thread="t1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert INSIDE["note"] in str(result.answer), result.answer
    assert not old.exists()
