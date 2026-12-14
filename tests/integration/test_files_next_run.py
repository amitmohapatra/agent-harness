"""A conversation's next run opens the files an earlier run of it kept for the user (a chart, a
workbook, a PDF): the next run works in a new workspace (a sandbox's, or a CLI's folder whose
``outputs/`` was emptied at the earlier run's end), and ``read_file`` reads text only
(``tools.stored``: a PNG or a PDF "is no table") — so the chat's kept files are placed, read-only,
where its commands run (``SandboxSource.with_files``: ``/files/<run>/<name>`` in a sandbox; a
CLI's own tools: ``<cwd>/.files/<run>/<name>``, ``stored.on_disk``), fetched only when a command
or a file tool runs, and gone as the run ends.

Proven per arm with a shell (the adapters' table less the function target, ``react-deep``, the
OpenAI Agents SDK's ``SandboxAgent``) by where commands run (the runs' folders on this machine;
the tenant's shared container, the Engine API in process: ``tests.support.local_engine``) by the
file store (local disk; the GCS stand-in, fsspec's ``memory://``): turn 2 copies turn 1's
files byte for byte, writes a changed copy that is delivered, turn 1's files stay as they were,
nothing of either run stays on this machine, and another user of the same thread gets none. A
container of the run's own on Docker is ``tests/live/test_live_files_next_run.py``'s."""

from __future__ import annotations

import json
import sys
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final

import pytest

import trellis.harness.sandbox as sandbox_module
from tests.integration.test_shared_sandbox import (  # its fixtures
    engine,  # noqa: F401
    helper,  # noqa: F401
    root,  # noqa: F401
)
from tests.integration.test_store_life_arms import ARMS
from tests.support.adapters import options_of
from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.isolation import as_root
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, ReAct, Settings, current, sandbox, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.files import FileStore, scope
from trellis.harness.identity import conversation_key
from trellis.harness.sandbox import SandboxRef, default_files
from trellis.harness.sandbox.isolation import Limits
from trellis.harness.sandbox.local import LABELS, LocalFolders, default_root
from trellis.harness.sandbox.shared import SharedDockerSandbox
from trellis.harness.tools import query, stored

pytestmark = pytest.mark.host_execution

#: A PNG's first bytes (not text: ``read_file`` reads it as no table).
PNG: Final = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
#: A workbook's and a PDF's first bytes, each with bytes no text has.
XLSX: Final = b"PK\x03\x04\x14\x00\x06\x00" + bytes(range(255, -1, -1))
PDF: Final = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n" + bytes(range(0, 256, 3))
MADE: Final = {"chart.png": PNG, "book.xlsx": XLSX, "report.pdf": PDF}
FAKE: Final = str(Path(__file__).resolve().parents[1] / "support" / "fake_acp_agent.py")
#: Turn 2's command on the chart alone: copied as it is, and a changed copy, for the user.
COPIED_CHART: Final = (
    "cp /files/*/chart.png outputs/same.png && cp /files/*/chart.png outputs/chart.png && "
    "printf '!' >> outputs/chart.png"
)
#: Turn 2's command: each of turn 1's files copied as it is, and a changed chart, for the user.
COPIED: Final = (
    "cp /files/*/chart.png outputs/same.png && cp /files/*/book.xlsx outputs/same.xlsx && "
    "cp /files/*/report.pdf outputs/same.pdf && cp /files/*/chart.png outputs/chart.png && "
    "printf '!' >> outputs/chart.png"
)


@tool(side_effects="read")  # asks nobody: the run goes on
async def draw_chart() -> str:
    """Draw the chart and keep it for the user."""
    runtime = current()
    assert runtime is not None
    await runtime.save_file("chart.png", PNG, source="draw_chart")
    return "chart.png kept"


@tool(side_effects="read")
async def make_files() -> str:
    """Make the chart, the workbook and the report, and keep them for the user."""
    runtime = current()
    assert runtime is not None
    for name, data in MADE.items():
        await runtime.save_file(name, data, source="make_files")
    return "kept"


class Kept(FakeSandboxes):
    """Sandboxes whose files stay readable after the run deletes its box."""

    def __init__(self) -> None:
        super().__init__()
        self.gone: dict[str, Any] = {}

    async def delete(self, ref: SandboxRef) -> None:
        self.gone[ref.id] = self.boxes.get(ref.id)
        await super().delete(ref)


async def test_the_next_runs_sandbox_holds_the_chart_the_last_run_kept(
    harness: Harness, tmp_path: Path
) -> None:
    harness.files = FileStore((tmp_path / "files").as_uri())
    provider = Kept()
    model = ScriptedChatModel(
        turns=[("draw_chart", {}), "Drawn.", ("execute", {"command": "ls /files"}), "Seen."]
    )
    target = ReAct("s", model, backend=sandbox(provider), context_window=128_000)
    agent = arm(harness.wrap(target, id="charts"), [draw_chart])
    first = await agent.run("draw the chart", user="u", thread="c")
    assert first.status is RunStatus.SUCCESS, first.error
    second = await agent.run("now change its colours", user="u", thread="c")
    assert second.status is RunStatus.SUCCESS, second.error
    path = f"{stored.PREFIX}/{first.run_id}/chart.png"
    boxes = [b for ref, b in provider.gone.items() if not ref.startswith("trellis-probe-")]
    [box] = boxes  # the second run's: the first ran no command
    assert box.labels["trellis.run_id"] == second.run_id
    assert box.files.get(path) == PNG  # the chart, where the run is told it is


async def test_deep_agents_own_shell_in_the_default_folder_copies_the_chart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ReAct with Deep Agents' files on the harness's default folder, commands on this machine
    allowed: its own ``execute`` (the library's shell, ``backend.py``) finds turn 1's chart at
    the path turn 2 is told, and the changed copy it writes in ``outputs/`` is delivered as a
    new file."""
    model = ScriptedChatModel(
        turns=[("draw_chart", {}), "Drawn.", ("execute", {"command": COPIED_CHART}), "Done."]
    )
    runs = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(runs))  # the harness's own
    settings = Settings(files_url=f"file://{tmp_path / 'files'}", host_execution="allow")
    async with Harness(config=settings) as h:
        target = ReAct("s", model, backend=default_files(), context_window=128_000)
        agent = arm(h.wrap(target, id="deep-charts"), [draw_chart])
        first = await agent.run("draw the chart", user="u", thread="c")
        assert first.status is RunStatus.SUCCESS, first.error
        second = await agent.run("now change its colours", user="u", thread="c")
        assert second.status is RunStatus.SUCCESS, second.error
        now = scope("default", "u", conversation_key("default", "u", "c"), second.run_id)
        assert await h.files.read(now, "same.png") == PNG, model.seen[-1][-1].content
        assert await h.files.read(now, "chart.png") == PNG + b"!"
    assert not list(runs.root.rglob("*.png"))  # outputs and the placed copies go with it


async def test_a_clis_next_run_finds_the_chart_the_last_run_kept_in_its_folder(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi Code (the scripted agent) in a folder of this machine: its own ``Bash`` finds the
    chart turn 1 kept at the path turn 2 is told (``<cwd>/.files/<run>/chart.png``), and as the
    run ends that copy is gone — the developer's folder holds no chart (the kept file is the
    store's)."""
    harness.files = FileStore((tmp_path / "files").as_uri())
    work = tmp_path / "work"
    work.mkdir()
    seen = tmp_path / "seen.png"
    copy = {"command": f"cp {work}/.files/*/chart.png {seen}"}  # the folder it was told
    drew = [{"calls": [{"tool": "draw_chart", "args": {}}]}, {"text": "Drawn."}]
    opened = [{"builtin": "Bash", "args": copy, "ask": True, "run": True}, {"text": "Seen."}]
    first = await _kimi(harness, tmp_path, work, drew, "1").run(
        "draw the chart", user="u", thread="c"
    )
    assert first.status is RunStatus.SUCCESS, first.error
    # the chat's next turn (a scripted agent of its own: its script is that turn's)
    second = await _kimi(harness, tmp_path, work, opened, "2").run(
        "now change its colours", user="u", thread="c"
    )
    assert second.status is RunStatus.SUCCESS, second.error
    assert seen.read_bytes() == PNG  # its own Bash copied it from where it was told
    told = _told(tmp_path / "record-2.json")
    assert f"{stored.PREFIX}/{first.run_id}/chart.png" in told
    assert f"{work}/{query.FILES_FOLDER}/<run>/<name>" in told  # the folder its tools open
    assert stored.READ_ONE not in told  # its own tools open the copy: no read_file for it
    assert list(work.rglob("chart.png")) == []  # the copy went with the run: the store's alone


def _kimi(harness: Harness, tmp: Path, work: Path, script: list[Any], turn: str) -> Any:
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(script),
        "FAKE_ACP_RECORD": str(tmp / f"record-{turn}.json"),
        "KIMI_CODE_HOME": str(tmp / "home"),
    }
    target = ACPAgent(command=(sys.executable, FAKE), env=env, cwd=str(work), profile=KIMI)
    return arm(harness.wrap(target, id=f"kimi-charts-{turn}"), [draw_chart])


def _told(record: Path) -> str:
    """What the scripted agent was asked with (its prompts), as one text."""
    return record.read_text() if record.is_file() else ""


# ------------------------------------------------------------------ every arm, every mode
#: The arms with a shell: the adapters' table less the function target (it is told no files).
SHELLED: Final = sorted(set(ARMS) - {"function"})


@pytest.fixture(params=["folder", "shared"])
async def where(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[tuple[Any, Path, tuple[str, ...]]]:
    """Where commands run, the folder of this machine its workspaces are in, and the prefix
    that reads it: the runs' folders here (the test's own), or the tenant's shared container
    (the Engine API in process: real processes and uids, its workspaces under a root of the
    test's own, root's alone: read as root, ``sudo -n`` where the test is not)."""
    if request.param == "folder":
        yield LocalFolders(tmp_path / "runs"), tmp_path / "runs", ()
        return
    request.getfixturevalue("engine")
    top = request.getfixturevalue("root")
    yield SharedDockerSandbox(root=top), Path(top), request.getfixturevalue("helper")


def _left_here(tmp: Path, *runs_of: str) -> list[str]:
    """What of the runs stays on this machine under the test's folder: a run's folder, its
    label, a kept result's or a kept file's copy; and anywhere in the runs' folders of this
    machine (a CLI's conversation folder: ``sandbox.default_root``), a copy of ``runs_of``'s
    kept files."""
    runs = tmp / "runs"
    folders = [p.name for p in runs.iterdir() if p.name != LABELS] if runs.is_dir() else []
    labels = [p.name for p in (runs / LABELS).rglob("*.json")] if runs.is_dir() else []
    copies = [
        str(p)
        for p in [*tmp.rglob(".results/*"), *tmp.rglob(f"{query.FILES_FOLDER}/**/*")]
        if p.is_file()
    ]
    placed = [str(p) for r in runs_of for p in default_root().glob(f"*/{query.FILES_FOLDER}/{r}/*")]
    return sorted([*folders, *labels, *copies, *placed])


async def _turn(
    h: Harness, name: str, tmp: Path, provider: Any, plan: list[Any], *, user: str, turn: str
) -> Any:
    boxes = sandbox(provider)
    target, tools = await ARMS[name](h, [make_files, boxes.tools()], tmp, plan)
    agent = arm(
        h.wrap(target, id=f"files-{name}-{turn}", framework_options=options_of(target)), tools
    )
    return await agent.run(f"turn {turn}", user=user, thread="t1")


@pytest.mark.parametrize("store", ["file", "memory"])
@pytest.mark.parametrize("name", SHELLED)
async def test_a_later_turn_opens_copies_and_changes_an_earlier_turns_files(
    tmp_path: Path, where: tuple[Any, Path, tuple[str, ...]], name: str, store: str
) -> None:
    """Turn 2 (a new workspace) copies turn 1's chart, workbook and PDF byte for byte from
    where it is told they are, and delivers a changed chart under the same name: a new file of
    its own run; turn 1's files are as they were; nothing of either run stays here; and another
    user of the same thread finds none of them."""
    provider, workspaces, reader = where
    url = f"file://{tmp_path / 'files'}" if store == "file" else f"memory://next-{uuid.uuid4().hex}"
    async with Harness(config=Settings(files_url=url, host_execution="allow")) as h:
        first = await _turn(h, name, tmp_path, provider, [("make_files", {})], user="ada", turn="1")
        assert first.status is RunStatus.SUCCESS, first.error
        plan = [("sandbox_exec", {"command": COPIED})]
        second = await _turn(h, name, tmp_path, provider, plan, user="ada", turn="2")
        assert second.status is RunStatus.SUCCESS, second.error
        chat = conversation_key("default", "ada", "t1")
        then, now = (
            scope("default", "ada", chat, first.run_id),
            scope("default", "ada", chat, second.run_id),
        )
        for kept, data in MADE.items():
            assert await h.files.read(then, kept) == data, kept  # turn 1's: as it was
        same = {n: await h.files.read(now, f"same{Path(n).suffix}") for n in MADE}
        assert same == MADE  # byte for byte
        assert await h.files.read(now, "chart.png") == PNG + b"!"  # the changed copy: new
        assert _left_here(tmp_path, first.run_id) == []
        found = as_root(reader, "find", str(workspaces), "-name", query.FILES_FOLDER)
        assert (found.returncode, found.stdout) == (0, ""), found  # the workspaces went
        other = await _turn(h, name, tmp_path, provider, plan, user="bob", turn="3")
        assert other.status is RunStatus.SUCCESS, other.error
        theirs = scope("default", "bob", conversation_key("default", "bob", "t1"), other.run_id)
        assert await h.files.files(theirs) == []  # nothing of ada's to copy
    assert _left_here(tmp_path, first.run_id) == []


# ------------------------------------------------------------------ bounds and failures
async def test_a_run_that_runs_no_command_fetches_no_kept_file(tmp_path: Path) -> None:
    """The files are fetched only when a command or a file read runs: a turn that only answers
    reads none of them from the store (it is told of them all the same)."""
    provider = LocalFolders(tmp_path / "runs")
    async with Harness(config=Settings(files_url=f"file://{tmp_path / 'files'}")) as h:
        first = await _turn(
            h, "react", tmp_path, provider, [("make_files", {})], user="ada", turn="1"
        )
        assert first.status is RunStatus.SUCCESS, first.error
        read, fetched = h.files.read, []

        async def counted(folder: str, name: str) -> bytes | None:
            fetched.append(name)
            return await read(folder, name)

        h.files.read = counted  # type: ignore[method-assign]
        second = await _turn(h, "react", tmp_path, provider, [], user="ada", turn="2")
        assert second.status is RunStatus.SUCCESS, second.error
    assert fetched == []
    assert _left_here(tmp_path, first.run_id) == []


async def test_a_file_too_large_or_one_the_store_does_not_give_is_left_out_and_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A file past the size placed (``stored.MAX_BYTES``) is not there, and the note says so
    (``read_file`` reads it); one the store fails to give is left, said in the log by its name;
    the run goes on."""
    provider = LocalFolders(tmp_path / "runs")
    notes: list[str | None] = []
    told = stored.told

    def noted(runtime: Any, said: str | None) -> None:
        notes.append(said)
        told(runtime, said)

    monkeypatch.setattr(stored, "told", noted)
    async with Harness(config=Settings(files_url=f"file://{tmp_path / 'files'}")) as h:
        first = await _turn(
            h, "react", tmp_path, provider, [("make_files", {})], user="ada", turn="1"
        )
        assert first.status is RunStatus.SUCCESS, first.error
        monkeypatch.setattr(stored, "MAX_BYTES", len(PDF))  # the chart and the workbook: too large
        read = h.files.read

        async def failing(folder: str, name: str) -> bytes | None:
            if name == "report.pdf":
                raise OSError("the bucket did not answer")
            return await read(folder, name)

        h.files.read = failing  # type: ignore[method-assign]
        command = "ls /files/*/ > outputs/listed.txt"
        plan = [("sandbox_exec", {"command": command})]
        second = await _turn(h, "react", tmp_path, provider, plan, user="ada", turn="2")
        assert second.status is RunStatus.SUCCESS, second.error
        chat = conversation_key("default", "ada", "t1")
        h.files.read = read  # type: ignore[method-assign]
        listed = await h.files.read(scope("default", "ada", chat, second.run_id), "listed.txt")
    assert listed == b""  # none there: two too large, the third not given
    assert any("the kept file report.pdf was not placed" in r.message for r in caplog.records)
    note = str(notes[-1])
    assert note.count(stored.NOT_PLACED) == 2, note
    assert f"{stored.PREFIX}/{first.run_id}/chart.png (" in note
    assert stored.PLACED.format(where=stored.PREFIX) in note
    assert _left_here(tmp_path, first.run_id) == []


def test_the_files_placed_take_at_most_a_share_of_the_default_disk_budget() -> None:
    """``query.PLACED_BYTES`` is :data:`query.PLACED_SHARE`'s part of the default budget."""
    assert Limits().workspace_mib * 1024 * 1024 // query.PLACED_SHARE == query.PLACED_BYTES


async def test_a_run_whose_commands_get_no_copy_is_not_told_where_they_find_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copies of a chat's kept files are placed where the harness runs the run's commands
    (its sandbox, a CLI's folder): a run with no shell there — code off; an OpenAI
    ``SandboxAgent``, whose commands run in the SDK's own sandbox — is told of the files and
    how to read them, never that its commands find them at a path nothing places them at."""
    from tests.support.models import ScriptedChat

    notes: list[str | None] = []
    told = stored.told

    def noted(runtime: Any, said: str | None) -> None:
        notes.append(said)
        told(runtime, said)

    monkeypatch.setattr(stored, "told", noted)
    model = ScriptedChat([("make_files", {}), "done", "done"])
    async with Harness(config=Settings(files_url=f"file://{tmp_path / 'files'}")) as h:
        target = ReAct(system_prompt="s", model=model)
        agent = arm(h.wrap(target, id="no-shell", without={"code"}), [make_files])
        for turn in ("make", "read"):
            done = await agent.run(turn, user="ada", thread="t1")
            assert done.status is RunStatus.SUCCESS, done.error
    note = str(notes[-1])
    assert "chart.png" in note and stored.READ_ONE in note, note
    assert stored.PLACED.split("{", 1)[0] not in note, note
