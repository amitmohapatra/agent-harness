"""A CLI that opens the run's kept results and its chat's kept files with its own file tools, in
the folder it works in on this machine (Claude Code, Kimi Code with no sandbox:
``Adapter.workdir``), is told to open them there, never to call the harness's ``read_file`` for
them (rule B, ``native-features.md`` D1): a large result's stub, a kept table's note and the
files note name the file in the CLI's folder and no ``read_file``. ``read_file`` stays offered,
described for what those tools cannot open (an earlier run, other chats' files, a result or a
file not placed there, a workbook as rows), and still answers a kept path all the same. A
sandboxed Kimi (no folder of this machine) and every other framework are told as before.
Scripted CLIs only; no model, no real CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest

from tests.integration.test_cli_told_paths import (
    LONG,
    ROWS,
    TOLD,
    claude,
    dump,
    kimi,
    stock_list,
)
from tests.support.arm import arm
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, Settings, current, tool
from trellis.contracts import RunStatus
from trellis.harness import runtime as runtime_module
from trellis.harness.journal import content_key
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox import sandbox
from trellis.harness.tools import query, results, stored
from trellis.harness.tools.query import FILES_FOLDER, KEPT_FOLDER

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

#: The file a chat's first turn keeps for its user.
CSV: Final = "sku,stock\nS1,3\nS2,5\n"


@tool(side_effects="read")
async def keep_stock() -> str:
    """Keep the stock list as a file for the user."""
    runtime = current()
    assert runtime is not None
    await runtime.save_file("stock.csv", CSV.encode(), source="keep_stock")
    return "kept"


def _target(cli: str, tmp_path: Path, steps: list[dict[str, Any]]) -> Any:
    if cli == "claude":
        return claude(tmp_path, steps)
    boxed = {"sandbox": sandbox(FakeSandboxes())} if cli == "kimi-boxed" else {}
    return kimi(tmp_path, steps, **boxed)


def _own_read(cli: str, path: str) -> dict[str, Any]:
    """The CLI's own ``Read`` of ``path`` (Kimi's names it ``path`` and asks nobody)."""
    if cli == "claude":
        return {"builtin": "Read", "args": {"file_path": path}, "ask": True, "run": True}
    return {"builtin": "Read", "args": {"path": path}, "ask": "config", "run": True}


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_clis_stub_names_its_own_file_and_no_read_file(
    harness: Harness, tmp_path: Path, cli: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    offered: list[tuple[results.Reader, ...]] = []
    readers = results.readers
    monkeypatch.setattr(results, "readers", lambda: offered.append(readers()) or offered[-1])
    steps = [{"tool": "dump", "args": {}}, {"text": "{last}"}]
    result = await arm(harness.wrap(_target(cli, tmp_path, steps), id="ownread"), [dump]).run(
        "dump", user="u1"
    )
    assert result.status is RunStatus.SUCCESS, result.error
    told = tmp_path / "work" / KEPT_FOLDER / content_key("result", LONG)
    assert str(told) in result.answer, result.answer[:800]
    assert "read_file" not in result.answer, result.answer[:800]
    assert results.OWN_STUB.split("{tool_call_id}")[0] in result.answer
    assert "Open that file with your own file tools" in result.answer
    assert offered and all(o[0] == results.OWN_READER for o in offered)  # read_file: the rest


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_clis_kept_table_note_names_its_own_file_and_no_read_file(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    steps = [{"tool": "stock_list", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(_target(cli, tmp_path, steps), id="owntable"), [stock_list])
    result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = tmp_path / "work" / KEPT_FOLDER / content_key("result", ROWS)
    assert str(told) in result.answer, result.answer[-800:]
    assert "read_file" not in result.answer, result.answer[-800:]
    private = results.PRIVATE.replace("read_file", query.OWN_TOOLS)  # its shell saves files
    assert private in result.answer, result.answer[-800:]


async def test_a_sandboxed_kimi_opens_its_results_itself_and_keeps_read_file_as_before(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sandboxed Kimi works in no folder of this machine (``workdir`` is ``None``): its
    ``read_file`` is described as before. Its kept result is a file at the path it is told in
    its sandbox, which its own ``Read`` opens (``test_cli_told_paths``): the stub names its own
    tools for it, as for any file in its own folder."""
    read = {"tool": "read_file", "args": {"file_path": "{told}", "offset": 1, "limit": 1}}
    steps = [{"tool": "dump", "args": {}}, {**read, "told": TOLD["stub"]}, {"text": "{last}"}]
    offered: list[tuple[results.Reader, ...]] = []
    readers = results.readers

    def spied() -> tuple[results.Reader, ...]:
        offered.append(readers())
        return offered[-1]

    monkeypatch.setattr(results, "readers", spied)
    agent = arm(harness.wrap(_target("kimi-boxed", tmp_path, steps), id="boxedstub"), [dump])
    result = await agent.run("dump", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer.startswith("2  row 2\n"), result.answer[:300]
    assert offered and all(o[0][1] == results.READ_FILE_DESCRIPTION for o in offered)


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_result_that_cannot_be_a_file_is_still_read_with_read_file(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    """Where the CLI's folder cannot hold the file, the stub names the result's own name and
    ``read_file``, which reads it: nothing is told to a reader that cannot open it."""
    blocker = tmp_path / "work" / KEPT_FOLDER
    blocker.parent.mkdir(parents=True)
    blocker.write_text("")
    steps = [{"tool": "dump", "args": {}}, {"text": "{last}"}]
    result = await arm(harness.wrap(_target(cli, tmp_path, steps), id="noroom"), [dump]).run(
        "dump", user="u1"
    )
    assert result.status is RunStatus.SUCCESS, result.error
    assert f"at this path: /large_tool_results/{content_key('result', LONG)}" in result.answer
    assert results.STUB_READ in result.answer, result.answer[:800]


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_read_file_still_answers_a_kept_path_that_is_on_disk(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    read = {"tool": "read_file", "args": {"file_path": "{told}", "offset": 1, "limit": 1}}
    steps = [{"tool": "dump", "args": {}}, {**read, "told": TOLD["stub"]}, {"text": "{last}"}]
    result = await arm(harness.wrap(_target(cli, tmp_path, steps), id="stillreads"), [dump]).run(
        "dump", user="u1"
    )
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer.startswith("2  row 2\n"), result.answer[:300]


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_clis_files_note_names_its_folder_and_its_own_read_opens_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli: str
) -> None:
    """The chat's next turn is told of the file its first kept with no ``read_file`` for it
    (``query_result`` still, and the listing of every chat's), where its own tools find the
    copy; its own ``Read`` there returns the file."""
    notes: list[str | None] = []
    told = stored.told

    def noted(runtime: Any, said: str | None) -> None:
        notes.append(said)
        told(runtime, said)

    monkeypatch.setattr(stored, "told", noted)
    settings = Settings(files_url=f"file://{tmp_path / 'files'}", host_execution="allow")
    runs = LocalRuns()
    keep = [{"tool": "keep_stock", "args": {}}, {"text": "kept"}]
    async with Harness(config=settings, runs=runs) as h:
        agent = arm(h.wrap(_target(cli, tmp_path / "1", keep), id="files"), [keep_stock])
        first = await agent.run("keep it", user="ada", thread="t1")
    assert first.status is RunStatus.SUCCESS, first.error
    work = tmp_path / "2" / "work"
    copy = work / FILES_FOLDER / first.run_id / "stock.csv"
    steps = [_own_read(cli, str(copy)), {"text": "{last}"}]
    async with Harness(config=settings, runs=runs) as h:
        agent = arm(h.wrap(_target(cli, tmp_path / "2", steps), id="files"), [keep_stock])
        second = await agent.run("what is in it?", user="ada", thread="t1")
    await runs.aclose()
    assert second.status is RunStatus.SUCCESS, second.error
    assert "S2,5" in second.answer, second.answer[-500:]
    note = str(notes[-1])
    assert f"{stored.PREFIX}/{first.run_id}/stock.csv (" in note, note
    assert stored.PLACED.format(where=f"{work}/{FILES_FOLDER}") in note, note
    assert stored.READ_ONE not in note and stored.QUERY_ONE in note, note
    assert stored.LISTS in note, note  # every chat's files: read_file's alone


# --------------------------------------------------------------- read_file's description
def _run(folder: Path | None) -> SimpleNamespace:
    adapter = SimpleNamespace(workdir=lambda target, options: folder)
    agent = SimpleNamespace(adapter=adapter, target=None)
    return SimpleNamespace(agent=agent, framework_options={}, toolbox={}, native={})


@pytest.mark.parametrize("saving", [True, False])
@pytest.mark.parametrize("folder", [Path("/work"), None])
def test_read_file_is_described_for_what_the_frameworks_own_tools_cannot_open(
    monkeypatch: pytest.MonkeyPatch, folder: Path | None, saving: bool
) -> None:
    """A run whose framework works in a folder of this machine is offered ``read_file`` for
    what its own tools cannot open; any other exactly as before. ``query_result`` is the same
    either way."""
    monkeypatch.setattr(query, "saving", lambda runtime: saving)
    token = runtime_module._current.set(_run(folder))  # type: ignore[arg-type]
    try:
        offered = results.readers()
    finally:
        runtime_module._current.reset(token)
    before = results.SAVING if saving else results.READERS
    assert offered[1:] == before[1:]
    if folder is None:
        assert offered == before
        assert offered[0][1] == results.READ_FILE_DESCRIPTION
    else:
        assert offered[0] == results.OWN_READER
        assert offered[0][1] == results.READ_FILE_OWN_DESCRIPTION
        assert offered[0][2:] == before[0][2:]
    assert json.dumps(results.READ_FILE_DESCRIPTION) == json.dumps(
        "Reads a large tool result that was saved to a file: the tool message gives its path "
        "and a preview. By default it reads up to 100 lines from the start; use offset (the "
        "line to start from, 0-indexed) and limit (the most lines) to page through it instead "
        "of reading it whole."
    )


def test_outside_a_run_read_file_is_described_as_ever() -> None:
    assert not results.opens_own()
    assert results.readers() == results.READERS


@tool(side_effects="read")
def report() -> str:
    """The monthly report, as a PDF."""
    return "%PDF-1.7\n" + "\n".join(f"line {n}" for n in range(20_000))


async def test_a_clis_kept_document_is_read_with_its_own_tools(
    harness: Harness, tmp_path: Path
) -> None:
    """A kept result that is no table (a PDF) is read, not queried: with the CLI's own tools."""
    steps = [{"tool": "report", "args": {}}, {"text": "{last}"}]
    result = await arm(harness.wrap(claude(tmp_path, steps), id="owndoc"), [report]).run(
        "report", user="u1"
    )
    assert result.status is RunStatus.SUCCESS, result.error
    assert f"Read it with {query.OWN_TOOLS}; " in result.answer, result.answer[:1200]
    assert "read_file" not in result.answer, result.answer[:1200]
