"""A CLI that opens the run's kept results and its chat's kept files with its own file tools, in
the folder it works in on this machine (Claude Code, Kimi Code with no sandbox:
``Adapter.workdir``), is told to open them there, never to call the harness's ``read_file`` for
them (rule B, ``native-features.md`` D1; ``Adapter.opens_files``): a large result's stub, a kept table's note and the
files note name the file in the CLI's folder and no ``read_file``. ``read_file`` stays offered,
described for what those tools cannot open (an earlier run, other chats' files, a result or a
file not placed there, a workbook as rows), and still answers a kept path all the same. A CLI
with no file tool of its own (Claude without ``Read``, an ACP agent the harness knows nothing
of) and every other framework are told ``read_file``, and so is any run of a result with a line
too long for a file tool that reads by lines: each result is told one reader.
Scripted CLIs only; no model, no real CLI."""

from __future__ import annotations

import dataclasses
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
from tests.support.kept import kept_at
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
    told = kept_at(tmp_path / "work", LONG, agent="ownread", user="u1", run=result.run_id)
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
    told = kept_at(tmp_path / "work", ROWS, agent="owntable", user="u1", run=result.run_id)
    assert str(told) in result.answer, result.answer[-800:]
    assert "read_file" not in result.answer, result.answer[-800:]
    private = results.PRIVATE.replace("read_file", query.OWN_TOOLS)  # its shell saves files
    assert private in result.answer, result.answer[-800:]


async def test_a_sandboxed_kimi_opens_its_results_itself_and_is_told_one_reader(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sandboxed Kimi's kept result is a file at the path it is told in its sandbox, which its
    own ``Read`` opens (``test_cli_told_paths``): the stub names its own tools for it, and
    ``read_file`` is described for the rest, as on this machine — still answering that path."""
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
    assert offered and all(o[0] == results.OWN_READER for o in offered)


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
def _run(opens: bool | None) -> SimpleNamespace:
    """A run whose adapter says whether its framework opens files (``None``: says nothing)."""
    adapter = SimpleNamespace()
    if opens is not None:
        adapter.opens_files = lambda target, options: opens
    agent = SimpleNamespace(adapter=adapter, target=None)
    return SimpleNamespace(agent=agent, framework_options={}, toolbox={}, native={})


@pytest.mark.parametrize("saving", [True, False])
@pytest.mark.parametrize("opens", [True, False, None])
def test_read_file_is_described_for_what_the_frameworks_own_tools_cannot_open(
    monkeypatch: pytest.MonkeyPatch, opens: bool | None, saving: bool
) -> None:
    """A run whose framework opens files itself (``Adapter.opens_files``) is offered ``read_file`` for
    what its own tools cannot open; any other exactly as before. ``query_result`` is the same
    either way."""
    monkeypatch.setattr(query, "saving", lambda runtime: saving)
    token = runtime_module._current.set(_run(opens))  # type: ignore[arg-type]
    try:
        offered = results.readers()
    finally:
        runtime_module._current.reset(token)
    before = results.SAVING if saving else results.READERS
    assert offered[1:] == before[1:]
    if not opens:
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


@tool(side_effects="read")
def one_line() -> str:
    """A long report, all of it on one line."""
    return "word " * 40_000


def _without_read(cli: str, tmp_path: Path, steps: list[dict[str, Any]]) -> Any:
    """A CLI whose model has no file tool the harness knows of."""
    target = _target(cli.split("-", maxsplit=1)[0], tmp_path, steps)
    changes: dict[str, dict[str, Any]] = {
        "claude-listed": {"tools": ["Bash"]},
        "claude-denied": {"disallowed_tools": ["Read"]},
        "kimi-unknown": {"profile": None},
    }
    return dataclasses.replace(target, **changes[cli])


@pytest.mark.parametrize("cli", ["claude-listed", "claude-denied", "kimi-unknown"])
async def test_a_cli_with_no_file_tool_of_its_own_is_told_read_file(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    """Which reader is told follows from the tool the model has, not from the folder the CLI
    works in: Claude without its ``Read`` and an agent of no profile page with ``read_file``,
    by the result's own name."""
    read = {"tool": "read_file", "args": {"file_path": "{told}", "offset": 1, "limit": 1}}
    steps = [{"tool": "dump", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(_without_read(cli, tmp_path / "1", steps), id="noread"), [dump])
    result = await agent.run("dump", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert f"at this path: /large_tool_results/{content_key('result', LONG)}" in result.answer
    assert results.STUB_READ in result.answer, result.answer[:800]
    assert query.OWN_TOOLS not in result.answer, result.answer[:800]
    steps = [steps[0], {**read, "told": TOLD["stub"]}, steps[1]]
    agent = arm(harness.wrap(_without_read(cli, tmp_path / "2", steps), id="noread2"), [dump])
    result = await agent.run("dump", user="u1")
    assert result.answer is not None and result.answer.startswith("2  row 2\n"), result.answer


async def test_a_run_that_takes_claudes_read_away_is_told_read_file(
    harness: Harness, tmp_path: Path
) -> None:
    """The run's own options are read over the agent's (``framework_options``)."""
    steps = [{"tool": "dump", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(_target("claude", tmp_path, steps), id="runs"), [dump])
    result = await agent.run("dump", user="u1", framework_options={"disallowed_tools": ["Read"]})
    assert result.status is RunStatus.SUCCESS, result.error
    assert results.STUB_READ in result.answer, result.answer[:800]


async def test_claude_without_read_is_told_read_file_for_its_chats_files(tmp_path: Path) -> None:
    """The files note follows the same word: a CLI with no file tool is told ``read_file``."""
    runs = LocalRuns()
    settings = Settings(files_url=f"file://{tmp_path / 'files'}", host_execution="allow")
    keep = [{"tool": "keep_stock", "args": {}}, {"text": "kept"}]
    async with Harness(config=settings, runs=runs) as h:
        target = _without_read("claude-denied", tmp_path, keep)
        agent = arm(h.wrap(target, id="files"), [keep_stock])
        await agent.run("keep it", user="ada", thread="t1")
        agent.target = _without_read("claude-denied", tmp_path, [{"text": "ok"}])
        with pytest.MonkeyPatch.context() as patch:
            notes: list[str | None] = []
            told = stored.told
            patch.setattr(stored, "told", lambda r, said: (notes.append(said), told(r, said)))
            await agent.run("what is in it?", user="ada", thread="t1")
    await runs.aclose()
    assert stored.READ_ONE in str(notes[-1]), notes


@pytest.mark.parametrize("cli", ["claude", "kimi", "kimi-boxed"])
async def test_a_result_of_one_long_line_is_told_read_file_alone(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    """A file tool that reads by lines cannot page within one: a result with a line over
    ``query.MAX_LINE`` is told ``read_file``, which reads such a line in parts, and nothing of
    it names the framework's own tools; the file stays where its shell finds it."""
    read = {"tool": "read_file", "args": {"file_path": "{told}", "offset": 1, "limit": 1}}
    steps = [{"tool": "one_line", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(_target(cli, tmp_path / "1", steps), id="line"), [one_line])
    result = await agent.run("report", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert results.STUB_READ in result.answer, result.answer[:800]
    assert results.PRIVATE in result.answer, result.answer[:1500]
    assert query.OWN_TOOLS not in result.answer, result.answer[:1500]
    assert f"/{KEPT_FOLDER}/{content_key('result', 'word ' * 40_000)}" in result.answer
    steps = [steps[0], {**read, "told": TOLD["stub"]}, steps[1]]
    agent = arm(harness.wrap(_target(cli, tmp_path / "2", steps), id="line2"), [one_line])
    result = await agent.run("report", user="u1")
    assert result.answer is not None and result.answer.startswith("2  "), result.answer


@pytest.mark.parametrize(("length", "own"), [(5_000, True), (5_001, False)])
def test_the_longest_line_a_frameworks_own_file_tool_is_told_to_read(
    monkeypatch: pytest.MonkeyPatch, length: int, own: bool
) -> None:
    told = f"/work/{KEPT_FOLDER}/r1"
    monkeypatch.setattr(query, "saved", lambda _run: {"/large_tool_results/r1": "x" * length})
    monkeypatch.setattr(query, "current", object)
    assert (query.read_by("read_file", told) == query.OWN_TOOLS) is own


async def test_a_query_of_a_kept_document_names_the_reader_its_stub_named(
    harness: Harness, tmp_path: Path
) -> None:
    ask = {"tool": "query_result", "args": {"file_path": "{told}", "sql": "SELECT 1 FROM result"}}
    steps = [{"tool": "report", "args": {}}, {**ask, "told": TOLD["stub"]}, {"text": "{last}"}]
    agent = arm(harness.wrap(claude(tmp_path, steps), id="docquery"), [report])
    result = await agent.run("report", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer.startswith("Error: "), result.answer[:600]
    assert f"Read it with {query.OWN_TOOLS}; " in result.answer, result.answer[:600]
