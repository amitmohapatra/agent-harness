"""The files kept for the user (``harness.files``: an export, a sandbox's output) read back in a
later run — listed, read as rows, queried beside the run's own results — always within the
run's tenant and user: a path names a conversation and a run of theirs, never anyone else's.

The model reads them at ``/files/<run>/<name>`` (a file of this chat), at
``/files/<conversation>/<run>/<name>`` (another chat's), and ``/files`` lists every chat's. A
run of a chat that has files is told of them as it starts (:func:`note`: a line each, with
what made it and when the results it was made from were fetched, from the file's record:
``FileStore.record``); a run of a user with files only in other chats is told where to list
them. ``read_file`` reads one — CSV and Excel as CSV rows (Excel with the ``xlsx`` extra:
each sheet under its header row, a merged cell's value in each cell it spans) —
its first page saying how it was made: the run, the query, its sources and their fetch times,
the run's tool calls. ``query_result`` loads one from the store as a table (:func:`table`), so
one query compares an earlier file with this run's results.
"""

from __future__ import annotations

import asyncio
import csv
import io
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final, cast

from trellis.contracts import ToolError
from trellis.harness import snapshots
from trellis.harness.files import FileStore, file_name, part
from trellis.harness.runtime import Runtime, current
from trellis.harness.tools import query, results

#: Where the model reads the files kept for its user.
PREFIX: Final = "/files"
#: The most files a run is told of as it starts, and listed at once (``read_file("/files")``):
#: the newest, the records of those alone read, each saying how many are kept and deleted.
NOTED: Final = 20
LISTED: Final = 100
#: The largest file read back (a query loads at most as much: ``query.LOAD_CHARS``).
MAX_BYTES: Final = 64 * 1024 * 1024
#: The tools that read a kept file, said wherever its path is (the note, the listing): by its
#: path, which the harness reads (a command finds this chat's at its path, or its folder's:
#: :data:`PLACED`).
#: Each said only to a run offered it (:func:`readers`).
READ_ONE: Final = "read_file(file_path=...) reads one: its rows, and how it was made."
QUERY_ONE: Final = (
    "query_result(file_path=..., sql=...) queries one as the table result, joined with this "
    "run's results by their tools' names."
)
READS: Final = f"{READ_ONE} {QUERY_ONE}"
LISTS: Final = 'read_file(file_path="/files") lists the user\'s files of every chat.'
HEAD: Final = "Files kept for the user in this chat (it is now {now})."
NOTE: Final = f"{HEAD} {READS} {LISTS}"
OTHER_CHATS: Final = (
    'The user has files kept in other chats: read_file(file_path="/files") lists them.'
)
ELSEWHERE: Final = f"{OTHER_CHATS} {READS}"
#: What a run of a chat with files is told of where its commands find them (the files the
#: note names, as they are, :func:`placed`): ``/files/<run>/<name>`` in a sandbox; in the folder
#: a CLI works in, ``<folder>/.files/<run>/<name>``.
PLACED: Final = (
    "Your commands find each file below as a copy at {where}/<run>/<name>: open it there; "
    "to give the user a changed one, write it in outputs/ (a new file; the kept file never "
    "changes)."
)
#: Said of a file of the note left out of where the commands run (:func:`placed`).
NOT_PLACED: Final = " — not among your files there (too large): read_file reads it"
MISSING: Final = (
    "Error: no file is kept at {path}: it was deleted, or never kept. "
    'read_file(file_path="/files") lists the user\'s files.'
)
GONE: Final = "Error: {path} was deleted: it is no longer kept. It was {made}."
#: The extension Excel's files have.
XLSX: Final = ".xlsx"

#: A table read from a file: its columns and its rows; a workbook's, by sheet.
Table = query.Table
Sheets = dict[str, Table]
#: The rows a sheet's header is looked for in (a title may be above it).
HEAD_ROWS: Final = 20
#: The most cells a sheet is read into, its merged cells spread included: a file of a few
#: kilobytes can say a million rows of 16,384 columns (its dimension, a merged range).
MAX_CELLS: Final = 10_000_000
#: A sheet's merged cells, as its XML lists them, and how much of it is read at once.
_MERGED: Final = re.compile(rb'<(?:\w+:)?mergeCell\s+ref="([A-Z]+[0-9]+):([A-Z]+[0-9]+)"')
CHUNK_BYTES: Final = 1 << 20


@dataclass(frozen=True, slots=True)
class Kept:
    """A file kept for the user: the path the model reads it at, where it is in the store, its
    size, and its record (how it was made: ``FileStore.record``)."""

    path: str
    folder: str
    name: str
    #: ``None``: the file was deleted (its record is left)
    size: int | None
    record: dict[str, Any]

    def line(self) -> str:
        """The file in one line: its path, size, and how it was made (:func:`made`) — or that
        it was deleted."""
        if self.size is None:
            return f"- {self.path}: deleted, no longer kept ({made(self.record)})"
        return f"- {self.path} ({self.size} bytes; {made(self.record)})"


def made(record: dict[str, Any]) -> str:
    """How a kept file was made, from its record, in a few words: when and by what it was
    saved, and from what results fetched when."""
    said = f"saved {when(record.get('saved_at'))} by {record.get('source') or 'an unknown tool'}"
    sources = ", ".join(
        f"{s.get('tool') or s.get('path')} fetched {when(s.get('fetched_at'))}"
        for s in record.get("from") or ()
    )
    return f"{said} from {sources}" if sources else said


def is_stored(path: str) -> bool:
    """Whether ``path`` (as the model gave it, with a leading ``/``) is a kept file's or the
    listing's."""
    from trellis.harness.tools.past_runs import is_run_path  # noqa: PLC0415 - it reads pages

    return path == PREFIX or path.startswith(f"{PREFIX}/") or is_run_path(path)


def when(text: Any) -> str:
    """An ISO time as the model reads it, as the harness says every time: in the current run's
    user's zone, named, else UTC (``snapshots.said_at``); ``an unknown time``."""
    try:
        found = datetime.fromisoformat(str(text))
    except ValueError:
        return "an unknown time"
    runtime = current()
    return snapshots.said_at(found, None if runtime is None else snapshots.zone(runtime))


def _user(runtime: Runtime) -> str:
    return f"{part(runtime.tenant)}/{part(runtime.user)}"


def where(runtime: Runtime, path: str) -> tuple[str, str] | None:
    """The folder and name in the store of the file the model reads at ``path`` — within the
    run's tenant and user, whatever the path says — or ``None``: no kept file's path."""
    parts = path[len(PREFIX) + 1 :].split("/")
    if len(parts) == 2:  # <run>/<name>: this chat's
        parts.insert(0, part(runtime.conversation))
    if len(parts) != 3 or any(p != part(p) for p in parts[:2]):
        return None
    try:
        name = file_name(parts[2])
    except ToolError:
        return None
    return f"{_user(runtime)}/{parts[0]}/{parts[1]}", name


async def kept(
    runtime: Runtime, *, everywhere: bool, most: int, store: FileStore | None = None
) -> tuple[list[Kept], int, int]:
    """The files kept for the run's user — in its conversation, or ``everywhere`` — the
    ``most`` newest (as the store lists them: ``FileStore.files``), newest first, each with its
    record (read at once: those alone); and how many the listing holds and how many of them
    are deleted (:func:`tally`), from the one listing."""
    store = store or runtime.agent.harness.files
    here = part(runtime.conversation)
    base = _user(runtime) if everywhere else f"{_user(runtime)}/{here}"
    found = await store.files(base)
    shown = found[:most]
    records = await asyncio.gather(*(store.record(where, name) for where, name, _ in shown))
    listed = []
    for (folder, name, size), record in zip(shown, records, strict=True):
        conversation, _, run = folder.split("/", 2)[2].partition("/")
        chat = "" if conversation == here else f"{conversation}/"
        path = f"{PREFIX}/{chat}{run}/{name}"
        listed.append(Kept(path, folder, name, size, record or {}))
    listed.sort(key=lambda k: str(k.record.get("saved_at") or ""), reverse=True)
    return listed, len(found), sum(size is None for _, _, size in found)


def tally(listed: int, gone: int) -> str:
    """How many files are kept of ``listed``, ``gone`` of them deleted: ``25 kept, 3
    deleted`` (a deleted file is listed, as gone, but is no file the user has)."""
    return f"{listed - gone} kept" + (f", {gone} deleted" if gone else "")


def looks(runtime: Runtime) -> bool:
    """Whether a run is told of the files kept for its user (:func:`note`): not a sub-agent's
    (its parent was told), nor a function's (its code is offered no reader: ``agent.tools`` is
    its toolbox)."""
    return runtime.parent is None and runtime.agent.adapter.name != "function"


async def note(runtime: Runtime) -> str | None:
    """What a run is told as it starts of the files kept for its user: its chat's (:data:`NOTE`,
    the :data:`NOTED` newest, a line each), else that other chats have some (:data:`ELSEWHERE`:
    a folder of another chat, one listing); ``None`` when there are none, or when the store
    cannot say (a warning). Asked only of a run that :func:`looks`."""
    store = runtime.agent.harness.files
    try:
        offered = readers(runtime)  # the note names no tool the run is not offered
        listing = results.READ_FILE in offered
        here, total, gone = (
            ([], 0, 0)
            if runtime.conversation == runtime.run_id
            else await kept(runtime, everywhere=False, most=NOTED, store=store)
        )
        if here:
            given = placed(runtime, here)
            left = NOT_PLACED if listing else NOT_PLACED.split(":")[0]
            lines = [k.line() + ("" if k in given or k.size is None else left) for k in here]
            if total > len(here):
                counted = f"{total - len(here)} more (in this chat: {tally(total, gone)})"
                lines.append(f"- and {counted}" + (': read_file(file_path="/files")' * listing))
            # the instant the run started, as its day line says (``snapshots.today``): one now
            now = runtime.started_at or snapshots.now()
            where = placed_at(runtime) if given else None
            told = reads(offered - _opened(runtime, where))
            said = [HEAD.format(now=when(now.isoformat())), told, LISTS * listing]
            head = " ".join(p for p in said if p)
            if where is not None:  # where its commands find them, in the same line
                head = f"{head} {PLACED.format(where=where)}"
            return "\n".join([head, *lines])
        chats = await store.folders(_user(runtime))
        # another chat's files are listed by read_file alone
        if not listing or not set(chats) - {part(runtime.conversation)}:
            return None
        return f"{OTHER_CHATS} {reads(offered)}"
    except Exception as exc:
        runtime.events.warning("files", f"the files kept for the user: {exc}")
        return None


def readers(runtime: Runtime) -> set[str]:
    """The readers of a kept file the run is offered: the harness's own, offered a run told of
    files (``results.kept``) — but a target whose tools are fixed when it is built (a graph
    built by hand) has only those it binds (``Adapter.binds``: ``h.harness_tools()``); a run
    without ``results`` none (``results.used``)."""
    if not results.used(runtime):
        return set()
    names = {results.READ_FILE, query.QUERY_RESULT}
    agent = runtime.agent
    if not agent.adapter.fixed_tools:
        return names
    return {name for name in names if agent.adapter.binds(agent.target, {name})}


def _opened(runtime: Runtime, where: str | None) -> set[str]:
    """The readers a files note does not name for the files placed ``where``: ``read_file``
    where the framework opens them itself, in the folder it works in (``query.workdir``)."""
    own = where is not None and query.workdir(runtime) is not None
    return {results.READ_FILE} if own else set()


def reads(offered: set[str]) -> str:
    """How a kept file is read (:data:`READS`): by the readers ``offered`` alone."""
    said = ((results.READ_FILE, READ_ONE), (query.QUERY_RESULT, QUERY_ONE))
    return " ".join(text for name, text in said if name in offered)


def placed(runtime: Runtime, here: list[Kept]) -> list[Kept]:
    """Of the files a run is told of (``here``, newest first), those placed where its commands
    run (``query.to_place``: fetched only once one runs, ``SandboxSource.with_files``,
    ``query.files_on_disk``): each kept, at most :data:`MAX_BYTES`, together at most
    ``query.PLACED_BYTES`` (a share of a workspace's default disk budget); a larger one is left
    out, and the note says so. This chat's only: the user's, in it."""
    budget = query.PLACED_BYTES
    given: list[Kept] = []
    for kept in here:
        if kept.size is not None and kept.size <= min(MAX_BYTES, budget):
            given.append(kept)
            budget -= kept.size
    query.to_place(runtime, [(k.path, k.folder, k.name) for k in given])
    return given


def placed_at(runtime: Runtime) -> str | None:
    """Where a run's commands find its chat's kept files: in the folder its agent works in on
    this machine (``Adapter.workdir``: a CLI's), ``<folder>/.files``; else, where its commands
    run in the harness's sandbox (``results.coding_tool``), :data:`PREFIX`; ``None`` for a run
    whose commands nothing places them for (code off; a framework's own sandbox: an OpenAI
    ``SandboxAgent``'s)."""
    folder = query.workdir(runtime)
    if folder is not None:
        return f"{folder.as_posix()}/{query.FILES_FOLDER}"
    return PREFIX if results.coding_tool() is not None else None


def told(runtime: Runtime, said: str | None) -> None:
    """The run told ``said`` (:func:`note`), after its memory context: ``read_file`` and
    ``query_result`` are offered from its first model call (``results.kept``)."""
    if said is None:
        return
    runtime.files_note = said
    runtime.context = "\n\n".join(p for p in (runtime.pushed_context, said) if p)


async def read(path: str, offset: int = 0, limit: int = results.READ_LINES) -> str:
    """``read_file`` of a kept file: ``/files`` lists the user's files of every chat; a file's
    lines from ``offset`` (CSV and Excel as CSV rows), its first page preceded by how it was
    made (:func:`how`)."""
    from trellis.harness.tools import past_runs  # noqa: PLC0415 - it reads pages here

    if past_runs.is_run_path(path):
        return await past_runs.read(path, offset, limit)
    runtime = current()
    if runtime is None:
        return f"Error: File '{path}' not found"
    if path.rstrip("/") == PREFIX:
        listed, total, gone = await kept(runtime, everywhere=True, most=LISTED)
        if not listed:
            return "No files are kept for the user."
        head = "The user's files, newest first:"
        if total > len(listed):
            head += f" {tally(total, gone)}; the newest {len(listed)} listed."
        return "\n".join([head, *(k.line() for k in listed), reads(readers(runtime))])
    found = await _text(path)
    if isinstance(found, str):
        return found
    text, record = found
    page = results.page(text, path, offset, limit)
    return f"{how(path, record)}\n\n{page}" if offset <= 0 else page


async def table(path: str) -> tuple[Sheets | str, dict[str, Any]] | str:
    """A kept file as ``query_result`` loads it — a table a sheet (Excel's), or its text (CSV,
    JSON, lines: ``query.rows_of`` reads it) — and its record; or what is wrong."""
    from trellis.harness.tools import past_runs  # noqa: PLC0415 - it reads pages here

    if past_runs.is_run_path(path):
        return await past_runs.text(path)
    runtime = current()
    if runtime is None:
        return f"Error: File '{path}' not found"
    found = await _loaded(runtime, path)
    if isinstance(found, str):
        return found
    data, name, record = found
    try:
        if name.lower().endswith(XLSX):  # parsed in a thread: the event loop never waits on it
            return await asyncio.to_thread(_sheets, data), record
        return data.decode(), record
    except (ValueError, KeyError, ImportError, OSError, zipfile.BadZipFile) as exc:
        return f"Error: {path} is no table: {type(exc).__name__}: {exc}"


async def as_text(path: str) -> tuple[str, dict[str, Any]] | str:
    """A kept file, or an earlier run's address (``tools.past_runs``), as text, and its
    record; or what is wrong."""
    return await _text(path)


async def _text(path: str) -> tuple[str, dict[str, Any]] | str:
    """A kept file as text: CSV rows for an Excel file, each sheet after the first under its
    name and its table's in a query."""
    found = await table(path)
    if isinstance(found, str):
        return found
    content, record = found
    if isinstance(content, str):
        return content, record
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    for n, (sheet, (columns, rows)) in enumerate(content.items()):
        if n:
            out.write(f"\nSheet {sheet} (the table {query.part(query.TABLE, sheet)}):\n")
        writer.writerow(columns)
        writer.writerows(rows)
    return out.getvalue(), record


async def _loaded(runtime: Runtime, path: str) -> tuple[bytes, str, dict[str, Any]] | str:
    located = where(runtime, path)
    if located is None:
        return (
            f"Error: {path} is no kept file's path (/files/<run>/<name>, or "
            '/files/<chat>/<run>/<name>): read_file(file_path="/files") lists them'
        )
    folder, name = located
    store = runtime.agent.harness.files
    size = await store.size(folder, name)
    if size is None:
        record = await store.record(folder, name)
        if record is None:
            return MISSING.format(path=path)
        return GONE.format(path=path, made=made(record))
    if size > MAX_BYTES:
        return f"Error: {path} is {size} bytes, more than {MAX_BYTES} read here"
    data, record = await asyncio.gather(store.read(folder, name), store.record(folder, name))
    if data is None:  # deleted meanwhile
        return MISSING.format(path=path)
    return data, name, record or {}


def _sheets(data: bytes) -> Sheets:
    """An Excel file's sheets, by name, each a table (:func:`_sheet`); an empty one left out
    unless it is the only one."""
    from openpyxl import load_workbook  # noqa: PLC0415 - the xlsx extra

    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            found = {
                sheet.title: _sheet(sheet, _merged(archive, sheet._worksheet_path))
                for sheet in cast(list[Any], book.worksheets)
            }
    finally:
        book.close()
    kept = {name: table for name, table in found.items() if table[0]}
    return kept or dict(list(found.items())[:1])


def _sheet(sheet: Any, merged: list[tuple[int, int, int, int]]) -> Table:
    """A sheet as a table: a merged cell's value in each cell it spans; its header the row
    :func:`_head` finds (a title above it left out); the rows after it that hold a value (a
    time as its ISO text)."""
    rows: list[list[Any]] = []
    cells = 0
    for row in sheet.iter_rows(min_row=1, min_col=1, values_only=True):
        cells = _counted(sheet, cells, len(row))
        rows.append(list(row))
    for top, left, bottom, right in merged:
        value = rows[top - 1][left - 1] if top <= len(rows) and left <= len(rows[top - 1]) else None
        for r in range(top - 1, min(bottom, len(rows))):
            cells = _counted(sheet, cells, right - len(rows[r]))
            rows[r].extend([None] * (right - len(rows[r])))
            rows[r][left - 1 : right] = [value] * (right - left + 1)
    head = _head(rows)
    found = rows[head] if rows else []
    columns = [str(c) if c is not None else f"c{n + 1}" for n, c in enumerate(found)]
    width = len(columns)
    return columns, [
        [v.isoformat() if isinstance(v, datetime) else v for v in row][:width]
        for row in rows[head + 1 :]
        if any(v is not None for v in row)
    ]


def _counted(sheet: Any, cells: int, more: int) -> int:
    """``cells`` read of ``sheet`` and ``more``: past :data:`MAX_CELLS` the sheet is no table
    read here (``ValueError``)."""
    cells += max(more, 0)
    if cells > MAX_CELLS:
        raise ValueError(f"the sheet {sheet.title} holds more than {MAX_CELLS} cells")
    return cells


def _head(rows: list[list[Any]]) -> int:
    """The row a sheet's header is: of its first rows holding text alone (before one with a
    number or a time), the first with the most distinct values — a title above it has fewer,
    even merged across the header's width."""
    texts = []
    for row in rows[:HEAD_ROWS]:
        if not all(v is None or isinstance(v, str) for v in row):
            break
        texts.append(len({v for v in row if v is not None}))
    return texts.index(max(texts)) if texts else 0


def _merged(archive: zipfile.ZipFile, path: str) -> list[tuple[int, int, int, int]]:
    """The cells a sheet merges (its XML at ``path``, read a chunk at a time): each as its top
    row, left column, bottom row and right column, from 1."""
    from openpyxl.utils.cell import range_boundaries  # noqa: PLC0415 - the xlsx extra

    found: list[tuple[int, int, int, int]] = []
    tail = b""
    with archive.open(path.lstrip("/")) as xml:
        while chunk := xml.read(CHUNK_BYTES):
            text, end = tail + chunk, 0
            for match in _MERGED.finditer(text):
                left, top, right, bottom = range_boundaries(
                    f"{match[1].decode()}:{match[2].decode()}"
                )
                found.append((top, left, bottom, right))  # type: ignore[arg-type]
                end = match.end()
            tail = text[max(end, len(text) - 256) :]
    return found


def how(path: str, record: dict[str, Any]) -> str:
    """How the file at ``path`` was made, from its record: when, in which run, by what — the
    query, the results it read and when each was fetched — and the run's tool calls."""
    if not record:
        return f"{path}: how it was made is not recorded."
    said = (
        f"{path} was saved {when(record.get('saved_at'))} in run {record.get('run')} by "
        f"{record.get('source')}"
    )
    if record.get("sql"):
        said += f" with the query {record['sql']}"
    sources = ", ".join(
        f"{s.get('table')} = {s.get('tool') or s.get('path')} fetched {when(s.get('fetched_at'))}"
        for s in record.get("from") or ()
    )
    if sources:
        said += f", over {sources}"
    calls = "; ".join(
        f"{c.get('tool')}({_args(c.get('args'))}) {c.get('status')}"
        for c in record.get("calls") or ()
    )
    return f"{said}. The run's tool calls: {calls or 'none'}."


def _args(args: Any) -> str:
    text = ", ".join(f"{k}={v!r}" for k, v in (args or {}).items())
    return text if len(text) <= ARGS_CHARS else text[:ARGS_CHARS] + "…"


#: The most of a call's arguments :func:`how` shows.
ARGS_CHARS: Final = 300


__all__ = [
    "PREFIX",
    "Kept",
    "is_stored",
    "kept",
    "looks",
    "note",
    "read",
    "table",
    "told",
    "where",
]
