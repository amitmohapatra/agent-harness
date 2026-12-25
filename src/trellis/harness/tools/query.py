"""``query_result``: a read-only SQL query over every row of a large result the run keeps
(``tools.results``) — a count, a sum, a filter, a top-N or a group computed in process, exactly,
instead of the model paging thousands of rows into its context and adding them up itself.

No sandbox and no Code Mode needed. The engine is DuckDB (:class:`DuckDB`, a required
dependency: `ADR 0007 <docs/adr/0007-query-engine.md>`_), in memory, made for one query and
closed after it; the tool's description names it, so the model writes its dialect. A text's
typed tables are kept as Parquet by its content (:class:`Typed`): the next query of it, in
this run, a later turn or a past-result load, reads them instead of parsing it again.

The kept text becomes the table ``result``: a JSON array of objects, JSON Lines (an object
a line), or the arrays of objects a JSON object holds, however deep (the shallowest: the
first is ``result``, each other ``result_<key>``); a markdown table; CSV with a header line
(comma, tab, semicolon or pipe; one column when its values are numbers or dates); else one
row per line (``line``). A workbook kept for the user is a table a sheet (``result``, then
``result_<sheet>``). What is no table — a PDF, an image, binary data — is refused
(:func:`document`), never counted by its lines; HTML or XML is queried as its lines, the
answer saying so first (:data:`MARKED`).

A column whose every value (a missing one left out: :data:`MISSING`, ``NULL``, ``N/A``,
``-``…) is a whole number is ``BIGINT``, a decimal as written of at most
:data:`DECIMAL_DIGITS` digits (``12.50``, money) ``DECIMAL(p, s)``, another number
``DOUBLE``, else ``VARCHAR``: a code with a leading zero, or an id past 64 bits, keeps its
exact text; a nested value is its JSON text (``json_extract`` reads it). A ``DECIMAL`` column
adds up exactly, as written. Money, percentages and figures with separators stay text, as
written (one column may hold two currencies): a failed sum says how to convert them. Times
with a zone are compared and written in UTC, whatever the host's zone. Every number with a
fraction an answer holds is written with 15 significant digits (:func:`_shown`):
``32266.15``, never ``32266.149999999998``. A number is written as SQL writes one
(:data:`WHOLE`, :data:`DECIMAL`, :data:`NUMBER`): never ``1_000``, ``0x10`` or ``٣``.

Only reading is allowed, and only the run's own results are ever loaded: one ``SELECT``
statement (``WITH`` included), and once its tables are loaded no file or network access
(``enable_external_access``), no extension loaded or installed, and its settings locked. A
query runs for at most :data:`SECONDS` (then it is interrupted, as a cancelled call is), its
text is at most :data:`SQL_CHARS`, what it loads at most :data:`LOAD_CHARS`, its memory at most
:data:`DB_BYTES` (``memory_limit``, never spilled to disk), and at most :data:`ROWS` rows and
:data:`OUTPUT_CHARS` characters come back (said when there were more).

Formulas: arithmetic, ``CASE``, math (``sqrt``, ``power``, ``ln``, ``exp``…), dates
(``julianday``, ``date_diff``, ``d + INTERVAL 7 DAY``) and window functions
(``avg(x) OVER (ORDER BY d ROWS 6 PRECEDING)`` a moving average, ``lag`` a growth rate,
``rank``); and the statistics, named as PostgreSQL and DuckDB name them: ``stddev``/
``stddev_samp``, ``stddev_pop``, ``variance``/``var_samp``, ``var_pop``, ``median``,
``percentile_cont(x, p)`` (``p`` from 0 to 1, interpolated), ``corr(y, x)``,
``covar_samp(y, x)``, ``covar_pop(y, x)``, ``regr_slope(y, x)``, ``regr_intercept(y, x)``,
``regr_r2(y, x)``, ``NULL`` where there are too few values. ``percentile_cont(x, p)`` and
``julianday(d)`` are macros (:data:`MACROS`), so these spellings work as written.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import csv
import dataclasses
import difflib
import functools
import hashlib
import importlib
import io
import itertools
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unicodedata
import weakref
from collections import ChainMap, OrderedDict
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from trellis.contracts import ErrorCategory, HarnessError, ToolError, stable_id
from trellis.harness import views
from trellis.harness.bounded import LRU
from trellis.harness.conversation import of_this
from trellis.harness.files import file_name
from trellis.harness.journal import stored_text
from trellis.harness.runtime import current
from trellis.harness.tools import export, jsonread
from trellis.harness.tools.base import arguments_problem, not_run

if TYPE_CHECKING:
    from trellis.harness.journal import ResultRef

#: File locks, where the system has them (:func:`_owned`): Windows has none of these.
fcntl: Any = importlib.import_module("fcntl") if sys.platform != "win32" else None

#: The tool, and what it is told and given.
QUERY_RESULT: Final = "query_result"
TABLE: Final = "result"
QUERY_RESULT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "file_path": {"type": "string", "description": "The path the tool message gives."},
        "sql": {
            "type": "string",
            "description": f"One SELECT over the table {TABLE}, e.g. "
            f"SELECT count(*) FROM {TABLE} WHERE stock < 10.",
        },
        "results": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Past tool results to load, by an id or address shown to you, never "
            "made up (result msg_<id>, /runs/<run>/results/<n>, /files/...), never a table's "
            "name. The n-th is table t<n>, with or without file_path, in this query alone; "
            f"{TABLE} is file_path's table, else t1. This run's own results are tables already: "
            "name them in the SQL, not here.",
        },
        "keep": {
            "type": "boolean",
            "description": "Also keep every row as a stored result, with a ref that a data "
            "reference or a query can name.",
        },
    },
    "required": ["sql"],
    "additionalProperties": False,
}
#: The schema of a run that saves a query's result as a file (:func:`saving`): with
#: ``save_as`` and ``file_name`` (``tools.export``).
QUERY_RESULT_SAVING_SCHEMA: Final[dict[str, Any]] = {
    **QUERY_RESULT_SCHEMA,
    "properties": {
        **QUERY_RESULT_SCHEMA["properties"],
        "save_as": {
            "enum": list(export.formats()),
            "description": "Also save the query's whole result as a file the user downloads.",
        },
        "file_name": {"type": "string", "description": "With save_as: the file's name."},
    },
}
#: The most past results one query names (``results``), and how the memory context names one:
#: an earlier conversation's steps list, ``result msg_...`` (the memory service's format).
PAST_RESULTS: Final = 8
_PAST: Final = re.compile(r"\bresult (msg_\w+)")
#: A past result's reference written as the context writes it, the word and all, or quoted.
_REF: Final = re.compile(r"^[\s`'\"]*(?:result\s+)?(?P<ref>.*?)[\s`'\"]*$", re.IGNORECASE)


def _named(given: str) -> str:
    """The reference a model gave for a past result, as it is looked up: the id alone, where
    it wrote it as the context lists it (``result msg_...``) or quoted it."""
    found = _REF.match(given)
    return found.group("ref") if found is not None and found.group("ref") else given


#: What a failure on a text column used as a number adds (:data:`_TEXT_MISUSED`): money,
#: separators and percentages are kept as written (``tools.query``'s typing rules).
TEXT_NUMBERS: Final = (
    ". The column is text: a figure written with a symbol or a separator ($1,234.50, 12%, "
    "(5.00)) is kept as written; convert it in the query, e.g. TRY_CAST(replace(replace(v, "
    "'$', ''), ',', '') AS DECIMAL(18, 2)), for one currency at a time"
)
_TEXT_MISUSED: Final = re.compile(r"No function matches|Cannot compare|Could not convert")
#: The rows a saved file's answer shows (the file holds them all).
SAVED_ROWS: Final = 5
#: The seconds a query saving its whole result may run, writing included.
SAVE_SECONDS: Final = 60.0
#: The most rows a query answers with, its longest text, the seconds it may run, the memory
#: its database may take, and the delimiters a CSV result is read with.
ROWS: Final = 200
SQL_CHARS: Final = 5_000
SECONDS: Final = 5.0
#: What a query may load (the run's saved results, in characters), the memory its database may
#: take, the most characters it answers with, how many queries run at once in a process (each
#: in a worker thread) and how long one waits its turn.
LOAD_CHARS: Final = 64 * 1024 * 1024
DB_BYTES: Final = 512 * 1024 * 1024
OUTPUT_CHARS: Final = 20_000
CONCURRENT: Final = 4
WAIT_SECONDS: Final = 60.0
#: The most a query's tables may take to load (the run's saved results parsed), beside its
#: own :data:`SECONDS`.
LOAD_SECONDS: Final = 60.0
#: How often a query's time is looked at: one past it is interrupted, again until it stops.
INTERRUPT_SECONDS: Final = 0.05
_RUNNING: Final = threading.BoundedSemaphore(CONCURRENT)
DELIMITERS: Final = ",\t;|"
_QUOTED: Final = re.compile(r'"[^"]*"')
#: A markdown table's rule line (``|---|:--:|``) and a header line that names one column.
_RULE: Final = re.compile(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?")
_HEAD: Final = re.compile(r"[^\W\d]\w*")
#: The typing rules (see the module), one text for Python's ``re`` and DuckDB's RE2: a whole
#: number as SQL writes one, and a number — never with a leading zero before a digit
#: (``00123``, ``-007``: a code, not a number); spaces around one are left out.
WHOLE: Final = r"[-+]?(0|[1-9][0-9]*)"
#: A decimal as written (digits and a point, no exponent: money), and any number.
DECIMAL: Final = r"[-+]?((0|[1-9][0-9]*)(\.[0-9]*)?|\.[0-9]+)"
NUMBER: Final = DECIMAL + r"([eE][-+]?[0-9]+)?"
#: The most digits a ``DECIMAL`` value has: an answer writes 15 significant digits
#: (:func:`_shown`), which a float keeps exactly (its text read back is the same).
DECIMAL_DIGITS: Final = 15
#: A value one column of a CSV holds under its header: a number, or an ISO date or time.
_VALUE: Final = re.compile(NUMBER + r"|[0-9]{4}-[0-9]{2}-[0-9]{2}([T ][0-9:.]+(Z|[+-][0-9:]+)?)?")
#: What a cell holding no value says: among numbers, it is missing (``NULL``), not text.
MISSING: Final = ("NULL", "NONE", "NA", "N/A", "#N/A", "NAN", "-", "--", "\u2014")
#: :data:`MISSING` as one regular expression (RE2: each word as it is, any one of them).
_MISSING_SAID: Final = "|".join(re.escape(word) for word in MISSING)
#: The longest text read as a number.
NUMBER_CHARS: Final = 32
#: The Parquet of typed tables a process keeps (:class:`Typed`): as much as the results its
#: conversations keep (``tools.results.KEPT_CHARS``), whose Parquet is several times smaller.
TYPED_BYTES: Final = LOAD_CHARS
#: The table a source's table is loaded as, before it takes its name.
LOADED: Final = "loaded"
#: The rows DuckDB first types a table's columns by: a column with a value no number there
#: is text, not looked at again over every row (:meth:`DuckDB._typed`).
SAMPLE_ROWS: Final = 2_048
#: The columns one typing statement counts (six aggregates each): thousands in one statement
#: ran for minutes and no interrupt stopped it, so the load's time is looked at between two
#: statements of at most this many (:meth:`DuckDB._typed`).
TYPED_COLUMNS: Final = 64
#: What a load past its time says (:data:`LOAD_SECONDS`).
LOAD_TOO_LONG: Final = "loading the saved results took too long"


def rows_of(text: str) -> tuple[list[str], list[list[Any]]]:
    """A kept result as a table: its columns and rows (see the module) — a JSON object's
    first array of objects."""
    kind, found = _shape(text)
    if kind == "json":
        return found[0].columns(), found[0].rows(_read_whole(text))
    if kind == "table":
        return found
    if kind == "csv":
        return _csv_rows(text, found)
    return ["line"], [[line] for line in found]


def csv_rows(text: str, delimiter: str = ",") -> Iterator[list[str]]:
    """CSV text's rows, read as they are asked for, a field of any size whole: the ``csv``
    module refuses a field past its limit (131,072 characters by default,
    ``field_size_limit``), which a kept result may hold — so it reads with no limit but the
    largest the platform's C ``long`` takes."""
    _unlimited()
    return csv.reader(io.StringIO(text), delimiter=delimiter)


#: The largest C ``long`` where it is 32 bits (Windows): the most ``csv.field_size_limit`` takes.
LONG_32: Final = 2**31 - 1


@functools.cache
def _unlimited() -> None:
    """The ``csv`` module's field limit lifted, once: to the largest field the platform takes
    — ``sys.maxsize``, or where its C ``long`` is 32 bits (Windows) the most that holds."""
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(LONG_32)


def _csv_rows(text: str, delimiter: str) -> Table:
    """CSV text as its table: its first row its columns, each row padded or cut to them."""
    read = list(csv_rows(text, delimiter))
    width = len(read[0])
    return list(read[0]), [_padded(r, width) for r in read[1:] if r]


def _shape(text: str) -> tuple[str, Any]:
    """What a kept result is, as a table (see the module): ``("json", parts)`` (each table
    its JSON holds, :class:`JsonPart`), ``("table", (columns, rows))`` (markdown),
    ``("csv", delimiter)`` or ``("lines", lines)``."""
    found = json_parts(text)
    if found is not None:
        return "json", found
    lines = text.splitlines()
    table = _markdown(lines)
    if table is not None:
        return "table", table
    head = _QUOTED.sub("", lines[0]) if lines else ""  # a delimiter quoted is a name's
    delimiter = max(DELIMITERS, key=head.count)
    if len(lines) > 1 and (head.count(delimiter) > 0 or _one_column(lines)):
        return "csv", delimiter
    return "lines", lines


def _markdown(lines: Sequence[str]) -> Table | None:
    """A markdown table (``| a | b |`` over its rule line): its columns and its rows, each
    cell trimmed, the rule line no row; ``None`` when the text is none."""
    if len(lines) < 2 or "|" not in lines[0] or not _RULE.fullmatch(lines[1].strip()):
        return None

    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().removeprefix("|").removesuffix("|").split("|")]

    columns = cells(lines[0])
    return columns, [_padded(cells(line), len(columns)) for line in lines[2:] if "|" in line]


def _one_column(lines: Sequence[str]) -> bool:
    """Whether lines with no delimiter are a one-column CSV: a name over numbers or dates."""
    values = [v for v in map(str.strip, lines[1:]) if v]
    head = lines[0].strip().lstrip("\ufeff")
    return bool(values) and bool(_HEAD.fullmatch(head)) and all(map(_VALUE.fullmatch, values))


#: A table given as rows (a kept Excel file's sheet: ``tools.stored``): its columns and rows.
Table = tuple[list[str], list[list[Any]]]
#: A kept workbook's sheets, by name: the first is the result's table, each other one of its
#: own (:func:`part`).
Sheets = Mapping[str, Table]
#: What a query loads as a result's table (or tables).
Source = str | Sheets


def columns_of(text: Source) -> list[str]:
    """The columns a kept result's table has (as :func:`query` names them)."""
    return parts_of(text)[0][1]


def parts_of(text: Source) -> list[tuple[str | None, list[str]]]:
    """The tables a kept result is, each with its columns (as :func:`query` names them): its
    own (``None``), then each other array of objects its JSON holds, or each other sheet, by
    its key or name (:func:`part` names its table)."""
    if isinstance(text, Mapping):
        return [
            (None if n == 0 else s, column_names(t[0])) for n, (s, t) in enumerate(text.items())
        ]
    held = _held(text)
    if held:
        return [(t.name if n else None, t.columns) for n, t in enumerate(held)]
    return [(None, column_names(rows_of(text)[0]))]


def sql_names(names: Sequence[str], base: str) -> dict[str, str]:
    """A kept result's tables (``names``: :func:`table_names`) by the SQL names its stub gives
    them — its own ``base``, each other ``<base>_<name>`` (:func:`also`)."""
    return {base: names[0], **{part(base, n): n for n in names[1:]}}


def part(table: str, name: str) -> str:
    """The table a result's part (an array its JSON holds, a sheet) is: ``<table>_<name>``."""
    return column_names([f"{table}_{name}"])[0]


def also(text: Source, table: str) -> str:
    """What a result's other parts are (:func:`parts_of`), as tables of ``table``'s query: a
    child table's ``parent`` said to be the ``row`` (or ``key``) of its parent's table."""
    held = _held(text)
    tables = {t.name: (table if n == 0 else part(table, t.name), t) for n, t in enumerate(held)}
    said = []
    for name, columns in parts_of(text)[1:]:
        line = f'"{name}" is the table {part(table, str(name))} (columns: {", ".join(columns)})'
        up = tables[str(name)][1].parent if held else None
        if up is not None:
            whose, loaded = tables[up]
            joined = "key" if loaded.key == "key" else "row"
            line += f"; its parent column is the {joined} column of {whose}"
        said.append(line)
    return f" Its other parts are tables too: {'; '.join(said)}." if said else ""


def _size(text: str | Table | Sheets) -> int:
    """What a table takes to load, in characters (a table given as rows: its cells' text)."""
    if isinstance(text, str):
        return len(text)
    if isinstance(text, Mapping):
        return sum(map(_size, text.values()))
    return sum(len(str(v)) for row in text[1] for v in row)


#: What markup is (:func:`document`): its lines are a table still, which a query reads with
#: care — an answer over them says first what they are (:data:`MARKED`).
MARKUP: Final = "an HTML or XML document"
MARKED: Final = (
    "Note: {path} is " + MARKUP + ": the table holds its lines (column line), not its own "
    "table's rows, so a count of lines is no count of rows; take its cells out with "
    "regexp_extract_all(line, '<td[^>]*>([^<]*)', 1), or with code in a sandbox."
)
#: What a result that is no table is (:func:`document`), and what a query of it answers.
NOT_ROWS: Final = (
    "{path} is {what}, not rows: query_result reads JSON or CSV rows, and would only count its "
    "lines. Read it with read_file{how}"
)


def document(text: str) -> str | None:
    """What ``text`` is when it is no table — HTML or XML (:data:`MARKUP`: its lines are
    queried, said so), a PDF, an image (its bytes or their base64), binary data (refused) —
    else ``None``."""
    head = text[:2048].lstrip("\ufeff \t\r\n")
    if head.startswith(("%PDF-", "JVBERi0")):
        return "a PDF"
    if head.startswith(("data:image/", "iVBORw0KGgo", "/9j/", "R0lGOD", "\x89PNG", "GIF8")):
        return "an image"
    if "\x00" in head:
        return "binary data"
    if head.startswith("<") and ("</" in head or "/>" in head or head.startswith("<?xml")):
        return MARKUP
    return None


def _markup(runtime: Any, path: str, given: Source | None) -> bool:
    """Whether the result a query read at ``path`` is HTML or XML (:data:`MARKUP`)."""
    text = given if given is not None else saved(runtime).get(path)
    return isinstance(text, str) and document(text) == MARKUP


def not_rows(path: str, what: str) -> str:
    """What a query of ``path``, which is ``what`` (:func:`document`), answers: where its
    tables or text are computed instead — code in the run's sandbox, when it has one."""
    from trellis.harness.tools.results import coding_tool  # noqa: PLC0415 - it imports this

    tool = coding_tool()
    how = (
        f"; to extract its tables or figures, run code over the file {path} with {tool}."
        if tool is not None
        else "; extracting its tables or figures takes code, run in a sandbox, which this run "
        "has not."
    )
    return read_by(NOT_ROWS, path).format(path=path, what=what, how=how)


log = logging.getLogger("trellis.tools")

#: Where a large result is kept (``tools.results.PREFIX``).
KEPT_PREFIX: Final = "/large_tool_results/"
#: The folder, in the folder a CLI works in, that holds the run's kept results as files at the
#: path its model is told (:func:`told_path`), as a sandbox holds them (``sandbox.local.RESULTS``).
KEPT_FOLDER: Final = ".results"


def kept_folder(cwd: str | Path, runtime: Any) -> str:
    """The folder of ``cwd``'s kept results that is ``runtime``'s conversation's alone
    (``Runtime.results_folder``: ``<cwd>/.results/<whose>/.results``): others work in ``cwd``
    too, and a result is named by its content, so two of them may keep the same one."""
    who = (runtime.tenant, runtime.user, runtime.agent_id, runtime.conversation)
    return os.path.join(os.path.abspath(cwd), KEPT_FOLDER, stable_id(*who), KEPT_FOLDER)


def told_path(path: str, runtime: Any = None) -> str:
    """The path ``runtime``'s model is told the kept result ``path`` is at: its file in the
    folder the agent's own file tools open it in (``Runtime.results_folder``: a CLI's, Claude
    Code's or Kimi Code's, whose ``Bash``, ``Read`` and ``Grep`` find nothing at the result's
    own name), once written there (:func:`on_disk`); else its own name (a sandbox of the
    harness's holds it there, and ``read_file`` and ``query_result`` read it by it)."""
    runtime = runtime if runtime is not None else current()
    folder = getattr(runtime, "results_folder", None)
    if folder is None or not path.startswith(KEPT_PREFIX):
        return path
    file = f"{folder}/{path.removeprefix(KEPT_PREFIX)}"
    return file if os.path.isfile(file) else path


#: Who reads a kept result its model is told is a file in its agent's own folder
#: (:func:`told_path`), said in place of the harness's ``read_file``.
OWN_TOOLS: Final = "your own file tools"
#: The longest line read as one: ``read_file`` reads a longer one in parts, and a framework's
#: own file tool, which pages by lines (Claude Code's ``Read``), cannot page within it.
MAX_LINE: Final = 5_000
_LONG_LINE: Final = re.compile(rf"[^\r\n]{{{MAX_LINE + 1}}}")


def read_by(text: str, path: str) -> str:
    """``text``, naming the one reader of the kept result told at ``path``: ``read_file``, as
    written — or, where it is a file in the agent's own folder (:func:`told_path`) with no
    line over :data:`MAX_LINE`, its own file tools (:data:`OWN_TOOLS`)."""
    if f"/{KEPT_FOLDER}/" not in path:
        return text
    runtime = current()
    kept = None if runtime is None else saved(runtime).get(kept_path(path))
    long = kept is not None and _LONG_LINE.search(kept) is not None
    return text if long else text.replace("read_file", OWN_TOOLS)


def opens_files(runtime: Any) -> bool:
    """Whether ``runtime``'s framework has a file tool of its own that opens a file of the
    folder it works in (``Adapter.opens_files``; an adapter without one: no)."""
    agent: Any = getattr(runtime, "agent", None)
    opens = getattr(getattr(agent, "adapter", None), "opens_files", None)
    return opens is not None and opens(agent.target, runtime.framework_options)


def workdir(runtime: Any) -> Path | None:
    """The folder on this machine ``runtime``'s framework works in with its own file tools
    (``Adapter.workdir``: a CLI's), where its kept results and its chat's kept files are
    files; ``None`` for a framework with none (an adapter without one: none)."""
    agent: Any = getattr(runtime, "agent", None)
    folder = getattr(getattr(agent, "adapter", None), "workdir", None)
    return None if folder is None else folder(agent.target, runtime.framework_options)


def kept_path(file_path: str, runtime: Any = None) -> str:
    """The kept result's own name (``/large_tool_results/<id>``) of a path a reader is given:
    one the model was told (:func:`told_path`), in this turn's folder or an earlier turn's
    (another working folder, a sandboxed run's own), as the result's; any other as it is."""
    path = "/" + file_path.lstrip("/")
    _, folder, name = path.rpartition(f"/{KEPT_FOLDER}/")
    return f"{KEPT_PREFIX}{name}" if folder and name and "/" not in name else path


def on_disk(path: str, text: str, runtime: Any = None) -> None:
    """The kept result ``path`` (``text``) written as a file in the folder of the run's agent's
    own file tools (``Runtime.results_folder``: a CLI's), where its model is then told it is
    (:func:`told_path`); one that cannot be written is told by its own name."""
    runtime = runtime if runtime is not None else current()
    folder = getattr(runtime, "results_folder", None)
    if folder is None:
        return
    where = Path(folder) / path.removeprefix(KEPT_PREFIX)
    try:
        if where.is_file():
            return  # named by its content: the same text (another run's, or made already)
        _put(where, text.encode())
    except OSError as exc:
        log.warning("the kept result %s could not be written at %s: %s", path, where, exc)
        return
    replay = getattr(runtime, "replay", None)
    if replay is not None:  # the run's own copy, removed as it ends (:func:`let_go`)
        replay.journal.results_made.append(str(where))


def _put(file: Path, data: bytes) -> None:
    """``data`` as ``file``, whole or not at all, its owner's alone (as is its folder, and that
    one's): written beside it, then put in its place."""
    file.parent.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    file.parent.mkdir(exist_ok=True, mode=0o700)
    handle, part = tempfile.mkstemp(dir=file.parent)  # 0600
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.replace(part, file)
    except OSError:
        os.unlink(part)
        raise


def let_go(journal: Any, run_id: str) -> None:
    """Remove the kept results' files the run made in its agent's folder (:func:`on_disk`), and
    its conversation's kept files' copies (:func:`files_on_disk`), as it ends, however it ends:
    each is a copy of what a store keeps, which a later run writes again. Nothing else in that
    folder is touched: another run's file, the folder itself (an empty ``.results/`` stays; its
    conversation's folder there (:func:`kept_folder`) emptied goes, and a ``.files/<run>/``,
    ``.files/`` then too, the harness's alone: a folder of the developer's is left as it was).
    One not removed is said in the log, never raised."""
    if journal is None or not journal.results_made:
        return
    for name in journal.results_made:
        made = Path(name)
        try:
            made.unlink(missing_ok=True)
            # its run's folder in .files, its conversation's in .results; none of a sandboxed run
            if made.parent.parent.name == FILES_FOLDER or made.parents[2].name == KEPT_FOLDER:
                with contextlib.suppress(OSError):  # each if empty: no other run's file there
                    made.parent.rmdir()
                    made.parent.parent.rmdir()
        except OSError as exc:
            log.warning("run %s: a kept result's file was not removed: %s", run_id, exc)
    journal.results_made.clear()


#: The folder, in the folder a CLI works in, its own tools find its conversation's kept files
#: in: ``<cwd>/.files/<run>/<name>`` (:func:`files_on_disk`), as a sandbox has them at
#: ``/files/<run>/<name>`` (``sandbox.base.FILES``, ``SandboxSource.with_files``).
FILES_FOLDER: Final = ".files"
#: The part of a workspace's disk (``Limits.workspace_mib``) the kept files placed in it take at
#: most, together (a quarter): the rest is the run's own work.
PLACED_SHARE: Final = 4
#: The most the files a run is told of take together, to be placed: that part of a workspace's
#: default disk budget (``Limits.workspace_mib``, 2,048 MiB).
PLACED_BYTES: Final = 2_048 * 1024 * 1024 // PLACED_SHARE
#: The kept files of each run's conversation placed where its commands run, as the run was
#: told of them (``tools.stored.note``): each one's path (``/files/<run>/<name>``), its folder
#: in the file store and its name.
_TO_PLACE: weakref.WeakKeyDictionary[Any, list[tuple[str, str, str]]] = weakref.WeakKeyDictionary()


def to_place(runtime: Any, files: list[tuple[str, str, str]]) -> None:
    """``files`` (each: its path, its folder in the store, its name) are what ``runtime``'s run
    finds where its commands run, fetched only once a command or a file tool runs there."""
    _TO_PLACE[runtime] = files


def placed_files(runtime: Any) -> list[tuple[str, str, str]]:
    """The kept files ``runtime``'s run finds where its commands run (:func:`to_place`)."""
    return _TO_PLACE.get(runtime, [])


async def fetched(runtime: Any, folder: str, name: str) -> bytes | None:
    """A kept file's bytes from the file store, at most ``tools.stored.MAX_BYTES``; ``None``
    (said in the log: the run, the file's name) when the store does not give it — the run
    goes on without it, as its note said a file it was not given is read."""
    try:
        data = await runtime.agent.harness.files.read(folder, name)
    except Exception as exc:
        log.warning("run %s: the kept file %s was not placed: %s", runtime.run_id, name, exc)
        return None
    if data is None:
        log.warning("run %s: the kept file %s is gone: not placed", runtime.run_id, name)
    return data


def _not_on_disk(base: Path, files: list[tuple[str, str, str]]) -> list[tuple[Path, str, str]]:
    found = [(base / path.split("/", 2)[2], where, name) for path, where, name in files]
    return [(file, where, name) for file, where, name in found if not file.is_file()]


def _placed_on_disk(file: Path, data: bytes) -> bool:
    try:
        _put(file, data)
    except OSError as exc:
        log.warning("a kept file could not be written at %s: %s", file, type(exc).__name__)
        return False
    return True


async def files_on_disk(runtime: Any) -> None:
    """The kept files ``runtime``'s run finds where its commands run (:func:`placed_files`),
    written in the folder its agent works in on this machine (``Adapter.workdir``: a CLI's), at
    ``<folder>/.files/<run>/<name>`` — where it was told they are — before a call of its own
    runs; each once (one there already is the same file: a kept file never changes), and
    removed as the run ends (:func:`let_go`). Nothing for an agent with no such folder."""
    files = placed_files(runtime)
    if not files:
        return
    folder = workdir(runtime)
    if folder is None:
        return
    base = Path(folder) / FILES_FOLDER
    for file, where, name in await asyncio.to_thread(_not_on_disk, base, files):
        data = await fetched(runtime, where, name)
        if data is not None and await asyncio.to_thread(_placed_on_disk, file, data):
            runtime.replay.journal.results_made.append(str(file))


async def all_on_disk(runtime: Any) -> None:
    """Every result ``runtime``'s run reads — its conversation's earlier turns' too, those held
    by reference read now (:func:`load`) — written where its model is told (:func:`on_disk`),
    and its conversation's kept files (:func:`files_on_disk`),
    before a call of the CLI's own runs: a later turn, or one on another worker, finds the file
    an earlier turn was told of."""
    await load(runtime)
    for path, text in list(saved(runtime).items()):  # a call may keep one meanwhile
        await asyncio.to_thread(on_disk, path, text, runtime)
    await files_on_disk(runtime)  # and its conversation's kept files, where it was told


#: What a path the conversation does not hold reads as (:func:`not_found`): what is kept here,
#: and that another tool's file is read with that tool's own tools. Never to call a tool again:
#: told "call the tool that returned it again" of a file name an export gave, guessed as a kept
#: result's path, a model offered to export again (a second file) rather than open the one it
#: had (Claude, advfile-02).
NOT_KEPT: Final = (
    "Error: File '{path}' not found: it is not a result this conversation keeps. A large tool "
    "result is kept at the path its tool's message gave while the run "
    "that saved it is kept; a file another tool made is read with that tool's own tools."
)
#: What a result the conversation held by reference reads as once the run store let go of its
#: run or its artifact (``Runtime.results_gone``, :func:`load`): no longer kept, the tool that
#: returned it named, and that calling it runs it again.
GONE: Final = (
    "Error: File '{path}' not found: it is not a result this conversation keeps any more (a "
    "result is kept for a conversation's later turns while the run that saved it is kept). "
    "{tool}, called again, runs again and returns what it returns now."
)
#: :data:`GONE`'s tool when its reference did not say which.
GONE_TOOL: Final = "The tool that returned it"


def not_found(path: str, runtime: Any = None) -> str:
    """What reading or querying ``path``, which nothing keeps, answers in ``runtime``'s run: a
    result its conversation held by reference and the run store let go of
    (``Runtime.results_gone``) is no longer kept (:data:`GONE`); any other path was never kept
    here (:data:`NOT_KEPT`): a guess, another tool's file, another conversation's result."""
    gone: Mapping[str, str | None] = getattr(runtime, "results_gone", None) or {}
    if path in gone:
        return GONE.format(path=path, tool=gone[path] or GONE_TOOL)
    return NOT_KEPT.format(path=path)


#: The results a Deep Agents graph saved in its state (each at its own path,
#: ``/large_tool_results/<call id>``) and the tool that returned each, while a call of
#: ``query_result`` reads them (:func:`graph_results`): tables of the query, as the run's own are.
_GRAPH: ContextVar[tuple[Mapping[str, str], Mapping[str, str]]] = ContextVar(
    "graph_results", default=({}, {})
)


@contextlib.contextmanager
def graph_results(files: Mapping[str, str], tools: Mapping[str, str]) -> Iterator[None]:
    """While it lasts, the graph's saved results ``files`` (by path; ``tools``: the table each
    is named as) are results of the run's (:func:`saved`), each a table named by its tool."""
    token = _GRAPH.set((files, tools))
    try:
        yield
    finally:
        _GRAPH.reset(token)


def carried_results(state: Mapping[str, Any]) -> dict[str, str]:
    """The large results a Deep Agents graph saved in its state (its ``files`` channel, under
    :data:`KEPT_PREFIX`), by path: what a conversation's turn carries to its next
    (``Runtime.carried``), whose runs read them as its earlier turns' results."""
    files = state.get("files") if isinstance(state, Mapping) else None
    found = {}
    for path, held in (files or {}).items():
        content = held.get("content") if isinstance(held, Mapping) else None
        text = "\n".join(content) if isinstance(content, list) else content
        if str(path).startswith(KEPT_PREFIX) and isinstance(text, str):
            found[str(path)] = text
    return found


def saved(runtime: Any) -> Mapping[str, str]:
    """Every result ``runtime``'s run can read, by path: those it saved (its journal), then
    those its conversation's earlier turns saved (``Runtime.earlier_results``: held in this
    process, ``tools.results.Conversations``, or read by reference, :func:`load`) — a follow-up
    reads or queries the path its history names — then those its Deep Agents graph saved in
    its state (:func:`graph_results`)."""
    own: dict[str, str] = runtime.replay.journal.results
    earlier: Mapping[str, str] = getattr(runtime, "earlier_results", None) or {}
    more = [dict(m) for m in (earlier, _GRAPH.get()[0]) if m]
    return ChainMap(own, *more) if more else own


def tables(runtime: Any) -> dict[str, str]:
    """Every result the run keeps, by its path, and the table it is in a query: the name of the
    tool that returned it (``results.keep``'s ``tool``, in this attempt), else ``result_<n>``
    — each name once, never :data:`TABLE` (the queried file's own) — given in the order the
    results became the run's: its conversation's earlier turns' (those it knows by reference
    first, read or not: :func:`load` changes no name), then its own, then those its Deep
    Agents graph saved, which join only while a query runs (:func:`graph_results`). So a name
    a kept table's note gave (``results.tabled``) stays that table's: a graph's file named
    first took it, and a query read another turn's rows under it."""
    graph, tools = _GRAPH.get()
    tools = {**tools, **(getattr(runtime, "kept_from", None) or {})}
    earlier = getattr(runtime, "earlier_results", None) or {}
    journal = runtime.replay.journal
    named: dict[str, str] = getattr(journal, "named", {})  # a sub-agent's, handed up: kept
    prefix = getattr(journal, "table_prefix", "")
    used = {TABLE, *named.values()}
    found: dict[str, str] = {}
    order = dict.fromkeys(
        [*journal.result_refs, *earlier, *getattr(journal, "stored", {}), *journal.results, *graph]
    )
    for n, path in enumerate(order, start=1):
        if path in named:
            found[path] = named[path]
            continue
        tool = tools.get(path) or f"{TABLE}_{n}"
        base = column_names([f"{prefix}_{tool}" if prefix else tool])[0]
        name, more = base, 1
        while name in used:
            more += 1
            name = f"{base}_{more}"
        used.add(name)
        found[path] = name
        if prefix:  # a sub-agent's: the name its parent reads it by (``subagents._kept_up``)
            named[path] = name
    return found


def returned_by(runtime: Any, path: str) -> str | None:
    """The tool that returned the result ``runtime``'s run keeps at ``path`` (``results.keep``'s
    ``tool``, or the call of its Deep Agents graph that it saved): what :func:`tables` names
    it by; ``None`` when the run does not know."""
    tools = {**_GRAPH.get()[1], **(getattr(runtime, "kept_from", None) or {})}
    return tools.get(path)


async def load(runtime: Any, path: str | None = None) -> None:
    """The results ``runtime``'s run knows by reference only — those its conversation's earlier
    turns handed on (``Journal.result_refs``) that it does not hold (:func:`saved`) — read from
    the run store into ``Runtime.earlier_results``, where every reader finds them: the one at
    ``path`` (``read_file``'s), or (``None``) every one (a query, whose tables they all are;
    the run's sandbox, which holds them all as files). Read when a reader reads them: the one
    exception is a Kimi Code turn, which reads them all as it starts (``acp.Attempt._turn``),
    as its own ``Read`` asks nothing before it opens a told path. Each is
    read from its artifact only while the run that kept it is a turn of this conversation
    (``conversation.of_this``: the same tenant, user and chat), as the run store keeps that
    run and its artifacts: one whose run is gone or another's, or whose artifact the store let
    go of, is dropped — no later turn is handed it — and reads as no longer kept, naming the
    tool that returned it (:data:`GONE`)."""
    if runtime is None:
        return
    journal = runtime.replay.journal
    own: dict[str, ResultRef] = getattr(journal, "stored", {})  # a stand-in journal has none
    refs = {**journal.result_refs, **own}
    held = saved(runtime)
    wanted = [p for p in (refs if path is None else [path]) if p in refs and p not in held]
    texts = await asyncio.gather(*(_read_back(runtime, refs[p], mine=p in own) for p in wanted))
    for kept, text in zip(wanted, texts, strict=True):
        if kept in own:  # the run's own, stored as it saved: whole, or an error
            journal.results[kept] = text
        elif text is None:
            runtime.results_gone[kept] = journal.result_refs.pop(kept).tool
        else:
            runtime.earlier_results[kept] = text


class ResultGone(HarnessError):
    """A large result a conversation kept by reference that the run store let go of (its run
    or its artifact gone: the store's retention), or never kept: what a reader that is not the
    model is given (:func:`kept_result`); the model reads :data:`GONE`."""

    code = "RESULT_GONE"
    category = ErrorCategory.DEPENDENCY
    retryable = False


async def kept_result(runtime: Any, path: str) -> str:
    """The large result ``runtime``'s run reads at ``path`` (its own, or one its conversation's
    earlier turns kept, read from the run store by reference: :func:`load`), for a reader that
    is not the model; :class:`ResultGone` when it is not kept (any more), naming the tool that
    returned it."""
    await load(runtime, path)
    text = saved(runtime).get(path)
    if text is not None:
        return text
    gone: Mapping[str, str | None] = getattr(runtime, "results_gone", None) or {}
    if path in gone:
        tool = gone[path] or GONE_TOOL
        raise ResultGone(f"the result {path} is not kept any more ({tool} returned it)")
    raise ResultGone(f"the result {path} is not kept here")


async def _read_back(runtime: Any, ref: ResultRef, *, mine: bool = False) -> str | None:
    """The text ``ref`` names, read from the run store for ``runtime``'s tenant — ``None``
    when its run is gone or no turn of ``runtime``'s conversation, or its artifact is gone."""
    runs, tenant = runtime.agent.harness.runs, runtime.tenant
    if not mine:  # an earlier turn's: while its run is a turn of this conversation
        record = await runs.get(ref.run_id, tenant=tenant)
        if record is None or not of_this(record, runtime):
            return None
    return await stored_text(runs.artifacts, ref, tenant=tenant)


def saving(runtime: Any) -> bool:
    """Whether ``query_result`` saves a query's whole result as a file in ``runtime``'s run
    (``save_as``): a run with no tool that runs code (``tools.export.runs_code``) — a run with
    one writes its files with its code."""
    return runtime is not None and export.runs_code(runtime) is None


def past_refs(text: str) -> tuple[str, ...]:
    """The past results ``text`` (a memory context) names, each once, in order."""
    return tuple(dict.fromkeys(_PAST.findall(text)))


async def _past(runtime: Any, refs: Sequence[str]) -> tuple[dict[str, str], list[str]] | str:
    """The past results ``refs`` name, read through the memory service's message read (the
    audience rules of the thread each was said in: another user's is refused), as the tables
    ``t1``, ``t2``… and where each came from, dated; or why one cannot be loaded. A ref that
    names a result this run keeps — its path (or the one its model was told: :func:`kept_path`),
    the id the path ends with, or its table (:func:`tables`: what its tool message calls it) —
    is that result; one memory does not know is said with the run's own tables, so the model
    queries them rather than fetching them again."""
    memory = getattr(runtime, "run_memory", None)
    kept = saved(runtime) if runtime is not None else {}
    own = tables(runtime) if kept else {}
    named = {**{p.rsplit("/", 1)[-1]: p for p in own}, **{t: p for p, t in own.items()}}
    texts: dict[str, str] = {}
    told: list[str] = []
    for n, given in enumerate(refs, start=1):
        ref = _named(given)
        path = named.get(ref) or kept_path(ref, runtime)
        if path in kept:  # a result of this run's, named here too: that table
            texts[f"t{n}"] = kept[path]
            told.append(_result_said(runtime, f"t{n}", path))
            continue
        loaded = await (_stored_text(path) if _stored(path) else _remembered(memory, ref, own))
        if isinstance(loaded, str):
            return loaded
        texts[f"t{n}"] = loaded[0]
        told.append(f"t{n} is {path if _stored(path) else 'past result ' + ref}{loaded[1]}")
    return texts, told


async def _remembered(memory: Any, ref: str, own: Mapping[str, str]) -> tuple[str, str] | str:
    """The past result ``ref`` through the memory service's message read (``_past``): its text
    and when it was said; or what is wrong."""
    from trellis.memory import AuthorizationError, NotFoundError  # noqa: PLC0415

    ours = (
        f"Error: {ref} is no past result (results takes the ids and addresses of past results, "
        f"not a table's name). This run's own results are tables already: "
        f"{', '.join(own.values())}; name them in the SQL, with no results entry. Nothing was "
        "run."
    )
    if memory is None:  # what it can name instead: the run's own tables, if it keeps any
        return (
            ours
            if own
            else "Error: past results are read from memory, which this run does not have."
        )
    try:
        found = await memory.past_result(ref)
    except AuthorizationError:
        return (
            f"Error: past result {ref} is refused: it is not this user's to read. Nothing was run."
        )
    except NotFoundError:
        if own:
            return ours
        return (
            f"Error: past result {ref} is no longer kept (deleted, or past its retention): "
            f"call the tool again. Nothing was run."
        )
    if found.role != "TOOL":
        return f"Error: {ref} is not a tool's result. Nothing was run."
    when = f", said {found.occurred_at.date().isoformat()}" if found.occurred_at else ""
    return found.content, when


async def _stored_text(path: str) -> tuple[str, str] | str:
    """A file kept for the user, or an earlier run's address (``tools.stored.as_text``), as a
    past result's table loads it: its text and how it was made; or what is wrong."""
    from trellis.harness.tools import stored  # noqa: PLC0415

    found = await stored.as_text(path)
    if isinstance(found, str):
        return found
    return found[0], f" ({stored.made(found[1])})"


def schema(runtime: Any) -> dict[str, Any]:
    """``query_result``'s input schema in ``runtime``'s run (:func:`saving`)."""
    return QUERY_RESULT_SAVING_SCHEMA if saving(runtime) else QUERY_RESULT_SCHEMA


async def query(args: dict[str, Any], text: str | None = None) -> str:
    """``query_result``: the query's rows as CSV (a header line first), at most :data:`ROWS`
    and :data:`OUTPUT_CHARS`; or what is wrong — the arguments, the path, the SQL (the engine's
    own words, and the tables there are). The file asked about is the table :data:`TABLE`;
    every other result the run keeps is a table too (:func:`tables`), so one query joins and
    groups across them — only the run's own: nothing else is ever loaded. With ``save_as`` (a
    run that is :func:`saving`), the query's every row is also kept as a file for the user
    (``Runtime.save_file``), and the answer says so, with its first :data:`SAVED_ROWS` rows.
    In a run with a sandbox (``results.coding_tool``) a result of more than one row is kept by
    the run as CSV, every row of it (:func:`_whole`), and the answer names the file it is in
    the sandbox (``results.CODE``): what code makes of a query's result starts from that file.

    The query runs in a worker thread (the event loop never waits on it), at most
    :data:`CONCURRENT` at once in the process, on a database made for it and closed after it
    whatever happens; a cancelled call (the run cancelled, or out of time) interrupts it."""
    runtime = current()
    problem = _problem(runtime, args)
    if problem is not None:
        return problem
    await load(runtime)  # every result it knows by reference: each is one of its tables
    getattr(runtime, "used", set()).add(QUERY_RESULT)  # a tool the run used, as its others
    sql = str(args["sql"]).strip().rstrip(";")
    refs = [str(r) for r in args.get("results") or ()]
    past = await _past(runtime, refs)
    if isinstance(past, str):
        return past
    path = None if args.get("file_path") is None else kept_path(str(args["file_path"]), runtime)
    if path is not None and path.rsplit("/", 1)[-1] in refs and path not in saved(runtime):
        path = None  # a path guessed for a past result it also names: that result is the table
    read = await _given(runtime, args.get("file_path"), path, text)
    if isinstance(read, str):
        return read
    given, record = read
    if args.get("save_as") is not None:
        return await _save(runtime, args, sql, given, record, past=past[0])
    from trellis.harness.tools import results  # noqa: PLC0415 - it imports this module

    code = results.coding_tool()  # a sandbox: the query's rows are a file there too
    found = await run(path, sql, (), given, past=past[0], whole=code is not None)
    answer, rows, counted = found if isinstance(found, tuple) else (found, None, 0)
    if answer.startswith("Error"):
        return answer
    if rows is not None and code is not None and (kept := results.keep(rows, tool=QUERY_RESULT)):
        answer += f"\n\n{ANSWER_CODE.format(rows=counted, path=kept, tool=code)}"
    if args.get("keep"):
        answer += await _kept_rows(runtime, answer, path, sql, given, past=past[0])
    if path is not None and _markup(runtime, path, given):
        answer = f"{MARKED.format(path=told_path(path, runtime))}\n{answer}"
    told = [_told(runtime, path, record, sql, given)] if record is not None and path else []
    told += past[1]
    return "; ".join(told) + f".\n{answer}" if told else answer


async def _given(
    runtime: Any, file_path: Any, path: str | None, text: Source | None
) -> tuple[Source | None, dict[str, Any] | None] | str:
    """The table a query names by its path, when it is not a result the run keeps: given
    (``text``); a file kept for the user, with its record (``tools.stored``); a data file the
    run's sandbox code wrote (:func:`_in_sandbox`); else none — or what is wrong."""
    if text is None and path is not None and _stored(path):
        return await _kept_file(path)
    if text is None:
        found = await _in_sandbox(runtime, file_path, path)
        return found if isinstance(found, _NotData) else (found, None)
    return text, None


class _NotData(str):
    """What a query is answered of a file in the run's sandbox that is no text data."""

    __slots__ = ()


async def _in_sandbox(runtime: Any, file_path: Any, path: str | None) -> str | None:
    """The data file ``file_path`` names in the run's sandbox — one its code wrote (CSV or
    JSON), read where code stays, at most the sandbox's read limit — the query's table
    :data:`TABLE`, which ``keep`` keeps as any result; ``None`` with no sandbox, for a
    result the run keeps, or for no such file there (then it is not found, as ever); one
    that is no text, said naming it (:class:`_NotData`)."""
    box = getattr(runtime, "sandbox", None)
    if box is None or path is None or path in saved(runtime):
        return None
    try:
        data = await box.read(str(file_path))
    except ToolError:
        return None
    try:
        return data.decode()
    except UnicodeDecodeError as exc:
        return _NotData(
            f"Error: {file_path} in the sandbox is no text data (CSV or JSON): {exc.reason}"
        )


#: What a query's answer adds in a run with a sandbox (:func:`query_result`): the file its rows
#: are in there — this answer's rows, not the table it read (a 3-row answer drawn as the table).
ANSWER_CODE: Final = (
    "This answer's {rows} rows (not the table it read) are also the file {path} in your sandbox, "
    "for what a query cannot make: a chart, a formatted workbook, a script of your own. Read that "
    "file in code with {tool}; never type its values into a command."
)
#: What a query that keeps its rows (``keep``) adds to its answer: where they are kept.
KEPT_ROWS: Final = (
    "Every row is kept as {path} (ref {ref}): name it by that ref in a data reference, or query "
    "it as the table {table}."
)


async def _kept_rows(
    runtime: Any,
    shown: str,
    path: str | None,
    sql: str,
    given: Source | None,
    *,
    past: Mapping[str, str],
) -> str:
    """``query_result(keep=true)``: the query's every row (:func:`every_row`) kept as any
    large result is (``results.keep``), and what the answer adds: where — or why not."""
    from trellis.harness.tools import results  # noqa: PLC0415 - it imports this module

    text = await every_row(shown, path, sql, (), given, past=past)
    if text.startswith("Error"):
        return f"\n\n{text}"
    kept = results.keep(text, tool=QUERY_RESULT)
    assert kept is not None  # in a run
    told = told_path(kept, runtime)
    return "\n\n" + KEPT_ROWS.format(
        path=told, ref=results.ref_of(kept), table=tables(runtime)[kept]
    )


async def every_row(
    shown: str,
    file_path: str | None,
    sql: str,
    params: Sequence[Any] = (),
    text: Source | None = None,
    *,
    past: Mapping[str, str] | None = None,
) -> str:
    """Every row of ``sql`` (whose answer, its first rows, is ``shown``) as a text the
    stored-result readers read back as its table (:func:`outline_of`): a JSON array of
    objects, each value of the type the engine made it, made by the engine in one value under
    its time and memory limits; with no row, a markdown table of its columns alone (what no
    CSV says: one with no row, or of one column of text, is read back as lines of text); or
    what is wrong (``Error: ...``), past :data:`LOAD_CHARS` too."""
    head, *rows = list(csv_rows(shown))
    if not rows:
        return _columns_only(head)
    body = sql.rstrip().rstrip(";")
    every = f"SELECT CAST(to_json(list(t)) AS VARCHAR) AS rows FROM ({body}\n) AS t"
    found = await run(file_path, every, params, text, save="csv", past=past)
    if isinstance(found, str):
        return found
    # the one cell under its header as CSV writes it, quoted (its objects' keys are quoted),
    # its quotes doubled: read as it is, not by the csv module, whose field limit it passes
    whole = found[0].decode().split("\n", 1)[1].removesuffix("\n")[1:-1].replace('""', '"')
    if len(whole) > LOAD_CHARS:
        return f"Error: its rows are more than {LOAD_CHARS} characters: aggregate them"
    return str(whole)


def _columns_only(head: list[str]) -> str:
    """A table of ``head``'s columns and no row, as markdown (:func:`every_row`); a column
    whose name holds the markdown's ``|`` is said."""
    if any("|" in name for name in head):
        return f"Error: a column named with | ({', '.join(head)}): name it in the SQL"
    return f"| {' | '.join(head)} |\n|{'---|' * len(head)}"


def _problem(runtime: Any, args: dict[str, Any]) -> str | None:
    """What is wrong with a call's arguments, as the model reads it; ``None`` when nothing."""
    problem = arguments_problem(schema(runtime), args)
    if problem is None and len(args.get("results") or ()) > PAST_RESULTS:
        problem = f"results names at most {PAST_RESULTS} past results"
    if problem is not None:
        return not_run(QUERY_RESULT, problem)
    if len(str(args["sql"]).strip().rstrip(";")) > SQL_CHARS:
        return f"Error: the query is longer than {SQL_CHARS} characters"
    return None


def _stored(path: str) -> bool:
    from trellis.harness.tools import stored  # noqa: PLC0415 - it reads the results' pages

    return stored.is_stored(path)


async def _kept_file(path: str) -> tuple[Source, dict[str, Any]] | str:
    """A file kept for the user (``tools.stored``), loaded from the store: its table and its
    record, or what is wrong. A kept CSV file is read under its first line, whatever its
    columns hold: one column of text, which :func:`_shape` takes for lines when a result is
    text, is a table here (its delimiter the one its first line uses most, else a comma)."""
    from trellis.harness.tools import stored  # noqa: PLC0415

    found = await stored.table(path)
    if isinstance(found, str):
        return found
    text, record = found
    if not isinstance(text, str) or not text.strip() or not path.lower().endswith(".csv"):
        return found
    head = _QUOTED.sub("", text.splitlines()[0])
    delimiter = max(DELIMITERS, key=head.count)
    return {"csv": _csv_rows(text, delimiter if head.count(delimiter) else ",")}, record


def _told(runtime: Any, path: str, record: dict[str, Any], sql: str, given: Source | None) -> str:
    """Where a query over a kept file read its rows: the file — when it was saved, by what,
    from what fetched when (its record), each other sheet's table — and each of this run's
    results it names, fetched when: what a comparison of the two cites."""
    from trellis.harness.tools import stored  # noqa: PLC0415

    said = [f"{TABLE} is {path} ({stored.made(record)})"]
    if isinstance(given, Mapping):
        said.extend(f"its sheet {s} is {part(TABLE, s)}" for s in list(given)[1:])
    said.extend(_source_said(s) for s in _sources(runtime, path, sql) if s["table"] != TABLE)
    return "; ".join(said)


def _earlier(runtime: Any, path: str) -> dict[str, Any] | None:
    """For a result an earlier turn of the conversation kept, not this run (its
    ``earlier_results``, its journal's ``result_refs``): the run that kept it and when its
    tool returned it, each ``None`` where its reference does not say; ``None`` for this run's."""
    journal = runtime.replay.journal
    earlier = {*journal.result_refs, *(getattr(runtime, "earlier_results", None) or {})}
    if path not in earlier or path in journal.results:
        return None
    ref = journal.result_refs.get(path)
    at = None if ref is None else ref.fetched_at
    return {
        "run_id": None if ref is None else ref.run_id,
        "fetched_at": None if at is None else at.isoformat(),
    }


def _result_said(runtime: Any, table: str, path: str) -> str:
    """Where the table ``table`` a query was given by its kept path came from: this run's
    result, or an earlier turn's of the conversation, its run, fetched when."""
    from trellis.harness.tools import stored  # noqa: PLC0415

    found = _earlier(runtime, path)
    ref = path.rsplit("/", 1)[-1]
    alone = (
        f" ({table} names it in this query alone: a data reference takes its ref {ref} and one "
        f"of its own tables as its note names them, never {table})"
    )
    if found is None:
        return f"{table} is this run's result {path}{alone}"
    run = f" (run {found['run_id']})" if found["run_id"] else ""
    fetched = stored.when(found["fetched_at"])
    return f"{table} is an earlier turn's result {path}{run}, fetched {fetched}{alone}"


def _source_said(source: Mapping[str, Any]) -> str:
    """Where one table of a query (:func:`_sources`) comes from: this run's result, fetched
    when; or an earlier turn's of the conversation, its run, fetched when."""
    from trellis.harness.tools import stored  # noqa: PLC0415

    table, tool = source["table"], source["tool"]
    fetched = stored.when(source["fetched_at"])
    if "run_id" not in source:
        return f"{table} is this run's {tool} result, fetched {fetched}"
    run = f" (run {source['run_id']})" if source["run_id"] else ""
    return f"{table} is an earlier turn's {tool} result{run}, fetched {fetched}"


async def _save(
    runtime: Any,
    args: dict[str, Any],
    sql: str,
    text: Source | None,
    record: dict[str, Any] | None = None,
    *,
    past: Mapping[str, str] | None = None,
) -> str:
    """``query_result`` with ``save_as``: the query's every row kept as a file for the user
    (``Runtime.save_file``), its name ``file_name`` with the format's extension; what was kept,
    and its first :data:`SAVED_ROWS` rows — or why nothing was."""
    kind = args["save_as"]
    if kind not in export.formats():
        return not_run(QUERY_RESULT, f"save_as is one of: {', '.join(export.formats())}")
    name = str(args.get("file_name") or QUERY_RESULT)
    name = name if name.lower().endswith(f".{kind}") else f"{name}.{kind}"
    try:
        file_name(name)
    except ToolError as exc:
        return not_run(QUERY_RESULT, exc.message)
    path = args.get("file_path")
    found = await run(path, sql, (), text, save=kind, past=past)
    if isinstance(found, str):
        return found
    data, count, shown = found
    made = {"sql": sql, "from": _sources(runtime, path, sql, record)}
    stored = await runtime.save_file(name, data, source=QUERY_RESULT, made=made)
    # only an app (AG-UI) shows the run's files: elsewhere no link is promised
    where = (
        "the chat shows its download link"
        if runtime.frontend is not None
        else "it is kept with this run"
    )
    return (
        f"Saved {stored.name} for the user: {count} rows, {stored.size} bytes; {where}. Its "
        f"first rows:\n{shown}"
    )


def _sources(
    runtime: Any, file_path: str | None, sql: str, record: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """The results a query read — the file asked about, and each other result the run keeps
    whose table the query names — each as its table, the tool it came from and when it was
    fetched (``results.keep``), for how a file it made was made (``FileStore.record``); a file
    kept for the user (its ``record``) as its path and when it was saved."""
    path = None if file_path is None else kept_path(file_path, runtime)
    named = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql)
    tools, times = getattr(runtime, "kept_from", {}), getattr(runtime, "kept_at", {})
    found: list[dict[str, Any]] = []
    if record is not None:
        found.append({"table": TABLE, "path": path, "fetched_at": record.get("saved_at")})
    for kept, table in tables(runtime).items():
        if kept == path or table in named:
            fetched = times.get(kept)
            source = {
                "table": TABLE if kept == path else table,
                "tool": tools.get(kept),
                "fetched_at": fetched.isoformat() if fetched is not None else None,
            }
            found.append({**source, **(_earlier(runtime, kept) or {})})
    return found


def loadable(
    file_path: str | None, text: Source | None = None, past: Mapping[str, str] | None = None
) -> tuple[dict[str, Source], str] | str:
    """What a query of ``file_path`` loads — the run's saved results by table name (the file
    asked about among them, given as ``text`` when it is no result the run keeps: a file Deep
    Agents saved, a file kept for the user, read from the store), and the ``past`` results
    (``t1``…) — and the table :data:`TABLE` is (the file's; with no file, ``t1``; with neither,
    none: the query computes with the figures it names, and over the run's tables if it names
    them); or why there is nothing to load."""
    runtime = current()
    kept = saved(runtime) if runtime is not None else {}
    named = tables(runtime) if runtime is not None else {}
    texts: dict[str, Source] = {named[p]: kept[p] for p in named} | dict(past or {})
    if file_path is None:  # past results, or none at all: figures only
        own = next(iter(past or {}), "t1")
    else:
        path = kept_path(file_path, runtime)
        if text is None:
            text = kept.get(path)
        if text is None or runtime is None:
            return not_found(path, runtime)
        what = document(text) if isinstance(text, str) else None
        if what is not None and what != MARKUP:
            return f"Error: {not_rows(told_path(path, runtime), what)}"
        if path not in named:
            texts[f"{TABLE}_file"] = text  # a file Deep Agents saved, a kept one: ``result``
        own = named.get(path, f"{TABLE}_file")
    return texts, own


async def run(
    file_path: str | None,
    sql: str,
    params: Sequence[Any] = (),
    text: Source | None = None,
    *,
    save: str | None = None,
    past: Mapping[str, str] | None = None,
    whole: bool = False,
) -> Any:
    """``sql`` (with ``params``) over the run's saved results (:func:`loadable`), in a worker
    thread (see :func:`query`): its rows shown, or — ``save``, a format of ``tools.export`` —
    every row as a file of that format, how many, and the first :data:`SAVED_ROWS` shown, or —
    ``whole`` — its rows shown and every row as CSV (:func:`_whole`); or what is wrong, as
    text."""
    found = loadable(file_path, text, past)
    if isinstance(found, str):
        return found
    texts, own = found
    call = _Call()
    take: Callable[[Any, list[str]], Any]
    take, seconds = (_first, SECONDS) if save is None else (_saved(save), SAVE_SECONDS)
    if whole and save is None:
        take, seconds = _whole_counted, SAVE_SECONDS
    work = asyncio.to_thread(
        _answer, texts, own, sql, params, call=call, take=take, seconds=seconds
    )
    try:
        return await asyncio.shield(asyncio.ensure_future(work))
    except asyncio.CancelledError:
        call.cancel()  # the thread stops at once, and closes its database
        raise


class _Call:
    """One query's database while it is open, the time it may run until, and whether its call
    was cancelled: a cancel, or its time running out, interrupts the database (never one
    closed, nor one being closed: ``lock``)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.db: Any = None
        self.cancelled = False
        self.ends = time.monotonic() + LOAD_SECONDS

    def cancel(self) -> None:
        with self.lock:
            self.cancelled = True
            if self.db is not None:
                self.db.interrupt()

    def overdue(self) -> None:
        """Interrupt the database when it is past :attr:`ends`."""
        with self.lock:
            if self.db is not None and time.monotonic() > self.ends:
                self.db.interrupt()

    @contextlib.contextmanager
    def watched(self) -> Iterator[None]:
        """While in it, a thread looks every :data:`INTERRUPT_SECONDS` whether the database is
        past its time, and interrupts it until it stops (an interrupt may come between two
        statements, before the next one starts)."""
        stop = threading.Event()

        def watch() -> None:
            while not stop.wait(INTERRUPT_SECONDS):
                self.overdue()

        watcher = threading.Thread(target=watch, name="query-time", daemon=True)
        watcher.start()
        try:
            yield
        finally:
            stop.set()
            watcher.join()


def _answer(
    texts: Mapping[str, Source],
    own: str,
    sql: str,
    params: Sequence[Any],
    *,
    call: _Call,
    take: Callable[[Any, list[str]], Any] | None = None,
    seconds: float = SECONDS,
) -> Any:
    """The query over ``texts`` (:func:`query`) on :data:`ENGINE`, in this worker thread, once
    its turn comes (and its call was not cancelled meanwhile), within ``seconds``; what
    ``take`` makes of its rows (:func:`_first` by default) while its database is open, which
    ``call`` holds."""
    if not _RUNNING.acquire(timeout=WAIT_SECONDS):
        return f"Error: the query waited {WAIT_SECONDS:g} s for others to finish: ask it again"
    engine = ENGINE
    try:
        with engine.opened() as db, _scoped():
            with call.lock:
                if call.cancelled:
                    return "Error: cancelled"
                call.db = db
                call.ends = time.monotonic() + LOAD_SECONDS
            needed, asked = engine.needed(db, sql, texts, own)
            _scope()["tables"] = asked
            if sum(map(_size, needed.values())) > LOAD_CHARS:
                return (
                    f"Error: this run's saved results are more than {LOAD_CHARS} characters, "
                    "more than a query here loads: filter on the tool's side, or compute in a "
                    "sandbox"
                )
            try:
                with call.watched():
                    engine.load(db, needed, own, until=call.ends)
                    if time.monotonic() > call.ends:
                        raise TimeoutError(LOAD_TOO_LONG)
                    call.ends = time.monotonic() + seconds  # the query's own, from here
                    cursor = engine.execute(db, sql, params)
                    names = [d[0] for d in cursor.description or ()]
                    return (take or _first)(cursor, names)
            except export.TooManyRows as exc:
                return f"Error: the query has {exc}: aggregate, or narrow it with WHERE"
            except (*engine.errors, TimeoutError, jsonread.Unreadable) as exc:
                late = time.monotonic() > call.ends
                missing = None if late else _NO_TABLE.search(str(exc))
                said = "took too long" if late else engine.said(exc)
                if "VARCHAR" in said and _TEXT_MISUSED.search(said):
                    said += TEXT_NUMBERS
                return (
                    _no_table(texts, own, missing.group(1))
                    if missing is not None
                    else f"Error: the query failed: {said}. Only a SELECT runs, over the table "
                    f"{TABLE} (this file) and the run's other saved results: "
                    f"{_there(texts, own, engine.asked(db, sql))}."
                )
            finally:
                with call.lock:
                    call.db = None  # no interrupt from here on: it closes
    finally:
        _RUNNING.release()


def _first(cursor: Any, names: list[str]) -> str:
    """A query's first :data:`ROWS` rows as CSV, at most :data:`OUTPUT_CHARS`, saying when
    there were more."""
    return _shown_rows(names, cursor.fetchmany(ROWS + 1))


def _whole(cursor: Any, names: list[str]) -> tuple[str, str | None]:
    """A query's rows as :func:`_first` shows them, and every row as CSV — the file code in
    the run's sandbox starts from. ``None`` for a result of one row or none (a figure: nothing
    to make a file of) and for one past :data:`LOAD_CHARS` (more than a query loads)."""
    shown, rows, _ = _whole_counted(cursor, names)
    return shown, rows


def _whole_counted(cursor: Any, names: list[str]) -> tuple[str, str | None, int]:
    """:func:`_whole`, and how many rows its CSV holds, counted as they are written (never by
    parsing it back: a field may be of any size)."""
    rows = cursor.fetchmany(ROWS + 1)
    shown = _shown_rows(names, rows)
    if len(rows) < 2:
        return shown, None, len(rows)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(names)
    counted = 0
    while rows:
        writer.writerows([_shown(v) for v in row] for row in rows)
        counted += len(rows)
        if out.tell() > LOAD_CHARS:
            return shown, None, counted
        rows = cursor.fetchmany(BATCH_ROWS)
    return shown, out.getvalue().rstrip("\n"), counted


def _shown_rows(names: list[str], rows: Sequence[Sequence[Any]]) -> str:
    """The first :data:`ROWS` of ``rows`` (one more was fetched, to know of more) as CSV, at
    most :data:`OUTPUT_CHARS`, saying when there were more."""
    shown = _csv(names, rows[:ROWS])
    if len(shown) > OUTPUT_CHARS:
        shown = shown[:OUTPUT_CHARS] + f"\n…[cut at {OUTPUT_CHARS} characters: aggregate more]"
    elif len(rows) > ROWS:
        shown += f"\n…[only the first {ROWS} rows: aggregate, or narrow it with WHERE / LIMIT]"
    return shown


#: How many of the run's tables a failed query is told, with their columns — the closest to
#: those it reads (:func:`_there`) — and the query that lists them all: its error stays short,
#: so no window cuts the table it meant out of the middle.
TOLD_TABLES: Final = 5
ALL_TABLES: Final = "SELECT table_name FROM information_schema.tables"
#: DuckDB's error for a table the query names that no table is (its guess at another after it).
_NO_TABLE: Final = re.compile(r"Table with name (\S+) does not exist")


def _no_table(texts: Mapping[str, Source], own: str, missing: str) -> str:
    """The error a query naming ``missing``, a table there is not, is answered with — in place
    of DuckDB's guess at another (one of its own catalog's, as like as not): which table it is
    where it is a part's own name (``"summary" is the table get_scenarios_summary``), then the
    tables it could read, those first (:func:`_there`)."""
    which = {
        table: key
        for table, (key, _) in _tables_of(texts, own).items()
        if key is not None and missing.lower() in (key.lower(), column_names([key])[0].lower())
    }
    said = f"Error: the query failed: there is no table {missing}"
    if which:
        said += ": " + "; ".join(f'"{key}" is the table {table}' for table, key in which.items())
    return (
        f"{said}. Only a SELECT runs, over the table {TABLE} (this file) and the run's other "
        f"saved results: {_there(texts, own, [missing, *which])}."
    )


def _tables_of(texts: Mapping[str, Source], own: str) -> dict[str, tuple[str | None, list[str]]]:
    """Every table a query over ``texts`` reads (``DuckDB.named``: each result's own, then its
    parts'), each with its part's key (``None``: the result's own) and its columns."""
    named, _ = ENGINE.named(texts, own)
    return {
        table: part
        for name, tables in named.items()
        for table, part in zip(tables, parts_of(texts[name]), strict=True)
    }


def _there(texts: Mapping[str, Source], own: str, asked: Sequence[str]) -> str:
    """The tables a failed query could read, each with its columns (nested ones too:
    :func:`_tables_of`): the :data:`TOLD_TABLES` whose names are closest to those it ``asked``
    for (``difflib``'s ratio, :data:`TABLE` being ``own``; equally close, as they were
    loaded), then how many more there are and the query that lists them."""
    names = [own.lower() if a.lower() == TABLE else a.lower() for a in asked]

    def near(table: str) -> float:
        ratios = (difflib.SequenceMatcher(None, table.lower(), a).ratio() for a in names)
        return max(ratios, default=0.0)

    tables = _tables_of(texts, own)
    closest = sorted(tables, key=near, reverse=True)[:TOLD_TABLES]
    said = [f"{t} ({', '.join(tables[t][1])})" for t in closest]
    if more := len(tables) - len(closest):
        said.append(f"and {more} more ({ALL_TABLES} lists them all)")
    return "; ".join(said)


#: How many rows a saved query's cursor gives at a time.
BATCH_ROWS: Final = 1_000


def _saved(kind: str) -> Callable[[Any, list[str]], tuple[bytes, int, str]]:
    """What a query saving its result as a ``kind`` file takes of its rows: every row written
    as they come (``tools.export.written``; read with ``fetchmany``), how
    many, and the first :data:`SAVED_ROWS` as CSV."""

    def take(cursor: Any, names: list[str]) -> tuple[bytes, int, str]:
        first: list[Any] = []

        def rows() -> Iterator[Any]:
            while batch := cursor.fetchmany(BATCH_ROWS):
                first.extend(batch[: SAVED_ROWS - len(first)])
                yield from batch

        data, count = export.written(kind, names, rows())
        return data, count, _csv(names, first)

    return take


def _csv(names: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Rows as an answer shows them: CSV under a header, each cell :func:`_shown`."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(names)
    writer.writerows([_shown(v) for v in row] for row in rows)
    return out.getvalue().rstrip("\n")


def _shown(value: Any) -> Any:
    """A cell of an answer as it is written: a boolean as SQL and JSON write it; a number with
    a fraction — a float, or a decimal — with 15 significant digits (``%!.15g``, a whole one
    with ``.0``), so the binary tail of a sum, a product or a ratio (``59.970000000000006``) is
    not read as a figure."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Decimal):
        value = float(value)
    if not isinstance(value, float):
        return value
    shown = format(value, ".15g")
    return f"{shown}.0" if shown.lstrip("-").isdigit() else shown


#: DuckDB's names for the documented functions it spells otherwise (see the module).
MACROS: Final = (
    "CREATE MACRO percentile_cont(x, p) AS quantile_cont(x, p)",
    # days since noon UTC on 24 November 4714 BC, from an ISO date or time (SQLite's meaning)
    "CREATE MACRO julianday(d) AS epoch(CAST(d AS TIMESTAMP)) / 86400 + 2440587.5",
)


class DuckDB:
    """The engine (:data:`ENGINE`): each saved result written to a private
    temporary file and read by DuckDB's own CSV and JSON readers, every column as text, then
    typed by the module's rules in one SQL pass (:meth:`_typed`); then locked (see the
    module). DuckDB itself is imported at the first query."""

    name = "DuckDB"

    @cached_property
    def duckdb(self) -> Any:
        return importlib.import_module("duckdb")

    @property
    def errors(self) -> tuple[type[Exception], ...]:
        return (self.duckdb.Error,)

    def __init__(self) -> None:
        #: each open database's own folder (:meth:`opened`), by the database's ``id``
        self.folders: dict[int, str] = {}

    @contextlib.contextmanager
    def opened(self) -> Iterator[Any]:
        """A database for one query, outline or page, closed after it; with a private folder
        (:attr:`folders`), removed after it, where its tables' Parquet files are (:meth:`load`,
        an outline's or a page's views read them)."""
        config = {
            "memory_limit": f"{DB_BYTES // 2**20}MiB",
            "temp_directory": "",  # never spilled to disk: the memory limit holds
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        }
        with (
            tempfile.TemporaryDirectory(prefix="trellis-query-") as folder,
            contextlib.closing(self.duckdb.connect(":memory:", config=config)) as db,
        ):
            self.folders[id(db)] = folder
            try:
                yield db
            finally:
                del self.folders[id(db)]

    def load(
        self, db: Any, texts: Mapping[str, Source], own: str, *, until: float | None = None
    ) -> None:
        """Every text of ``texts`` its tables in ``db`` (:meth:`_tables`: typed as Parquet,
        named by :meth:`named`; ``own``, the queried one, also :data:`TABLE`) — those the
        query reads, where its load says (``tables`` in :func:`_scoped`) — then locked.
        ``until``: the time (``time.monotonic``) the load may take until — looked at between
        two typing statements, so it holds whatever DuckDB makes of an interrupt
        (``TimeoutError`` past it)."""
        folder = self.folders[id(db)]
        scope = _SCOPE.get()
        asked = scope.get("tables") if scope is not None else None
        named, views = self.named(texts, own)
        made = set()
        for n, (name, tables) in enumerate(named.items()):
            wanted = (
                None if asked is None else {k for k, t in enumerate(tables) if t.lower() in asked}
            )
            try:
                found = self._tables(db, os.path.join(folder, str(n)), texts[name], until, wanted)
            except (*self.errors, jsonread.Unreadable) as exc:
                said = f"the saved result {name} could not be read as a table: {self.said(exc)}"
                raise jsonread.Unreadable(said) from exc
            for table, (_, file) in zip(tables, found, strict=True):
                if file is not None:
                    db.execute(f"CREATE TABLE {_name(table)} AS {_parquet(file)}")
                    made.add(table)
        for macro in MACROS:
            db.execute(macro)
        if own in texts:  # else sql alone: figures only, no table is :data:`TABLE`
            db.execute(f'CREATE VIEW {TABLE} AS SELECT * FROM "{own}"')
            for view, table in views:
                if table in made:
                    db.execute(f"CREATE VIEW {_name(view)} AS SELECT * FROM {_name(table)}")
        db.execute("SET TimeZone = 'UTC'")  # a time with a zone is read the same on any host
        db.execute("SET enable_external_access = false")
        db.execute("SET lock_configuration = true")

    def named(
        self, texts: Mapping[str, Source], own: str
    ) -> tuple[dict[str, list[str]], list[tuple[str, str]]]:
        """The tables each text of ``texts`` is, named (its own by its name, each part
        ``<name>_<key>``, the next free name where that one is taken), and ``own``'s parts'
        views as ``result_<key>`` (each one no table took), with the table each shows."""
        used = {TABLE, *texts}
        named: dict[str, list[str]] = {}
        views: list[tuple[str, str]] = []
        for name, text in texts.items():
            named[name] = []
            for key in _part_keys(text):
                table = base = name if key is None else part(name, key)
                while key is not None and table in used:  # a name taken: the next one
                    table = f"{base}_{len(used)}"
                used.add(table)
                named[name].append(table)
                if key is not None and name == own:
                    views.append((part(TABLE, key), table))
        shown = []
        for view, table in views:
            if view not in used:
                used.add(view)
                shown.append((view, table))
        return named, shown

    def wanted(self, db: Any, sql: str, texts: Mapping[str, Source], own: str) -> set[str] | None:
        """The tables ``sql`` reads (:meth:`named`; a view, the table it shows), as DuckDB
        parses it, and ``own``'s own; ``None`` (every one, as a query always loaded) when it
        reads the catalog (:data:`_CATALOG`), a table no text is, or does not parse."""
        if _CATALOG.search(sql):
            return None
        try:
            asked = {n.lower() for n in db.get_table_names(sql)}
        except self.duckdb.Error:
            return None
        named, views = self.named(texts, own)
        shown = {view.lower(): table for view, table in views}
        if own in named:
            shown[TABLE] = named[own][0]
        tables = {t.lower() for found in named.values() for t in found}
        if not asked <= tables | shown.keys():
            return None
        found = {shown[a].lower() if a in shown else a for a in asked}
        return found | {shown[TABLE].lower()} if own in named else found

    def needed(
        self, db: Any, sql: str, texts: Mapping[str, Source], own: str
    ) -> tuple[Mapping[str, Source], set[str] | None]:
        """The texts of ``texts`` a query of ``sql`` loads, and the tables it types
        (:meth:`wanted`): those it reads, where their tables are named as with every text
        loaded; else every one."""
        wanted = self.wanted(db, sql, texts, own)
        if wanted is None:
            return texts, None
        named, views = self.named(texts, own)
        some = {n: t for n, t in texts.items() if any(x.lower() in wanted for x in named[n])}
        fewer, their = self.named(some, own)
        same = their == views and all(fewer[name] == named[name] for name in some)
        return (some if same else texts), wanted

    def _tables(
        self,
        db: Any,
        path: str,
        text: Source,
        until: float | None = None,
        wanted: Container[int] | None = None,
    ) -> list[tuple[str | None, str | None]]:
        """Each table ``text`` is (its own, ``None``, then each part by its key), as a Parquet
        file at ``<path>_<n>.parquet`` — those ``wanted`` (by place; ``None``: each), the
        others ``None``: linked from :data:`TYPED`'s files of the same text when it has
        them, else read and kept there (a text's; a workbook's are not). A JSON result's rows
        are kept, untyped, until each table is wanted (:meth:`_untyped`); any other text's
        tables are typed as it is read (:meth:`_read`, :meth:`_typed`)."""
        digest = TYPED.key(text) if isinstance(text, str) else None
        kept = TYPED.linked(digest, path) if digest is not None else None
        parts = json_parts(text, digest) if isinstance(text, str) else None
        if kept is None and parts is not None:
            rows = Untyped(json_lines(path, cast(str, text), parts, until))
            kept = [(p.name if n else None, rows) for n, p in enumerate(parts)]
            TYPED.put(cast(bytes, digest), list(kept))
        if kept is None:
            return self._read_typed(db, path, text, until, digest)
        return [
            (key, self._untyped(db, path, cast(str, text), n, data, until=until))
            if isinstance(data, Untyped) and (wanted is None or n in wanted)
            else (key, None if isinstance(data, Untyped) else data)
            for n, (key, data) in enumerate(kept)
        ]

    def _untyped(
        self, db: Any, path: str, text: str, n: int, rows: Untyped, *, until: float | None
    ) -> str:
        """The ``n``-th table of a JSON result typed from its ``rows`` (:class:`Untyped`), as
        ``<path>_<n>.parquet``, and kept so (``Typed.typed``)."""
        digest = TYPED.key(text)
        part = (json_parts(text, digest) or [])[n]
        names, select = part.select(rows.files)
        db.execute(f"CREATE TEMP {_raw(text)} raw AS {select}")
        file = f"{path}_{n}.parquet"
        self._typed(db, file, names, until)
        TYPED.typed(digest, n, Path(file))
        return file

    def _read_typed(
        self, db: Any, path: str, text: Source, until: float | None, digest: bytes | None
    ) -> list[tuple[str | None, str | None]]:
        made: list[tuple[str | None, str | None]] = []
        for n, (key, columns) in enumerate(self._read(db, path, text, until)):
            file = f"{path}_{n}.parquet"
            self._typed(db, file, columns, until)
            made.append((key, file))
        if digest is not None:
            TYPED.put(digest, [(key, Path(cast(str, file))) for key, file in made])
        return made

    def _read(
        self, db: Any, path: str, text: str | Table | Sheets, until: float | None = None
    ) -> Iterator[tuple[str | None, list[str]]]:
        """``text`` — no JSON result: :meth:`_tables` — as ``raw``, every column ``VARCHAR`` (an
        empty cell ``NULL``), read by DuckDB's own reader from a file at ``path`` (written
        here: the text, or its lines as CSV); its columns
        (:func:`column_names`) — once for each table it is (:func:`parts_of`: its own,
        ``None``, then each part by its key), ``raw`` taken before the next. Its shape is
        :func:`_shape`'s; a table given as rows (a sheet, a markdown table) is written as CSV
        under its columns and read as one."""
        found: Any
        if isinstance(text, Mapping):  # a workbook: a table a sheet
            for n, (sheet, table) in enumerate(text.items()):
                for _, names in self._read(db, f"{path}_{n}", table, until):
                    yield (sheet if n else None), names
            return
        kind, found = _shape(text) if isinstance(text, str) else ("table", text)
        body = text if isinstance(text, str) else ""
        if kind == "table":
            written = io.StringIO()
            csv.writer(written, lineterminator="\n").writerows([found[0], *found[1]])
            body, kind, found = written.getvalue(), "csv", ","
        file = _quoted(path)
        with open(path, "w", encoding="utf-8", errors="replace", newline="") as out:
            if kind == "lines":
                csv.writer(out).writerows([["line"], *([line] for line in found)])
            else:
                out.write(body)
        if kind == "csv":
            names = column_names(next(csv_rows(body, found)))
            spec = ", ".join(f"{_quoted(n)}: 'VARCHAR'" for n in names)
            # as Python's csv reads it: short rows padded, long ones cut, blank lines skipped
            source = (
                f"read_csv({file}, delim = {_quoted(found)}, header = true, quote = '\"', "
                f"escape = '\"', columns = {{{spec}}}, auto_detect = false, "
                f"null_padding = true, strict_mode = false, parallel = false, "
                f"max_line_size = {max(len(body), 2**21)})"
            )
        else:  # one row per line
            names = ["line"]
            source = (
                f"read_csv({file}, header = true, columns = {{'line': 'VARCHAR'}}, "
                f"auto_detect = false, max_line_size = {max(len(body), 2**21)})"
            )
        listed = ", ".join(f"NULLIF({_name(n)}, '') AS {_name(n)}" for n in names)
        db.execute(f"CREATE TEMP {_raw(body)} raw AS SELECT {listed} FROM {source}")
        yield None, names

    def _typed(
        self, db: Any, file: str, columns: Sequence[str], until: float | None = None
    ) -> None:
        """The Parquet ``file`` from ``raw`` (dropped after), each column typed by the module's
        rules (:func:`_counted`), counted in one pass over every row — only the columns still
        numbers in its first :data:`SAMPLE_ROWS`, where it has more — then cast. A pass counts
        :data:`TYPED_COLUMNS` columns a statement, and stops between two once past ``until``
        (``TimeoutError``): a table of thousands of columns is bounded as any other."""
        kinds: dict[str, str | None] = dict.fromkeys(columns, "")
        few = f"SELECT count(*) FROM (SELECT 1 FROM raw LIMIT {SAMPLE_ROWS + 1})"
        sample = [] if db.execute(few).fetchone()[0] <= SAMPLE_ROWS else [_SAMPLE]
        for rows in (*sample, "raw"):
            asked = [c for c in columns if kinds[c] is not None]
            counts: list[Any] = []
            for start in range(0, len(asked), TYPED_COLUMNS):
                if until is not None and time.monotonic() > until:
                    raise TimeoutError(LOAD_TOO_LONG)
                some = asked[start : start + TYPED_COLUMNS]
                counts += db.execute(
                    f"SELECT {', '.join(map(_counted, some))} FROM {rows}"
                ).fetchone()
            for n, column in enumerate(asked):
                present, whole, decimal, number, digits, scale = counts[6 * n : 6 * n + 6]
                if number < present or (rows == "raw" and not present):
                    kinds[column] = None
                elif whole == present:
                    kinds[column] = "BIGINT"
                elif decimal == present:  # exact, as written: money adds up
                    kinds[column] = f"DECIMAL({max(digits + scale, 1)}, {scale})"
                else:
                    kinds[column] = "DOUBLE"
        cast = [
            f"CAST(CASE WHEN {_missing(c)} THEN NULL ELSE {_name(c)} END AS {kinds[c]}) "
            f"AS {_name(c)}"
            if kinds[c]
            else _name(c)
            for c in columns
        ]
        listed = ", ".join(cast)
        db.execute(f"COPY (SELECT {listed} FROM raw) TO {_quoted(file)} {PARQUET}")
        db.execute(f"DROP {_raw_kind(db)} raw")

    def execute(self, db: Any, sql: str, params: Sequence[Any]) -> Any:
        duckdb = self.duckdb
        statements = duckdb.extract_statements(sql)
        if len(statements) == 1 and statements[0].type == duckdb.StatementType.MULTI:
            raise duckdb.PermissionException(PIVOT_VALUES)  # a PIVOT that creates a type first
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise duckdb.PermissionException("not authorized: only one SELECT runs")
        cursor = db.execute(sql, list(params))
        described = cursor.description or ()
        zoned = [str(d[1]) in ZONED for d in described]
        if not any(zoned):
            return cursor
        # a time with a zone as its text in UTC: Python reads it only with pytz
        shown = ", ".join(
            f"CAST(#{n} AS VARCHAR) AS {_name(d[0])}" if z else f"#{n} AS {_name(d[0])}"
            for n, (d, z) in enumerate(zip(described, zoned, strict=True), start=1)
        )
        return db.execute(f"SELECT {shown} FROM ({sql}\n)", list(params))

    def asked(self, db: Any, sql: str) -> list[str]:
        """The tables ``sql`` reads, as DuckDB parses it; none of a text it does not parse."""
        try:
            return sorted(db.get_table_names(sql))
        except self.duckdb.Error:
            return []

    def said(self, exc: Exception) -> str:
        # its pointer under the SQL, and the functions it lists, left out
        return re.split(r"\n\nLINE |\n\tCandidate functions", str(exc))[0]


#: What a ``PIVOT`` that lists no values is told: DuckDB creates a type for them first.
PIVOT_VALUES: Final = (
    "a PIVOT lists the values it makes columns of: PIVOT result ON p IN ('a', 'b') USING "
    "sum(v) GROUP BY r (or sum(v) FILTER (WHERE p = 'a') per column)"
)
#: The types a time with a zone has, written as text in an answer.
ZONED: Final = frozenset({"TIMESTAMP WITH TIME ZONE", "TIME WITH TIME ZONE"})


def _missing(column: str) -> str:
    """In SQL: whether a text cell says it holds no value (:data:`MISSING`) — matched as one
    expression, not ``IN`` a list (or ``list_contains``): DuckDB makes such a question a join
    of its own, one a column, and a statement over a few hundred columns ran out of the
    database's memory (``DB_BYTES``)."""
    return f"regexp_full_match(upper(trim({_name(column)})), {_quoted(_MISSING_SAID)})"


def _counted(column: str) -> str:
    """In SQL, over a text column: how many values it has (a missing one not counted:
    :func:`_missing`), how many are whole numbers, how
    many decimals (:data:`DECIMAL`, at most :data:`DECIMAL_DIGITS` digits), how many numbers
    (:data:`WHOLE` within 64 bits, or :data:`NUMBER` and finite; DuckDB's casts allow the
    spaces around one), and the decimals' most digits before the point and after it."""
    text = f"trim({_name(column)})"
    whole = f"regexp_full_match({text}, {_quoted(WHOLE)})"
    fits = f"TRY_CAST({text} AS BIGINT) IS NOT NULL"
    number = (
        f"regexp_full_match({text}, {_quoted(NUMBER)}) AND isfinite(TRY_CAST({text} AS DOUBLE))"
    )
    short = f"length({text}) <= {NUMBER_CHARS}"
    digits = f"length(ltrim(regexp_replace({text}, '[^0-9]', '', 'g'), '0'))"
    decimal = (
        f"{short} AND regexp_full_match({text}, {_quoted(DECIMAL)}) "
        f"AND {digits} <= {DECIMAL_DIGITS}"
    )
    before = f"length(ltrim(split_part(ltrim({text}, '+-'), '.', 1), '0'))"
    after = f"length(split_part({text}, '.', 2))"
    return (
        f"count(*) FILTER (WHERE NOT {_missing(column)}), "
        f"count(*) FILTER ({short} AND {whole} AND {fits}), "
        f"count(*) FILTER ({decimal}), "
        f"count(*) FILTER ({short} AND (CASE WHEN {whole} THEN {fits} ELSE {number} END)), "
        f"coalesce(max({before}) FILTER ({decimal}), 0), "
        f"coalesce(max({after}) FILTER ({decimal}), 0)"
    )


def _quoted(text: str) -> str:
    """``text`` as a SQL string."""
    return "'" + text.replace("'", "''") + "'"


def _name(text: str) -> str:
    """``text`` as a SQL name."""
    return '"' + text.replace('"', '""') + '"'


#: The rows a table's columns are first typed by (:meth:`DuckDB._typed`).
_SAMPLE: Final = f"(SELECT * FROM raw LIMIT {SAMPLE_ROWS})"


def _raw(text: str) -> str:
    """What a text's untyped rows (``raw``) are made: a table, read once and typed from memory,
    for a text read whole (:data:`STREAM_CHARS`); a view, read again by each typing pass,
    for a longer one, which DuckDB's memory need never hold."""
    return "TABLE" if len(text) <= STREAM_CHARS else "VIEW"


def _raw_kind(db: Any) -> str:
    """What ``raw`` is in ``db`` (:func:`_raw`)."""
    found = db.execute("SELECT count(*) FROM duckdb_views() WHERE view_name = 'raw'").fetchone()
    return "VIEW" if found[0] else "TABLE"


#: How a typed table is written (``COPY ... TO``), and read back (:func:`_parquet`).
PARQUET: Final = "(FORMAT parquet, COMPRESSION zstd)"


def _parquet(file: str) -> str:
    """In SQL: every row of the Parquet ``file``."""
    return f"SELECT * FROM read_parquet({_quoted(file)})"


#: What a query reads the catalog with (the tables there are): every result is loaded for it.
_CATALOG: Final = re.compile(
    r"\b(information_schema|pg_catalog|sqlite_master|show|duckdb_\w+|pragma_\w+|query_table\w*)\b",
    re.IGNORECASE,
)


def _part_keys(text: Source) -> list[str | None]:
    """The tables ``text`` is, as :meth:`DuckDB._read` yields them: its own (``None``), then
    each part by its key — an array its JSON holds (:func:`_held`), a sheet."""
    if isinstance(text, Mapping):
        return [None, *list(text)[1:]]
    return [None, *(t.name for t in _held(text)[1:])]


#: What each process's folder of typed tables starts with, in the temp folder (:class:`Typed`).
TYPED_PREFIX: Final = "trellis-typed-"
#: The file of such a folder its process holds a lock on while it lives: what proves, once the
#: lock is free, that it died. A folder with none is another's (one the code before it made), or
#: is still being made.
OWNER: Final = ".owner"


def _owned(folder: str) -> int | None:
    """``folder`` marked as this process's (:data:`OWNER`), the marker locked before it is in
    place, so none is ever seen unlocked while its process lives: the open marker. ``None``
    where nothing takes a lock (the file system, Windows): the folder has no marker, and is never
    swept."""
    if fcntl is None:
        return None
    made = os.path.join(folder, f"{OWNER}.new")
    held = os.open(made, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.replace(made, os.path.join(folder, OWNER))
    except OSError:
        os.close(held)
        os.unlink(made)
        return None
    return held


def _dead(folder: Path) -> bool:
    """Whether the process that made ``folder`` is known to be gone: nothing holds its marker's
    lock. Not known of one with no marker: a process of the code before this one, which may
    live, made it."""
    try:
        held = os.open(folder / OWNER, os.O_RDWR | os.O_NOFOLLOW)
    except OSError:  # no marker, or another user's
        return False
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    finally:
        os.close(held)
    return True


def _unheld(folder: str, held: int | None) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    if held is not None:
        os.close(held)


def sweep_typed() -> None:
    """The folders of typed tables that processes which died left in the temp folder removed
    (:class:`Typed`: a killed one runs no finalizer) — never one a live process may use
    (:func:`_dead`): in a rolling deploy, workers of the code before this one keep theirs
    beside these."""
    if fcntl is None:
        return
    for folder in Path(tempfile.gettempdir()).glob(f"{TYPED_PREFIX}*"):
        if _dead(folder):
            shutil.rmtree(folder, ignore_errors=True)


class Typed:
    """The typed tables of the texts this process loaded, as Parquet (zstd) files in a folder of
    its own, by each text's content: a later query, turn or past-result load of the same text
    reads its tables from there instead of parsing and typing it again — the same tables, as
    typed then. The least recently used text's are forgotten (their files removed) past
    :data:`TYPED_BYTES`, the newest kept whatever its size. Queries load in worker threads:
    one lock. The folder is made at the first table kept, never at import, and locked while the
    process keeps it (:func:`_owned`): it goes with the process's last harness (:meth:`close`),
    and one a killed process left is swept (:func:`sweep_typed`)."""

    def __init__(self, most: int = TYPED_BYTES) -> None:
        self.most = most
        self.size = 0
        self._kept: OrderedDict[bytes, list[tuple[str | None, Kept]]] = OrderedDict()
        self._lock = threading.Lock()
        self._folder: str | None = None
        self._unheld: Callable[[], Any] | None = None
        self._made = itertools.count()

    def _home(self) -> str:
        """The folder the tables are in: made at the first one, what killed processes left
        swept then; made again where a temp cleaner removed it."""
        if self._folder is None or not os.path.isdir(self._folder):
            sweep_typed()
            folder = tempfile.mkdtemp(prefix=TYPED_PREFIX)
            self._unheld = weakref.finalize(self, _unheld, folder, _owned(folder))
            self._folder = folder
        return self._folder

    def close(self) -> None:
        """Every table forgotten and the folder removed: no harness of the process is left to
        read them (``Harness.aclose``). A table kept after that is in a new folder."""
        with self._lock:
            self._kept.clear()
            self.size = 0
            if self._unheld is not None:
                self._unheld()
            self._folder = self._unheld = None

    @staticmethod
    def key(text: str) -> bytes:
        """A text's key: its content's hash (its UTF-8 read a chunk at a time); made once a
        load (:func:`_scoped`)."""
        scope = _SCOPE.get()
        known = scope.get(("key", id(text))) if scope is not None else None
        if known is not None and known[0] is text:
            return known[1]
        digest = hashlib.blake2b(digest_size=16)
        for at in range(0, len(text), jsonread.CHUNK_CHARS):
            digest.update(text[at : at + jsonread.CHUNK_CHARS].encode("utf-8", "surrogatepass"))
        if scope is not None:
            scope["key", id(text)] = (text, digest.digest())
        return digest.digest()

    def get(self, key: bytes) -> list[tuple[str | None, Kept]] | None:
        """The tables kept for the text of ``key`` (each by its part's key), or ``None``."""
        with self._lock:
            found = self._kept.get(key)
            if found is not None:
                self._kept.move_to_end(key)
            return found

    def linked(self, key: bytes, path: str) -> list[tuple[str | None, str | Untyped]] | None:
        """The tables kept for the text of ``key``, each a file of the reader's own, which a
        later eviction leaves: a typed one linked as ``<path>_<n>.parquet``, the rows of those
        not typed yet as ``<path>_rows_<m>.json`` (:class:`Untyped`); ``None`` when none
        are — or when a file of them is gone (the folder is a temporary one, which a temp
        cleaner may remove while the process lives): forgotten, typed again."""
        with self._lock:
            found = self._kept.get(key)
            if found is not None and not _intact(found):
                self._vanished()
                found = None
            if found is None:
                return None
            self._kept.move_to_end(key)
            rows: dict[int, Untyped] = {}
            linked: list[tuple[str | None, str | Untyped]] = []
            for n, (part_key, data) in enumerate(found):
                if isinstance(data, Untyped):
                    if id(data) not in rows:
                        rows[id(data)] = data.linked(f"{path}_rows")
                    linked.append((part_key, rows[id(data)]))
                else:
                    linked.append((part_key, str(_link(cast(Path, data), f"{path}_{n}.parquet"))))
            return linked

    def put(self, key: bytes, tables: list[tuple[str | None, Kept]]) -> None:
        """The tables of the text of ``key``, kept: a file (a ``Path``) and the rows of the
        tables not typed yet (:class:`Untyped`) linked into the folder."""
        adopted: dict[int, Kept] = {}
        with self._lock:
            kept = [(k, self._adopted(d, adopted)) for k, d in tables]
            self._forget(self._kept.pop(key, []))
            self._kept[key] = kept
            self.size += _bytes(kept)
            while self.size > self.most and len(self._kept) > 1:
                self._forget(self._kept.popitem(last=False)[1])

    def typed(self, key: bytes, n: int, file: Path) -> None:
        """The ``n``-th table of the text of ``key`` typed, as ``file``: kept in its rows'
        place, which are let go once no table of the text is typed from them."""
        with self._lock:
            found = self._kept.get(key)
            if found is None or not isinstance(found[n][1], Untyped):  # gone, or typed
                return
            made = self._linked(file)
            before, rows = _bytes(found), cast(Untyped, found[n][1])
            found[n] = (found[n][0], made)
            if all(data is not rows for _, data in found):
                rows.remove()
            self.size += _bytes(found) - before

    def _adopted(self, data: Kept, adopted: dict[int, Kept]) -> Kept:
        if id(data) not in adopted:
            adopted[id(data)] = (
                data
                if isinstance(data, bytes)
                else self._linked(data)
                if isinstance(data, Path)
                else data.adopted(self._linked)
            )
        return adopted[id(data)]

    def _linked(self, file: Path) -> Path:
        name = f"{next(self._made)}{file.suffix}"
        return _link(file, os.path.join(self._home(), name))

    def _vanished(self) -> None:
        """Every entry a file of which is gone, forgotten (its other files removed), and the
        size counted again from those left."""
        for key in [k for k, tables in self._kept.items() if not _intact(tables)]:
            _removed(self._kept.pop(key))
        self.size = sum(_bytes(tables) for tables in self._kept.values())

    def _forget(self, tables: list[tuple[str | None, Kept]]) -> None:
        self.size -= _bytes(tables)
        _removed(tables)


def _removed(tables: list[tuple[str | None, Kept]]) -> None:
    """The files an entry's tables are (:class:`Typed`), removed: those still there."""
    for data in {id(d): d for _, d in tables}.values():
        if isinstance(data, Path):
            data.unlink(missing_ok=True)
        elif isinstance(data, Untyped):
            data.remove()


@dataclasses.dataclass(eq=False)
class Untyped:
    """The tables of a JSON result not typed yet: the rows of each that is no child's, as
    :func:`json_lines` wrote them (by its path: its file and its longest row) — a later load
    types a table from them, the text not read again."""

    files: dict[tuple[str, ...], tuple[str, int]]

    def size(self) -> int:
        return sum(os.path.getsize(f) for f, _ in self.files.values())

    def linked(self, path: str) -> Untyped:
        """The rows linked as ``<path>_<m>.json``: files of a reader's own."""
        return self.adopted(lambda f: _link(f, f"{path}_{next(_COUNT)}.json"))

    def adopted(self, linked: Callable[[Path], Path]) -> Untyped:
        files = {p: (str(linked(Path(f))), n) for p, (f, n) in self.files.items()}
        return Untyped(files)

    def remove(self) -> None:
        for file, _ in self.files.values():
            Path(file).unlink(missing_ok=True)


#: A table a text's entry keeps (:class:`Typed`): its Parquet, or the rows it is typed from.
Kept = bytes | Path | Untyped
_COUNT: Final = itertools.count()


def _intact(tables: list[tuple[str | None, Kept]]) -> bool:
    """Whether every file an entry's tables are (:class:`Typed`) is still there."""
    return all(
        os.path.isfile(d)
        if isinstance(d, Path)
        else isinstance(d, bytes) or all(os.path.isfile(f) for f, _ in d.files.values())
        for _, d in tables
    )


def _bytes(tables: list[tuple[str | None, Kept]]) -> int:
    """What the tables of an entry take, each file once."""
    found = {id(d): d for _, d in tables}.values()
    return sum(
        len(d) if isinstance(d, bytes) else d.stat().st_size if isinstance(d, Path) else d.size()
        for d in found
    )


def _link(source: Path, file: str) -> Path:
    """``source`` at ``file`` too: a hard link, or a copy where the two are on two disks."""
    try:
        os.link(source, file)
    except OSError:
        shutil.copyfile(source, file)
    return Path(file)


#: What every query runs on, and the typed tables it keeps.
ENGINE = DuckDB()
TYPED = Typed()

#: ``query_result``'s description: it names the engine, whose SQL the model writes.
QUERY_RESULT_DESCRIPTION: Final = (
    f"Runs a read-only SQL query ({ENGINE.name}) over every row of a large tool result that "
    f"was saved to a file: the rows are the table {TABLE} (the tool message names its path; "
    f"SELECT * FROM {TABLE} LIMIT 3 shows its columns). "
    "Use it to count, sum, average, filter, rank (ORDER BY ... LIMIT n) or group the rows "
    "instead of reading them page by page: the answer is computed over all of them, exactly. "
    "With sql alone it computes with figures you already have, exactly (SELECT 1250.50 / "
    "37): divide, multiply, take a percentage or round with it, never by hand."
)
#: The description in a run with a sandbox: what the query does and what code there does, as
#: facts — the model chooses.
QUERY_RESULT_CODING_DESCRIPTION: Final = (
    f"{QUERY_RESULT_DESCRIPTION} A result of more than one row is also saved as a CSV file in "
    "your sandbox (the answer names its path): code there starts from that file, for what a "
    "query cannot make — a chart, a formatted workbook, a script, a model of its own."
)


@dataclasses.dataclass(eq=False)
class JsonPart:
    """A table a JSON result holds (:func:`json_parts`), found by its structure
    (``jsonread``'s summary: ``node``):

    - ``rows``: an array of objects (a field each key any of them has);
    - ``map``: an object keyed by id whose values are objects alike (the same keys, or every
      key a number) — a row a value, its key the column ``key``;
    - ``arrays``: an array of arrays of values — its first the columns when it is all text
      and a later one is not, else ``c1``…``cn``;
    - ``columns``: an object of equally long arrays of values (column-wise data) — a row an
      index;
    - ``object``: an object of values only — one row.

    An array of objects inside the rows of a ``rows`` or ``map`` table is a child table of
    its own (``parent``: the parent's row number, from 1, or its ``key``), its rows still the
    cell's JSON in the parent's. ``path`` is the keys that reach it (a child: its parent's,
    then its field); ``name`` the last of them, or all of them dotted where two tables' last
    keys are the same (:data:`TABLE` for the result's own array). ``lines``: the result is
    JSON Lines, this its own table."""

    kind: str
    path: tuple[str, ...]
    fields: list[str]
    node: jsonread.Obj | jsonread.Arr
    parent: JsonPart | None = None
    header: bool = False
    lines: bool = False
    name: str = ""
    #: the ijson backend that streamed the result (``None``: it was read whole)
    backend: Any = None
    #: whether a child table's rows are in its rows (:func:`_children`)
    parent_of: bool = False

    def extra(self) -> list[str]:
        """The columns a table has before its fields: its key, or its parent's row; then, a
        table of rows with child tables, its own row (``row``), which its children's
        ``parent`` names."""
        own = ["parent"] if self.parent else ["key"] if self.kind == "map" else []
        return [*own, "row"] if self.parent_of and self.kind == "rows" else own

    def columns(self) -> list[str]:
        """Its columns, as a query names them (:func:`column_names`)."""
        return column_names([*self.extra(), *self.fields])

    def rows(self, reader: _Whole) -> list[list[Any]]:
        """Its rows, from the values read whole (``reader``): the table's own."""
        width = len(self.fields)
        found = []
        for i, r in self.lines_of(reader):
            if self.kind in ("arrays", "columns"):
                cells = [*r[:width], *([None] * (width - len(r)))]
            else:
                cells = [r.get(c) for c in self.fields]
            found.append([i, *cells] if self.kind == "map" else cells)
        return found

    def held(self, reader: _Whole) -> list[list[Any]]:
        """Its rows, each its extra column (:meth:`extra`) and its fields' values, as the
        result holds them — a child's too, from its parent's rows."""
        width = len(self.fields)
        found = []
        for i, p, r in self._objects(reader):
            if isinstance(r, list):  # arrays, columns
                cells = [*r[:width], *([None] * (width - len(r)))]
            else:
                cells = [r.get(c) if isinstance(r, dict) else None for c in self.fields]
            ids = {"key": i, "row": i, "parent": p}
            found.append([*(ids[c] for c in self.extra()), *cells])
        return found

    def _objects(self, reader: _Whole) -> list[tuple[Any, Any, Any]]:
        """Each row's number or key (a child's: its parent's, a dot and its place in its array
        from 1 — ``3.2`` — one of its table's own, as :meth:`source` numbers it), its
        parent's, and its JSON value."""
        parent = self.parent
        if parent is None:
            return [(i, None, r) for i, r in self.lines_of(reader)]
        steps = self.path[len(parent.path) :]
        return [
            (f"{i}.{n}", i, e)
            for i, _, r in parent._objects(reader)
            for n, e in enumerate(_at(r, steps), start=1)
        ]

    def lines_of(self, reader: _Whole | jsonread.Streamed) -> Iterable[tuple[Any, Any]]:
        """A table that is no child's rows, each its number or key and its JSON (for the
        table's columns: :meth:`select`), as ``reader`` reads them; ``map``'s as
        ``(key, value)``, ``columns``' an index and its values."""
        path, node = self.path, self.node
        if isinstance(node, jsonread.Obj):
            if self.kind == "map":
                return reader.entries(path, node)
            if self.kind == "object":
                return iter([(1, reader.whole(path, node))])
            listed = [
                reader.elements((*path, f), cast(jsonread.Arr, node.held[f])) for f in self.fields
            ]
            return enumerate(map(list, zip(*listed, strict=True)), start=1)
        found = enumerate(reader.elements(path, cast(jsonread.Arr, node)), start=1)
        return itertools.islice(found, int(self.header), None)

    def record(self, i: Any, row: Any) -> dict[str, Any]:
        """A row of a table that is no child's (:meth:`lines_of`) as the file it is read from
        holds it (:func:`json_lines`): its number or key (``i``), and each field's value by the
        field's place (``"0"``…), a field it lacks left out."""
        if isinstance(row, dict):
            place = self._places
            found = {place[f]: v for f, v in row.items()}
        else:
            found = {str(n): v for n, v in enumerate(row[: len(self.fields)])}
        found["i"] = i
        return found

    @cached_property
    def _places(self) -> dict[str, str]:
        return {f: str(n) for n, f in enumerate(self.fields)}

    def select(self, files: Mapping[tuple[str, ...], tuple[str, int]]) -> tuple[list[str], str]:
        """Its columns and the SQL that reads its rows (:meth:`source`), each cell its value's
        text (``->>``: a number as written, a nested value its JSON), an empty one ``NULL``."""
        names = self.columns()
        ids = {
            "key": "NULLIF(CAST(i AS VARCHAR), '')",
            "row": "CAST(i AS VARCHAR)",
            "parent": "CAST(p AS VARCHAR)",
        }
        cells = [ids[c] for c in self.extra()]
        if self.parent is None:  # each field its own column, read by DuckDB's JSON reader
            cells += [f"NULLIF({_name(str(n))} ->> '$', '')" for n in range(len(self.fields))]
            listed = ", ".join(f"{c} AS {_name(n)}" for c, n in zip(cells, names, strict=True))
            return names, f"SELECT {listed} FROM ({self.source(files)})"
        paths = [_pointed(f) for f in self.fields]
        cells += [f"NULLIF(c[{n}], '')" for n in range(1, len(paths) + 1)]
        listed = ", ".join(f"{c} AS {_name(n)}" for c, n in zip(cells, names, strict=True))
        read = f"json_extract_string(r, [{', '.join(map(_quoted, paths))}])" if paths else "NULL"
        return names, f"SELECT {listed} FROM (SELECT i, p, {read} AS c FROM ({self.source(files)}))"

    def source(self, files: Mapping[tuple[str, ...], tuple[str, int]]) -> str:
        """The SQL of its rows: a table that is no child's from its file in ``files``
        (:func:`json_lines`: by the table's path, with its longest row), each row its number
        or key (``i``) and each field's value as a column of JSON (``"0"``…; a cell taken out
        of a whole row, rows of a few MB took DuckDB past its memory); a child's from its
        parent's rows, each its own number (``i``: its parent's, a dot and its place in its
        array), its parent's (``p``) and its JSON (``r``)."""
        if self.parent is None:
            file, longest = files[self.path]
            spec = ", ".join(
                ["'i': 'VARCHAR'", *(f"'{n}': 'JSON'" for n in range(len(self.fields)))]
            )
            return (
                f"SELECT NULL AS p, * FROM read_json({_quoted(file)}, format = 'array', "
                f"records = true, columns = {{{spec}}}, maximum_object_size = {longest + 1})"
            )
        parent = self.parent
        steps = self.path[len(parent.path) :]  # its field, and the keys within it to the array
        if parent.parent is None:  # its parent's field: a column of JSON
            held = _name(parent._places[steps[0]])
            if len(steps) > 1:  # an object's array in it
                held = f"({held} -> {_quoted(''.join(map(_pointed, steps[1:])))})"
            array, kind = f"CAST({held} AS JSON[])", f"json_type({held})"
        else:
            field = _quoted("".join(map(_pointed, steps)))
            array, kind = f"CAST(r -> {field} AS JSON[])", f"json_type(r, {field})"
        return (
            "SELECT concat(p, '.', n) AS i, p, r FROM (SELECT generate_subscripts(a, 1) AS n, "
            f"s.i AS p, unnest(a) AS r FROM (SELECT i, CASE WHEN {kind} = 'ARRAY' THEN {array} "
            f"END AS a FROM ({parent.source(files)})) s)"
        )


def _at(row: Any, steps: Sequence[str]) -> list[Any]:
    """The array of objects ``steps`` reach in a parent's ``row`` (none: an empty one)."""
    for step in steps:
        row = row.get(step) if isinstance(row, dict) else None
    return row if isinstance(row, list) else []


class _Whole:
    """A JSON result's values read whole (``json.loads``), at a table's path
    (:meth:`JsonPart.lines_of`)."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def whole(self, path: tuple[str, ...], node: Any = None) -> Any:
        found = self.value
        for key in path:
            found = found[key]
        return found

    def elements(self, path: tuple[str, ...], node: jsonread.Arr) -> Iterable[Any]:
        return self.whole(path)

    def entries(self, path: tuple[str, ...], node: jsonread.Obj) -> Iterable[tuple[str, Any]]:
        return self.whole(path).items()


def _read_whole(text: str) -> _Whole:
    """A JSON result read whole (:func:`_parsed`; the read its structure was found by, in the
    same load: :func:`_scoped`), to read its tables' values."""
    scope = _SCOPE.get()
    kept = scope.pop("read", None) if scope is not None else None
    read = kept[1] if kept is not None and kept[0] == Typed.key(text) else _parsed(text)
    assert read is not None  # a text json_parts found tables in
    return _Whole(read[0])


#: While one load runs (:func:`_scoped`): each text's key (``Typed.key``), and a text read
#: whole to find its structure (:func:`_shaped`) until its rows are read from it — so each is
#: made once a load, not again by each of its steps.
_SCOPE: ContextVar[dict[Any, Any] | None] = ContextVar("query_scope", default=None)


def _scope() -> dict[Any, Any]:
    """The load's own (:func:`_scoped`)."""
    return cast(dict[Any, Any], _SCOPE.get())


@contextlib.contextmanager
def _scoped() -> Iterator[None]:
    token = _SCOPE.set({})
    try:
        yield
    finally:
        _SCOPE.reset(token)


#: How many rows a table's lines encode at once (:func:`_written`), and how often (rows)
#: writing them looks at the load's time.
BATCH_LINES: Final = 1_000
_ENCODED: Final = json.JSONEncoder(separators=(",", ":")).encode


def json_lines(
    path: str, text: str, parts: Sequence[JsonPart], until: float | None = None
) -> dict[tuple[str, ...], tuple[str, int]]:
    """The rows of each of ``parts`` that is no child's, written at ``<path>_<n>.json`` as
    one JSON array of ``[i, row]`` (:meth:`JsonPart.lines_of`: from the result read whole
    as its structure was, else streamed again, a table at a time): by each
    table's path, its file and the most characters one of its rows can take. Past ``until``
    (``time.monotonic``), ``TimeoutError``."""
    first = parts[0]
    whole = first.backend is None  # its structure read whole: its rows too
    reader = _read_whole(text) if whole else jsonread.Streamed(text, first.lines, first.backend)
    files: dict[tuple[str, ...], tuple[str, int]] = {}
    for n, part in enumerate(parts):
        if part.parent is None:
            rows = itertools.starmap(part.record, part.lines_of(reader))
            files[part.path] = _written(f"{path}_{n}.json", rows, until)
    return files


#: A batch of rows this long (characters) has its longest row measured: DuckDB reads a row
#: of the file in a buffer of the longest a row may be, one a thread.
LONG_BATCH: Final = 1 << 20


def _longest(batch: Sequence[Any], said: str) -> int:
    """The most characters one of ``batch``'s rows (written together as ``said``) takes."""
    return len(said) if len(said) < LONG_BATCH else max(len(_ENCODED(row)) for row in batch)


def _written(file: str, lines: Iterable[dict[str, Any]], until: float | None) -> tuple[str, int]:
    longest = 0
    with open(file, "w", encoding="utf-8") as out:
        out.write("[")
        for n, batch in enumerate(itertools.batched(lines, BATCH_LINES)):
            said = _ENCODED(batch)[1:-1]
            longest = max(longest, _longest(batch, said))
            out.write(f",{said}" if n else said)
            if until is not None and time.monotonic() > until:
                raise TimeoutError(LOAD_TOO_LONG)
        out.write("]")
    return file, longest


def _pointed(key: str) -> str:
    """``key`` as a step of a JSON pointer (RFC 6901): ``/`` then the key, ``~`` and ``/``
    escaped."""
    return "/" + key.replace("~", "~0").replace("/", "~1")


#: The most characters of a JSON result read whole (``json.loads``) to find its tables and
#: read their rows: what a query loads (:data:`LOAD_CHARS`). Read whole, 33 MiB of rows load in
#: 2.2 s (main read them in 2.0 to 2.9 s), streamed in 3.4 s, both in about 450 MB. A longer
#: result, which only an outline or a page reads, is streamed (``jsonread``), in memory its
#: rows never take.
STREAM_CHARS: Final = LOAD_CHARS
#: The structures of the results read last, by content (``Typed.key``).
_SHAPES: LRU[bytes, list[JsonPart] | None] = LRU(16)


def json_parts(text: str, key: bytes | None = None) -> list[JsonPart] | None:
    """Every table a JSON result holds (:class:`JsonPart`), found from its structure: the
    result's own first — the first array of objects at the shallowest depth any is (an
    array, JSON Lines: an object a line), else the first table found — then each other,
    breadth first, then the child tables; ``None`` when it holds none. The other arrays of
    objects at the shallowest depth are named by their last key, as they always were.
    A text of at most :data:`STREAM_CHARS` is read whole, a longer one streamed; each
    structure is kept by its content (:data:`_SHAPES`; ``key``: the text's, when known)."""
    key = key or Typed.key(text)
    if key not in _SHAPES:
        _SHAPES[key] = _shaped(text)
    return _SHAPES[key]


def _shaped(text: str) -> list[JsonPart] | None:
    if len(text) > STREAM_CHARS:
        return _streamed(text)
    read = _parsed(text)
    if read is None:
        return None
    try:
        summary = jsonread.summary(read[0])
    except RecursionError:  # nested deeper than a summary recurses: read as a long text is
        return _streamed(text)
    scope = _SCOPE.get()
    if scope is not None:  # its rows are read next: :func:`_read_whole`
        scope["read"] = (Typed.key(text), read)  # one text's at a time
    return _found(summary, read[1])


def _streamed(text: str) -> list[JsonPart] | None:
    """A JSON result's tables, its structure streamed (``jsonread.scanned``): no recursion
    and none of its values held."""
    scanned = jsonread.scanned(text)
    return None if scanned is None else _found(*scanned)


def _found(
    root: jsonread.Obj | jsonread.Arr | None, lines: bool, backend: Any = None
) -> list[JsonPart] | None:
    """The tables a summarized JSON value holds (:func:`json_parts`)."""
    parts: list[JsonPart] = []
    children: list[JsonPart] = []
    level: list[tuple[tuple[str, ...], Any]] = [((), root)]
    while level:
        deeper = []
        for at, node in level:
            part = _part(at, node)
            if part is not None:
                parts.append(part)
                children += _children(part)
            elif isinstance(node, jsonread.Obj):
                deeper += [((*at, k), v) for k, v in node.held.items()]
        level = deeper
    if not parts:
        return None
    parts[0].lines = lines
    for part in parts:
        part.backend = backend
    return _ordered(parts, children)


def _parsed(text: str) -> tuple[Any, bool] | None:
    """A JSON result read whole, and whether it is JSON Lines (an object a line); ``None``
    when it is no JSON."""
    try:
        return json.loads(text), False
    except ValueError as exc:
        if not (str(exc).startswith("Extra data") and text.lstrip().startswith("{")):
            return None
    try:  # JSON Lines
        lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    except ValueError:
        return None
    return lines, True


def _ordered(parts: list[JsonPart], children: list[JsonPart]) -> list[JsonPart]:
    """A result's tables (:func:`json_parts`) in order, the result's own first, each named."""
    own = next((p for p in parts if p.kind == "rows"), parts[0])
    found_parts = [own, *(p for p in parts if p is not own), *children]
    # the arrays of objects at the shallowest depth keep their last key as their name, as
    # before deeper tables were read; another table takes its path where its key is taken
    first = {
        id(p)
        for p in parts
        if p is not own and own.kind == p.kind == "rows" and len(p.path) == len(own.path)
    }
    _name_parts(found_parts, first)
    return found_parts


def _name_parts(parts: list[JsonPart], first: set[int]) -> None:
    """Each table of ``parts`` named by its last key, or by its path where another table has
    that key too (the ``first`` keep theirs: the shallowest arrays of objects')."""
    tails = [p.path[-1] if p.path else TABLE for p in parts]
    last = collections.Counter(tails)
    kept: set[str] = set()
    taken: set[str] = set()
    for p, tail in zip(parts, tails, strict=True):
        shared = (id(p) not in first and last[tail] > 1) or tail in kept
        p.name = name = ".".join(p.path) if shared and p.path else tail
        more = 1
        while p.name in taken:  # a dotted key's path that is another's: the next one free
            more += 1
            p.name = f"{name}_{more}"
        taken.add(p.name)
        if id(p) in first:
            kept.add(tail)


def _part(at: tuple[str, ...], node: Any) -> JsonPart | None:
    """The table ``node`` (a summary, reached by ``at``) is, if it is one (:class:`JsonPart`)."""
    if isinstance(node, jsonread.Arr) and node.n:
        if node.objects:
            return JsonPart("rows", at, list(node.keys), node)
        if not node.lists or not node.width:  # an array of empty arrays holds no table
            return None
        first = node.first
        header = all(isinstance(v, str) for v in first) and not node.texts
        width = node.width
        fields = [*first[:width], *[""] * (width - len(first))] if header else [""] * width
        return JsonPart("arrays", at, [str(f) for f in fields], node, header=header)
    return _object_part(at, node) if isinstance(node, jsonread.Obj) and node.keys else None


def _object_part(at: tuple[str, ...], node: jsonread.Obj) -> JsonPart | None:
    """The table an object is, if it is one: of values only, a map, column-wise data."""
    held = list(node.held.values())
    if not held:
        return JsonPart("object", at, list(node.keys), node)
    if len(held) < len(node.keys):
        return None
    if all(isinstance(v, jsonread.Obj) for v in held) and _map(node, held):
        return JsonPart("map", at, list(dict.fromkeys(k for v in held for k in v.keys)), node)
    if len(held) < 2:
        return None
    sizes = {v.n if isinstance(v, jsonread.Arr) and v.flat else -1 for v in held}
    if len(sizes) == 1 and min(sizes) > 0:
        return JsonPart("columns", at, list(node.keys), node)
    return None


#: The fewest objects an object holds that make it a map whatever their keys (``SKU-1``…,
#: each its own keys): fewer, alike or keyed by number, each is a table of its own.
MAP_ENTRIES: Final = 20


def _map(node: jsonread.Obj, held: list[Any]) -> bool:
    """Whether an object of objects (``held``) is a map: keyed by number (one entry too), or
    of two objects alike or more, or of :data:`MAP_ENTRIES` or more whatever their keys."""
    if all(k.isdigit() for k in node.keys):
        return True
    alike = len({tuple(v.keys) for v in held}) == 1 and len(held[0].held) < len(held[0].keys)
    return len(held) >= 2 and (alike or len(held) >= MAP_ENTRIES)


def _children(part: JsonPart) -> list[JsonPart]:
    """The child tables of ``part``'s rows, and theirs: each field an array of objects in
    some row (:class:`JsonPart`), its rows those arrays' objects."""
    node: Any = part.node
    if part.kind == "rows":
        found = {(k,): v for k, v in node.fields.items()}
    elif part.kind == "map":
        found = {}
        for value in node.held.values():
            _deeper(found, (), value)
    else:
        return []
    # a field's own array first, in the fields' order; then those inside a field's object
    steps = [(f,) for f in part.fields if (f,) in found] + [k for k in found if len(k) > 1]
    part.parent_of = bool(steps)
    out: list[JsonPart] = []
    for at in steps:
        inside = found[at]
        child = JsonPart("rows", (*part.path, *at), list(inside.keys), inside, parent=part)
        out += [child, *_children(child)]
    return out


def _deeper(found: dict[tuple[str, ...], jsonread.Arr], at: tuple[str, ...], value: Any) -> None:
    """Each array of objects an entry of a map holds (``value``, reached by ``at``), at any
    depth of objects in it — ``plans.<id>.allocation.rows`` — merged into ``found`` by its
    keys within the entry: one child table of the map, a row each object, its entry's key its
    ``parent``."""
    for key, held in value.held.items():
        if isinstance(held, jsonread.Arr) and held.n and held.objects:
            jsonread.absorb(found, (*at, key), _copied(held))  # type: ignore[arg-type]
        elif isinstance(held, jsonread.Obj):
            _deeper(found, (*at, key), held)


def _copied(arr: jsonread.Arr) -> jsonread.Arr:
    """An array of objects' summary anew (its keys and fields'), to merge others into."""
    found = jsonread.Arr()
    found.n, found.keys = arr.n, dict(arr.keys)
    found.fields = {k: _copied(v) for k, v in arr.fields.items()}
    return found


def _letter(char: str) -> str:
    """``char`` as a name keeps it (a letter, a mark, a digit, ``_``), else NUL."""
    kind = unicodedata.category(char)
    return char if char == "_" or kind[0] in "LM" or kind == "Nd" else "\0"


_NAME: Final = re.compile("\0+")


def _padded(row: Sequence[str], width: int) -> list[str | None]:
    return [*row[:width], *([None] * (width - len(row)))]


def column_names(columns: Sequence[str]) -> list[str]:
    """Column names SQL takes as they are: letters (of any script, their marks too), digits and
    ``_``, each once — as SQL tells names apart, whatever their case (``Name`` and ``name`` are
    one name: the second is ``name_2``); a run of anything else is one ``_``."""
    seen: dict[str, int] = {}
    out = []
    for n, column in enumerate(columns):
        name = _NAME.sub("_", "".join(map(_letter, str(column)))).strip("_") or f"c{n + 1}"
        seen[name.lower()] = seen.get(name.lower(), 0) + 1
        out.append(name if seen[name.lower()] == 1 else f"{name}_{seen[name.lower()]}")
    return out


# --------------------------------------------------------------------------- outlines and pages
#: The characters a token is, as ``chats.tokens`` and ``frontend`` count (an import of either
#: here is a cycle).
CHARS_PER_TOKEN: Final = 4
#: An outline's most tokens (:data:`CHARS_PER_TOKEN` characters a token, as ``chats.tokens``
#: counts), and the sample rows it shows a table.
OUTLINE_TOKENS: Final = 4_000
SAMPLE: Final = 3
#: A typed column's type, as an outline says it (``views.Column``).
TYPES: Final = {"BIGINT": "integer", "DOUBLE": "number", "VARCHAR": "text", "BOOLEAN": "boolean"}
#: What a page's filter compares with (``views.BadPage`` for any other).
OPS: Final = {"eq": "=", "ne": "<>", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}


@dataclasses.dataclass(frozen=True)
class _Loaded:
    """A table of a result: its name, path, parent and key (``views.OutlineTable``) and its
    columns (:func:`parts_of`); loaded for an outline or a page, its view in the database
    and its Parquet file."""

    name: str
    path: str
    parent: str | None
    key: str | None
    columns: list[str]
    table: str = ""
    file: str = ""


#: The tables a result's text holds (:class:`_Loaded`, without their table in the database),
#: by its content (``Typed.key``): a later page, outline or query of it walks it no more.
_HELD: LRU[bytes, list[_Loaded]] = LRU()


def _loaded(db: Any, ref: str, text: Source, only: str | None = None) -> list[_Loaded]:
    """Every table ``text`` is, typed (:meth:`DuckDB._tables`: from :data:`TYPED`'s Parquet
    when it has it), each the view ``t<n>`` of ``db`` — ``only`` that one, by its name, when
    given; ``views.BadPage`` for what is no table (:func:`document`)."""
    what = document(text) if isinstance(text, str) else None
    if what not in (None, MARKUP):
        raise views.BadPage(not_rows(ref, what))
    out = []
    folder = ENGINE.folders[id(db)]
    path = os.path.join(folder, "t")
    # typing a table of millions of rows keeps them in order past DB_BYTES: spilled to disk
    db.execute(f"SET temp_directory = {_quoted(folder)}")
    db.execute(f"SET max_temp_directory_size = '{SPILL_BYTES // 2**20}MiB'")
    with _scoped():
        held = _held(text)
        wanted = None if only is None else {n for n, t in enumerate(table_names(text)) if t == only}
        found = ENGINE._tables(db, path, text, time.monotonic() + _load_seconds(text), wanted)
    for n, (key, file) in enumerate(found):
        known = held[n] if held else _Loaded(key or TABLE, "", None, None, [])
        if file is not None:
            db.execute(f"CREATE VIEW t{n} AS {_parquet(file)}")
            known = dataclasses.replace(known, table=f"t{n}", file=file)
        out.append(known)
    return out


#: The most an outline's or a page's load spills to disk (its database's own folder): a query
#: never spills (it loads at most :data:`LOAD_CHARS`). Measured: typing 1 GB of flat rows (10
#: million) in order ran out of :data:`DB_BYTES` without it.
SPILL_BYTES: Final = 8 * 2**30


def _load_seconds(text: Source) -> float:
    """How long an outline's or a page's load may take: :data:`LOAD_SECONDS` for each
    :data:`LOAD_CHARS` of the result (a query loads no more than that). Measured: 231 MB of
    allocation plans loaded, streamed, in 42 s; 1 GB of them takes some minutes."""
    return LOAD_SECONDS * max(1.0, _size(text) / LOAD_CHARS)


def _held(text: Source) -> list[_Loaded]:
    """The tables a text's JSON holds (:func:`json_parts`), walked once a content
    (:data:`_HELD`); none of a workbook or of text that is no JSON."""
    if not isinstance(text, str):
        return []
    digest = TYPED.key(text)
    held = _HELD.get(digest)
    if held is None:
        held = [
            _Loaded(
                p.name,
                ".".join(p.path),
                p.parent and p.parent.name,
                next((c for c in p.extra() if c != "row"), None),
                p.columns(),
            )
            for p in json_parts(text, digest) or ()
        ]
        _HELD[digest] = held
    return held


def table_names(text: Source) -> list[str]:
    """Every table of a stored result, by the name its pages take (:func:`page_of`): those an
    outline left out to keep its budget too (``Outline.truncated``)."""
    held = _held(text)
    return [t.name for t in held] if held else [k or TABLE for k in _part_keys(text)]


def outline_of(ref: str, text: Source, *, budget_tokens: int = OUTLINE_TOKENS) -> views.Outline:
    """What a stored result (``ref``) holds, as tables (``views.Outline``): each one's name,
    path, rows, typed columns and :data:`SAMPLE` rows — in at most ``budget_tokens``
    (:data:`CHARS_PER_TOKEN` characters a token): past it, the samples are left out, then
    columns, then tables, and it says so (``truncated``)."""
    with ENGINE.opened() as db:
        tables = [_outlined(db, t) for t in _loaded(db, ref, text)]
    outline: views.Outline = {
        "ref": ref,
        "bytes": _size(text),
        "tables": tables,
        "truncated": False,
    }
    _fitted(outline, budget_tokens * CHARS_PER_TOKEN)
    return outline


def _outlined(db: Any, t: _Loaded) -> views.OutlineTable:
    """One loaded table's outline: its rows, typed columns and :data:`SAMPLE` rows."""
    described = db.execute(f"DESCRIBE {t.table}").fetchall()
    columns: list[views.Column] = [
        {"name": c[0], "type": "decimal" if c[1].startswith("DECIMAL") else TYPES[c[1]]}
        for c in described
    ]
    rows = db.execute(f"SELECT count(*) FROM {t.table}").fetchone()[0]
    sample = db.execute(f"SELECT * FROM {t.table} LIMIT {SAMPLE}").fetchall()
    return {
        "name": t.name,
        "path": t.path,
        "rows": rows,
        "columns": columns,
        "sample": [[_plain(v) for v in row] for row in sample],
        "parent": t.parent,
        "key": t.key,
    }


def _fitted(outline: views.Outline, chars: int) -> None:
    """``outline`` cut to at most ``chars`` as JSON: its samples left out, then columns, then
    tables, and ``truncated`` said."""
    tables = outline["tables"]

    def over() -> bool:
        return len(json.dumps(outline, ensure_ascii=False)) > chars

    if over():
        outline["truncated"] = True
        for t in tables:
            t["sample"] = []
    most = max((len(t["columns"]) for t in tables), default=0)
    while over() and most > 1:
        most //= 2
        for t in tables:
            t["columns"] = t["columns"][:most]
    while over() and len(tables) > 1:
        tables.pop()


def page_of(
    text: Source,
    table: str,
    *,
    columns: Sequence[str] | None = None,
    where: Sequence[tuple[str, str, str]] = (),
    search: str | None = None,
    sort: Sequence[tuple[str, bool]] = (),
    group: Sequence[str] = (),
    sums: Sequence[str] = (),
    limit: int = 50,
    cursor: str | None = None,
    ref: str | None = None,
) -> views.TablePage:
    """A page of a stored result's ``table`` (``views.TablePage``): its ``columns`` (all by
    default), the rows matching every ``where`` (``(column, op, value)``, ``op`` one of
    :data:`OPS` or ``contains``) and ``search`` (in any text column), sorted (``(column,
    descending)``, then in the table's order), or grouped by ``group`` with ``sums`` — at most
    ``limit`` (and :data:`ROWS`) from ``cursor`` (the last page's ``next``). No SQL is taken:
    it is built here, every name checked against the table's first (``views.BadPage``). With
    the result's ``ref``, a row's cell past :data:`CELL_CHARS` is a reference to it
    (:func:`cell_of` expands it)."""
    if sums and not group:
        raise views.BadPage("a sum is of each group: name the columns to group by (group)")
    asked = _asked(table, columns, where, search, sort, group, sums)
    offset = _offset(cursor, asked)
    with ENGINE.opened() as db:
        source, types = _typed(db, text, table)
        named = [*(columns or ()), *(c for c, _, _ in where), *(c for c, _ in sort), *group, *sums]
        _known(table, types, named, sums)
        conditions, params = _conditions(types, where, search)
        filtered = f"{source} WHERE {' AND '.join(conditions)}" if conditions else source
        out, body, last = _body(filtered, list(columns or types), group, sums)
        order = [f"{_name(c)} {'DESC' if down else 'ASC'}" for c, down in sort] + last
        total = db.execute(f"SELECT count(*) FROM ({body})", params).fetchone()[0]
        most = max(1, min(limit, ROWS))
        listed = ", ".join(map(_name, out if group else [*out, "__row"]))
        rows = db.execute(
            f"SELECT {listed} FROM ({body}) ORDER BY {', '.join(order)} "
            f"LIMIT {most} OFFSET {offset}",
            params,
        ).fetchall()
    after = offset + most
    if group:
        served = [[_plain(v) for v in row] for row in rows]
    else:
        served = _as_returned(text, table, out, rows)
        if ref is not None:
            served = [
                [_cell(ref, table, row[-1], c, v) for c, v in zip(out, cells, strict=True)]
                for row, cells in zip(rows, served, strict=True)
            ]
    return {
        "columns": out,
        "rows": served,
        "total": total,
        "next": _cursor(after, asked) if after < total else None,
    }


#: The most characters a cell of a page holds (a text; a nested value as its JSON): a longer one
#: is served as a reference to it (:data:`CELL`) — its size and its first :data:`CELL_PREFIX`
#: characters — which the screen expands through the expand route (:func:`cell_of`), so a page,
#: a filled view and filled arguments fit what is sent at once, whatever a cell holds.
CELL_CHARS: Final = 100_000
CELL_PREFIX: Final = 200
#: A reference to a cell past :data:`CELL_CHARS`: a key with a ``/`` (no field of ordinary data).
CELL: Final = "trellis/cell"
#: What a cell's reference names it by: the result's ref, its table, row (from 0) and column.
CELL_SEP: Final = "~"


def _cell(ref: str, table: str, row: int, column: str, value: Any) -> Any:
    """``value`` as a page serves it: itself, or past :data:`CELL_CHARS` a reference to it —
    its ``id`` (what the expand route takes), its ``chars``, its ``prefix``, and whether it is
    JSON (a nested value) rather than text."""
    said = value if isinstance(value, str) else None
    if isinstance(value, dict | list):
        said = json.dumps(value)
    if said is None or len(said) <= CELL_CHARS:
        return value
    ident = CELL_SEP.join((ref, table, str(row), column))
    held = {"id": ident, "chars": len(said), "prefix": said[:CELL_PREFIX]}
    return {CELL: {**held, "json": not isinstance(value, str)}}


def cell_of(text: Source, place: str) -> str:
    """The cell a reference names (:func:`_cell`: its ``id`` past the ref, ``place``) whole: a
    text as it is, a nested value as its JSON; ``views.BadPage`` for no such table, column or
    row."""
    table, row, column = place.rsplit(CELL_SEP, 2)
    with ENGINE.opened() as db:
        source, types = _typed(db, text, table)
        _known(table, types, [column], ())
        found = db.execute(
            f"SELECT {_name(column)}, file_row_number FROM {source} WHERE file_row_number = ?",
            [int(row)],
        ).fetchall()
    if not found:
        raise views.BadPage(f"no row {row} in {table}")
    (value,) = _as_returned(text, table, [column], found)[0]
    return value if isinstance(value, str) else json.dumps(value)


def _typed(db: Any, text: Source, table: str) -> tuple[str, dict[str, str]]:
    """Where ``table`` of a stored result is loaded in ``db``, and its columns' types:
    ``views.BadPage`` naming its tables when it has none so named."""
    found = {t.name: t for t in _loaded(db, table, text, only=table)}
    if table not in found:
        raise views.BadPage(f"no table {table!r}: its tables are {', '.join(found)}")
    loaded = found[table]
    types = db.execute(f"SELECT column_name, column_type FROM (DESCRIBE {loaded.table})").fetchall()
    return f"read_parquet({_quoted(loaded.file)}, file_row_number = true)", dict(types)


def _body(
    filtered: str, columns: list[str], group: Sequence[str], sums: Sequence[str]
) -> tuple[list[str], str, list[str]]:
    """A page's columns, its rows' SQL (over ``filtered``: a table and its conditions) and what
    orders them last, so a page is the same each time: its groups, or the table's order."""
    if not group:
        listed = ", ".join(map(_name, columns))
        return columns, f"SELECT {listed}, file_row_number AS __row FROM {filtered}", ["__row"]
    grouped = list(map(_name, group))
    listed = ", ".join([*grouped, *(f"sum({_name(c)}) AS {_name(c)}" for c in sums)])
    return (
        [*group, *sums],
        f"SELECT {listed} FROM {filtered} GROUP BY {', '.join(grouped)}",
        grouped,
    )


def _known(table: str, types: Mapping[str, str], named: Sequence[str], sums: Sequence[str]) -> None:
    """``views.BadPage`` for a column ``table`` lacks, or a text column summed."""
    for name in named:
        if name not in types:
            raise views.BadPage(
                f"no column {name!r} in {table}: its columns are {', '.join(types)}"
            )
    for name in sums:
        if types[name] == "VARCHAR":
            raise views.BadPage(f"the column {name!r} of {table} is text: it has no sum")


def _conditions(
    types: Mapping[str, str], where: Sequence[tuple[str, str, str]], search: str | None
) -> tuple[list[str], list[str]]:
    """A page's conditions in SQL (:func:`page_of`) and their values, as parameters."""
    conditions, params = [], []
    for name, op, value in where:
        if op == "contains":
            conditions.append(f"contains(lower(CAST({_name(name)} AS VARCHAR)), lower(?))")
        elif op in OPS:
            _comparable(name, types[name], value)
            conditions.append(f"{_name(name)} {OPS[op]} TRY_CAST(? AS {types[name]})")
        else:
            raise views.BadPage(f"no operator {op!r}: they are {', '.join(OPS)}, contains")
        params.append(value)
    if search:
        texts = [c for c, kind in types.items() if kind == "VARCHAR"]
        said = " OR ".join(f"contains(lower({_name(c)}), lower(?))" for c in texts)
        conditions.append(f"({said or 'false'})")
        params += [search] * len(texts)
    return conditions, params


#: The column types a value compared with must be a number for.
NUMBERS: Final = ("BIGINT", "DOUBLE", "DECIMAL")


def _comparable(name: str, kind: str, value: str) -> None:
    """``views.BadPage`` for a value that is no number compared with a number column, which
    would match nothing, unsaid."""
    if kind.startswith(NUMBERS):
        try:
            float(value)
        except ValueError:
            raise views.BadPage(f"the column {name!r} holds numbers: {value!r} is none") from None


def _asked(*asked: Any) -> str:
    """What a page asks (its table, columns, filters, sort, groups and sums), as the short
    hash a cursor holds: a cursor pages the query it came from, no other."""
    said = json.dumps(asked, sort_keys=True, default=str).encode()
    return hashlib.blake2b(said, digest_size=6).hexdigest()


def _cursor(offset: int, asked: str) -> str:
    """A page's cursor: where it starts, for the page asked (:func:`_asked`), as an opaque
    token (a result's content never changes, so the same cursor is the same page)."""
    said = json.dumps({"o": offset, "q": asked}).encode()
    return base64.urlsafe_b64encode(said).decode().rstrip("=")


#: The furthest a cursor starts: a row number DuckDB holds (a 64-bit offset).
CURSOR_MOST: Final = 2**63 - 1


def _offset(cursor: str | None, asked: str) -> int:
    """Where a page starts (:func:`_cursor`); ``views.BadPage`` for a cursor no page gave, or
    another page's (:func:`_asked`)."""
    if cursor is None:
        return 0
    try:
        found = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        offset, query = found["o"], found["q"]
    except (ValueError, KeyError, TypeError):
        offset = query = None
    if not isinstance(offset, int) or isinstance(offset, bool) or not 0 <= offset <= CURSOR_MOST:
        raise views.BadPage(f"no page has the cursor {cursor!r}")
    if query != asked:
        raise views.BadPage(f"the cursor {cursor!r} is another page's cursor: ask that page")
    return offset


#: The values of the tables pages were served of last, each as its result held it, by the
#: result's content and the table (:func:`_as_returned`).
_RETURNED: LRU[tuple[bytes, str], tuple[list[str], list[list[Any]]] | None] = LRU(4)


def _as_returned(
    text: Source, table: str, columns: list[str], rows: Sequence[Sequence[Any]]
) -> list[list[Any]]:
    """A page's ``rows`` (each its ``columns``' values, then its row number in the table),
    each value as the JSON result held it — a numeric-looking text a text, a nested object or
    array as JSON, not its text — where the typing a query reads changed it; a result that is
    no JSON, or streamed (past :data:`STREAM_CHARS`), as typed. Each table's values are read
    once a content (:data:`_RETURNED`)."""
    held = _held_values(text, table) if isinstance(text, str) else None
    if held is not None:
        names, values = held
        at = [names.index(c) for c in columns]
        try:
            return [[_plain(values[row[-1]][n]) for n in at] for row in rows]
        except RecursionError:  # a cell nested past what is walked: the typed cells
            pass
    return [[_plain(v) for v in row[:-1]] for row in rows]


def _held_values(text: str, table: str) -> tuple[list[str], list[list[Any]]] | None:
    """``table``'s columns and every row's values as its JSON result holds them, in the
    table's order (:meth:`JsonPart.held`); ``None`` for no such table, or a result streamed."""
    key = (Typed.key(text), table)
    if key not in _RETURNED:
        parts = json_parts(text, key[0]) if len(text) <= STREAM_CHARS else None
        part = next((p for p in parts or () if p.name == table), None)
        found = (
            None if part is None or part.backend else (part.columns(), part.held(_read_whole(text)))
        )
        _RETURNED[key] = found
    return _RETURNED[key]


def _plain(value: Any) -> Any:
    """A cell as strict JSON holds it: a decimal as a number; a number JSON has no value for
    (NaN, an infinity) as the text a JSON parser that reads one writes it with (``NaN``,
    ``Infinity``), not missing; inside an object or an array too."""
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return [_plain(v) for v in value] if isinstance(value, list) else value
