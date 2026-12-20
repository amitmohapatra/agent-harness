"""Large tool results where the framework has no cut of its own or a longer one (OpenAI Agents;
Claude, its limit raised past this one; Kimi, read at its own shorter cut; ``ReAct`` without a
backend, a ``create_agent`` graph with ``middleware()``): the convention
Deep Agents' ``FilesystemMiddleware`` gives ``ReAct`` with a backend and Deep Agents, so a
model reads one convention everywhere — without importing Deep Agents (an optional extra).

A result over :data:`MAX_CHARS` (Deep Agents' 20,000 tokens, at 4 characters each) is kept
whole in the run's journal (``Journal.results``: it stays readable for the rest of the run,
across a pause and on another worker; for its conversation's later turns on any server, an
artifact of its run, named by the checkpoint the run keeps past its end:
``Journal.result_refs``), and the model reads Deep Agents' stub in its place: the
path the result was saved at (``/large_tool_results/<id>``, the id naming its content) and its
first and last lines, numbered. ``read_file`` (Deep Agents' contract: ``file_path``,
``offset`` the line to start from, 0-indexed, ``limit`` the most lines, 100 by default) pages
it, at most :data:`PAGE_CHARS` at a time, each page saying where the next starts. A line
longer than :data:`MAX_LINE` characters reads as several (Deep Agents' ``read_file`` numbers
their parts 5.1, 5.2… in one page): a one-line JSON result pages too.

``query_result`` (``tools.query``) runs read-only SQL over its rows — a count, a sum, a filter,
a top-N or a group over every row, exact — and the stub says so before its preview, naming the
table's columns; a run with a sandbox is also told the result is a file there to run code over
(:data:`CODE`: the sandbox writes every kept result in, ``SandboxSource.with_results``).

A run without ``results`` (``without={"results"}``: :func:`used`) has none of this: a result is
the framework's whole, as the tool returned it, nothing is kept for the model, no reader is
offered, and a call of one is refused as an unoffered tool's.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Protocol

from trellis.contracts import ToolCall, ToolNotFoundError, ToolOutcome, ToolSpec, ToolStatus
from trellis.harness import snapshots
from trellis.harness.bounded import LRU
from trellis.harness.history import Said
from trellis.harness.journal import Journal, ResultRef, call_key, content_key, stored_text
from trellis.harness.runtime import current
from trellis.harness.task_tools import UNFINISHED, outdated
from trellis.harness.tools import bridge, query
from trellis.harness.tools.base import Tool, arguments_problem, execute, not_run
from trellis.harness.tools.convert import NO_TOOL, text_of

if TYPE_CHECKING:
    from trellis.harness.chats import Steps

#: The most characters a result is read as it is; a longer one is kept and previewed.
MAX_CHARS: Final = 20_000 * 4
#: The rows from which a table read whole is also kept, ``query_result`` computing over it
#: (:func:`tabled`): a small model counts, adds up and ranks a few dozen rows by hand wrongly
#: (the holistic run: 748 distinct SKUs counted where there were 740, a 237-row join summed
#: £18,533 off), and the query is exact. A handful is enough to go wrong: from two 8-row
#: summaries a model divided £1,123,571.70 by 11,978 units by hand and was a penny off in 4 of
#: 9 runs (``planning-03``); told here to compute with the query, 0 of 9. (It was 30 rows.)
TABLE_ROWS: Final = 5
#: What a table read whole says after its rows (then :data:`QUERY`).
TABLED: Final = "These {rows} rows are also saved at {path}. "
#: Where a kept result is read (Deep Agents' ``/large_tool_results/<call id>``).
PREFIX: Final = query.KEPT_PREFIX.rstrip("/")
#: The most characters of results the conversations' earlier turns saved that an agent keeps
#: in this process for their later turns (:class:`Conversations`: what one query may load).
KEPT_CHARS: Final = query.LOAD_CHARS
#: The longest line read as one, and the most of a line a preview shows.
MAX_LINE: Final = 5_000
PREVIEW_LINE: Final = 1_000
#: The lines a preview shows from the head and from the tail.
HEAD: Final = 5
TAIL: Final = 5
#: The tool that pages a kept result, the lines it reads by default, and the most characters
#: one page holds — a kept result's and a cleared one's alike.
READ_FILE: Final = "read_file"
READ_LINES: Final = 100
PAGE_CHARS: Final = 20_000
#: How ``read_file`` pages what it reads, said in each of its descriptions.
READ_FILE_PAGES: Final = (
    f"By default it reads up to {READ_LINES} lines from the start; use offset (the line to "
    "start from, 0-indexed) and limit (the most lines) to page through it instead of reading "
    "it whole."
)
READ_FILE_DESCRIPTION: Final = (
    "Reads a large tool result that was saved to a file: the tool message gives its path "
    f"and a preview. {READ_FILE_PAGES}"
)
#: Its description in a run whose framework opens the kept results and its chat's kept files
#: with its own file tools, in the folder it works in (:func:`opens_own`): what they cannot.
READ_FILE_OWN_DESCRIPTION: Final = (
    "Reads what your own file tools cannot open: an earlier run's addresses (/runs/...), the "
    "user's files of every chat (/files lists them), a kept result or file whose message names "
    f"read_file, and a kept workbook (.xlsx) as rows. {READ_FILE_PAGES}"
)
READ_FILE_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "file_path": {"type": "string", "description": "The path the tool message gives."},
        "offset": {"type": "integer", "description": "The line to start from (0-indexed)."},
        "limit": {"type": "integer", "description": "The most lines to read."},
    },
    "required": ["file_path"],
    "additionalProperties": False,
}

#: How a result Deep Agents (or :func:`readable`) saved to a file reads in its place: its stub.
EVICTED: Final = "Tool result too large"
#: What a stub says first: the kept rows are a table that ``query_result`` computes over
#: (``tools.query``) — a count, a sum, a filter, a top-N or a group, exact, with no sandbox.
QUERY: Final = (
    "Its rows are the table {table} (columns: {columns}). For a count, a sum, an average, a "
    'filter, a ranking or a group over them, call query_result(file_path="{path}", '
    'sql="SELECT ... FROM {table} ..."): it computes over every row, exactly. Every result '
    "this run saved is a table of the same query, named by its tool, so one query can JOIN "
    "them. Do not add up, divide or rank rows yourself: with sql alone, query_result computes "
    "with figures you already have (SELECT 1250.50 / 37). {private}"
)
#: What a kept result's note says of its path: the run's own working copy, which the user
#: cannot reach (a model offered one as an export to open in Excel).
PRIVATE: Final = (
    "The path is this run's own working copy, for read_file and query_result: the user cannot "
    "open or download it, so never offer it to them as a file."
)
#: :data:`PRIVATE` in a run whose ``query_result`` saves a file for the user (``query.saving``):
#: what does give them one, in place of "never offer it" — told only that, a model answered
#: "I can't create an Excel file" with ``save_as`` offered (``cantdo-03``: graph, ReAct).
PRIVATE_SAVING: Final = (
    "The path is this run's own working copy, for read_file and query_result: the user cannot "
    "open or download it; its save_as saves one they can."
)
#: Deep Agents' tool that runs a command on its backend (a sandbox's: ``ReAct(backend=sandbox())``).
EXECUTE: Final = "execute"
#: What a kept result's note adds for a run with a sandbox, after the query's: the result is a
#: file there, for what a query does not do. The rows' arithmetic is ``query_result``'s alone
#: (:data:`QUERY`: exact decimals) — both notes said it once, and code in floats was a row off.
CODE: Final = (
    "The whole result is also the file {path} in your sandbox, for what a query cannot make: "
    "a chart, a formatted workbook, a script of your own. Read that file in code with {tool}; "
    "never type its values into a command."
)
#: Deep Agents' stub for a large result (``_message_eviction._TOO_LARGE_TOOL_MSG``).
STUB_READ: Final = """You can read the result from the filesystem by using the read_file tool, but make sure to only read part of the result at a time.

You can do this by specifying an offset and limit in the read_file tool call. For example, to read the first 100 lines, you can use the read_file tool with offset=0 and limit=100."""  # noqa: E501 - Deep Agents' text, as it is
STUB: Final = f"""Tool result too large, the result of this tool call {{tool_call_id}} was saved in the filesystem at this path: {{file_path}}

{STUB_READ}

{{preview_note}}

{{content_sample}}
"""  # noqa: E501 - Deep Agents' text, as it is
#: The stub of a result that is a file in the agent's own folder (``query.told_path``): opened
#: with its own file tools, in place of ``read_file``.
OWN_STUB: Final = STUB.replace(
    STUB_READ,
    "Open that file with your own file tools, a part at a time: a range of its lines, or a "
    "search in it.",
)
#: How a stub's preview starts (Deep Agents' text).
PREVIEW: Final = "Here is a preview showing the head and tail of the result"
MARKER: Final = "... [{omitted_lines} lines truncated] ..."
OMITTED: Final = (
    f"lines of the form `{MARKER.format(omitted_lines='N')}` indicate omitted lines in the "
    "middle of the content"
)
CLIPPED: Final = (
    f"the output contains lines longer than {PREVIEW_LINE} characters; this preview shows only "
    f"their first {PREVIEW_LINE} characters"
)


def used(runtime: Any = None) -> bool:
    """Whether ``runtime``'s run (else the current one) keeps large results for its model
    (``without={"results"}`` turns it off); outside a run, nothing is kept either way."""
    uses = getattr(runtime or current(), "uses", None)  # a test's stand-in run says nothing
    return uses is None or uses("results")


def readable(
    output: Any,
    tool: str | None = None,
    most: int = MAX_CHARS,
) -> str:
    """A tool's result (``tool``'s, when named) as the model of the current run reads it: its
    text, or — longer than ``most`` (:data:`MAX_CHARS`; less for a framework that keeps a
    shorter result itself, Kimi's ``Profile.results``: the harness keeps it first), with
    what :func:`tabled` adds to a table counted — the stub naming where it is kept, with a
    preview."""
    text = text_of(output)
    told = tabled(text, tool, most) if fits(text, most) else None
    if told is not None and fits(told, most):  # a table with its note after it too
        return told
    path = keep(text, tool=tool)
    runtime = current()
    if path is None or runtime is None:
        return text
    rows = query.document(text) in (None, query.MARKUP)  # else: no code over rows either
    told = query.told_path(path, runtime)  # the file the agent's own tools open (a CLI's)
    table = table_said(told, text, query.tables(runtime)[path])
    code = coding_tool() if rows else None
    return _stub(path.rsplit("/", 1)[1], told, _lines(text), code=code, table=table, kept=path)


def private(path: str) -> str:
    """What a kept result's note says of its path (``path``, as told) in the current run:
    :data:`PRIVATE_SAVING` where ``query_result`` saves a file for the user
    (``query.saving``), else :data:`PRIVATE` — naming who reads it (``query.read_by``)."""
    return query.read_by((PRIVATE, PRIVATE_SAVING)[query.saving(current())], path)


def table_said(path: str, text: str, name: str) -> str:
    """What a kept result's stub says of its rows: the table they are in a query (``name``) and
    its columns (:data:`QUERY`); or, when ``text`` holds none (a PDF, an image, binary data),
    where to compute instead."""
    what = query.document(text)
    if what is not None and what != query.MARKUP:  # no rows: where to compute instead
        return f"{query.not_rows(path, what)} {private(path)}"
    parts = query.parts_of(text)
    table = QUERY.format(
        table=name,
        columns=", ".join(parts[0][1]),
        path=path,
        private=private(path),
    ) + query.also(parts, name)
    # markup: its lines, said first
    return table if what is None else f"{query.MARKED.format(path=path)} {table}"


#: How :data:`QUERY` names a result's table, and what a shortened mark says where it stops.
_NAMED: Final = QUERY.split("{table}", 1)[0]
SHORTENED: Final = " …[{left} more characters of this note left out to fit the window]"


def shortened(mark: str, room: int) -> str:
    """A mark — what stands in a request for a result it does not show (a cleared result's
    line, a stub with its preview) — in about ``room`` characters: its start kept, through the
    path and the table it names at least, and what is left out counted. A mark is no result:
    nothing of it is kept to read again (cut as one, its "rest" was the mark's own text, and a
    model that read it found no rows)."""
    named = mark.find(_NAMED)
    least = mark.find(" ", named + len(_NAMED)) if named >= 0 else mark.find("\n")
    keep = max(room, least if least >= 0 else len(mark))
    if keep + len(SHORTENED) >= len(mark):
        return mark
    return f"{mark[:keep]}{SHORTENED.format(left=len(mark) - keep)}"


def stub_tabled(stub: str, table: str, code: str | None = None) -> str:
    """Deep Agents' own ``stub`` of a result it saved, saying ``table`` (:func:`table_said`)
    and, for a run with a shell, ``code`` (:data:`CODE`) before its preview, as the
    harness's stubs do (:func:`_stub`)."""
    said = f"{table}\n\n{code}" if code else table
    head, found, preview = stub.partition(f"\n\n{PREVIEW}")
    return f"{head}\n\n{said}{found}{preview}" if found else f"{stub.rstrip()}\n\n{said}"


def fits(text: str, most: int) -> bool:
    """Whether ``text`` is at most ``most`` characters, as Python counts them and as a
    JavaScript agent does (UTF-16 code units: a character past the Basic Multilingual Plane,
    an emoji, is two): read whole, it is read whole by either."""
    if len(text) > most:
        return False
    return 2 * len(text) <= most or len(text.encode("utf-16-le", "surrogatepass")) // 2 <= most


def tabled(
    text: str,
    tool: str | None = None,
    most: int = MAX_CHARS,
) -> str:
    """``text`` read whole, as it is — and, when it is a table of :data:`TABLE_ROWS` rows or
    more (``tools.query.rows_of``: CSV with a header, or JSON objects), kept as well, followed
    by where and how ``query_result`` computes over its rows, so a count, a sum or a ranking is
    exact rather than done by hand. Parsed only when long enough to hold that many rows; a text
    over ``most`` is the cut's (:func:`readable`, or the framework's own), not this; a run
    without ``results`` (:func:`used`) reads it as it is."""
    runtime = current()
    if runtime is None or len(text) < TABLE_ROWS * MIN_ROW_CHARS or not fits(text, most):
        return text
    if not used():  # a run without ``results`` keeps no table for a query
        return text
    columns, rows = query.rows_of(text)
    if len(rows) < TABLE_ROWS or columns == ["line"]:
        return text
    kept = keep(text, tool=tool)
    assert kept is not None  # in a run
    name = query.tables(runtime)[kept]
    path = query.told_path(kept, runtime)  # the file the agent's own tools open (a CLI's)
    table = QUERY.format(
        table=name,
        columns=", ".join(query.column_names(columns)),
        path=path,
        private=private(path),
    ) + query.also(query.parts_of(text), name)
    code = coding_tool()  # a sandbox holds the kept file too (``SandboxSource.with_results``)
    # the sandbox's tool reads it by its own name, which the sandbox holds
    there = "" if code is None else f" {CODE.format(path=kept, tool=code)}"
    return f"{text}\n\n{TABLED.format(rows=len(rows), path=path)}{table}{there}"


def noted(text: str) -> tuple[str, str]:
    """``text`` (a tool's result as the model reads it) and the note :func:`tabled` put after
    it — where it is kept and the table to query — apart (``""``: none): what a cut keeps."""
    at = text.rfind("\n\n" + TABLED.split("{", 1)[0])
    return (text, "") if at < 0 else (text[:at], text[at:])


#: The fewest characters a table's row takes (``a,1`` and its line break): a shorter text
#: cannot hold :data:`TABLE_ROWS` rows, and is not parsed.
MIN_ROW_CHARS: Final = 4


def keep(text: str, *, tool: str | None = None) -> str | None:
    """``text`` kept whole in the current run's journal, where ``read_file`` pages it (and the
    run's sandbox finds it: ``sandbox.SandboxSource``), and the path it is kept at — named by
    its content, so the same text is kept once; ``None`` outside a run. ``tool``: what its
    table is named in a query (``tools.query.tables``) — the tool that returned it, and, of a
    reply's several calls of that tool, what this one asked (``middleware._table``). ``None``
    in a run without ``results`` too (:func:`used`)."""
    runtime = current()
    if runtime is None or not used():
        return None
    journal = runtime.replay.journal
    path = f"{PREFIX}/{content_key('result', text)}"
    if path not in journal.results:
        path = _alike(journal, text, path)
    journal.results.setdefault(path, text)
    query.on_disk(
        path, journal.results[path], runtime
    )  # a file where a CLI's own tools open it, if one has
    if tool is not None and getattr(runtime, "kept_from", None) is not None:
        runtime.kept_from.setdefault(path, tool)
    # the name its table is told by, kept with it in the journal (``shown.base_of`` reads it):
    # an attempt's tool names are its own, and a resumed one, or a click's turn, had none
    if path not in journal.named:
        journal.named[path] = query.tables(runtime)[path]
    if getattr(runtime, "kept_at", None) is not None:
        runtime.kept_at.setdefault(path, snapshots.now())  # when it was fetched
    return path


def _alike(journal: Any, text: str, path: str) -> str:
    """The path ``text`` is kept at: that of a result the run kept already which is the same
    JSON in another key order (``Journal.alike``: a call replayed from the journal on a
    resume), else ``path`` — noted as its JSON's, for a replay of it later."""
    if text[:1] not in "[{":
        return path
    try:
        same = json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    except ValueError:
        return path
    return journal.alike.setdefault(content_key("result", same), path)


def ref_of(path: str) -> str:
    """A kept result's reference: the content name its path ends in (:func:`keep`)."""
    return path.rsplit("/", 1)[1]


async def stored(harness: Any, tenant: str, run_id: str, ref: str) -> str | None:
    """The result the run ``run_id`` keeps under the reference ``ref`` (:func:`ref_of`): while
    it works in this process, as it keeps it now (a result kept since its last save is in no
    saved journal yet); else as its last save left its journal: stored by reference (read
    from its parts, ``journal.stored_text``) or whole; ``None`` when the run keeps none so
    named. For a reader with no run of its own (a page of it, by its run's id); the run's own
    user is the caller's to check."""
    path = f"{PREFIX}/{ref}"
    working = _working(harness, tenant, run_id, path)
    if working is not None:
        return working
    runs = harness.runs
    record = await runs.get(run_id, tenant=tenant)
    if record is None:
        return None
    journal = await Journal.read(record.checkpoint, runs.artifacts, tenant=tenant)
    if path in journal.results:
        return journal.results[path]
    found = journal.stored.get(path) or journal.result_refs.get(path)
    return None if found is None else await stored_text(runs.artifacts, found, tenant=tenant)


def _working(harness: Any, tenant: str, run_id: str, path: str) -> str | None:
    """The result a run working in this process keeps now at ``path``; ``None``: none."""
    for agent in harness.agents.values():
        runtime = agent.running.get(run_id)
        if runtime is not None and runtime.tenant == tenant and path in query.saved(runtime):
            return query.saved(runtime)[path]
    return None


async def kept_by(runtime: Any, ref: str) -> str | None:
    """The result ``runtime``'s run reads under the reference ``ref`` — its own (held in this
    process, else read from the run store as :func:`stored` reads it), or its conversation's
    earlier turns' (``tools.query.kept_result``) — or ``None``."""
    try:
        return await query.kept_result(runtime, f"{PREFIX}/{ref}")
    except query.ResultGone:
        return None


def line_at(text: str, chars: int) -> int:
    """The line (0-indexed, as ``read_file`` numbers them: :func:`_lines`) that character
    ``chars`` of ``text`` is on — where reading on from the first ``chars`` characters starts."""
    head = text[:chars]
    if not head or head.endswith(("\n", "\r")):
        return len(_lines(head))
    return len(_lines(head)) - 1


def coding_tool() -> str | None:
    """The tool the current run runs code with in its sandbox — the sandbox's own tool
    (``sandbox().tools()``), by the name the run is offered it (``Runtime.shell``: the
    framework's own shell in its place), else Deep Agents' ``execute`` on the run's sandbox —
    or ``None``: a kept result is a file there too, which code counts, sums, filters and ranks
    whole. Deep Agents' ``execute`` on a backend of the agent's own (``Agent.codes``
    ``"own"``, not the run's sandbox: ``Adapter.boxed``) is none: the harness writes no file
    there, and a note naming one sent the model to a file that was not there."""
    runtime = current()
    if runtime is None:
        return None
    from trellis.harness.sandbox import EXEC  # noqa: PLC0415 - the sandbox imports the tools

    if EXEC in runtime.toolbox:
        return getattr(runtime, "shell", None) or EXEC
    if EXECUTE not in runtime.native:
        return None
    agent = runtime.agent
    ours = agent.codes == "default" or agent.adapter.boxed(agent.target)
    return EXECUTE if ours else None


def kept() -> bool:
    """Whether the current run keeps a result to read (its own — held here, or stored by
    reference as it saved, ``Journal.stored`` — or one its conversation's earlier turns kept:
    held here, or by reference, ``Journal.result_refs``), was told of files
    kept for its user (``tools.stored``), or of past results an earlier conversation's steps
    name (``Runtime.past_results``), or given an earlier run's addresses (``Runtime.runs_told``):
    ``read_file`` and ``query_result`` are offered then — never in a run without ``results``."""
    runtime = current()
    if runtime is None or not used():
        return False
    return (
        bool(query.saved(runtime))
        or bool(runtime.replay.journal.result_refs)
        or bool(getattr(runtime.replay.journal, "stored", None))  # its own, stored as it saved
        or getattr(runtime, "files_note", None) is not None
        or bool(getattr(runtime, "past_results", ()))
        or getattr(runtime, "runs_told", False)
    )


class Conversations:
    """What each conversation's turns left for its later turns, kept in this process
    (``Agent.results``) — as a framework's own thread keeps it (Deep Agents' files in its
    state, a checkpointer's messages): the large results they saved, the graph state its last
    turn ended with where the graph's thread is its run (``adapters.langgraph.CARRIED``), and
    each turn's transcript — its question, tool calls, their results and its answer
    (``conversation.earlier``: the earlier turns with memory off, which tools' results are out
    of date with memory on, ``Agent.earlier_stale``). The least
    recently used conversation is forgotten past :data:`KEPT_CHARS` in all. A turn on another
    worker, or after a restart, finds none here: it reads the large results by the reference
    the conversation's newest turn handed on (``Journal.result_refs``, ``tools.query.load``),
    its history is each turn's question and answer from the run store, and its graph starts
    with the state the file store keeps of its last turn (``pipeline``: kept there too)."""

    def __init__(self, most: int = KEPT_CHARS) -> None:
        self.most = most
        self.chars = 0
        self._kept: OrderedDict[str, _Kept] = OrderedDict()
        #: each run's tool calls as said, by run (``chats.steps_of``): from its journal where
        #: it ran here, else as its event log was read here once
        self.steps: LRU[str, Steps] = LRU()
        #: the large results each checkpoint a turn kept past its end hands on, by reference,
        #: by that checkpoint (``pipeline._piece``: it names its content, so it is one journal
        #: wherever it is read): of a turn that ended here, else as it was read here once
        #: with the names its tables were told by (``Journal.named``)
        self.handed: LRU[str, tuple[dict[str, ResultRef], dict[str, str]]] = LRU()

    def of(self, conversation: str) -> tuple[dict[str, str], dict[str, str]]:
        """The results ``conversation``'s earlier turns saved, by path, and the tool each came
        from (its table's name in a query)."""
        found = self._found(conversation)
        return (found.texts, found.tools) if found is not None else ({}, {})

    def calls(self, conversation: str) -> dict[str, tuple[str, dict[str, Any]]]:
        """The call each result ``conversation``'s earlier turns kept is of, by path."""
        found = self._found(conversation)
        return dict(found.calls) if found is not None else {}

    def turns(self, conversation: str) -> dict[str, list[Said]]:
        """The transcripts of ``conversation``'s earlier turns kept here, by run."""
        found = self._found(conversation)
        return found.turns if found is not None else {}

    def state(self, conversation: str) -> dict[str, Any]:
        """The graph state ``conversation``'s last turn ended with, by channel."""
        found = self._found(conversation)
        return found.state if found is not None else {}

    def left(self, conversation: str, state: Mapping[str, Any]) -> None:
        """The graph state a turn of ``conversation`` ended with (``state``, by channel), kept
        for its next turn over what is kept (:func:`merged`): a turn that ended while this
        one waited for an approval, or still worked, loses nothing of its own."""
        kept = self._kept.setdefault(conversation, _Kept())
        self._kept.move_to_end(conversation)
        state = merged(kept.state, state)
        self.chars += _held(state) - _held(kept.state)
        kept.state = state
        self._bounded()

    def add(
        self,
        conversation: str,
        texts: Mapping[str, str],
        tools: Mapping[str, str],
        calls: Mapping[str, tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        """A turn's saved results (``texts``) and their tools, kept for ``conversation``; and
        the call each of its results is of (``calls``), its framework's own too."""
        kept = self._kept.setdefault(conversation, _Kept())
        kept.calls.update(calls or {})
        self._kept.move_to_end(conversation)
        for path, text in texts.items():
            if path not in kept.texts:
                kept.texts[path] = text
                self.chars += len(text)
        kept.tools.update({p: t for p, t in tools.items() if p in kept.texts})
        self._bounded()

    def said(self, conversation: str, run_id: str, transcript: Sequence[Said]) -> None:
        """Run ``run_id``'s transcript, kept for ``conversation`` (an attempt's replaces the
        one before it)."""
        kept = self._kept.setdefault(conversation, _Kept())
        self._kept.move_to_end(conversation)
        self.chars -= _size(kept.turns.get(run_id, ()))
        kept.turns[run_id] = list(transcript)
        self.chars += _size(transcript)
        self._bounded()

    def _found(self, conversation: str) -> _Kept | None:
        found = self._kept.get(conversation)
        if found is not None:
            self._kept.move_to_end(conversation)
        return found

    def _bounded(self) -> None:
        while self.chars > self.most:
            _, gone = self._kept.popitem(last=False)
            self.chars -= sum(map(len, gone.texts.values())) + sum(map(_size, gone.turns.values()))
            self.chars -= _held(gone.state)


@dataclass
class _Kept:
    """One conversation's: its saved results, their tools, its turns' transcripts by run, the
    graph state its last turn ended with."""

    texts: dict[str, str] = field(default_factory=dict)
    tools: dict[str, str] = field(default_factory=dict)
    #: the call each result is of — its tool and arguments — by path: a result its framework
    #: kept itself (Deep Agents' in its graph's state) too, which ``texts`` does not hold
    calls: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    turns: dict[str, list[Said]] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)


def _size(transcript: Iterable[Said]) -> int:
    return sum(len(s.content) for s in transcript)


def _held(state: Mapping[str, Any]) -> int:
    """The characters a kept graph state counts for (none kept: none)."""
    return len(repr(state)) if state else 0


def merged(kept: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    """``kept`` with ``state`` over it, channel by channel: a channel both hold as a mapping
    (Deep Agents' tasks, by their ids) keeps the entries of both — of an entry both have, the
    one updated last (:func:`_later`), so two turns that overlap and change one task lose
    neither's update, whichever ends last —, less the tasks that ended long ago
    (:func:`_recent`); any other channel is ``state``'s."""
    out = {**kept, **state}
    for name, value in state.items():
        before = kept.get(name)
        if not isinstance(value, Mapping):
            continue
        both: Mapping[str, Any] = value
        if isinstance(before, Mapping):
            both = {
                key: _later(before[key], entry) if key in before else entry
                for key, entry in value.items()
            } | {key: entry for key, entry in before.items() if key not in value}
        out[name] = _recent(both)
    return out


#: A task's statuses by how far along they are: at the same second, the further one stands.
_FURTHER: Final = {status: n for n, status in enumerate(UNFINISHED)}
#: The most ended tasks a conversation's list keeps: those updated last. A task's record says
#: it ended once the conversation was told so, and an older one is known to nobody's next
#: step — without this the list would hold every task the conversation ever started.
ENDED_KEPT: Final = 50


def _recent(tasks: Mapping[str, Any]) -> Mapping[str, Any]:
    """``tasks`` (Deep Agents' ``AsyncTask`` records, by id) without the ended ones past the
    :data:`ENDED_KEPT` updated last: every unfinished task stays."""
    ended = [
        key
        for key, task in tasks.items()
        if isinstance(task, Mapping) and "status" in task and task["status"] not in _FURTHER
    ]
    if len(ended) <= ENDED_KEPT:
        return tasks
    ended.sort(key=lambda key: str(tasks[key].get("last_updated_at", "")), reverse=True)
    dropped = set(ended[ENDED_KEPT:])
    return {key: task for key, task in tasks.items() if key not in dropped}


def _later(kept: Any, given: Any) -> Any:
    """Of two records of one task (Deep Agents' ``AsyncTask``), the one of the later run when
    one says a follow-up came after the other's run (``task_tools.outdated``: a turn that read
    the run the follow-up replaced ends after the turn that sent it); else the one updated
    last: its ``last_updated_at`` (ISO 8601, so ordered as text), then — at the same second —
    its status the further (an ended one past one still at work), else ``given``. Anything
    else: ``given``."""
    if not (isinstance(kept, Mapping) and isinstance(given, Mapping)):
        return given
    if outdated(kept, given):
        return kept
    if outdated(given, kept):
        return given

    def order(task: Mapping[str, Any]) -> tuple[str, int]:
        return str(task.get("last_updated_at", "")), _FURTHER.get(str(task.get("status")), 3)

    return kept if order(kept) > order(given) else given


def read(args: dict[str, Any], *, text: str | None = None) -> str:
    """``read_file``: a page of a kept result, as the model asked for it (``args``) — or of
    ``text``, a cleared result the graph's state keeps (:func:`read_file`)."""
    problem = arguments_problem(READ_FILE_SCHEMA, args)
    if problem is not None:
        return not_run(READ_FILE, problem)
    return read_file(**args, text=text)


def read_file(
    file_path: str, offset: int = 0, limit: int = READ_LINES, *, text: str | None = None
) -> str:
    """Lines ``offset`` on (at most ``limit``, and :data:`PAGE_CHARS`) of the result kept at
    ``file_path`` — or of ``text`` given for it (a result cleared from the request, which the
    graph's state keeps: ``middleware.HarnessTools``) — numbered, then where the next page
    starts. The one paging every read-back uses."""
    runtime = current()
    path = query.kept_path(file_path, runtime)
    if text is None and runtime is not None:
        text = query.saved(runtime).get(path)
    if text is None:
        return query.not_found(path, runtime)
    return page(text, query.told_path(path, runtime), offset, limit)


def page(text: str, path: str, offset: int = 0, limit: int = READ_LINES) -> str:
    """Lines ``offset`` on (at most ``limit``, and :data:`PAGE_CHARS`) of ``text``, read at
    ``path``, numbered, then where the next page starts."""
    lines = _lines(text)
    start = max(0, offset)
    if start >= len(lines):
        return f"Error: Line offset {offset} exceeds file length ({len(lines)} lines)"
    last = min(len(lines), start + max(1, limit))
    width = len(str(last))
    shown: list[str] = []
    size = 0
    for number in range(start, last):
        row = f"{number + 1:>{width}}  {lines[number]}"
        if shown and size + len(row) > PAGE_CHARS:
            break
        shown.append(row)
        size += len(row) + 1
    end = start + len(shown)
    page = "\n".join(shown)
    if end < len(lines):
        page += f'\n…[{len(lines) - end} more lines: {READ_FILE}(file_path="{path}", offset={end})]'
    return page


def _lines(text: str) -> list[str]:
    """The lines a kept result is read by: a longer line than :data:`MAX_LINE`, in parts."""
    return [
        line[start : start + MAX_LINE]
        for line in text.splitlines()
        for start in range(0, max(1, len(line)), MAX_LINE)
    ]


def _stub(
    ident: str, path: str, lines: list[str], *, code: str | None, table: str, kept: str = ""
) -> str:
    """Deep Agents' stub: the path, and the head and tail lines, each at most
    :data:`PREVIEW_LINE` characters (a kept result has more lines than :data:`HEAD` and
    :data:`TAIL`: none is longer than :data:`MAX_LINE`) — and, before the preview, its rows as
    the table ``query_result`` computes over (``table``: :data:`QUERY`) and, for a run with a
    sandbox (``code``: its tool), that the file is there to run code over (:data:`CODE`), by
    the result's own name (``kept``; else ``path``), which the sandbox holds."""
    head, tail = lines[:HEAD], lines[-TAIL:]
    marker = MARKER.format(omitted_lines=len(lines) - HEAD - TAIL)
    sample = f"{_numbered(head, 1)}\n{marker}\n{_numbered(tail, len(lines) - TAIL + 1)}"
    clipped = any(len(line) > PREVIEW_LINE for line in (*head, *tail))
    caveats = "; ".join([OMITTED, CLIPPED] if clipped else [OMITTED])
    note = f"{PREVIEW} ({caveats}):"
    if code is not None:
        note = f"{CODE.format(path=kept or path, tool=code)}\n\n{note}"
    note = f"{table}\n\n{note}"
    stub = OWN_STUB if query.read_by(READ_FILE, path) != READ_FILE else STUB
    return stub.format(tool_call_id=ident, file_path=path, preview_note=note, content_sample=sample)


def _numbered(lines: list[str], first: int) -> str:
    """Lines numbered from ``first``, as Deep Agents numbers them, each clipped for a preview."""
    width = len(str(first + len(lines) - 1))
    return "\n".join(f"{first + n:>{width}}  {line[:PREVIEW_LINE]}" for n, line in enumerate(lines))


#: The tools that read a kept result — ``read_file`` (its pages) and ``query_result`` (SQL over
#: its rows: ``tools.query``) — as each adapter offers them: name, description, JSON schema, and
#: what answers a call (its arguments, as the model wrote them).
async def aread(args: dict[str, Any]) -> str:
    """:func:`read`, as a reader answers (``READERS``: each awaited) — an earlier turn's result
    known by reference read first (``query.load``) — and a file kept for the user
    (``tools.stored``: ``/files/...``) read from the file store."""
    from trellis.harness.tools import stored  # noqa: PLC0415 - it reads its pages here

    path = query.kept_path(str(args.get("file_path", "")))
    if not stored.is_stored(path) or arguments_problem(READ_FILE_SCHEMA, args) is not None:
        await query.load(current(), path)  # an earlier turn's, known by reference: read now
        return read(args)
    return await stored.read(path, int(args.get("offset", 0)), int(args.get("limit", READ_LINES)))


def failed(name: str, said: str) -> bool:
    """Whether reader ``name``'s answer ``said`` is a failure: an ``Error`` it answered (a
    result not kept, SQL that does not run), or arguments it did not run (``not_run``) — the one
    place a reader's answer is judged, for the stream, the trajectory and memory alike."""
    return said.startswith(("Error", f"{name} was not run: "))


async def decided(
    name: str,
    args: dict[str, Any],
    answer: Callable[[dict[str, Any]], Awaitable[str]],
    *,
    ref: str | None = None,
) -> str:
    """A reader's call (``args``), decided as every call is — the run's ``before_tool`` hooks
    (``bridge.hooked_only``: denied, or a person rejected it, and it is not answered; the model
    reads why), governance's risk a read's —, answered (``answer``, with the arguments the
    hooks leave), and :func:`recorded` with what its ``after_tool`` hooks make of it: what the
    model reads — the one place every adapter's readers are decided. Outside a run: answered;
    a run with no tool hooks has nothing to ask first. In a run without ``results``, refused
    as an unoffered tool's call is (``ToolNotFoundError``): the reader is not the run's."""
    runtime = current()
    if runtime is None:
        return await answer(args)
    runtime.replay.began(ToolCall(tool=name, args=args))  # when its step began
    if not used():
        gone = ToolOutcome(
            tool=name,
            status=ToolStatus.ERROR,
            output=NO_TOOL.format(name=name),
            error_class=ToolNotFoundError.__name__,
        )
        return await recorded(name, args, gone, ref=ref)
    spec = ToolSpec(name=name, side_effects="read")
    if runtime.agent.hooks:
        allowed = await bridge.hooked_only(spec, args, call_id=ref)
        if isinstance(allowed, ToolOutcome):
            return await recorded(name, args, allowed, ref=ref)
        args = allowed.args
    # answered as any call runs (``base.execute``): one that raises fails, typed, as the
    # model, the stream and the run's steps read it — never the run. A reader asks no person
    # and runs no framework: no pause or run cancel comes from one (an asyncio cancel is no
    # ``Exception``: it goes on)
    outcome, error = await execute(Tool(spec=spec, run=answer, retried=True), args, reads=True)
    if error is None:
        return await recorded(name, args, outcome.output, ref=ref)
    await runtime.agent.hooks.failed("tool", error)
    return await recorded(name, args, outcome, ref=ref, after=True)


async def recorded(
    name: str,
    args: dict[str, Any],
    said: str | ToolOutcome,
    *,
    ref: str | None = None,
    after: bool = False,
) -> str:
    """A reader's call, answered (``said``; an outcome: one not answered, :func:`decided`),
    recorded as the run's tool call like any harness tool's (``bridge.answered``): on its
    stream, on its trajectory (the steps its conversation's later turns are told: ``chats``)
    and in memory's record of its calls, failed where its answer is (:func:`failed`) — the one
    place every adapter's readers are recorded. An answered call is what the run's
    ``after_tool`` hooks leave of it: what it returns, for the model to read. ``ref``: the
    model's id of the call, where its framework gives it; else the id its framework said for
    it before the call came (``Replay.claimed``), else one of the run's own for this call (its
    number in the run), as the bridge names a call. Outside a run: nothing is recorded."""
    runtime = current()
    if runtime is None:
        return said if isinstance(said, str) else text_of(said.output)
    key = call_key(name, args)
    call = ToolCall(tool=name, args=args, step=bridge.next_number(runtime))
    ref = ref or runtime.replay.claimed(key) or f"{runtime.run_id}:{key}:{call.step}"
    if isinstance(said, ToolOutcome):  # not answered; or failed (``after``: hooks told)
        outcome = await bridge.answered(runtime, ref, call, said, after=after)
    else:
        status = ToolStatus.ERROR if failed(name, said) else ToolStatus.OK
        outcome = ToolOutcome(tool=name, status=status, output=said)
        outcome = await bridge.answered(runtime, ref, call, outcome, after=True)
    return text_of(outcome.output)


class Answer(Protocol):
    """What answers a reader's call (``args``), recorded under ``ref``: the model's id of the
    call, where its framework hands it to the tool (:func:`recorded`)."""

    def __call__(self, args: dict[str, Any], ref: str | None = None) -> Awaitable[str]: ...


def _recording(name: str, answer: Callable[[dict[str, Any]], Awaitable[str]]) -> Answer:
    """``answer`` of reader ``name``, each call :func:`decided`."""

    async def answered(args: dict[str, Any], ref: str | None = None) -> str:
        return await decided(name, args, answer, ref=ref)

    return answered


#: A reader: its name, description, JSON schema, and what answers a call (recorded).
Reader = tuple[str, str, dict[str, Any], Answer]
READERS: Final[tuple[Reader, ...]] = (
    (READ_FILE, READ_FILE_DESCRIPTION, READ_FILE_SCHEMA, _recording(READ_FILE, aread)),
    (
        query.QUERY_RESULT,
        query.QUERY_RESULT_DESCRIPTION,
        query.QUERY_RESULT_SCHEMA,
        _recording(query.QUERY_RESULT, query.query),
    ),
)
#: The readers of a run whose ``query_result`` saves a result as a file (``query.saving``).
SAVING: Final[tuple[Reader, ...]] = (
    READERS[0],
    (
        query.QUERY_RESULT,
        query.QUERY_RESULT_DESCRIPTION,
        query.QUERY_RESULT_SAVING_SCHEMA,
        READERS[1][3],
    ),
)


#: The readers of a run with a sandbox: ``query_result`` says its result is a file there.
CODING: Final[tuple[Reader, ...]] = (
    READERS[0],
    (
        query.QUERY_RESULT,
        query.QUERY_RESULT_CODING_DESCRIPTION,
        query.QUERY_RESULT_SCHEMA,
        READERS[1][3],
    ),
)


def readers() -> tuple[Reader, ...]:
    """The readers as the current run is offered them: :data:`SAVING` in a run with no tool
    that runs code (``query.saving``), :data:`CODING` in one with a sandbox
    (:func:`coding_tool`), else :data:`READERS` — ``read_file`` described as reading what the
    framework's own file tools cannot (:data:`READ_FILE_OWN_DESCRIPTION`) where they open the
    rest (:func:`opens_own`); none in a run without ``results`` (:func:`used`)."""
    if not used():
        return NONE
    found = SAVING if query.saving(current()) else CODING if coding_tool() is not None else READERS
    return (OWN_READER, *found[1:]) if opens_own() else found


#: The readers of a run without ``results``: none.
NONE: Final[tuple[Reader, ...]] = ()
#: ``read_file`` as a run whose framework opens its kept files itself is offered it.
OWN_READER: Final[Reader] = (READ_FILE, READ_FILE_OWN_DESCRIPTION, *READERS[0][2:])


def opens_own() -> bool:
    """Whether the current run's framework opens the run's kept results and its chat's kept
    files with its own file tools: they are files in the folder it works in on this machine
    (``query.workdir``: a CLI's), where its model is told they are."""
    runtime = current()
    return runtime is not None and query.workdir(runtime) is not None
