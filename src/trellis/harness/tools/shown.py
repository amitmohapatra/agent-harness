"""Where what a screen is shown reads a run's stored results: by reference (``ref``), as an
outline of tables and a table's pages (``tools/query.py`` keeps, flattens and pages them), and
a cut result's whole text (:func:`whole`)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Final, cast

from trellis.harness import trail
from trellis.harness.journal import Journal, ResultRef, content_key, stored_text
from trellis.harness.tools import query, results
from trellis.harness.tools.convert import text_of
from trellis.harness.views import BadPage

#: The rows of a page when the asker names no ``limit``; at most ``query_result``'s.
PAGE_ROWS: Final = 50
#: How a page's rows may come: each a list, or each an object keyed by its columns.
ROW_SHAPES: Final = ("arrays", "objects")


class Busy(RuntimeError):
    """Every slot a stored result is read in is taken (``query_result``'s own, at most
    :data:`~trellis.harness.tools.query.CONCURRENT` at once): the screen asks again."""


class Unreadable(RuntimeError):
    """The reader failed on a stored result (its engine's error, named)."""


if TYPE_CHECKING:
    from trellis.contracts import RunRecord
    from trellis.harness.harness import Harness
    from trellis.harness.tools.query import Source
    from trellis.harness.views import Outline, TablePage


async def source(harness: Harness, tenant: str, run_id: str, ref: str) -> Source | None:
    """The result run ``run_id`` stored as ``ref``; ``None`` when it stored none so named."""
    return await results.stored(harness, tenant, run_id, ref)


def outline(ref: str, text: Source, base: str | None = None) -> Outline:
    """The stored result's tables, each with its columns, row count and a sample — and, its
    run having told the model its table by ``base``, each one's SQL name (``sql``:
    ``query.sql_names``), the name the model uses for it."""
    found = query.outline_of(ref, text)
    if base is not None:
        told = {name: sql for sql, name in query.sql_names(names(text), base).items()}
        for table in found["tables"]:
            if table["name"] in told:
                table["sql"] = told[table["name"]]
    return found


def base_of(runtime: Any, ref: str) -> str | None:
    """The name the run told the model the result ``ref``'s own table by: kept as a data
    reference read it (``Journal.named``: :func:`named`), else as the run names it now
    (``query.tables``). The one name a binding and the tables route take it by."""
    path = f"{results.PREFIX}/{ref}"
    return runtime.replay.journal.named.get(path) or query.tables(runtime).get(path)


async def told_base(harness: Harness, record: RunRecord, ident: str) -> str | None:
    """:func:`base_of` the result run ``record`` keeps under ``ident`` (a ref, or the call a
    cut event names): as the run tells it while it works here, else by the tool its handed-on
    reference names; ``None``: not known."""
    run_id = record.run_id
    runtime = next(
        (a.running[run_id] for a in harness.agents.values() if run_id in a.running), None
    )
    journal = await _journal(harness, record)
    ref = ident if journal is None else journal.cut_refs.get(ident, ident)
    if runtime is None:
        if journal is None:
            return None
        held = {**journal.stored, **journal.result_refs}
        runtime = SimpleNamespace(
            replay=SimpleNamespace(journal=journal),
            kept_from={path: r.tool for path, r in held.items() if r.tool},
        )
    # by the name a data reference read it by (a framework's own), else by its content's
    return base_of(runtime, ident) or base_of(runtime, ref)


def names(text: Source) -> list[str]:
    """Every table of a stored result, by its outline's names (``query.table_names``)."""
    return query.table_names(text)


def table_of(runtime: Any, ref: str, text: Source, table: str) -> str | None:
    """``table`` of the result the run keeps as ``ref``, as its outline names it: so named, or
    named by the SQL name the model read in the result's stub (``query.sql_names``); ``None``:
    no table so named, among all of them."""
    return named_table(text, table, base_of(runtime, ref))


def named_table(text: Source, table: str, base: str | None) -> str | None:
    """``table`` of a stored result as its outline names it: so named, or by its SQL name —
    the result's own ``base`` (the name its run told the model), ``<base>_<name>`` each other;
    ``None``: no table so named. The one way a binding and the page route read a name."""
    tables = names(text)
    if table in tables:
        return table
    return None if base is None else query.sql_names(tables, base).get(table)


def told_names_of(text: Source, base: str | None) -> list[str]:
    """A stored result's tables by the names the model was told (:func:`told_names`)."""
    tables = names(text)
    return tables if base is None else list(query.sql_names(tables, base))


def told_names(runtime: Any, ref: str, text: Source) -> list[str]:
    """The tables of the result the run keeps as ``ref`` by the names the model was told them
    by — the SQL names its stub gives (``query.sql_names``) — else by its outline's."""
    return told_names_of(text, base_of(runtime, ref))


def tool_of(runtime: Any, ref: str) -> str | None:
    """The tool that returned the result the run keeps as ``ref`` (``query.returned_by``)."""
    return query.returned_by(runtime, f"{results.PREFIX}/{ref}")


def page(
    text: Source,
    table: str,
    *,
    columns: Sequence[str] | None = None,
    where: Sequence[tuple[str, str, str]] = (),
    search: str | None = None,
    sort: Sequence[tuple[str, bool]] = (),
    group: Sequence[str] = (),
    sums: Sequence[str] = (),
    limit: int = PAGE_ROWS,
    cursor: str | None = None,
    rows: str = "arrays",
    ref: str | None = None,
) -> TablePage:
    """One page of ``table``, of at most ``query_result``'s rows, each a list (``rows=
    "arrays"``) or an object keyed by its columns (``"objects"``): :class:`~trellis.harness.
    views.BadPage` naming an unknown table, column, operator or row shape. ``ref``: the
    result's, a cell past ``query.CELL_CHARS`` served as a reference to it (:func:`whole`
    expands it)."""
    if rows not in ROW_SHAPES:
        raise BadPage(f"rows={rows}: rows is arrays or objects")
    page = query.page_of(
        text,
        table,
        columns=columns,
        where=where,
        search=search,
        sort=sort,
        group=group,
        sums=sums,
        limit=min(limit, query.ROWS),
        cursor=cursor,
        ref=ref,
    )
    if rows == "objects":
        objects = [dict(zip(page["columns"], row, strict=True)) for row in page["rows"]]
        page["rows"] = cast("Any", objects)  # TablePage's rows: each a list, or an object
    return page


async def off_loop[T](read: Callable[[], T]) -> T:
    """``read`` (an outline, a page: a DuckDB load) in a worker thread, holding one of
    ``query_result``'s slots as its queries do (``query._RUNNING``), so the server's event loop
    goes on meanwhile and at most :data:`~trellis.harness.tools.query.CONCURRENT` reads run
    at once: :class:`Busy` when none is free, at once — a request does not wait for one."""
    return await asyncio.to_thread(_in_a_slot, read)


def _in_a_slot[T](read: Callable[[], T]) -> T:
    if not query._RUNNING.acquire(blocking=False):
        raise Busy(f"{query.CONCURRENT} reads of stored results are running: ask again")
    try:
        return read()
    except query.ENGINE.errors as exc:
        raise Unreadable(f"the result could not be read: {exc}") from exc
    finally:
        query._RUNNING.release()


async def whole(harness: Harness, record: RunRecord, ident: str) -> str | None:
    """The whole result run ``record`` has under ``ident``: a result it stored by reference
    (:func:`source`), or the result a cut ``TOOL_CALL_RESULT`` of it names by its call
    (``events.RESULT``) — stored by reference under the content name its journal saved for
    that call (``Journal.cut_refs``: any worker, paused or ended, any size); else, shorter than
    the keep limit, as the run holds it while it works in this process (``Seen.shown``) or as
    its record kept it past its end (``trail.py``). Both of those mask credentials, as the
    record does; a result past the record's budget, or of a run paused on another worker, is
    not kept anywhere. A cell a page served by reference (``query.CELL``: ``ident`` its
    ``id``) is that cell whole. ``None``: none."""
    ref, cell, place = ident.partition(query.CELL_SEP)
    if cell:
        text = await kept(harness, record, ref)
        return None if text is None else await off_loop(lambda: query.cell_of(text, place))
    journal, found = await _located(harness, record, ident)
    if isinstance(found, str):
        return found
    return await _unstored(harness, record, journal, ident)


async def kept(harness: Harness, record: RunRecord, ident: str) -> Source | None:
    """The result run ``record`` kept under ``ident`` — a stored ref, or the call a cut
    ``TOOL_CALL_RESULT`` names (:func:`whole`'s one mapping, whichever engine kept it, at its
    own limit) — whose tables a screen pages; past the keep limit, one its framework kept
    itself (Deep Agents, in the graph's state) as :func:`whole` finds it. ``None`` for none,
    or for a result the model read whole: nothing was kept of it."""
    journal, found = await _located(harness, record, ident)
    if found is not None:
        return found
    text = await _unstored(harness, record, journal, ident)
    return None if text is None or results.fits(text, results.MAX_CHARS) else text


async def _located(
    harness: Harness, record: RunRecord, ident: str
) -> tuple[Journal | None, Source | None]:
    """Run ``record``'s journal, and the result it stored by reference under ``ident`` (a ref,
    or a call by the content name ``Journal.cut_refs`` gives it)."""
    journal = await _journal(harness, record)
    ref = ident if journal is None else journal.cut_refs.get(ident, ident)
    return journal, await source(harness, record.tenant_id, record.run_id, ref)


async def _unstored(
    harness: Harness, record: RunRecord, journal: Journal | None, ident: str
) -> str | None:
    """Call ``ident``'s whole result where it is not stored by reference: as the run holds it
    while it works here, else as its record kept it."""
    if journal is not None:
        found = cut_whole(journal, ident)
        if found is not None:  # stored for the routes (``Journal.keep_cut``)
            return await stored_text(harness.runs.artifacts, found, tenant=record.tenant_id)
        held = journal.cut_held(f"{results.PREFIX}/{journal.cut_refs.get(ident)}")
        if held is not None:  # kept for the routes, not stored yet: the run works here
            return held
    held = journal.seen_so_far.shown if journal is not None else {}
    calls = _calls(journal, ident)
    found = next((c for c in calls if c in held), None)
    if found is not None:
        return await off_loop(lambda: _masked(held[found]))
    kept = await trail.read(harness.runs.artifacts, record)
    steps = (kept or {}).get("steps", [])
    return next((s.get("output") for s in steps if s.get("call_id") in calls), None)


def cut_whole(journal: Journal, ident: str) -> ResultRef | None:
    """The whole result a cut result named ``ident`` (its call, or a name a data reference read
    it by: ``Journal.cut_refs``) stands for, where it is stored for the routes alone
    (``Journal.cut_stored``: a framework kept it itself, as Deep Agents' files); ``None``."""
    cut = journal.cut_refs.get(ident)
    return None if cut is None else journal.cut_stored.get(f"{results.PREFIX}/{cut}")


def named_wholes(journal: Journal) -> dict[str, ResultRef]:
    """The large results ``journal``'s run read by names of its framework's own (Deep Agents'
    ``call_…``) and kept for the routes alone (:func:`cut_whole`), by those names' paths: what
    a data reference names them by on any server — as :func:`kept` pages them, past the keep
    limit only (a result the model read whole is no table) — none the run keeps itself (its
    own name for it is the one handed on)."""
    own = {*journal.results, *journal.stored, *journal.result_refs}
    found = {
        f"{results.PREFIX}/{name}": cut_whole(journal, name)
        for name, cut in journal.cut_refs.items()
        if f"{results.PREFIX}/{cut}" not in own
    }
    return {p: r for p, r in found.items() if r is not None and (r.size or 0) > results.MAX_CHARS}


def _calls(journal: Journal | None, ident: str) -> list[str]:
    """``ident`` and the calls whose cut result is the same content (``Journal.cut_refs``): a
    name a view read a result by (:func:`named`), Deep Agents' own, is its call's."""
    ref = None if journal is None else journal.cut_refs.get(ident)
    same = [c for c, r in journal.cut_refs.items() if r == ref] if journal and ref else []
    return [ident, *(c for c in same if c != ident)]


def named(runtime: Any, ref: str, text: Source) -> None:
    """``ref``, a name a view or a data reference read a result by, kept with the content it
    named (``Journal.cut_refs``) where that is no name of the run's own (``results.keep``'s):
    Deep Agents' name for a result it saved, which its run's screen pages it by later
    (:func:`kept`), after the graph that held it is gone — and, for any ref, the name the run
    told its table by (``Journal.named``), which the tables route takes as the binding did
    (:func:`base_of`), after a pause or the run's end too."""
    key = content_key("result", text_of(text)) if isinstance(text, str) else None
    journal = runtime.replay.journal
    if key is not None and ref != key:
        journal.cut_refs.setdefault(ref, key)
    told = base_of(runtime, ref)  # its table's name as the run told it, kept with it
    if told is not None:
        journal.named.setdefault(f"{results.PREFIX}/{ref}", told)


async def _journal(harness: Harness, record: RunRecord) -> Journal | None:
    """Run ``record``'s journal: as it works in this process, else as its checkpoint saved
    it; ``None``: neither."""
    tenant, run_id = record.tenant_id, record.run_id
    runtime = next(
        (a.running[run_id] for a in harness.agents.values() if run_id in a.running), None
    )
    if runtime is not None and runtime.tenant == tenant:
        return runtime.replay.journal
    if record.checkpoint:
        return await Journal.read(record.checkpoint, harness.runs.artifacts, tenant=tenant)
    return None


def _masked(output: Any) -> str:
    """A whole result as the run's record keeps it (``trail._result``)."""
    return trail.text_of(trail.REDACTOR.redact_whole(output))
