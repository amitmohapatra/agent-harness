"""Where what a screen is shown reads a run's stored results: by reference (``ref``), as an
outline of tables and a table's pages (``tools/query.py`` keeps, flattens and pages them), and
a cut result's whole text (:func:`whole`)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Final

from trellis.harness import trail
from trellis.harness.tools import query, results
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
    from trellis.harness.harness import Harness
    from trellis.harness.tools.query import Source
    from trellis.harness.views import Outline, TablePage


async def source(harness: Harness, tenant: str, run_id: str, ref: str) -> Source | None:
    """The result run ``run_id`` stored as ``ref``; ``None`` when it stored none so named."""
    return await results.stored(harness, tenant, run_id, ref)


def outline(ref: str, text: Source) -> Outline:
    """The stored result's tables, each with its columns, row count and a sample."""
    return query.outline_of(ref, text)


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
) -> TablePage:
    """One page of ``table``, of at most ``query_result``'s rows, each a list (``rows=
    "arrays"``) or an object keyed by its columns (``"objects"``): :class:`~trellis.harness.
    views.BadPage` naming an unknown table, column, operator or row shape."""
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
    )
    if rows == "objects":
        page["rows"] = [dict(zip(page["columns"], row, strict=True)) for row in page["rows"]]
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


async def whole(harness: Harness, tenant: str, run_id: str, ident: str) -> str | None:
    """The whole result run ``run_id`` has under ``ident``: a result it stored by reference
    (:func:`source`), or the result a cut ``TOOL_CALL_RESULT`` of it names by its call
    (``events.RESULT``) — while it works in this process as the run holds it
    (``journal.Seen.shown``), else as it kept it past its end (``trail.py``: credentials
    masked, as there; a result past that record's budget is not kept). ``None``: none."""
    found = await source(harness, tenant, run_id, ident)
    if isinstance(found, str):
        return found
    runtime = next(
        (a.running[run_id] for a in harness.agents.values() if run_id in a.running), None
    )
    if runtime is not None and runtime.tenant == tenant:
        held = runtime.replay.journal.seen.shown
        return await off_loop(lambda: _masked(held[ident])) if ident in held else None
    record = await harness.runs.get(run_id, tenant=tenant)
    kept = None if record is None else await trail.read(harness.runs.artifacts, record)
    steps = (kept or {}).get("steps", [])
    return next((s.get("output") for s in steps if s.get("call_id") == ident), None)


def _masked(output: Any) -> str:
    """A whole result as the run's record keeps it (``trail._result``)."""
    return trail.text_of(trail.REDACTOR.redact_whole(output))
