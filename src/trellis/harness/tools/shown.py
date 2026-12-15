"""Where what a screen is shown reads a run's stored results: by reference (``ref``), as an
outline of tables and a table's pages (``tools/query.py`` keeps, flattens and pages them)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from trellis.harness.tools import query, results
from trellis.harness.views import BadPage

#: The rows of a page when the asker names no ``limit``; at most ``query_result``'s.
PAGE_ROWS: Final = 50
#: How a page's rows may come: each a list, or each an object keyed by its columns.
ROW_SHAPES: Final = ("arrays", "objects")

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
