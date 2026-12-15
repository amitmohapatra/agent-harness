"""Stand-ins for the stored-result readers ``trellis.harness.tools.shown`` calls in
``tools/query.py`` (``stored``, ``outline_of``, ``page_of``, ``table_names``): in-memory, over tables of dict
rows, so the screen's side is tested on its own."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from trellis.harness.tools import query, results
from trellis.harness.views import BadPage, Outline, TablePage

OPS = {
    "eq": lambda a, b: str(a) == b,
    "ne": lambda a, b: str(a) != b,
    "gt": lambda a, b: float(a) > float(b),
    "ge": lambda a, b: float(a) >= float(b),
    "lt": lambda a, b: float(a) < float(b),
    "le": lambda a, b: float(a) <= float(b),
    "contains": lambda a, b: b in str(a),
}


class Stored:
    """Results stored by ref, for one run (``None``: any): ``{ref: {table: [row, ...]}}``."""

    def __init__(
        self, run_id: str | None, results: dict[str, dict[str, list[dict[str, Any]]]]
    ) -> None:
        self.run_id, self.results = run_id, results

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(results, "stored", self.stored)
        monkeypatch.setattr(query, "outline_of", outline_of, raising=False)
        monkeypatch.setattr(query, "page_of", page_of, raising=False)
        monkeypatch.setattr(query, "table_names", list, raising=False)  # its tables' names

    async def stored(self, harness: Any, tenant: str, run_id: str, ref: str) -> Any:
        return self.results.get(ref) if self.run_id in (None, run_id) else None


def outline_of(ref: str, text: Any) -> Outline:
    tables = [
        {
            "name": name,
            "path": name,
            "rows": len(rows),
            "columns": [{"name": c, "type": "text"} for c in rows[0]],
            "sample": [list(r.values()) for r in rows[:3]],
            "parent": None,
            "key": None,
        }
        for name, rows in text.items()
    ]
    return {"ref": ref, "bytes": 0, "tables": tables, "truncated": False}  # type: ignore[typeddict-item]


def page_of(
    text: Any,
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
) -> TablePage:
    if table not in text:
        raise BadPage(f"no table {table}")
    rows = text[table]
    names = list(columns or rows[0])
    for name in [*names, *(c for c, _, _ in where), *(c for c, _ in sort)]:
        if name not in rows[0]:
            raise BadPage(f"no column {name} in {table}")
    for column, op, value in where:
        if op not in OPS:
            raise BadPage(f"no operator {op}")
        rows = [r for r in rows if OPS[op](r[column], value)]
    if search:
        rows = [r for r in rows if any(search in str(v) for v in r.values())]
    for column, descending in reversed(sort):
        rows = sorted(rows, key=lambda r: r[column], reverse=descending)
    start = int(cursor or 0)
    shown = rows[start : start + limit]
    after = start + limit
    return {
        "columns": names,
        "rows": [[r[c] for c in names] for r in shown],
        "total": len(rows),
        "next": str(after) if after < len(rows) else None,
    }
