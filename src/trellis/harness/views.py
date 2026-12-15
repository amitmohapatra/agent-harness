"""What a stored tool result is shown as: its outline for the model, and its tables' pages
for a screen — plain JSON-able shapes (``TypedDict``), as the harness sends them.

A large result is kept whole (``tools.results``) and flattened into tables once
(``tools.query.json_parts``); the model reads its :class:`Outline` (each table's name, path,
rows, typed columns and a few sample rows, in a fixed budget) and a screen reads its tables a
:class:`TablePage` at a time (``tools.query.page_of``).
"""

from __future__ import annotations

from typing import Any, TypedDict

# --------------------------------------------------------------------------- outlines and pages


class Column(TypedDict):
    """A table's column: its name, and its type (``integer``, ``decimal``, ``number``,
    ``text``, ``boolean`` or ``json``)."""

    name: str
    type: str


class OutlineTable(TypedDict):
    """A table a stored result holds: its ``name`` (unique in the result: the dotted path
    where last keys clash), its JSON ``path``, how many ``rows``, its ``columns``, at most 3
    ``sample`` rows, its ``parent`` table's name (a child table's) and the column holding
    the map key or the parent's row (``key``)."""

    name: str
    path: str
    rows: int
    columns: list[Column]
    sample: list[list[Any]]
    parent: str | None
    key: str | None


class Outline(TypedDict):
    """What a stored result (``ref``, of ``bytes`` characters) holds, as tables;
    ``truncated`` when samples, columns or tables were left out to keep its size."""

    ref: str
    bytes: int
    tables: list[OutlineTable]
    truncated: bool


class TablePage(TypedDict):
    """A page of a table: its ``columns``, its ``rows``, how many rows match in all
    (``total``), and the cursor of the next page (``next``: ``None`` at the last)."""

    columns: list[str]
    rows: list[list[Any]]
    total: int
    next: str | None


class BadPage(ValueError):
    """A page asked of what is no table, or by a table, column or operator the result does
    not have: its message names what is wrong."""
