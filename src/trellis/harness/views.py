"""What a screen is shown of a large tool result: its outline, a page of one of its tables, and
a view (a component of the user's UI service, its props, and its props bound to tables).

Plain JSON-able dicts (``TypedDict``), as they travel on the event stream and over HTTP.
"""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from trellis.contracts import ToolError

# --------------------------------------------------------------------------- outline, pages


class Column(TypedDict):
    name: str
    type: str  # integer | decimal | number | text | boolean | json


class OutlineTable(TypedDict):
    name: str
    path: str
    rows: int
    columns: list[Column]
    sample: list[list[Any]]
    parent: str | None
    key: str | None
    #: the name the model was told the table by and queries it as (the stub's SQL name), where
    #: the run told one: a binding takes either
    sql: NotRequired[str]


class Outline(TypedDict):
    """A stored result's tables, in a size the model can read whatever the result's size."""

    ref: str
    bytes: int
    tables: list[OutlineTable]
    truncated: bool


class TablePage(TypedDict):
    """One page of a table: ``next`` the cursor of the page after it (``None``: the last)."""

    columns: list[str]
    rows: list[list[Any]]
    total: int
    next: str | None


class BadPage(ValueError):
    """A page asked of an unknown table, column or operator: the message names it."""


# --------------------------------------------------------------------------- views


class Binding(TypedDict):
    """A place in a view bound to a table of a stored result: a prop by its name, or any place
    in the view's own payload by a JSON Pointer (``/...``, its parent there already). The
    harness puts the first page in the view's ``data`` under that key, and a pointer's place
    gets the page's rows; a client pages the rest by it. ``rows``: ``arrays`` (each row a
    list, the default) or ``objects`` (each keyed by its columns)."""

    ref: str
    table: str
    columns: NotRequired[list[str]]
    where: NotRequired[list[list[str]]]
    sort: NotRequired[list[str]]
    limit: NotRequired[int]
    rows: NotRequired[str]


class View(TypedDict):
    """What the ``render`` event carries: a component of the UI service's catalog, its props,
    its children, its props bound to tables (``bind``) and each bound prop's first page
    (``data``) — and any other key the UI service put on it, as it put it."""

    view_id: str
    tool_call_id: str | None
    component: str
    props: dict[str, Any]
    children: list[View]
    bind: dict[str, Binding]
    data: dict[str, TablePage]


class BadView(ToolError):
    """A view that cannot be shown: the message names its bad part or binding. A tool error,
    which the model reads and can act on."""

    code = "BAD_VIEW"
