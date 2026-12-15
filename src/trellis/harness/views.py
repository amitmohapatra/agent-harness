"""What a screen is shown of a large tool result: its outline, a page of one of its tables, and
a view (a component of the user's UI service, its props, and its props bound to tables).

Plain JSON-able dicts (``TypedDict``), as they travel on the event stream and over HTTP.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, NotRequired, TypedDict

from trellis.harness.tools.base import arguments_problem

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
    """A prop bound to a table of a stored result: the harness resolves its first page into
    the view's ``data``, a client pages the rest by it."""

    ref: str
    table: str
    columns: NotRequired[list[str]]
    where: NotRequired[list[list[str]]]
    sort: NotRequired[list[str]]
    limit: NotRequired[int]


class View(TypedDict):
    """What the ``render`` event carries: a component of the UI service's catalog, its props,
    its children, its props bound to tables (``bind``) and each bound prop's first page
    (``data``)."""

    view_id: str
    tool_call_id: str | None
    component: str
    props: dict[str, Any]
    children: list[View]
    bind: dict[str, Binding]
    data: dict[str, TablePage]


class BadView(ValueError):
    """A view that cannot be shown: the message names its bad component, prop or binding."""


def checked(view: Any, catalog: list[dict[str, Any]] | None) -> View:
    """``view`` with its parts filled in (its id: :func:`_view_id`), each of its
    components in ``catalog`` and its props fitting the component's ``props_schema``
    (``None``: no catalog to check against, a skill's own template); :class:`BadView` naming
    what is not."""
    if not isinstance(view, dict) or not isinstance(view.get("component"), str):
        raise BadView("a view is an object naming its component")
    known = {c["name"]: c for c in catalog or ()}
    component = view["component"]
    if catalog is not None and component not in known:
        raise BadView(f"no component {component} in the UI service's catalog")
    props = view.get("props") or {}
    schema = known.get(component, {}).get("props_schema")
    problem = arguments_problem(schema, props) if schema else None
    if problem is not None:
        raise BadView(f"{component} props: {problem}")
    shown: View = {
        "view_id": "",
        "tool_call_id": view.get("tool_call_id"),
        "component": component,
        "props": props,
        "children": [checked(c, catalog) for c in view.get("children") or ()],
        "bind": dict(view.get("bind") or {}),
        "data": {},
    }
    shown["view_id"] = str(view.get("view_id") or _view_id(shown))
    return shown


def _view_id(view: View) -> str:
    """A view's id when it names none: the same for the same view every time (what it shows
    and its children's ids), so a later view of it can name the one it replaces."""
    made = {k: view[k] for k in ("component", "props", "bind", "children")}
    digest = hashlib.sha256(json.dumps(made, sort_keys=True, default=str).encode()).hexdigest()
    return f"view_{digest[:16]}"
