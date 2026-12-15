"""A view's bindings to the run's stored results, checked and filled: what ``show`` (a skill's
view template) and a tool's own view (``tool_view``) share, one implementation for both.

A binding (``views.Binding``) names a stored result (``ref``), one of its tables and how to
page it. Its key is a prop (its first page in the view's ``data`` only) or a JSON Pointer
(``/...``) to a place in the payload the view carries, whose parent is there already (the
page's rows put there too). Every check names the part or binding it refuses
(``views.BadView``: a tool error the model reads).
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Final

from trellis.harness import views
from trellis.harness.runtime import Runtime
from trellis.harness.tools import shown

#: The ``CUSTOM`` event name a view is sent to the front end as.
RENDER: Final = "render"
#: What an opaque view says: its payload (``view``, the UI service's own, read by no one
#: here) and its bindings (``bind``); any other key is refused.
OPAQUE_PARTS: Final = frozenset({"view", "bind"})
#: What a binding may say: any other key is refused.
BINDING_KEYS: Final = frozenset(views.Binding.__annotations__)
#: The deepest a view may nest (objects and lists in one another), and the most objects and
#: lists it may hold. A screen's layout is a few levels deep and a few hundred parts; its rows
#: come from its bindings, not from the view. Well under Python's recursion limit (1,000),
#: which a deeper one reaches where it is hashed, copied or sent (a ``RecursionError``).
MAX_DEPTH: Final = 64
MAX_NODES: Final = 10_000


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _conditions(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(w, list) and len(w) == 3 and all(isinstance(x, str | int | float) for x in w)
        for w in value
    )


#: Each optional key of a binding: whether its value fits, and what it is when it does not.
_FIELDS: Final[dict[str, tuple[Any, str]]] = {
    "columns": (_strings, "a list of column names"),
    "sort": (_strings, "a list of column names, each -name for descending"),
    "where": (_conditions, "a list of [column, operator, value]"),
    "limit": (lambda v: type(v) is int and v > 0, "a whole number above 0"),
    "rows": (lambda v: isinstance(v, str), "arrays or objects"),
}


def bindings(bind: Any) -> dict[str, views.Binding]:
    """A view's bindings, each an object of :data:`BINDING_KEYS` only, each of the right
    type: :class:`~trellis.harness.views.BadView` naming the first that is not."""
    if not isinstance(bind, dict):
        raise views.BadView("bind is an object of bindings")
    for prop, binding in bind.items():
        if not isinstance(binding, dict) or not all(
            isinstance(binding.get(k), str) for k in ("ref", "table")
        ):
            raise views.BadView(f"binding {prop}: an object naming its ref and table")
        unknown = sorted(set(binding) - BINDING_KEYS)
        if unknown:
            raise views.BadView(f"binding {prop}: unknown key {', '.join(unknown)}")
        for key, (fits, what) in _FIELDS.items():
            if key in binding and not fits(binding[key]):
                raise views.BadView(f"binding {prop}: {key} is {what}")
    return dict(bind)


def bounded(view: Any) -> None:
    """``view`` within :data:`MAX_DEPTH` and :data:`MAX_NODES` (walked without recursion):
    :class:`~trellis.harness.views.BadView` saying which it is past."""
    nodes, level = 0, [view]
    for depth in range(MAX_DEPTH + 1):
        inner = [v for v in level if isinstance(v, dict | list)]
        if not inner:
            return
        nodes += len(inner)
        if nodes > MAX_NODES:
            raise views.BadView(f"a view holds at most {MAX_NODES} objects and lists")
        if depth == MAX_DEPTH:
            break
        level = [c for v in inner for c in (v.values() if isinstance(v, dict) else v)]
    raise views.BadView(f"a view nests at most {MAX_DEPTH} levels deep")


def placed(
    payload: Any, bind: dict[str, views.Binding], reserved: frozenset[str] = frozenset()
) -> None:
    """Each pointer of ``bind`` names a place in ``payload``, not under one of its
    ``reserved`` keys (the harness's own): :class:`~trellis.harness.views.BadView` naming the
    first that does not."""
    for key in bind:
        if key.startswith("/"):
            if key[1:].split("/", 1)[0] in reserved:
                raise views.BadView(f"binding {key}: names the harness's own part of the view")
            place(payload, key)


def place(view: Any, pointer: str) -> tuple[Any, Any]:
    """The object or list a JSON Pointer's last step is in, in ``view``, and that step (a key
    of the object, there or not yet; an index within the list):
    :class:`~trellis.harness.views.BadView` when its parent is not there."""
    steps = [s.replace("~1", "/").replace("~0", "~") for s in pointer[1:].split("/")]
    at: Any = view
    for step in steps[:-1]:
        at = _step(at, step, pointer)
    last = steps[-1]
    if isinstance(at, list):
        _step(at, last, pointer)  # an index within it
        return at, int(last)
    if not isinstance(at, dict):
        raise views.BadView(f"binding {pointer}: no such place in the view")
    return at, last


def _step(at: Any, step: str, pointer: str) -> Any:
    """What one step of ``pointer`` leads to from ``at``."""
    if isinstance(at, dict) and step in at:
        return at[step]
    if isinstance(at, list) and step.isdigit() and int(step) < len(at):
        return at[int(step)]
    raise views.BadView(f"binding {pointer}: no such place in the view")


def view_id(made: dict[str, Any]) -> str:
    """A view's id when it names none: the same for the same view every time (all it says,
    its children's ids with it), so a later view of it can name the one it replaces."""
    said = {k: v for k, v in made.items() if k not in ("view_id", "data")}
    digest = hashlib.sha256(json.dumps(said, sort_keys=True, default=str).encode()).hexdigest()
    return f"view_{digest[:16]}"


async def source(runtime: Runtime, ref: str) -> Any:
    """The result the run stored as ``ref``: :class:`~trellis.harness.views.BadView` when it
    stored none so named."""
    text = await shown.source(runtime.agent.harness, runtime.tenant, runtime.run_id, ref)
    if text is None:
        raise views.BadView(f"no stored result {ref} in this run")
    return text


async def filled(
    runtime: Runtime,
    bind: dict[str, views.Binding],
    data: dict[str, views.TablePage],
    payload: Any,
    sources: dict[str, Any],
) -> list[str]:
    """Each binding of ``bind`` checked and its first page put in ``data`` (and, a pointer's,
    its rows at its place in ``payload``); what the model is told of each. ``sources``: the
    stored results read so far, by ref."""
    said = []
    for prop, binding in bind.items():
        ref, table = binding.get("ref"), binding.get("table")
        if ref not in sources:
            sources[ref] = await source(runtime, str(ref))
        text = sources[ref]
        names = {t["name"] for t in shown.outline(str(ref), text)["tables"]}
        if table not in names:
            raise views.BadView(f"binding {prop}: no table {table} in {ref}")
        try:
            page = shown.page(
                text,
                str(table),
                columns=binding.get("columns"),
                where=[(str(c), str(op), str(v)) for c, op, v in binding.get("where") or ()],
                sort=[(c.removeprefix("-"), c.startswith("-")) for c in binding.get("sort") or ()],
                limit=int(binding.get("limit") or shown.PAGE_ROWS),
                rows=binding.get("rows", "arrays"),
            )
        except views.BadPage as exc:
            raise views.BadView(f"binding {prop}: {exc}") from exc
        data[prop] = page
        if prop.startswith("/"):  # a place in the view's own payload: its rows there
            at, key = place(payload, prop)
            at[key] = page["rows"]
        said.append(f"{prop}: {table} of {ref}, {page['total']} rows")
    return said


async def opaque(runtime: Runtime, made: Any, tool_call_id: str | None, sources: dict[str, Any]) -> str:
    """An opaque view — ``{"view": <payload>, "bind": {...}}``, the payload the UI service's
    own (A2UI or any other format), its bindings by prop or by JSON Pointer into it — checked,
    filled and sent to the screen as the ``render`` event ``{"view_id", "tool_call_id",
    "view", "bind", "data"}``; what the model is told of it. :class:`~trellis.harness.views.
    BadView` naming what is wrong."""
    if not isinstance(made, dict) or "view" not in made:
        raise views.BadView("an opaque view is an object of view and bind")
    unknown = sorted(set(made) - OPAQUE_PARTS)
    if unknown:
        raise views.BadView(f"an opaque view has view and bind only: unknown key {', '.join(unknown)}")
    bounded(made)
    bind = bindings(made.get("bind") or {})
    payload = copy.deepcopy(made["view"])
    placed(payload, bind)
    data: dict[str, views.TablePage] = {}
    said = await filled(runtime, bind, data, payload, sources)
    made_id = view_id(made)
    view = {"view_id": made_id, "tool_call_id": tool_call_id, "view": payload, "bind": bind}
    runtime.events.custom(RENDER, view={**view, "data": data})
    return f"Shown {made_id}" + "".join(f"; {x}" for x in said)
