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
from trellis.harness.tools import actions, base, shown

#: The ``CUSTOM`` event name a view is sent to the front end as.
RENDER: Final = "render"
#: What an opaque view says: its payload (``view``, the UI service's own, read by no one
#: here), its bindings (``bind``) and the actions its events make (``actions``, as a view
#: ``show`` sends declares them: ``tools.actions``); any other key is refused.
OPAQUE_PARTS: Final = frozenset({"view", "bind", "actions"})
#: The one key of an object that stands, anywhere in a tool call's arguments or in an opaque
#: view's payload, for a stored table's rows (a data reference): ``{"trellis/rows": Binding}``.
#: An object of that key alone, a key no ordinary field is named (a ``/`` in it), so nothing
#: else is taken for one; it is replaced by the table's first page of rows, each an object
#: keyed by its columns unless it says ``rows: arrays`` (in place, no column names beside it).
ROWS_KEY: Final = base.ROWS_KEY
#: The ``CUSTOM`` event that tells the screen, for a call whose arguments held references,
#: each one's place (a JSON Pointer into the arguments), binding and page (all but its rows,
#: which the arguments hold): what it pages the rest by.
BOUND_ROWS: Final = "bound_rows"
#: The field of a call (``ToolCall``, which takes fields of its own) that tells the run's
#: ``before_tool`` hooks, governance and an approval what rows its data references place in its
#: arguments: for each, its place (``at``), ``ref``, the ``tool`` that returned the result, its
#: ``table``, the ``rows`` placed and their ``total`` (:func:`rows_placed`). A call with none has
#: no such field.
PLACED: Final = "rows_placed"
#: What a binding may say: any other key is refused.
BINDING_KEYS: Final = frozenset(views.Binding.__annotations__)
#: The deepest a view may nest (objects and lists in one another), and the most objects and
#: lists it may hold. A screen's layout is a few levels deep and a few hundred parts; its rows
#: come from its bindings, not from the view. Well under Python's recursion limit (1,000),
#: which a deeper one reaches where it is hashed, copied or sent (a ``RecursionError``).
MAX_DEPTH: Final = 64
MAX_NODES: Final = 10_000
#: The most characters of JSON a view sent to the screen, or a call's arguments with the rows
#: their data references stand for, may be once filled: as much as one part of the whole-result
#: route (``agui.WHOLE_CHARS``). Past it, a typed error naming the size, so the model asks for
#: fewer rows or columns.
MAX_VIEW_CHARS: Final = 1_000_000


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


#: The ref a binding to a skill view's source with no rows takes (``templated.EMPTY``).
EMPTY: Final = "trellis/empty"


def bindings(bind: Any) -> dict[str, views.Binding]:
    """A view's bindings, each an object of :data:`BINDING_KEYS` only, each of the right
    type: :class:`~trellis.harness.views.BadView` naming the first that is not."""
    if not isinstance(bind, dict):
        raise views.BadView("bind is an object of bindings")
    for prop, binding in bind.items():
        _binding(prop, binding)
    return dict(bind)


def _binding(prop: str, binding: Any) -> None:
    """Binding ``prop`` an object of :data:`BINDING_KEYS` only, each of the right type:
    :class:`~trellis.harness.views.BadView` naming the first that is not."""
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


def bounded(view: Any) -> None:
    """``view`` within :data:`MAX_DEPTH` and :data:`MAX_NODES` (walked without recursion):
    :class:`~trellis.harness.views.BadView` saying which it is past."""
    nodes, level = 0, [view]
    for _ in range(MAX_DEPTH + 1):
        inner = [v for v in level if isinstance(v, dict | list)]
        if not inner:
            return
        nodes += len(inner)
        if nodes > MAX_NODES:
            raise views.BadView(f"a view holds at most {MAX_NODES} objects and lists")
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
    shown.named(runtime, ref, text)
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
        if _empty(binding, sources):
            data[prop] = {"columns": list(binding.get("columns") or []), "rows": [], "total": 0,
                          "next": None}  # fmt: skip
            said.append(f"{prop}: no rows yet")
            continue
        if ref not in sources:
            sources[ref] = await source(runtime, str(ref))
        text = sources[ref]
        named = shown.table_of(runtime, str(ref), text, str(table))
        if named is None:
            told = ", ".join(shown.told_names(runtime, str(ref), text))
            raise views.BadView(f"binding {prop}: no table {table} in {ref}: its tables are {told}")
        page = await _page(prop, {**binding, "table": named}, text)
        data[prop] = page
        if prop.startswith("/"):  # a place in the view's own payload: its rows there
            at, key = place(payload, prop)
            at[key] = page["rows"]
        said.append(f"{prop}: {table} of {ref}, {page['total']} rows")
    return said


def _empty(binding: views.Binding, sources: dict[str, Any]) -> bool:
    """Whether ``binding`` names a skill view's source with no rows (:data:`EMPTY`)."""
    return binding.get("ref") == EMPTY and sources.get(EMPTY) == EMPTY


async def _page(prop: str, binding: views.Binding, text: Any) -> views.TablePage:
    """The first page binding ``prop`` names of a stored result's ``text``, read off the event
    loop as the routes read one (``shown.off_loop``): what the reader cannot do (its engine out
    of memory, every slot busy) is the call's error, naming it, never the run's end."""
    try:
        return await shown.off_loop(
            lambda: shown.page(
                text,
                str(binding.get("table")),
                columns=binding.get("columns"),
                where=[(str(c), str(op), str(v)) for c, op, v in binding.get("where") or ()],
                sort=[(c.removeprefix("-"), c.startswith("-")) for c in binding.get("sort") or ()],
                limit=int(binding.get("limit") or shown.PAGE_ROWS),
                rows=binding.get("rows", "arrays"),
                ref=str(binding.get("ref")),
            )
        )
    except (views.BadPage, shown.Unreadable, shown.Busy) as exc:
        raise views.BadView(f"binding {prop}: {exc}") from exc


async def opaque(
    runtime: Runtime,
    made: dict[str, Any],
    tool_call_id: str | None,
    sources: dict[str, Any],
    *,
    shown_as: str | None = None,
    binds: str | None = None,
    template: str | None = None,
) -> str:
    """An opaque view — ``{"view": <payload>, "bind": {...}, "actions"?: {...}}``, the payload
    the UI service's own (A2UI or any other format), its bindings by prop or by JSON Pointer
    into it — checked, filled, kept for its actions (``tools.actions.kept_for``: by its id,
    for the actions route; ``binds``, ``template``: as :func:`~trellis.harness.tools.actions.
    keep` takes them) and sent to the screen as the ``render`` event ``{"view_id",
    "tool_call_id", "view", "bind", "data"}`` (and its ``actions``, when it declares any);
    what the model is told of it. ``shown_as``: the id it is shown again under (else its own,
    :func:`view_id`). :class:`~trellis.harness.views.BadView` naming what is wrong."""
    unknown = sorted(set(made) - OPAQUE_PARTS)
    if unknown:
        raise views.BadView(
            f"an opaque view has view and bind only: unknown key {', '.join(unknown)} (and "
            "actions, if its events make calls)"
        )
    bounded(made)
    bind = bindings(made.get("bind") or {})
    bind.update(bindings(references(made["view"])))  # a reference in it: a binding of its place
    payload = copy.deepcopy(made["view"])
    placed(payload, bind)
    data: dict[str, views.TablePage] = {}
    said = await filled(runtime, bind, data, payload, sources)
    made_id = shown_as or view_id(made)
    kept = {**made, "view_id": made_id}
    await actions.kept_for(runtime, kept, [made], binds=binds, template=template)
    view = {"view_id": made_id, "tool_call_id": tool_call_id, "view": payload, "bind": bind}
    declared = {"actions": made["actions"]} if made.get("actions") else {}
    send(runtime, {**view, "data": data, **declared})
    return f"Shown {made_id}" + "".join(f"; {x}" for x in said)


def send(runtime: Runtime, view: Any) -> None:
    """Send ``view`` to the run's front end: the one place a view is sent (``show``'s, a
    skill's, a tool's own, one shown again under its id, which replaces it on screen) — the
    ``render`` event, which the AG-UI surface carries as an activity keyed by the view's id
    (``agui.translate``) — within :data:`MAX_VIEW_CHARS` (:func:`within`)."""
    within(view)
    runtime.events.custom(RENDER, view=view)


def within(filled: Any) -> None:
    """``filled`` (a view, a call's arguments with their rows) at most :data:`MAX_VIEW_CHARS`
    characters of JSON: :class:`~trellis.harness.views.BadView` naming its size."""
    size = len(json.dumps(filled, default=str))
    if size > MAX_VIEW_CHARS:
        raise views.BadView(
            f"{size:,} characters filled, past what is sent at once (at most "
            f"{MAX_VIEW_CHARS:,}): ask for fewer rows or columns"
        )


def references(value: Any) -> dict[str, Any]:
    """Each data reference in ``value`` (an object of :data:`ROWS_KEY` alone), by the JSON
    Pointer to its place, as a binding (``rows: objects`` unless it says), walked without
    recursion; :class:`~trellis.harness.views.BadView` for one that is ``value`` itself."""
    found: dict[str, Any] = {}
    stack: list[tuple[Any, str]] = [(value, "")]
    while stack:
        at, pointer = stack.pop()
        if isinstance(at, dict) and list(at) == [ROWS_KEY]:
            if not pointer:
                raise views.BadView(f"{ROWS_KEY} stands for a value inside, not the whole")
            spec = at[ROWS_KEY]
            found[pointer] = {"rows": "objects", **spec} if isinstance(spec, dict) else spec
        elif isinstance(at, dict):
            stack += [(v, f"{pointer}/{_escaped(k)}") for k, v in at.items()]
        elif isinstance(at, list):
            stack += [(v, f"{pointer}/{n}") for n, v in enumerate(at)]
    return found


def _escaped(key: Any) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")


async def expanded(
    runtime: Runtime, args: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, views.Binding], dict[str, views.TablePage]] | None:
    """``args`` (a tool call's) with each data reference in it replaced by its table's first
    page, and each reference's binding and page by its place; ``None`` when it holds none.
    :class:`~trellis.harness.views.BadView` naming a bad one."""
    found = references(args)
    if not found:
        return None
    bind = bindings(found)
    rows = copy.deepcopy(args)
    data: dict[str, views.TablePage] = {}
    await filled(runtime, bind, data, rows, {})
    within(rows)
    return rows, bind, data


async def rows_placed(runtime: Runtime, args: dict[str, Any]) -> list[dict[str, Any]] | None:
    """What the data references in ``args`` (a call's, as the model wrote it) place, each by
    :data:`PLACED`'s fields, for the decision on the call; ``None`` when it holds none, or a
    bad one (the call is refused once decided, naming it: ``bridge._with_rows``)."""
    try:
        found = await expanded(runtime, args)
    except views.BadView:
        return None
    if found is None:
        return None
    _, bind, data = found
    return [
        {
            "at": at,
            "ref": b["ref"],
            "tool": shown.tool_of(runtime, b["ref"]),
            "table": b["table"],
            "rows": len(data[at]["rows"]),
            "total": data[at]["total"],
        }
        for at, b in bind.items()
    ]


def said_bound(
    runtime: Runtime,
    tool_call_id: str,
    bind: dict[str, views.Binding],
    data: dict[str, views.TablePage],
) -> None:
    """:data:`BOUND_ROWS` for call ``tool_call_id``: each reference's place, binding and page
    but its rows."""
    pages = {p: {k: v for k, v in page.items() if k != "rows"} for p, page in data.items()}
    runtime.events.custom(BOUND_ROWS, tool_call_id=tool_call_id, bind=bind, data=pages)
