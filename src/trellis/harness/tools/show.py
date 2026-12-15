"""``show``: the model shows the person a view of the run's stored results, on the run's front end,
without pausing the run.

The view is a tree of the user's own components (``views.View``: a component, its props, its
children, its props bound to tables of stored results). It comes from a skill's view template
(``template``: ``<skill>/<path>``, a JSON file of a skill the run was given, under
:data:`TEMPLATES`) or from the user's UI service (``TRELLIS_UI_URL``: ``compose(intent,
outlines)``). The harness knows no component: a name is checked only against the catalog the
UI service returns, and its props against that component's ``props_schema``. Every binding's
result, table and columns are checked, and its first page is put in the view's ``data``; the
view goes to the front end as the event :data:`RENDER` (:func:`send`), which the AG-UI surface
carries as an ``ACTIVITY_SNAPSHOT`` keyed by the view's id. The model reads which
component was shown and how many rows each binding has, never the rows.

Offered (``Agent.tools_for``) only in a run a front end started (``Runtime.frontend``) when a
UI service is configured or a skill of the agent carries a view template (:func:`offered`).
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Final, cast

from trellis.contracts import ToolError, ToolSpec
from trellis.harness import views
from trellis.harness.runtime import Runtime, current
from trellis.harness.tools import actions, shown, templated
from trellis.harness.tools.base import Tool, arguments_problem

SHOW: Final = "show"
#: The ``CUSTOM`` event name a view is sent to the front end as.
RENDER: Final = "render"
#: Where a skill keeps its view templates.
TEMPLATES: Final = "views/"
#: The warning a view an action's call should show again, and cannot, is said with.
NOT_SHOWN: Final = "VIEW_NOT_SHOWN"

SPEC: Final = ToolSpec(
    name=SHOW,
    description="Show the user a view of stored results on their screen (a table, a chart, "
    "a card...), without waiting for them. Name the results (the refs a large result gives) "
    "and either what to show (intent) or a skill's view template.",
    input_schema={
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The refs of the stored results the view shows.",
            },
            "intent": {"type": "string", "description": "What the view should show."},
            "template": {
                "type": "string",
                "description": "A skill's view template: <skill>/views/<name>.json.",
            },
        },
        "required": ["results"],
    },
    source="local",
    side_effects="read",
)


def show_tool() -> Tool:
    return Tool(SPEC, _show, confined=True)


async def offered(runtime: Runtime) -> bool:
    """Whether ``runtime`` is offered ``show``: a front end started it and a UI service is
    configured, or a skill of its agent carries a view template."""
    if runtime.frontend is None:
        return False
    if runtime.agent.harness.ui is not None:
        return True
    skills = runtime.agent.skills
    if skills is None:
        return False
    for name in await skills.pinned():
        try:
            files = (await skills.document(name)).files
        except ToolError:  # a skill its source no longer serves: it carries nothing now
            continue
        if any(f.startswith(TEMPLATES) for f in files):
            return True
    return False


#: What a binding may say: any other key is refused.
BINDING_KEYS: Final = frozenset(views.Binding.__annotations__)


def checked(view: Any, catalog: list[dict[str, Any]] | None) -> views.View:
    """``view`` as the UI service or the template made it — every key of each node kept, as
    it is: the format around the bindings is theirs — with its parts filled in (its id:
    :func:`_view_id`), each of its
    components in ``catalog`` and its props fitting the component's ``props_schema``
    (``None``: no catalog to check against, a skill's own template); :class:`BadView` naming
    what is not."""
    if not isinstance(view, dict) or not isinstance(view.get("component"), str):
        raise views.BadView("a view is an object naming its component")
    props = _props(view["component"], view.get("props") or {}, catalog)
    filled = {
        "tool_call_id": view.get("tool_call_id"),
        "props": props,
        "children": [checked(c, catalog) for c in view.get("children") or ()],
        "bind": _bindings(view.get("bind") or {}),
    }
    shown = cast("views.View", {**view, **filled, "data": {}})
    for key in shown["bind"]:
        if key.startswith("/"):
            _place(shown, key)  # it names a place there, or the view is refused
    shown["view_id"] = str(view.get("view_id") or _view_id(shown))
    return shown


def _props(component: str, props: Any, catalog: list[dict[str, Any]] | None) -> Any:
    """``component``'s ``props``, when it is in ``catalog`` and they fit its
    ``props_schema``."""
    known = {c["name"]: c for c in catalog or ()}
    if catalog is not None and component not in known:
        raise views.BadView(f"no component {component} in the UI service's catalog")
    schema = known.get(component, {}).get("props_schema")
    problem = arguments_problem(schema, props) if schema else None
    if problem is not None:
        raise views.BadView(f"{component} props: {problem}")
    return props


def _place(view: Any, pointer: str) -> tuple[Any, Any]:
    """The object or list a JSON Pointer's last step is in, in ``view``, and that step (a key
    of the object, there or not yet; an index within the list):
    :class:`~trellis.harness.views.BadView` when its parent is not there."""
    steps = [s.replace("~1", "/").replace("~0", "~") for s in pointer[1:].split("/")]
    place: Any = view
    for step in steps[:-1]:
        place = _step(place, step, pointer)
    last = steps[-1]
    if isinstance(place, list):
        _step(place, last, pointer)  # an index within it
        return place, int(last)
    if not isinstance(place, dict):
        raise views.BadView(f"binding {pointer}: no such place in the view")
    return place, last


def _step(place: Any, step: str, pointer: str) -> Any:
    """What one step of ``pointer`` leads to from ``place``."""
    if isinstance(place, dict) and step in place:
        return place[step]
    if isinstance(place, list) and step.isdigit() and int(step) < len(place):
        return place[int(step)]
    raise views.BadView(f"binding {pointer}: no such place in the view")


def _bindings(bind: dict[str, Any]) -> dict[str, views.Binding]:
    """A view's bindings, each an object of :data:`BINDING_KEYS` only."""
    for prop, binding in bind.items():
        if not isinstance(binding, dict):
            raise views.BadView(f"binding {prop}: an object naming its ref and table")
        unknown = sorted(set(binding) - BINDING_KEYS)
        if unknown:
            raise views.BadView(f"binding {prop}: unknown key {', '.join(unknown)}")
    return dict(bind)


def _view_id(view: views.View) -> str:
    """A view's id when it names none: the same for the same view every time (all it says,
    its children's ids with it), so a later view of it can name the one it replaces."""
    made = {k: v for k, v in view.items() if k not in ("view_id", "data")}
    digest = hashlib.sha256(json.dumps(made, sort_keys=True, default=str).encode()).hexdigest()
    return f"view_{digest[:16]}"


async def _show(args: dict[str, Any]) -> str:
    runtime = current()
    assert runtime is not None  # the bridge runs a tool inside a run
    refs = [str(r) for r in args.get("results") or ()]
    sources = {ref: await _source(runtime, ref) for ref in refs}
    outlines = [shown.outline(ref, text) for ref, text in sources.items()]
    made, catalog = await _made(runtime, args, outlines)
    try:
        made = await _skill_filled(runtime, args, made, sources)
        if made is None:
            return ROOT_NOT_SHOWN
        view = checked(made, catalog)
    except views.BadView as exc:
        raise ToolError(str(exc)) from exc
    said = [await _filled(runtime, node, sources) for node in _nodes(view)]
    await _with_actions(runtime, view)
    send(runtime, view)
    lines = [line for part in said for line in part]
    return f"Shown {view['component']} ({view['view_id']})" + "".join(f"; {x}" for x in lines)


def send(runtime: Runtime, view: views.View) -> None:
    """Send ``view`` to the run's front end: the one place a view is sent, a new one or one
    shown again under its id (which replaces it on screen) — the ``render`` event, which the
    AG-UI surface carries as an activity keyed by the view's id (``agui.translate``)."""
    runtime.events.custom(RENDER, view=view)


#: What ``show`` says when a template's root is not shown (``when``): nothing was sent.
ROOT_NOT_SHOWN: Final = (
    "Not shown: the template's when check of its root did not hold; nothing was sent"
)


async def _skill_filled(
    runtime: Runtime, args: dict[str, Any], made: Any, sources: dict[str, Any]
) -> Any:
    """A skill's template as it is shown (``tools.templated``: its sources, its derived
    results, its ``when`` checks and repeats, its text from SQL), each of its sources' text put
    in ``sources`` by its stored ref; ``None`` when its root is not shown. A UI service's view
    as it is."""
    template = args.get("template")
    if not template:
        return made
    shown, found = await templated.filled(runtime, str(template).partition("/")[0], made)
    sources.update(found)
    return shown


async def _made(
    runtime: Runtime, args: dict[str, Any], outlines: list[views.Outline]
) -> tuple[Any, list[dict[str, Any]] | None]:
    """The view as the skill's template or the UI service made it, and the catalog to check
    it against (``None``: a template with no UI service)."""
    ui = runtime.agent.harness.ui
    template = args.get("template")
    if template:
        made = await _template(runtime, str(template))
        return made, None if ui is None else await ui.catalog()
    if ui is None:
        raise ToolError("no UI service is configured: name a skill's view template")
    catalog = await ui.catalog()
    return await ui.compose(str(args.get("intent") or ""), outlines), catalog


def _nodes(view: views.View) -> list[views.View]:
    return [view, *(n for child in view["children"] for n in _nodes(child))]


async def _source(runtime: Runtime, ref: str) -> Any:
    text = await shown.source(runtime.agent.harness, runtime.tenant, runtime.run_id, ref)
    if text is None:
        raise ToolError(f"no stored result {ref} in this run")
    return text


async def _template(runtime: Runtime, template: str) -> Any:
    """The view a skill's template file holds (``<skill>/<path>``)."""
    skill, _, path = template.partition("/")
    skills = runtime.agent.skills
    if skills is None or not path.startswith(TEMPLATES):
        raise ToolError(f"no view template {template}: say <skill>/{TEMPLATES}<name>.json")
    try:
        return json.loads(await skills.read_file(skill, path))
    except ValueError as exc:
        raise ToolError(f"the view template {template} is not JSON") from exc


async def _filled(runtime: Runtime, view: views.View, sources: dict[str, Any]) -> list[str]:
    """Each binding of ``view`` checked and its first page put in its ``data``; what the
    model is told of each."""
    said = []
    for prop, binding in view["bind"].items():
        ref, table = binding.get("ref"), binding.get("table")
        if ref not in sources:
            sources[ref] = await _source(runtime, str(ref))
        text = sources[ref]
        names = {t["name"] for t in shown.outline(str(ref), text)["tables"]}
        if table not in names:
            raise ToolError(f"binding {prop}: no table {table} in {ref}")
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
            raise ToolError(f"binding {prop}: {exc}") from exc
        view["data"][prop] = page
        if prop.startswith("/"):  # a place in the view's own payload: its rows there
            place, key = _place(view, prop)
            place[key] = page["rows"]
        said.append(f"{prop}: {table} of {ref}, {page['total']} rows")
    return said


# --------------------------------------------------------------------------- actions (H13)


async def _with_actions(runtime: Runtime, view: views.View) -> None:
    """``view`` kept for its actions (``tools.actions``) when its nodes declare any, each a
    call of a tool the run has: a :class:`ToolError` naming one that is not."""
    try:
        declared = actions.declared(view, _nodes(view))
    except views.BadView as exc:
        raise ToolError(str(exc)) from exc
    for name, action in declared.items():
        if action["tool"] not in runtime.toolbox:
            raise ToolError(f"action {name}: no tool {action['tool']} in this run")
    if declared:
        await actions.keep(runtime, view, declared)


async def shown_again(runtime: Runtime, kept_in: str, view_id: str) -> None:
    """The view ``view_id`` kept in the folder of run ``kept_in`` (one that declares actions:
    ``tools.actions.keep``) shown again under its id, its bindings read again from the run
    that showed it; kept in this run's folder too. A view not kept, or one that cannot be
    shown now, is a warning on the run's stream: the action's call stands."""
    harness = runtime.agent.harness
    where = runtime.identity.model_copy(update={"run_id": kept_in})
    found = await actions.kept(harness, where, view_id)
    if found is None:
        runtime.events.warning(NOT_SHOWN, f"no view {view_id} of run {kept_in} to show again")
        return
    view = cast("views.View", copy.deepcopy(found["view"]))
    binds = str(found["run_id"])
    try:
        sources: dict[str, Any] = {}
        for node in _nodes(view):
            for binding in node["bind"].values():
                ref = str(binding.get("ref"))
                if ref not in sources:
                    text = await shown.source(harness, runtime.tenant, binds, ref)
                    if text is None:
                        raise ToolError(f"no stored result {ref} of run {binds}")
                    sources[ref] = text
        for node in _nodes(view):
            await _filled(runtime, node, sources)
    except ToolError as exc:
        runtime.events.warning(NOT_SHOWN, f"view {view_id} not shown again: {exc}")
        return
    send(runtime, view)
    await actions.keep(runtime, view, found["actions"], binds=binds)
