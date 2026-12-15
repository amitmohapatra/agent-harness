"""``show``: the model shows the person a view of the run's stored results, on the run's front end,
without pausing the run.

The view is a tree of the user's own components (``views.View``: a component, its props, its
children, its props bound to tables of stored results). It comes from a skill's view template
(``template``: ``<skill>/<path>``, a JSON file of a skill the run was given, under
:data:`TEMPLATES`) or from the user's UI service (``TRELLIS_UI_URL``: ``compose(intent,
outlines)``). The harness knows no component: a name is checked only against the catalog the
UI service returns, and its props against that component's ``props_schema``. Every binding's
result, table and columns are checked, and its first page is put in the view's ``data``; the
view goes to the front end as the event :data:`RENDER` (``bound.send``), which the AG-UI surface
carries as an ``ACTIVITY_SNAPSHOT`` keyed by the view's id. The model reads which
component was shown and how many rows each binding has, never the rows.

A view in a format of its own (A2UI or any other) is opaque: ``{"view": <payload>, "bind":
{...}}`` — no ``component`` — its bindings by JSON Pointer into the payload, no catalog
checked (``bound.opaque``, which a tool's own view shares: ``tools/tool_view.py``). Checking
and filling bindings is ``tools/bound.py``'s, for both.

Offered (``Agent.tools_for``) only in a run a front end started (``Runtime.frontend``) when a
UI service is configured or a skill of the agent carries a view template (:func:`offered`).
"""

from __future__ import annotations

import copy
import json
from typing import Any, Final, cast

from trellis.contracts import ToolError, ToolSpec
from trellis.harness import views
from trellis.harness.runtime import Runtime, current
from trellis.harness.tools import actions, bound, shown, templated
from trellis.harness.tools.base import Tool, arguments_problem

SHOW: Final = "show"
#: The ``CUSTOM`` event name a view is sent to the front end as.
RENDER: Final = bound.RENDER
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


#: The keys of a view node the harness fills: a binding's pointer may not name them.
OWN_KEYS: Final = frozenset(
    {"", "view_id", "tool_call_id", "bind", "data", "children", "component"}
)


def checked(view: Any, catalog: list[dict[str, Any]] | None) -> views.View:
    """``view`` as the UI service or the template made it — every key of each node kept, as
    it is: the format around the bindings is theirs — with its parts filled in (its id:
    ``bound.view_id``), each of its components in ``catalog`` and its props fitting the
    component's ``props_schema`` (``None``: no catalog to check against, a skill's own
    template, or a UI service that serves none); :class:`BadView` naming what is not (past
    ``bound.MAX_DEPTH`` or ``bound.MAX_NODES`` too)."""
    bound.bounded(view)
    return _node(view, _known(catalog))


def _known(catalog: Any) -> dict[str, dict[str, Any]] | None:
    """The catalog's components by name: :class:`BadView` for one that is no list of named
    components."""
    if catalog is None:
        return None
    if not isinstance(catalog, list) or not all(
        isinstance(c, dict) and isinstance(c.get("name"), str) for c in catalog
    ):
        raise views.BadView("the UI service's catalog is not a list of named components")
    return {c["name"]: c for c in catalog}


def _node(view: Any, known: dict[str, dict[str, Any]] | None) -> views.View:
    if not isinstance(view, dict) or not isinstance(view.get("component"), str):
        raise views.BadView("a view is an object naming its component")
    children = view.get("children") or []
    if not isinstance(children, list):
        raise views.BadView(f"{view['component']}: children is a list of views")
    props = _props(view["component"], view.get("props") or {}, known)
    filled = {
        "tool_call_id": view.get("tool_call_id"),
        "props": props,
        "children": [_node(c, known) for c in children],
        "bind": bound.bindings(view.get("bind") or {}),
    }
    shown = cast("views.View", {**view, **filled, "data": {}})
    bound.placed(shown, shown["bind"], OWN_KEYS)
    shown["view_id"] = str(view.get("view_id") or bound.view_id(dict(shown)))
    return shown


def _props(component: str, props: Any, known: dict[str, dict[str, Any]] | None) -> Any:
    """``component``'s ``props``, when it is in the catalog (``known``) and they fit its
    ``props_schema``."""
    if known is not None and component not in known:
        raise views.BadView(f"no component {component} in the UI service's catalog")
    schema = (known or {}).get(component, {}).get("props_schema")
    problem = arguments_problem(schema, props) if isinstance(schema, dict) else None
    if problem is not None:
        raise views.BadView(f"{component} props: {problem}")
    return props


async def _show(args: dict[str, Any]) -> str:
    runtime = current()
    assert runtime is not None  # the bridge runs a tool inside a run
    refs = [str(r) for r in args.get("results") or ()]
    sources = {ref: await bound.source(runtime, ref) for ref in refs}
    outlines = [
        shown.outline(ref, text, shown.base_of(runtime, ref)) for ref, text in sources.items()
    ]
    made, catalog = await _made(runtime, args, outlines)
    made = await _skill_filled(runtime, args, made, sources)
    if made is None:
        return ROOT_NOT_SHOWN
    if isinstance(made, dict) and "view" in made and "component" not in made:
        return await bound.opaque(runtime, made, None, sources, template=args.get("template"))
    return await _sent(runtime, checked(made, catalog), sources, args.get("template"))


async def _sent(
    runtime: Runtime, view: views.View, sources: dict[str, Any], template: str | None = None
) -> str:
    """A checked ``view`` filled, kept for its actions (with the skill's ``template`` it was
    made from, which shows it again: :func:`shown_again`) and sent to the screen; what the
    model is told of it."""
    said = [
        await bound.filled(runtime, node["bind"], node["data"], node, sources)
        for node in _nodes(view)
    ]
    bound.within(view)  # before its actions are kept
    await actions.kept_for(runtime, view, _nodes(view), template=template)
    bound.send(runtime, view)
    lines = [line for part in said for line in part]
    return f"Shown {view['component']} ({view['view_id']})" + "".join(f"; {x}" for x in lines)


#: What ``show`` says when a template's root is not shown (``when``): nothing was sent.
ROOT_NOT_SHOWN: Final = (
    "Not shown: the template's when check of its root did not hold; nothing was sent"
)


async def _skill_filled(
    runtime: Runtime,
    args: dict[str, Any],
    made: Any,
    sources: dict[str, Any],
    *,
    newest: bool = False,
) -> Any:
    """A skill's template as it is shown (``tools.templated``: its sources, its derived
    results, its ``when`` checks and repeats, its text from SQL), each of its sources' text put
    in ``sources`` by its stored ref; ``None`` when its root is not shown. A UI service's view
    as it is. ``newest``: made again after an action (``templated.filled``)."""
    template = args.get("template")
    if not template:
        return made
    skill = str(template).partition("/")[0]
    shown, found = await templated.filled(runtime, skill, made, newest=newest)
    sources.update(found)
    return shown


async def _made(
    runtime: Runtime, args: dict[str, Any], outlines: list[views.Outline]
) -> tuple[Any, list[dict[str, Any]] | None]:
    """The view as the skill's template or the UI service made it, and the catalog to check
    it against (``None``: a template with no UI service, or a UI service with no catalog)."""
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
    except RecursionError as exc:  # deeper than JSON is read: far past what a view may be
        raise views.BadView(f"a view nests at most {bound.MAX_DEPTH} levels deep") from exc


# --------------------------------------------------------------------------- actions (H13)


async def shown_again(runtime: Runtime, kept_in: str, view_id: str) -> None:
    """The view ``view_id`` kept in the folder of run ``kept_in`` (one that declares actions:
    ``tools.actions.keep``) shown again under its id; kept in this run's folder too. One made
    from a skill's template is made again in this run — its sources found again, the newest
    result of the call each names (an action's call that returned one is the newest), its SQL
    run again — so it shows what the action changed; any other's bindings name fixed stored
    results (content-named, never changed), read again from the run that showed it. A view not
    kept, or one that cannot be shown now, is a warning on the run's stream: the action's call
    stands."""
    harness = runtime.agent.harness
    where = runtime.identity.model_copy(update={"run_id": kept_in})
    found = await actions.kept(harness, where, view_id)
    if found is None:
        runtime.events.warning(NOT_SHOWN, f"no view {view_id} of run {kept_in} to show again")
        return
    if found.get("template"):
        await _made_again(runtime, str(found["template"]), view_id)
        return
    try:
        await _read_again(runtime, found, view_id)
    except ToolError as exc:
        runtime.events.warning(NOT_SHOWN, f"view {view_id} not shown again: {exc}")


async def _read_again(runtime: Runtime, found: dict[str, Any], view_id: str) -> None:
    """The kept view ``found`` (bound to fixed refs) filled again from the run that showed it
    and sent under its id ``view_id``: ``show``'s, or an opaque one (``bound.opaque``)."""
    view = copy.deepcopy(found["view"])
    binds = str(found["run_id"])
    if "component" not in view:  # an opaque view: its parts, its references in its payload
        made = {k: v for k, v in view.items() if k in bound.OPAQUE_PARTS}
        bind = [*(made.get("bind") or {}).values(), *bound.references(made["view"]).values()]
        sources = await _read(runtime, binds, bind)
        await bound.opaque(runtime, made, None, sources, shown_as=view_id, binds=binds)
        return
    nodes = _nodes(cast("views.View", view))
    sources = await _read(runtime, binds, [b for n in nodes for b in n["bind"].values()])
    for node in nodes:
        await bound.filled(runtime, node["bind"], node["data"], node, sources)
    bound.send(runtime, view)
    await actions.keep(runtime, view, found["actions"], binds=binds)


async def _read(runtime: Runtime, binds: str, bind: list[Any]) -> dict[str, Any]:
    """The stored result each binding of ``bind`` names, read from run ``binds``, by ref:
    a :class:`ToolError` naming one it keeps no more."""
    sources: dict[str, Any] = {}
    for binding in bind:
        ref = str(binding.get("ref"))
        if ref not in sources:
            text = await shown.source(runtime.agent.harness, runtime.tenant, binds, ref)
            if text is None:
                raise ToolError(f"no stored result {ref} of run {binds}")
            sources[ref] = text
    return sources


async def _made_again(runtime: Runtime, template: str, view_id: str) -> None:
    """The view ``view_id`` made from the skill's ``template`` again in this run, as ``show``
    makes it, and sent under its id (:func:`shown_again`); one that cannot be, or whose root
    is not shown now, is a warning."""
    args = {"template": template}
    sources: dict[str, Any] = {}
    try:
        made, catalog = await _made(runtime, args, [])
        made = await _skill_filled(runtime, args, made, sources, newest=True)
        if made is None:
            raise ToolError(ROOT_NOT_SHOWN)
        if isinstance(made, dict) and "view" in made and "component" not in made:
            await bound.opaque(runtime, made, None, sources, shown_as=view_id, template=template)
            return
        await _sent(runtime, checked({**made, "view_id": view_id}, catalog), sources, template)
    except ToolError as exc:
        runtime.events.warning(NOT_SHOWN, f"view {view_id} not shown again: {exc}")
