"""``show``: the model shows the person a view of the run's stored results, on the run's front end,
without pausing the run.

The view is a tree of the user's own components (``views.View``: a component, its props, its
children, its props bound to tables of stored results). It comes from a skill's view template
(``template``: ``<skill>/<path>``, a JSON file of a skill the run was given, under
:data:`TEMPLATES`) or from the user's UI service (``TRELLIS_UI_URL``: ``compose(intent,
outlines)``). The harness knows no component: a name is checked only against the catalog the
UI service returns, and its props against that component's ``props_schema``. Every binding's
result, table and columns are checked, and its first page is put in the view's ``data``; the
view goes to the front end as the ``CUSTOM`` event :data:`RENDER`. The model reads which
component was shown and how many rows each binding has, never the rows.

Offered (``Agent.tools_for``) only in a run a front end started (``Runtime.frontend``) when a
UI service is configured or a skill of the agent carries a view template (:func:`offered`).
"""

from __future__ import annotations

import json
from typing import Any, Final

from trellis.contracts import ToolError, ToolSpec
from trellis.harness import shown, views
from trellis.harness.runtime import Runtime, current
from trellis.harness.tools.base import Tool

SHOW: Final = "show"
#: The ``CUSTOM`` event name a view is sent to the front end as.
RENDER: Final = "render"
#: Where a skill keeps its view templates.
TEMPLATES: Final = "views/"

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


async def _show(args: dict[str, Any]) -> str:
    runtime = current()
    assert runtime is not None  # the bridge runs a tool inside a run
    refs = [str(r) for r in args.get("results") or ()]
    sources = {ref: await _source(runtime, ref) for ref in refs}
    outlines = [shown.outline(ref, text) for ref, text in sources.items()]
    ui = runtime.agent.harness.ui
    template = args.get("template")
    if template:
        made, catalog = await _template(runtime, str(template)), None
        if ui is not None:
            catalog = await ui.catalog()
    elif ui is None:
        raise ToolError("no UI service is configured: name a skill's view template")
    else:
        catalog = await ui.catalog()
        made = await ui.compose(str(args.get("intent") or ""), outlines)
    try:
        view = views.checked(made, catalog)
    except views.BadView as exc:
        raise ToolError(str(exc)) from exc
    said = [await _filled(runtime, node, sources) for node in _nodes(view)]
    runtime.events.custom(RENDER, view=view)
    lines = [line for part in said for line in part]
    return f"Shown {view['component']} ({view['view_id']})" + "".join(f"; {x}" for x in lines)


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
            )
        except views.BadPage as exc:
            raise ToolError(f"binding {prop}: {exc}") from exc
        view["data"][prop] = page
        said.append(f"{prop}: {table} of {ref}, {page['total']} rows")
    return said
