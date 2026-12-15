"""A tool's own view: any tool's result (a function's, an OpenAPI operation's, an MCP tool's —
a company's UI service given to the agent as a tool, its name and arguments its own) may
carry a view for the screen, bound to the run's stored results, under one reserved key:

    {"trellis/view": {"view": <the UI service's own payload>, "bind": {<key>: Binding}}}

at the top of the result's JSON object (an MCP tool's ``structuredContent``, an OpenAPI
operation's JSON body, a function's dict, or such an object as JSON text) or of an MCP
result's ``_meta`` (keys there are namespaced ``prefix/name``: MCP's general fields). The
``view`` is opaque: the harness reads only ``bind``, each key a prop (its first page in the
event's ``data``) or a JSON Pointer into ``view`` (its rows put there too: ``tools/bound.py``,
which data references in a call's arguments share). A key with a ``/`` in it is no field of
ordinary data, so nothing else is taken for a view. It is an opaque view (``bound.opaque``).

In a run a front end started, the view is checked, filled and sent as the ``CUSTOM``
event ``render`` — ``{"view_id", "tool_call_id", "view", "bind", "data"}``, the call's id its
``tool_call_id`` — and the model reads ``Shown <view_id>; <key>: <table> of <ref>, <n> rows``
in the marker's place (the result's other keys as they were); a view that cannot be shown is
the call's error, naming what (``views.BadView``). Without a front end there is nothing to
render to: the result is the tool's, as it returned it.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Final

from trellis.contracts import ToolError, ToolOutcome, ToolStatus
from trellis.harness import views
from trellis.harness.runtime import Runtime
from trellis.harness.tools import actions, bound
from trellis.harness.tools import shown as resolvers
from trellis.harness.tools.base import META, failed_output

#: The key a tool's result carries a view under.
VIEW_KEY: Final = "trellis/view"
#: The code of the warning that a view an action targets was not shown again.
NOT_SHOWN: Final = "VIEW_NOT_SHOWN"


def _held(output: Any) -> dict[str, Any] | None:
    """The object at the top of ``output`` (or of its JSON text) that holds :data:`VIEW_KEY`:
    :class:`~trellis.harness.views.BadView` for a text too deep to read."""
    if isinstance(output, str) and VIEW_KEY in output:
        try:
            output = json.loads(output)
        except ValueError:
            return None
        except RecursionError as exc:  # deeper than JSON is read: far past what a view may be
            raise views.BadView(f"a view nests at most {bound.MAX_DEPTH} levels deep") from exc
    return output if isinstance(output, dict) and VIEW_KEY in output else None


async def shown(runtime: Runtime, ref: str, outcome: ToolOutcome) -> ToolOutcome:
    """``outcome`` (call ``ref``'s) once the view it carries is on the screen: the model's
    confirmation in its place, or the call's error naming what is wrong with it. As it was
    when it carries none, failed, or no front end started the run."""
    if runtime.frontend is None or outcome.status is not ToolStatus.OK:
        return outcome
    meta = outcome.metadata.get(META)
    try:
        held = _held(outcome.output)
        in_meta = held is None and isinstance(meta, dict) and VIEW_KEY in meta
        if held is None and not in_meta:
            return outcome
        made = held[VIEW_KEY] if held is not None else meta[VIEW_KEY]  # type: ignore[index]
        said = await _rendered(runtime, ref, made)
    except views.BadView as exc:
        return _refused(outcome, exc)
    if held is not None:
        return outcome.model_copy(update={"output": {**held, VIEW_KEY: said}})
    return _out_of_meta(outcome, meta)


def _refused(outcome: ToolOutcome, exc: views.BadView) -> ToolOutcome:
    """``outcome`` as the call's error a view it carries that cannot be shown is, naming why."""
    error = {"status": ToolStatus.ERROR, "error_class": type(exc).__name__}
    return outcome.model_copy(update={**error, "output": failed_output(outcome.tool, exc)})


def _out_of_meta(outcome: ToolOutcome, meta: Any) -> ToolOutcome:
    """``outcome`` without the view its MCP ``_meta`` carried (on the render event, not
    twice)."""
    rest = {k: v for k, v in meta.items() if k != VIEW_KEY}
    metadata = {k: v for k, v in outcome.metadata.items() if k != META}
    return outcome.model_copy(update={"metadata": {**metadata, **({META: rest} if rest else {})}})


async def _rendered(runtime: Runtime, ref: str, made: Any) -> str:
    """``made`` checked, filled and sent to the screen (``bound.opaque``); what the model is
    told of it."""
    if not isinstance(made, dict) or "view" not in made:
        raise views.BadView(f"{VIEW_KEY} is an object of view and bind")
    return await bound.opaque(runtime, made, ref, {})


async def shown_again(runtime: Runtime, kept_in: str, view_id: str) -> None:
    """The view ``view_id`` kept in the folder of run ``kept_in`` (one that declares actions:
    ``tools.actions.keep``) shown again under its id; kept in this run's folder too. Its
    bindings name fixed stored results (content-named, never changed), read again from the run
    that showed it. A view not kept, or one that cannot be shown now, is a warning on the
    run's stream: the action's call stands."""
    harness = runtime.agent.harness
    where = runtime.identity.model_copy(update={"run_id": kept_in})
    found = await actions.kept(harness, where, view_id)
    if found is None:
        runtime.events.warning(NOT_SHOWN, f"no view {view_id} of run {kept_in} to show again")
        return
    try:
        await _read_again(runtime, found, view_id)
    except ToolError as exc:
        runtime.events.warning(NOT_SHOWN, f"view {view_id} not shown again: {exc}")


async def _read_again(runtime: Runtime, found: dict[str, Any], view_id: str) -> None:
    """The kept view ``found`` (bound to fixed refs) filled again from the run that showed it
    and sent under its id ``view_id`` (``bound.opaque``): its parts, its references in its
    payload."""
    view = copy.deepcopy(found["view"])
    binds = str(found["run_id"])
    made = {k: v for k, v in view.items() if k in bound.OPAQUE_PARTS}
    bind = [*(made.get("bind") or {}).values(), *bound.references(made["view"]).values()]
    sources = await _read(runtime, binds, bind)
    await bound.opaque(runtime, made, None, sources, shown_as=view_id, binds=binds)


async def _read(runtime: Runtime, binds: str, bind: list[Any]) -> dict[str, Any]:
    """The stored result each binding of ``bind`` names, read from run ``binds``, by ref:
    a :class:`ToolError` naming one it keeps no more."""
    sources: dict[str, Any] = {}
    for binding in bind:
        ref = str(binding.get("ref"))
        if ref not in sources:
            text = await resolvers.source(runtime.agent.harness, runtime.tenant, binds, ref)
            if text is None:
                raise ToolError(f"no stored result {ref} of run {binds}")
            sources[ref] = text
    return sources
