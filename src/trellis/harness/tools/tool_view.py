"""A tool's own view: any tool's result (a function's, an OpenAPI operation's, an MCP tool's —
a company's UI service given to the agent as a tool, its name and arguments its own) may
carry a view for the screen, bound to the run's stored results, under one reserved key:

    {"trellis/view": {"view": <the UI service's own payload>, "bind": {<key>: Binding}}}

at the top of the result's JSON object (an MCP tool's ``structuredContent``, an OpenAPI
operation's JSON body, a function's dict, or such an object as JSON text) or of an MCP
result's ``_meta`` (keys there are namespaced ``prefix/name``: MCP's general fields). The
``view`` is opaque: the harness reads only ``bind``, each key a prop (its first page in the
event's ``data``) or a JSON Pointer into ``view`` (its rows put there too: ``tools/bound.py``,
which ``show`` shares). A key with a ``/`` in it is no field of ordinary data, so nothing else
is taken for a view. It is an opaque view, as a UI service's ``/compose`` may answer ``show``
(``bound.opaque``: one implementation).

In a run a front end started, the view is checked, filled and sent as ``show``'s ``CUSTOM``
event ``render`` — ``{"view_id", "tool_call_id", "view", "bind", "data"}``, the call's id its
``tool_call_id`` — and the model reads ``Shown <view_id>; <key>: <table> of <ref>, <n> rows``
in the marker's place (the result's other keys as they were); a view that cannot be shown is
the call's error, naming what (``views.BadView``). Without a front end there is nothing to
render to: the result is the tool's, as it returned it.
"""

from __future__ import annotations

import json
from typing import Any, Final

from trellis.contracts import ToolOutcome, ToolStatus
from trellis.harness import views
from trellis.harness.runtime import Runtime
from trellis.harness.tools import bound
from trellis.harness.tools.base import META, failed_output

#: The key a tool's result carries a view under.
VIEW_KEY: Final = "trellis/view"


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


def _out_of_meta(outcome: ToolOutcome, meta: dict[str, Any]) -> ToolOutcome:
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
