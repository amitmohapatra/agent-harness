"""Actions on a shown view (``ViewAction``): an event on one of its components becomes a
governed call of one of the run's tools, its arguments filled in from what the event carries.

* **Declared** on any node of a view, as the UI service or the skill's template made it:
  ``"actions": {<event name>: {"tool", "args", "target"?}}`` — the event names are the UI
  service's, opaque here; ``args`` a template whose ``{{a.b}}`` values are filled from the event
  (:func:`filled`); ``target`` the id of a view of the same run the result re-renders (``None``:
  the view the event is on). ``show`` checks each (:func:`declared`: a tool the run has) and
  keeps a view that declares any (:func:`keep`), in the file store beside the run's files
  (:data:`FOLDER`: no listing of the user's files shows it), so any replica finds it.
* **Triggered** by the chat surface (``POST {path}/runs/{run}/views/{view}/actions/{name}``,
  the run's own user only): the event fills the template, the arguments are checked against
  the tool's schema, and a turn of the run's conversation (:func:`turn`) makes the one call —
  no model step — through the bridge, as every call is: policy, hooks, approval (a write
  pauses that turn as any call pauses its run) and budgets apply, and its result is a tool
  result as any (kept and cut as any). A turn needs no new run lifecycle: one sent while the
  conversation's turn works waits for it (``conversation.Mode.QUEUE``), one sent after the run
  ended is the conversation's next turn.
* **Of a call's own payload**: a payload the harness reads as no view (a UI tool's own
  arguments, data references in them: ``tools.bound``) declares nothing here; the call that
  put stored rows on the screen is kept (:func:`keep_call`), and the chat surface's calls route
  (``POST {path}/runs/{run}/calls/{call}/actions/{tool}``) makes the call of the agent's tool
  the front end names, with the arguments it gives, as an action's turn makes one — the run's
  own user only, a kept call only, the tool one the turn's agent has; no view is shown again.
* **Re-rendered**: once the call succeeds, the target view is shown again under its id
  (``show.shown_again``, ``bound.send``): on AG-UI the ``ACTIVITY_SNAPSHOT`` that replaces it
  on screen (``agui.translate``). One made from a skill's template is made again — its
  sources found again (the newest result of each call they name: the action's call's own, if
  it returned one), its SQL run again; one bound to fixed refs reads the same stored results
  (content-named, they never change), so only a new ``show`` shows other data.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError

from trellis.contracts import ConfigurationError, ToolError, ToolStatus
from trellis.contracts.views import ViewAction
from trellis.harness.files import scope
from trellis.harness.views import BadView

if TYPE_CHECKING:
    from trellis.harness.harness import Harness
    from trellis.harness.identity import Identity
    from trellis.harness.runtime import Runtime

#: The key of a view's node its actions are under.
ACTIONS: Final = "actions"
#: Where the file store keeps the views a run showed that declare actions, below its root: a
#: folder that is no tenant's (as ``pipeline.CARRIED_FOLDER``), then the run's scope.
FOLDER: Final = ".views"
#: A value of an argument template filled from the event: ``{{row.region}}``.
PLACEHOLDER: Final = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")
#: What the action turn's input says, as the conversation keeps it.
SAID: Final = "Action {name} on view {view_id}: {tool} {args}"
#: What a call that put stored rows on the screen is kept as, in place of a view's id
#: (:func:`keep_call`): what the calls route finds it by.
CALL: Final = "call:"


class BadAction(ValueError):
    """An action the event cannot fill, or whose arguments do not fit its tool: the message
    names what."""


def declared(view: Mapping[str, Any], nodes: list[Any]) -> dict[str, dict[str, Any]]:
    """Every action ``nodes`` (the view's) declare, by event name, each a :class:`ViewAction`
    as JSON; :class:`BadView` naming one that is not, or a name declared twice differently."""
    found: dict[str, dict[str, Any]] = {}
    for node in nodes:
        given = node.get(ACTIONS)
        if given is None:
            continue
        if not isinstance(given, dict):
            raise BadView(f"{ACTIONS} of {view['view_id']}: an object of actions by event name")
        for name, action in given.items():
            made = _action(name, action)
            if found.setdefault(name, made) != made:
                raise BadView(f"action {name} is declared twice, differently")
    return found


def _action(name: str, action: Any) -> dict[str, Any]:
    """Action ``name`` as declared, a :class:`ViewAction` as JSON: :class:`BadView` naming
    where it is not one."""
    try:
        return ViewAction.model_validate(action).model_dump()
    except ValidationError as exc:
        problem = exc.errors()[0]
        where = ".".join(str(p) for p in problem["loc"])
        raise BadView(f"action {name}: {where}: {problem['msg']}") from exc


async def kept_for(
    runtime: Runtime,
    view: Mapping[str, Any],
    nodes: list[Any],
    *,
    binds: str | None = None,
    template: str | None = None,
) -> None:
    """``view`` kept for its actions (:func:`keep`) when its ``nodes`` declare any, each a
    call of a tool the run has: a :class:`ToolError` naming one that is not. ``show``'s view,
    and an opaque one (``bound.opaque``: a UI service's own payload, a tool's own view)."""
    found = declared(view, nodes)
    for name, action in found.items():
        if action["tool"] not in runtime.toolbox:
            raise ToolError(f"action {name}: no tool {action['tool']} in this run")
    if found:
        await keep(runtime, view, found, binds=binds, template=template)


def folder(identity: Identity) -> str:
    """Where the views the run ``identity`` names showed are kept (:data:`FOLDER`)."""
    who = identity
    return f"{FOLDER}/{scope(who.tenant, who.user, who.conversation, who.run_id)}"


def asked(runtime: Runtime) -> bool:
    """Whether ``runtime`` is a turn an action of a shown view asked for (:func:`turn`)."""
    return runtime.frontend is not None and runtime.frontend.action is not None


def _name(view_id: str) -> str:
    return f"{hashlib.sha256(view_id.encode()).hexdigest()[:32]}.json"


async def keep(
    runtime: Runtime,
    view: Mapping[str, Any],
    actions: Mapping[str, Any],
    *,
    binds: str | None = None,
    template: str | None = None,
) -> None:
    """Keep ``view``, which declares ``actions``, in this run's folder for the actions route:
    with the schema of each tool its actions call, as the run has it now, the run whose
    stored results its bindings read (``binds``: this one unless another run showed it
    first), and the skill's ``template`` it was made from, if one was (made again when it is
    shown again: ``show.shown_again``)."""
    schemas = {a["tool"]: runtime.toolbox[a["tool"]].spec.input_schema for a in actions.values()}
    bound = binds or runtime.run_id
    kept = {"run_id": bound, "view": view, "actions": actions, "schemas": schemas}
    if template is not None:
        kept["template"] = template
    data = json.dumps(kept, default=str).encode()
    files = runtime.agent.harness.files
    await files.put(folder(runtime.identity), _name(str(view["view_id"])), data, source="show")


async def kept(harness: Harness, identity: Identity, view_id: str) -> dict[str, Any] | None:
    """What :func:`keep` kept of the view ``view_id`` in the folder of the run ``identity``
    names; ``None`` when it kept none so named."""
    data = await harness.files.read(folder(identity), _name(view_id))
    return None if data is None else json.loads(data)


async def keep_call(runtime: Runtime, call_id: str, tool: str) -> None:
    """Keep that call ``call_id`` of ``tool`` put stored rows on the run's screen (its
    arguments held data references, ``tools.bound``): a payload of the UI service's own the
    harness reads as no view, whose events reach the agent's tools by that call (the calls
    route of the chat surface)."""
    data = json.dumps({"run_id": runtime.run_id, "call": call_id, "tool": tool}).encode()
    files = runtime.agent.harness.files
    await files.put(folder(runtime.identity), _name(CALL + call_id), data, source=tool)


async def kept_call(harness: Harness, identity: Identity, call_id: str) -> dict[str, Any] | None:
    """What :func:`keep_call` kept of call ``call_id`` of the run ``identity`` names."""
    return await kept(harness, identity, CALL + call_id)


def filled(template: Any, event: Mapping[str, Any]) -> Any:
    """``template`` with each ``{{a.b}}`` filled from ``event``: a string that is only one
    placeholder takes the value as it is (a number stays one), one inside a longer string its
    text; :class:`BadAction` naming a value the event does not carry."""
    if isinstance(template, dict):
        return {k: filled(v, event) for k, v in template.items()}
    if isinstance(template, list):
        return [filled(v, event) for v in template]
    if not isinstance(template, str):
        return template
    whole = PLACEHOLDER.fullmatch(template.strip())
    if whole is not None:
        return _value(whole.group(1), event)
    return PLACEHOLDER.sub(lambda m: str(_value(m.group(1), event)), template)


def _value(path: str, event: Mapping[str, Any]) -> Any:
    found: Any = event
    for step in path.split("."):
        if not isinstance(found, Mapping) or step not in found:
            raise BadAction(f"the event carries no {path}")
        found = found[step]
    return found


def said(name: str, view_id: str, tool: str, args: Mapping[str, Any]) -> str:
    """The action turn's input: what was done, as the conversation keeps it."""
    return SAID.format(name=name, view_id=view_id, tool=tool, args=json.dumps(args, default=str))


async def turn(runtime: Runtime) -> Any:
    """The action a view's event asked of this turn (:func:`asked`: ``Frontend.action``),
    made — in place of the framework's step: its call's output, the turn's answer — and the
    target view shown again once it succeeds. The call is the bridge's, as any: one that needs
    approval pauses the turn."""
    from trellis.harness.tools import bridge, results, show  # noqa: PLC0415 - import cycle

    assert runtime.frontend is not None and runtime.frontend.action is not None  # asked()
    action = runtime.frontend.action
    tool = runtime.toolbox.get(action["tool"])
    if tool is None:  # the agent has it no more
        raise ConfigurationError(f"action {action['name']}: no tool {action['tool']} in this run")
    args = dict(action["args"])
    outcome = await bridge.call(tool, args)
    if outcome.status is not ToolStatus.OK:
        return outcome.output
    # kept as any call's result the model reads (a table, a large one), with its call: what a
    # template's source names, which the view shown again reads
    told = results.readable(outcome.output, tool.name, call=(tool.name, args))
    if action["target"] is not None:  # an event on a call's own payload names no view
        await show.shown_again(runtime, action["kept_in"], action["target"])
    return told
