"""The calls route: an event on what a UI tool's call put on the screen (its own arguments,
data references in them: ``tools.bound``) becomes a governed call of one of the run's tools.

* **Kept**: a call whose arguments held data references, in a run a front end started, is kept
  as one that put stored rows on the screen (:func:`keep_call`), in the file store beside the
  run's files (:data:`FOLDER`: no listing of the user's files shows it), so any replica finds
  it.
* **Triggered** by the chat surface (``POST {path}/runs/{run}/calls/{call}/actions/{tool}``,
  the run's own user only, a kept call only): a turn of the run's conversation (:func:`turn`)
  makes the one call of the agent's tool the front end names, with the arguments it gives —
  no model step — through the bridge, as every call is: policy, hooks, approval (a write
  pauses that turn as any call pauses its run) and budgets apply, and its result is a tool
  result as any (kept and cut as any). A turn needs no new run lifecycle: one sent while the
  conversation's turn works waits for it (``conversation.Mode.QUEUE``), one sent after the run
  ended is the conversation's next turn.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import ConfigurationError, ToolStatus
from trellis.harness.files import scope

if TYPE_CHECKING:
    from trellis.harness.agent import Agent
    from trellis.harness.harness import Harness
    from trellis.harness.identity import Identity
    from trellis.harness.runtime import Runtime
    from trellis.harness.tools.base import Tool

#: Where the file store keeps the calls that put stored rows on a run's screen, below its root:
#: a folder that is no tenant's (as ``pipeline.CARRIED_FOLDER``), then the run's scope.
FOLDER: Final = ".views"
#: What the call's turn's input says, as the conversation keeps it.
SAID: Final = "Action {name} on view {view_id}: {tool} {args}"
#: Why the calls route refuses a tool of the framework's own the harness did not make
#: (:func:`unmade`), and what makes it clickable.
UNMADE: Final = (
    "{tool} is a tool of the agent's own framework (a hand-built graph's ToolNode holds it), "
    "which the harness cannot call: bind it as a tool the harness made — the run's tools as "
    "the harness converts them, or await h.harness_tools() — to make it clickable"
)
#: What a call that put stored rows on the screen is kept as (:func:`keep_call`): what the
#: calls route finds it by.
CALL: Final = "call:"


def folder(identity: Identity) -> str:
    """Where the calls of the run ``identity`` names are kept (:data:`FOLDER`)."""
    who = identity
    return f"{FOLDER}/{scope(who.tenant, who.user, who.conversation, who.run_id)}"


def asked(runtime: Runtime) -> bool:
    """Whether ``runtime`` is a turn the calls route asked for (:func:`turn`)."""
    return runtime.frontend is not None and runtime.frontend.action is not None


def _name(key: str) -> str:
    return f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"


async def keep_call(runtime: Runtime, call_id: str, tool: str) -> None:
    """Keep that call ``call_id`` of ``tool`` put stored rows on the run's screen (its
    arguments held data references, ``tools.bound``): whose events reach the agent's tools by
    that call (the calls route of the chat surface)."""
    data = json.dumps({"run_id": runtime.run_id, "call": call_id, "tool": tool}).encode()
    files = runtime.agent.harness.files
    await files.put(folder(runtime.identity), _name(CALL + call_id), data, source=tool)


async def kept_call(harness: Harness, identity: Identity, call_id: str) -> dict[str, Any] | None:
    """What :func:`keep_call` kept of call ``call_id`` of the run ``identity`` names; ``None``
    when it kept none so named."""
    data = await harness.files.read(folder(identity), _name(CALL + call_id))
    return None if data is None else json.loads(data)


def made_in(runtime: Runtime, name: str) -> Tool | None:
    """The harness tool inside the framework's own tool ``name`` (a hand-built graph's
    ``ToolNode`` binding the run's tools as the harness converted them), where it is one the
    harness made (``convert.langchain.harness_tool``); ``None`` for none, or the framework's
    own."""
    own = runtime.agent.adapter.framework_tool(runtime.agent.target, name)
    return None if own is None else _made(own)


def unmade(agent: Agent, name: str) -> bool:
    """Whether ``name`` is a tool of ``agent``'s framework's own the harness did not make (a
    LangChain tool a hand-built graph's ``ToolNode`` holds itself): the calls route cannot
    make it — the framework runs it, inside its own graph, never the harness."""
    own = agent.adapter.framework_tool(agent.target, name)
    return own is not None and _made(own) is None


def _made(own: Any) -> Tool | None:
    from trellis.harness.tools.convert.langchain import harness_tool  # noqa: PLC0415 - LangChain's

    return harness_tool(own)


def said(name: str, view_id: str, tool: str, args: Mapping[str, Any]) -> str:
    """The action turn's input: what was done, as the conversation keeps it."""
    return SAID.format(name=name, view_id=view_id, tool=tool, args=json.dumps(args, default=str))


async def turn(runtime: Runtime) -> Any:
    """The call the front end asked of this turn (:func:`asked`: ``Frontend.action``), made —
    in place of the framework's step: its call's output, the turn's answer. The call is the
    bridge's, as any: one that needs approval pauses the turn."""
    from trellis.harness.tools import bridge, results  # noqa: PLC0415 - import cycle

    assert runtime.frontend is not None and runtime.frontend.action is not None  # asked()
    action = runtime.frontend.action
    tool = runtime.toolbox.get(action["tool"]) or made_in(runtime, action["tool"])
    if tool is None:  # the agent has it no more
        raise ConfigurationError(f"action {action['name']}: no tool {action['tool']} in this run")
    args = dict(action["args"])
    outcome = await bridge.call(tool, args)
    if outcome.status is not ToolStatus.OK:
        return outcome.output
    # kept as any call's result the model reads (a table, a large one), with its call
    return results.readable(outcome.output, tool.name)
