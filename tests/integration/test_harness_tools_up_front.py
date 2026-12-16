"""Every tool the harness serves a run — its own and the app's — is offered to the model in its
first request, on every adapter: never left to a framework's tool search or deferral. On Claude
Code, whose MCP tools are deferred behind its ``ToolSearch`` unless listed
``anthropic/alwaysLoad``, that is each such tool of the harness's server listed loaded
(``convert.loading``); on the others the harness's tools are among the tools of the first
request. The team's tools (those the agent's builder declared, here ``stock``, and the gateway's
MCP tools) are offered in the first request too, but on Claude Code, which has a tool search of
its own, they are left to it, as a team's own servers' tools are: listed, not loaded (the A/B
E1: the right skill opened before the first data tool 46/60 so, 30/60 all loaded). A part the
run is ``without`` is not served, so not offered.

Kimi Code is not here: its stand-in (``tests.support.fake_acp_agent``) does not list the tools of
the MCP server it is given (which tools Kimi's model is shown is Kimi's own), and the real
``kimi`` is not run by this suite's targeted runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import pytest
from deepagents import create_deep_agent

from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm
from tests.support.planned import PlannedChatModel, PlannedModel
from trellis import Harness, middleware, tool

#: the arms checked: ``ReAct`` alone and on Deep Agents' files, ``create_agent`` with
#: ``middleware()``, a hand-built graph and a Deep Agents graph given the harness's tools as
#: they are built, ``create_deep_agent`` with ``middleware()``, the OpenAI Agents SDK's
#: ``Agent`` and ``SandboxAgent``, and Claude Code (its scripted CLI)
UP_FRONT: Final = (
    "react",
    "react-deep",
    "middleware",
    "graph",
    "deepagents",
    "deepagents-mw",
    "openai_agents",
    pytest.param("openai-sandbox", marks=pytest.mark.host_execution),
    "claude_agent_sdk",
)
#: what the harness serves a conversation's run beside the agent's own ``stock``
SCHEDULES: Final = {"schedule_task", "list_schedules", "update_schedule", "cancel_schedule"}
RUNS: Final = {*SCHEDULES, "list_runs"}
#: the arm with a tool search of its own, which takes the team's tools (``stock``) as it is
SEARCHED: Final = "claude_agent_sdk"


@tool(side_effects="read")
def stock(sku: str) -> str:
    """Units of a SKU in stock now.

    Args:
        sku: The SKU, such as SKU-1.
    """
    return f"{sku}: 3 left"


async def built(h: Harness, adapter: str, tmp: Path, seen: list[Any]) -> Any:
    """The arm answering at once, its first request recorded in ``seen``."""
    if adapter == "deepagents-mw":
        model = PlannedChatModel(plan=[])
        seen.append(model)
        target = create_deep_agent(model=model, middleware=middleware())
    else:
        target, _ = await ARMS[adapter](h, [stock], tmp, [], seen=seen)
    return target


def first_offered(model: Any) -> set[str]:
    """The tools the first request offered the model, as each test model records them — for
    Claude Code's CLI, the tools of the harness's server its listing marks loaded."""
    if isinstance(model, Path):
        return set(json.loads(model.read_text())["always_load"])
    if isinstance(model, PlannedModel):
        return set(model.tools[0])
    if isinstance(model, PlannedChatModel):
        return set(model.requests[0]["tools"])
    return {t["function"]["name"] for t in model.requests[0].get("tools") or ()}


#: the arms a ``without`` part is checked on: each but the hand-built graph, which binds the
#: tools it is built with (``native_tools``) before any run says what it is without
PER_RUN: Final = [a for a in UP_FRONT if a != "graph"]


@pytest.mark.parametrize("adapter", UP_FRONT)
async def test_every_tool_the_harness_serves_is_offered_in_the_first_request(
    harness: Harness, tmp_path: Path, adapter: str
) -> None:
    """A conversation's run is served the agent's ``stock``, the schedule tools and
    ``list_runs``: each is in the first request's tools (Claude: the harness's listed loaded,
    the team's ``stock`` left to its tool search)."""
    offered = await first_of(harness, tmp_path, adapter, frozenset())
    assert offered >= RUNS, offered
    assert ("stock" in offered) is (adapter != SEARCHED), offered


@pytest.mark.parametrize("adapter", PER_RUN)
async def test_a_part_the_run_is_without_is_not_offered(
    harness: Harness, tmp_path: Path, adapter: str
) -> None:
    """``without=["runs"]``: no schedule tool and no ``list_runs`` is offered; ``stock`` is
    (Claude: left to its tool search)."""
    offered = await first_of(harness, tmp_path, adapter, frozenset({"runs"}))
    assert ("stock" in offered) is (adapter != SEARCHED) and not RUNS & offered, offered


async def first_of(h: Harness, tmp_path: Path, adapter: str, without: frozenset[str]) -> set[str]:
    """The tools the first request of a conversation's run on ``adapter`` offered."""
    seen: list[Any] = []
    target = await built(h, adapter, tmp_path, seen)
    wrapped = h.wrap(target, id="up-front", framework_options=options_of(target), without=without)
    done = await arm(wrapped, [stock]).run("how many SKU-1?", user="ada", thread="chat")
    assert done.error is None, done.error
    return first_offered(seen[0])
