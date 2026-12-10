"""A framework's own approval gate asks once about a call whatever its place among the
middleware: LangChain's ``HumanInTheLoopMiddleware(interrupt_mode="per_call")`` asks as the
call starts, inside the tool-call wrappers, so the harness decides a call where it runs — after
every wrapper of the graph (``govern_tool_nodes``) — and a gate after ``middleware()`` (or in
``ReAct(middleware=)``, which stands after the harness's part) is asked as one before it is,
for the harness's tools and the graph's own alike; its answer is the one governance counts."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.tools import tool as lc_tool

from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from trellis import Deny, Harness, Hooks, ReAct, middleware, tool
from trellis.contracts import RunStatus
from trellis.harness.events import DECISION
from trellis.harness.middleware import RunCheckpointer
from trellis.harness.sandbox import default_files

done_calls: list[tuple[str, str]] = []


@lc_tool
def retire(sku: str) -> str:
    """Retire a SKU.

    Args:
        sku: The SKU.
    """
    done_calls.append(("retire", sku))
    return f"retired {sku}"


@tool(side_effects="read")
def look(sku: str) -> str:
    """Look a SKU up.

    Args:
        sku: The SKU.
    """
    done_calls.append(("look", sku))
    return f"{sku}: 7 left"


@tool(side_effects="irreversible")
def withdraw(sku: str) -> str:
    """Withdraw a SKU.

    Args:
        sku: The SKU.
    """
    done_calls.append(("withdraw", sku))
    return f"withdrawn {sku}"


@pytest.fixture(autouse=True)
def _reset() -> None:
    done_calls.clear()
    retire.metadata = None


def built(builder: str, model: Any, gate: Any, place: str, own: bool) -> Any:
    """A graph with ``gate`` before or after the harness's middleware."""
    tools = [retire] if own else []
    if builder.startswith("react"):  # its middleware= stands after the harness's
        deep = {"backend": default_files()} if builder == "react-deep" else {}
        return ReAct("s", model, middleware=[gate], **deep)
    stack = [gate, *middleware()] if place == "before" else [*middleware(), gate]
    if builder == "deep_agent":
        return create_deep_agent(
            model=model, tools=tools, middleware=stack, checkpointer=RunCheckpointer()
        )
    return create_agent(model, tools=tools, middleware=stack, checkpointer=RunCheckpointer())


CELLS = [
    *[
        (b, p, o)
        for b in ("create_agent", "deep_agent")
        for p in ("before", "after")
        for o in ("harness_tool", "graph_tool")
    ],
    ("react", "after", "harness_tool"),
    ("react-deep", "after", "harness_tool"),
]


async def asked(
    harness: Harness, builder: str, place: str, kind: str, risk: str, *, hooks: Any = ()
) -> tuple[Any, Any, str]:
    own = kind == "graph_tool"
    name = "retire" if own else ("look" if risk == "read" else "withdraw")
    if own:
        retire.metadata = {"side_effects": risk}
    gate = HumanInTheLoopMiddleware(interrupt_on={name: True}, interrupt_mode="per_call")
    model = ScriptedChatModel(turns=[(name, {"sku": "A"}), "done"])
    agent = harness.wrap(built(builder, model, gate, place, own), id="x", hooks=list(hooks))
    if not own:
        arm(agent, [look, withdraw])
    return agent, await agent.run("retire A", user="u", thread="t"), name


@pytest.mark.parametrize("risk", ["read", "irreversible"])
@pytest.mark.parametrize(("builder", "place", "kind"), CELLS)
async def test_a_per_call_gate_is_asked_once_wherever_it_stands(
    harness: Harness, builder: str, place: str, kind: str, risk: str
) -> None:
    agent, paused, name = await asked(harness, builder, place, kind, risk)
    assert paused.interrupt is not None, paused  # the gate is asked, before the call runs
    assert paused.interrupt.payload is not None
    assert paused.interrupt.payload.get("type") == "tool_approval", paused.interrupt.question
    assert done_calls == []
    seen: list[Any] = []

    async def watch() -> None:
        async for event in agent.events(paused.run_id):
            seen.append(event.data)

    watcher = asyncio.create_task(watch())
    await asyncio.sleep(0)  # following the run before it goes on
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    await asyncio.wait_for(watcher, 5)
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done  # asked once
    assert done.answer == "done"
    assert done_calls == [(name, "A")]
    if risk == "irreversible":  # governance would ask: it counts the gate's approval
        assert {"name": DECISION, "tool": name, "decision": "APPROVE", "framework": True} in seen


@pytest.mark.parametrize(("builder", "place", "kind"), CELLS)
async def test_a_per_call_gates_rejection_runs_nothing(
    harness: Harness, builder: str, place: str, kind: str
) -> None:
    agent, paused, _ = await asked(harness, builder, place, kind, "irreversible")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "reject", answer="no", reviewer="l")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert done_calls == []


class NoC(Hooks):
    async def before_tool(self, call: Any) -> Any:
        return Deny("not C") if call.args.get("sku") == "C" else None


@pytest.mark.parametrize("sku", ["B", "C"], ids=["runs_as_edited", "a_hook_denies_the_edit"])
@pytest.mark.parametrize(("builder", "place", "kind"), CELLS)
async def test_a_per_call_gates_edit_is_the_call_the_hooks_and_governance_decide(
    harness: Harness, builder: str, place: str, kind: str, sku: str
) -> None:
    agent, paused, name = await asked(harness, builder, place, kind, "irreversible", hooks=[NoC()])
    assert paused.interrupt is not None
    done = await agent.resume(
        paused.interrupt.interrupt_id, "edit", answer={"sku": sku}, reviewer="lead"
    )
    # one question: the edit is governance's approval of the edited call, the one hooks see
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert done_calls == ([] if sku == "C" else [(name, "B")])


class Seen(AgentMiddleware):
    """A team's own tool-call wrapper: the calls it saw."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        self.calls.append(str(request.tool_call["name"]))
        return await handler(request)


@pytest.mark.parametrize("builder", ["create_agent", "deep_agent", "react", "react-deep"])
async def test_a_teams_wrapper_after_the_harness_sees_the_harness_tools_calls(
    harness: Harness, builder: str
) -> None:
    """A team's tool-call middleware inside the harness's (``[*middleware(), theirs]``, or any
    in ``ReAct(middleware=)``) sees every call the model makes, the harness's tools' too: the
    harness decides a call where it runs, after the team's wrappers."""
    seen = Seen()
    model = ScriptedChatModel(turns=[("look", {"sku": "A"}), "done"])
    agent = harness.wrap(built(builder, model, seen, "after", own=False), id="x")
    arm(agent, [look])
    done = await agent.run("look A up", user="u", thread="t")
    assert done.status is RunStatus.SUCCESS and done.answer == "done", done
    assert seen.calls == ["look"] and done_calls == [("look", "A")]  # seen once, run once
