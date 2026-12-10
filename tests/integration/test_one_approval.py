"""One approval per call: a tool held by the framework's own gate (LangChain's
``HumanInTheLoopMiddleware``, an OpenAI Agents ``needs_approval`` tool) and by governance is
asked once — governance counts the framework's approval, journaled with the run — and a hook's
denial still wins."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import Any

import pytest
from agents import Agent
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool as lc_tool
from langgraph.checkpoint.memory import InMemorySaver

from tests.support.arm import arm, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.openai_model import ScriptedModel
from trellis import Deny, Harness, Hooks, Settings, middleware, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.langgraph import is_hitl
from trellis.harness.agent import gated_tools
from trellis.harness.events import DECISION

sent: list[dict[str, Any]] = []


@tool(side_effects="irreversible")
def wire(to: str, amount: int) -> str:
    """Wire money."""
    sent.append({"to": to, "amount": amount})
    return f"wired {amount} to {to}"


@tool(side_effects="write")
def note(text: str) -> str:
    """Take a note."""
    sent.append({"note": text})
    return "noted"


@pytest.fixture(autouse=True)
def _reset() -> None:
    sent.clear()


async def gated(
    h: Harness, model: Any, *tools: Any, gate: tuple[str, ...] = ("wire",), saver: Any = None
) -> Any:
    return create_agent(
        model,
        tools=await native_tools(h, *tools, framework="langgraph"),
        middleware=[HumanInTheLoopMiddleware(interrupt_on=dict.fromkeys(gate, True))],
        checkpointer=saver or InMemorySaver(),
    )


async def test_a_call_gated_in_both_places_is_asked_once(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("wire", {"to": "ada", "amount": 5}), "wired"])
    agent = harness.wrap(await gated(harness, model, wire), id="payer")
    paused = await agent.run("pay ada", user="u", thread="t")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS and done.answer == "wired", done
    assert sent == [{"to": "ada", "amount": 5}]  # run once, asked once


async def test_an_edit_in_the_framework_gate_is_the_call_governance_counts(
    harness: Harness,
) -> None:
    model = ScriptedChatModel(turns=[("wire", {"to": "ada", "amount": 5}), "wired"])
    agent = harness.wrap(await gated(harness, model, wire), id="payer")
    paused = await agent.run("pay ada", user="u", thread="t")
    assert paused.interrupt is not None
    done = await agent.resume(
        paused.interrupt.interrupt_id, "edit", answer={"to": "ada", "amount": 3}, reviewer="l"
    )
    assert done.status is RunStatus.SUCCESS and sent == [{"to": "ada", "amount": 3}]


async def test_a_hook_denies_what_the_framework_gate_approved(harness: Harness) -> None:
    class NoBigWires(Hooks):
        async def before_tool(self, call: Any) -> Any:
            return Deny("over the limit") if call.args.get("amount", 0) > 1 else None

    model = ScriptedChatModel(turns=[("wire", {"to": "ada", "amount": 5}), "not wired"])
    agent = harness.wrap(await gated(harness, model, wire), id="payer", hooks=[NoBigWires()])
    paused = await agent.run("pay ada", user="u", thread="t")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.answer == "not wired" and sent == []  # the stricter decision wins


async def test_a_tool_gated_only_by_governance_is_asked_as_before(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("wire", {"to": "ada", "amount": 5}), "wired"])
    agent = harness.wrap(await gated(harness, model, wire, gate=("other",)), id="payer")
    paused = await agent.run("pay ada", user="u", thread="t")
    assert paused.interrupt is not None and paused.interrupt.question.startswith("Approve wire?")
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.answer == "wired" and sent == [{"to": "ada", "amount": 5}]


async def test_a_tool_gated_only_by_the_framework_is_one_approval(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("note", {"text": "a"}), "noted"])
    agent = harness.wrap(await gated(harness, model, note, gate=("note",)), id="noter")
    paused = await agent.run("note a", user="u", thread="t")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.answer == "noted" and sent == [{"note": "a"}]


async def test_a_resume_in_another_process_still_asks_once() -> None:
    model = ScriptedChatModel(turns=[("wire", {"to": "ada", "amount": 5}), "wired"])
    saver = InMemorySaver()  # the graph's own checkpoints, where both processes reach them
    async with Harness(config=Settings()) as first:
        graph = await gated(first, model, wire, saver=saver)
        paused = await first.wrap(graph, id="payer").run("pay ada", user="u", thread="t")
        assert paused.interrupt is not None
        async with Harness(config=Settings(), runs=first.runs) as second:
            graph = await gated(second, model, wire, saver=saver)
            agent = second.wrap(graph, id="payer")
            done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="l")
    assert done.answer == "wired" and sent == [{"to": "ada", "amount": 5}]


async def test_an_sdk_approval_counts_for_governance(harness: Harness) -> None:
    tools = await native_tools(harness, wire, framework="openai_agents")
    wired = next(t for t in tools if t.name == "wire")
    model = ScriptedModel([("wire", {"to": "ada", "amount": 5}), "wired"])
    target = Agent(name="s", model=model, tools=[dataclasses.replace(wired, needs_approval=True)])
    agent = harness.wrap(target, id="sdk")
    paused = await agent.run("pay ada", user="u")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS and done.answer == "wired", done
    assert sent == [{"to": "ada", "amount": 5}]


async def test_the_tools_both_gate_are_said_at_wrap(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    graph = await gated(harness, ScriptedChatModel(turns=[]), wire)
    assert gated_tools(graph) == {"wire"}
    with caplog.at_level(logging.WARNING):
        harness.wrap(graph, id="said")
    assert any("wire is approved in the framework's own gate" in r.message for r in caplog.records)
    assert gated_tools(object()) == set()


# ------------------------------------------- the gate after the harness's middleware
# Deep Agents puts its ``interrupt_on`` gate after the middleware it is given, so the harness's
# ``middleware()`` wraps it: the gate keeps the model's call in its message and substitutes a
# reviewer's edit as the call runs. The harness decides and runs the call as edited.
@lc_tool
def retire(sku: str) -> str:
    """Retire a SKU.

    Args:
        sku: The SKU.
    """
    sent.append({"retired": sku})
    return f"retired {sku}"


retire.metadata = {"side_effects": "irreversible"}


@tool(side_effects="irreversible")
def withdraw(sku: str) -> str:
    """Withdraw a SKU.

    Args:
        sku: The SKU.
    """
    sent.append({"withdrawn": sku})
    return f"withdrawn {sku}"


class NoB(Hooks):
    async def before_tool(self, call: Any) -> Any:
        return Deny("not B") if call.args.get("sku") == "B" else None


def behind_the_gate(model: Any, name: str, *, own: bool, deep: bool = False) -> Any:
    """A graph with ``middleware()`` ahead of a gate on ``name``: a Deep Agent's
    ``interrupt_on``, else ``create_agent`` with the gate after ``middleware()``."""
    tools = [retire] if own else []
    if deep:
        return create_deep_agent(
            model=model, tools=tools, interrupt_on={name: True}, middleware=middleware()
        )
    gate = HumanInTheLoopMiddleware(interrupt_on={name: True})
    return create_agent(model, tools=tools, middleware=[*middleware(), gate])


@pytest.mark.parametrize("deep", [False, True], ids=["create_agent", "deep_agent"])
@pytest.mark.parametrize("own", [True, False], ids=["graph_tool", "harness_tool"])
async def test_an_edit_in_a_gate_inside_the_middleware_is_asked_once_and_runs_as_edited(
    harness: Harness, own: bool, deep: bool
) -> None:
    name = "retire" if own else "withdraw"
    model = ScriptedChatModel(turns=[(name, {"sku": "A"}), "done"])
    agent = harness.wrap(behind_the_gate(model, name, own=own, deep=deep), id="retirer")
    if not own:
        arm(agent, [withdraw])
    paused = await agent.run("retire A", user="u", thread="t")
    assert paused.interrupt is not None and is_hitl(paused.interrupt.payload)
    seen: list[Any] = []

    async def watch() -> None:
        async for event in agent.events(paused.run_id):
            seen.append(event)

    watcher = asyncio.create_task(watch())
    await asyncio.sleep(0)  # following the run before it goes on
    done = await agent.resume(
        paused.interrupt.interrupt_id, "edit", answer={"sku": "B"}, reviewer="lead"
    )
    await asyncio.wait_for(watcher, 5)
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert sent == [{("retired" if own else "withdrawn"): "B"}]  # asked once, run as edited
    said = [e.data for e in seen if e.data.get("name") == DECISION]
    assert said[0]["decision"] == "EDIT" and said[0]["reviewer"] == "lead"
    assert {"name": DECISION, "tool": name, "decision": "APPROVE", "framework": True} in said


@pytest.mark.parametrize("own", [True, False], ids=["graph_tool", "harness_tool"])
async def test_a_hook_denies_the_edited_call_of_a_gate_inside_the_middleware(
    harness: Harness, own: bool
) -> None:
    name = "retire" if own else "withdraw"
    model = ScriptedChatModel(turns=[(name, {"sku": "A"}), "not retired"])
    graph = behind_the_gate(model, name, own=own)
    agent = harness.wrap(graph, id="retirer", hooks=[NoB()])
    if not own:
        arm(agent, [withdraw])
    paused = await agent.run("retire A", user="u", thread="t")
    assert paused.interrupt is not None
    done = await agent.resume(
        paused.interrupt.interrupt_id, "edit", answer={"sku": "B"}, reviewer="lead"
    )
    assert done.status is RunStatus.SUCCESS and done.answer == "not retired", done
    assert sent == []  # the edited call is the one the hook sees: its denial wins


async def test_without_a_gate_the_middlewares_governance_asks_as_before(
    harness: Harness,
) -> None:
    model = ScriptedChatModel(turns=[("withdraw", {"sku": "A"}), "done"])
    agent = arm(harness.wrap(create_agent(model, middleware=middleware()), id="w"), [withdraw])
    paused = await agent.run("withdraw A", user="u", thread="t")
    assert paused.interrupt is not None and not is_hitl(paused.interrupt.payload)
    assert paused.interrupt.question.startswith("Approve withdraw?")
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS and sent == [{"withdrawn": "A"}]
