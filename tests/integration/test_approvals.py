"""W5 approvals on every adapter, ``ReAct`` and Way 2: an approval rule in code — a
``before_tool`` hook asking by the call's arguments (whose it is, on its own screen), journaled,
beside the tool's ``side_effects`` and the catalog's ``approve_when``; a reviewer's comment, kept
with the decision; an approval for the conversation, never an irreversible tool's; a result
from outside the run, which an ``ask`` in the tool waits for and the model reads as the tool's
output."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from tests.support.planned import Call
from trellis import Ask, Harness, Hooks, Runtime, current, tool
from trellis.contracts import (
    ConfigurationError,
    InterruptReason,
    RunEventType,
    RunStatus,
    ToolCall,
    ToolError,
)
from trellis.harness.adapters.acp import DENIED_WHY
from trellis.harness.bridges.resumed import RESUMED_DENIED
from trellis.harness.events import DECISION
from trellis.harness.governance import Decision, Governance, Rejected, governed
from trellis.harness.governance.decision import CHOICES, DENY, ONCE, SAID
from trellis.testing import Decide, Reviewer

#: what plain chat reads after an approval's question: allow once, for this conversation, deny
THREE = SAID[CHOICES]
refunded: list[int] = []
#: what was paid, in order (the approval rules in code below)
paid: list[int] = []


@tool(side_effects="irreversible")
def wire(amount: int) -> str:
    """Wire an amount."""
    refunded.append(amount)
    return f"wired {amount}"


@pytest.fixture(autouse=True)
def _reset() -> None:
    refunded.clear()
    paid.clear()


def decisions(events: list[Any]) -> list[dict[str, Any]]:
    return [
        e.data for e in events if e.type is RunEventType.CUSTOM and e.data.get("name") == DECISION
    ]


# --------------------------------------------------------------------------- rules in code: hooks


class Threshold(Hooks):
    """An approval rule in code, by arguments: over 100 goes to finance on its own screen
    (``Ask(assignee=, component=, props=)``); anything else is governance's."""

    def __init__(self) -> None:
        self.ruled: list[int] = []

    async def before_tool(self, call: ToolCall) -> Ask | None:
        amount = call.args["amount"]
        self.ruled.append(amount)
        if amount > 100:
            return Ask(
                f"Pay {amount}?",
                assignee="role:finance",
                component="pay-review",
                props={"amount": amount},
            )
        return None


@tool(side_effects="write")
def pay(amount: int) -> str:
    """Pay an amount."""
    paid.append(amount)
    return f"paid {amount}"


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_hook_and_the_catalog_rule_by_arguments_on_every_adapter(
    memory_harness: Harness, memory_service: FakeMemoryService, framework: str, tmp_path: Path
) -> None:
    """A small amount runs unasked (the tool is ``write``), a middle one is asked by the
    catalog's ``approve_when``, a large one by the hook on finance's screen; the hook's verdict
    is journaled: a re-run reads it."""
    memory_service.catalog = {"pay": {"side_effects": "write", "approve_when": "amount > 20"}}
    rule = Threshold()
    plan: list[Call] = [("pay", {"amount": a}) for a in (5, 50, 500)]
    target, tools = await ARMS[framework](memory_harness, [pay], tmp_path, plan)
    options = options_of(target)
    wrapped = memory_harness.wrap(
        target, id=f"payer-{framework}", hooks=[rule], framework_options=options
    )
    agent = arm(wrapped, tools)
    first = await agent.run("pay three", user="ada")
    assert first.interrupt is not None, first
    assert first.interrupt.question == f"Approve pay? amount > 20. {THREE}"  # the catalog's rule
    assert first.interrupt.assignee is None and first.interrupt.component is None
    assert paid == [5]  # small: nobody asked
    second = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer="lee")
    asked = second.interrupt
    assert asked is not None and asked.reason is InterruptReason.APPROVAL, second
    assert asked.question == f"Approve pay? Pay 500? {THREE}"
    assert asked.tool_call is not None and asked.tool_call.args == {"amount": 500}
    assert (asked.assignee, asked.component, asked.props) == (
        "role:finance",
        "pay-review",
        {"amount": 500},
    )
    done = await agent.resume(asked.interrupt_id, "approve", reviewer="cfo")
    assert done.status is RunStatus.SUCCESS and done.answer == "Done. paid 500", done
    assert paid == [5, 50, 500]
    assert sorted(rule.ruled) == [5, 50, 500]  # each call ruled once: a re-run reads the journal


class Escalating(Hooks):
    """Every payment is asked about; over 500 of finance."""

    async def before_tool(self, call: ToolCall) -> Ask:
        amount = call.args["amount"]
        return Ask(f"Pay {amount}?", assignee="role:finance" if amount > 500 else None)


@pytest.mark.parametrize("framework", list(BUILDERS))
async def test_a_hooks_ask_is_asked_whatever_was_remembered_on_every_adapter(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """A hook's ``Ask`` is your rule in code: an approval remembered beyond its call
    (``remember="run"``) never skips it, as a PreToolUse "ask" in Claude Code."""
    plan: list[Call] = [("pay", {"amount": a}) for a in (50, 60, 900)]
    target, tools = await BUILDERS[framework](harness, [pay], tmp_path, plan)
    agent = arm(harness.wrap(target, id=f"remembering-{framework}", hooks=[Escalating()]), tools)
    first = await agent.run("pay three", user="ada")
    assert first.interrupt is not None and first.interrupt.assignee is None, first
    again = await agent.resume(
        first.interrupt.interrupt_id, "approve", reviewer="lee", remember="run"
    )
    asked = again.interrupt  # 60: the hook asks again, remembered or not
    assert asked is not None and asked.question == f"Approve pay? Pay 60? {THREE}", again
    assert paid == [50]
    finance = await agent.resume(asked.interrupt_id, "approve", reviewer="lee", remember="run")
    asked = finance.interrupt  # 900 is finance's
    assert asked is not None and asked.assignee == "role:finance", finance
    done = await agent.resume(asked.interrupt_id, "approve", reviewer="cfo")
    assert done.status is RunStatus.SUCCESS and done.answer == "Done. paid 900", done
    assert paid == [50, 60, 900]


async def test_governed_asks_by_arguments_with_a_hook() -> None:
    """Way 2: ``governed(..., hooks=)`` — a small amount is governance's (a write: asked), a
    large one is asked on finance's screen (``on_ask`` gets the ``Ask``'s assignee, component and props), and
    an ``irreversible`` tool the hook leaves alone is governance's to ask about."""
    asked: list[Decision] = []

    async def on_ask(decision: Decision) -> bool:
        asked.append(decision)
        return decision.props is None

    def settle(amount: int) -> str:
        return f"settled {amount}"

    gov = Governance()
    small = governed(settle, gov, side_effects="write", on_ask=on_ask, hooks=[Threshold()])
    assert await small(amount=5) == "settled 5"  # governance asked: a write
    with pytest.raises(Rejected):
        await small(amount=500)  # the hook asked, on finance's screen
    risky = governed(settle, gov, side_effects="irreversible", on_ask=on_ask, hooks=[Threshold()])
    assert await risky(amount=50) == "settled 50"  # governance asked
    assert [(d.question, d.assignee, d.component, d.props) for d in asked] == [
        ("Approve settle? settle is write.", None, None, None),
        ("Approve settle? Pay 500?", "role:finance", "pay-review", {"amount": 500}),
        ("Approve settle? settle is irreversible.", None, None, None),
    ]


# --------------------------------------------------------------------------- remember, comment


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_an_irreversible_tool_asks_at_every_call_even_when_remembered(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    plan: list[Call] = [("wire", {"amount": 50}), ("wire", {"amount": 60})]
    target, tools = await ARMS[framework](harness, [wire], tmp_path, plan)
    options = options_of(target)
    agent = arm(harness.wrap(target, id=f"wires-{framework}", framework_options=options), tools)
    first = await agent.run("wire twice", user="ada")
    assert first.interrupt is not None, first
    assert first.interrupt.question == "Approve wire? wire is irreversible. Allow once, or deny."
    assert list(first.interrupt.options) == [ONCE, DENY]  # never for this conversation
    second = await agent.resume(
        first.interrupt.interrupt_id, "approve", reviewer="lee", remember="run", comment="fine"
    )
    assert second.interrupt is not None and refunded == [50], second  # asked again
    resumed = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="lee")
    assert resumed.status is RunStatus.SUCCESS and resumed.answer == "Done. wired 60", resumed
    assert refunded == [50, 60]
    record = await harness.runs.get(first.run_id)
    assert record is not None and record.last_resolution is not None
    assert record.last_resolution.remember == "once"
    other = await agent.run("wire twice", user="ada")  # never across runs
    assert other.status is RunStatus.PAUSED


async def test_a_remembered_approval_and_a_comment_are_events_of_the_next_attempt(
    harness: Harness,
) -> None:
    async def fn(input: str, agent: Runtime) -> Any:
        return [await agent.tools.call("pay", amount=a) for a in (1, 2)]

    agent = arm(harness.wrap(fn, id="wiring"), [pay])
    paused = await agent.run("go", user="ada")
    assert paused.interrupt is not None
    seen: list[Any] = []

    async def watch() -> None:
        async for event in agent.events(paused.run_id):
            seen.append(event)

    watcher = asyncio.create_task(watch())
    await asyncio.sleep(0)  # following the run before it goes on
    await agent.resume(
        paused.interrupt.interrupt_id,
        "approve",
        reviewer="lee",
        remember="run",
        comment="ok for today",
    )
    await asyncio.wait_for(watcher, 5)
    said = decisions(seen)
    assert said[0] == {
        "name": DECISION,
        "interrupt_id": paused.interrupt.interrupt_id,
        "decision": "APPROVE",
        "reviewer": "lee",
        "comment": "ok for today",
        "remember": "run",
    }
    assert said[1] == {"name": DECISION, "tool": "pay", "decision": "APPROVE", "remembered": True}
    assert seen[-1].data["result"] == ["paid 1", "paid 2"]


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_rejection_with_a_comment_tells_the_model_why(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """A person rejects a call saying why: the model reads that it was not run, and why."""
    target, tools = await ARMS[framework](harness, [wire], tmp_path, [("wire", {"amount": 900})])
    options = options_of(target)
    agent = arm(harness.wrap(target, id=f"rejected-{framework}", framework_options=options), tools)
    paused = await agent.run("go", user="ada")
    assert paused.interrupt is not None, paused
    done = await agent.resume(
        paused.interrupt.interrupt_id, "reject", reviewer="cfo", comment="over budget"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    told = "wire was not run: the approver rejected it (over budget)"
    if framework == "kimi":  # its process ended with the pause: the resumed session is told
        denied = RESUMED_DENIED.format(tool="mcp__trellis__wire")
        told = f"{denied} {DENIED_WHY.format(why='over budget')}"
    assert done.answer == f"Done. {told}"


async def test_only_an_approval_of_a_tool_call_is_remembered(harness: Harness) -> None:
    async def fn(input: str, agent: Runtime) -> Any:
        return await agent.ask("Which?")

    agent = harness.wrap(fn, id="asks")
    paused = await agent.run("go", user="ada")
    assert paused.interrupt is not None
    with pytest.raises(ConfigurationError, match="only an approval is remembered"):
        await agent.resume(paused.interrupt.interrupt_id, "answer", reviewer="a", remember="run")
    for beyond in ("run", "always"):
        with pytest.raises(ConfigurationError, match="of a tool call is remembered beyond"):
            await agent.resume(
                paused.interrupt.interrupt_id, "approve", reviewer="a", remember=beyond
            )
    by_run = await agent.resume(paused.run_id, "answer", answer="that", reviewer="a")
    assert by_run.answer == "that"  # the run's id answers what it waits on


# --------------------------------------------------------------------------- a scripted reviewer


async def test_reviewer_answers_approvals_and_questions_by_script(harness: Harness) -> None:
    async def fn(input: str, agent: Runtime) -> Any:
        wired = await agent.tools.call("wire", amount=50)
        plan = await agent.ask("Which plan?", options=["a", "b"])
        return f"{wired}, {plan}"

    agent = arm(harness.wrap(fn, id="scripted"), [wire])
    reviewer = Reviewer({"wire": Decide("approve", comment="ok"), "Which plan?": "b"})
    done = await reviewer.run(agent, "go", user="ada")
    assert done.answer == "wired 50, b"
    assert reviewer.answered == [("wire", "APPROVE", None), ("Which plan?", "ANSWER", "b")]


# --------------------------------------------------------------------------- results from outside


@tool(side_effects="write")
async def sign(contract: str) -> str:
    """Have a contract signed: a person signs it in the e-signature system."""
    runtime = current()
    assert runtime is not None
    return await runtime.ask(
        f"Signed {contract}?",
        expects=TypeAdapter(str).json_schema(),  # what this tool returns
        component="e-signature",
        props={"contract": contract},
    )


@pytest.mark.parametrize("framework", list(BUILDERS))
async def test_a_result_from_outside_is_an_ask_in_the_tool_on_every_adapter(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """The run pauses inside the tool; the answer, checked against the tool's return type, is
    what the tool returns and the model reads."""
    plan: list[Call] = [("sign", {"contract": "c-1"})]
    target, tools = await BUILDERS[framework](harness, [sign], tmp_path, plan)
    agent = arm(harness.wrap(target, id=f"signing-{framework}"), tools)
    approval = await agent.run("get c-1 signed", user="ada")
    assert approval.interrupt is not None, approval  # a write: approved first
    assert approval.interrupt.reason is InterruptReason.APPROVAL
    paused = await agent.resume(approval.run_id, "approve", reviewer="ada")
    asked = paused.interrupt
    assert asked is not None and asked.reason is InterruptReason.QUESTION, paused
    assert asked.expects == {"type": "string"}
    assert (asked.component, asked.props) == ("e-signature", {"contract": "c-1"})
    with pytest.raises(ConfigurationError, match="does not fit"):
        await agent.resume(paused.run_id, "answer", answer=7, reviewer="esign")
    done = await agent.resume(paused.run_id, "answer", answer="signed by ada", reviewer="esign")
    assert done.status is RunStatus.SUCCESS and done.answer == "Done. signed by ada", done


async def test_a_refused_result_from_outside_is_an_error_the_model_reads(harness: Harness) -> None:
    @tool(side_effects="read")
    async def scan(page: int) -> Any:
        """Scan a page."""
        runtime = current()
        assert runtime is not None
        result = await runtime.ask(f"The scan of page {page}?")  # any value
        if result is False:  # rejected
            raise ToolError(f"the scan of page {page} was refused", source="tools")
        return result

    async def fn(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("scan", page=1)

    agent = arm(harness.wrap(fn, id="scanning"), [scan])
    paused = await agent.run("scan", user="ada")
    assert paused.interrupt is not None and paused.interrupt.expects is None
    done = await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="ops")
    assert done.answer == "scan failed: the scan of page 1 was refused"
    again = await agent.run("scan", user="ada")
    assert again.interrupt is not None
    scanned = await Reviewer({"The scan of page 1?": {"pages": 1}}).settle(agent, again)
    assert scanned.answer == {"pages": 1}


async def test_a_tool_resumed_by_running_again_runs_the_code_before_its_ask_again(
    harness: Harness,
) -> None:
    """With no checkpoint to continue in place (a function; any target resumed by a re-run),
    the tool asked in runs again from its start: the journal answers its ``ask``, so the
    person is not asked twice, but what the tool did before the ``ask`` is done again — as
    LangGraph's own ``interrupt()`` runs its node again. The safe tool asks first and acts on
    the answer, or makes what comes before the ``ask`` idempotent (keyed by what it does)."""
    sent: list[str] = []  # before its ask: done on the attempt that paused and on the resume
    outbox: dict[str, str] = {}  # before its ask, keyed by the contract: done twice, kept once
    filed: list[str] = []  # after its ask: done once

    @tool(side_effects="write")
    async def send_then_ask(contract: str) -> str:
        """Send a contract out, then wait for its signature."""
        sent.append(contract)
        outbox[contract] = "sent for signature"
        return await asked(f"Signed {contract}?")

    @tool(side_effects="write")
    async def ask_then_file(contract: str) -> str:
        """Wait for a contract's signature, then file it."""
        answer = await asked(f"Signed {contract}?")
        filed.append(answer)
        return answer

    async def asked(question: str) -> str:
        runtime = current()
        assert runtime is not None
        return await runtime.ask(question, expects={"type": "string"})

    async def fn(input: str, agent: Runtime) -> Any:
        return await agent.tools.call(input, contract="c-1")

    agent = arm(harness.wrap(fn, id="asks-again"), [send_then_ask, ask_then_file])

    async def signed(name: str) -> Any:
        """``name``'s call approved, paused on its question, then answered: its answer."""
        approval = await agent.run(name, user="ada")
        paused = await agent.resume(approval.run_id, "approve", reviewer="ada")
        assert paused.interrupt is not None and paused.interrupt.question == "Signed c-1?"
        assert (len(sent), len(filed)) == ((1, 0) if name == "send_then_ask" else (0, 0))
        done = await agent.resume(paused.run_id, "answer", answer="signed", reviewer="esign")
        assert done.status is RunStatus.SUCCESS, done
        return done.answer

    assert await signed("send_then_ask") == "signed"
    assert sent == ["c-1", "c-1"]  # what came before the ask: done twice
    assert outbox == {"c-1": "sent for signature"}  # keyed: kept once
    sent.clear()
    assert await signed("ask_then_file") == "signed"
    assert filed == ["signed"] and not sent  # what comes after the ask: done once


# --------------------------------------------------------------------------- learned rules


@tool(side_effects="write")
def order(amount: int) -> str:
    """Order an amount."""
    paid.append(amount)
    return f"ordered {amount}"


async def test_a_learned_approval_rule_is_accepted_for_its_agent_and_stops_the_pause(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """People approved the buyer's orders often enough that the memory service suggests no
    longer asking: the next refresh of governance accepts it for the buyer — it reads and
    accepts the buyer's suggestions in the buyer's scope, the only place the service lists them
    — and the buyer's next order runs without a pause. Accepted, the rule is the tool's
    ``approve_when`` in the tenant's catalog (the service writes it there), so it governs every
    agent's calls of the tool; each agent's own suggestions are read for that agent."""
    from trellis.harness.governance import catalog as catalog_module

    now = [1000.0]
    monkeypatch.setattr(catalog_module, "_now", lambda: now[0])
    memory_service.catalog = {"order": {"side_effects": "write", "approve_when": "true"}}

    async def buy(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("order", amount=5)

    buyer = arm(memory_harness.wrap(buy, id="buyer"), [order])
    clerk = arm(memory_harness.wrap(buy, id="clerk"), [order])
    first = await buyer.run("order five", user="u1")
    assert first.status is RunStatus.PAUSED  # approve_when "true": every order asks
    memory_service.suggestions.append(
        {
            "id": "sug_buyer_order",
            "agent_id": "buyer",
            "tool": "order",
            "arg_shape": '{"amount":"int"}',
            "suggestion": "auto_approve",
            "approvals": 5,
            "rejections": 0,
            "edits": 0,
            "support": 5,
            "approve_rate": 1.0,
            "accepted": False,
            "rule": "false",
        }
    )
    now[0] += catalog_module.GOVERNANCE_TTL_SECONDS + 1
    again = await buyer.run("order five", user="u1")
    assert again.status is RunStatus.SUCCESS and again.answer == "ordered 5"  # no pause
    accepted = [c for c in memory_service.calls if c.name == "accept"]
    assert [c.scope.get("agent_id") for c in accepted] == ["buyer"]
    assert memory_service.suggestions[0]["accepted"]
    listed = {c.scope.get("agent_id") for c in memory_service.calls if c.name == "suggestions"}
    assert listed == {"buyer"}  # never tenant-wide: the service would list nothing there
    # the catalog's rule is the tool's now, for every agent: the clerk's order runs too, but
    # the clerk's own suggestions are read for the clerk
    later = await clerk.run("order five", user="u2")
    assert later.status is RunStatus.SUCCESS
    listed = {c.scope.get("agent_id") for c in memory_service.calls if c.name == "suggestions"}
    assert listed == {"buyer", "clerk"}
