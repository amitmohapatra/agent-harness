"""OpenAI Agents SDK: the real ``Runner`` with a scripted ``Model``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from agents import Agent, Runner, SQLiteSession, Usage, function_tool

from tests.support.arm import Watching, arm, declaring, native_tools, with_governance
from tests.support.catalog import FakeCatalog
from tests.support.memory import MEMORY_TOOLS, FakeMemoryService, pushed
from tests.support.openai_model import ScriptedModel
from tests.support.planned import Call, PlannedModel
from trellis import Ask, Budget, Deny, Harness, Hooks, Rewrite, Settings, current, tool
from trellis.contracts import InterruptReason, RunEventType, RunOutcome, RunStatus, ToolCall
from trellis.harness import budget, chats, snapshots
from trellis.harness.bridges.resumed import RESUMED_ASKED
from trellis.harness.events import WARNING
from trellis.harness.governance import ApprovalRuleError, Governance
from trellis.harness.governance.catalog import Rule
from trellis.harness.history import ASKED_WITH
from trellis.harness.journal import content_key
from trellis.harness.tools.bridge import MAX_REPEATS, SAME_CALL

done: list[str] = []


@tool(side_effects="irreversible")
def ship(order: str) -> str:
    """Ship an order."""
    done.append(order)
    return f"shipped {order}"


@tool(side_effects="read")
async def confirm(order: str) -> Any:
    """Ask the customer to confirm an order."""
    runtime = current()
    assert runtime is not None
    return await runtime.ask(f"Ship {order}?", options=["yes", "no"])


@pytest.fixture(autouse=True)
def _reset() -> None:
    done.clear()
    counted.clear()


@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_the_agent_gets_the_harness_tools_next_to_its_own(harness: Harness) -> None:
    @function_tool
    def eta(order: str) -> str:
        return "tomorrow"

    model = ScriptedModel(
        [("eta", {"order": "o1"}), ("ship", {"order": "o1"}), "shipped, arriving tomorrow"]
    )
    target = Agent(name="shipper", instructions="You ship orders.", model=model, tools=[eta])
    wrapped = declaring(harness, eta="read").wrap(target, id="shipper")
    agent = arm(wrapped, [tool(ship.fn, side_effects="write")])
    result = await agent.run("ship o1", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "shipped, arriving tomorrow"
    assert done == ["o1"]
    assert [t.name for t in target.tools] == ["eta"]  # the team's agent is untouched


async def test_a_governance_approval_continues_the_sdks_run_state(harness: Harness) -> None:
    """Governance asks about an irreversible call before the SDK runs it (the SDK's own
    ``needs_approval`` gate, the question governance's): the resume continues the SDK's
    ``RunState`` where it paused — the call runs, the model is not asked again."""
    model = ScriptedModel([("ship", {"order": "o1"}), "shipped"])
    agent = arm(harness.wrap(Agent(name="shipper", model=model), id="shipper"), [ship])
    paused = await agent.run("ship o1", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.reason is InterruptReason.APPROVAL and done == []
    assert paused.interrupt.question.startswith("Approve ship?")  # governance's question
    assert paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.args == {"order": "o1"}
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "shipped"
    assert done == ["o1"]
    assert len(model.inputs) == 2  # continued from the SDK's state: no model call again


counted: list[str] = []


@tool(side_effects="read")
def count(bin: str) -> str:
    """Count the items in a bin."""
    counted.append(bin)
    return f"{bin} holds 4"


def counting(steps: int, *approvals_at: int) -> list[Call]:
    """``steps`` tool calls: bins counted one by one, the calls at ``approvals_at`` (places in
    the plan, from 0) shipments governance asks about — ``o1``, ``o2``... in order."""
    plan: list[Call] = [("count", {"bin": f"b{n}"}) for n in range(steps - len(approvals_at))]
    for n, at in enumerate(sorted(approvals_at), 1):
        plan.insert(at, ("ship", {"order": f"o{n}"}))
    return plan


async def test_a_governance_approval_with_tool_hooks_continues_the_sdks_run_state(
    harness: Harness,
) -> None:
    """A run with tool hooks that let its calls through pauses at the SDK's own gate too: the
    approval continues the SDK's ``RunState``, so the model is asked once per step — not again
    for every step before the pause — and the hooks see each call once."""
    plan = counting(6, 3)
    model = PlannedModel(plan)
    hooks = Watching()
    wrapped = harness.wrap(Agent(name="counter", model=model), id="counter", hooks=[hooks])
    agent = arm(wrapped, [count, ship])
    paused = await agent.run("count the bins, ship o1 on the way", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.tool == "ship"
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "Done. b4 holds 4"
    assert done == ["o1"] and counted == [f"b{n}" for n in range(5)]
    assert hooks.seen == [name for name, _ in plan]
    assert len(model.inputs) == len(plan) + 1


async def test_several_governance_approvals_with_tool_hooks_each_continue_the_sdks_run_state(
    harness: Harness,
) -> None:
    """Three approvals in one run of eight steps: each resume continues the SDK's
    ``RunState`` where that pause left it, so the model is asked once per step in all, and each
    approved call runs once."""
    plan = counting(8, 1, 4, 6)
    model = PlannedModel(plan)
    hooks = Watching()
    wrapped = harness.wrap(Agent(name="counter", model=model), id="counter", hooks=[hooks])
    agent = arm(wrapped, [count, ship])
    result = await agent.run("count the bins, ship o1 to o3 on the way", user="u1")
    asked: list[Any] = []
    while result.status is RunStatus.PAUSED and result.interrupt is not None:
        assert result.interrupt.tool_call is not None
        asked.append(result.interrupt.tool_call.args)
        result = await agent.resume(result.interrupt.interrupt_id, "approve", reviewer="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "Done. b4 holds 4"
    assert asked == [{"order": "o1"}, {"order": "o2"}, {"order": "o3"}]
    assert done == ["o1", "o2", "o3"] and counted == [f"b{n}" for n in range(5)]
    assert hooks.seen == [name for name, _ in plan]
    assert len(model.inputs) == len(plan) + 1


async def test_a_rejected_governance_approval_with_tool_hooks_continues_the_sdks_run_state(
    harness: Harness,
) -> None:
    plan = counting(4, 1)
    model = PlannedModel(plan)
    hooks = Watching()
    wrapped = harness.wrap(Agent(name="counter", model=model), id="counter", hooks=[hooks])
    agent = arm(wrapped, [count, ship])
    paused = await agent.run("count the bins, ship o1 on the way", user="u1")
    assert paused.interrupt is not None, paused.error
    finished = await agent.resume(
        paused.interrupt.interrupt_id, "reject", answer="not today", reviewer="u1"
    )
    assert finished.status is RunStatus.SUCCESS and finished.answer == "Done. b2 holds 4"
    assert done == [] and counted == ["b0", "b1", "b2"]
    assert "not today" in outputs(model)[1]  # the shipment's result: the reviewer's reason
    assert hooks.seen == [name for name, _ in plan]
    assert len(model.inputs) == len(plan) + 1


class Deciding(Hooks):
    """A tool hook with its own word on a shipment: ``verdict`` for every ``ship`` call."""

    def __init__(self, verdict: Deny | Ask | Rewrite) -> None:
        self.verdict = verdict
        self.asked = 0

    async def before_tool(self, call: ToolCall) -> Deny | Ask | Rewrite | None:
        if call.tool != "ship":
            return None
        self.asked += 1
        return self.verdict


async def test_a_tool_hook_that_denies_a_held_call_is_heard_before_governance_asks(
    harness: Harness,
) -> None:
    model = PlannedModel(counting(3, 1))
    hooks = Deciding(Deny("no shipments today"))
    wrapped = harness.wrap(Agent(name="counter", model=model), id="counter", hooks=[hooks])
    finished = await arm(wrapped, [count, ship]).run("count, ship o1", user="u1")
    assert finished.status is RunStatus.SUCCESS and finished.interrupt is None  # nobody asked
    assert done == [] and hooks.asked == 1
    assert "no shipments today" in str(model.inputs[2])


@pytest.mark.parametrize(
    ("verdict", "shipped"),
    [
        (Ask("Ship it for this customer?", assignee="role:sales"), "o1"),
        (Rewrite({"order": "o2"}), "o2"),
    ],
    ids=["ask", "rewrite"],
)
async def test_a_tool_hook_that_asks_or_rewrites_a_held_call_is_asked_once(
    harness: Harness, verdict: Ask | Rewrite, shipped: str
) -> None:
    """The hook's word comes before governance's question, as at any call: the call it asks
    about, or rewrites, is asked about once — a harness pause, its decision read from the
    journal when the run resumes — and runs once."""
    model = PlannedModel(counting(3, 1))
    hooks = Deciding(verdict)
    wrapped = harness.wrap(Agent(name="counter", model=model), id="counter", hooks=[hooks])
    agent = arm(wrapped, [count, ship])
    paused = await agent.run("count, ship o1", user="u1")
    assert paused.interrupt is not None and paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.args == {"order": shipped}
    if isinstance(verdict, Ask):
        assert paused.interrupt.assignee == "role:sales"
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert finished.status is RunStatus.SUCCESS, finished.interrupt
    assert done == [shipped] and hooks.asked == 1


async def test_an_edited_governance_approval_runs_the_edited_call_once(harness: Harness) -> None:
    """An edit of a call governance held at the SDK's gate runs the call with the reviewer's
    arguments, once, where the run paused: the model is not asked to make it again."""
    plan = counting(3, 1)
    model = PlannedModel(plan)
    agent = arm(harness.wrap(Agent(name="counter", model=model), id="counter"), [count, ship])
    paused = await agent.run("count, ship o1", user="u1")
    assert paused.interrupt is not None and paused.interrupt.tool_call is not None
    finished = await agent.resume(
        paused.interrupt.interrupt_id, "edit", answer={"order": "o9"}, reviewer="u1"
    )
    assert finished.status is RunStatus.SUCCESS and finished.answer == "Done. b1 holds 4"
    assert done == ["o9"] and outputs(model)[1] == "shipped o9"
    assert len(model.inputs) == len(plan) + 1


async def test_a_rejected_call_made_again_later_in_the_run_is_asked_again(
    harness: Harness,
) -> None:
    """A rejection is the call's it answered: the same call made again later in the run, held
    at the SDK's gate, asks the person again — and runs once, approved."""
    plan: list[Call] = [
        ("ship", {"order": "o1"}),
        ("count", {"bin": "b0"}),
        ("ship", {"order": "o1"}),
    ]
    model = PlannedModel(plan)
    agent = arm(harness.wrap(Agent(name="counter", model=model), id="counter"), [count, ship])
    first = await agent.run("ship o1, count, ship o1 again", user="u1")
    assert first.interrupt is not None
    second = await agent.resume(first.interrupt.interrupt_id, "reject", reviewer="u1")
    assert second.status is RunStatus.PAUSED and second.interrupt is not None, second.answer
    assert second.interrupt.tool_call is not None
    assert second.interrupt.tool_call.args == {"order": "o1"} and done == []
    finished = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "Done. shipped o1"
    assert done == ["o1"] and len(model.inputs) == len(plan) + 1


async def test_a_held_call_the_bridge_refuses_asks_nobody(harness: Harness) -> None:
    """A call whose arguments do not fit its tool is refused before anything decides it — the
    model reads what to fix — as on every other adapter: nobody is asked about it."""
    model = ScriptedModel([("ship", {}), "fixed"])
    agent = arm(harness.wrap(Agent(name="shipper", model=model), id="shipper"), [ship])
    result = await agent.run("ship", user="u1")
    assert result.status is RunStatus.SUCCESS and result.interrupt is None
    assert done == [] and "order" in outputs(model)[0]


async def test_a_held_call_past_the_runs_budget_asks_nobody() -> None:
    """The reply that made a write spent the run's budget: the call is refused for it, and
    the run ends at its budget, as on every other adapter — nobody is asked to approve a call
    that will not run."""
    model = ScriptedModel(
        [("ship", {"order": "o1"}), "done"], usage=Usage(input_tokens=50, output_tokens=10)
    )
    async with Harness(config=Settings()) as h:
        agent = arm(
            h.wrap(Agent(name="s", model=model), id="s", budget=Budget(max_tokens=10)), [ship]
        )
        result = await agent.run("ship o1", user="u1")
    assert result.interrupt is None and done == [], result
    assert result.error is not None and result.error.code == budget.BUDGET_EXCEEDED


async def test_a_governance_approval_streams_the_continued_run(harness: Harness) -> None:
    model = ScriptedModel([("ship", {"order": "o1"}), "shipped"])
    agent = arm(harness.wrap(Agent(name="shipper", model=model), id="shipper"), [ship])
    events = [e async for e in agent.stream("ship o1", user="u1")]
    asked = next(e for e in events if e.type is RunEventType.INTERRUPT)
    finished = await agent.resume(asked.data["interrupt_id"], "approve", reviewer="u1")
    assert finished.answer == "shipped" and done == ["o1"] and len(model.inputs) == 2


async def test_a_rejected_governance_approval_tells_the_model_and_does_not_run(
    harness: Harness,
) -> None:
    model = ScriptedModel([("ship", {"order": "o1"}), "not shipped"])
    agent = arm(harness.wrap(Agent(name="shipper", model=model), id="shipper"), [ship])
    paused = await agent.run("ship o1", user="u1")
    assert paused.interrupt is not None
    finished = await agent.resume(
        paused.interrupt.interrupt_id, "reject", answer="too costly", reviewer="u1"
    )
    assert finished.answer == "not shipped" and done == []
    told = model.inputs[-1][-1]
    assert told["type"] == "function_call_output" and "too costly" in told["output"]
    assert len(model.inputs) == 2


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_a_chats_later_turn_continues_the_sdks_run_state_after_its_approval(
    harness: Harness, decision: str
) -> None:
    """A chat's later turn — its earlier turns replayed as its input, memory off — pauses at the
    SDK's own gate, and its resume continues the SDK's ``RunState``: that state's saved input
    says the earlier answers in the Responses shape (``output_text`` parts and a ``status``, no
    ``type``: openai-agents' ``RunState._serialize_input``), which the SDK's own Chat Completions
    conversion refuses ("Unhandled item type or structure"), and the run ended ERROR. The run
    goes on, whichever the person decides."""
    import httpx2
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
    from openai import AsyncOpenAI

    from tests.support.models import BASE_URL, Script

    script = Script(["noted", ("ship", {"order": "o1"}), "done"])

    def handle(request: httpx2.Request) -> httpx2.Response:  # the SDK's Chat Completions call
        return httpx2.Response(200, json=script.reply(json.loads(request.content)))

    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key="scripted",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
    )
    model = OpenAIChatCompletionsModel(model="scripted", openai_client=client)
    agent = arm(harness.wrap(Agent(name="shipper", model=model), id="shipper"), [ship])
    first = await agent.run("order o1 is ready", user="u1", thread="t1")
    assert first.status is RunStatus.SUCCESS, first.error
    paused = await agent.run("ship o1", user="u1", thread="t1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    finished = await agent.resume(paused.interrupt.interrupt_id, decision, reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "done", finished.error
    assert done == (["o1"] if decision == "approve" else [])


def test_a_saved_run_state_keeps_every_input_item_but_an_answer_it_reshaped() -> None:
    """What the restore of a saved run state changes: an assistant message the SDK's saving gave
    ``output_text`` parts and a ``status`` with no ``type`` is the harness's text again; the
    SDK's own output message (its ``type`` and ``id``), a refusal, a user's message, a tool's
    call and an input that is text stay as they are."""
    from trellis.harness.adapters.openai_agents import _restorable

    reshaped = {
        "role": "assistant",
        "status": "completed",
        "content": [
            {"type": "output_text", "text": "noted "},
            {"type": "output_text", "text": "o1"},
        ],
    }
    own = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "kept"}],
    }
    refused = {
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": "no"}],
    }
    others = [{"role": "user", "content": "ship o1"}, {"type": "function_call", "call_id": "c1"}]
    state = {"original_input": [reshaped, own, refused, *others], "max_turns": 10}
    restored = _restorable(state)
    assert restored["original_input"] == [
        {"role": "assistant", "content": "noted o1"},
        own,
        refused,
        *others,
    ]
    assert restored["max_turns"] == 10 and state["original_input"][0] is reshaped  # a copy
    assert _restorable({"original_input": "ship o1"}) == {"original_input": "ship o1"}


async def test_an_irreversible_tools_approval_covers_one_call_only(
    harness: Harness,
) -> None:
    model = ScriptedModel([("ship", {"order": "o1"}), ("ship", {"order": "o2"}), "both"])
    agent = arm(harness.wrap(Agent(name="shipper", model=model), id="shipper"), [ship])
    paused = await agent.run("ship o1 and o2", user="u1")
    assert paused.interrupt is not None
    again = await agent.resume(
        paused.interrupt.interrupt_id, "approve", reviewer="u1", remember="run"
    )
    assert again.interrupt is not None and done == ["o1"], again  # asked at every call
    finished = await agent.resume(again.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "both"
    assert done == ["o1", "o2"] and len(model.inputs) == 3


async def test_two_governance_approvals_in_one_reply_are_asked_one_at_a_time(
    harness: Harness,
) -> None:
    model = ScriptedModel([[("ship", {"order": "o1"}), ("ship", {"order": "o2"})], "both"])
    agent = arm(harness.wrap(Agent(name="shipper", model=model), id="shipper"), [ship])
    first = await agent.run("ship o1 and o2", user="u1")
    assert first.interrupt is not None and first.interrupt.tool_call is not None
    assert first.interrupt.tool_call.args == {"order": "o1"}
    second = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer="u1")
    assert second.interrupt is not None and second.interrupt.tool_call is not None
    assert second.interrupt.tool_call.args == {"order": "o2"}
    # governance's question and choices, as the first call's: not the SDK's bare approval
    assert second.interrupt.question == first.interrupt.question
    assert second.interrupt.options == first.interrupt.options
    done_ = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done_.answer == "both" and sorted(done) == ["o1", "o2"] and len(model.inputs) == 2


async def test_a_write_allowed_for_the_conversation_runs_its_other_calls_of_the_reply(
    harness: Harness,
) -> None:
    """Calls made at once wait at the SDK's gate together, and the SDK keeps each one's
    pending approval when the run resumes: the person's "allow for this conversation" on the
    first lets the others run too, without asking again (the SDK's ``always_approve``: it runs
    them together, in no set order)."""
    model = ScriptedModel([[("ship", {"order": "o1"}), ("ship", {"order": "o2"})], "both"])
    agent = arm(
        harness.wrap(Agent(name="shipper", model=model), id="shipper"),
        [tool(ship.fn, side_effects="write")],
    )
    first = await agent.run("ship o1 and o2", user="u1")
    assert first.interrupt is not None and done == []
    finished = await agent.resume(
        first.interrupt.interrupt_id, "approve", reviewer="u1", remember="run"
    )
    assert finished.status is RunStatus.SUCCESS, finished.interrupt
    assert finished.answer == "both" and sorted(done) == ["o1", "o2"] and len(model.inputs) == 2


async def test_a_held_call_allowed_always_while_its_run_waited_runs_unasked(
    memory_harness: Harness,
) -> None:
    """Calls made at once wait at the SDK's gate together, and the SDK keeps the others'
    pending approvals on the resume without asking its gate again. One whose tool the person
    allowed always meanwhile — answering another conversation's question — is decided again
    on the resume: governance lets it run, the SDK's state approves it, no second question."""
    done.clear()
    shipping = [tool(ship.fn, side_effects="write")]
    replies: list[Any] = [
        [("ship", {"order": "o1"}), ("ship", {"order": "o2"})],
        ("ship", {"order": "o3"}),
        "elsewhere",
        "both",
    ]
    model = ScriptedModel(replies)
    agent = arm(memory_harness.wrap(Agent(name="shipper", model=model), id="shipper"), shipping)
    waiting = await agent.run("ship o1 and o2", user="u1", thread="a")
    assert waiting.interrupt is not None and done == []
    other = await agent.run("ship o3", user="u1", thread="b")
    assert other.interrupt is not None
    allowed = await agent.resume(
        other.interrupt.interrupt_id, "approve", reviewer="u1", remember="always"
    )
    assert allowed.status is RunStatus.SUCCESS and done == ["o3"], allowed.error
    finished = await agent.resume(waiting.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS, finished.interrupt
    assert finished.interrupt is None and finished.answer == "both"
    assert sorted(done) == ["o1", "o2", "o3"]


async def test_a_streamed_reply_allowed_for_the_conversation_does_not_ask_again(
    harness: Harness,
) -> None:
    model = ScriptedModel([[("ship", {"order": "o1"}), ("ship", {"order": "o2"})], "both"])
    agent = arm(
        harness.wrap(Agent(name="shipper", model=model), id="shipper"),
        [tool(ship.fn, side_effects="write")],
    )
    events = [e async for e in agent.stream("ship o1 and o2", user="u1")]
    asked = next(e for e in events if e.type is RunEventType.INTERRUPT)
    finished = await agent.resume(
        asked.data["interrupt_id"], "approve", reviewer="u1", remember="run"
    )
    assert finished.status is RunStatus.SUCCESS and sorted(done) == ["o1", "o2"]


async def test_a_queued_run_allowed_for_the_conversation_does_not_ask_again() -> None:
    """A worker runs it and another attempt continues the SDK's state from the checkpoint."""
    model = ScriptedModel([[("ship", {"order": "o1"}), ("ship", {"order": "o2"})], "both"])
    async with Harness(config=Settings()) as h:
        agent = arm(
            h.wrap(Agent(name="shipper", model=model), id="shipper"),
            [tool(ship.fn, side_effects="write")],
        )
        run = await agent.start("ship o1 and o2", user="u1")
        assert await h.worker([agent]).run_once() is True
        paused = await h.runs.get(run.id)
        assert paused is not None and paused.awaiting is not None
        queued = await agent.resume(
            paused.awaiting.interrupt_id, "approve", reviewer="u1", remember="run"
        )
        assert queued.status is RunStatus.QUEUED
        assert await h.worker([agent]).run_once() is True
        finished = await h.runs.get(run.id)
    assert finished is not None
    # one turn's calls run at once (the SDK starts a task for each): in no fixed order
    assert finished.status is RunStatus.SUCCESS and sorted(done) == ["o1", "o2"]


async def test_your_own_gate_on_a_tool_the_catalog_asks_about_is_the_one_asked() -> None:
    """A ``needs_approval`` tool of yours keeps its own gate: one approval, governance's
    counted in it (the framework's gate approved the call)."""

    @function_tool(needs_approval=True)
    def refund(order: str) -> str:
        done.append(order)
        return "refunded"

    model = ScriptedModel([("refund", {"order": "o1"}), "refunded"])
    governance = Governance(FakeCatalog({"refund": Rule(risk="irreversible")}))
    async with with_governance(Harness(config=Settings()), governance) as h:
        agent = h.wrap(Agent(name="r", model=model, tools=[refund]), id="own-gate")
        paused = await agent.run("refund o1", user="u1")
        assert paused.interrupt is not None
        assert paused.interrupt.question == "Approve refund?"  # the SDK's gate's
        finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert finished.answer == "refunded" and done == ["o1"] and len(model.inputs) == 2


async def test_a_tool_governance_never_asks_about_is_not_held(harness: Harness) -> None:
    """Only a tool governance may ask about gets the SDK's gate: a read's call with arguments
    that are not an object runs as ever (the model reads what to fix), never held for a
    person (the SDK holds a gated call whose arguments it cannot read)."""

    @tool(side_effects="read")
    def eta(order: str) -> str:
        """When an order arrives."""
        return "tomorrow"

    model = ScriptedModel([("eta", "not json"), "fixed"])
    agent = arm(harness.wrap(Agent(name="e", model=model), id="eta"), [eta])
    result = await agent.run("eta o1", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "fixed"


async def test_ask_inside_a_tool_returns_the_answer_on_resume(harness: Harness) -> None:
    model = ScriptedModel(
        [("confirm", {"order": "o1"}), ("confirm", {"order": "o1"}), "customer said yes"]
    )
    agent = arm(harness.wrap(Agent(name="c", model=model), id="confirmer"), [confirm])
    paused = await agent.run("check o1", user="u1")
    assert paused.interrupt is not None and paused.interrupt.options == ["yes", "no"]
    finished = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u1"
    )
    assert finished.answer == "customer said yes"
    tool_output = model.inputs[-1][-1]
    assert tool_output["type"] == "function_call_output" and tool_output["output"] == "yes"


class Reconsiders(ScriptedModel):
    """A model that, run again from the same input, asks in words — unless it is told which
    call the person answered about, which it then makes again, in other words."""

    def __init__(self) -> None:
        super().__init__([])

    def _next(self, input: Any, system: str | None) -> list[Any]:
        items = input if isinstance(input, list) else [{"role": "user", "content": input}]
        results = [i["output"] for i in items if i.get("type") == "function_call_output"]
        told = any("paused at your call to confirm" in str(i.get("content")) for i in items)
        if results:
            self.turns = [f"customer said {results[-1]}"]
        elif not self.inputs:
            self.turns = [("confirm", {"order": "o1"})]
        else:
            self.turns = [("confirm", {"order": "order o1"})] if told else ["Ship which order?"]
        return super()._next(input, system)


async def test_a_run_resumed_from_its_input_is_told_the_call_the_person_answered_about(
    harness: Harness, tmp_path: Path
) -> None:
    """The SDK runs the agent again from its input, and a model may decide otherwise this
    time (ask in words, make another call): it is told which call the person answered about,
    as a resumed Claude session is. Only the model reads that: the session keeps the input."""
    model, session = Reconsiders(), SQLiteSession("s1", tmp_path / "s.db")
    agent = arm(harness.wrap(Agent(name="c", model=model), id="told-again"), [confirm])
    paused = await agent.run("check o1", user="u1", framework_options={"session": session})
    assert paused.interrupt is not None and paused.interrupt.question == "Ship o1?"
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "customer said yes"
    told = RESUMED_ASKED.format(tool="confirm", args='{"order": "o1"}')
    assert {"role": "user", "content": told} in model.inputs[-1]
    assert told not in json.dumps(await session.get_items())


async def test_a_run_of_yours_resumed_from_its_input_keeps_the_context_out_of_your_session(
    harness: Harness, tmp_path: Path
) -> None:
    """Run again from its input after a person's answer, a run with a session of the
    developer's own gives that session its input as the first attempt did, without the turn's
    context: the resumed model call is told it in its instructions."""
    model, session = Reconsiders(), SQLiteSession("s1", tmp_path / "s.db")
    agent = arm(harness.wrap(Agent(name="c", model=model), id="told-again"), [confirm])
    options = {"session": session}
    paused = await agent.run("check o1", user="u1", thread="t1", framework_options=options)
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "customer said yes"
    assert chats.HEADING in (model.system[-1] or "")
    assert chats.HEADING not in json.dumps(model.inputs[-1])
    assert chats.HEADING not in json.dumps(await session.get_items())


async def test_a_run_of_yours_continued_after_an_approval_keeps_the_context_out_of_your_session(
    harness: Harness, tmp_path: Path
) -> None:
    """Continued from the SDK's run state after an approval, a run with a session of the
    developer's own is told the turn's context in its instructions, and the session holds the
    conversation alone."""

    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        return "sent"

    model = ScriptedModel([("send", {"order": "o9"}), "sent it"])
    own = SQLiteSession("own", tmp_path / "s.db")
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    options = {"session": own}
    paused = await agent.run("send o9", user="u1", thread="t1", framework_options=options)
    assert paused.interrupt is not None
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "sent it"
    assert len(model.system) == 2 and all(chats.HEADING in (s or "") for s in model.system)
    assert not any(chats.HEADING in json.dumps(items) for items in model.inputs)
    assert chats.HEADING not in json.dumps(await own.get_items())


async def test_the_sdks_own_approval_pauses_and_resumes_its_run_state(harness: Harness) -> None:
    shipped: list[str] = []

    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        shipped.append(order)
        return "sent"

    model = ScriptedModel([("send", {"order": "o9"}), "sent it"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    paused = await agent.run("send o9", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.args == {
        "order": "o9"
    }
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "sent it"
    assert shipped == ["o9"]
    assert len(model.inputs) == 2  # continued from the SDK's state, not re-run


async def test_a_rejected_sdk_approval_does_not_run_the_tool(harness: Harness) -> None:
    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        raise AssertionError("must not run")

    model = ScriptedModel([("send", {"order": "o9"}), "not sent"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    paused = await agent.run("send o9", user="u1")
    assert paused.interrupt is not None
    finished = await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="u1")
    assert finished.answer == "not sent"


async def test_streaming_emits_text_deltas(harness: Harness) -> None:
    agent = harness.wrap(Agent(name="s", model=ScriptedModel(["all good here"])), id="streamer")
    events = [e async for e in agent.stream("hi", user="u1")]
    deltas = [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert "".join(deltas) == "all good here" and len(deltas) == 3


async def test_the_context_is_marked_off_in_the_question_and_memory_tools_are_added(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    model = ScriptedModel([("memory_search", {"query": "prefs"}), "email"])
    agent = memory_harness.wrap(Agent(name="m", model=model), id="m")
    assert (await agent.run("how to reach me?", user="u1")).answer == "email"
    asked = model.inputs[0][-1]
    assert asked["role"] == "user" and [p["text"] for p in asked["content"]] == [
        ASKED_WITH.format(context=pushed(memory_service.context_text)),
        "how to reach me?",
    ]
    assert not any(i.get("role") == "system" for i in model.inputs[0])
    [call] = memory_service.named("call_agent_tool")  # no thread: the agent's search only
    assert call.path["name"] == "memory_search" and call.body["args"] == {"query": "prefs"}


async def test_the_freshness_note_is_said_after_the_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The context's line that earlier values are out of date (``snapshots.note``) is said
    after the question, a part of its own (the user's words theirs, as the SDK alone sends
    them), as a thread the framework keeps is told it (``middleware._stale_noted``): told it in
    the context before the question, a model answered follow-ups from earlier values five times
    as often."""
    note = snapshots.note(["stock"])
    memory_service.context_text = f"## Facts\n- prefers email\n\n{note}"
    model = ScriptedModel(["email"])
    agent = memory_harness.wrap(Agent(name="m", model=model), id="m")
    assert (await agent.run("how to reach me?", user="u1")).answer == "email"
    asked = model.inputs[0][-1]
    context, question, after = (p["text"] for p in asked["content"])
    assert note not in context and context.startswith(ASKED_WITH.split("{", 1)[0])
    assert "## Facts\n- prefers email" in context
    assert (question, after) == ("how to reach me?", note)  # the user's words a part of their own


async def test_with_the_hints_every_tool_is_offered_each_turn_the_teams_own_too(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The hints name the tools that fit and hide none: every turn offers the agent's own tools
    first, in its order, then the harness's, whatever the hints or ``tool_search`` name."""

    @function_tool
    def eta(order: str) -> str:
        return "tomorrow"

    def make(i: int) -> Any:
        def lookup(key: str) -> str:
            return f"t{i}"

        return tool(lookup, name=f"t{i}", side_effects="read")

    memory_service.candidates = ["t2"]
    memory_service.candidates_for = {"find t4": ["t4", "eta"]}
    model = ScriptedModel([("tool_search", {"task": "find t4"}), ("t4", {"key": "k"}), "done"])
    target = Agent(name="n", model=model, tools=[eta])
    agent = arm(memory_harness.wrap(target, id="n", without={"runs"}), [make(i) for i in range(6)])
    assert (await agent.run("find t2", user="u1")).answer == "done"
    everything = sorted(["eta", *(f"t{i}" for i in range(6)), *MEMORY_TOOLS])
    for offered in model.tools:
        assert sorted(offered) == everything and offered[0] == "eta"


async def test_an_agents_own_tool_that_failed_each_time_is_held_back_its_others_still_offered(
    harness: Harness,
) -> None:
    """The agent's own tool failing the same call at each try stalls and is held back
    (``Runtime.offers``): the SDK is told it is off from the next turn, its other tool on."""
    tried: list[str] = []

    @function_tool
    def stock(sku: str) -> str:
        tried.append(sku)
        raise RuntimeError("the stock service is down")

    @function_tool
    def eta(order: str) -> str:
        return "tomorrow"

    model = ScriptedModel(
        [*[("stock", {"sku": "S1"})] * MAX_REPEATS, ("eta", {"order": "o1"}), "ok"]
    )
    target = Agent(name="s", model=model, tools=[stock, eta])
    agent = declaring(harness, stock="read", eta="read").wrap(target, id="held", without={"runs"})
    assert (await agent.run("stock of S1?", user="u1")).answer == "ok"
    assert tried == ["S1"] * (MAX_REPEATS - 1)
    assert model.tools[0] == ["stock", "eta"]
    assert model.tools[MAX_REPEATS] == ["eta"]  # held back; the other still offered


async def test_two_sdk_approvals_in_one_turn_are_answered_one_at_a_time(
    harness: Harness,
) -> None:
    shipped: list[str] = []

    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        shipped.append(order)
        return f"sent {order}"

    model = ScriptedModel([[("send", {"order": "a"}), ("send", {"order": "b"})], "both sent"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    first = await agent.run("send a and b", user="u1")
    assert first.interrupt is not None and first.interrupt.tool_call is not None
    assert first.interrupt.tool_call.args == {"order": "a"}
    # approving the first leaves the second waiting: the run pauses on it next
    second = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer="u1")
    assert second.status is RunStatus.PAUSED and second.interrupt is not None
    assert second.interrupt.tool_call is not None
    assert second.interrupt.tool_call.args == {"order": "b"}
    assert shipped == ["a"]
    done = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "both sent"
    assert shipped == ["a", "b"]


async def test_a_rejected_sdk_approval_tells_the_model_the_reason(harness: Harness) -> None:
    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        raise AssertionError("must not run")

    model = ScriptedModel([("send", {"order": "o9"}), "not sent"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    paused = await agent.run("send o9", user="u1")
    assert paused.interrupt is not None
    await agent.resume(paused.interrupt.interrupt_id, "reject", answer="on hold", reviewer="u1")
    output = model.inputs[-1][-1]
    assert output["type"] == "function_call_output" and output["output"] == "on hold"


async def test_an_answered_sdk_approval_is_what_the_model_reads_instead(harness: Harness) -> None:
    @function_tool(needs_approval=True)
    def lookup(order: str) -> str:
        raise AssertionError("must not run")

    model = ScriptedModel([("lookup", {"order": "o9"}), "it ships monday"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[lookup]), id="looker")
    paused = await agent.run("when does o9 ship?", user="u1")
    assert paused.interrupt is not None
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="ships monday", reviewer="u1"
    )
    assert done.answer == "it ships monday"
    assert model.inputs[-1][-1]["output"] == "ships monday"


async def test_an_edited_sdk_approval_runs_the_edited_call_once(harness: Harness) -> None:
    shipped: list[str] = []

    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        shipped.append(order)
        return f"sent {order}"

    # the model reads the reviewer's arguments and calls again with them: that call runs
    # without asking again
    model = ScriptedModel([("send", {"order": "o9"}), ("send", {"order": "o10"}), "sent o10"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    paused = await agent.run("send o9", user="u1")
    assert paused.interrupt is not None
    done = await agent.resume(
        paused.interrupt.interrupt_id, "edit", answer={"order": "o10"}, reviewer="u1"
    )
    assert done.status is RunStatus.SUCCESS and done.answer == "sent o10"
    assert shipped == ["o10"]
    told = model.inputs[1][-1]["output"]
    assert '{"order": "o10"}' in told and "send" in told


async def test_an_edited_call_the_model_changes_again_asks_again(harness: Harness) -> None:
    shipped: list[str] = []

    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        shipped.append(order)
        return f"sent {order}"

    model = ScriptedModel([("send", {"order": "o9"}), ("send", {"order": "o11"}), "sent"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    paused = await agent.run("send o9", user="u1")
    assert paused.interrupt is not None
    again = await agent.resume(
        paused.interrupt.interrupt_id, "edit", answer={"order": "o10"}, reviewer="u1"
    )
    assert again.status is RunStatus.PAUSED and again.interrupt is not None
    assert again.interrupt.tool_call is not None
    assert again.interrupt.tool_call.args == {"order": "o11"} and shipped == []


async def test_an_edited_sdk_approval_streams_the_continued_run(harness: Harness) -> None:
    shipped: list[str] = []

    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        shipped.append(order)
        return f"sent {order}"

    model = ScriptedModel([("send", {"order": "o9"}), ("send", {"order": "o10"}), "sent o10"])
    agent = harness.wrap(Agent(name="s", model=model, tools=[send]), id="sender")
    paused = [e async for e in agent.stream("send o9", user="u1")][-1]
    interrupt = paused.data["interrupt"]
    record, resolution = await agent._resolution(
        interrupt["interrupt_id"], "edit", {"order": "o10"}, "u1", tenant="default"
    )
    events: list[Any] = []
    result = await agent._continue(record, resolution, listener=events.append)
    assert result.answer == "sent o10" and shipped == ["o10"]
    deltas = [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert "".join(deltas) == "sent o10"


#: a result over ``tools.results.MAX_CHARS``, and where the run keeps it
LONG = "\n".join(f"row {n}" for n in range(1, 30_001))
KEPT = f"/large_tool_results/{content_key('result', LONG)}"


@tool(side_effects="read")
def dump() -> str:
    """Dump every row."""
    return LONG


def outputs(model: ScriptedModel) -> list[str]:
    """What each call's tool results read, by the model's turn."""
    return [str(item["output"]) for item in model.inputs[-1] if "output" in item]


async def test_a_large_result_is_previewed_and_read_in_pages_across_a_pause(
    harness: Harness,
) -> None:
    @function_tool(needs_approval=True)
    def send(order: str) -> str:
        return "sent"

    model = ScriptedModel(
        [
            ("dump", {}),
            ("send", {"order": "o1"}),
            ("read_file", {"file_path": KEPT, "offset": 10, "limit": 2}),
            "done",
        ]
    )
    agent = arm(harness.wrap(Agent(name="d", model=model, tools=[send]), id="dumper"), [dump])
    paused = await agent.run("dump it", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    preview = model.inputs[1][-1]["output"]
    assert f"saved in the filesystem at this path: {KEPT}" in preview and len(preview) < 25_000
    assert "row 30000" in preview and "row 100" not in preview
    assert "read_file" not in model.tools[0] and "read_file" in model.tools[1]
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.answer == "done"  # the kept result came back with the run's journal
    assert outputs(model)[-1] == (
        f'11  row 11\n12  row 12\n…[29988 more lines: read_file(file_path="{KEPT}", offset=12)]'
    )


async def test_an_agent_built_with_h_tools_gets_read_file_once(harness: Harness) -> None:
    model = ScriptedModel([("dump", {}), "done"])
    target = Agent(
        name="d", model=model, tools=await native_tools(harness, dump, framework="openai_agents")
    )
    agent = arm(harness.wrap(target, id="dumper"), [ship])
    assert (await agent.run("dump it", user="u1")).answer == "done"
    assert model.tools[1].count("read_file") == 1


async def test_a_session_keeps_the_thread_so_memorys_window_is_not_sent(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    model = ScriptedModel(["one", "two"])
    agent = memory_harness.wrap(Agent(name="s", model=model), id="sess")
    in_ram = SQLiteSession("s1")  # kept in RAM only: memory's window keeps the history
    await agent.run("hi", user="u1", framework_options={"session": in_ram})
    # given none, the run's session is memory's thread, which owns the history the same way
    await agent.run("hi", user="u1")
    windows = [c.body.get("window") for c in memory_service.named("context")]
    assert windows[-2:] == [True, False]


def test_the_sdks_own_tracing_is_left_as_set_and_said_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from agents.tracing import get_trace_provider

    from trellis.harness.adapters.openai_agents import sdk_tracing_said

    provider = get_trace_provider()
    was = getattr(provider, "_disabled", False)
    try:
        provider.set_disabled(False)
        sdk_tracing_said.cache_clear()
        with caplog.at_level("WARNING", logger="trellis.harness"):
            assert sdk_tracing_said() is True
        [said] = [r for r in caplog.records if "exports every run's spans" in r.getMessage()]
        assert said.levelname == "WARNING"
        assert "agents.set_tracing_disabled(True)" in said.getMessage()
        assert "OPENAI_AGENTS_DISABLE_TRACING=1" in said.getMessage()
        provider.set_disabled(True)
        sdk_tracing_said.cache_clear()
        assert sdk_tracing_said() is False
    finally:
        provider.set_disabled(was)
        sdk_tracing_said.cache_clear()


# ---------------------------------------------------------------------- handoffs, budget, history
def _desk(model: ScriptedModel) -> tuple[Agent[Any], Agent[Any], Any]:
    """A triage agent handing off to a billing specialist whose own tool refunds."""

    @function_tool
    def refund(order: str) -> str:
        """Refund an order."""
        done.append(f"refund {order}")
        return f"refunded {order}"

    billing = Agent(name="billing", model=model, tools=[refund])
    triage = Agent(name="triage", model=model, handoffs=[billing])
    billing.handoffs = [triage]  # a handoff that leads back
    return triage, billing, refund


class DenyAll(Hooks):
    """Denies every tool call but a handoff (a handoff denied ends the run:
    ``test_openai_handoffs_decided``)."""

    async def before_tool(self, call: ToolCall) -> Deny | Rewrite | None:
        return None if call.tool.startswith("transfer_to_") else Deny("nothing runs here")


async def test_a_deny_all_rule_blocks_the_tool_of_an_agent_handed_off_to(
    harness: Harness,
) -> None:
    model = ScriptedModel([("transfer_to_billing", {}), ("refund", {"order": "o1"}), "gave up"])
    triage, billing, refund = _desk(model)
    agent = harness.wrap(triage, id="desk", hooks=[DenyAll()])
    result = await agent.run("refund o1", user="u1")
    assert result.answer == "gave up" and done == []  # the specialist's tool did not run
    assert billing.tools == [refund] and triage.handoffs == [billing]  # yours, unchanged


async def test_an_agent_handed_off_to_runs_its_calls_allowed_for_the_conversation(
    harness: Harness,
) -> None:
    model = ScriptedModel(
        [
            ("transfer_to_billing", {}),
            [("refund", {"order": "o1"}), ("refund", {"order": "o2"})],
            "refunded both",
        ]
    )
    triage, _, _ = _desk(model)
    agent = declaring(harness, refund="write").wrap(triage, id="desk")
    first = await agent.run("refund o1 and o2", user="u1")
    assert first.interrupt is not None and first.interrupt.tool_call is not None
    finished = await agent.resume(
        first.interrupt.interrupt_id, "approve", reviewer="u1", remember="run"
    )
    assert finished.status is RunStatus.SUCCESS, finished.interrupt
    # allowed for the conversation, the SDK runs the reply's other calls together
    assert sorted(done) == ["refund o1", "refund o2"] and len(model.inputs) == 3


async def test_an_agent_handed_off_to_has_its_own_tools_governed_by_the_catalog() -> None:
    model = ScriptedModel([("transfer_to_billing", {}), ("refund", {"order": "o1"}), "ok"])
    triage, _, _ = _desk(model)
    governance = Governance(FakeCatalog({"refund": Rule(risk="irreversible")}))
    async with with_governance(Harness(config=Settings()), governance) as h:
        agent = h.wrap(triage, id="desk")
        paused = await agent.run("refund o1", user="u1")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        assert paused.interrupt.question.startswith("Approve refund?") and done == []
        finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert finished.answer == "ok" and done == ["refund o1"]
    assert len(model.inputs) == 3  # the specialist's run continued: no model call again


async def test_an_agent_handed_off_to_pulls_from_memory_and_is_offered_its_own_tools(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The specialist a run hands off to gets the run's memory tools (not the tools given the
    agent it started with), and its own tools are offered whatever the hints name."""

    def make(i: int) -> Any:
        def lookup(key: str) -> str:
            return f"t{i}"

        return tool(lookup, name=f"t{i}", side_effects="read")

    memory_service.candidates = ["t2"]  # refund is no candidate
    model = ScriptedModel(
        [("transfer_to_billing", {}), ("memory_search", {"query": "orders"}), "checked"]
    )
    triage, billing, _ = _desk(model)
    agent = arm(
        memory_harness.wrap(triage, id="desk", without={"runs"}), [make(i) for i in range(6)]
    )
    assert (await agent.run("find t2", user="u1")).answer == "checked"
    assert sorted(model.tools[0]) == sorted([*(f"t{i}" for i in range(6)), *MEMORY_TOOLS])
    # billing: its own refund, the memory tools added (not triage's t0..t5)
    assert sorted(model.tools[1]) == sorted(["refund", *MEMORY_TOOLS])
    [call] = memory_service.named("call_agent_tool")  # no thread: billing's search only
    assert call.path["name"] == "memory_search" and call.body["args"] == {"query": "orders"}
    assert [t.name for t in billing.tools] == ["refund"]  # yours, unchanged


async def test_a_handoff_objects_agent_is_governed_and_recorded_as_the_runs(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """``handoff(agent, input_filter=...)``: the agent behind the ``Handoff`` object runs as a
    governed copy — its own tool is of the run's tool set, asks as the catalog rules, runs once
    after the approval and is recorded — while the handoff keeps everything the SDK gives it
    (its name, its filter, its callback). The team's agent is not changed."""
    from agents import handoff

    filtered: list[int] = []

    def nothing_before(data: Any) -> Any:
        filtered.append(len(data.new_items))
        return data.clone(input_history=(), pre_handoff_items=(), new_items=())

    @function_tool
    def refund(order: str) -> str:
        done.append(f"refund {order}")
        return f"refunded {order}"

    clerk_model = ScriptedModel([("refund", {"order": "o1"}), "refunded o1"], ids="c")
    clerk = Agent(name="clerk", model=clerk_model, tools=[refund])
    desk_model = ScriptedModel([("to_refunds", {})], ids="d")
    desk = Agent(
        name="desk",
        model=desk_model,
        handoffs=[handoff(clerk, tool_name_override="to_refunds", input_filter=nothing_before)],
    )
    memory_service.catalog = {"refund": {"side_effects": "irreversible"}}
    agent = memory_harness.wrap(desk, id="hidden")
    assert "refund" in {s.name for s in await agent.adapter.native(desk)}
    paused = await agent.run("refund o1", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None and done == []
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.tool == "refund"
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "refunded o1"
    assert done == ["refund o1"] and filtered and clerk_model.inputs[0] == []
    assert len(desk_model.inputs) == 1  # the approval continued the SDK's run in the clerk
    await memory_harness.writes.drain()
    recorded = [c.body["tool"] for c in memory_service.named("record_tool")]
    assert recorded == ["to_refunds", "refund"]  # the handoff is a call of the run's (H4)
    assert clerk.tools == [refund]  # yours, unchanged


async def test_a_handoff_built_by_hand_is_governed_when_it_hands_off(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``Handoff`` built by hand names no agent before it runs: its agent is governed from
    the moment the handoff returns it."""
    from agents import Handoff

    asked: list[str] = []

    @function_tool
    def wipe(order: str) -> str:
        done.append(f"wipe {order}")
        return "wiped"

    # its tools are not of the run's tool set, so the approval is a pause of the harness's: the
    # resume runs the agents again from the input, against the journal
    clerk = Agent(
        name="clerk",
        model=ScriptedModel([("wipe", {"order": "o1"}), ("wipe", {"order": "o1"}), "wiped o1"]),
        tools=[wipe],
    )

    async def to_clerk(context: Any, input_json: str | None) -> Any:
        asked.append("handed")
        return clerk

    by_hand = Handoff(
        tool_name="to_clerk",
        tool_description="Hand to the clerk.",
        input_json_schema={},
        on_invoke_handoff=to_clerk,
        agent_name="clerk",
    )
    desk_model = ScriptedModel([("to_clerk", {}), ("to_clerk", {})], ids="d")
    desk = Agent(name="desk", model=desk_model, handoffs=[by_hand])
    agent = declaring(harness, wipe="irreversible").wrap(desk, id="by-hand")
    with caplog.at_level("WARNING", logger="trellis.harness"):
        paused = await agent.run("wipe o1", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.tool == "wipe"
    assert done == [] and asked == ["handed"]
    with caplog.at_level("WARNING", logger="trellis.harness"):
        finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and done == ["wipe o1"]  # once
    said = [r for r in caplog.records if "Handoff object built by hand" in r.getMessage()]
    assert len(said) == 1


def test_an_sdk_that_no_longer_says_a_handoffs_agent_is_refused_where_it_is_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent behind a ``handoff()`` object is read from the SDK's ``Handoff`` (its
    ``_agent_ref``): an SDK whose ``Handoff`` no longer has it fails at ``h.wrap``, never runs
    that agent ungoverned. An agent with no ``Handoff`` object is not affected."""
    from agents import handoff

    from trellis.contracts import ConfigurationError
    from trellis.harness.adapters import detect, openai_agents

    monkeypatch.setattr(openai_agents, "HANDOFF_AGENT", "_no_such_field")
    with pytest.raises(ConfigurationError, match="Handoff"):
        detect(Agent(name="desk", handoffs=[handoff(Agent(name="clerk"))]))
    detect(Agent(name="desk", handoffs=[Agent(name="clerk")]))


@tool(side_effects="read")
def track(order: str) -> str:
    """Track an order."""
    done.append(f"track {order}")
    return "on its way"


async def test_a_token_budget_stops_the_run_without_any_hooks() -> None:
    model = ScriptedModel(
        [("track", {"order": "o1"}), "done"], usage=Usage(input_tokens=50, output_tokens=10)
    )
    async with Harness(config=Settings()) as h:
        agent = arm(
            h.wrap(Agent(name="s", model=model), id="s", budget=Budget(max_tokens=10)), [track]
        )
        result = await agent.run("track o1", user="u1")
    assert result.status is not RunStatus.SUCCESS and done == []  # the reply spent it
    assert result.error is not None and result.error.code == budget.BUDGET_EXCEEDED


@pytest.mark.parametrize(
    ("options", "window"),
    [
        ({"session": SQLiteSession("ram")}, True),  # kept in RAM only: memory's window
        ({"conversation_id": "conv_1"}, False),  # kept on OpenAI's servers
        ({"previous_response_id": "resp_1"}, False),
    ],
    ids=["sqlite_in_memory", "conversation_id", "previous_response_id"],
)
async def test_who_keeps_the_thread_decides_memorys_window(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    options: dict[str, Any],
    window: bool,
) -> None:
    agent = memory_harness.wrap(Agent(name="s", model=ScriptedModel(["one"])), id="thread")
    await agent.run("hi", user="u1", framework_options=options)
    assert [c.body.get("window") for c in memory_service.named("context")][-1] is window


async def test_a_durable_session_keeps_the_thread(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    own = SQLiteSession("own", tmp_path / "sessions.db")
    agent = memory_harness.wrap(Agent(name="s", model=ScriptedModel(["one"])), id="durable")
    await agent.run("hi", user="u1", framework_options={"session": own})
    assert memory_service.named("context")[-1].body.get("window") is False
    own.close()


# --------------------------------------------------------------------------- the turn's context
#: Each turn's memory context, by its question (a turn of its own: ``FakeMemoryService``).
TOLD = {
    "when does o1 arrive?": "Facts: o1 ships by air.",
    "and o2?": "Facts: o2 ships by sea.",
    "thanks": "Facts: the user is polite.",
}


@function_tool
def arrival(order: str) -> str:
    """When an order arrives."""
    return "tomorrow"


def sent(model: ScriptedModel) -> list[str]:
    """What each call of ``model`` was sent, its instructions and its input, as one text."""
    return [json.dumps([s, items]) for s, items in zip(model.system, model.inputs, strict=True)]


async def test_with_a_session_of_yours_each_model_call_is_told_the_context_as_instructions(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """A session of the developer's own keeps what the SDK is given as the turn: the turn's
    context is said after the agent's instructions on each of its model calls (the SDK's own
    per-call instructions), never in the input."""
    model = ScriptedModel([("arrival", {"order": "o1"}), "tomorrow", "by sea", "glad to help"])
    target = Agent(name="s", instructions="You track orders.", model=model, tools=[arrival])
    agent = declaring(memory_harness, arrival="read").wrap(target, id="yours")
    own = SQLiteSession("own", tmp_path / "s.db")
    for question, context in TOLD.items():
        memory_service.context_text = context
        await agent.run(question, user="u1", framework_options={"session": own})
    # the first turn's two calls (the tool's, then the answer), one call each after
    told = [pushed(c) for c in (TOLD["when does o1 arrive?"], *TOLD.values())]
    assert len(model.system) == len(told) == 4
    for system, items, context in zip(model.system, model.inputs, told, strict=True):
        assert system is not None and system.startswith("You track orders.\n\n")
        assert system.endswith(f"\n\n{context}")
        assert context not in json.dumps(items)
    own.close()


async def test_a_session_of_yours_holds_the_conversation_as_without_the_harness(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """After several turns a developer's session holds what the SDK alone keeps in it, item
    for item: the user's words, the calls and the replies — no word of the harness's."""
    replies: list[Any] = [("arrival", {"order": "o1"}), "tomorrow", "by sea", "glad to help"]
    own = SQLiteSession("own", tmp_path / "own.db")
    alone = SQLiteSession("alone", tmp_path / "alone.db")
    wrapped = declaring(memory_harness, arrival="read").wrap(
        Agent(name="s", model=ScriptedModel(replies), tools=[arrival]), id="kept"
    )
    plain = Agent(name="s", model=ScriptedModel(replies), tools=[arrival])
    for question, context in TOLD.items():
        memory_service.context_text = context
        await wrapped.run(question, user="u1", framework_options={"session": own})
        await Runner.run(plain, question, session=alone)
    assert await own.get_items() == await alone.get_items()
    own.close()
    alone.close()


async def test_with_a_session_of_yours_no_turn_is_told_an_earlier_turns_context(
    harness: Harness, tmp_path: Path
) -> None:
    """Each turn's context is said in that turn's request only: the later turns are not told
    again that the first was the conversation's first message (``chats.FIRST``), and each
    request says where its turn stands once (``chats.HEADING``)."""
    model = ScriptedModel(["one", "two", "three"])
    agent = harness.wrap(Agent(name="s", model=model), id="once")
    own = SQLiteSession("own", tmp_path / "s.db")
    for question in ("first", "second", "third"):
        await agent.run(question, user="u1", thread="t1", framework_options={"session": own})
    asked = sent(model)
    assert chats.FIRST in asked[0] and not any(chats.FIRST in a for a in asked[1:])
    assert [a.count(chats.HEADING) for a in asked] == [1, 1, 1]
    own.close()


async def test_with_memorys_thread_as_the_session_the_context_is_said_with_the_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """The session the harness gives a run (memory's thread, ``MemorySession``) holds the
    conversation as the harness records it: each turn's context is said in its question
    (``ASKED_WITH``), not in the instructions, and the next turn reads the earlier question
    without it, nor that it was the conversation's first message (``chats.FIRST``)."""
    model = ScriptedModel(["tomorrow", "by sea"])
    agent = memory_harness.wrap(Agent(name="s", instructions="Be brief.", model=model), id="m")
    questions = list(TOLD)[:2]
    for question in questions:
        memory_service.context_text = TOLD[question]
        await agent.run(question, user="u1", thread="t1")
    for system, items, question in zip(model.system, model.inputs, questions, strict=True):
        context = pushed(TOLD[question])
        told, said = (p["text"] for p in items[-1]["content"])
        assert items[-1]["role"] == "user" and said == question
        assert told.startswith(
            ASKED_WITH.format(context=context).removesuffix("\n</memory_context>")
        )
        assert system is not None and context not in system
    asked = sent(model)
    assert {"role": "user", "content": questions[0]} in model.inputs[1]
    assert chats.FIRST in asked[0] and chats.FIRST not in asked[1]
    assert pushed(TOLD[questions[0]]) not in asked[1]


class Responding(ScriptedModel):
    """A scripted model whose replies have ids, as OpenAI's responses do: the SDK's compaction
    session compacts after a reply with one."""

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        reply = await super().get_response(*args, **kwargs)
        reply.response_id = f"resp_{len(self.inputs)}"
        return reply


#: What a stand-in ``POST /v1/responses/compact`` answers: the conversation as one summary.
COMPACTED: dict[str, Any] = {
    "id": "cmp_1",
    "object": "response.compaction",
    "created_at": 0,
    "output": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "gist"}]}
    ],
    "usage": {
        "input_tokens": 1,
        "output_tokens": 1,
        "total_tokens": 2,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}


async def test_a_compaction_session_of_yours_compacts_as_without_the_harness(
    harness: Harness, tmp_path: Path
) -> None:
    """The SDK's ``OpenAIResponsesCompactionSession`` compacts after a turn only what it holds
    of the model's last exchange (what the model was sent, then its reply): under the harness
    the turn it holds is what the model was sent, so it compacts as it does on its own."""
    import httpx2
    import openai
    from agents.memory import OpenAIResponsesCompactionSession

    asked: list[str] = []

    def compact(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        return httpx2.Response(200, json=COMPACTED)

    def compacting(name: str) -> Any:
        client = openai.AsyncOpenAI(
            base_url="https://compact.test/v1",
            api_key="not-a-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(compact)),
            max_retries=0,
        )
        kept = SQLiteSession(name, tmp_path / f"{name}.db")
        return OpenAIResponsesCompactionSession(
            name, kept, client=client, should_trigger_compaction=lambda _: True
        )

    own, alone = compacting("own"), compacting("alone")
    agent = harness.wrap(Agent(name="s", model=Responding(["one"])), id="compacted")
    await agent.run("first", user="u1", thread="t1", framework_options={"session": own})
    await Runner.run(Agent(name="s", model=Responding(["one"])), "first", session=alone)
    assert asked == ["/v1/responses/compact"] * 2
    assert await own.get_items() == await alone.get_items() == COMPACTED["output"]
    own.underlying_session.close()
    alone.underlying_session.close()


async def test_a_rule_that_cannot_be_evaluated_asks_and_is_recorded_on_the_run() -> None:
    model = ScriptedModel([("track", {"order": "o1"}), "done"])
    governance = Governance(FakeCatalog({"track": Rule(risk="read", approve_when="order >>")}))
    async with with_governance(Harness(config=Settings()), governance) as h:
        agent = arm(h.wrap(Agent(name="s", model=model), id="rule"), [track])
        events = [e async for e in agent.stream("track o1", user="u1")]
        assert done == []  # it asked a person instead of running
        asked = next(e for e in events if e.type is RunEventType.INTERRUPT)
        codes = [e.data.get("code") for e in events if e.data.get("name") == WARNING]
        assert codes == [ApprovalRuleError.code]
        resumed = await agent.resume(asked.data["interrupt_id"], "approve", reviewer="u1")
    assert resumed.answer == "done" and done == ["track o1"]  # approved: it ran, once


async def test_the_providers_hosted_tool_calls_are_recorded_with_the_steps_duration(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """File search, web search, the code interpreter, image generation and a hosted MCP
    server's tool run at the provider, inside the model's step: each call a reply carries is
    recorded as the run's — what it was asked, what it found (never an image's bytes), whether
    it failed, the step's duration — on the stream and in the memory service."""
    from openai.types.responses import (
        ResponseCodeInterpreterToolCall,
        ResponseFileSearchToolCall,
        ResponseFunctionWebSearch,
    )
    from openai.types.responses.mcp_tool_call_error import McpToolExecutionError
    from openai.types.responses.response_file_search_tool_call import Result
    from openai.types.responses.response_function_web_search import ActionSearch
    from openai.types.responses.response_output_item import ImageGenerationCall, McpCall

    from tests.support.openai_model import Items

    hosted = Items(
        ResponseFileSearchToolCall(
            id="fs_1",
            type="file_search_call",
            status="completed",
            queries=["returns policy"],
            results=[Result(filename="policy.pdf", score=0.9)],
        ),
        ResponseFunctionWebSearch(
            id="ws_1",
            type="web_search_call",
            status="completed",
            action=ActionSearch(type="search", query="carrier delays"),
        ),
        ResponseCodeInterpreterToolCall(
            id="ci_1",
            type="code_interpreter_call",
            status="completed",
            code="print(2 + 2)",
            container_id="c1",
            outputs=[],
        ),
        ImageGenerationCall(
            id="ig_1", type="image_generation_call", status="completed", result="aGVsbG8="
        ),
        McpCall(
            id="mcp_1",
            type="mcp_call",
            name="find_order",
            server_label="crm",
            arguments='{"order": "o3"}',
            error=McpToolExecutionError(type="mcp_tool_execution_error", content="refused"),
        ),
    )
    model = ScriptedModel([hosted, "Here is what I found."])
    agent = memory_harness.wrap(Agent(name="research", model=model), id="research")
    events = [e async for e in agent.stream("look it up", user="u1")]
    await memory_harness.writes.drain()
    recorded = {c.body["tool"]: c.body for c in memory_service.calls if c.name == "record_tool"}
    assert set(recorded) == {
        "file_search",
        "web_search",
        "code_interpreter",
        "image_generation",
        "find_order",
    }
    assert recorded["file_search"]["args"] == {"queries": ["returns policy"]}
    assert recorded["web_search"]["args"]["query"] == "carrier delays"
    assert recorded["code_interpreter"]["args"] == {"code": "print(2 + 2)"}
    assert "aGVsbG8=" not in json.dumps(recorded["image_generation"])  # never the bytes
    assert recorded["find_order"]["status"] == "error"
    assert recorded["find_order"]["output"]["content"] == "refused"
    assert recorded["find_order"]["args"] == {"order": "o3"}
    assert all(r["latency_ms"] is not None for r in recorded.values())
    results = [e.data["tool"] for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert sorted(results) == sorted(recorded)


@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_a_call_repeated_in_one_reply_runs_once_a_harness_tool_only(
    harness: Harness,
) -> None:
    """The SDK runs a reply's calls; a harness tool runs a call the reply repeats once, and
    answers each repeat with where its result is — the agent's own tool runs every call the
    reply makes, as the SDK runs it."""
    asked: list[str] = []

    @function_tool
    def eta(order: str) -> str:
        asked.append(order)
        return "tomorrow"

    calls: list[Any] = [("ship", {"order": "o1"}), ("eta", {"order": "o1"})] * 2
    model = ScriptedModel([calls, "shipped, arriving tomorrow"])
    target = Agent(name="shipper", model=model, tools=[eta])
    wrapped = declaring(harness, eta="read").wrap(target, id="shipper")
    agent = arm(wrapped, [tool(ship.fn, side_effects="write")])
    result = await agent.run("ship o1", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert done == ["o1"] and asked == ["o1", "o1"]
    outputs = [
        (i["call_id"], i["output"])
        for i in model.inputs[-1]
        if isinstance(i, dict) and i.get("type") == "function_call_output"
    ]
    assert outputs == [
        ("call_1", "shipped o1"),
        ("call_1_1", "tomorrow"),
        ("call_1_2", SAME_CALL.format(first="call_1")),
        ("call_1_3", "tomorrow"),
    ]


@tool(side_effects="read")
def look(topic: str) -> str:
    """Facts about a topic."""
    return f"facts about {topic}"


async def test_at_its_turn_limit_a_run_answers_once_more_without_tools(
    harness: Harness,
) -> None:
    """``max_turns`` reached: the SDK stops the run after a reply that called tools, so it has
    no answer yet, and its own ``error_handlers["max_turns"]`` asks the model once more —
    told the limit is reached (``budget.LIMIT``, as ``ReAct``'s step limit tells it), offered
    no tool, given the same instructions — and that reply is the answer. The run ends
    ``PARTIAL``, its warnings a ``step_limit`` one, as Claude's and Kimi's limits say theirs
    (an app or a bench tells a run its agent's own limit stopped alike on every adapter), then
    the budget's (the turn limit is the run's budget of turns)."""
    turns: list[Any] = [
        [("look", {"topic": "t0"})],
        ("look", {"topic": "t1"}),
        ("look", {"topic": "t2"}),
    ]
    model = ScriptedModel([*turns, "what I found"])
    target = Agent(name="looper", instructions="Look.", model=model)
    agent = arm(harness.wrap(target, id="turns", framework_options={"max_turns": 3}), [look])
    events = [e async for e in agent.stream("x", user="u")]
    assert events[-1].type is RunEventType.RUN_FINISHED and events[-1].outcome is RunOutcome.PARTIAL
    assert len(model.inputs) == 4 and model.bare  # the SDK's three turns, then one answering
    assert model.system[-1] == model.system[-2]
    assert model.inputs[-1][-1] == {"role": "user", "content": budget.LIMIT.format(limit=3)}
    assert model.outputs() == [f"facts about t{n}" for n in range(3)]  # all it did, read
    assert events[-1].data["result"] == "what I found"
    assert events[-1].data["spent"]["model_calls"] == 4  # the closing call counted
    warned = [e.data for e in events if e.type is RunEventType.CUSTOM and e.data.get("code")]
    assert [w["code"] for w in warned[-2:]] == ["step_limit", "budget"], warned
    assert all("max_turns=3" in w["message"] for w in warned[-2:]), warned
    model.turns[:] = [("look", {"topic": "t3"}), "done"]
    result = await agent.run("x", user="u", framework_options={"max_turns": 1})
    assert result.status is RunStatus.PARTIAL and result.answer == "done"
    assert result.error is not None and result.error.code == budget.BUDGET_EXCEEDED


async def test_a_run_whose_budget_is_spent_makes_no_closing_call_at_its_turn_limit() -> None:
    """A run whose budget is spent when it reaches its ``max_turns`` is not asked once more:
    it ends ``PARTIAL`` as the SDK left it, its error the budget's."""
    model = ScriptedModel(
        [("look", {"topic": "a"}), ("look", {"topic": "b"}), "never asked"],
        usage=Usage(input_tokens=50, output_tokens=10),
    )
    async with Harness(config=Settings()) as h:
        agent = h.wrap(
            Agent(name="looper", instructions="Look.", model=model),
            id="spent",
            budget=Budget(max_tokens=10),
            framework_options={"max_turns": 2},
        )
        result = await arm(agent, [look]).run("x", user="u")
    assert result.status is RunStatus.PARTIAL and result.answer is None
    assert result.error is not None and result.error.code == budget.BUDGET_EXCEEDED
    assert len(model.inputs) == 2 and model.turns == ["never asked"]


async def test_a_streamed_run_whose_budget_is_spent_ends_at_its_turn_limit_unasked() -> None:
    """Streamed, a run whose budget is spent at its ``max_turns`` ends as the run awaited does:
    no call more, ``PARTIAL``."""
    model = ScriptedModel([("look", {"topic": "a"}), ("look", {"topic": "b"}), "never asked"])
    async with Harness(config=Settings()) as h:
        agent = h.wrap(
            Agent(name="looper", instructions="Look.", model=model),
            id="spent-streamed",
            budget=Budget(max_tool_calls=1),
            framework_options={"max_turns": 2},
        )
        events = [e async for e in arm(agent, [look]).stream("x", user="u")]
    done = events[-1]
    assert done.type is RunEventType.RUN_FINISHED and done.outcome is RunOutcome.PARTIAL
    assert done.data["result"] is None, done.data
    assert len(model.inputs) == 2 and model.turns == ["never asked"]


@pytest.mark.host_execution  # the SandboxAgent's shell runs on this machine
async def test_a_sandbox_agent_at_its_turn_limit_answers_with_its_sandboxs_instructions(
    harness: Harness,
) -> None:
    """A ``SandboxAgent``'s closing call is given the instructions its sandbox made for its
    last call (the SDK's base prompt and its capabilities'), offered no tool."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    model = ScriptedModel([("exec_command", {"cmd": "echo hi"}), "it said hi"])
    target = SandboxAgent(name="box", model=model, capabilities=[Shell()])
    box = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    options = {"run_config": box, "max_turns": 1}
    agent = declaring(harness, exec_command="read").wrap(
        target, id="box", framework_options=options
    )
    result = await agent.run("say hi", user="u")
    assert result.status is RunStatus.PARTIAL and result.answer == "it said hi"
    assert model.tools[0] and model.bare and model.system[-1] == model.system[0]
    assert "exec_command" in str(model.system[-1])


async def test_a_turn_limit_keeps_the_last_thing_the_model_said_and_a_teams_handler(
    harness: Harness,
) -> None:
    """A closing reply that still calls a tool is not run: the run ends at its limit with the
    last thing its model said. A team's own ``error_handlers["max_turns"]`` answers it, as in
    the SDK, with no call of the harness's."""
    from agents import ModelResponse, Usage
    from openai.types.responses import ResponseFunctionToolCall

    class Says(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            found = await super().get_response(*args, **kwargs)
            note = await super().get_response(*args, **kwargs)  # a message beside its call
            self.inputs.pop()
            return ModelResponse(
                output=[*note.output, *found.output], usage=Usage(), response_id=None
            )

    call = ("look", {"topic": "a"})
    model = Says([call, "looking at a", call, "looking again", call, "still looking"])
    target = Agent(name="looper", instructions="Look.", model=model)
    agent = arm(harness.wrap(target, id="said", framework_options={"max_turns": 2}), [look])
    result = await agent.run("x", user="u")
    assert result.status is RunStatus.PARTIAL and result.answer == "looking again"
    assert len(model.inputs) == 3 and model.bare
    assert isinstance(ResponseFunctionToolCall, type)

    model = ScriptedModel([("look", {"topic": f"t{n}"}) for n in range(5)])
    target = Agent(name="looper", instructions="Look.", model=model)
    theirs = {"max_turns": lambda given: "ours, not the harness's"}
    agent = arm(
        harness.wrap(
            target, id="own", framework_options={"max_turns": 2, "error_handlers": theirs}
        ),
        [look],
    )
    result = await agent.run("x", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "ours, not the harness's"
    assert len(model.inputs) == 2


@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_a_tool_the_model_made_up_is_an_error_it_reads_and_the_run_goes_on(
    harness: Harness,
) -> None:
    """A call to a tool that does not exist is answered, as on every other adapter, by the
    SDK's own ``tool_not_found_behavior="return_error_to_model"`` — not a ``ModelBehaviorError``
    that ends the run (ADV-8)."""
    model = ScriptedModel([("ship_all", {"order": "o1"}), ("ship", {"order": "o1"}), "shipped"])
    target = Agent(name="shipper", instructions="You ship orders.", model=model)
    agent = arm(harness.wrap(target, id="shipper"), [tool(ship.fn, side_effects="write")])
    result = await agent.run("ship o1", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == "shipped" and done == ["o1"]
    told = json.dumps(model.inputs[1], default=str)
    assert "Tool 'ship_all' not found" in told, told[-400:]


async def test_a_streamed_chat_completions_run_asks_for_its_usage_so_a_budget_trips() -> None:
    """H16: a run the harness streams (the chat surface's) on a Chat Completions endpoint that
    is not OpenAI's own: the SDK asks such an endpoint for no usage on a stream, so every reply
    counted 0 tokens and no token budget tripped. The harness asks for it (``include_usage``)."""
    import httpx2
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
    from openai import AsyncOpenAI

    from tests.support.models import BASE_URL, Script, _streamed

    script = Script([("ship", {"order": "o1"}), "done"])
    asked: list[Any] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        asked.append(body.get("stream_options"))
        reply = script.reply(body)
        if not body.get("stream"):
            return httpx2.Response(200, json=reply)
        if not (body.get("stream_options") or {}).get("include_usage"):
            reply = {**reply, "usage": None}  # as an endpoint does: no usage unless asked
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=_streamed(reply)
        )

    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key="scripted",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
    )
    model = OpenAIChatCompletionsModel(model="scripted", openai_client=client)
    async with Harness(config=Settings()) as h:
        agent = arm(
            h.wrap(Agent(name="s", model=model), id="s", budget=Budget(max_tokens=10)), [ship]
        )
        events = [e async for e in agent.stream("ship o1", user="u1")]
    assert asked and all(a == {"include_usage": True} for a in asked if a is not None), asked
    finished = events[-1]
    assert finished.data["spent"]["tokens"] > 0, finished.data  # counted: was 0
    assert finished.outcome is not RunOutcome.SUCCESS, finished  # its budget tripped
