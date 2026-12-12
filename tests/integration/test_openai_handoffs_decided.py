"""An OpenAI agent's handoff goes through the decision point as a tool call does (finding H4):
the run's ``before_tool`` and ``after_tool`` hooks, the catalog's rules, a person when it asks,
the budget, and a step on the run's trajectory naming the handoff's shape — for every shape a
handoff takes (an ``Agent``, ``handoff(agent)``, a ``Handoff`` built by hand) and for a
``SandboxAgent``. The SDK has no way for a handoff's own invoke to say "not this one" to the
model (whatever it raises ends the run; returning the agent that handed off makes a handoff to
itself — its input filter, nested history and handoff hooks run as for one), so a handoff that
is not to happen ends the run with ``POLICY_DENIED`` (pinned, docs/frameworks)."""

from __future__ import annotations

import dataclasses
from typing import Any, Final

import pytest
from agents import Agent, Handoff, function_tool, handoff
from pydantic import BaseModel

from tests.support.arm import declaring
from tests.support.openai_model import ScriptedModel
from trellis import Budget, Deny, Harness, Hooks, Rewrite, Runtime
from trellis.contracts import RunStatus, ToolCall, ToolOutcome
from trellis.harness import budget
from trellis.harness.tools.bridge import SPEC_DIGEST

ran: list[str] = []


@pytest.fixture(autouse=True)
def _reset() -> None:
    ran.clear()


@pytest.fixture
def h(harness: Harness) -> Harness:
    """The harness, its catalog saying ``refund`` only reads (asked about otherwise)."""
    return declaring(harness, refund="read")


@function_tool
def refund(order: str) -> str:
    """Refund an order."""
    ran.append(order)
    return f"refunded {order}"


class Seen(Hooks):
    """The calls the run's hooks were shown (before and after), and its trajectory at its end;
    ``deny``: the tool whose calls it denies."""

    def __init__(self, deny: str | None = None) -> None:
        self.before: list[str] = []
        self.after: list[str] = []
        self.trajectory: list[tuple[ToolCall, ToolOutcome]] = []
        self.deny = deny

    async def before_tool(self, call: ToolCall) -> Deny | Rewrite | None:
        self.before.append(call.tool)
        return Deny("not to billing") if call.tool == self.deny else None

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
        self.after.append(call.tool)
        return outcome

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.trajectory = list(run.replay.journal.trajectory)


def _by_hand(to: Agent[Any]) -> Handoff[Any, Any]:
    async def invoke(context: Any, input_json: str | None) -> Any:
        return to

    return Handoff(
        tool_name="transfer_to_billing",
        tool_description="Hand to billing.",
        input_json_schema={},
        on_invoke_handoff=invoke,
        agent_name=to.name,
    )


SHAPES = {
    "agent": lambda billing: billing,
    "handoff": handoff,
    "by_hand": _by_hand,
}


def _desk(shape: str, model: ScriptedModel) -> Agent[Any]:
    billing = Agent(name="billing", model=model, tools=[refund])
    return Agent(name="triage", model=model, handoffs=[SHAPES[shape](billing)])


@pytest.mark.parametrize("shape", list(SHAPES))
async def test_a_handoff_is_hooked_and_on_the_runs_trajectory(h: Harness, shape: str) -> None:
    seen = Seen()
    model = ScriptedModel([("transfer_to_billing", {}), ("refund", {"order": "o1"}), "done"])
    agent = h.wrap(_desk(shape, model), id="desk", hooks=[seen])
    result = await agent.run("refund o1", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "done", result.error
    assert ran == ["o1"]
    assert seen.before == ["transfer_to_billing", "refund"], seen.before
    assert seen.after == ["transfer_to_billing", "refund"], seen.after
    [(call, outcome)] = [(c, o) for c, o in seen.trajectory if c.tool == "transfer_to_billing"]
    assert outcome.ok and isinstance(call.model_dump().get(SPEC_DIGEST), str), call


@pytest.mark.parametrize("shape", list(SHAPES))
async def test_a_handoff_a_hook_denies_ends_the_run_typed(h: Harness, shape: str) -> None:
    """Pinned: the SDK cannot tell its model a handoff was refused, so the run ends
    ``POLICY_DENIED``; the agent handed off to never runs."""
    model = ScriptedModel([("transfer_to_billing", {}), ("refund", {"order": "o1"}), "done"])
    agent = h.wrap(_desk(shape, model), id="desk", hooks=[Seen(deny="transfer_to_billing")])
    result = await agent.run("refund o1", user="u1")
    assert result.status is RunStatus.ERROR, result.status
    assert result.error is not None and result.error.code == "POLICY_DENIED", result.error
    assert "not to billing" in result.error.message
    assert ran == [] and len(model.inputs) == 1  # billing's model was never called


#: A run that paused on its handoff: the resume runs the agents again from the input (a
#: handoff has no gate of the SDK's to hold it at), its model handing off again.
AGAIN: Final[list[Any]] = [
    ("transfer_to_billing", {}),
    ("transfer_to_billing", {}),
    ("refund", {"order": "o1"}),
    "done",
]


async def test_a_handoff_the_catalog_asks_about_hands_off_once_approved(harness: Harness) -> None:
    model = ScriptedModel(AGAIN)
    agent = declaring(harness, refund="read", transfer_to_billing="write").wrap(
        _desk("agent", model), id="d"
    )
    paused = await agent.run("refund o1", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    assert paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.tool == "transfer_to_billing" and ran == []
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "done", done.error
    assert ran == ["o1"]


async def test_a_handoff_the_approver_rejects_ends_the_run_typed(harness: Harness) -> None:
    model = ScriptedModel(AGAIN)
    agent = declaring(harness, refund="read", transfer_to_billing="write").wrap(
        _desk("agent", model), id="d"
    )
    paused = await agent.run("refund o1", user="u1")
    assert paused.interrupt is not None, paused.error
    done = await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="u1")
    assert done.status is RunStatus.ERROR, done.status
    assert done.error is not None and done.error.code == "POLICY_DENIED", done.error
    assert ran == []


async def test_a_handoff_past_the_budget_ends_the_run_typed(h: Harness) -> None:
    """Pinned: the model cannot read the refusal (as for a denial), so the run ends
    ``POLICY_DENIED`` saying the budget is spent, not ``PARTIAL`` with an answer."""
    model = ScriptedModel(
        [("transfer_to_billing", {}), ("refund", {"order": "o1"}), "done"], ids="b"
    )
    billing = Agent(name="billing", model=model, tools=[refund])
    agent = h.wrap(
        Agent(name="triage", model=model, handoffs=[billing]),
        id="desk",
        budget=Budget(max_tool_calls=0),
    )
    result = await agent.run("refund o1", user="u1")
    assert result.status is RunStatus.ERROR, (result.status, result.error)
    assert result.error is not None and result.error.code == "POLICY_DENIED", result.error
    assert budget.SPENT in result.error.message
    assert ran == [] and len(model.inputs) == 1


async def test_your_agents_handoffs_are_not_changed(h: Harness) -> None:
    model = ScriptedModel([("transfer_to_billing", {}), ("refund", {"order": "o1"}), "done"])
    made = handoff(Agent(name="billing", model=model, tools=[refund]))
    billing = Agent(name="billing2", model=model)
    triage = Agent(name="triage", model=model, handoffs=[made, billing])
    before = dataclasses.replace(made)
    await h.wrap(triage, id="desk").run("refund o1", user="u1")
    assert triage.handoffs == [made, billing]
    assert made.on_invoke_handoff is before.on_invoke_handoff


async def test_a_sandbox_agents_handoff_is_hooked(h: Harness) -> None:
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    seen = Seen(deny="transfer_to_billing")
    model = ScriptedModel([("transfer_to_billing", {}), ("refund", {"order": "o1"}), "done"])
    billing = Agent(name="billing", model=model, tools=[refund])
    target = SandboxAgent(name="box", instructions="Work.", model=model, handoffs=[billing])
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    agent = h.wrap(target, id="box", hooks=[seen], framework_options={"run_config": config})
    result = await agent.run("refund o1", user="u1")
    assert seen.before == ["transfer_to_billing"], seen.before
    assert result.error is not None and result.error.code == "POLICY_DENIED", result.error
    assert ran == []


class Why(BaseModel):
    reason: str = ""


async def _noted(context: Any, data: Why) -> None:
    """A typed handoff's own hook: what its model wrote, as its input check reads it."""


def _typed(to: Agent[Any], strict: bool) -> Handoff[Any, Any]:
    typed = handoff(to, on_handoff=_noted, input_type=Why)
    loose = {"input_json_schema": Why.model_json_schema(), "strict_json_schema": False}
    return typed if strict else dataclasses.replace(typed, **loose)  # its field not required


#: What a model writes as a handoff's arguments that is not a JSON object.
NOT_OBJECTS: Final[list[str]] = ["not json", "[1]"]


@pytest.mark.parametrize("written", NOT_OBJECTS)
@pytest.mark.parametrize("shape", list(SHAPES))
async def test_a_handoff_whose_arguments_are_no_object_is_decided_all_the_same(
    h: Harness, shape: str, written: str
) -> None:
    """A handoff whose arguments are not a JSON object goes through the decision point as any
    does, as a handoff of none: a hook that denies it ends the run; the agent never runs."""
    seen = Seen(deny="transfer_to_billing")
    model = ScriptedModel([("transfer_to_billing", written), ("refund", {"order": "o1"}), "done"])
    agent = h.wrap(_desk(shape, model), id="desk", hooks=[seen])
    result = await agent.run("refund o1", user="u1")
    assert seen.before == ["transfer_to_billing"], seen.before
    assert result.error is not None and result.error.code == "POLICY_DENIED", result.error
    assert ran == []


@pytest.mark.parametrize("written", NOT_OBJECTS)
@pytest.mark.parametrize("shape", list(SHAPES))
async def test_an_untyped_handoff_whose_arguments_are_no_object_hands_off_as_the_sdks(
    h: Harness, shape: str, written: str
) -> None:
    """An untyped handoff ignores its arguments, the SDK's alone as the run's: it hands off,
    decided on and on the run's trajectory as a handoff of none."""
    from agents import Runner

    script = [("transfer_to_billing", written), ("refund", {"order": "o1"}), "done"]
    bare = await Runner.run(_desk(shape, ScriptedModel(script)), "refund o1")
    assert (bare.last_agent.name, bare.final_output, ran) == ("billing", "done", ["o1"])
    ran.clear()
    seen = Seen()
    agent = h.wrap(_desk(shape, ScriptedModel(script)), id="desk", hooks=[seen])
    result = await agent.run("refund o1", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "done", result.error
    assert ran == ["o1"] and seen.before == ["transfer_to_billing", "refund"], seen.before
    [call] = [c for c, _ in seen.trajectory if c.tool == "transfer_to_billing"]
    assert call.args == {}, call


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "loose"])
@pytest.mark.parametrize("written", NOT_OBJECTS)
async def test_a_typed_handoff_whose_arguments_are_no_object_is_not_made_as_the_sdks(
    h: Harness, written: str, strict: bool
) -> None:
    """A typed handoff whose arguments are not a JSON object is not made, as the SDK's alone
    is not: decided on as a handoff of none, its schema's required fields refuse it (``strict``:
    each of its fields is required) as they refuse an object without them; else its own input
    check reads what its model wrote and fails the run as it fails the SDK's — never handed off
    on defaults."""
    from agents import Runner
    from agents.exceptions import ModelBehaviorError

    script = [("transfer_to_billing", written), ("refund", {"order": "o1"}), "done"]
    model = ScriptedModel(script)
    billing = Agent(name="billing", model=model, tools=[refund])
    with pytest.raises(ModelBehaviorError) as bare:
        triage = Agent(name="triage", model=model, handoffs=[_typed(billing, strict)])
        await Runner.run(triage, "refund o1")
    seen = Seen()
    model = ScriptedModel(script)
    billing = Agent(name="billing", model=model, tools=[refund])
    triage = Agent(name="triage", model=model, handoffs=[_typed(billing, strict)])
    result = await h.wrap(triage, id="desk", hooks=[seen]).run("refund o1", user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None, result
    said = "missing required argument(s): reason" if strict else str(bare.value)
    assert said in result.error.message, (bare.value, result.error)
    # a call whose arguments do not fit is refused before the hooks are shown it
    assert seen.before == ([] if strict else ["transfer_to_billing"]), seen.before
    assert ran == []
