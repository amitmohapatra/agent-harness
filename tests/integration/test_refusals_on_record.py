"""Every call the decision point refuses is on the run's record, on every arm: one step of the
trajectory (what evaluators, an audit and the conversation's later turns read) with the tool,
its arguments and an outcome saying it was refused and why (``bridge.REFUSED``: the reason
code) — arguments that do not fit, a tool its server lists no more, a hook's denial — once,
however often a resumed run makes the call again. No model is called."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_every_call_decided import EVERY_ARM, target_of
from tests.integration.test_tools_as_listed import BUILT_WITH, NAMED, Shelf, built
from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm
from trellis import Deny, Harness, Hooks, Rewrite, Runtime, current, tool
from trellis.contracts import RunStatus, ToolCall, ToolOutcome, ToolStatus
from trellis.harness.tools import bridge

pytestmark = pytest.mark.usefixtures("writes_unasked")


class Kept(Hooks):
    """The run's trajectory at its end; ``deny``: deny every call of ``box-lookup``."""

    def __init__(self, deny: bool = False) -> None:
        self.trajectory: list[tuple[ToolCall, ToolOutcome]] = []
        self.deny = deny

    async def before_tool(self, call: ToolCall) -> Deny | Rewrite | None:
        return Deny("not here") if self.deny and call.tool == NAMED else None

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.trajectory = list(run.replay.journal.trajectory)


def refused(kept: Kept) -> list[tuple[ToolCall, ToolOutcome]]:
    return [(c, o) for c, o in kept.trajectory if c.tool.endswith(NAMED)]


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_a_call_whose_arguments_do_not_fit_is_a_step_of_the_trajectory(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    shelf, kept = Shelf(), Kept()
    agent = await built(harness, adapter, tmp_path, shelf, kept)
    shelf.set(lookup=True, q="integer")
    done = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    [(call, outcome)] = refused(kept)
    assert call.args == {"q": "a"} and outcome.status is ToolStatus.ERROR, outcome
    assert outcome.metadata.get(bridge.REFUSED) == bridge.INVALID_ARGUMENTS, outcome
    assert shelf.ran == []


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_a_call_a_hook_denies_is_a_step_of_the_trajectory(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    shelf, kept = Shelf(), Kept(deny=True)
    agent = await built(harness, adapter, tmp_path, shelf, kept)
    done = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    [(call, outcome)] = refused(kept)
    assert call.args == {"q": "a"} and not outcome.ok, outcome
    assert outcome.metadata.get(bridge.REFUSED) == outcome.error_class, outcome
    assert shelf.ran == []


@pytest.mark.parametrize("adapter", BUILT_WITH)
async def test_a_call_of_a_tool_its_server_lists_no_more_is_a_step_of_the_trajectory(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    shelf, kept = Shelf(), Kept()
    agent = await built(harness, adapter, tmp_path, shelf, kept)
    shelf.set(lookup=False)
    done = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    [(_, outcome)] = refused(kept)
    assert outcome.metadata.get(bridge.REFUSED) == "ToolNotFoundError", outcome


@tool(side_effects="read")
async def confirm(order: str) -> Any:
    """Ask the customer to confirm an order."""
    runtime = current()
    assert runtime is not None
    return await runtime.ask(f"Ship {order}?", options=["yes", "no"])


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_refused_call_made_again_after_a_resume_is_one_step(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """A call that does not fit, then a question inside a tool: on the resume an arm that runs
    the step again (the OpenAI Agents SDK's from its input, a graph's tool node) makes the
    refused call again — decided again (not journaled as a call) — and on every arm it is one
    step of the trajectory."""
    seen: list[Any] = []
    plan = [("confirm", {"order": 1}), ("confirm", {"order": "o1"})]
    target, tools = await ARMS[framework](harness, [confirm], tmp_path, plan, seen=seen)
    kept = Kept()
    wrapped = harness.wrap(
        target, id=f"again-{framework}", hooks=[kept], framework_options=options_of(target)
    )
    agent = arm(wrapped, tools)
    paused = await agent.run("check o1", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    if framework in ("openai_agents", "openai-sandbox"):  # run again from its input
        [model] = seen
        assert len(model.inputs) == 5, model.inputs
    steps = [(c.args, o.metadata.get(bridge.REFUSED)) for c, o in kept.trajectory]
    refused = [({"order": 1}, bridge.INVALID_ARGUMENTS)]
    if framework == "kimi":  # Kimi Code checks a call against the tool's schema itself: the
        refused = []  # call that does not fit never reaches the harness (as the CLI 2.8.1 does)
    assert steps == [*refused, ({"order": "o1"}, None)], steps


async def test_the_trajectory_evaluators_read_the_calls_made_not_those_refused() -> None:
    """``called`` and ``tool_sequence`` say what the run did: a refused step is on the
    trajectory, but its call was not made."""
    from trellis.harness.evals import EvalCase, called, tool_sequence

    refused_step = (
        ToolCall(tool="refund", args={"order": "o1"}),
        ToolOutcome(
            tool="refund",
            status=ToolStatus.REJECTED,
            error_class="Denied",
            metadata={bridge.REFUSED: "Denied"},
        ),
    )
    ran = (ToolCall(tool="lookup", args={}), ToolOutcome(tool="lookup"))
    case = EvalCase(input="q", output="a", trajectory=[ran, refused_step])
    assert not (await called("refund")(case)).value  # type: ignore[union-attr]
    assert (await called("lookup")(case)).value  # type: ignore[union-attr]
    assert (await tool_sequence(["lookup"], exact=True)(case)).value  # type: ignore[union-attr]


class DeniesRead(Kept):
    """Denies every call of a CLI's built-in ``Read``."""

    async def before_tool(self, call: ToolCall) -> Deny | Rewrite | None:
        return Deny("not here") if call.tool == "Read" else None


def built_in_denied(kept: Kept) -> list[ToolOutcome]:
    return [o for c, o in kept.trajectory if c.tool == "Read"]


@pytest.mark.host_execution
async def test_a_kimi_built_in_a_hook_denies_is_a_step_of_the_trajectory(tmp_path: Path) -> None:
    """A framework's own call refused at the decision point (``bridge.permitted``)."""
    from tests.integration.test_acp import fake
    from tests.integration.test_builtins_asked import HERE, read_step

    kept = DeniesRead()
    async with Harness(config=HERE) as h:
        agent = h.wrap(fake(tmp_path, read_step(tmp_path)), id="kimi-denied", hooks=[kept])
        done = await agent.run("read a.txt", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    [outcome] = built_in_denied(kept)
    assert outcome.metadata.get(bridge.REFUSED) == "Denied", outcome


@pytest.mark.host_execution
async def test_a_claude_built_in_a_hook_denies_is_a_step_of_the_trajectory(
    tmp_path: Path,
) -> None:
    import json

    from claude_agent_sdk import ClaudeAgentOptions

    from tests.integration.test_builtins_asked import HERE
    from tests.support.adapters import CLI

    (tmp_path / "a.txt").write_text("alpha")
    steps = [{"builtin": "Read", "args": {"file_path": str(tmp_path / "a.txt")}}]
    env = {
        "FAKE_CLAUDE_SCRIPT": json.dumps([*steps, {"text": "Done."}]),
        "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
        "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
    }
    kept = DeniesRead()
    async with Harness(config=HERE) as h:
        options = ClaudeAgentOptions(cli_path=CLI, cwd=str(tmp_path), env=env)
        done = await h.wrap(options, id="claude-denied", hooks=[kept]).run("read a.txt", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    [outcome] = built_in_denied(kept)
    assert outcome.metadata.get(bridge.REFUSED) == "Denied", outcome


async def test_an_openai_call_governance_asked_about_rejected_on_another_harness_is_on_record(
    harness: Harness, tmp_path: Path
) -> None:
    """An OpenAI agent's call governance asks about, rejected on the resume by another
    harness on the same run store (another worker): the SDK makes the call and the bridge
    refuses it from the journaled answer — nothing runs, one refused step, the model reading
    the harness's rejection (a rejection is never remembered beyond its call: the contracts')."""
    from trellis import Settings

    shelf = Shelf()
    shelf.set(lookup=True, side_effects="destructive")  # governance asks (no risk it knows)
    paused = await (await built(harness, "openai", tmp_path, shelf)).run(
        "look it up", user="u", thread="t", run_timeout=30
    )
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    kept = Kept()
    async with Harness(config=Settings(), runs=harness.runs) as other:
        agent = await built(other, "openai", tmp_path / "other", shelf, kept)
        done = await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert shelf.ran == []
    steps = [o.metadata.get(bridge.REFUSED) for _, o in refused(kept)]
    assert steps == ["ApprovalRejected"], steps


def rejected_steps(kept: Kept, tool: str) -> list[ToolOutcome]:
    return [o for c, o in kept.trajectory if c.tool == tool and bridge.REFUSED in o.metadata]


async def _rejected_once(harness: Harness, agent: Any, kept: Kept) -> None:
    """``agent`` pauses on its ``refund`` call; the person rejects it, saying why: nothing
    runs, and the run's record holds one refused step, with their reason."""
    from tests.integration.test_acp import refunds

    paused = await agent.run("refund o3", user="u1")
    assert paused.interrupt is not None, paused
    done = await agent.resume(
        paused.interrupt.interrupt_id, "reject", reviewer="u1", comment="not this one"
    )
    assert done.status is RunStatus.SUCCESS, done
    assert refunds == []
    [outcome] = rejected_steps(kept, "refund")
    assert outcome.metadata[bridge.REFUSED] == "ApprovalRejected", outcome
    assert "not this one" in str(outcome.output), outcome


@pytest.mark.parametrize("journal", ["now", "older"])
async def test_a_call_rejected_that_its_session_is_told_of_and_not_made_again_is_on_record(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str
) -> None:
    """A harness tool's call a person rejected, its rejection applied as the ACP agent's
    session resumes (told it will not run, the agent does not make it again: the decision
    point never sees it again): one refused step all the same — also resumed from a journal
    from before its pause said which occurrence of the call it was (``older``: its pause is kept
    without it, as ``Journal.dump`` leaves a ``None`` out, and read back so)."""
    from tests.integration.test_acp import fake, refund, refunds
    from trellis.harness.journal import Replay

    if journal == "older":
        monkeypatch.setattr(Replay, "content_occurrence", lambda self: None)
    refunds.clear()
    script = [{"tool": "refund", "args": {"order": "o3"}}, {"text": "said: {last}"}]
    kept = Kept()
    agent = arm(harness.wrap(fake(tmp_path, script), id="refund-told", hooks=[kept]), [refund])
    await _rejected_once(harness, agent, kept)


@pytest.mark.parametrize("calls", [1, 2], ids=["one", "after-an-approved-one"])
async def test_a_call_rejected_that_its_session_makes_again_all_the_same_is_on_record_once(
    harness: Harness, tmp_path: Path, calls: int
) -> None:
    """Claude Code resumed without its live session is told the call will not run, and makes
    it again all the same: the decision point refuses it from the person's answer — one
    refused step, not two (the mark of the call's occurrence it paused on; after an identical
    call approved before it, its own: the second)."""
    from tests.integration.test_acp import refund, refunds

    refunds.clear()
    kept = Kept()
    plan = [("refund", {"order": "o3"})] * calls
    target, tools = await BUILDERS["claude_agent_sdk"](harness, [refund], tmp_path, plan)
    agent = arm(harness.wrap(target, id="refund-again", hooks=[kept]), tools)
    if calls == 1:
        await _rejected_once(harness, agent, kept)
        return
    paused = await agent.run("refund o3 twice", user="u1")
    assert paused.interrupt is not None, paused
    again = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert again.interrupt is not None, again
    done = await agent.resume(again.interrupt.interrupt_id, "reject", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done
    assert refunds == ["o3"]
    assert len(rejected_steps(kept, "refund")) == 1, kept.trajectory


@tool(side_effects="read")
def breaks(q: str) -> str:
    """Look a thing up (it fails)."""
    raise RuntimeError(f"the ledger is down for {q}")


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_a_tool_that_raises_is_an_error_step_the_run_goes_on_from(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """A harness tool that raises: the call is one step whose outcome is the error, named by
    its class — the model reads it and the run goes on to its answer, on every arm."""
    kept = Kept()
    plan = [("breaks", {"q": "a"})]
    target = await target_of(harness, adapter, tmp_path, plan, [breaks])
    wrapped = harness.wrap(
        target, id=f"raises-{adapter}", hooks=[kept], framework_options=options_of(target)
    )
    done = await arm(wrapped, [breaks]).run("look it up", user="u", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    [outcome] = [o for c, o in kept.trajectory if c.tool.endswith("breaks")]
    assert outcome.status is ToolStatus.ERROR and outcome.error_class == "RuntimeError", outcome
    assert bridge.REFUSED not in outcome.metadata, outcome
