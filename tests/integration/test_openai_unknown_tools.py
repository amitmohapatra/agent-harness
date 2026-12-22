"""Every call to a tool the model was not given is an error the model reads, and the run goes on
(``RunConfig.tool_not_found_behavior``) — those the OpenAI Agents SDK raises for whatever that
says too: a call named ``apply_patch`` where no agent of the run has the tool (a
``SandboxAgent``'s own prompt tells its model to use it, though its ``Filesystem`` capability is
what gives it), and a custom tool call of any name."""

from __future__ import annotations

import json
from typing import Any

import pytest
from agents import (
    Agent,
    FunctionTool,
    ModelProvider,
    ModelSettings,
    ModelTracing,
    RunConfig,
    function_tool,
)
from agents.sandbox import SandboxAgent
from agents.sandbox.capabilities import Filesystem, Shell
from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseCustomToolCall,
    ResponseOutputItemDoneEvent,
)

from tests.support.openai_model import Items, ScriptedModel
from trellis import Harness
from trellis.contracts import RunOutcome, RunStatus

PATCH = "*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch"


def custom(name: str) -> Items:
    return Items(
        ResponseCustomToolCall(call_id="call_c", input=PATCH, name=name, type="custom_tool_call")
    )


async def _run(agent: Any, how: str) -> tuple[Any, Any]:
    if how == "run":
        done = await agent.run("write a.txt", user="u1")
        return done.status, done.answer if done.error is None else done.error
    events = [e async for e in agent.stream("write a.txt", user="u1")]
    outcome = events[-1].outcome
    status = RunStatus.SUCCESS if outcome is RunOutcome.SUCCESS else outcome
    return status, events[-1].data.get("result")


@pytest.mark.parametrize("how", ["run", "stream"])
@pytest.mark.parametrize(
    "call",
    [("apply_patch", {"input": PATCH}), custom("apply_patch"), custom("grammar")],
    ids=["function", "custom", "custom_other"],
)
async def test_a_call_of_a_tool_the_sdk_raises_for_is_answered(
    harness: Harness, call: Any, how: str
) -> None:
    model = ScriptedModel([call, "wrote it another way"])
    agent = harness.wrap(Agent(name="a", model=model), id="patches")
    assert await _run(agent, how) == (RunStatus.SUCCESS, "wrote it another way")
    told = json.dumps(model.inputs[1], default=str)
    assert "not found" in told and "Add File: a.txt" in told  # its call, and what it reads


async def test_a_sandbox_agent_without_its_filesystem_goes_on_after_apply_patch(
    harness: Harness,
) -> None:
    """The fault: the run ended with ``ModelBehaviorError: Model produced apply_patch call
    without an apply_patch tool`` (2 of 6 real runs)."""
    model = ScriptedModel([("apply_patch", {"input": PATCH}), "wrote it with the shell"])
    target = SandboxAgent(name="box", instructions="Work.", model=model, capabilities=[Shell()])
    options = {"run_config": RunConfig(sandbox=_local())}
    done = await harness.wrap(target, id="box", framework_options=options).run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer == "wrote it with the shell"
    assert not any("apply_patch" in name for name in model.tools[0])  # none was added


def _local() -> Any:
    from agents.sandbox import SandboxRunConfig

    return SandboxRunConfig(client=UnixLocalSandboxClient())


@pytest.mark.host_execution
@pytest.mark.usefixtures("writes_unasked")
async def test_a_sandbox_agent_with_its_filesystem_runs_its_own_apply_patch(
    harness: Harness,
) -> None:
    model = ScriptedModel([custom("apply_patch"), "done"])
    target = SandboxAgent(
        name="box", instructions="Work.", model=model, capabilities=[Shell(), Filesystem()]
    )
    options = {"run_config": RunConfig(sandbox=_local())}
    done = await harness.wrap(target, id="own", framework_options=options).run("go", user="u1")
    assert done.answer == "done", done.error
    assert "apply_patch" in model.tools[0]
    assert all("not found" not in json.dumps(i, default=str) for i in model.inputs)


async def test_the_teams_own_tool_of_the_name_is_called(harness: Harness) -> None:
    ran: list[str] = []

    @function_tool(name_override="apply_patch")
    def patch(input: str) -> str:
        """Apply a patch."""
        ran.append(input)
        return "patched"

    assert isinstance(patch, FunctionTool)
    model = ScriptedModel([("apply_patch", {"input": PATCH}), "done"])
    target = Agent(name="a", model=model, tools=[patch])
    from tests.support.arm import declaring

    agent = declaring(harness, apply_patch="read").wrap(target, id="theirs")
    done = await agent.run("go", user="u1")
    assert done.answer == "done" and ran == [PATCH], done.error


@pytest.mark.parametrize("where", ["provider", "run_config"])
async def test_a_model_the_run_config_gives_is_answered_for_too(
    harness: Harness, where: str
) -> None:
    model = ScriptedModel([("apply_patch", {"input": PATCH}), "ok"])

    class Provider(ModelProvider):
        def get_model(self, model_name: str | None) -> Any:
            return model

    config = (
        RunConfig(model=model) if where == "run_config" else RunConfig(model_provider=Provider())
    )
    target = Agent(name="a", model="named")
    options = {"run_config": config}
    done = await harness.wrap(target, id=where, framework_options=options).run("go", user="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "ok", done.error


async def test_a_run_that_says_a_made_up_tool_ends_it_still_ends(harness: Harness) -> None:
    model = ScriptedModel([("apply_patch", {"input": PATCH}), "never"])
    options = {"run_config": {"tool_not_found_behavior": "raise_error"}}
    agent = harness.wrap(Agent(name="a", model=model), id="raises", framework_options=options)
    done = await agent.run("go", user="u1")
    assert done.status is RunStatus.ERROR and done.error is not None
    assert done.error.code == "ModelBehaviorError"
    assert len(model.inputs) == 1


async def test_the_developers_model_is_left_as_it_was_and_keeps_its_state(
    harness: Harness,
) -> None:
    """The run calls the developer's own model object: what it keeps is kept on it, and the
    object is not changed."""
    model = ScriptedModel(["ok"])
    before = set(vars(model))
    target = Agent(name="a", model=model)
    await harness.wrap(target, id="own-model").run("go", user="u1")
    assert target.model is model and set(vars(model)) == before
    assert model.bare is False and len(model.inputs) == 1


async def test_a_run_with_the_sdks_patch_tool_leaves_its_calls_to_the_sdk(
    harness: Harness,
) -> None:
    """The SDK matches a call named alike (``apply_patch_v2``) to the patch tool it was given:
    left as it is, whatever the tool's own name."""
    from agents import ApplyPatchTool

    from trellis.harness.adapters.openai_sdk import answering

    model = ScriptedModel([("apply_patch_v2", {"input": PATCH}), ("made_up", {})])
    asked = answering(model)
    tool: Any = ApplyPatchTool(editor=None)  # type: ignore[arg-type]
    named = []
    for _ in range(2):
        reply = await asked.get_response(
            None, [], ModelSettings(), [tool], None, [], ModelTracing.DISABLED,
            previous_response_id=None, conversation_id=None, prompt=None,
        )  # fmt: skip
        named.append(reply.output[0].name)  # type: ignore[union-attr]
    assert named == ["apply_patch_v2", "made_up"]


class ItemByItem(ScriptedModel):
    """A backend whose stream gives each item as it is done, and none in its last event."""

    async def stream_response(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        async for event in super().stream_response(*args, **kwargs):
            if isinstance(event, ResponseCompletedEvent):
                for n, item in enumerate(event.response.output):
                    yield ResponseOutputItemDoneEvent(
                        type="response.output_item.done",
                        item=item,
                        output_index=n,
                        sequence_number=n,
                    )
                event.response.output = []
            yield event


async def test_a_call_streamed_item_by_item_is_answered_too(harness: Harness) -> None:
    model = ItemByItem([("apply_patch", {"input": PATCH}), "ok"])
    agent = harness.wrap(Agent(name="a", model=model), id="items")
    assert await _run(agent, "stream") == (RunStatus.SUCCESS, "ok")
    assert "'_apply_patch' not found" in json.dumps(model.inputs[1], default=str)
