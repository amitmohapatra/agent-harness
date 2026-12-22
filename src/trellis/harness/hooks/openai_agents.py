"""What the harness watches of an OpenAI Agents SDK run's model calls, through the SDK's own
``RunHooks``: a wrapped agent's runs get it from the harness (``Runner.run(...,
hooks=ModelHooks(...))``). The SDK takes one ``RunHooks`` for a run, so the run's own (the
``hooks=`` framework option) are called from it, each event before the harness reads it; a model
call is the SDK's own, observed with them or with your agent's own ``AgentHooks``
(``Agent(hooks=...)``: ``on_llm_start``, ``on_llm_end``). In a run, every
reply's usage counts toward the run's budget (``budget.py``), every call is watched for a stall from
its start to its reply (``Runtime.model_started``: the provider's hosted tools run inside it), and
the hosted tool calls a reply carries — file search, web search, code interpreter, image generation,
a hosted MCP server's tools — are recorded as the run's tool calls, with the step's duration
(``tools.bridge.observed``), and its function calls repeating an earlier one of it (the same tool,
the same arguments) are kept for the harness's tools to answer without running them
(``Runtime.repeats``: ``tools.convert.openai_agents``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from agents import Agent, ComputerTool, RunContextWrapper, RunHooks
from agents.items import ModelResponse
from openai.types.responses import ResponseFunctionToolCall

from trellis.harness import budget
from trellis.harness.runtime import current
from trellis.harness.tools import bridge
from trellis.harness.tools.base import arguments_of


class ModelHooks(RunHooks[Any]):
    """Around every model call of a harness run of the SDK: the stall watch, the hosted tool
    calls recorded, the usage counted toward the run's budget. ``theirs``: the run's own
    ``RunHooks``, called with every event the SDK reports (its agents starting and ending,
    its handoffs, its tool calls, its model calls), as ``Runner.run(hooks=theirs)`` calls
    them. ``ended``: told what each agent answered with as it ends."""

    def __init__(
        self, theirs: RunHooks[Any] | None = None, ended: Callable[[Any], None] = lambda _: None
    ) -> None:
        self._ended = ended
        #: the model each agent of the run is calling, by its name, and when the call began
        self._calls: dict[str, tuple[str | None, float]] = {}
        self._theirs = theirs if theirs is not None else RunHooks()

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        await self._theirs.on_agent_start(context, agent)

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        self._ended(output)
        await self._theirs.on_agent_end(context, agent, output)

    async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        await self._theirs.on_handoff(context, from_agent, to_agent)

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        _stopped()
        runtime = current()
        if runtime is not None and isinstance(tool, ComputerTool):
            from trellis.harness.tools.convert.openai_local import computer_started  # noqa: PLC0415

            computer_started(runtime)  # its actions: one decision
        await self._theirs.on_tool_start(context, agent, tool)

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
        _stopped()
        await self._theirs.on_tool_end(context, agent, tool, result)

    async def on_llm_start(
        self,
        context: RunContextWrapper[Any],
        agent: Agent[Any],
        system_prompt: str | None,
        input_items: list[Any],
    ) -> None:
        _stopped()
        await self._theirs.on_llm_start(context, agent, system_prompt, input_items)
        model = agent.model if isinstance(agent.model, str) else None
        self._calls[agent.name] = (model, time.time())
        runtime = current()
        if runtime is not None:
            runtime.model_started(_step(agent))

    async def on_llm_end(
        self, context: RunContextWrapper[Any], agent: Agent[Any], response: ModelResponse
    ) -> None:
        await self._theirs.on_llm_end(context, agent, response)
        model, started = self._calls.pop(agent.name)
        runtime = current()
        if runtime is not None:  # what the run spent (``budget.py``)
            runtime.model_ended(_step(agent))
            from trellis.harness.tools.convert.openai_local import computer_replied  # noqa: PLC0415

            computer_replied(runtime, response.output)
            from trellis.harness.adapters.openai_agents import hosted_calls  # noqa: PLC0415

            await hosted_calls(runtime, response.output, started=started)
            self.replied(runtime, model, response)

    def replied(self, runtime: Any, model: str | None, response: ModelResponse) -> None:
        """The run's model replied: its usage counted toward the run's budget, its function
        calls kept for the harness's tools to answer the reply's repeats."""
        runtime.repeats = _repeats(response.output)
        counted(runtime, model, response.usage, getattr(response, "raw_usage", None))


class ChildModelHooks(ModelHooks):
    """Around every model call of an agent tool's child run (``Agent.as_tool``): the stall
    watch and the hosted tool calls, as the run's — its usage is counted by the agent tool's
    helper (from what the SDK adds to the calling run's), and the repeats the harness's tools
    answer are the calling reply's."""

    def replied(self, runtime: Any, model: str | None, response: ModelResponse) -> None:
        """Nothing: counted by its helper."""


def counted(runtime: Any, model: str | None, usage: Any, raw: Any = None) -> None:
    """A reply's ``usage`` (of ``model``, when named) counted toward the run's budget: its
    tokens always, and its cost where the gateway gave one in the provider's own usage, which
    the SDK keeps as ``ModelResponse.raw_usage`` when the run's model settings say
    ``preserve_raw_usage=True`` (Bifrost's ``usage.cost.total_cost``: ``budget.gateway_cost``);
    no pricing of the harness's own."""
    details = getattr(usage, "input_tokens_details", None)
    cost = budget.gateway_cost({"token_usage": raw}) if isinstance(raw, dict) else None
    budget.reported(
        runtime,
        model=model,
        cost=cost,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached=int(getattr(details, "cached_tokens", 0) or 0),
    )


def _stopped() -> None:
    """The run stops here when a call of a tool the SDK runs on this machine paused it inside
    the SDK's own ``try`` (``tools.convert.openai_local.paused_inside``): the pause is raised
    out of the SDK's run before its next step."""
    from trellis.harness.tools.convert.openai_local import paused_inside  # noqa: PLC0415

    paused = paused_inside(current())
    if paused is not None:
        raise paused


def _step(agent: Agent[Any]) -> str:
    """The key a model call of ``agent`` is watched under (one at a time per agent)."""
    return f"openai_agents:{agent.name}"


def _repeats(items: Sequence[Any]) -> dict[tuple[str, str, str], str]:
    """A reply's function calls repeating an earlier one of it (``tools.bridge.firsts``), by
    what the SDK hands each call's tool: its id, its tool, its arguments as the model wrote
    them (``Runtime.repeats``)."""
    calls = [i for i in items if isinstance(i, ResponseFunctionToolCall)]
    firsts = bridge.firsts((c.call_id, c.name, _parsed(c.arguments)) for c in calls)
    return {
        (c.call_id, c.name, c.arguments): firsts[c.call_id] for c in calls if c.call_id in firsts
    }


def _parsed(text: str) -> Any:
    """A call's arguments as an object (the same in any key order), or as written when they are
    not one."""
    args = arguments_of(text)
    return text if isinstance(args, str) else args
