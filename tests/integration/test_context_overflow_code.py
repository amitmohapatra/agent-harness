"""A model call its provider refuses as over the model's context window ends the run with one
error code, ``CONTEXT_TOO_LARGE``, whatever framework made the call: each surfaced its own
client's exception name (``AnthropicContextOverflowError``, ``BadRequestError``: the name of any
other 400 too). The chat goes on: its next message is answered."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.exceptions import ContextOverflowError
from openai import BadRequestError
from pydantic import Field

from tests.support.chat_model import ScriptedChatModel
from tests.support.openai_model import ScriptedModel
from trellis import Harness, Runtime
from trellis.contracts import ErrorCategory, RunStatus, ToolError

#: Anthropic's words, as its API and its OpenAI-compatible endpoint both say them.
TOO_LONG = "prompt is too long: 2481882 tokens > 1000000 maximum"
CODE = "CONTEXT_TOO_LARGE"


def refusal(said: str) -> BadRequestError:
    request = httpx.Request("POST", "https://api.model.test/v1/chat/completions")
    answered: Any = httpx.Response(400, request=request, json={"error": {"message": said}})
    return BadRequestError(f"Error code: 400 - {said}", response=answered, body={})


class RefusingChat(ScriptedChatModel):
    """A LangChain model whose provider refuses its first call."""

    refusals: list[Any] = Field(default_factory=list)

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        if self.refusals:
            raise self.refusals.pop()
        return await super()._agenerate(*args, **kwargs)


class RefusingModel(ScriptedModel):
    """An OpenAI Agents SDK model whose provider refuses its first call."""

    refusals: list[Any]

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        if self.refusals:
            raise self.refusals.pop()
        return await super().get_response(*args, **kwargs)


def target_of(kind: str, tmp_path: Path) -> Any:
    if kind == "openai_agents":
        from agents import Agent

        model = RefusingModel(["still here"])
        model.refusals = [refusal(TOO_LONG)]
        return Agent(name="a", model=model)
    if kind == "claude":
        from tests.integration.test_claude import options

        return options(tmp_path, [{"api_error": f"API Error: 400 {TOO_LONG}"}])
    if kind == "kimi":
        from tests.integration.test_acp import fake

        error = {"code": "provider.api_error", "message": f"400 {TOO_LONG}"}
        return fake(tmp_path, [{"turn_fails": error}, {"text": "still here"}])
    if kind == "function":
        refusals = [refusal(TOO_LONG)]

        async def answer(input: str, agent: Runtime) -> str:
            if refusals:
                raise refusals.pop()
            return "still here"

        return answer
    error = ContextOverflowError(TOO_LONG) if kind == "langgraph_typed" else refusal(TOO_LONG)
    return create_agent(RefusingChat(turns=["still here"], refusals=[error]))


@pytest.mark.parametrize(
    "kind", ["langgraph", "langgraph_typed", "openai_agents", "claude", "kimi", "function"]
)
async def test_a_request_over_the_window_has_one_code_on_every_framework(
    harness: Harness, tmp_path: Path, kind: str
) -> None:
    agent = harness.wrap(target_of(kind, tmp_path), id=f"over-{kind}")
    failed = await agent.run("a very long message", user="u1", thread="t1")
    assert failed.status is RunStatus.ERROR and failed.error is not None
    assert failed.error.code == CODE, failed.error
    assert failed.error.category is ErrorCategory.MODEL and not failed.error.retryable
    assert "2481882" in failed.error.message  # the provider's own words, kept
    if kind != "claude":  # its scripted CLI's turn refuses every query
        after = await agent.run("a short one", user="u1", thread="t1")
        assert after.status is RunStatus.SUCCESS and after.answer == "still here", after.error


@pytest.mark.parametrize(
    ("raised", "code"),
    [
        (refusal("Tool 'shell' is not supported."), "BadRequestError"),
        # a tool's own failure, whatever it says of a context, is the tool's
        (ToolError("the search service: maximum context length is 512"), "TOOL_ERROR"),
    ],
)
async def test_any_other_failure_keeps_its_own_code(
    harness: Harness, raised: Exception, code: str
) -> None:
    async def fails(input: str, agent: Runtime) -> str:
        raise raised

    done = await harness.wrap(fails, id="other").run("x", user="u1")
    assert done.error is not None and done.error.code == code, done.error


async def test_an_error_whose_causes_lead_back_to_it_still_ends_the_run(harness: Harness) -> None:
    """Every failed run's causes are read for a refusal: a chain that is a circle (an ACP
    client's error is) is read once round, never without end."""

    async def fails(input: str, agent: Runtime) -> str:
        first, second = RuntimeError("the agent went away"), RuntimeError("its client")
        second.__cause__ = first
        raise first from second

    done = await harness.wrap(fails, id="circle").run("x", user="u1")
    assert done.error is not None and done.error.code == "RuntimeError", done.error
