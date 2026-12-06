"""Anthropic's prompt cache for every Anthropic chat model ``ReAct`` is given — a model name the
harness routes as much as a ``ChatAnthropic`` — on LangChain's loop and on Deep Agents': the
request marks the tools, the instructions and the answer that ends the history (what the next
turn repeats), with LangChain's ``AnthropicPromptCachingMiddleware``. Any other provider's
request is sent as it was."""

from __future__ import annotations

import json
from typing import Any, Final

import httpx
import pytest
import respx
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

from tests.support.anthropic_api import messages_api, reply
from trellis import Harness, ReAct, Settings, middleware, tool
from trellis.contracts import RunStatus
from trellis.harness.automatic import JournalBackend

COMPLETIONS: Final = "https://api.openai.com/v1/chat/completions"
MARK: Final = {"type": "ephemeral", "ttl": "5m"}
ANSWERS: Final = ("7 units.", "You asked about a.")


@tool(side_effects="read")
def stock(sku: str) -> int:
    """Units of a SKU in stock."""
    return {"a": 7}.get(sku, 0)


def openai_reply(text: str) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-x",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
    }


def graph(model: Any, deep: bool) -> Any:
    return ReAct(
        "You answer stock questions.",
        model,
        tools=[stock],
        context_window=50_000,
        backend=JournalBackend() if deep else None,
    )


async def two_turns(harness: Harness, target: Any, name: str) -> None:
    agent = harness.wrap(target, id=name)
    for text in ("How many a?", "Which sku did I ask about?"):
        result = await agent.run(text, user="u1", thread="conv-1")
        assert result.status is RunStatus.SUCCESS, result.error


def breakpoints(body: dict[str, Any]) -> int:
    """The cache breakpoints a Messages API request sets (Anthropic takes at most 4)."""
    return json.dumps(body).count('"cache_control"')


@pytest.fixture
def anthropic(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Anthropic's Messages API in process: each request's body, answered in turn by
    :data:`ANSWERS`."""
    return messages_api(monkeypatch, lambda sent: reply(ANSWERS[len(sent) - 1]))


@pytest.mark.parametrize("deep", [False, True], ids=["langchain", "deepagents"])
@pytest.mark.parametrize("given", ["name", "object"])
async def test_an_anthropic_model_however_given_marks_what_the_next_call_repeats(
    memory_harness: Harness, anthropic: list[dict[str, Any]], deep: bool, given: str
) -> None:
    model = (
        "anthropic:claude-x"
        if given == "name"
        else ChatAnthropic(model_name="claude-x", api_key="test-key")  # type: ignore[call-arg,arg-type]
    )
    await two_turns(memory_harness, graph(model, deep), f"cached-{given}-{deep}")
    first, later = anthropic
    for body in (first, later):
        assert body["cache_control"] == MARK  # the request's own breakpoint (its last block)
        assert body["system"][-1]["cache_control"] == MARK  # the instructions
        assert body["tools"][-1]["cache_control"] == MARK  # the tools
        assert breakpoints(body) <= 4
    assert "cache_control" not in json.dumps(first["messages"])  # no history yet
    *history, question = later["messages"]
    assert question["role"] == "user" and history[-1]["role"] == "assistant"
    assert history[-1]["content"][-1] == {"type": "text", "text": ANSWERS[0], "cache_control": MARK}
    assert breakpoints(later) == 4


def own_graph(model: Any, deep: bool) -> Any:
    """A graph its team built — ``create_agent`` / ``create_deep_agent`` with the harness's
    ``middleware()`` — on a model name the harness routes, or a chat model of its own."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE
    from trellis.harness.gateways import routed_chat_model

    chat = routed_chat_model(model) if isinstance(model, str) else model
    if deep:
        from deepagents import create_deep_agent

        built = create_deep_agent(
            model=chat,
            tools=[],
            system_prompt="You answer stock questions.",
            middleware=middleware(context_window=50_000),
            checkpointer=InMemorySaver(),
        )
    else:
        built = create_agent(
            chat,
            tools=[],
            system_prompt="You answer stock questions.",
            middleware=middleware(context_window=50_000),
            checkpointer=InMemorySaver(),
        )
    setattr(built, TOOLS_ATTRIBUTE, [stock])
    return built


@pytest.mark.parametrize("deep", [False, True], ids=["create_agent", "create_deep_agent"])
@pytest.mark.parametrize("given", ["name", "object"])
async def test_a_graph_built_with_the_middleware_is_cached_as_react_is(
    memory_harness: Harness, anthropic: list[dict[str, Any]], deep: bool, given: str
) -> None:
    """``middleware()`` carries ``PromptCache``: a team's own ``create_agent`` or
    ``create_deep_agent`` graph on an Anthropic model (a routed name too, which Deep Agents'
    own caching middleware does not recognise) marks the tools, the instructions and the
    request's end. Its checkpointer keeps the model's own answers, which are sent exactly as
    the model gave them (the request's breakpoint caches the thread): marking one changed the
    answers after it."""
    model = (
        "anthropic:claude-x"
        if given == "name"
        else ChatAnthropic(model_name="claude-x", api_key="test-key")  # type: ignore[call-arg,arg-type]
    )
    await two_turns(memory_harness, own_graph(model, deep), f"own-graph-{given}-{deep}")
    first, later = anthropic
    for body in (first, later):
        assert body["cache_control"] == MARK
        assert body["system"][-1]["cache_control"] == MARK
        assert body["tools"][-1]["cache_control"] == MARK
        assert breakpoints(body) <= 4
    assert later["messages"][-2]["role"] == "assistant"
    assert "cache_control" not in json.dumps(later["messages"])  # the model's answer as given
    assert breakpoints(later) == 3


@pytest.mark.parametrize("deep", [False, True], ids=["langchain", "deepagents"])
async def test_your_own_caching_middleware_is_the_one_used(
    memory_harness: Harness, anthropic: list[dict[str, Any]], deep: bool
) -> None:
    """``AnthropicPromptCachingMiddleware`` given to ``ReAct`` is used, its settings kept, for
    a model name too — as Deep Agents uses one given in place of its own."""
    target = ReAct(
        "s",
        "anthropic:claude-x",
        context_window=50_000,
        middleware=[AnthropicPromptCachingMiddleware(ttl="1h")],
        backend=JournalBackend() if deep else None,
    )
    await two_turns(memory_harness, target, f"own-{deep}")
    body = anthropic[-1]
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["messages"][-2]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }


@pytest.mark.parametrize("deep", [False, True], ids=["langchain", "deepagents"])
@respx.mock
async def test_another_providers_request_is_sent_as_it_was(
    memory_harness: Harness, monkeypatch: pytest.MonkeyPatch, deep: bool
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    route = respx.post(COMPLETIONS).mock(
        side_effect=[httpx.Response(200, json=openai_reply(a)) for a in ANSWERS]
    )
    await two_turns(memory_harness, graph("openai:gpt-x", deep), f"openai-{deep}")
    assert len(route.calls) == 2
    for call in route.calls:
        assert "cache_control" not in call.request.content.decode()


@respx.mock
async def test_anthropics_own_endpoint_given_as_openai_compatible_is_cached(
    anthropic: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``LLM_BASE_URL`` at Anthropic's OpenAI compatibility layer, which drops prompt caching:
    its model names are called with Anthropic's own client (the endpoint's key), and cached."""
    monkeypatch.delenv("ANTHROPIC_API_KEY")  # the key is the endpoint's (LLM_API_KEY)
    compatible = respx.post("https://api.anthropic.com/v1/chat/completions").mock(
        side_effect=[httpx.Response(200, json=openai_reply(a)) for a in ANSWERS]
    )
    config = Settings(llm_base_url="https://api.anthropic.com/v1/", llm_api_key="test-key")
    async with Harness(config=config) as h:
        agent = h.wrap(graph("claude-x", deep=False), id="endpoint")
        for text in ("How many a?", "Which sku did I ask about?"):
            result = await agent.run(text, user="u1", thread="conv-1")
            assert result.status is RunStatus.SUCCESS, result.error
    assert not compatible.called
    assert len(anthropic) == 2
    assert all(body["cache_control"] == MARK for body in anthropic)
    assert all(body["tools"][-1]["cache_control"] == MARK for body in anthropic)


def test_reacts_own_langgraph_cache_is_the_one_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """``ReAct(cache=)`` is LangGraph's node cache, given to the graph as it is: the prompt
    cache is a middleware, never in its place."""
    from langgraph.cache.memory import InMemoryCache

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    given = InMemoryCache()
    for deep in (False, True):
        built = ReAct(
            "s",
            "openai:gpt-x",
            context_window=50_000,
            cache=given,
            backend=JournalBackend() if deep else None,
        )
        assert built.cache is given


@pytest.mark.parametrize("given", ["name", "object"])
async def test_deep_agents_memory_block_is_cached_on_a_routed_name_too(
    memory_harness: Harness, anthropic: list[dict[str, Any]], tmp_path: Any, given: str
) -> None:
    """``ReAct(memory_files=...)`` on an Anthropic model: Deep Agents' memory middleware marks
    its block of the instructions for the cache — on a model name the harness routes as on a
    ``ChatAnthropic`` (it marks only a chat model it knows as Anthropic's)."""
    from deepagents.backends import FilesystemBackend

    (tmp_path / "AGENTS.md").write_text("Always answer in units.")
    model = (
        "anthropic:claude-x"
        if given == "name"
        else ChatAnthropic(model_name="claude-x", api_key="test-key")  # type: ignore[call-arg,arg-type]
    )
    target = ReAct(
        "You answer stock questions.",
        model,
        tools=[stock],
        context_window=50_000,
        backend=FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True),
        memory_files=["/AGENTS.md"],
    )
    agent = memory_harness.wrap(target, id=f"memory-cached-{given}")
    result = await agent.run("How many a?", user="u1", thread="conv-1")
    assert result.status is RunStatus.SUCCESS, result.error
    [body] = anthropic
    marked = [b for b in body["system"] if "cache_control" in b]
    assert any("Always answer in units." in b["text"] for b in marked), body["system"]
    assert breakpoints(body) <= 4


@pytest.mark.parametrize("streamed", [False, True], ids=["invoked", "streamed"])
@pytest.mark.parametrize("hour", [0, 900], ids=["five-minutes", "an-hour"])
async def test_what_a_reply_wrote_to_the_cache_is_what_the_run_says_it_wrote(
    memory_harness: Harness, monkeypatch: pytest.MonkeyPatch, hour: int, streamed: bool
) -> None:
    """Anthropic's API says how many prompt tokens a reply wrote to the cache, in all and by
    how long the cache keeps them. Of a reply it sends whole, LangChain's ``ChatAnthropic``
    gives them by that lifetime (``ephemeral_5m_input_tokens``, ``ephemeral_1h_input_tokens``)
    with ``cache_creation`` 0; of a streamed one, in ``cache_creation`` (its last event says
    no lifetime). The run counts them either way: read from ``cache_creation`` alone, a run
    whose reply came whole and wrote 900 tokens said it wrote none, priced as plain input."""
    usage = {
        "input_tokens": 10,
        "output_tokens": 3,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 900,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 900 - hour,
            "ephemeral_1h_input_tokens": hour,
        },
    }
    messages_api(monkeypatch, lambda sent: reply("7 units.", usage))
    model = ChatAnthropic(model_name="claude-x", api_key="test-key", disable_streaming=not streamed)  # type: ignore[call-arg,arg-type]
    agent = memory_harness.wrap(graph(model, deep=False), id=f"wrote-{hour}-{streamed}")
    events = [e async for e in agent.stream("How many a?", user="u1")]
    assert events[-1].data["result"] == "7 units."
    spent = events[-1].data["spent"]
    assert spent["cache_written_tokens"] == 900
    assert spent["tokens"] == 10 + 900 + 3
