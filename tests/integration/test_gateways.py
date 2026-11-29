"""Where a model name goes — model routing, one strategy, never a fallback: to the endpoint
``LLM_BASE_URL`` names, by the route ``LLM_GATEWAY`` names (an OpenAI-compatible endpoint, or
Bifrost; it wins over a provider key: said once, and by ``trellis doctor``), else to its
provider through the provider's own SDK and key. The settings given in code
(``Harness(config=)``) route the run's models over the environment's, the name is mapped to the
route's form, every framework's model calls follow the route (``ReAct``'s chat model per call,
an OpenAI agent's through ``RunConfig.model_provider``, Claude's CLI through its ``env``), and
a model the harness cannot route is said once. What a route cannot do is off."""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from agents import Agent

from tests.support.arm import declaring
from tests.support.gateway import URL, FakeGateway
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import Harness, ReAct, Settings
from trellis.contracts import ConfigurationError, RunEventType
from trellis.harness import doctor, gateways
from trellis.harness.adapters.claude import routed_env
from trellis.harness.evals import EvalServices, OpenAICompatibleJudge, llm_judge
from trellis.harness.gateways import (
    BIFROST_CLIENT_RETRIES,
    Bifrost,
    Capability,
    OpenAICompatible,
    ProviderSDK,
    missing,
    model_gateway,
    routed_chat_model,
    split,
)
from trellis.harness.prompts import CUSTOM_HEADERS

REPLY = {
    "id": "c",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
    ],
}


@pytest.fixture(autouse=True)
def _no_gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_GATEWAY", "LLM_AUTH", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    gateways._endpoint_wins.cache_clear()
    gateways._LIMITS._data.clear()


def test_one_route_is_chosen_never_a_chain() -> None:
    bifrost = model_gateway(Settings(llm_gateway="bifrost", llm_base_url="http://bf/v1"))
    assert isinstance(bifrost, Bifrost) and bifrost.name == "bifrost"
    assert bifrost.capabilities == frozenset(Capability) and bifrost.key is None
    assert bifrost.origin == "http://bf" and bifrost.where == "http://bf/v1"
    compatible = model_gateway(Settings(llm_base_url="http://llm/v1", llm_api_key="sk"))
    assert type(compatible) is OpenAICompatible and compatible.name == "openai-compatible"
    assert compatible.capabilities == {Capability.MODELS} and compatible.auth == "bearer"
    direct = model_gateway(Settings())
    assert isinstance(direct, ProviderSDK) and direct.name == "provider-sdk"
    assert direct.capabilities == {Capability.MODELS} and direct.url is None
    assert direct.where == "each provider's own endpoint"
    said = missing(direct, Capability.CODE_MODE, "Code Mode")
    assert said == "Code Mode needs a gateway with code_mode: Bifrost (LLM_GATEWAY=bifrost)"
    assert missing(bifrost, Capability.CODE_MODE, "Code Mode") is None


@pytest.mark.parametrize(
    ("settings", "said"),
    [
        (Settings(llm_gateway="nowhere"), "LLM_GATEWAY='nowhere' names no route; known: bifrost"),
        (Settings(llm_gateway="bifrost"), "LLM_GATEWAY=bifrost needs LLM_BASE_URL"),
        (Settings(llm_base_url="localhost:8080/v1"), "LLM_BASE_URL is an http(s) URL"),
        (Settings(llm_base_url="http://x/v1", llm_auth="kerberos"), "LLM_AUTH='kerberos'"),
        (
            Settings(llm_base_url="http://x/v1", llm_auth="google", llm_api_key="k"),
            "LLM_AUTH=google signs with its own credentials: unset LLM_API_KEY",
        ),
        (
            Settings(llm_base_url="http://x/v1", llm_gateway="bifrost", llm_auth="aws"),
            "authenticates with its virtual key",
        ),
        (Settings(llm_api_key="k"), "LLM_API_KEY set with LLM_GATEWAY=provider-sdk"),
        (
            Settings(llm_base_url="http://x/v1", llm_gateway="provider-sdk"),
            "LLM_BASE_URL set with LLM_GATEWAY=provider-sdk",
        ),
    ],
)
def test_settings_that_fit_no_route_are_refused(settings: Settings, said: str) -> None:
    with pytest.raises(ConfigurationError, match=re.escape(said)):
        model_gateway(settings)


@pytest.mark.parametrize(
    ("name", "provider", "model", "on_bifrost", "on_key"),
    [
        ("gpt-4o", "openai", "gpt-4o", "openai/gpt-4o", "openai:gpt-4o"),
        (
            "vertex/gemini-2.5-pro",
            "vertex",
            "gemini-2.5-pro",
            None,
            "google_vertexai:gemini-2.5-pro",
        ),
        (
            "bedrock:claude-x",
            "bedrock",
            "claude-x",
            "bedrock/claude-x",
            "bedrock_converse:claude-x",
        ),
        ("openai:gpt-4o", "openai", "gpt-4o", "openai/gpt-4o", "openai:gpt-4o"),
        ("openai/gpt-4o", "openai", "gpt-4o", "openai/gpt-4o", "openai:gpt-4o"),
        ("o3-mini", "openai", "o3-mini", "openai/o3-mini", "openai:o3-mini"),
        ("claude-sonnet", "anthropic", "claude-sonnet", "anthropic/claude-sonnet", None),
        ("gemini-pro", "gemini", "gemini-pro", "gemini/gemini-pro", "google_genai:gemini-pro"),
        ("mistral-large", "mistral", "mistral-large", None, "mistralai:mistral-large"),
        ("ollama/granite", "ollama", "granite", "ollama/granite", "ollama:granite"),
        ("granite", None, "granite", "granite", None),
        # each prefix that tells a provider (OpenAI's, Mistral's, Cohere's), and Vertex
        ("chatgpt-4o", "openai", "chatgpt-4o", "openai/chatgpt-4o", "openai:chatgpt-4o"),
        ("o1-mini", "openai", "o1-mini", "openai/o1-mini", "openai:o1-mini"),
        ("o4-mini", "openai", "o4-mini", "openai/o4-mini", "openai:o4-mini"),
        ("codestral-2", "mistral", "codestral-2", None, "mistralai:codestral-2"),
        ("command-r", "cohere", "command-r", "cohere/command-r", "cohere:command-r"),
        ("vertex:gemini-pro", "vertex", "gemini-pro", None, "google_vertexai:gemini-pro"),
    ],
)
def test_a_name_is_mapped_to_the_routes_form(
    name: str, provider: str | None, model: str, on_bifrost: str | None, on_key: str | None
) -> None:
    assert split(name) == (provider, model)
    assert OpenAICompatible("http://llm/v1").routed(name) == name  # as given
    if on_bifrost is not None:
        assert Bifrost("http://bf/v1", None).routed(name) == on_bifrost
    if on_key is not None:
        assert ProviderSDK().routed(name) == on_key


def test_a_name_whose_provider_cannot_be_told_says_how_to_name_it() -> None:
    with pytest.raises(ConfigurationError, match=r"name its provider \('openai:granite'"):
        ProviderSDK().routed("granite")
    assert ProviderSDK().routed("anthropic/claude-x") == "anthropic:claude-x"


@respx.mock
async def test_a_name_through_a_provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://litellm.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-compat")
    route = respx.post("http://litellm.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=REPLY)
    )
    graph = ReAct(system_prompt="s", model="openai/gpt-x", context_window=50_000)
    async with Harness(config=Settings()) as h:
        assert isinstance(h.model_gateway, ProviderSDK)
        result = await h.wrap(graph, id="direct").run("x", user="u")
    assert result.answer == "hi", result.error
    request = route.calls[0].request
    assert request.headers["authorization"] == "Bearer sk-compat"  # the SDK's own key
    assert "x-bf-mcp-include-clients" not in request.headers  # no Bifrost header elsewhere
    assert not any(k.startswith("x-bf-dim-") for k in request.headers)
    assert json.loads(request.content)["model"] == "gpt-x"


@respx.mock
async def test_the_settings_given_in_code_route_over_the_environment(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``ReAct`` is built before any harness; the harness running it, its settings given in
    code, routes its calls — through Bifrost, which wins over the provider key also set."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-provider")
    gateway = respx.post(f"{URL}/chat/completions").mock(
        return_value=httpx.Response(200, json=REPLY)
    )
    respx.post("http://gw.test/mcp").mock(
        return_value=httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"tools": []}})
    )
    graph = ReAct(system_prompt="s", model="gpt-x", context_window=50_000)
    with caplog.at_level(logging.INFO, logger="trellis.harness"):
        async with Harness(
            config=Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")
        ) as h:
            assert (await h.wrap(graph, id="coded").run("x", user="u")).answer == "hi"
        async with Harness(
            config=Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")
        ):
            pass
    request = gateway.calls[0].request
    assert request.headers["authorization"] == "Bearer vk"
    assert json.loads(request.content)["model"] == "openai/gpt-x"  # Bifrost's form
    assert request.headers["x-bf-dim-agent"] == "coded"  # the run's dimensions
    said = [r for r in caplog.records if "the endpoint wins over a provider key" in r.getMessage()]
    assert len(said) == 1 and "OPENAI_API_KEY" in said[0].getMessage()  # once


def test_the_client_retries_where_no_gateway_does(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    direct = ProviderSDK().chat_model("gpt-x", effort=None)
    assert direct.max_retries is None  # the OpenAI client's own default: nothing else retries
    assert direct.request_timeout is None  # a call's bound is the run's, applied once
    bifrost = Bifrost("http://bf/v1", None).chat_model("m", effort=None)
    assert bifrost.max_retries == BIFROST_CLIENT_RETRIES == 0  # the gateway retries
    other = ProviderSDK().chat_model("anthropic:claude-x", effort=None)
    assert type(other).__name__ == "ChatAnthropic"  # any other provider: init_chat_model


def test_a_routed_name_knows_its_window_and_is_routed_when_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = routed_chat_model("openai/gpt-4o")
    assert model.profile is not None and model.profile["max_input_tokens"] > 0
    assert routed_chat_model("ollama/granite").profile is None  # LangChain knows nothing
    monkeypatch.setenv("LLM_BASE_URL", "http://bf/v1")  # outside a run: the environment's route
    monkeypatch.setenv("LLM_GATEWAY", "bifrost")
    resolved = model.resolved()
    assert resolved.model_name == "openai/gpt-4o" and resolved is model.resolved()  # kept


async def test_a_judge_by_name_through_a_provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGateway(turns=['{"score": 1, "reason": "right"}', "again"])
    fake.serve_provider_key(monkeypatch)
    services = EvalServices.of(Settings())
    judge = llm_judge("Answers the question.", model="openai:judge-model")
    model = services.model("openai:judge-model")
    reply = await model.complete([{"role": "user", "content": "grade"}], temperature=0)
    await model.complete([{"role": "user", "content": "again"}])  # the same client
    assert reply["choices"][0]["message"]["content"].startswith('{"score"')
    assert json.loads(fake.completions[0].content)["model"] == "judge-model"
    assert judge.name
    with pytest.raises(ConfigurationError, match="is Bifrost's"):
        services.model()  # the alias is Bifrost's routing
    with pytest.raises(ConfigurationError, match="an OpenAI model on the OpenAI SDK's"):
        services.model("anthropic:claude-x")
    on_route = EvalServices(models=Bifrost(URL, None)).model("gpt-j")  # no judge client
    assert isinstance(on_route, OpenAICompatibleJudge) and on_route.model == "openai/gpt-j"
    assert on_route.base_url == URL and on_route.key == "no-key"


async def test_an_openai_agent_by_name_goes_through_bifrost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model name goes through Bifrost on the SDK's default API, the Responses API, which
    Bifrost serves for every provider it routes (``/v1/responses``)."""
    fake = FakeGateway(turns=["routed"])
    fake.serve_models(monkeypatch)
    settings = Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")
    async with Harness(config=settings, gateway=fake.gateway()) as h:
        result = await h.wrap(Agent(name="a", model="gpt-x"), id="named").run("x", user="u")
        again = await h.wrap(Agent(name="b"), id="default").run("x", user="u")
    assert result.answer == "routed", result.error
    assert again.status.value == "ERROR"  # the script is spent: the second call reached it
    assert fake.completions == []  # not chat completions: the SDK's default
    [first, second] = fake.responses.requests
    assert first["model"] == "openai/gpt-x"  # Bifrost's form
    assert second["model"].startswith("openai/")  # the SDK's default
    headers = fake.responses.headers[0]
    assert headers["authorization"] == "Bearer vk"
    assert headers["x-bf-mcp-include-clients"] == ""  # the deny-all MCP scope
    assert headers["x-bf-dim-agent"] == "named"  # whose run, read per request


async def test_an_openai_agent_named_in_bifrosts_provider_form_goes_through_bifrost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model named in Bifrost's ``provider/model`` form whose prefix the SDK's
    ``MultiProvider`` gives no provider of its own (it would refuse it: ``Unknown prefix``) is
    the gateway's to route: the turn goes to Bifrost under that name."""
    fake = FakeGateway(turns=["routed"])
    fake.serve_models(monkeypatch)
    settings = Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")
    async with Harness(config=settings, gateway=fake.gateway()) as h:
        agent = h.wrap(Agent(name="a", model="anthropic/claude-x"), id="prefixed")
        result = await agent.run("x", user="u")
    assert result.answer == "routed", result.error
    [asked] = fake.responses.requests
    assert asked["model"] == "anthropic/claude-x"


async def test_an_application_that_chose_chat_completions_is_served_there_on_bifrost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``set_default_openai_api("chat_completions")`` is the application's own choice of API:
    a model name on Bifrost is asked on chat completions alone, never tried on Responses
    first."""
    from agents import set_default_openai_api
    from agents.models import _openai_shared

    monkeypatch.setattr(_openai_shared, "_use_responses_by_default", True)  # put back after
    set_default_openai_api("chat_completions")
    fake = FakeGateway(turns=["routed"])
    fake.serve_models(monkeypatch)
    async with Harness(config=behind_bifrost(), gateway=fake.gateway()) as h:
        result = await h.wrap(Agent(name="a", model="gpt-x"), id="chat").run("x", user="u")
    assert result.answer == "routed", result.error
    assert fake.responses.requests == []  # never asked on Responses
    [asked] = fake.completions
    assert json.loads(asked.content)["model"] == "openai/gpt-x"


def behind_bifrost() -> Settings:
    """The settings of a harness behind a Bifrost gateway."""
    return Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")


async def test_a_gateway_without_a_responses_route_answers_on_chat_completions(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A gateway (a version, a provider) that does not serve ``/v1/responses`` for a model
    answers that once (``404``): the turn is asked on chat completions, as before the
    Responses route, with the same answer — one fallback, kept for the gateway and the model
    (never asked on Responses again), said once."""
    fake = FakeGateway(turns=["routed", "again"], serves_responses=0)
    fake.serve_models(monkeypatch)
    async with Harness(config=behind_bifrost(), gateway=fake.gateway()) as h:
        agent = h.wrap(Agent(name="a", model="gpt-x"), id="named")
        with caplog.at_level(logging.WARNING, logger="trellis.harness"):
            first = await agent.run("x", user="u")
            second = await agent.run("x", user="u")
    assert (first.answer, second.answer) == ("routed", "again"), first.error
    assert len(fake.refused) == 1 and len(fake.completions) == 2  # one fallback, no storm
    assert json.loads(fake.completions[0].content)["model"] == "openai/gpt-x"
    told = "does not serve 'openai/gpt-x' on /v1/responses"
    assert len([r for r in caplog.records if told in r.getMessage()]) == 1


async def test_a_streamed_turn_on_a_gateway_without_a_responses_route_streams_from_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamed, the same: the gateway refuses the Responses stream before its first event
    (nothing was said), so the turn streams from chat completions, its answer whole; the next
    streamed turn goes there at once."""
    fake = FakeGateway(turns=["routed", "again"], serves_responses=0)
    fake.serve_models(monkeypatch)
    async with Harness(config=behind_bifrost(), gateway=fake.gateway()) as h:
        agent = h.wrap(Agent(name="a", model="gpt-x"), id="named")
        first = [e async for e in agent.stream("x", user="u")]
        second = [e async for e in agent.stream("x", user="u")]
    for events, said in ((first, "routed"), (second, "again")):
        text = "".join(
            e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT
        )
        assert text == said and events[-1].data["result"] == said
    assert len(fake.refused) == 1 and len(fake.completions) == 2  # one fallback


async def test_a_streamed_turn_of_a_model_known_on_responses_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that has streamed on Responses: a later refusal of the route is the run's
    error, never the turn streamed again from chat completions."""
    fake = FakeGateway(turns=["streamed", "never"], serves_responses=1)
    fake.serve_models(monkeypatch)
    async with Harness(config=behind_bifrost(), gateway=fake.gateway()) as h:
        agent = h.wrap(Agent(name="a", model="gpt-x"), id="named")
        first = [e async for e in agent.stream("x", user="u")]
        second = [e async for e in agent.stream("x", user="u")]
    assert first[-1].data["result"] == "streamed"
    assert second[-1].type is RunEventType.RUN_FINISHED and second[-1].error is not None
    assert len(fake.refused) == 1 and fake.completions == []


async def test_a_responses_only_feature_on_a_route_that_fell_back_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a model the gateway serves on chat completions only, what a chat completions request
    cannot carry is refused, each feature named: at the fallback (before anything is asked on
    chat completions), and from then on where the agent is wrapped; function tools go on."""
    from agents import ModelSettings, WebSearchTool

    fake = FakeGateway(turns=["plain", "never asked"], serves_responses=0)
    fake.serve_models(monkeypatch)
    hosted = Agent(
        name="searcher",
        model="gpt-x",
        tools=[WebSearchTool()],
        prompt={"id": "pmpt_1"},
        model_settings=ModelSettings(truncation="auto"),
    )
    async with Harness(config=behind_bifrost(), gateway=fake.gateway()) as h:
        refused = await h.wrap(hosted, id="hosted").run("x", user="u")  # not known yet: asked
        assert refused.error is not None and fake.completions == []
        for feature in ("tool 'web_search'", "a stored prompt", "ModelSettings.truncation"):
            assert feature in refused.error.message, refused.error.message
        plain = h.wrap(Agent(name="plain", model="gpt-x"), id="plain")
        assert (await plain.run("x", user="u")).answer == "plain"  # fell back: now known
        with pytest.raises(ConfigurationError, match="'searcher': tool 'web_search'"):
            h.wrap(hosted, id="hosted-again")
        threaded = await plain.run("x", user="u", framework_options={"conversation_id": "c1"})
    assert threaded.error is not None
    assert "conversation_id (a server thread)" in threaded.error.message
    assert len(fake.completions) == 1  # refused before any model call


async def test_a_server_thread_at_the_first_fallback_is_refused_before_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model's first call on a gateway that does not serve it on Responses carries a server
    thread (``conversation_id``): chat completions cannot, so the call is refused at the
    fallback, the thread named — nothing is asked on chat completions."""
    fake = FakeGateway(turns=["never asked"], serves_responses=0)
    fake.serve_models(monkeypatch)
    async with Harness(config=behind_bifrost(), gateway=fake.gateway()) as h:
        agent = h.wrap(Agent(name="plain", model="gpt-x"), id="plain")
        threaded = await agent.run("x", user="u", framework_options={"conversation_id": "c1"})
    assert threaded.error is not None
    assert "conversation_id (a server thread)" in threaded.error.message
    assert len(fake.refused) == 1 and fake.completions == []


async def test_a_model_known_to_answer_on_responses_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback is the answer to a model's first call on a gateway: once the model has
    answered on Responses — here, a tool call that then ran — a later ``404`` is the run's
    error, never the turn asked again on another route (no call runs twice)."""
    from agents import function_tool

    ran: list[str] = []

    @function_tool
    def ship(order: str) -> str:
        """Ship an order."""
        ran.append(order)
        return f"shipped {order}"

    fake = FakeGateway(turns=[("ship", {"order": "o1"}), "never"], serves_responses=1)
    fake.serve_models(monkeypatch)
    harness = declaring(Harness(config=behind_bifrost(), gateway=fake.gateway()), ship="read")
    async with harness as h:
        result = await h.wrap(Agent(name="s", model="gpt-x", tools=[ship]), id="s").run(
            "ship o1", user="u"
        )
    assert result.error is not None and ran == ["o1"]
    assert len(fake.refused) == 1 and fake.completions == []


@pytest.mark.parametrize(
    ("capability", "dropped"),
    [("Compaction", "its request parameters (context_management)"), ("Filesystem", "its tool")],
)
@pytest.mark.host_execution
async def test_a_sandbox_capability_a_fallen_back_route_would_drop_is_refused(
    monkeypatch: pytest.MonkeyPatch, capability: str, dropped: str
) -> None:
    """A sandbox capability's Responses parameter (``Compaction``) or hosted tool
    (``Filesystem``'s ``apply_patch``) is made inside the SDK's run: on a model the gateway
    serves on chat completions only, the run is refused there, before its first model call."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig, capabilities
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    fake = FakeGateway(turns=["plain", "never asked"], serves_responses=0)
    fake.serve_models(monkeypatch)
    target = SandboxAgent(
        name="box",
        model="gpt-x",
        capabilities=[capabilities.Shell(), getattr(capabilities, capability)()],
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    here = behind_bifrost().model_copy(update={"host_execution": "allow"})  # a Unix-local sandbox
    async with Harness(config=here, gateway=fake.gateway()) as h:
        assert (await h.wrap(Agent(name="p", model="gpt-x"), id="p").run("x", user="u")).answer
        agent = h.wrap(target, id="box", framework_options={"run_config": config})
        result = await agent.run("x", user="u")
    assert result.error is not None and len(fake.completions) == 1
    assert f"the sandbox capability {capability} needs the Responses API" in result.error.message
    assert dropped in result.error.message


@pytest.mark.host_execution
async def test_a_sandbox_capability_goes_whole_to_a_model_bifrost_serves_on_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On an OpenAI model the request reaches the provider whole: a sandbox ``Compaction``'s
    ``context_management`` is in the Responses request Bifrost is sent."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig, capabilities
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    fake = FakeGateway(turns=["compacted"])
    fake.serve_models(monkeypatch)
    settings = Settings(
        host_execution="allow", llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk"
    )
    target = SandboxAgent(
        name="box", model="gpt-x", capabilities=[capabilities.Shell(), capabilities.Compaction()]
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    async with Harness(config=settings, gateway=fake.gateway()) as h:
        result = await h.wrap(target, id="box", framework_options={"run_config": config}).run(
            "x", user="u"
        )
    assert result.answer == "compacted", result.error
    [request] = fake.responses.requests
    assert request["model"] == "openai/gpt-x" and request["context_management"]


def test_an_application_on_chat_completions_keeps_the_sdks_own_limits() -> None:
    """``set_default_openai_api("chat_completions")`` is the application's choice: the harness
    refuses nothing the SDK would itself refuse or ignore on that API."""
    from agents import WebSearchTool, set_default_openai_api

    set_default_openai_api("chat_completions")
    try:
        h = Harness(
            config=Settings(llm_gateway="bifrost", llm_base_url=URL),
            gateway=FakeGateway().gateway(),
        )
        h.wrap(Agent(name="s", model="gpt-x", tools=[WebSearchTool()]), id="chat")
    finally:
        set_default_openai_api("responses")


async def test_a_name_the_runs_multiprovider_gives_its_own_provider_keeps_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Only the names the run leaves to the SDK's default provider go through Bifrost: a
    ``MultiProvider``'s ``provider_map`` (and its ``litellm/`` and ``any-llm/`` prefixes) keep
    their providers; a ``RunConfig.model`` object calls its own provider, said once."""
    from agents import RunConfig
    from agents.models.interface import ModelProvider
    from agents.models.multi_provider import MultiProvider, MultiProviderMap

    class Mine(ModelProvider):
        def get_model(self, model_name: str | None) -> Any:
            return ScriptedModel([f"mine: {model_name}"])

    providers = MultiProviderMap()
    providers.add_provider("mine", Mine())
    fake = FakeGateway(turns=["routed"])
    fake.serve_models(monkeypatch)
    settings = Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")
    config = RunConfig(model_provider=MultiProvider(provider_map=providers))
    async with Harness(config=settings, gateway=fake.gateway()) as h:
        options = {"run_config": config}
        kept = h.wrap(Agent(name="k", model="mine/m1"), id="kept", framework_options=options)
        routed = h.wrap(Agent(name="r", model="gpt-x"), id="routed", framework_options=options)
        with caplog.at_level(logging.WARNING, logger="trellis.harness"):
            own = RunConfig(model=ScriptedModel(["object"]))
            objected = h.wrap(Agent(name="m"), id="objected", framework_options={"run_config": own})
            first = await objected.run("x", user="u")
        mine = await kept.run("x", user="u")
        gateway = await routed.run("x", user="u")
    assert mine.answer == "mine: m1" and gateway.answer == "routed"
    assert first.answer == "object"
    said = [r for r in caplog.records if "'RunConfig.model' has a model object" in r.getMessage()]
    assert len(said) == 1


async def test_a_sandbox_memorys_models_go_through_bifrost_in_and_after_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sandbox ``Memory``'s phase models, named, are asked through Bifrost — in the run
    (counted toward its budget) and, bound to the run's route, after it (a sandbox the app
    keeps and closes later) — whatever the agent's own model is."""
    from agents import ModelSettings, function_tool
    from agents.models.interface import ModelTracing
    from agents.sandbox.capabilities.memory import Memory
    from agents.sandbox.config import MemoryGenerateConfig

    from trellis.harness.adapters.openai_agents import governed_capability

    made: list[Any] = []

    async def ask(model: Any) -> str:
        reply = await model.get_response(
            None, "summarise", ModelSettings(), [], None, [], ModelTracing.DISABLED
        )
        return str(reply.output[0].content[0].text)

    @function_tool
    async def summarise() -> str:
        """Summarise the sandbox's work."""
        memory = Memory(generate=MemoryGenerateConfig(phase_one_model="gpt-m"))
        made.append(governed_capability(memory).generate.phase_one_model)
        return await ask(made[-1])

    fake = FakeGateway(turns=["in the run", "after the run", "streamed"])
    fake.serve_models(monkeypatch)
    settings = Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk")
    model = ScriptedModel([("summarise", {}), "done"])
    async with declaring(Harness(config=settings, gateway=fake.gateway()), summarise="read") as h:
        agent = h.wrap(Agent(name="m", model=model, tools=[summarise]), id="mem")
        events = [e async for e in agent.stream("go", user="u")]
        assert await ask(made[0]) == "after the run"  # its route kept: no run to read it from
        streamed = made[0].stream_response(
            None, "summarise", ModelSettings(), [], None, [], ModelTracing.DISABLED
        )
        assert [e.type async for e in streamed][-1] == "response.completed"
    assert [r["model"] for r in fake.responses.requests] == ["openai/gpt-m"] * 3
    assert fake.responses.headers[0]["x-bf-dim-agent"] == "mem"
    assert events[-1].data["spent"]["tokens"] == 15  # the phase's reply, counted in the run


async def test_a_run_config_with_its_own_provider_or_a_model_object_is_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from agents import RunConfig
    from agents.models.openai_provider import OpenAIProvider

    own = RunConfig(model_provider=OpenAIProvider(api_key="theirs"))
    async with Harness(
        config=Settings(llm_gateway="bifrost", llm_base_url=URL), gateway=FakeGateway().gateway()
    ) as h:
        agent = h.wrap(Agent(name="mine", model=ScriptedModel(["mine", "again"])), id="mine")
        with caplog.at_level(logging.WARNING, logger="trellis.harness"):
            assert (await agent.run("x", user="u")).answer == "mine"
            answered = await agent.run("x", user="u", framework_options={"run_config": own})
            assert answered.answer == "again"
    said = [r for r in caplog.records if "has a model object" in r.getMessage()]
    assert len(said) == 1 and "not Bifrost" in said[0].getMessage()  # once per agent


async def test_a_langchain_model_object_is_said_once_as_not_routed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = ReAct(system_prompt="s", model=ScriptedChat(["one", "two"]))
    async with Harness(
        config=Settings(llm_gateway="bifrost", llm_base_url=URL), gateway=FakeGateway().gateway()
    ) as h:
        agent = h.wrap(graph, id="objects")
        with caplog.at_level(logging.WARNING, logger="trellis.harness"):
            await agent.run("x", user="u")
            await agent.run("x", user="u")
    said = [r for r in caplog.records if "calls its provider directly" in r.getMessage()]
    assert len(said) == 1 and "objects" in said[0].getMessage()


async def test_a_routed_model_a_runs_own_code_asks_is_never_said_as_not_routed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A model name the harness routes (``gateways.routed_chat_model``), asked directly by the
    run's own code — a tool of the team's here, a LangChain middleware's own model call — goes
    through Bifrost (the chat model it makes per call points at the gateway): LangChain names
    the call by the routed model, whose constructor names no endpoint, and it is not said to
    call its provider directly, as a model object of the team's is."""
    from trellis import tool
    from trellis.harness import accounting
    from trellis.harness.gateways import routed_chat_model

    @tool(side_effects="read")
    async def summarise(text: str) -> str:
        """Summarise a text."""
        reply = await routed_chat_model("openai/gpt-s").ainvoke(f"summarise: {text}")
        return str(reply.content)

    accounting._unrouted.cache_clear()
    fake = FakeGateway(turns=[("summarise", {"text": "a long text"}), "the summary", "{last}"])
    fake.serve_models(monkeypatch)
    graph = ReAct(system_prompt="s", model="openai/gpt-m", tools=[summarise])
    async with Harness(config=behind_bifrost(), gateway=fake.gateway()) as h:
        with caplog.at_level(logging.WARNING, logger="trellis.harness"):
            result = await h.wrap(graph, id="named").run("x", user="u")
    assert result.status.value == "SUCCESS", result.error
    asked = [json.loads(r.content)["model"] for r in fake.completions]
    assert asked == ["openai/gpt-m", "openai/gpt-s", "openai/gpt-m"]
    assert "calls its provider directly" not in caplog.text


@pytest.mark.parametrize(
    "argument", ["openai_api_base", "base_url", "anthropic_api_url", "api_base"]
)
def test_a_model_object_pointed_at_bifrost_by_any_client_argument_is_routed(
    argument: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Whichever constructor argument a LangChain chat model names its endpoint with
    (OpenAI's, Anthropic's, LiteLLM's...), one pointed at Bifrost is not said to bypass it."""
    from types import SimpleNamespace

    from trellis.harness import accounting

    gateway = SimpleNamespace(has=lambda capability: True, origin="http://bf.test")
    runtime = SimpleNamespace(agent=SimpleNamespace(harness=SimpleNamespace(model_gateway=gateway)))
    runtime.agent_id = "pointed"
    accounting._unrouted.cache_clear()
    serialized = {
        "id": ["langchain", "Chat"],
        "kwargs": {argument: "http://bf.test/v1", "model": "m"},
    }
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        accounting._routed_or_said(runtime, serialized)
    assert "calls its provider directly" not in caplog.text
    elsewhere = {"id": ["langchain", "Chat"], "kwargs": {argument: "http://own.test/v1"}}
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        accounting._routed_or_said(runtime, elsewhere)
    assert "calls its provider directly" in caplog.text  # one pointed elsewhere is said


def test_a_models_record_names_its_window_and_output_by_any_servers_field() -> None:
    """Anthropic, Bifrost, OpenRouter, Groq, vLLM, Mistral, LiteLLM: each server's own field."""
    windows = ("max_input_tokens", "context_length", "context_window", "max_model_len")
    for field in (*windows, "max_context_length"):
        assert gateways._limits_said({field: 1000}) == (1000, None), field
    for field in ("max_tokens", "max_output_tokens", "max_completion_tokens"):
        assert gateways._limits_said({field: 100}) == (None, 100), field


def test_doctor_names_each_provider_key_a_provider_sdk_reads() -> None:
    keys = (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "MISTRAL_API_KEY",
        "COHERE_API_KEY",
        "GROQ_API_KEY",
    )
    assert gateways.provider_keys(dict.fromkeys(keys, "k")) == keys


def _claude_runtime(gateway: Any) -> Any:
    harness = SimpleNamespace(model_gateway=gateway)
    return SimpleNamespace(agent=SimpleNamespace(harness=harness))


def test_claude_is_routed_through_bifrosts_anthropic_route() -> None:
    bifrost = Bifrost("http://bf/v1", "vk")
    given = {CUSTOM_HEADERS: "x-bf-prompt-id: p1\nx-bf-mcp-include-tools: all"}
    env = routed_env(given, _claude_runtime(bifrost), {})
    assert env is not None
    assert env["ANTHROPIC_BASE_URL"] == "http://bf/anthropic"
    assert env["ANTHROPIC_API_KEY"] == "vk"
    lines = env[CUSTOM_HEADERS].splitlines()
    assert "x-bf-prompt-id: p1" in lines  # theirs kept
    assert "x-bf-mcp-include-tools: " in lines and "x-bf-mcp-include-tools: all" not in lines
    # the options' own endpoint (code over the environment): kept, with no Bifrost header
    theirs = {"ANTHROPIC_BASE_URL": "https://api.anthropic.com"}
    assert routed_env(theirs, _claude_runtime(bifrost), {}) is None
    own = routed_env({"ANTHROPIC_BASE_URL": "http://bf/anthropic"}, _claude_runtime(bifrost), {})
    assert own is not None and "ANTHROPIC_API_KEY" not in own  # their key, from their env
    assert routed_env({}, _claude_runtime(ProviderSDK()), {}) is None  # the CLI's own key


@pytest.mark.host_execution
async def test_a_claude_run_starts_its_cli_on_bifrosts_route(tmp_path: Any) -> None:
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.adapters import CLI

    record = tmp_path / "cli.json"
    env = {"FAKE_CLAUDE_SCRIPT": json.dumps([{"text": "ok"}]), "FAKE_CLAUDE_RECORD": str(record)}
    settings = Settings(
        host_execution="allow", llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk"
    )
    async with Harness(config=settings, gateway=FakeGateway().gateway()) as h:
        agent = h.wrap(ClaudeAgentOptions(cli_path=CLI, env=env), id="claude")
        assert (await agent.run("x", user="ada")).answer == "ok"
    sent = json.loads(record.read_text())["custom_headers"].splitlines()
    # Bifrost's own headers, routed automatically: the deny-all MCP scope, whose run it is
    assert "x-bf-mcp-include-tools: " in sent and "x-bf-dim-agent: claude" in sent


@pytest.mark.host_execution
async def test_a_kept_claude_process_names_no_one_turns_run_to_the_gateway(tmp_path: Any) -> None:
    """SEC: Claude Code reads its gateway headers once, as it starts. A conversation's process
    serves many turns, so the headers it starts with name what holds for all of them — the
    tenant, the agent, the user's hash — and no run or trace of the turn that started it: the
    gateway would book every later turn's model calls to that first run. A run in a process
    of its own names its run."""
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.adapters import CLI

    record = tmp_path / "cli.json"
    env = {"FAKE_CLAUDE_SCRIPT": json.dumps([{"text": "ok"}]), "FAKE_CLAUDE_RECORD": str(record)}
    settings = Settings(
        host_execution="allow", llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk"
    )
    async with Harness(config=settings, gateway=FakeGateway().gateway()) as h:
        agent = h.wrap(ClaudeAgentOptions(cli_path=CLI, env=env), id="claude")
        for _ in range(2):
            assert (await agent.run("x", user="ada", thread="t1")).answer == "ok"
        alone = await agent.run("x", user="ada")
    turns = (tmp_path / "cli.json.turns").read_text().splitlines()
    one, two, own = (json.loads(line) for line in turns)
    assert one["pid"] == two["pid"] != own["pid"]
    kept = dict(line.split(": ", 1) for line in two["custom_headers"].splitlines())
    assert kept["x-bf-dim-agent"] == "claude" and "x-bf-dim-user" in kept
    assert not {"x-bf-dim-run", "traceparent"} & set(kept)
    assert f"x-bf-dim-run: {alone.run_id}" in own["custom_headers"].splitlines()


@respx.mock
def test_doctor_says_how_models_are_routed_and_what_is_off(
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = {"OPENAI_BASE_URL": "http://litellm.test/v1", "OPENAI_API_KEY": "sk-1234567890"}
    assert doctor.main([], env) == 0
    out = capsys.readouterr().out
    assert "provider keys: each provider's own SDK reads its own (OPENAI_API_KEY, " in out
    assert "off: Code Mode" in out and "off: model names" not in out
    said = doctor.gateway_said(Settings(), {})
    assert said[0] == "route: provider-sdk (provider SDK) at each provider's own endpoint"
    # every capability but model names is off on provider SDKs, and each is said
    assert len([line for line in said if line.startswith("off: ")]) == len(Capability) - 1
    assert set(gateways.CAPABILITIES) == set(Capability)  # a gateway of one's own: each said
    assert said[1] == "provider keys: each provider's own SDK reads its own (none set)"
    assert said[2].endswith("the memory service uses its own settings")
    both = doctor.gateway_said(
        Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk"),
        {"ANTHROPIC_API_KEY": "k"},
    )
    assert both[0] == f"route: bifrost (Bifrost) at {URL}"
    assert both[1] == "auth: bearer, with LLM_API_KEY"
    assert both[2].startswith("note: ANTHROPIC_API_KEY set, not used for model calls")
    assert both[3].endswith("the memory service is told it per agent with the endpoint")
    assert not [line for line in both if line.startswith("off:")]  # Bifrost: nothing off
    google = doctor.gateway_said(Settings(llm_base_url=URL, llm_auth="google"), {})
    assert google[:2] == [
        f"route: openai-compatible (OpenAI-compatible endpoint) at {URL}",
        "auth: google",
    ]
    wrong = doctor.gateway_said(Settings(llm_gateway="nowhere"), {})
    assert wrong == [
        "misconfigured: LLM_GATEWAY='nowhere' names no route; known: bifrost, openai-compatible, provider-sdk"
    ]
    assert "Gateway" not in doctor.report([("a", "b", "c")], [], [])  # none said: no section


async def test_a_routed_name_is_the_routed_models_in_every_way_it_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invoked, streamed, bound to tools or to a schema — sync or async — a routed name's chat
    model is the one the route makes of it."""
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    made: list[Any] = []

    class Route:
        name, url, key, auth = "provider-sdk", "here", None, "bearer"

        def chat_model(self, model: str, *, effort: str | None) -> Any:
            replies = iter([AIMessage(content=f"{model} says hi")] * 8)
            made.append(GenericFakeChatModel(messages=replies))
            return made[-1]

    monkeypatch.setattr(gateways, "route_now", Route)
    model = routed_chat_model("openai/fake")
    assert model.invoke("x").content == "openai/fake says hi"  # sync
    assert "".join(str(c.content) for c in model.stream("x")) == "openai/fake says hi"
    assert (await model.ainvoke("x")).content == "openai/fake says hi"
    streamed = [str(c.content) async for c in model.astream("x")]
    assert "".join(streamed) == "openai/fake says hi"
    with pytest.raises(NotImplementedError):
        model.bind_tools([])  # the routed model's own answer: it binds no tools
    with pytest.raises(NotImplementedError):
        model.with_structured_output({"type": "object"})
    assert len(made) == 1  # one per route and event loop


def test_a_model_langchain_cannot_make_offline_has_no_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import langchain_openai

    def broken(**kwargs: Any) -> Any:
        raise ValueError("no")

    assert routed_chat_model("anthropic:claude-sonnet-4-5").profile is not None
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", broken)
    assert routed_chat_model("gpt-4o").profile is None


#: Anthropic's own API, as an OpenAI-compatible endpoint (its OpenAI SDK compatibility layer).
ANTHROPIC_V1 = "https://api.anthropic.com/v1/"


def _model_record(name: str, **said: Any) -> dict[str, Any]:
    """A model as Anthropic's Models API describes it."""
    return {"type": "model", "id": name, "display_name": name, "created_at": "2026-01-01", **said}


def test_a_model_langchain_does_not_know_is_asked_of_anthropics_api(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, anthropic_models: Any
) -> None:
    """LangChain's table of profiles is as old as the installed package: a model released after
    it has none. Anthropic's Models API says its context window (``max_input_tokens``); it is
    asked once, with the route's key, and ``ReAct`` builds with the window known."""
    monkeypatch.setenv("LLM_BASE_URL", ANTHROPIC_V1)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant")
    anthropic_models.records["claude-newer"] = _model_record(
        "claude-newer", max_input_tokens=1_000_000, max_tokens=128_000
    )
    assert routed_chat_model("claude-newer").profile == {"max_input_tokens": 1_000_000}
    (asked,) = anthropic_models.asked
    assert str(asked.url) == "https://api.anthropic.com/v1/models/claude-newer"
    assert asked.extensions["timeout"]["read"] == 5.0  # within 5 seconds
    assert asked.headers["x-api-key"] == "sk-ant"
    with caplog.at_level(logging.INFO, logger="trellis.models"):
        graph = ReAct("Answer.", "claude-newer")
    assert len(anthropic_models.asked) == 1  # kept: one question per route and model
    assert graph.config["metadata"]["trellis_context_window"] == 1_000_000
    assert "the context window of claude-newer: 1000000 tokens" in caplog.text
    assert "is not known" not in caplog.text
    # a model LangChain knows is not asked: its profile is LangChain's, whole
    assert routed_chat_model("claude-sonnet-4-5").profile["tool_calling"] is True
    assert len(anthropic_models.asked) == 1


@pytest.mark.parametrize(
    ("settings", "name", "listed", "field"),
    [
        ({"LLM_BASE_URL": "http://vllm.test/v1"}, "qwen", "qwen", "max_model_len"),
        ({"LLM_BASE_URL": "http://router.test/v1"}, "meta/llama", "meta/llama", "context_length"),
        ({"LLM_BASE_URL": "http://groq.test/v1"}, "llama-next", "llama-next", "context_window"),
        (
            {"LLM_BASE_URL": "http://mistral.test/v1"},
            "ministral",
            "ministral",
            "max_context_length",
        ),
        (
            {"LLM_BASE_URL": "http://bf.test/v1", "LLM_GATEWAY": "bifrost", "LLM_API_KEY": "vk"},
            "anthropic/claude-newer",
            "anthropic/claude-newer",
            "max_input_tokens",
        ),
    ],
    ids=["vllm", "openrouter", "groq", "mistral", "bifrost"],
)
@respx.mock
def test_an_endpoints_model_list_says_the_window(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, str], name: str, listed: str, field: str
) -> None:
    """An OpenAI-compatible endpoint's ``/models`` names each model's context window under the
    server's own field: the route's list is read for the model, as the route names it."""
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    root = settings["LLM_BASE_URL"]
    models = respx.get(f"{root}/models").respond(
        json={
            "object": "list",
            "data": [{"id": "another", field: 8_192}, {"id": listed, field: 65_536}],
        }
    )
    assert routed_chat_model(name).profile == {"max_input_tokens": 65_536}
    assert routed_chat_model("another").profile == {"max_input_tokens": 8_192}
    assert models.calls.last.request.extensions["timeout"]["read"] == 5.0  # within 5 seconds
    if "LLM_API_KEY" in settings:
        assert models.calls.last.request.headers["authorization"] == "Bearer vk"


@respx.mock
def test_a_route_that_does_not_say_leaves_the_window_unknown(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A list without the model, a record without a window, an endpoint that does not answer:
    the window is not known, as before (said once by ``ReAct``), never guessed. A route that
    could not be asked is asked again by the next build; one that answered is not."""
    monkeypatch.setenv("LLM_BASE_URL", "http://ollama.test/v1")
    models = respx.get("http://ollama.test/v1/models").respond(
        json={"object": "list", "data": [{"id": "granite", "owned_by": "library"}]}
    )
    assert routed_chat_model("granite").profile is None  # listed, no window said
    assert routed_chat_model("absent").profile is None  # not listed
    assert routed_chat_model("granite").profile is None and models.call_count == 2  # kept
    models.mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "zero", "context_length": 0, "max_model_len": 4_096}]}
        )
    )
    assert routed_chat_model("zero").profile == {"max_input_tokens": 4_096}  # 0 is no window
    models.mock(side_effect=httpx.ConnectError("refused"))
    assert routed_chat_model("later").profile is None
    models.mock(return_value=httpx.Response(200, json={"data": [{"id": "later", "n_ctx": 1}]}))
    assert routed_chat_model("later").profile is None and models.call_count == 5  # asked again
    with caplog.at_level(logging.WARNING, logger="trellis.models"):
        ReAct("Answer.", "granite-unsaid")
    assert "the context window of granite-unsaid is not known" in caplog.text


def test_a_model_langchain_does_not_know_gets_its_output_limit_from_the_route(
    monkeypatch: pytest.MonkeyPatch, anthropic_models: Any
) -> None:
    """A model newer than the installed LangChain package has no profile there, so its chat
    model was made with LangChain's fallback of 4,096 output tokens: a reply that thought
    first stopped mid-call or mid-table (74 of 22,385 saved model calls ended at exactly
    4,096). The route's record of the model says its output limit beside its window: it is
    asked once for both, and used where LangChain names none. A model LangChain knows keeps
    LangChain's, unasked; a record that names no output limit leaves the fallback as it was."""
    monkeypatch.setenv("LLM_BASE_URL", ANTHROPIC_V1)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant")
    anthropic_models.records["claude-newer"] = _model_record(
        "claude-newer", max_input_tokens=1_000_000, max_tokens=128_000
    )
    anthropic_models.records["claude-unsaid"] = _model_record(
        "claude-unsaid", max_input_tokens=200_000
    )
    newer = routed_chat_model("claude-newer")
    assert newer.resolved().max_tokens == 128_000
    assert newer.profile == {"max_input_tokens": 1_000_000}
    assert len(anthropic_models.asked) == 1  # one question for the window and the limit
    fallback = routed_chat_model("claude-unsaid").resolved().max_tokens
    assert fallback < 128_000  # LangChain's own, as before: no number of ours
    known = routed_chat_model("claude-sonnet-4-5").resolved()
    assert known.max_tokens == known.profile["max_output_tokens"]  # LangChain's, unchanged
    assert len(anthropic_models.asked) == 2  # the known model was not asked
    # a caller's own limit is the caller's: a chat model it made, a call's own max_tokens
    from langchain_anthropic import ChatAnthropic

    own = ChatAnthropic(model_name="claude-newer", max_tokens=900, api_key="sk-ant")  # type: ignore[call-arg,arg-type]
    assert own.max_tokens == 900
    assert newer.resolved().bind(max_tokens=700).kwargs == {"max_tokens": 700}


#: Windows and output limits a route may report for a model: the pairs real records hold,
#: one whose reply would leave little of the window, one whose reply is the whole window.
REPORTED = [(1_000_000, 128_000), (200_000, 64_000), (200_000, 128_000), (200_000, 200_000)]


@pytest.mark.parametrize("seed", range(40))
def test_the_reply_never_takes_more_of_the_window_than_the_librarys_own_convention(
    monkeypatch: pytest.MonkeyPatch, anthropic_models: Any, seed: int
) -> None:
    """Whatever window and output limit a route reports for a model the library has no
    profile of: the reply is given the route's limit only up to the share of the window the
    library gives the models it does know (its largest ``max_output_tokens`` of
    ``max_input_tokens``, read from its installed profiles), so input is never left none of
    the window (a route saying output = window made every call one the provider refuses),
    and never less than a model the library knows is left."""
    import random

    from langchain_anthropic.data._profiles import _PROFILES

    known = [p for p in _PROFILES.values() if p.get("max_output_tokens")]
    share = max(p["max_output_tokens"] / p["max_input_tokens"] for p in known)
    rng = random.Random(seed)
    window = rng.randrange(4_000, 2_000_000)
    pairs = [*REPORTED, (window, rng.randrange(256, window + 1))]
    window, output = pairs[seed] if seed < len(pairs) else pairs[-1]
    monkeypatch.setenv("LLM_BASE_URL", ANTHROPIC_V1)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant")
    name = f"claude-new-{seed}"
    anthropic_models.records[name] = _model_record(name, max_input_tokens=window, max_tokens=output)
    reply = routed_chat_model(name).resolved().max_tokens
    assert reply == min(output, int(window * share))  # the route's, up to the convention
    assert 0 < reply <= window * share < window  # and input is left the rest


@pytest.mark.parametrize("seed", range(60))
def test_a_request_is_fitted_to_what_the_provider_accepts_beside_the_reply(
    monkeypatch: pytest.MonkeyPatch, anthropic_models: Any, seed: int
) -> None:
    """Any model — by name or as a chat model object, with or without a profile — at its own
    window or one the caller gives: the input ``FitWindow`` fits a request to never exceeds
    the window's share, leaves room in the model's own window for the reply the call will
    send (a name's reply is its resolved chat model's: read from the name itself there was
    none, so 950,000 tokens were sent where the provider accepts 872,000), and a window the
    caller gives is not eaten by a reply that fits the model's own (a 32,000 window given for
    a model replying up to 64,000 was left no input at all — and so was a graph's own model
    beside ``middleware(context_window=8_000)``, its profile the model's own window)."""
    import random
    from types import SimpleNamespace

    from langchain_anthropic import ChatAnthropic

    from trellis.harness.adapters.base import FIT_SHARE
    from trellis.harness.middleware import FitWindow
    from trellis.harness.react import _profiled

    rng = random.Random(seed)
    own, reply = rng.choice([(1_000_000, 128_000), (200_000, 64_000), (64_000, 8_000)])
    given = rng.choice([None, None, 8_000, 32_000, own // 2, own])
    monkeypatch.setenv("LLM_BASE_URL", ANTHROPIC_V1)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant")
    name = f"claude-sized-{seed}"
    anthropic_models.records[name] = _model_record(name, max_input_tokens=own, max_tokens=reply)
    if rng.random() < 0.5:  # by name: the route's limits
        model = routed_chat_model(name)
        sends = model.resolved().max_tokens
    else:  # a chat model object of the caller's, saying its own
        model = ChatAnthropic(model_name=name, max_tokens=reply, api_key="sk-ant")  # type: ignore[call-arg,arg-type]
        model = model.model_copy(update={"profile": {"max_input_tokens": own}})
        sends = reply
    window = given or own
    # ReAct's model, its profile the window given; a graph's own beside middleware(), as it is
    for sent in (_profiled(model, given), model):
        request = SimpleNamespace(model=sent, model_settings={})
        budget = FitWindow(given, turns=True)._budget(request)  # type: ignore[arg-type]
        assert budget is not None and 0 < budget <= int(window * FIT_SHARE)
        assert budget + sends <= int(own * FIT_SHARE)  # the provider takes input and reply
        if int(window * FIT_SHARE) + sends <= int(own * FIT_SHARE):
            assert budget == int(window * FIT_SHARE)  # room for the reply: the window's share
        # a reply asked for on this call alone is the one reserved
        request.model_settings = {"max_tokens": 1_000}
        less = FitWindow(given, turns=True)._budget(request)  # type: ignore[arg-type]
        assert less == min(int(window * FIT_SHARE), int(own * FIT_SHARE) - 1_000)


def test_a_name_no_route_can_make_reserves_nothing_and_the_call_says_why() -> None:
    """A model name with no route to make it (no endpoint, no provider told): the budget is
    the given window's share, nothing reserved — the call itself says what is missing."""
    from types import SimpleNamespace

    from trellis.harness.adapters.base import FIT_SHARE
    from trellis.harness.middleware import FitWindow

    model = routed_chat_model("granite")
    with pytest.raises(Exception):  # noqa: B017 - whatever the route says is missing
        model.resolved()
    request = SimpleNamespace(model=model, model_settings={})
    assert FitWindow(8_000, turns=True)._budget(request) == int(8_000 * FIT_SHARE)  # type: ignore[arg-type]


def test_a_route_that_names_no_window_or_a_library_with_no_profiles_leaves_the_fallback(
    monkeypatch: pytest.MonkeyPatch, anthropic_models: Any
) -> None:
    """Nothing bounds a reply's share where the route names no window, or the library of the
    chat model keeps no profiles to read a convention from: its own fallback stays."""
    from langchain_anthropic import ChatAnthropic

    monkeypatch.setenv("LLM_BASE_URL", ANTHROPIC_V1)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant")
    anthropic_models.records["claude-no-window"] = _model_record(
        "claude-no-window", max_tokens=128_000
    )
    fallback = ChatAnthropic(model_name="claude-no-window", api_key="sk-ant").max_tokens  # type: ignore[call-arg,arg-type]
    assert routed_chat_model("claude-no-window").resolved().max_tokens == fallback
    anthropic_models.records["claude-newer"] = _model_record(
        "claude-newer", max_input_tokens=1_000_000, max_tokens=128_000
    )

    class Other:  # a client of a package that keeps no profiles, with a fallback of its own
        profile = None
        max_tokens = 1_024

    made = Other()
    assert gateways._output_limited(made, "claude-newer") is made


@pytest.mark.parametrize("seed", range(24))
@respx.mock
def test_a_routes_record_names_a_models_window_and_output_limit_under_its_own_fields(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Any OpenAI-compatible route: its model list names each model's window and output limit
    under the server's own field names, either, both or neither — the route's limits are
    exactly what its record says, and what it does not say is not known (never a number of
    ours)."""
    import random

    rng = random.Random(seed)
    window = rng.choice([None, *gateways.WINDOW_FIELDS])
    output = rng.choice([None, *gateways.OUTPUT_FIELDS])
    said = {"window": rng.randrange(2_000, 2_000_000), "output": rng.randrange(256, 200_000)}
    record: dict[str, Any] = {"id": "model-x", "owned_by": "lab"}
    if window is not None:
        record[window] = said["window"]
    if output is not None:
        record[output] = said["output"]
    monkeypatch.setenv("LLM_BASE_URL", f"http://route-{seed}.test/v1")
    models = respx.get(f"http://route-{seed}.test/v1/models").respond(
        json={"object": "list", "data": [{"id": "other", "max_tokens": 1}, record]}
    )
    route = gateways.route_now()
    wanted = (said["window"] if window else None, said["output"] if output else None)
    assert route.limits("model-x") == wanted
    assert route.window("model-x") == wanted[0]
    assert gateways._limits_of("model-x") == wanted and gateways._limits_of("model-x") == wanted
    assert models.call_count == 3  # the kept answer is not asked again
    profile = routed_chat_model("model-x").profile
    assert profile == ({"max_input_tokens": wanted[0]} if window else None)


def test_a_providers_own_sdk_asks_anthropic_with_its_own_key(
    monkeypatch: pytest.MonkeyPatch, anthropic_models: Any
) -> None:
    """No endpoint: Anthropic's SDK reads its own key, and is asked the same; a provider whose
    API says no window (OpenAI's model records hold none) is not asked, and a model the API
    does not know has none."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-own")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    anthropic_models.records["claude-newer"] = _model_record(
        "claude-newer", max_input_tokens=500_000
    )
    assert routed_chat_model("anthropic:claude-newer").profile == {"max_input_tokens": 500_000}
    assert anthropic_models.asked[0].headers["x-api-key"] == "sk-own"
    assert routed_chat_model("openai:gpt-unreleased").profile is None
    assert routed_chat_model("granite").profile is None  # no provider told: no route to ask
    assert len(anthropic_models.asked) == 1
    assert routed_chat_model("anthropic:claude-unheard").profile is None  # a 404
    # a route a package adds, without a record of its own: none (the port's default)
    assert gateways.ModelGateway.window(ProviderSDK(), "anthropic:claude-newer") is None

    class Added(ProviderSDK):  # one that says a window its own way, and no output limit
        def window(self, model: str) -> int | None:
            return 64_000

    assert gateways.ModelGateway.limits(Added(), "granite") == (64_000, None)
    assert ProviderSDK().window("anthropic:claude-newer") == 500_000  # the record's, asked


def test_anthropics_own_api_is_reached_with_its_own_client() -> None:
    """Anthropic's OpenAI compatibility layer drops prompt caching ("Prompt caching is not
    supported, but it is supported in the Anthropic SDKs"): its models are made with
    Anthropic's own client, on the same endpoint and key."""
    from langchain_anthropic import ChatAnthropic

    route = model_gateway(Settings(llm_base_url=ANTHROPIC_V1, llm_api_key="sk-ant"))
    chat = route.chat_model("claude-x", effort="low")
    assert isinstance(chat, ChatAnthropic)
    assert chat.model == "claude-x" and chat.reasoning_effort == "low"
    assert chat.anthropic_api_url == "https://api.anthropic.com"
    assert chat.anthropic_api_key.get_secret_value() == "sk-ant"
    assert route.chat_model("claude-x", effort=None).reasoning_effort is None
    said = doctor.gateway_said(Settings(llm_base_url=ANTHROPIC_V1, llm_api_key="sk-ant"), {})
    assert said[2].startswith("client: Anthropic's own, on its API")
    forced = Settings(llm_gateway="openai-compatible", llm_base_url=ANTHROPIC_V1, llm_api_key="k")
    assert not any(line.startswith("client:") for line in doctor.gateway_said(forced, {}))


@pytest.mark.parametrize(
    "settings",
    [
        # the OpenAI-compatible client asked for by name: kept
        Settings(llm_gateway="openai-compatible", llm_base_url=ANTHROPIC_V1, llm_api_key="k"),
        Settings(llm_base_url="http://vllm.test/v1", llm_api_key="k"),  # any other endpoint
        Settings(llm_gateway="bifrost", llm_base_url=URL, llm_api_key="vk"),  # the gateway caches
    ],
    ids=["forced", "other-endpoint", "bifrost"],
)
def test_any_other_endpoint_keeps_the_openai_compatible_client(settings: Settings) -> None:
    from langchain_anthropic import ChatAnthropic

    chat = model_gateway(settings).chat_model("claude-x", effort=None)
    assert not isinstance(chat, ChatAnthropic)
    assert chat.openai_api_base == settings.llm_base_url


def test_a_claude_model_on_the_openai_compatible_client_is_said_to_cache_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A Claude model called through an OpenAI-compatible endpoint in front of Anthropic (a
    metering or corporate proxy, LiteLLM) gets the OpenAI-compatible client, which sends no
    cache markers: nothing is read from the prompt cache, and nothing said so. A benchmark
    read 64.9M input tokens through such a route, none from the cache. Said once, with what
    turns it on; not for another provider's model, nor for Anthropic's own URL."""
    gateways._uncached.cache_clear()
    proxy = gateways.OpenAICompatible("http://proxy.test/v1", "k")
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        gateways.warn_uncached(proxy, "claude-haiku-x")
        gateways.warn_uncached(proxy, "claude-sonnet-x")
        gateways.warn_uncached(proxy, "gpt-x")
        gateways.warn_uncached(
            gateways.OpenAICompatible(gateways.ANTHROPIC_API + "/v1", "k"), "claude-x"
        )
    said = [r.getMessage() for r in caplog.records if "prompt caching is off" in r.getMessage()]
    assert len(said) == 1 and "ANTHROPIC_BASE_URL" in said[0] and "bifrost" in said[0]
    assert any("prompt caching is off" in n for n in proxy.notes())
