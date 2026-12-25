"""Every adapter, built to follow one plan of tool calls: the table the behaviour tests run over
(``BUILDERS``) — the function target, ``ReAct``, LangChain's ``create_agent`` (on its own, and
with ``trellis.middleware()``), a graph built by hand (``StateGraph`` with a ``ToolNode``), Deep
Agents, the OpenAI Agents SDK, the Claude Agent SDK (the real SDK driving the scripted CLI) and
Kimi Code (``kimi acp`` itself, its model a planned endpoint). Each model
makes the plan's calls in order and answers ``FINAL`` with the last result it read
(``tests.support.planned``), so a test sees what reached the model. ``system`` is the
instructions the framework's agent is built with (a function has none), and ``seen`` gets the
model built — for the Claude Agent SDK, the file its CLI records what it was started with in.
``stall`` makes every model call take that long before it answers (a function target asks a
LangChain chat model first, so it has one): a stalled provider. ``skills`` (a skill source) is
given where each framework takes them (``trellis.skills``): ``ReAct(skills=)``,
``middleware(skills=)``, the skill tools a graph binds (``skills.tools``), an ``Agent``'s
``skills.function_tools``, Claude's ``skills.claude`` plugin, ``kimi(skills=)``, a function's
``@skills.given``."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Collection, Sequence
from pathlib import Path
from typing import Any, Final, Protocol

import pytest
from agents import Agent as OpenAIAgent
from claude_agent_sdk import ClaudeAgentOptions
from deepagents import create_deep_agent
from langchain.agents import create_agent

from tests.support.arm import native_tools
from tests.support.planned import (
    CUT,
    FINAL,
    Call,
    PlannedChat,
    PlannedChatModel,
    PlannedModel,
    Reworded,
)
from trellis import Harness, ReAct, Runtime, middleware
from trellis import skills as sk
from trellis.harness.adapters.claude import QUESTION_TOOL
from trellis.harness.middleware import RunCheckpointer
from trellis.harness.tools.convert import text_of

CLI: Final = str(Path(__file__).resolve().parent / "fake_claude_cli.py")

#: The target and the tools to wrap it with (none for a graph: they are built into it).
Built = tuple[Any, list[Any]]
SYSTEM: Final = "You work."


def own_taken_away(patch: pytest.MonkeyPatch) -> None:
    """The framework's own question tool taken away (Claude's, Kimi's), so a declared
    ``ask_user`` asks on every adapter: how the team's options and configuration take it is
    ``tests/integration/test_one_ask.py``'s."""
    from trellis.harness.adapters.acp import ACPAdapter
    from trellis.harness.adapters.claude import ClaudeAdapter

    for adapter in (ACPAdapter, ClaudeAdapter):
        patch.setattr(adapter, "asks", lambda *_: False)


class Builder(Protocol):
    def __call__(
        self,
        h: Harness,
        tools: list[Any],
        tmp: Path,
        plan: list[Call],
        *,
        system: str = ...,
        seen: list[Any] | None = ...,
        stall: float = ...,
        skills: Any = ...,
    ) -> Awaitable[Built]: ...


async def _function(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    model = PlannedChatModel(plan=[], stall=stall)

    async def follow(input: Any, agent: Runtime) -> str:
        if stall:
            await model.ainvoke(str(input))
        results = [text_of(await agent.tools.call(name, **args)) for name, args in plan]
        return FINAL.replace("{last}", results[-1] if results else "")

    return (follow if skills is None else sk.given(skills)(follow)), tools


async def _react(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    model = PlannedChat(plan, stall=stall)
    _saw(seen, model)
    return ReAct(system_prompt=system, model=model, skills=skills), tools


async def _langgraph(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    model = PlannedChatModel(plan=plan, stall=stall)
    _saw(seen, model)
    built = await native_tools(h, *tools, framework="langgraph")
    return create_agent(model, tools=[*built, *bound_skills(skills)], system_prompt=system), tools


async def _middleware(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    """``create_agent`` given the harness's part of ``ReAct`` (``trellis.middleware()``) and the
    run's checkpointer: the run's tools come per model call, as ``ReAct``'s do."""
    model = PlannedChatModel(plan=plan, stall=stall)
    _saw(seen, model)
    graph = create_agent(
        model,
        system_prompt=system,
        middleware=middleware(skills=skills),
        checkpointer=RunCheckpointer(),
    )
    return graph, tools


async def _graph(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
    harness_tools: bool = False,
    native: Sequence[Any] = (),
    unbound: Collection[str] = (),
) -> Built:
    """A graph built by hand: a model node binding its tools, a ``ToolNode``, the loop
    between them (``tools_condition``) — no ``create_agent``, no middleware; with
    ``harness_tools``, ``await h.harness_tools()`` bound beside them (its large results kept);
    ``native``: LangChain tools of the graph's own, bound beside them, which the harness never
    made; ``unbound``: the features of the harness's tools it does not bind (``"runs"``)."""
    from langchain_core.messages import SystemMessage
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    model = PlannedChatModel(plan=plan, stall=stall)
    _saw(seen, model)
    given = await native_tools(h, *tools, framework="langgraph", without=unbound)
    built = [*bound_skills(skills), *given]
    if harness_tools:
        names = {t.name for t in built}
        built += [t for t in await h.harness_tools() if t.name not in names]
    built += native
    bound = model.bind_tools(built)

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke([SystemMessage(system), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(built))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(), tools


async def _deepagents(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
    checkpointer: Any = None,
) -> Built:
    """``create_deep_agent``; with ``checkpointer``, one of its own, which keeps its state (its
    files) where the harness does not carry it."""
    model = PlannedChatModel(plan=plan, stall=stall)
    _saw(seen, model)
    built = await native_tools(h, *tools, framework="deepagents")
    given = [*built, *bound_skills(skills)]
    agent = create_deep_agent(
        model=model, tools=given, system_prompt=system, checkpointer=checkpointer
    )
    return agent, tools


async def _openai_agents(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    model = PlannedModel(plan, stall=stall)
    _saw(seen, model)
    given = sk.function_tools(skills) if skills is not None else []
    return OpenAIAgent(name="worker", instructions=system, model=model, tools=given), tools


async def _claude(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    script = [
        {"cut": True}
        if (name, args) == CUT
        # Claude Code's own question tool: its built-in, run as the CLI runs it
        else {"builtin" if name == QUESTION_TOOL else "tool": name, "args": args}
        | ({"again": args.again} if isinstance(args, Reworded) else {})
        for name, args in plan
    ] + [{"text": FINAL}]
    if stall:
        script.insert(0, {"stall": stall})
    record = tmp / f"cli-{uuid.uuid4().hex[:6]}.json"
    _saw(seen, record)
    options = ClaudeAgentOptions(
        cli_path=CLI,
        system_prompt=system,
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(record),
            # each built-in it ran, with the arguments it ran with (a question's answers)
            "FAKE_CLAUDE_BUILTINS": str(record.with_suffix(".builtins.jsonl")),
        },
        # Claude Code in its sandbox, nothing let out: no command on the host to allow
        sandbox={"enabled": True, "allowUnsandboxedCommands": False},
        plugins=[sk.claude(skills)] if skills is not None else [],
    )
    return options, tools


async def _kimi(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    """Kimi Code itself (``kimi acp``), its model a planned endpoint (``tests.support.kimi``).
    Kimi keeps its own system prompt: ``system`` is not Kimi's to take."""
    from tests.support.kimi import KIMI_BIN, PlannedEndpoint, kimi_target, needs_kimi

    if KIMI_BIN is None and needs_kimi.args[0]:
        pytest.skip(needs_kimi.kwargs["reason"])
    endpoint = await PlannedEndpoint(plan, stall=stall).attached()
    _saw(seen, endpoint)
    allow_host(h)
    return kimi_target(endpoint, tmp / f"kimi-{uuid.uuid4().hex[:6]}", skills=skills), tools


async def _react_deep(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    """``ReAct`` on Deep Agents' files (the benchmark's ``react-deep``: a backend given)."""
    from trellis.harness.sandbox import default_files

    model = PlannedChat(plan, stall=stall)
    _saw(seen, model)
    return ReAct(system_prompt=system, model=model, backend=default_files(), skills=skills), tools


async def _sandbox_agent(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    stall: float = 0.0,
    skills: Any = None,
) -> Built:
    """The OpenAI Agents SDK's ``SandboxAgent`` as the benchmark's ``openai-sandbox`` arm builds
    it (``benchmark.cost.complex.sandbox_agent``): the SDK's ``Shell`` (its default capabilities
    that run on Chat Completions) and its ``Skills`` where given; its sandbox client is given on
    ``h.wrap`` (:func:`options_of`)."""
    from agents.sandbox import SandboxAgent
    from agents.sandbox.capabilities import Shell

    model = PlannedModel(plan, stall=stall)
    _saw(seen, model)
    capabilities = [Shell(), *([sk.openai(skills)] if skills is not None else [])]
    return SandboxAgent(
        name="worker", instructions=system, model=model, capabilities=capabilities
    ), tools


def options_of(target: Any) -> dict[str, Any]:
    """What ``target`` is wrapped with besides (``framework_options``): a ``SandboxAgent``'s
    sandbox, the SDK's own on this machine; nothing for any other agent."""
    from agents.sandbox import SandboxAgent

    if not isinstance(target, SandboxAgent):
        return {}
    from agents import RunConfig
    from agents.sandbox import SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    return {"run_config": RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))}


def bound_skills(skills: Any) -> list[Any]:
    """The skill tools a graph that binds its tools is given ``skills`` with
    (``skills.tools``); none without skills."""
    return sk.tools(skills) if skills is not None else []


def allow_host(h: Harness) -> None:
    """Kimi Code runs its shell in a folder of this machine: the test's deployment allows
    commands here (``TRELLIS_HOST_EXECUTION=allow``), said explicitly where the agent is built."""
    h.settings = h.settings.model_copy(update={"host_execution": "allow"})


def _saw(seen: list[Any] | None, model: Any) -> None:
    if seen is not None:
        seen.append(model)


BUILDERS: Final[dict[str, Builder]] = {
    "function": _function,
    "react": _react,
    "langgraph": _langgraph,
    "middleware": _middleware,
    "graph": _graph,
    "deepagents": _deepagents,
    "openai_agents": _openai_agents,
    "claude_agent_sdk": _claude,
    "kimi": _kimi,
}
#: The nine arms every use case is tested on alike: the one list the cross-arm tables are checked
#: against (``tests/unit/test_every_arm_tables.py``), each exclusion stated there with its reason.
NINE: Final = (
    "react", "react-deep", "middleware", "graph", "deepagents",
    "openai", "openai-sandbox", "claude", "kimi",
)  # fmt: skip
#: :data:`BUILDERS` and the benchmark's two arms it has no row for: ``ReAct`` on Deep Agents'
#: files and the OpenAI Agents SDK's ``SandboxAgent`` (wrapped with :func:`options_of`, its
#: shell on this machine: a test of it allows host commands).
ARMS: Final[dict[str, Builder]] = {
    **BUILDERS,
    "react-deep": _react_deep,
    "openai-sandbox": _sandbox_agent,
}
#: The two arms :data:`ARMS` adds, as test parameters (the ``SandboxAgent``'s marked
#: ``host_execution``: the ``harness`` fixture then allows its shell here).
MORE_ARMS: Final = [
    "react-deep",
    pytest.param("openai-sandbox", marks=pytest.mark.host_execution),
]
