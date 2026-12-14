"""Every tool call of a run is decided by the harness and says so in the run's record: on each
adapter, a call of each source — a harness tool, a framework's own tool, an MCP server's tool —
has a decision entry on the run's stream (governance's ``decision``, or its ``tool_notice`` of a
write it let run announced) naming the call's tool: a read its rules let run, and a call of the
graph's own state, too. Writes here run announced
(``writes_unasked``), so each call's entry is the notice governance gives it; a call with none
was not decided by the harness, or not recorded as decided."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Final

import pytest
from agents import Agent as OpenAIAgent
from agents import function_tool
from claude_agent_sdk import ClaudeAgentOptions, SandboxSettings
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain.agents import create_agent
from langchain_core.tools import tool as lc_tool

from tests.support.adapters import CLI, options_of
from tests.support.arm import arm, declaring, native_tools
from tests.support.planned import Call, PlannedChat, PlannedChatModel, PlannedModel
from trellis import Deny, Harness, Hooks, ReAct, mcp, middleware, stdio, tool
from trellis.contracts import RunEventType, RunStatus, ToolCall
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.events import DECISION, NOTICE
from trellis.harness.middleware import RunCheckpointer

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

SUPPORT: Final = Path(__file__).resolve().parents[1] / "support"
SERVER: Final = SUPPORT / "mcp_risks_server.py"
ACP_AGENT: Final = str(SUPPORT / "fake_acp_agent.py")
ADAPTERS: Final = (
    "react",
    "react-deep",
    "langgraph",
    "graph",
    "deepagents",
    "openai",
    "claude",
    "kimi",
)
#: every arm, as :func:`target_of` builds it: :data:`ADAPTERS` (its ``langgraph``: the harness's
#: tools converted once, no middleware; Kimi Code: its scripted stand-in), ``create_agent`` with
#: ``trellis.middleware()``, and the OpenAI Agents SDK's ``SandboxAgent`` (a shell here)
EVERY_ARM: Final = (
    *ADAPTERS,
    "middleware",
    pytest.param("openai-sandbox", marks=pytest.mark.host_execution),
)
#: the MCP server's ``note`` (not destructive: a write), as the harness names it
MCP_NOTE: Final = "ledger-note"


@tool(side_effects="write")
def jot(text: str) -> str:
    """Jot a line down.

    Args:
        text: The line.
    """
    return f"jotted {text}"


@tool(side_effects="read")
def peek(topic: str) -> str:
    """Look a topic up.

    Args:
        topic: The topic.
    """
    return f"{topic}: fine"


@lc_tool
def stamp(text: str) -> str:
    """Stamp a line.

    Args:
        text: The line.
    """
    return f"stamped {text}"


stamp.metadata = {"side_effects": "write"}


@function_tool
def seal(text: str) -> str:
    """Seal a line.

    Args:
        text: The line.
    """
    return f"sealed {text}"


async def by_hand(h: Harness, sources: list[Any], plan: list[Call]) -> Any:
    """A graph built by hand: a model node binding its tools (the sources' and ``stamp``), a
    ``ToolNode``, the loop between them — no ``create_agent``, no middleware."""
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    given = [*await native_tools(h, *sources, framework="langgraph"), stamp]
    bound = PlannedChatModel(plan=plan).bind_tools(given)

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(given))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


def ledger(tmp: Path) -> Any:
    return mcp(stdio(sys.executable, str(SERVER), env={"RAN": str(tmp / "ran")}), name="ledger")


#: each adapter's own tool, the call that makes it, and (for a CLI) its script step
OWN: Final[dict[str, Call]] = {
    "react": ("stamp", {"text": "a"}),
    "react-deep": ("stamp", {"text": "a"}),
    "langgraph": ("stamp", {"text": "a"}),
    "middleware": ("stamp", {"text": "a"}),
    "graph": ("stamp", {"text": "a"}),
    "deepagents": ("stamp", {"text": "a"}),
    "openai": ("seal", {"text": "a"}),
    "claude": ("Write", {"file_path": "note.txt", "content": "a"}),
    "kimi": ("Write", {"path": "note.txt", "content": "a"}),
    "openai-sandbox": ("exec_command", {"cmd": "echo a"}),
}


#: a call of the graph's own state (Deep Agents' files on its state backend): decided too
STATE: Final[dict[str, list[Call]]] = {
    "react-deep": [("write_file", {"file_path": "/n.txt", "content": "a"})],
    "deepagents": [("write_file", {"file_path": "/n.txt", "content": "a"})],
}


async def built(
    h: Harness, adapter: str, tmp: Path, plan: list[Call], hooks: list[Hooks] | None = None
) -> Any:
    """The agent of ``adapter`` with a harness tool, the MCP server's tools and its own tool,
    its model making ``plan``'s calls in order (``hooks``: the run's)."""
    sources = [jot, peek, ledger(tmp)]
    target = await target_of(h, adapter, tmp, plan, sources)
    wrapped = h.wrap(target, id="w", framework_options=options_of(target), hooks=hooks or [])
    return arm(wrapped, sources)


async def target_of(
    h: Harness, adapter: str, tmp: Path, plan: list[Call], sources: list[Any]
) -> Any:
    if adapter in ("react", "react-deep"):
        backend = StateBackend() if adapter == "react-deep" else None
        return ReAct("You work.", PlannedChat(plan), tools=[stamp], backend=backend)
    if adapter == "graph":
        return await by_hand(h, sources, plan)
    if adapter in ("langgraph", "deepagents", "middleware"):
        return await langchain_agent(h, adapter, plan, sources)
    if adapter in ("openai", "openai-sandbox"):
        return openai_agent(adapter, plan)
    return cli(h, adapter, tmp, plan, sources)


async def langchain_agent(h: Harness, adapter: str, plan: list[Call], sources: list[Any]) -> Any:
    """``create_agent`` given the harness's tools as the framework's own (or Deep Agents'),
    its own tool ``stamp`` — or, ``middleware``, given ``trellis.middleware()``: the run's tools
    come per model call, as ``ReAct``'s do."""
    model = PlannedChatModel(plan=plan)
    if adapter == "middleware":
        return create_agent(
            model, tools=[stamp], middleware=middleware(), checkpointer=RunCheckpointer()
        )
    given = [*await native_tools(h, *sources, framework=adapter), stamp]
    if adapter == "deepagents":
        return create_deep_agent(model=model, tools=given)
    return create_agent(model, tools=given)


def openai_agent(adapter: str, plan: list[Call]) -> Any:
    """An OpenAI Agents SDK agent, its own tool ``seal`` — or, a ``SandboxAgent``, its
    sandbox's shell."""
    if adapter == "openai":
        return OpenAIAgent(
            name="w", instructions="You work.", model=PlannedModel(plan), tools=[seal]
        )
    from agents.sandbox import SandboxAgent
    from agents.sandbox.capabilities import Shell

    return SandboxAgent(
        name="w", instructions="You work.", model=PlannedModel(plan), capabilities=[Shell()]
    )


def cli(h: Harness, adapter: str, tmp: Path, plan: list[Call], sources: list[Any]) -> Any:
    """Claude Code's or Kimi Code's scripted stand-in, its own tool one of its built-ins."""
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    steps = [
        {"builtin": name, "args": args, "ask": True}
        if name == "Write"
        else {"tool": name, "args": args}
        for name, args in plan
    ] + [{"text": "Done."}]
    if adapter == "claude":
        env = {
            "FAKE_CLAUDE_SCRIPT": json.dumps(steps),
            "FAKE_CLAUDE_RECORD": str(tmp / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp),
            "FAKE_CLAUDE_BUILTINS": str(tmp / "builtins.jsonl"),
        }
        sandboxed = SandboxSettings(enabled=True, allowUnsandboxedCommands=False)
        return ClaudeAgentOptions(cli_path=CLI, cwd=str(work), env=env, sandbox=sandboxed)
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(steps),
        "FAKE_ACP_RECORD": str(tmp / "record.json"),
        "KIMI_CODE_HOME": str(tmp / "home"),
    }
    return ACPAgent(command=(sys.executable, ACP_AGENT), env=env, cwd=str(work), profile=KIMI)


def undecided(events: list[Any]) -> list[str]:
    """The calls on the run's stream with no decision entry naming their tool, in order."""
    started = [e.data.get("tool") for e in events if e.type is RunEventType.TOOL_CALL_START]
    decided = [
        e.data.get("tool")
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("name") in (DECISION, NOTICE)
    ]
    missing: list[str] = []
    for name in started:
        if name in decided:
            decided.remove(name)  # one entry, one call
        else:
            missing.append(str(name))
    return missing


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_every_call_of_every_source_has_a_decision_entry(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    declaring(harness, stamp="write", seal="write", Write="write")
    plan: list[Call] = [("jot", {"text": "a"}), ("peek", {"topic": "a"}), (MCP_NOTE, {"n": 1}),
                        OWN[adapter], *STATE.get(adapter, ())]  # fmt: skip
    agent = await built(harness, adapter, tmp_path, plan)
    events = [e async for e in agent.stream("note a", user="u", thread="t")]
    ended = events[-1].data
    assert ended.get("status", RunStatus.SUCCESS.value) == RunStatus.SUCCESS.value, ended
    started = [e.data.get("tool") for e in events if e.type is RunEventType.TOOL_CALL_START]
    assert len(started) >= len(plan), started  # each source's call made
    assert undecided(events) == []


class Denies(Hooks):
    """Denies the calls of ``tools``."""

    def __init__(self, *tools: str) -> None:
        self.tools = tools

    async def before_tool(self, call: ToolCall) -> Deny | None:
        return Deny("not today") if call.tool in self.tools else None


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_a_call_a_hook_denies_has_its_decision_entry(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """A hook's ``Deny`` is the call's decision: its ``decision`` entry (``REJECT``) is on the
    run's stream, a harness tool's call and the framework's own alike."""
    declaring(harness, stamp="write", seal="write", Write="write")
    own = OWN[adapter]
    plan: list[Call] = [("peek", {"topic": "a"}), own]
    agent = await built(harness, adapter, tmp_path, plan, [Denies("peek", own[0])])
    events = [e async for e in agent.stream("note a", user="u", thread="t")]
    rejected = [
        e.data.get("tool")
        for e in events
        if e.type is RunEventType.CUSTOM
        and e.data.get("name") == DECISION
        and e.data.get("decision") == "REJECT"
    ]
    assert sorted(rejected) == sorted(["peek", own[0]])
    assert undecided(events) == []
