"""Test setup for what the public API leaves to an agent's builder.

* :func:`arm` gives a wrapped agent the tools the harness runs for it — what ``ReAct(tools=,
  subagents=)`` declares, and what a function target's code adds with ``agent.tools.use`` —
  whatever its target, so one test reads the same against every framework;
* :func:`native_tools` builds a framework's own tools from the harness's sources (functions,
  ``mcp(...)``, the virtual key's MCP tools, the memory tools), each call going through the
  harness's bridge — a graph built with them, armed with the same sources, is governed as a
  ``ReAct`` is;
* :func:`with_governance` makes ``governance`` the harness's for every tenant (a catalog in process,
  instead of the memory service's);
* :func:`declaring` gives a harness a catalog that says what tools nobody could declare in code
  do (an OpenAI Agents ``FunctionTool``): without it each of their calls asks a person;
* :func:`writes_unasked_here` is the ``writes_unasked`` fixture in a process a test starts (a
  worker): the fixture names it to its subprocesses (:data:`WRITES_UNASKED`).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any, Final

from tests.support.catalog import FakeCatalog
from trellis import Harness, Hooks
from trellis.harness.adapters import convert
from trellis.harness.agent import Agent
from trellis.harness.features import features
from trellis.harness.governance import Governance, decision
from trellis.harness.governance.catalog import Rule
from trellis.harness.journal import call_key
from trellis.harness.own_runs import runs_tools
from trellis.harness.sandbox import code_for, given_code
from trellis.harness.schedules import schedule_tools
from trellis.harness.skills import SkillTools
from trellis.harness.tools.sources import as_source

#: The native tool format each framework's agents are built with.
FORMATS: Final = {
    "langgraph": "langchain",
    "deepagents": "langchain",
    "openai_agents": "openai_agents",
    "claude_agent_sdk": "claude",
    "claude": "claude",
}


def arm(agent: Agent, tools: Sequence[Any]) -> Agent:
    """``agent`` with ``tools`` as the tools the harness runs for it, and the shell the harness
    gives it by itself chosen again (``sandbox.code_for``), as for tools its builder declares:
    none where ``tools`` bring a sandbox of their own (``sandbox().tools()``). The skill tools
    ``h.wrap`` gave it for the skills it carries (``skills.give``) are kept."""
    given = [s for s in agent.sources if isinstance(s, SkillTools)]
    agent.sources = [*(as_source(t) for t in tools), *given]
    # chosen as at construction: the shell given then is not a sandbox the agent brings
    agent.code, agent._code_tools = None, []
    agent.code, agent._code_tools = code_for(agent)
    return agent


def with_governance[H: Harness](harness: H, governance: Governance) -> H:
    """``harness`` with ``governance`` for every tenant."""
    harness._governance_given = governance
    return harness


def declaring[H: Harness](harness: H, **risks: Any) -> H:
    """``harness`` with a catalog in process that says each named tool's risk (``read``,
    ``write``, ``irreversible``), or its whole ``Rule`` (an ``approve_when`` too)."""
    rules = {name: r if isinstance(r, Rule) else Rule(r) for name, r in risks.items()}
    return with_governance(harness, Governance(FakeCatalog(rules)))


async def resolved(h: Harness, *sources: Any, without: Collection[str] = ()) -> list[Any]:
    """The tools an agent with ``sources`` is given once: theirs and the MCP tools the virtual
    key allows (as Code Mode's, when on), less the parts ``without`` names."""
    off = features(without)
    box = h._toolbox([as_source(s) for s in sources], tenant=await h._tenant(), without=off)
    return [t for t in await box.tools(code_mode="code_mode" not in off) if t.feature not in off]


async def native_tools(
    h: Harness, *sources: Any, framework: str, without: Collection[str] = ()
) -> Any:
    """``sources``, the MCP tools the virtual key allows, — memory on — the memory tools, the
    schedule tools and the shell the harness gives an agent by itself (``given_code``: none
    where the deployment gives none), as ``h.harness_tools()`` has them, as ``framework``'s own
    tools (one in-process MCP server for Claude)."""
    off = features(without)
    tenant = await h._tenant()
    tools = await resolved(h, *sources, without=without)
    if h.memory is not None and "memory_pull" not in off:
        scope = h.memory.scoped(tenant)
        tools.extend(t for t in await h._pull_tools(scope) if t.feature not in off)
    if "runs" not in off:
        tools.extend([*schedule_tools(), *runs_tools()])
    if "code" not in off:
        tools.extend(given_code(h.settings.host_execution))
    return convert(FORMATS[framework], tools)  # type: ignore[arg-type]


#: The variable the ``writes_unasked`` fixture sets, so a process the test starts (a worker
#: serving its agents) runs a ``write`` announced, unasked, as the test's own process does.
WRITES_UNASKED: Final = "TRELLIS_TEST_WRITES_UNASKED"


def writes_unasked_here(environ: Any) -> None:
    """In a process a test started: a ``write`` runs announced, unasked, when the test that
    started it has the ``writes_unasked`` fixture (``environ`` names it: :data:`WRITES_UNASKED`)."""
    if environ.get(WRITES_UNASKED):
        decision.ACTIONS["write"] = decision.Action.ANNOUNCE


class Watching(Hooks):
    """A tool hook that lets every call through as it was made (an audit trail's): the calls
    its ``before_tool`` saw, in order."""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    async def before_tool(self, call: Any) -> None:
        self.calls.append(call)

    @property
    def seen(self) -> list[str]:
        """The tools of the calls it saw, in order."""
        return [call.tool for call in self.calls]


class Governed(Hooks):
    """The calls a run governed (``bridge.call``: each a step keyed for its service, however
    it ended) — not a framework's own state tool's, recorded as the framework ran it with no
    key, never governed (``middleware._scratch_recorded``)."""

    def __init__(self) -> None:
        self.keys: set[str] = set()
        #: the run's recorded steps, by tool, at its last end
        self.steps: list[str] = []

    async def on_run_end(self, run: Any, result: Any) -> None:
        trajectory = run.replay.journal.trajectory
        self.keys |= {call_key(c.tool, c.args) for c, _ in trajectory if c.idempotency_key}
        self.steps = [c.tool for c, _ in trajectory]

    def of(self, calls: Sequence[tuple[str, dict[str, Any]]]) -> list[str]:
        """The tools of ``calls`` the run governed, in order."""
        return [name for name, args in calls if call_key(name, args) in self.keys]
