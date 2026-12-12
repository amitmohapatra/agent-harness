"""Hooks on every arm of the round and on the harness's own agents, scripted (no model, no real
CLI). Two kinds (``docs/research/native-features.md``, "Hooks"):

* the harness's (:class:`trellis.Hooks`: ``on_run_start``, ``on_run_end``, ``before_tool``,
  ``after_tool``, ``on_error``, ``on_output``): which fire, how often and in which order for
  each kind of tool — a team's, a harness helper, the framework's own, a sub-agent's — as they
  do today, the holes included (findings H1-H5);
* a framework's own (a team's LangChain/Deep Agents middleware): still called for every model
  call and every tool call beside the harness's.

Every tool call a hook sees has one ``before_tool`` and one ``after_tool`` — a team's, a
harness helper or reader, the framework's own (Claude Code's built-ins, Deep Agents' state
tools), a sub-agent's, an OpenAI handoff (H4, closed) — but the hole still open: H3 (a Kimi
built-in it does not ask about, and its sub-agent's calls)."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Final

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware

from tests.support.chat_model import ScriptedChatModel
from tests.support.native_arms import run_arm
from tests.unit.test_bench_native import (
    cli_roots,  # noqa: F401 - the fixture
    offline,  # noqa: F401 - the fixture
)
from tests.unit.test_native_own_agents import VARIANTS, _run, stock
from trellis import Harness, Hooks, ReAct, Settings
from trellis.contracts import RunStatus

B = "before"
A_ = "after"

#: (arm, case): the tools ``before_tool`` saw — and ``after_tool``, the same, once each — and
#: the attempts (a paused run's resumed attempt is one more). Absent, by finding: H3 a Kimi
#: built-in it does not ask about, and its sub-agent's calls. An OpenAI handoff is a call (H4).
EXPECTED: Final[dict[tuple[str, str], tuple[list[str], int]]] = {
    ("react", "native-shell"): (["execute"], 1),
    ("react", "layers-large"): (["sales_rows", "query_result"], 1),
    ("react", "hitl-ask"): (["ask_user", "stock_level"], 2),
    ("react-deep", "native-plan"): (["write_todos", "stock_level", "stock_level"], 1),
    ("react-deep", "native-subagent"): (["task", "stock_level"], 1),
    ("react-deep", "native-files"): (["stock_level", "write_file", "read_file"], 1),
    ("react-deep", "native-shell"): (["execute"], 1),
    ("react-deep", "layers-large"): (["sales_rows", "query_result"], 1),
    ("react-deep", "hitl-ask"): (["ask_user", "stock_level"], 2),
    ("langgraph", "hitl-ask"): (["ask_user", "stock_level"], 2),
    ("graph", "hitl-ask"): (["ask_user", "stock_level"], 2),
    ("deepagents", "hitl-ask"): (["ask_user", "stock_level"], 2),
    ("langgraph", "native-plan"): (["write_todos", "stock_level", "stock_level"], 1),
    ("langgraph", "layers-large"): (["sales_rows", "query_result"], 1),
    ("graph", "native-plan"): (["write_todos", "stock_level", "stock_level"], 1),
    ("graph", "layers-large"): (["sales_rows", "query_result"], 1),
    ("deepagents", "native-plan"): (["write_todos", "stock_level", "stock_level"], 1),
    ("deepagents", "native-subagent"): (["task", "stock_level"], 1),
    ("deepagents", "native-files"): (["stock_level", "write_file", "read_file"], 1),
    ("deepagents", "native-shell"): (["execute"], 1),
    ("deepagents", "layers-large"): (["sales_rows", "query_result"], 1),
    ("openai", "layers-large"): (["sales_rows", "query_result"], 1),
    ("openai", "native-handoff"): (["stock_level", "transfer_to_report_writer"], 1),
    ("openai", "native-agent-tool"): (["stock_level", "ask_report_writer"], 1),
    ("openai", "hitl-ask"): (["ask_user", "stock_level"], 2),
    # the benchmark's SandboxAgent is built without the case's handoffs (``complex.py``,
    # ``target_of``: ``sandbox_agent``); its handoff hooked: ``test_openai_handoffs_decided``
    ("openai-sandbox", "layers-large"): (["sales_rows", "query_result"], 1),
    ("openai-sandbox", "hitl-ask"): (["ask_user", "stock_level"], 2),
    ("claude", "native-plan"): (["TodoWrite", "stock_level", "stock_level"], 1),
    ("claude", "native-subagent"): (["Agent", "stock_level"], 1),
    ("claude", "native-files"): (["stock_level", "Write", "Read"], 1),
    ("claude", "native-shell"): (["Bash"], 1),
    ("claude", "layers-large"): (["sales_rows", "query_result"], 1),
    ("claude", "native-plan-mode"): (["ExitPlanMode", "stock_level"], 2),
    ("claude", "hitl-cli-approve"): (["Write"], 2),
    ("claude", "hitl-ask"): (["ask_user", "stock_level"], 2),  # the declared ask: the one ask
    ("kimi", "native-plan"): (["stock_level"] * 2, 1),
    ("kimi", "native-subagent"): ([], 1),
    ("kimi", "native-files"): (["stock_level"], 1),
    ("kimi", "native-shell"): ([], 1),
    ("kimi", "layers-large"): (["sales_rows", "query_result"], 1),
    ("kimi", "native-plan-mode"): (["stock_level"], 2),
    ("kimi", "hitl-cli-approve"): (["Write"], 2),
    ("kimi", "hitl-ask"): (["ask_user", "stock_level"], 2),  # the declared ask: the one ask
}  # fmt: skip


class Recorder(Hooks):
    """Every harness hook as it fires, in order."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []
        self.outputs = 0
        self.errors: list[str] = []

    async def on_run_start(self, run: Any) -> None:
        self.seen.append(("start", run.run_id))

    async def on_run_end(self, run: Any, result: Any) -> None:
        self.seen.append(("end", run.run_id))

    async def before_tool(self, call: Any) -> None:
        self.seen.append((B, call.tool))

    async def after_tool(self, call: Any, outcome: Any) -> Any:
        self.seen.append((A_, call.tool))
        return outcome

    async def on_error(self, stage: Any, error: Exception) -> None:
        self.errors.append(str(stage))

    def on_output(self, item: Any) -> Any:
        self.outputs += 1
        return item


async def _hooked(arm: str, cid: str, tmp: Path) -> tuple[dict[str, Any], Recorder]:
    hooks = Recorder()
    row, _ = await run_arm(arm, cid, tmp, hooks=[hooks])
    return row, hooks


@pytest.mark.parametrize(("arm", "cid"), sorted(EXPECTED))
async def test_the_harness_hooks_on_every_kind_of_tool_of_every_arm(
    arm: str,
    cid: str,
    cli_roots: Path,  # noqa: F811 - the fixture
) -> None:
    row, hooks = await _hooked(arm, cid, cli_roots)
    assert [t["status"] for t in row["turns"]] == ["SUCCESS"], row["turns"]
    tools, attempts = EXPECTED[(arm, cid)]
    seen = hooks.seen
    # each attempt: one start, one end, every tool hook between them
    marks = [k for k, _ in seen if k in ("start", "end")]
    assert marks == ["start", "end"] * attempts, seen
    assert seen[0][0] == "start" and seen[-1][0] == "end", seen
    assert len({n for k, n in seen if k == "start"}) == 1  # one run, its attempts
    got_before = [n for k, n in seen if k == B]
    got_after = [n for k, n in seen if k == A_]
    # every call: exactly one before_tool and one after_tool
    assert collections.Counter(got_before) == collections.Counter(tools), seen
    assert collections.Counter(got_after) == collections.Counter(tools), seen
    # an after_tool only for a call before_tool saw first
    pending: collections.Counter[str] = collections.Counter()
    for k, n in seen:
        if k == B:
            pending[n] += 1
        elif k == A_:
            assert pending[n] > 0, (n, seen)
            pending[n] -= 1
    assert not +pending, seen
    # the answer, once (a paused attempt returns none); no failure to report
    assert hooks.outputs == 1 and not hooks.errors


# --------------------------------------------------------------------------- own agents
@pytest.mark.parametrize("variant", VARIANTS)
async def test_the_harness_hooks_see_a_team_tool_an_mcp_tool_and_the_helpers_once_each(
    variant: str,
) -> None:
    """ReAct's own: a team tool, an MCP server's, and the harness helpers ``list_runs`` and
    ``schedule_task`` — each one ``before_tool`` and one ``after_tool``, in order."""
    import sys

    from trellis import mcp, stdio

    server = mcp(stdio(sys.executable, str(Path(__file__).parents[1] / "support" /
                                          "mcp_server.py")), name="notes")  # fmt: skip
    turns = [("stock", {"sku": "a"}), ("notes-whoami", {}), ("list_runs", {}),
             ("schedule_task", {"task": "count a", "when": "every Monday at 9"}), "done"]  # fmt: skip
    hooks = Recorder()
    _, [done] = await _run(variant, turns, tools=[stock, server], hooks=[hooks])
    assert done.status is RunStatus.SUCCESS, done.error
    tools = [(k, n) for k, n in hooks.seen if k in (B, A_)]
    assert tools == [(B, "stock"), (A_, "stock"), (B, "notes-whoami"), (A_, "notes-whoami"),
                     (B, "list_runs"), (A_, "list_runs"), (B, "schedule_task"),
                     (A_, "schedule_task")]  # fmt: skip
    assert [k for k, _ in hooks.seen if k in ("start", "end")] == ["start", "end"]
    assert hooks.outputs == 1 and not hooks.errors


# --------------------------------------------------------------------------- framework's own
class Team(AgentMiddleware):  # type: ignore[type-arg]
    """A team's own middleware: every model call and every tool call it is handed."""

    def __init__(self) -> None:
        super().__init__()
        self.models = 0
        self.calls: list[str] = []

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self.models += 1
        return await handler(request)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        self.calls.append(request.tool_call["name"])
        return await handler(request)


#: Where a team's middleware sits beside the harness's: outside it (``[team, *middleware()]``),
#: or inside it (``[*middleware(), team]``; ``ReAct(middleware=)``, react.py ``stacked``).
FRAMEWORKS: Final = ("create_agent", "create_deep_agent", "create_agent-inside", "react",
                     "react-deep")  # fmt: skip


@pytest.mark.parametrize("framework", FRAMEWORKS)
async def test_a_teams_own_middleware_beside_the_harnesss(framework: str) -> None:
    """The team's middleware beside the harness's (``trellis.middleware()``, or ReAct's own):
    called for every model call and, wherever it stands — outside the harness's or inside it
    (finding H5) —, for every tool call: the team's, the harness's helpers and the framework's
    own (Deep Agents' ``write_todos``). The harness's hooks see each call once too."""
    from langchain_core.tools import StructuredTool

    from trellis import middleware

    lc_stock = StructuredTool.from_function(
        lambda sku: 7, name="stock", description="Units of a SKU in stock.",
        args_schema={"type": "object", "properties": {"sku": {"type": "string"}},
                     "required": ["sku"]},
        metadata={"side_effects": "read"},
    )  # fmt: skip
    team = Team()
    hooks = Recorder()
    plan: list[Any] = [("stock", {"sku": "a"}), ("list_runs", {})]
    deep = framework in ("create_deep_agent", "react-deep")
    if deep:
        plan.append(("write_todos", {"todos": [{"content": "count a", "status": "pending"}]}))
    model = ScriptedChatModel(turns=[*plan, "done"])
    h = Harness(config=Settings(host_execution="allow"), memory=False, gateway=False)
    try:
        if framework == "create_agent":
            target: Any = create_agent(model, tools=[lc_stock], middleware=[team, *middleware()])
        elif framework == "create_agent-inside":
            target = create_agent(model, tools=[lc_stock], middleware=[*middleware(), team])
        elif framework == "create_deep_agent":
            from deepagents import create_deep_agent
            from langchain.agents.middleware import TodoListMiddleware

            # Deep Agents' planning, as a team adds it (docs/frameworks/deepagents.md): its
            # ``create_deep_agent`` has no ``write_todos`` of its own
            deep_middleware: list[Any] = [TodoListMiddleware(), team, *middleware()]
            target = create_deep_agent(model=model, tools=[lc_stock], middleware=deep_middleware)
        else:
            kw: dict[str, Any] = {}
            if framework == "react-deep":
                from trellis.harness.automatic import JournalBackend

                kw["backend"] = JournalBackend()
            target = ReAct("s", model, tools=[stock], middleware=[team], **kw)
        agent = h.wrap(target, id=f"team-{framework}", hooks=[hooks])
        done = await agent.run("go", user="u", thread="t")
    finally:
        await h.aclose()
    assert done.status is RunStatus.SUCCESS, done.error
    assert team.models == len(plan) + 1, team.models
    called = [c[0] for c in plan]
    assert team.calls == called, team.calls
    # the harness's own hooks: every call, the framework's own write_todos too
    assert [n for k, n in hooks.seen if k == B] == called, hooks.seen
    assert [n for k, n in hooks.seen if k == A_] == called, hooks.seen
