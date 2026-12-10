"""Hooks on every arm of the round and on the harness's own agents, scripted (no model, no real
CLI). Two kinds (``docs/research/native-features.md``, "Hooks"):

* the harness's (:class:`trellis.Hooks`: ``on_run_start``, ``on_run_end``, ``before_tool``,
  ``after_tool``, ``on_error``, ``on_output``): which fire, how often and in which order for
  each kind of tool — a team's, a harness helper, the framework's own, a sub-agent's — as they
  do today, the holes included (findings H1-H5);
* a framework's own (a team's LangChain/Deep Agents middleware): still called for every model
  call and every tool call beside the harness's.

Deep Agents' state tools (``write_todos``, the virtual files) are finding N4, pending another
change: no assertion here names them either way.
"""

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

#: Deep Agents' state tools and LangChain's planning tool (finding N4: not asserted here).
N4: Final = {"write_todos", "write_file", "read_file", "edit_file", "ls", "glob", "grep"}
B = "before"
A_ = "after"

#: (arm, case): the tools ``before_tool`` and ``after_tool`` saw, and the attempts (a paused
#: run's resumed attempt is one more), as they are today. Absent, by finding:
#: H1 ``query_result`` (every arm); H2 a Claude Code built-in's ``after_tool``; H3 a Kimi
#: built-in it does not ask about, and its sub-agent's calls; H4 an OpenAI handoff.
EXPECTED: Final[dict[tuple[str, str], tuple[list[str], list[str], int]]] = {
    ("react", "native-shell"): (["execute"], ["execute"], 1),
    ("react", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("react", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
    ("react-deep", "native-plan"): (["stock_level"] * 2, ["stock_level"] * 2, 1),
    ("react-deep", "native-subagent"): (["task", "stock_level"], ["stock_level", "task"], 1),
    ("react-deep", "native-files"): (["stock_level"], ["stock_level"], 1),
    ("react-deep", "native-shell"): (["execute"], ["execute"], 1),
    ("react-deep", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("react-deep", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
    ("langgraph", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
    ("graph", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
    ("deepagents", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
    ("langgraph", "native-plan"): (["stock_level"] * 2, ["stock_level"] * 2, 1),
    ("langgraph", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("graph", "native-plan"): (["stock_level"] * 2, ["stock_level"] * 2, 1),
    ("graph", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("deepagents", "native-plan"): (["stock_level"] * 2, ["stock_level"] * 2, 1),
    ("deepagents", "native-subagent"): (["task", "stock_level"], ["stock_level", "task"], 1),
    ("deepagents", "native-files"): (["stock_level"], ["stock_level"], 1),
    ("deepagents", "native-shell"): (["execute"], ["execute"], 1),
    ("deepagents", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("openai", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("openai", "native-handoff"): (["stock_level"], ["stock_level"], 1),
    ("openai", "native-agent-tool"): (["stock_level", "ask_report_writer"],
                                      ["stock_level", "ask_report_writer"], 1),
    ("openai", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
    ("claude", "native-plan"): (["TodoWrite", "stock_level", "stock_level"],
                                ["stock_level", "stock_level"], 1),
    ("claude", "native-subagent"): (["Agent", "stock_level"], ["stock_level"], 1),
    ("claude", "native-files"): (["stock_level", "Write", "Read"], ["stock_level"], 1),
    ("claude", "native-shell"): (["Bash"], [], 1),
    ("claude", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("claude", "native-plan-mode"): (["ExitPlanMode", "stock_level"], ["stock_level"], 2),
    ("claude", "hitl-cli-approve"): (["Write"], [], 2),
    ("claude", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
    ("kimi", "native-plan"): (["stock_level"] * 2, ["stock_level"] * 2, 1),
    ("kimi", "native-subagent"): ([], [], 1),
    ("kimi", "native-files"): (["stock_level"], ["stock_level"], 1),
    ("kimi", "native-shell"): ([], [], 1),
    ("kimi", "layers-large"): (["sales_rows"], ["sales_rows"], 1),
    ("kimi", "native-plan-mode"): (["stock_level"], ["stock_level"], 2),
    ("kimi", "hitl-cli-approve"): (["Write"], [], 2),
    ("kimi", "hitl-ask"): (["ask_user", "stock_level"], ["ask_user", "stock_level"], 2),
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
    before, after, attempts = EXPECTED[(arm, cid)]
    deep = arm in ("react-deep", "deepagents", "langgraph", "graph")
    seen = [(k, n) for k, n in hooks.seen if not (deep and n in N4)]
    # each attempt: one start, one end, every tool hook between them
    marks = [k for k, _ in seen if k in ("start", "end")]
    assert marks == ["start", "end"] * attempts, seen
    assert seen[0][0] == "start" and seen[-1][0] == "end", seen
    assert len({n for k, n in seen if k == "start"}) == 1  # one run, its attempts
    got_before = [n for k, n in seen if k == B]
    got_after = [n for k, n in seen if k == A_]
    assert collections.Counter(got_before) == collections.Counter(before), seen
    assert collections.Counter(got_after) == collections.Counter(after), seen
    # an after_tool only for a call before_tool saw first
    pending: collections.Counter[str] = collections.Counter()
    for k, n in seen:
        if k == B:
            pending[n] += 1
        elif k == A_:
            assert pending[n] > 0, (n, seen)
            pending[n] -= 1
    assert "query_result" not in got_before  # H1, every arm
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
    called for every model call. Outside the harness's, it sees every tool call too — the
    team's, the harness's helpers and the framework's own (Deep Agents' ``write_todos``).
    Inside it (finding H5, as it is today), it never sees a call of the run's toolbox — the
    harness's helpers, and on ``ReAct`` the team's own tools too: ``HarnessTools`` answers
    those itself, never calling on (middleware.py:1928)."""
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

            target = create_deep_agent(model=model, tools=[lc_stock],
                                       middleware=[team, *middleware()])  # fmt: skip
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
    toolbox = ["stock", "list_runs"]
    if framework.startswith("create_") and not framework.endswith("inside"):
        assert team.calls == [c[0] for c in plan], team.calls
    elif framework == "create_agent-inside":  # H5: the graph's own tool reaches it, a helper not
        assert team.calls == ["stock"], team.calls
    else:  # H5: ReAct's tools are the run's toolbox: none of their calls reaches it
        assert not set(team.calls) & set(toolbox), team.calls
    # the harness's own hooks: the team's tool and its helper (write_todos is N4: not asserted)
    assert [n for k, n in hooks.seen if k == B and n not in N4] == toolbox
