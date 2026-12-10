"""The harness's core layers on every arm of the round, scripted (no model, no real CLI): the
items of ``docs/research/native-features.md``'s "Harness layers per arm" no case, matrix cell or
earlier test proved (``benchmark.cost.native_surface.LAYERS``).

* a token budget (``Budget(max_tokens=)``) stops a run on every in-process arm;
* a cost budget (``Budget(max_cost=)``) stops a run where the run's replies carry a cost: a
  LangChain arm's from the gateway (its ``usage.cost``, here given as the gateway would) and
  Claude Code's from the CLI; an OpenAI agent's and Kimi Code's replies are accounted with
  no cost at all, so a cost budget never stops them (finding N8: documented here as it is);
* Kimi Code's two threads of one user are two sessions, neither told the other's words;
* ``Agent.native_tools``: the framework's own tools the harness lists (and the catalog governs),
  less the harness's own.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Final

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import native
from benchmark.cost import run as runner
from tests.support.native_arms import ARMS, CLIS, IN_PROCESS, run_arm
from trellis import Budget, Settings
from trellis.contracts import RunStatus
from trellis.harness import budget as budget_module

A: Final = native.A
SUPPORT: Final = Path(__file__).resolve().parents[1] / "support"
FAKE_ACP: Final = str(SUPPORT / "fake_acp_agent.py")
LANGCHAIN: Final = ("react", "react-deep", "langgraph", "graph", "deepagents")
LOOKUP: Final = cx.Case(
    "budget-lookup", "native", 1,
    (cx.Turn(f"How many units of {A} are on hand in all regions?",
             ((("stock_level", {"sku": A}),), (("stock_level", {"sku": native.B}),)),
             cx.count(314)),),
)  # fmt: skip


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))


async def _budgeted(arm: str, limit: Budget) -> dict[str, Any]:
    """``LOOKUP`` on ``arm`` with the budget ``limit``: its row."""
    model = cx.scripted_model(LOOKUP)
    model.turns.append(model.turns[-1])  # the answer of a run stopped at its budget
    row, _ = await run_arm(arm, LOOKUP, model=model, budget=limit)
    return row


def _stopped(row: dict[str, Any]) -> bool:
    """Whether the run ended at its budget: ``PARTIAL`` (``budget.stopped``)."""
    return bool(row["turns"][0]["status"] == "PARTIAL")


@pytest.mark.parametrize("arm", IN_PROCESS)
async def test_a_token_budget_stops_the_run_on_every_in_process_arm(arm: str) -> None:
    row = await _budgeted(arm, Budget(max_tokens=10))
    assert _stopped(row), (row["turns"][0]["status"], row["turns"][0].get("error"))
    roomy = await _budgeted(arm, Budget(max_tokens=10_000_000))
    assert roomy["turns"][0]["status"] == "SUCCESS"


@pytest.mark.parametrize("arm", LANGCHAIN)
async def test_a_cost_budget_stops_a_langchain_arm_on_the_gateways_cost(
    arm: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each reply costing what a gateway says (``usage.cost.total_cost``, 0.6 here): past a
    budget of 1.0 the run stops; with room it does not."""
    monkeypatch.setattr(budget_module, "gateway_cost", lambda metadata: 0.6)
    row = await _budgeted(arm, Budget(max_cost=1.0))
    assert _stopped(row)
    roomy = await _budgeted(arm, Budget(max_cost=100.0))
    assert roomy["turns"][0]["status"] == "SUCCESS"


async def test_a_cost_budget_never_stops_an_openai_agent_its_replies_carry_no_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding N8 (as it is today): an OpenAI agent's usage is accounted without a cost
    (``hooks/openai_agents.py`` ``counted``), so even a gateway that prices each reply leaves
    ``max_cost`` unspent."""
    monkeypatch.setattr(budget_module, "gateway_cost", lambda metadata: 0.6)
    row = await _budgeted("openai", Budget(max_cost=0.000001))
    assert row["turns"][0]["status"] == "SUCCESS" and not _stopped(row)


# --------------------------------------------------------------------------- the CLIs
async def test_a_budget_never_stops_a_claude_code_query_it_is_charged_at_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding N9 (as it is today): a query's replies are noted as they come
    (``adapters/claude.py`` ``replied``) but accounted only at its result (``ended`` ->
    ``_spent``), never checked against the run's cap, nor handed to the CLI as its
    ``max_budget_usd``: in a process of its own or a conversation's live one (kept for the
    conversation: ``test_claude.py``) alike, the run ends ``SUCCESS`` past its cap, a cost
    cap or a token cap. Only a background task is stopped at it
    (``bridges/claude_live.py`` ``_charge``; ``test_claude_background_session.py``)."""
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.adapters import CLI

    costs: list[float] = []
    account = budget_module.account
    monkeypatch.setattr(budget_module, "account",
                        lambda run, **kw: (costs.append(kw["cost"] or 0.0), account(run, **kw)))  # fmt: skip
    script = [{"tool": "list_runs", "args": {}}, {"tool": "list_runs", "args": {}},
              {"text": "done"}]  # fmt: skip
    h = runner.harness()
    try:
        ended: dict[str, tuple[RunStatus, float]] = {}
        for name, thread, limit in (("none", None, Budget(max_cost=0.5)),
                                    ("t1", "t1", Budget(max_cost=0.5)),
                                    ("tokens", None, Budget(max_tokens=1))):  # fmt: skip
            costs.clear()
            options = ClaudeAgentOptions(cli_path=CLI, cwd=str(tmp_path), model="m", env={
                "FAKE_CLAUDE_SCRIPT": json.dumps(script), "FAKE_CLAUDE_COST": "0.4",
                "FAKE_CLAUDE_RECORD": str(tmp_path / f"r{name}.json"),
                "FAKE_CLAUDE_SESSIONS": str(tmp_path / f"s{name}"),
                "FAKE_CLAUDE_BUILTINS": str(tmp_path / f"b{name}.jsonl")})  # fmt: skip
            agent = h.wrap(options, id=f"cost-{name}", budget=limit)
            done = await agent.run("go", user="u", thread=thread)
            ended[name] = (done.status, sum(costs))
    finally:
        await h.aclose()
    assert ended["none"][0] is RunStatus.SUCCESS and ended["none"][1] > 0.5, ended
    assert ended["t1"][0] is RunStatus.SUCCESS and ended["t1"][1] > 0.5, ended
    assert ended["tokens"][0] is RunStatus.SUCCESS, ended  # a token cap alike


def _kimi(tmp: Path, script: list[dict[str, Any]], **kw: Any) -> Any:
    from trellis.harness.adapters.acp import kimi

    agent = kimi(model="scripted", cwd=str(tmp), command=sys.executable, env={
        "FAKE_ACP_SCRIPT": json.dumps(script), "FAKE_ACP_RECORD": str(tmp / "record.json"),
        "KIMI_CODE_HOME": str(tmp / "home")}, **kw)  # fmt: skip
    return dataclasses.replace(agent, command=(sys.executable, FAKE_ACP))


async def test_a_cost_budget_never_stops_kimi_code_its_usage_carries_no_cost(
    tmp_path: Path,
) -> None:
    """Finding N8 (as it is today): Kimi's usage, from its log or ACP's answer, is accounted
    without a cost (``adapters/acp.py`` ``_answered_usage``, ``bridges/acp_live.py``)."""
    script = [{"prompt_usage": {"inputTokens": 900, "outputTokens": 100, "totalTokens": 1000}},
              {"text": "done"}]  # fmt: skip
    h = runner.harness()
    h.settings = h.settings.model_copy(update={"host_execution": "allow"})
    try:
        agent = h.wrap(_kimi(tmp_path, script), id="kimi-cost", budget=Budget(max_cost=1e-9))
        done = await agent.run("go", user="u")
    finally:
        await h.aclose()
    assert done.status is RunStatus.SUCCESS, done.error


async def test_kimis_two_threads_of_one_user_are_two_sessions_apart(tmp_path: Path) -> None:
    script = [{"text": "noted"}]
    h = runner.harness()
    h.settings = h.settings.model_copy(update={"host_execution": "allow"})
    try:
        agent = h.wrap(_kimi(tmp_path, script), id="kimi-threads")
        first = await agent.run("The code word is heron.", user="u", thread="a")
        second = await agent.run("What is the code word?", user="u", thread="b")
    finally:
        await h.aclose()
    assert first.status is RunStatus.SUCCESS and second.status is RunStatus.SUCCESS
    seen = json.loads((tmp_path / "record.json").read_text())
    assert len({s["id"] for s in seen["sessions"]}) == 2
    assert "heron" not in seen["prompts"][-1]


@pytest.mark.parametrize("mode", ["queue", "interrupt", "steer"])
async def test_a_message_to_a_busy_kimi_conversation(tmp_path: Path, mode: str) -> None:
    """The scripted Kimi Code working on its turn (a stall): a second message queued waits for
    it and is its own turn; one that interrupts cancels it and is answered; one that steers
    waits its turn, as ACP takes no message inside a turn (``adapters/acp.py`` ``steers``)."""
    script = [{"stall": 1.5}, {"text": "done"}]
    h = runner.harness()
    h.settings = h.settings.model_copy(update={"host_execution": "allow"})
    try:
        agent = h.wrap(_kimi(tmp_path, script), id=f"kimi-busy-{mode}")
        first = asyncio.create_task(agent.run("Look it up.", user="u", thread="t"))
        await asyncio.sleep(0.6)
        second = await agent.run("Also say hello.", user="u", thread="t", mode=mode)
        a = await first
    finally:
        await h.aclose()
    assert not agent.adapter.steers(agent.target)
    assert second.status is RunStatus.SUCCESS and second.run_id != a.run_id, second.error
    prompts = json.loads((tmp_path / "record.json").read_text())["prompts"]
    if mode == "interrupt":  # a new session told the first turn was cancelled (finding N7)
        assert a.status is RunStatus.CANCELLED
        assert "Look it up." in prompts[-1] and "cancelled" in prompts[-1]
        return
    assert a.status is RunStatus.SUCCESS
    assert len(prompts) == 2 and "Also say hello." in prompts[1]
    assert "Also say hello." not in prompts[0]  # its own prompt: never steered into the first


# --------------------------------------------------------------------------- native tools
@pytest.mark.parametrize("arm", ARMS)
async def test_the_frameworks_own_tools_the_harness_lists(
    arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Agent.native_tools`` on every arm: Claude Code's and Kimi Code's built-ins (less the
    ones turned off), Deep Agents' own; none for a hand-built graph's or an OpenAI agent's
    beyond their own tools — never a harness tool."""
    from trellis.harness.agent import Agent

    listed: list[set[str]] = []
    real = Agent.native_tools

    async def spy(self: Any, runtime: Any) -> Any:
        found = await real(self, runtime)
        listed.append(set(found))
        return found

    monkeypatch.setattr(Agent, "native_tools", spy)
    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path / "kimi"))
    row, _ = await run_arm(arm, "native-shell", tmp_path)
    assert [t["status"] for t in row["turns"]] == ["SUCCESS"], row["turns"]
    names = set().union(*listed) if listed else set()
    harness_tools = {"schedule_task", "list_schedules", "update_schedule", "cancel_schedule",
                     "list_runs", "query_result", "sandbox_exec"}  # fmt: skip
    # Finding N10 (as it is today): a hand-built graph binds the harness's tools
    # (``h.harness_tools()``), and its readers are listed as the graph's own, published to the
    # catalog as native (``agent.py`` ``native_tools`` leaves out only the run's toolbox).
    assert names & harness_tools == ({"query_result"} if arm == "graph" else set())
    if arm == "graph":
        assert "read_file" in names
    if arm in CLIS:
        assert {"Bash", "Read", "Write"} <= names and "CronCreate" not in names, sorted(names)
    if arm == "deepagents":
        assert {"execute", "task"} <= names
