"""The harness's core layers on every arm of the round, scripted (no model, no real CLI): the
items of ``docs/research/native-features.md``'s "Harness layers per arm" no case, matrix cell or
earlier test proved (``benchmark.cost.native_surface.LAYERS``).

* one table over all arms (:data:`STOPS`, findings N8 and N9 closed): a token budget
  (``Budget(max_tokens=)``) stops a run on every arm; a cost budget (``Budget(max_cost=)``)
  where the arm's replies carry a cost before the run's end;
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
from tests.support.native_arms import ARMS, CLIS, run_arm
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


#: Whether a budget stops a run on each arm, by what it caps: tokens on every arm; a cost
#: where the arm's replies carry one — a LangChain arm's from the gateway (its reply's
#: ``usage.cost``), an OpenAI agent's from the provider's usage the SDK keeps
#: (``ModelResponse.raw_usage``, ``preserve_raw_usage=True``), Claude Code's only at its
#: query's result (a run of one query is not stopped by it: nothing is called after), Kimi
#: Code's never (its usage records carry no cost: no pricing of the harness's own).
STOPS: Final[dict[str, dict[str, bool]]] = {
    **{arm: {"tokens": True, "cost": True} for arm in (*LANGCHAIN, "openai", "openai-sandbox")},
    "claude": {"tokens": True, "cost": False},
    "kimi": {"tokens": True, "cost": False},
}


def _ended_at_budget(status: str, error: Any) -> bool:
    """Whether a run ended at its budget: ``PARTIAL``, ``BUDGET_EXCEEDED`` (not a turn limit)."""
    if isinstance(error, str):  # a row's: the error's message
        return status == "PARTIAL" and error.startswith("the run's budget is spent")
    return status == "PARTIAL" and getattr(error, "code", None) == budget_module.BUDGET_EXCEEDED


async def _ran(arm: str, limit: Budget, tmp: Path) -> tuple[str, Any]:
    """``LOOKUP`` — or, on a CLI, its scripted stand-in's two harness calls — on ``arm`` with
    the budget ``limit``: how it ended."""
    tmp.mkdir(parents=True)  # noqa: ASYNC240 - the test's own folder, made once
    if arm == "claude":
        done = await _claude_run(tmp, limit)
        return done.status.value, done.error
    if arm == "kimi":
        done = await _kimi_run(tmp, limit)
        return done.status.value, done.error
    row = await _budgeted(arm, limit)
    return row["turns"][0]["status"], row["turns"][0].get("error")


@pytest.mark.parametrize("arm", ARMS)
async def test_a_token_budget_stops_the_run_on_every_arm(arm: str, tmp_path: Path) -> None:
    """A token cap stops the run on every arm at its decision point: in process, the next
    model call answers without tools (ReAct's one last answer); on a CLI, each further call
    is refused (``BUDGET_EXCEEDED``, the model reading why) — Claude Code's replies counted as
    they come (``budget.noted``), Kimi Code's turn cancelled once its log says the cap is
    spent. With room, it ends ``SUCCESS``."""
    assert STOPS[arm]["tokens"]
    status, error = await _ran(arm, Budget(max_tokens=10), tmp_path / "tight")
    assert _ended_at_budget(status, error), (status, error)
    status, error = await _ran(arm, Budget(max_tokens=10_000_000), tmp_path / "roomy")
    assert status == "SUCCESS", (status, error)


@pytest.mark.parametrize("arm", ARMS)
async def test_a_cost_budget_stops_the_run_where_the_arms_replies_carry_a_cost(
    arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each reply costing 0.6 where the arm's replies carry a cost (a gateway's ``usage.cost``
    on a LangChain arm, the provider's usage an OpenAI agent's model response keeps, Claude
    Code's result's ``total_cost_usd``): past a budget of 1.0 the run stops where a cost is
    seen before its end (:data:`STOPS`); else it ends ``SUCCESS``, its tokens counted."""
    from agents import OpenAIChatCompletionsModel

    monkeypatch.setattr(budget_module, "gateway_cost", lambda metadata: 0.6)
    got = OpenAIChatCompletionsModel.get_response

    async def priced(self: Any, *args: Any, **kwargs: Any) -> Any:
        # as the SDK keeps the gateway's usage (``preserve_raw_usage=True``), its cost in it
        response = await got(self, *args, **kwargs)
        return dataclasses.replace(response, raw_usage={"cost": {"total_cost": 0.6}})

    monkeypatch.setattr(OpenAIChatCompletionsModel, "get_response", priced)
    status, error = await _ran(arm, Budget(max_cost=1.0), tmp_path / "tight")
    if STOPS[arm]["cost"]:
        assert _ended_at_budget(status, error), (status, error)
        status, error = await _ran(arm, Budget(max_cost=100.0), tmp_path / "roomy")
    assert status == "SUCCESS", (status, error)


# --------------------------------------------------------------------------- the CLIs
async def _claude_run(tmp: Path, limit: Budget) -> Any:
    """The scripted Claude Code making two harness calls, then answering; each reply 15
    tokens, the query's result 0.6 a reply (``FAKE_CLAUDE_COST``)."""
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.adapters import CLI

    script = [{"tool": "list_runs", "args": {}}, {"tool": "list_runs", "args": {}},
              {"text": "done"}]  # fmt: skip
    h = runner.harness()
    try:
        options = ClaudeAgentOptions(cli_path=CLI, cwd=str(tmp), model="m", env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script), "FAKE_CLAUDE_COST": "0.6",
            "FAKE_CLAUDE_RECORD": str(tmp / "r.json"), "FAKE_CLAUDE_SESSIONS": str(tmp / "s"),
            "FAKE_CLAUDE_BUILTINS": str(tmp / "b.jsonl")})  # fmt: skip
        return await h.wrap(options, id="cost-claude", budget=limit).run("go", user="u")
    finally:
        await h.aclose()


def _kimi(tmp: Path, script: list[dict[str, Any]], **kw: Any) -> Any:
    from trellis.harness.adapters.acp import kimi

    agent = kimi(model="scripted", cwd=str(tmp), command=sys.executable, env={
        "FAKE_ACP_SCRIPT": json.dumps(script), "FAKE_ACP_RECORD": str(tmp / "record.json"),
        "KIMI_CODE_HOME": str(tmp / "home")}, **kw)  # fmt: skip
    return dataclasses.replace(agent, command=(sys.executable, FAKE_ACP))


async def _kimi_run(tmp: Path, limit: Budget) -> Any:
    """The scripted Kimi Code logging two model requests of 150 tokens each, then
    answering."""
    script = [{"usage": {"inputOther": 100, "output": 50}},
              {"usage": {"inputOther": 100, "output": 50}}, {"stall": 1.0},
              {"text": "done"}]  # fmt: skip
    h = runner.harness()
    h.settings = h.settings.model_copy(update={"host_execution": "allow"})
    try:
        return await h.wrap(_kimi(tmp, script), id="kimi-cost", budget=limit).run("go", user="u")
    finally:
        await h.aclose()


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
    ones turned off), Deep Agents' own, a ``SandboxAgent``'s capabilities'; none for a
    hand-built graph's or an OpenAI agent's beyond their own tools — never a harness tool."""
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
    # a hand-built graph binds the harness's tools (``h.harness_tools()``): its readers are the
    # harness's, known by identity (``middleware.own_reader``), never listed as the graph's own
    assert not names & harness_tools, sorted(names)
    if arm == "graph":  # its only read_file is the harness's (Deep Agents' is its own)
        assert "read_file" not in names, sorted(names)
    if arm in CLIS:
        assert {"Bash", "Read", "Write"} <= names and "CronCreate" not in names, sorted(names)
    if arm == "deepagents":
        assert {"execute", "task"} <= names
    if arm == "openai-sandbox":  # its sandbox's shell, the SDK's own
        assert "exec_command" in names, sorted(names)
