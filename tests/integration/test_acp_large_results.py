"""A harness tool's large result on an ACP agent (Kimi Code's ``kimi acp``, here the fake ACP
agent): kept in the run, and the agent's model reads the harness's stub and path over the run's
MCP server — on a conversation's first turn and on a later turn that reaches the server through
the kept session's relay (``convert.mcp.relayed``), as on every other framework."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.arm import arm, declaring
from trellis import Harness, Hooks, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import KIMI, KIMI_RESULT_CHARS, ACPAgent
from trellis.harness.tools import results

pytestmark = pytest.mark.host_execution

FAKE: Final = str(Path(__file__).resolve().parents[1] / "support" / "fake_acp_agent.py")
#: A 50k-line planning table of about 2.6 MB, as the benchmark's ``assortment_data`` returns.
BIG: Final = "sku,units,revenue\n" + "\n".join(
    f"SKU-{n:05d},{n % 97},{n * 1.37:.2f}" for n in range(120_000)
)


@tool(side_effects="read")
def planning_rows() -> str:
    """Every SKU's planning row, as CSV."""
    return BIG


def _fake(tmp_path: Path, script: list[dict[str, Any]]) -> ACPAgent:
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(script),
        "FAKE_ACP_RECORD": str(tmp_path / "record.json"),
        "KIMI_CODE_HOME": str(tmp_path / "home"),
    }
    return ACPAgent(command=(sys.executable, FAKE), env=env, cwd=str(tmp_path), profile=KIMI)


async def test_a_large_result_reaches_kimis_model_as_the_stub_on_every_turn(
    harness: Harness, tmp_path: Path
) -> None:
    assert len(BIG) > 2_500_000
    script = [
        {"calls": [{"tool": "planning_rows", "args": {}}]},
        {"text": "first"},
        {"calls": [{"tool": "planning_rows", "args": {}}]},
        {"text": "second"},
    ]
    agent = arm(harness.wrap(_fake(tmp_path, script), id="kimi-big"), [planning_rows])
    for asked in ("plan the range", "and again"):
        done = await agent.run(asked, user="u1", thread="big")
        assert done.status is RunStatus.SUCCESS, done.error
    record = json.loads((tmp_path / "record.json").read_text())
    read = [r["read"] for r in record["read"] if r["tool"] == "planning_rows"]
    assert len(read) == 2
    for text in read:  # each the harness's stub: its path, the query, a preview
        assert results.EVICTED in text and "query_result" in text
        assert len(text.encode()) < KIMI_RESULT_CHARS < len(BIG.encode())


#: A tool's rows past Kimi's own cut (``KIMI_RESULT_CHARS``), as an MCP server returns them.
TEAM_ROWS: Final = BIG[:60_000]


@pytest.mark.parametrize("large", [True, False], ids=["large", "small"])
async def test_a_result_of_kimis_own_mcp_server_is_kept_past_its_cut(
    harness: Harness, tmp_path: Path, large: bool
) -> None:
    """Kimi calls a tool of its own MCP server itself, and ACP tells the client its result
    once it ran — nothing the client answers replaces it. One past the agent's own cut
    (``Profile.results``) is kept in the run, where ``query_result`` and ``read_file`` read
    it (``results.keep``); a shorter one is not. The model reads what Kimi gave it either way,
    and the run's ``after_tool`` hooks see the whole result of the call Kimi asked about."""
    output = TEAM_ROWS if large else "sku,units\nS1,3"
    seen: list[str] = []
    kept: list[str] = []
    calls: list[Any] = []

    class Seen(Hooks):
        async def after_tool(self, call: Any, outcome: Any) -> Any:
            seen.append(str(outcome.output))
            return outcome

        async def on_run_end(self, run: Any, result: Any) -> None:
            kept.extend(run.replay.journal.results.values())
            calls.extend(run.kept_calls.values())

    script = [
        {"builtin": "mcp__erp__rows", "args": {"team": "north"}, "ask": True, "output": output},
        {"text": "{last}"},
    ]
    agent = declaring(harness, mcp__erp__rows="read").wrap(
        _fake(tmp_path, script), id="kimi-own", hooks=[Seen()]
    )
    done = await agent.run("rows", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert len(TEAM_ROWS) > KIMI_RESULT_CHARS
    assert done.answer == output and seen == [output]
    assert kept == ([output] if large else [])
    assert calls == ([("mcp__erp__rows", {"team": "north"})] if large else [])
