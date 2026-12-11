"""Pins on the CLI adapters' paths the scripted CLIs can show (``tests/support/fake_acp_agent.py``
as Kimi Code, ``tests/support/fake_claude_cli.py`` as Claude Code): no model, no real CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import pytest

from tests.integration import test_cli_told_paths as told
from tests.integration.test_acp import fake, recorded
from tests.integration.test_stored_files import DAY1, first_run, inventory
from tests.support.arm import arm
from trellis import Deny, Harness, Hooks, Rewrite
from trellis.contracts import RunStatus, ToolCall
from trellis.harness.files import FileStore
from trellis.harness.tools import stored


class Seen(Hooks):
    """The calls the run's ``before_tool`` hooks were asked about, by tool."""

    def __init__(self) -> None:
        self.tools: list[str] = []

    async def before_tool(self, call: ToolCall) -> Deny | Rewrite | None:
        self.tools.append(call.tool)
        return None


async def test_kimis_plan_review_made_again_after_its_pause_skips_its_hooks(
    harness: Harness, tmp_path: Path
) -> None:
    """Pinned: Kimi presents its plan for review (``ExitPlanMode``) and the run pauses on that
    question; the resumed session presents the plan again, answered with the person's pick.
    The review is the agent's question to its user (``Runtime.ask``, as its
    ``AskUserQuestion``), not a call the decision point decides: the run's ``before_tool``
    hooks are asked about it neither before the pause nor when it is made again."""
    plan = "# Plan\n\nOption A: fast."
    script = [{"review": {"plan": plan, "options": []}}, {"text": "then: {last}"}]
    seen = Seen()
    agent = harness.wrap(fake(tmp_path, script, mode="plan"), id="planner", hooks=[seen])
    asked = await agent.run("plan it", user="u1")
    assert asked.status is RunStatus.PAUSED and asked.interrupt is not None, asked.error
    hooked = list(seen.tools)
    assert hooked == [], hooked
    done = await agent.resume(
        asked.interrupt.interrupt_id, "answer", answer="Approve", reviewer="u"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    assert len(recorded(tmp_path)["permissions"]) == 2  # presented again by the resumed session
    assert seen.tools == [], seen.tools  # nor when it is made again


#: where the ``/files`` listing names another chat's file
LISTED: Final = r"- (/files/\S+?\.xlsx) \("


@pytest.mark.host_execution
@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_cli_is_told_another_chats_files_with_the_tools_that_read_and_query_them(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    """F1 on the scripted CLIs: a turn of a chat whose user has files kept in another chat is
    told so with the tools that read and query them (``stored.ELSEWHERE``, ``stored.READS``:
    no command and no CLI ``Read`` opens a ``/files`` path), and ``query_result`` queries the
    file the ``/files`` listing names."""
    harness.files = FileStore((tmp_path / "files").as_uri())
    await first_run(harness, thread="monday")
    sql = "SELECT count(*) AS n FROM result"
    query = {"tool": "query_result", "told": LISTED, "args": {"file_path": "{told}", "sql": sql}}
    script = [{"tool": "read_file", "args": {"file_path": "/files"}}, query, {"text": "{last}"}]
    target: Any = told.claude(tmp_path, script) if cli == "claude" else fake(tmp_path, script)
    agent = arm(harness.wrap(target, id=f"elsewhere-{cli}"), [inventory])
    result = await agent.run("what changed?", user="u", thread="tuesday")
    assert result.status is RunStatus.SUCCESS, result.error
    low = sum(1 for units in DAY1.values() if units < 10)
    assert result.answer.startswith("result is /files/"), result.answer  # what it queried
    assert result.answer.endswith(f"\nn\n{low}"), result.answer
    record = tmp_path / ("cli.json" if cli == "claude" else "record.json")
    said = record.read_text()
    assert "files kept in other chats" in said and stored.READS in said, said[-1_500:]
