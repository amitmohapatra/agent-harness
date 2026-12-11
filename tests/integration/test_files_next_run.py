"""A conversation's next run opens the files an earlier run of it kept for the user (a chart, a
workbook): the next run works in a new workspace (a sandbox's, or a CLI's folder whose
``outputs/`` was emptied at the earlier run's end), is told each file at ``/files/<run>/<name>``,
and ``read_file`` reads text only (``tools.stored``: a PNG or a PDF "is no table"). So "now
change the chart's colours" in turn 2 has nothing to open.

Red until the design in the report lands (sandbox/: wt-store's): the chat's kept files placed
read-only in the next run's workspace at the path it is told, within the run's disk budget."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, ReAct, current, sandbox, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.files import FileStore
from trellis.harness.sandbox import SandboxRef
from trellis.harness.tools import stored

pytestmark = pytest.mark.host_execution

#: A PNG's first bytes (not text: ``read_file`` reads it as no table).
PNG: Final = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
FAKE: Final = str(Path(__file__).resolve().parents[1] / "support" / "fake_acp_agent.py")
WHY: Final = (
    "a thread's next run gets a new workspace and only /files/<run>/<name>, which read_file "
    "reads as text: sandbox/__init__.py:433 (with_results writes kept results, no kept file); "
    "sandbox/__init__.py:938 (_folder_outputs moves a CLI's outputs/ out at the run's end)"
)


@tool(side_effects="read")  # asks nobody: the run goes on
async def draw_chart() -> str:
    """Draw the chart and keep it for the user."""
    runtime = current()
    assert runtime is not None
    await runtime.save_file("chart.png", PNG, source="draw_chart")
    return "chart.png kept"


class Kept(FakeSandboxes):
    """Sandboxes whose files stay readable after the run deletes its box."""

    def __init__(self) -> None:
        super().__init__()
        self.gone: dict[str, Any] = {}

    async def delete(self, ref: SandboxRef) -> None:
        self.gone[ref.id] = self.boxes.get(ref.id)
        await super().delete(ref)


@pytest.mark.xfail(strict=True, reason=WHY)
async def test_the_next_runs_sandbox_holds_the_chart_the_last_run_kept(
    harness: Harness, tmp_path: Path
) -> None:
    harness.files = FileStore((tmp_path / "files").as_uri())
    provider = Kept()
    model = ScriptedChatModel(
        turns=[("draw_chart", {}), "Drawn.", ("execute", {"command": "ls /files"}), "Seen."]
    )
    target = ReAct("s", model, backend=sandbox(provider), context_window=128_000)
    agent = arm(harness.wrap(target, id="charts"), [draw_chart])
    first = await agent.run("draw the chart", user="u", thread="c")
    assert first.status is RunStatus.SUCCESS, first.error
    second = await agent.run("now change its colours", user="u", thread="c")
    assert second.status is RunStatus.SUCCESS, second.error
    path = f"{stored.PREFIX}/{first.run_id}/chart.png"
    boxes = [b for ref, b in provider.gone.items() if not ref.startswith("trellis-probe-")]
    [box] = boxes  # the second run's: the first ran no command
    assert box.labels["trellis.run_id"] == second.run_id
    assert box.files.get(path) == PNG  # the chart, where the run is told it is


@pytest.mark.xfail(strict=True, reason=WHY)
async def test_a_clis_next_run_finds_the_chart_the_last_run_kept_in_its_folder(
    harness: Harness, tmp_path: Path
) -> None:
    harness.files = FileStore((tmp_path / "files").as_uri())
    work = tmp_path / "work"
    work.mkdir()
    script = [
        {"calls": [{"tool": "draw_chart", "args": {}}]},
        {"text": "Drawn."},
        {"text": "Seen."},
    ]
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(script),
        "FAKE_ACP_RECORD": str(tmp_path / "record.json"),
        "KIMI_CODE_HOME": str(tmp_path / "home"),
    }
    target = ACPAgent(command=(sys.executable, FAKE), env=env, cwd=str(work), profile=KIMI)
    agent = arm(harness.wrap(target, id="kimi-charts"), [draw_chart])
    first = await agent.run("draw the chart", user="u", thread="c")
    assert first.status is RunStatus.SUCCESS, first.error
    second = await agent.run("now change its colours", user="u", thread="c")
    assert second.status is RunStatus.SUCCESS, second.error
    # the folder its own Read and Bash open, as a kept result is (query.KEPT_FOLDER)
    found = list(work.rglob("chart.png"))
    assert [p.read_bytes() for p in found] == [PNG]
