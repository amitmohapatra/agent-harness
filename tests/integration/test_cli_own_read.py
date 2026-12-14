"""A CLI that opens the run's kept results as files with its own tools (Claude Code, Kimi Code
with no sandbox: ``Runtime.results_folder``) is told to open them there, never to call the
harness's ``read_file`` for them (rule B, ``native-features.md`` D1): the stub of a large result
names its file in the CLI's folder and no ``read_file``. Scripted CLIs only; no model, no real
CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_cli_told_paths import LONG, claude, dump, kimi
from tests.support.arm import arm
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness.journal import content_key
from trellis.harness.tools.query import KEPT_FOLDER

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]


@pytest.mark.xfail(strict=True, reason="pending the owner's choice of design (D1)")
@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_clis_stub_names_its_own_file_and_no_read_file(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    steps = [{"tool": "dump", "args": {}}, {"text": "{last}"}]
    target: Any = claude(tmp_path, steps) if cli == "claude" else kimi(tmp_path, steps)
    result = await arm(harness.wrap(target, id="ownread"), [dump]).run("dump", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = tmp_path / "work" / KEPT_FOLDER / content_key("result", LONG)
    assert str(told) in result.answer, result.answer[:800]
    assert "read_file" not in result.answer, result.answer[:800]
