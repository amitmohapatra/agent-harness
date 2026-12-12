"""Which of a CLI agent's own tools go through the harness before they run. Claude Code asks
its ``PreToolUse`` hook about every call, so every built-in is the run's ``before_tool`` hooks'
and governance's. Kimi Code asks only about a call its configuration has an ``ask`` rule for:
the harness writes one per run (``acp.asked_for``) — for the built-ins the harness's own policy
decides (:data:`acp.KIMI_ASKED`: the network, its file searches, commands, skills), those the
tenant's tool catalog has a rule for, and every built-in when the run has a ``before_tool`` or
``after_tool`` hook — so a hook sees each call; never its question tool, decided as it asks.
Fake CLIs; no model is called."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any, Final

import pytest

from tests.integration.test_acp import fake
from tests.support.adapters import CLI
from tests.support.arm import with_governance
from tests.support.catalog import FakeCatalog
from tests.support.kimi import kimi_home_of
from trellis import Harness, Hooks, Settings
from trellis.contracts import RunStatus, ToolCall
from trellis.harness.adapters import acp
from trellis.harness.governance import Governance
from trellis.harness.governance.catalog import Rule

pytestmark = pytest.mark.host_execution

HERE: Final = Settings(host_execution="allow")
#: a built-in Kimi runs unasked unless its configuration says otherwise
UNASKED: Final = "Read"


class Seen(Hooks):
    """The calls a run's ``before_tool`` hook was asked about, by tool."""

    def __init__(self) -> None:
        self.tools: list[str] = []

    async def before_tool(self, call: ToolCall) -> None:
        self.tools.append(call.tool)


def kimis_asks(user: str = "u") -> list[str]:
    """The ``ask`` rules of the Kimi configuration the harness wrote for ``user``'s run."""
    config = tomllib.loads((kimi_home_of(user) / "config.toml").read_text(encoding="utf-8"))
    rules = (config.get("permission") or {}).get("rules") or []
    return [r["pattern"] for r in rules if r.get("decision") == "ask"]


def read_step(tmp: Path) -> list[dict[str, Any]]:
    (tmp / "a.txt").write_text("alpha")
    read = {"builtin": UNASKED, "args": {"path": str(tmp / "a.txt")}, "ask": "config"}
    return [read, {"text": "Done."}]


async def test_a_hook_sees_a_kimi_built_in_its_configuration_would_not_ask_about(
    tmp_path: Path,
) -> None:
    seen = Seen()
    async with Harness(config=HERE) as harness:
        agent = harness.wrap(fake(tmp_path, read_step(tmp_path)), id="kimi-hooked", hooks=[seen])
        done = await agent.run("read a.txt", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert UNASKED in seen.tools, seen.tools
    asks = set(kimis_asks())
    assert set(acp.KIMI_BUILTINS) - acp.KIMI.questions <= asks, asks
    # its question: decided once, as it is asked (not asked about first as well)
    assert not acp.KIMI.questions & asks, asks


async def test_without_a_hook_kimi_asks_about_its_policys_built_ins_and_the_catalogs(
    tmp_path: Path,
) -> None:
    """No hook: the harness's policy set, and a built-in the tenant's catalog has a rule for
    (read when the run starts) — no other."""
    catalog = FakeCatalog({"Edit": Rule(risk="irreversible")})
    async with with_governance(Harness(config=HERE), Governance(catalog)) as harness:
        agent = harness.wrap(fake(tmp_path, read_step(tmp_path)), id="kimi-plain")
        done = await agent.run("read a.txt", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    asked = kimis_asks()
    assert set(acp.KIMI_ASKED) | {"Edit"} <= set(asked), asked
    assert UNASKED not in asked, asked


async def test_claude_asks_its_hook_about_every_built_in(tmp_path: Path) -> None:
    """Pinned: Claude Code's ``PreToolUse`` hook is asked about every call, a built-in's too,
    so the run's hooks see it with no configuration of the harness's."""
    from claude_agent_sdk import ClaudeAgentOptions

    (tmp_path / "a.txt").write_text("alpha")
    steps = [{"builtin": UNASKED, "args": {"file_path": str(tmp_path / "a.txt")}}]
    env = {
        "FAKE_CLAUDE_SCRIPT": json.dumps([*steps, {"text": "Done."}]),
        "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
        "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
    }
    seen = Seen()
    async with Harness(config=HERE) as harness:
        options = ClaudeAgentOptions(cli_path=CLI, cwd=str(tmp_path), env=env)
        agent = harness.wrap(options, id="claude-hooked", hooks=[seen])
        done = await agent.run("read a.txt", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert UNASKED in seen.tools, seen.tools
