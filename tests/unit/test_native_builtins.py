"""The harness's decision on every built-in tool of Claude Code and Kimi Code, each run once by
the scripted CLI (``tests/support/fake_claude_cli.py``, ``tests/support/fake_acp_agent.py``):
it runs, it waits for a person (the run ``PAUSED``), or it is refused (not run, the run goes
on). No real CLI is started. Each table is built from the adapter's own constants, so a
built-in added to them without a decision here fails."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Final, cast

import pytest

from benchmark.cost import run as runner
from trellis.contracts import RunStatus
from trellis.harness.adapters import acp
from trellis.harness.adapters import claude as claude_adapter
from trellis.harness.settings import Settings

FAKE_ACP: Final = str(Path(__file__).resolve().parents[1] / "support" / "fake_acp_agent.py")
#: Every argument any built-in reads, in the run's folder (a file, a command, a page).
ARGS: Final = {"file_path": "note.txt", "path": "note.txt", "content": "x", "command": "echo hi",
               "url": "https://example.com", "query": "q", "objective": "g"}  # fmt: skip
#: Claude Code's writes the harness runs unasked (announced; finding N6): a write of a file in
#: the run's folder, and the host's shell.
CLAUDE_UNASKED_WRITES: Final = frozenset(
    {"Write", "Edit", "MultiEdit", "Bash", "PowerShell", "REPL", "Monitor"}
)
#: Refused unattended: Claude Code's question to its user (the harness's ``ask_user`` asks;
#: ``adapters/claude.py`` disallows it in a run nobody attends, finding N5).
CLAUDE_REFUSED: Final = frozenset({"AskUserQuestion", *claude_adapter.CLAUDE_NETWORK})


def claude_decision(name: str) -> str:
    """What the harness does with Claude Code's built-in ``name``, from the adapter's tables."""
    if name in CLAUDE_REFUSED:
        return "refused"
    if name in claude_adapter.CLAUDE_ASKS:
        return "paused"
    if claude_adapter.BUILTIN_SIDE_EFFECTS[name] == "read" or name in CLAUDE_UNASKED_WRITES:
        return "ran"
    return "paused"


def kimi_decision(name: str) -> str:
    """Kimi Code's built-in ``name`` asking its permission: the harness's answer."""
    if name in acp.KIMI_NETWORK:
        return "reject"
    if acp.KIMI_BUILTINS[name] == "read" or name in {"Write", "Edit", "Bash"}:
        return "approve_once"
    return "cancelled"  # a write that waits for a person: the run pauses


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))


@pytest.mark.parametrize("name", sorted(claude_adapter.BUILTIN_SIDE_EFFECTS))
async def test_claude_codes_built_in_is_run_asked_about_or_refused_as_the_harness_decides(
    name: str, tmp_path: Path
) -> None:
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.adapters import CLI

    script = [{"builtin": name, "args": ARGS, "output": "ok"}, {"text": "done"}]
    ran = tmp_path / "builtins.jsonl"
    options = ClaudeAgentOptions(cli_path=CLI, cwd=str(tmp_path), env={
        "FAKE_CLAUDE_SCRIPT": json.dumps(script), "FAKE_CLAUDE_RECORD": str(tmp_path / "r.json"),
        "FAKE_CLAUDE_SESSIONS": str(tmp_path / "s"), "FAKE_CLAUDE_BUILTINS": str(ran)})  # fmt: skip
    h = runner.harness()
    try:
        done = await h.wrap(options, id="builtin").run("go", user="u")
    finally:
        await h.aclose()
    calls = (
        [json.loads(line)["tool"] for line in ran.read_text().splitlines()] if ran.exists() else []
    )
    seen = (
        "paused" if done.status is RunStatus.PAUSED
        else "ran" if name in calls
        else "refused" if done.status is RunStatus.SUCCESS
        else str(done.status)
    )  # fmt: skip
    assert seen == claude_decision(name), (done.status, done.error)


@pytest.mark.parametrize("name", sorted(acp.KIMI_BUILTINS))
async def test_kimi_codes_built_in_asking_is_answered_as_the_harness_decides(
    name: str, tmp_path: Path
) -> None:
    script = [{"builtin": name, "args": ARGS, "ask": True, "output": "ok"}, {"text": "done"}]
    agent = acp.kimi(model="scripted", cwd=str(tmp_path), command=sys.executable, env={
        "FAKE_ACP_SCRIPT": json.dumps(script), "FAKE_ACP_RECORD": str(tmp_path / "r.json"),
        "KIMI_CODE_HOME": str(tmp_path / "home")})  # fmt: skip
    agent = dataclasses.replace(agent, command=(sys.executable, FAKE_ACP))
    h = runner.harness()
    h.settings = h.settings.model_copy(update={"host_execution": "allow"})
    try:
        done = await h.wrap(agent, id="builtin").run("go", user="u")
    finally:
        await h.aclose()
    record: dict[str, Any] = json.loads((tmp_path / "r.json").read_text())
    [asked] = record["permissions"]
    assert asked["answer"] == kimi_decision(name)
    paused = asked["answer"] == "cancelled"
    assert (done.status is RunStatus.PAUSED) is paused, (done.status, done.error)


@pytest.mark.parametrize("mode", ["default", "acceptEdits", "bypassPermissions", "dontAsk", "auto"])
async def test_in_every_permission_mode_the_harness_still_decides_claude_codes_calls(
    mode: str, tmp_path: Path
) -> None:
    """A team's ``permission_mode`` reaches the CLI as it set it (``test_native_options.py``);
    the harness's ``PreToolUse`` hook decides all the same (the scripted CLI calls the hooks as
    the real one does): a call the run's own policy hook denies (``Bash``) is refused, unrun,
    in each mode. What the mode changes is Claude Code's own question: a write the harness lets
    through (``Artifact``) Claude Code asks its user about — answered by a person through the
    harness (the run pauses) — except under ``bypassPermissions``, where Claude Code asks
    nothing and it runs (rule C: the framework's own permission mode, unchanged)."""
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.adapters import CLI
    from trellis import Deny, Hooks

    class NoShell(Hooks):
        async def before_tool(self, call: Any) -> Deny | None:
            return Deny("no shell here") if call.tool == "Bash" else None

    ran = tmp_path / "builtins.jsonl"
    seen: dict[str, Any] = {}
    for name in ("Bash", "Artifact"):
        script = [{"builtin": name, "args": ARGS, "output": "ok"}, {"text": "done"}]
        options = ClaudeAgentOptions(cli_path=CLI, cwd=str(tmp_path), permission_mode=cast(Any, mode), env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(tmp_path / f"r{name}.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp_path / f"s{name}"),
            "FAKE_CLAUDE_BUILTINS": str(ran)})  # fmt: skip
        h = runner.harness()
        try:
            agent = h.wrap(options, id=f"mode-{name}", hooks=[NoShell()])
            seen[name] = (await agent.run("go", user="u")).status
        finally:
            await h.aclose()
    calls = (
        [json.loads(line)["tool"] for line in ran.read_text().splitlines()] if ran.exists() else []
    )
    assert "Bash" not in calls
    if mode == "bypassPermissions":
        assert seen["Artifact"] is RunStatus.SUCCESS and "Artifact" in calls
    else:
        assert seen["Artifact"] is RunStatus.PAUSED and "Artifact" not in calls
