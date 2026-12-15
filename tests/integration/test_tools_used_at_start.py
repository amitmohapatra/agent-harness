"""A tool source a run adds as it starts — ``trellis.current().tools.use(openapi(...))`` in a
hook's ``on_run_start`` — is offered to its model on every adapter that is handed the run's
tools: the OpenAI Agents SDK's agent (a ``SandboxAgent`` too), Claude Code (the harness's MCP
server) and an ACP agent (Kimi). Never accepted and then left out."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from agents import Agent, RunConfig
from claude_agent_sdk import ClaudeAgentOptions

from tests.support.planned import PlannedModel
from trellis import Harness, Hooks, openapi
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import KIMI, ACPAgent

pytestmark = pytest.mark.host_execution
SUPPORT = Path(__file__).resolve().parents[1] / "support"
SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "prices", "version": "1"},
    "servers": [{"url": "http://127.0.0.1:9"}],
    "paths": {"/price": {"get": {"operationId": "get_price", "responses": {"200": {"description": "ok"}}}}},
}  # fmt: skip


class Uses(Hooks):
    """Adds the price API to the run as it starts."""

    def __init__(self) -> None:
        self.added: list[str] = []

    async def on_run_start(self, run: Any) -> None:
        self.added = await run.tools.use(openapi(SPEC))


async def _offered(harness: Harness, target: Any, **wrapped: Any) -> None:
    hooks = Uses()
    agent = harness.wrap(target, id="prices", hooks=[hooks], without={"runs"}, **wrapped)
    result = await agent.run("price?", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert hooks.added == ["get_price"]


async def test_an_openai_agent_is_offered_a_source_used_at_run_start(harness: Harness) -> None:
    model = PlannedModel([])
    await _offered(harness, Agent(name="api", instructions="Prices.", model=model))
    assert "get_price" in model.tools[0]


async def test_an_openai_sandbox_agent_is_offered_a_source_used_at_run_start(
    harness: Harness,
) -> None:
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    model = PlannedModel([])
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    target = SandboxAgent(name="box", instructions="Prices.", model=model)
    await _offered(harness, target, framework_options={"run_config": config})
    assert "get_price" in model.tools[0]


async def test_claude_code_is_offered_a_source_used_at_run_start(
    harness: Harness, tmp_path: Path
) -> None:
    options = ClaudeAgentOptions(
        cli_path=str(SUPPORT / "fake_claude_cli.py"),
        cwd=str(tmp_path),
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps([{"text": "ok"}]),
            "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        },
    )
    await _offered(harness, options)
    assert "get_price" in json.loads((tmp_path / "cli.json").read_text())["tools"]


async def test_an_acp_agent_is_offered_a_source_used_at_run_start(
    harness: Harness, tmp_path: Path
) -> None:
    script = [{"tool": "get_price", "args": {}}, {"text": "ok"}]
    target = ACPAgent(
        command=(sys.executable, str(SUPPORT / "fake_acp_agent.py")),
        env={
            "FAKE_ACP_SCRIPT": json.dumps(script),
            "FAKE_ACP_RECORD": str(tmp_path / "record.json"),
            "KIMI_CODE_HOME": str(tmp_path / "home"),
        },
        cwd=str(tmp_path),
        profile=KIMI,
    )
    await _offered(harness, target)
    [listed] = json.loads((tmp_path / "record.json").read_text())["listed"]
    assert "get_price" in listed
