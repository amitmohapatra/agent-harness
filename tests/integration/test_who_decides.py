"""Who decides what, for the frameworks that run their own tools (Claude Code, Kimi Code): the
run's user decides only the actions taken in their name; infrastructure is the
administrator's (``docs/governance.md#who-decides-what``).

| Tool | Decided by |
|---|---|
| ``Read``, ``Grep``, ``Glob`` (Kimi's reads) in the user's workspace | nobody: they run unasked |
| ``Write``, ``Edit`` of a file in the folder the run works in (its workspace, its sandbox) | nobody: they run unasked, announced and recorded |
| ``Write``, ``Edit`` of any other file | the user, under the one rule: once, for this conversation, always |
| the shell in the sandbox | nobody: it runs unasked, announced and recorded |
| the shell on the host | runs as the framework runs it, unasked and announced, unless the administrator says ``TRELLIS_HOST_EXECUTION=deny`` |
| the network out (``WebFetch``, ``WebSearch``; Kimi's ``FetchURL``, ``WebSearch``; a command in Claude Code's sandbox connecting to a host its settings do not name, ``SandboxNetworkAccess``) | the administrator, in the tool catalog: refused until it gives the tool a risk or an ``approve_when`` |
| MCP servers, permission modes | the deployment: on ``h.wrap``, never a run's own ``framework_options`` |
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions, PermissionResultAllow

from tests.support.adapters import CLI
from tests.support.memory import FakeMemoryService
from tests.support.sandbox import FakeSandboxes
from trellis import Deny, Harness, Hooks, Settings, sandbox
from trellis.contracts import ConfigurationError, RunEventType, RunOutcome, RunStatus, ToolCall
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.adapters.claude import SANDBOX_NETWORK
from trellis.harness.budget import SPENT, Budget
from trellis.harness.events import DECISION, NOTICE
from trellis.harness.governance.decision import ALWAYS, CONVERSATION, DENY, ONCE
from trellis.harness.tools import bridge

FAKE_ACP = str(Path(__file__).resolve().parents[1] / "support" / "fake_acp_agent.py")
#: Claude Code's sandbox with no command let out of it: no host execution to allow.
BOXED = {"enabled": True, "allowUnsandboxedCommands": False}
#: What the model reads of a network call the catalog says nothing of.
UNLISTED = "the tool catalog does not allow it"


def claude(tmp: Path, *steps: dict[str, Any], **fields: Any) -> ClaudeAgentOptions:
    """Claude Code (the scripted CLI) making ``steps`` in its sandbox, unless ``fields`` say
    otherwise."""
    fields.setdefault("sandbox", BOXED)
    return ClaudeAgentOptions(
        cli_path=CLI,
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps([*steps, {"text": "done: {last}"}]),
            "FAKE_CLAUDE_SESSIONS": str(tmp),
            "FAKE_CLAUDE_BUILTINS": str(tmp / "builtins.jsonl"),
        },
        **fields,
    )


def recorded(tmp: Path, *steps: dict[str, Any]) -> ClaudeAgentOptions:
    """:func:`claude`, recording what the CLI is started with (:func:`disallowed`)."""
    options = claude(tmp, *steps)
    options.env["FAKE_CLAUDE_RECORD"] = str(tmp / "cli.json")
    return options


def disallowed(tmp: Path) -> list[str]:
    """The tools the last Claude Code started (the scripted CLI) was not offered."""
    return str(json.loads((tmp / "cli.json").read_text())["disallowed_tools"] or "").split(",")


def ran(tmp: Path) -> list[str]:
    """The built-ins Claude Code (or the scripted ACP agent) ran, in order."""
    log = tmp / "builtins.jsonl"
    return (
        [json.loads(line)["tool"] for line in log.read_text().splitlines()] if log.exists() else []
    )


def kimi_fake(tmp: Path, *steps: dict[str, Any], **fields: Any) -> ACPAgent:
    """The scripted ACP agent as Kimi Code, its home and record in ``tmp``."""
    env = {
        "FAKE_ACP_SCRIPT": json.dumps([*steps, {"text": "done: {last}"}]),
        "FAKE_ACP_RECORD": str(tmp / "record.json"),
        "KIMI_CODE_HOME": str(tmp / "home"),
    }
    return ACPAgent(
        command=(sys.executable, FAKE_ACP), env=env, cwd=str(tmp), profile=KIMI, **fields
    )


def notices(events: list[Any]) -> list[str]:
    return [e.data["tool"] for e in events if e.data.get("name") == NOTICE]


def allowing_host(memory: FakeMemoryService | None = None) -> Harness:
    config = Settings(host_execution="allow")
    return Harness(config=config, memory=memory.client() if memory else False)


# --------------------------------------------------------------------------- Claude Code
async def test_claude_reads_in_the_workspace_run_unasked(harness: Harness, tmp_path: Path) -> None:
    reads = [{"builtin": name, "args": {"pattern": "x"}} for name in ("Read", "Grep", "Glob")]
    done = await harness.wrap(claude(tmp_path, *reads), id="reads").run("look", user="ada")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert ran(tmp_path) == ["Read", "Grep", "Glob"]


async def test_claude_writes_are_the_users_to_decide_under_the_one_rule(
    memory_harness: Harness, tmp_path: Path
) -> None:
    for n, name in enumerate(("Write", "Edit")):
        step = {"builtin": name, "args": {"file_path": f"/srv/notes-{n}.md"}}
        paused = await memory_harness.wrap(claude(tmp_path, step), id=name).run("w", user="ada")
        assert paused.interrupt is not None, paused
        assert list(paused.interrupt.options) == [ONCE, CONVERSATION, ALWAYS, DENY]
    assert ran(tmp_path) == []


async def test_claude_writes_in_the_folder_it_works_in_run_unasked_announced_and_recorded(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """A file in the folder Claude Code works in is the run's own work, as a command of its
    shell there is: nobody is asked; the call is announced and recorded."""
    steps = [{"builtin": n, "args": {"file_path": "notes.md"}} for n in ("Write", "Edit")]
    agent = memory_harness.wrap(claude(tmp_path, *steps, cwd=str(tmp_path)), id="here")
    events = [e async for e in agent.stream("w", user="ada")]
    assert events[-1].error is None and not any(e.type is RunEventType.INTERRUPT for e in events)
    assert notices(events) == ["Write", "Edit"] and ran(tmp_path) == ["Write", "Edit"]
    await memory_harness.writes.drain()
    recorded = [c.body["tool"] for c in memory_service.calls if c.name == "record_tool"]
    assert recorded == ["Write", "Edit"]


async def test_claude_shell_in_its_sandbox_runs_unasked_announced_and_recorded(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """Claude Code's own permission question about a command in its sandbox is not the user's:
    the command runs, announced and recorded."""
    step = {"builtin": "Bash", "args": {"command": "rm -rf build"}}
    agent = memory_harness.wrap(claude(tmp_path, step), id="boxed")
    events = [e async for e in agent.stream("clean", user="ada")]
    assert events[-1].error is None, events[-1].error
    assert ran(tmp_path) == ["Bash"] and notices(events) == ["Bash"]
    assert not any(e.type is RunEventType.INTERRUPT for e in events)
    await memory_harness.writes.drain()
    assert [c.body["tool"] for c in memory_service.calls if c.name == "record_tool"] == ["Bash"]


async def test_claude_shell_on_the_host_is_the_administrators_never_the_users(
    tmp_path: Path,
) -> None:
    """Refused where the administrator says ``deny``; by default it runs as Claude Code runs
    it, as the service's user: announced, never asked of the user."""
    step = {"builtin": "Bash", "args": {"command": "make deploy"}}
    deny = Settings(host_execution="deny")
    with pytest.raises(ConfigurationError, match="TRELLIS_HOST_EXECUTION=deny"):
        Harness(config=deny, memory=False).wrap(claude(tmp_path, step, sandbox=None), id="h")
    agent = allowing_host().wrap(claude(tmp_path, step, sandbox=None), id="host")
    events = [e async for e in agent.stream("deploy", user="ada")]
    assert events[-1].error is None, events[-1].error
    assert ran(tmp_path) == ["Bash"] and notices(events) == ["Bash"]


@pytest.mark.parametrize("name", ["WebFetch", "WebSearch"])
async def test_claude_network_out_is_refused_until_the_catalog_allows_it(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The network out is the administrator's policy in the tool catalog, not a question to
    the user: with no word there (no catalog, or no risk and no rule for the tool) every call
    would be refused, so Claude Code is not offered the tool (``disallowed_tools``) and the
    model never promises what cannot run; a risk lets it run unasked; an ``approve_when`` that
    holds asks, as the administrator's rule says — both keep it offered."""
    step = {"builtin": name, "args": {"url": "https://example.com/x"}}
    async with Harness(config=Settings(), memory=False) as h:
        done = await h.wrap(recorded(tmp_path, step), id="off").run("fetch", user="ada")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert name in disallowed(tmp_path) and ran(tmp_path) == []

    async def anyway(h: Harness, id: str) -> Any:
        """The call made all the same (a CLI that offers the tool anyway): still refused."""
        with monkeypatch.context() as m:
            m.setattr(bridge, "offline", _none_offline)
            return await h.wrap(recorded(tmp_path, step), id=id).run("fetch", user="ada")

    async with Harness(config=Settings(), memory=False) as h:
        made = await anyway(h, "off-anyway")
    assert name not in disallowed(tmp_path) and made.interrupt is None, made
    assert UNLISTED in str(made.answer) and ran(tmp_path) == [], made

    service = FakeMemoryService()
    async with Harness(config=Settings(), memory=service.client()) as h:
        unlisted = await h.wrap(recorded(tmp_path, step), id="unlisted").run("fetch", user="ada")
        assert name in disallowed(tmp_path) and ran(tmp_path) == [], unlisted
        made = await anyway(h, "unlisted-anyway")
        assert UNLISTED in str(made.answer) and ran(tmp_path) == [], made
        service.catalog[name] = {"name": name, "side_effects": "read"}
        allowed = await h.wrap(recorded(tmp_path, step), id="allowed").run("fetch", user="ada")
        assert allowed.status is RunStatus.SUCCESS and allowed.interrupt is None, allowed
        assert name not in disallowed(tmp_path) and ran(tmp_path) == [name]
        service.catalog[name] = {"name": name, "approve_when": "url != ''"}
        asked = await h.wrap(recorded(tmp_path, step), id="ruled").run("fetch", user="ada")
        assert asked.interrupt is not None and asked.interrupt.tool_call is not None, asked
        assert asked.interrupt.tool_call.tool == name
        assert name not in disallowed(tmp_path)


async def _none_offline(runtime: Any, names: Any) -> list[str]:
    """``bridge.offline`` saying no tool is refused outright: each is offered."""
    return []


def connections(events: list[Any]) -> list[tuple[str, str]]:
    """The decisions on a sandboxed command's connections recorded on a run's stream: each one's
    decision and host (``None``: a hook's denial, whose host is the call's arguments')."""
    return [
        (e.data["decision"], e.data.get("host"))
        for e in events
        if e.data.get("name") == DECISION and e.data.get("tool") == SANDBOX_NETWORK
    ]


async def test_claude_sandbox_network_out_is_refused_until_the_catalog_allows_it(
    tmp_path: Path,
) -> None:
    """A command in Claude Code's sandbox connecting to a host its settings do not name (their
    ``network.allowedDomains``: the deployment's word) is the network out too: Claude Code asks
    about ``SandboxNetworkAccess`` with the host alone, and the administrator's catalog decides,
    never the run's user — refused with no word there, with no pause; a risk lets the command
    connect unasked; an ``approve_when`` that holds asks, as the administrator's rule says. Each
    decision is recorded on the run's stream, its host named."""
    step = {"network": "example.com"}

    async def streamed(h: Harness, name: str) -> list[Any]:
        agent = h.wrap(claude(tmp_path, step), id=name)
        return [e async for e in agent.stream("fetch", user="ada")]

    async with Harness(config=Settings(), memory=False) as h:
        events = await streamed(h, "off")
    assert events[-1].error is None, events[-1].error
    assert not [e for e in events if e.type is RunEventType.INTERRUPT]
    assert connections(events) == [("REJECT", "example.com")]

    service = FakeMemoryService()
    async with Harness(config=Settings(), memory=service.client()) as h:
        assert connections(await streamed(h, "unlisted")) == [("REJECT", "example.com")]
        service.catalog[SANDBOX_NETWORK] = {"name": SANDBOX_NETWORK, "side_effects": "read"}
        allowed = await h.wrap(claude(tmp_path, step), id="allowed").run("fetch", user="ada")
        assert allowed.answer == "done: connected to example.com", allowed
        service.catalog[SANDBOX_NETWORK] = {"name": SANDBOX_NETWORK, "approve_when": "host != ''"}
        asked = await h.wrap(claude(tmp_path, step), id="ruled").run("fetch", user="ada")
        assert asked.interrupt is not None and asked.interrupt.tool_call is not None, asked
        assert asked.interrupt.tool_call.tool == SANDBOX_NETWORK
        assert asked.interrupt.tool_call.args == {"host": "example.com"}


async def test_claude_sandbox_network_out_a_person_approves_connects_once_or_for_the_conversation(
    tmp_path: Path,
) -> None:
    """Under an ``approve_when`` a person answers each connection's question: approved once,
    the command connects there (Claude Code's question is not asked again at the resume) and
    a connection to another host is asked about anew; approved for the conversation, the
    tool's later connections connect unasked, whatever their host — as an approval covers a
    tool's later calls (docs/governance.md: hosts a team opens go in ``allowedDomains``)."""
    service = FakeMemoryService()
    service.catalog[SANDBOX_NETWORK] = {"name": SANDBOX_NETWORK, "approve_when": "host != ''"}
    steps = ({"network": "a.example"}, {"network": "b.example"})
    async with Harness(config=Settings(), memory=service.client()) as h:
        agent = h.wrap(claude(tmp_path / "once", *steps), id="once")
        first = await agent.run("fetch", user="ada")
        assert first.interrupt is not None and first.interrupt.tool_call is not None
        assert first.interrupt.tool_call.args == {"host": "a.example"}
        second = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer="ada")
        assert second.interrupt is not None and second.interrupt.tool_call is not None
        assert second.interrupt.tool_call.args == {"host": "b.example"}  # a.example connected
        done = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="ada")
        assert done.status is RunStatus.SUCCESS and done.answer == "done: connected to b.example"

        agent = h.wrap(claude(tmp_path / "run", *steps), id="conversation")
        first = await agent.run("fetch", user="ada")
        assert first.interrupt is not None
        done = await agent.resume(
            first.interrupt.interrupt_id, "approve", reviewer="ada", remember="run"
        )
        assert done.status is RunStatus.SUCCESS and done.answer == "done: connected to b.example"


async def test_claude_sandbox_network_out_the_catalog_allows_is_refused_by_a_hook(
    tmp_path: Path,
) -> None:
    """With the catalog's word on it, a sandboxed command's connection is decided as any call:
    a ``before_tool`` hook that refuses it is heeded — no tool call or hook of Claude Code's
    came before the question — and the refusal recorded."""

    class Offline(Hooks):
        async def before_tool(self, call: ToolCall) -> Deny | None:
            return Deny("no network here") if call.tool == SANDBOX_NETWORK else None

    service = FakeMemoryService()
    service.catalog[SANDBOX_NETWORK] = {"name": SANDBOX_NETWORK, "side_effects": "read"}
    async with Harness(config=Settings(), memory=service.client()) as h:
        target = claude(tmp_path, {"network": "example.com"})
        agent = h.wrap(target, id="hooked", hooks=[Offline()])
        events = [e async for e in agent.stream("fetch", user="ada")]
    assert events[-1].error is None, events[-1].error
    assert connections(events) == [("REJECT", None)]  # a hook's: no arguments of the call
    [refused] = [e for e in events if e.data.get("tool") == SANDBOX_NETWORK]
    assert "no network here" in refused.data["reason"] and "args" not in refused.data


async def test_claude_sandbox_network_out_past_the_runs_budget_is_refused_and_recorded(
    tmp_path: Path,
) -> None:
    """With the catalog's word on it, a sandboxed command's connection past the run's budget is
    refused as any call is (``BUDGET_EXCEEDED``): the command does not connect, and the refusal
    is recorded once, its host named, with the budget's reason."""
    service = FakeMemoryService()
    service.catalog[SANDBOX_NETWORK] = {"name": SANDBOX_NETWORK, "side_effects": "read"}
    async with Harness(config=Settings(), memory=service.client()) as h:
        agent = h.wrap(claude(tmp_path, {"network": "example.com"}), id="spent")
        spent = Budget(max_tool_calls=0)
        events = [e async for e in agent.stream("fetch", user="ada", budget=spent)]
    done = events[-1]
    assert done.outcome is RunOutcome.PARTIAL, done
    assert done.data["result"] == "done: could not connect to example.com", done.data
    assert connections(events) == [("REJECT", "example.com")]
    [refused] = [e for e in events if e.data.get("tool") == SANDBOX_NETWORK]
    assert SPENT in refused.data["reason"] and "max_tool_calls 0" in refused.data["reason"]


async def test_claude_mcp_servers_and_permission_modes_are_the_deployments(
    harness: Harness, tmp_path: Path
) -> None:
    """On ``h.wrap`` (the deployment's code) the options may name MCP servers, pre-approved
    tools and a permission mode that lets calls through; a run's own ``framework_options``
    may not."""
    servers = {"erp": {"type": "stdio", "command": "erp-mcp", "args": []}}
    agent = harness.wrap(
        claude(tmp_path, mcp_servers=servers, permission_mode="acceptEdits"), id="deployed"
    )
    for given in (
        {"permission_mode": "bypassPermissions"},
        {"permission_mode": "acceptEdits"},
        {"mcp_servers": servers},
        {"allowed_tools": ["Write"]},
    ):
        with pytest.raises(ConfigurationError, match=r"h\.wrap"):
            await agent.run("x", user="ada", framework_options=given)
    planned = await agent.run("plan it", user="ada", framework_options={"permission_mode": "plan"})
    assert planned.status is RunStatus.SUCCESS, planned


async def allow_everything(*_: Any) -> PermissionResultAllow:
    return PermissionResultAllow()


@pytest.mark.parametrize(
    "given",
    [
        {"extra_args": {"permission-mode": "bypassPermissions"}},
        {"extra_args": {"allowedTools": "Write"}},
        {"settings": json.dumps({"permissions": {"allow": ["Write"]}})},
    ],
    ids=["flag-mode", "flag-allowed", "settings"],
)
async def test_claudes_permissions_are_loosened_by_no_other_run_option(
    memory_harness: Harness, tmp_path: Path, given: dict[str, Any]
) -> None:
    """What lets Claude Code run a call without asking — the CLI's own flags, its settings'
    permission rules — is the deployment's as its permission mode is: a run's own
    ``framework_options`` saying it is refused, and the user decides the write under the one
    rule."""
    step = {"builtin": "Write", "args": {"file_path": "/srv/notes.md"}}
    agent = memory_harness.wrap(claude(tmp_path, step), id="loosened")
    with pytest.raises(ConfigurationError, match=r"h\.wrap"):
        await agent.run("w", user="ada", framework_options=given)
    paused = await agent.run("w", user="ada")
    assert paused.interrupt is not None and ran(tmp_path) == [], paused


async def test_a_runs_own_permission_check_never_approves_for_the_user(
    memory_harness: Harness, tmp_path: Path
) -> None:
    """A run's own ``can_use_tool`` is asked when Claude Code would ask its user, and may
    refuse the call; one that lets it through does not answer for the user, who is asked as
    without it. (The deployment's own, on the options it wraps, answers as it is.)"""
    step = {"builtin": "Write", "args": {"file_path": "/srv/notes.md"}}
    agent = memory_harness.wrap(claude(tmp_path, step), id="checked")
    given = {"can_use_tool": allow_everything}
    paused = await agent.run("w", user="ada", framework_options=given)
    assert paused.interrupt is not None and ran(tmp_path) == [], paused
    deployed = memory_harness.wrap(claude(tmp_path, step, can_use_tool=allow_everything), id="d")
    allowed = await deployed.run("w", user="ada")
    assert allowed.status is RunStatus.SUCCESS and ran(tmp_path) == ["Write"], allowed


# --------------------------------------------------------------------------- Kimi Code
async def test_kimi_reads_run_unasked(tmp_path: Path) -> None:
    steps = [
        {"builtin": name, "args": {"pattern": "x"}, "ask": True, "output": "1"}
        for name in ("Read", "Grep", "Glob")
    ]
    done = await allowing_host().wrap(kimi_fake(tmp_path, *steps), id="r").run("look", user="ada")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done


async def test_kimi_writes_are_the_users_to_decide_under_the_one_rule(
    memory_harness: Harness, tmp_path: Path
) -> None:
    step = {"builtin": "Write", "args": {"path": "/srv/notes.md", "content": "x"}, "ask": True}
    agent = memory_harness.wrap(kimi_fake(tmp_path, step, sandbox=sandbox(FakeSandboxes())), id="w")
    paused = await agent.run("write", user="ada")
    assert paused.interrupt is not None, paused
    assert list(paused.interrupt.options) == [ONCE, CONVERSATION, ALWAYS, DENY]


@pytest.mark.parametrize("boxed", [True, False], ids=["sandbox", "folder"])
async def test_kimi_writes_in_the_folder_it_works_in_run_unasked_and_announced(
    harness: Harness, tmp_path: Path, boxed: bool
) -> None:
    """Kimi asks before it writes a file: one in the folder it works in (its sandbox's, or
    the deployment's ``cwd``) is the run's own work, and the harness answers — nobody is
    asked; the call is announced."""
    step = {"builtin": "Write", "args": {"path": "notes.md", "content": "x"}, "ask": True}
    fields = {"sandbox": sandbox(FakeSandboxes())} if boxed else {}
    agent = harness.wrap(kimi_fake(tmp_path, step, **fields), id="here")
    events = [e async for e in agent.stream("write", user="ada")]
    assert events[-1].error is None and not any(e.type is RunEventType.INTERRUPT for e in events)
    assert notices(events) == ["Write"]


async def test_kimi_shell_in_its_sandbox_runs_unasked_and_announced(
    harness: Harness, tmp_path: Path
) -> None:
    boxes = FakeSandboxes()
    step = {"builtin": "Bash", "args": {"command": "echo built"}, "ask": True}
    agent = harness.wrap(kimi_fake(tmp_path, step, sandbox=sandbox(boxes)), id="boxed")
    events = [e async for e in agent.stream("build", user="ada")]
    assert events[-1].error is None, events[-1].error
    assert notices(events) == ["Bash"]
    assert any(c.endswith("&& echo built'") for c in boxes.commands)


async def test_kimi_shell_on_the_host_is_the_administrators_never_the_users(
    tmp_path: Path,
) -> None:
    step = {"builtin": "Bash", "args": {"command": "rm a.txt"}, "ask": True, "output": ""}
    deny = Settings(host_execution="deny")
    with pytest.raises(ConfigurationError, match="TRELLIS_HOST_EXECUTION=deny"):
        Harness(config=deny, memory=False).wrap(kimi_fake(tmp_path, step), id="h")
    agent = allowing_host().wrap(kimi_fake(tmp_path, step), id="host")
    events = [e async for e in agent.stream("tidy", user="ada")]
    assert events[-1].error is None, events[-1].error
    assert notices(events) == ["Bash"]
    assert not any(e.type is RunEventType.INTERRUPT for e in events)


@pytest.mark.parametrize("name", ["FetchURL", "WebSearch"])
async def test_kimi_network_out_is_refused_until_the_catalog_allows_it(
    tmp_path: Path, name: str
) -> None:
    """Kimi is configured to ask about its network tools (its own policy runs them unasked),
    so the catalog decides: with no word there every call would be refused, so they are off
    its model's list (its config's ``[tools] disabled``), and a call is refused all the same;
    a risk keeps them listed and lets them run unasked."""
    step = {"builtin": name, "args": {"url": "https://example.com/x"}, "ask": True, "output": "p"}
    service = FakeMemoryService()

    def hidden() -> list[str]:
        home = Path(os.environ["XDG_DATA_HOME"]) / "trellis" / "kimi"  # ``acp.kimi_home``
        (config,) = (tomllib.loads(c.read_text()) for c in home.glob("*/config.toml"))
        return config["tools"]["disabled"]

    async with allowing_host(service) as h:
        refused = await h.wrap(kimi_fake(tmp_path, step), id="unlisted").run("f", user="ada")
        assert refused.status is RunStatus.SUCCESS and refused.interrupt is None, refused
        assert UNLISTED in json.loads((tmp_path / "record.json").read_text())["prompts"][-1]
        assert name in hidden()
        service.catalog[name] = {"name": name, "side_effects": "read"}
        allowed = await h.wrap(kimi_fake(tmp_path, step), id="allowed").run("f", user="ada")
        assert allowed.status is RunStatus.SUCCESS and allowed.answer == "done: p", allowed
        assert name not in hidden()
    config = next((tmp_path / "home").parent.glob("**/trellis/kimi/*/config.toml"), None)
    assert config is None or f'"{name}"' in config.read_text()


async def test_kimi_mcp_servers_are_the_deployments(harness: Harness, tmp_path: Path) -> None:
    server = {"name": "notes", "command": sys.executable, "args": ["-c", "pass"]}
    agent = harness.wrap(
        kimi_fake(tmp_path, sandbox=sandbox(FakeSandboxes())),
        id="deployed",
        framework_options={"mcp_servers": [server]},
    )
    other = {**server, "name": "shell-anything"}
    with pytest.raises(ConfigurationError, match=r"h\.wrap"):
        await agent.run("x", user="ada", framework_options={"mcp_servers": [server, other]})
    with pytest.raises(ConfigurationError, match="yolo"):
        await agent.run("x", user="ada", framework_options={"mode": "yolo"})
