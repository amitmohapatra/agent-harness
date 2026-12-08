"""Shell commands are allowed by default; ``TRELLIS_HOST_EXECUTION=deny`` is the
administrator's switch that turns off every shell outside a sandbox (``trellis.harness.host``).

* The harness's own commands on this machine go through its isolation layer: ``sandbox()``
  with no provider is Docker when its daemon answers, else ``HostSandbox`` when it can isolate,
  else no shell, each command refused with the reason (said once).
* The shell the harness gives an agent by itself is the isolation layer's: where this machine
  cannot isolate a command, an agent that would get it is refused at ``h.wrap`` (as is
  ``harness_tools()``), naming why and the fixes, and left as it was; one that would not
  (``without=["code"]``, ``deny``, Claude Code's and Kimi Code's own shells, a Deep Agent the
  framework allows none, a sandbox given as the default) is not.
* The frameworks' own shells (Claude Code's, Kimi Code's, an OpenAI local shell or Unix-local
  sandbox, LangChain's host shell) run as they do; a team's own Claude ``SandboxSettings`` is
  honoured as given.
* Deep Agents' ``LocalShellBackend`` runs with no isolation: refused at ``h.wrap`` whatever the
  setting, naming ``sandbox()``.
* ``deny`` refuses, per adapter, Claude Code's shell (``Bash``, ``PowerShell``, ``REPL``,
  ``Monitor``) and Kimi's ``Bash`` on the host, an OpenAI local shell tool or Unix-local
  sandbox, LangChain's host shell, and the isolation layer's own commands; commands in a
  sandbox are not affected."""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions

from tests.support.adapters import CLI
from tests.support.chat_model import ScriptedChatModel
from tests.support.claude_reads import read_fence, run_folders
from tests.support.sandbox import FakeSandboxes
from tests.unit.test_host_execution import HOST_PATHS
from trellis import Harness, ReAct, Settings, sandbox
from trellis.contracts import ConfigurationError, RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters.acp import kimi
from trellis.harness.sandbox import HostSandbox, SandboxRef
from trellis.harness.sandbox.shared import SharedDockerSandbox


def claude(tmp: Path, *steps: dict[str, Any], **fields: Any) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        cli_path=CLI,
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps([*steps, {"text": "said: {last}"}]),
            "FAKE_CLAUDE_SESSIONS": str(tmp),
            "FAKE_CLAUDE_RECORD": str(tmp / "cli.json"),
            "FAKE_CLAUDE_BUILTINS": str(tmp / "builtins.jsonl"),
        },
        **fields,
    )


def deny() -> Harness:
    return Harness(config=Settings(host_execution="deny"), memory=False)


# --------------------------------------------------------------------------- the setting
def test_shell_commands_are_allowed_by_default_and_deny_is_the_only_other_value() -> None:
    assert Settings().host_execution == "allow"
    assert Settings.from_env({}).host_execution == "allow"
    assert Settings.from_env({"TRELLIS_HOST_EXECUTION": "deny"}).host_execution == "deny"
    with pytest.raises(ValueError, match="host_execution"):
        Settings.from_env({"TRELLIS_HOST_EXECUTION": "maybe"})


@pytest.mark.parametrize("way", sorted(HOST_PATHS))
def test_deny_switches_each_adapters_shell_off_and_the_default_wraps_it(way: str) -> None:
    target, options, fix = HOST_PATHS[way]
    with pytest.raises(ConfigurationError, match="TRELLIS_HOST_EXECUTION=deny") as refused:
        deny().wrap(target(), id=way, framework_options=options())
    assert fix in str(refused.value)
    allowed = Harness(config=Settings(), memory=False)
    allowed.wrap(target(), id=way, framework_options=options())
    assert way in allowed.agents


def test_deny_leaves_commands_in_a_sandbox_alone() -> None:
    h = deny()
    boxed: Any = {"enabled": True, "allowUnsandboxedCommands": False}
    h.wrap(ClaudeAgentOptions(sandbox=boxed), id="claude-boxed")
    h.wrap(kimi(sandbox=sandbox(FakeSandboxes())), id="kimi-boxed")
    h.wrap(ReAct("s", ScriptedChatModel(turns=[]), backend=sandbox(FakeSandboxes())), id="react")
    assert set(h.agents) == {"claude-boxed", "kimi-boxed", "react"}


# --------------------------------------------------------------------------- Claude Code
async def test_a_teams_own_claude_sandbox_is_honoured_as_given(tmp_path: Path) -> None:
    """The harness turns nothing of Claude Code's sandbox on or off: the team's settings go to
    the CLI as given — its commands' reads kept to the run's folders (ADR 0011), as the team
    named none — and none when it gave none."""
    given: Any = {"enabled": True, "excludedCommands": ["git"]}
    h = Harness(config=Settings(), memory=False)
    await h.wrap(claude(tmp_path, sandbox=given), id="given").run("hi", user="ada")
    argv = json.loads((tmp_path / "cli.json").read_text())["argv"]
    fence = read_fence(run_folders(os.getcwd(), user="ada"))
    sent = {**given, "filesystem": fence} if fence else given
    assert json.loads(argv[argv.index("--settings") + 1])["sandbox"] == sent
    await h.wrap(claude(tmp_path), id="none").run("hi", user="ada")
    argv = json.loads((tmp_path / "cli.json").read_text())["argv"]
    assert "--settings" not in argv or "sandbox" not in json.loads(
        argv[argv.index("--settings") + 1]
    )


# ------------------------------------------------------- where this machine cannot isolate
@pytest.fixture
def cannot(monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine that cannot isolate a command (here: the layer says so), the harness's own
    shell made again (``tests/conftest.py`` gives none)."""
    monkeypatch.setattr(sandbox_module, "_DEFAULT", {})
    monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: "no root here")


async def test_where_it_cannot_isolate_an_agent_given_the_harnesss_shell_is_refused(
    cannot: None,
) -> None:
    """Never a shell as the service's own user: ``ReAct``, a function and a graph built by hand
    (``harness_tools()``) are refused at the start, naming why and each fix."""

    async def work(input: str, agent: Any) -> str:
        return "ran"

    h = Harness(config=Settings(), memory=False)
    fixes = (
        r"Run the service as root \(a container with SYS_ADMIN\).*helper=\(\"sudo\", \"-n\"\).*"
        r"sandbox\(\) of its own.*without=\[\"code\"\].*TRELLIS_HOST_EXECUTION=deny"
    )
    for target, name in ((ReAct("s", ScriptedChatModel(turns=["hi"])), "r"), (work, "fn")):
        with pytest.raises(ConfigurationError, match=fixes) as refused:
            h.wrap(target, id=name)
        said = str(refused.value)
        assert said.startswith(f"agent {name!r} would get the harness's own shell")
        assert "cannot be isolated here: no root here" in said and name not in h.agents
    with pytest.raises(ConfigurationError, match=r"a graph given the harness's tools.*no root"):
        await h.harness_tools()


async def test_where_it_cannot_isolate_an_agent_without_the_harnesss_shell_runs(
    cannot: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused only where the harness's own shell would be given: not ``without=["code"]``,
    not under ``deny``, not Claude Code's or Kimi Code's own shell, not a Deep Agent its
    framework allows none (permissions over its files), not a sandbox given as the default."""
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend
    from deepagents.middleware.permissions import FilesystemPermission

    h = Harness(config=Settings(), memory=False)
    model = ScriptedChatModel(turns=["hi"])
    done = await h.wrap(ReAct("s", model), id="off", without=["code"]).run("hi", user="ada")
    assert done.status is RunStatus.SUCCESS and done.answer == "hi", done.error
    deny().wrap(ReAct("s", ScriptedChatModel(turns=[])), id="denied")
    h.wrap(claude(tmp_path), id="claude")
    h.wrap(kimi(), id="kimi")
    rule = FilesystemPermission(operations=["write"], paths=["/reference/**"], mode="deny")
    disk = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    ruled = create_deep_agent(
        model=ScriptedChatModel(turns=[]), tools=[], backend=disk, permissions=[rule]
    )
    assert h.wrap(ruled, id="deep-rules").code is None
    given = sandbox(FakeSandboxes())
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", given)
    assert h.wrap(ReAct("s", ScriptedChatModel(turns=[])), id="given").code is given


def test_a_deep_agent_refused_is_left_as_it_was(cannot: None) -> None:
    """The refusal comes before the harness turns its framework's own shell on: its
    ``execute`` keeps its description and its backend, and the same graph wraps once the
    shell is off."""
    from deepagents import create_deep_agent

    from trellis.harness.adapters.langgraph import _idle_owner, graph_tools

    built = create_deep_agent(model=ScriptedChatModel(turns=[]), tools=[])
    owners = [o for t in graph_tools(built) if (o := _idle_owner(t)) is not None]
    before = [(t.name, t.description) for t in graph_tools(built)]
    backends = [o.backend for o in owners]
    h = Harness(config=Settings(), memory=False)
    with pytest.raises(ConfigurationError, match="would get the harness's own shell"):
        h.wrap(built, id="deep")
    assert [(t.name, t.description) for t in graph_tools(built)] == before
    assert [o.backend for o in owners] == backends and owners
    assert h.wrap(built, id="deep", without=["code"]).code is None


def test_off_linux_the_refusal_offers_no_root_and_the_agent_is_built_as_ever(
    cannot: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On macOS or Windows (with Git for Windows' ``sh``) the isolation layer cannot run: a
    ``ReAct`` is built and the default made as anywhere, and the refusal offers no root."""
    monkeypatch.setattr(sandbox_module, "sys", SimpleNamespace(platform="darwin"))
    react = ReAct("s", ScriptedChatModel(turns=[]))
    assert isinstance(sandbox_module.default_sandbox(), sandbox_module.SandboxSource)
    with pytest.raises(ConfigurationError, match="no root here") as refused:
        Harness(config=Settings(), memory=False).wrap(react, id="mac")
    assert "as root" not in str(refused.value) and "without=" in str(refused.value)


def test_an_installed_layer_is_the_harnesss_own_shell_from_then_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``host.install`` makes its layer the one the harness gives agents by itself: the default
    made before it is made again; one a test gave (or none) is kept."""
    from trellis.harness import host
    from trellis.harness.sandbox.isolation import host_layer

    monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: None)
    monkeypatch.setattr(sandbox_module, "_DEFAULT", {})
    first = sandbox_module.default_sandbox()
    assert first is not None and first.provider is host_layer()
    layer = HostSandbox(str(tmp_path / "workspaces"))
    before = host.install(layer)
    try:
        now = sandbox_module.default_sandbox()
        assert now is not None and now is not first and now.provider is layer
        given = sandbox(FakeSandboxes())
        monkeypatch.setitem(sandbox_module._DEFAULT, "default", given)
        host.install(layer)
        assert sandbox_module.default_sandbox() is given  # a test's own: kept
    finally:
        host.install(before)


# --------------------------------------------------------------------------- sandbox()
def test_a_sandbox_with_no_provider_falls_back_from_docker_to_the_hosts_isolation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(sandbox_module, "docker_answers", lambda: True)
    assert isinstance(sandbox().provider_for(), SharedDockerSandbox)
    monkeypatch.setattr(sandbox_module, "docker_answers", lambda: False)
    monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: None)
    assert isinstance(sandbox().provider_for(), HostSandbox)
    monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: "no root here")
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        none = sandbox().provider_for()
        sandbox().provider_for()
    assert isinstance(none, sandbox_module.NoShell) and none.why == "no root here"
    assert len([r for r in caplog.records if "no root here" in r.getMessage()]) == 1
    given = FakeSandboxes()
    assert sandbox(given).provider_for() is given


async def test_with_no_shell_each_command_is_refused_with_the_reason() -> None:
    none = sandbox_module.NoShell("no unshare here")
    ref = SandboxRef(provider=none.name, id="trellis-r1", labels={})
    for call in (none.create(ref), none.attach(ref)):
        with pytest.raises(ConfigurationError, match=r"no Docker daemon answers.*no unshare here"):
            await call
    await none.delete(ref)
    assert await none.labelled({}) == []


async def test_deny_switches_the_isolation_layers_commands_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sandbox on this machine (``HostSandbox``) is a host command: under ``deny`` its first
    call is refused, naming the setting, and its card is not read."""
    monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: None)
    box = sandbox(HostSandbox())
    turns = [("execute", {"command": "ls"}), "done"]
    scripted = ScriptedChatModel(turns=turns)
    agent = deny().wrap(ReAct("s", scripted, backend=box), id="host-box")
    done = await agent.run("ls", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "TRELLIS_HOST_EXECUTION=deny" in str(scripted.seen[-1][-1].content)


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[str]:
    """A Docker daemon's ``/_ping`` on a unix socket: ``OK``."""
    path = str(tmp_path / "docker.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen()

    def answer() -> None:
        conn, _ = server.accept()
        with conn:
            conn.recv(256)
            conn.sendall(b"HTTP/1.0 200 OK\r\n\r\nOK")

    threading.Thread(target=answer, daemon=True).start()
    yield path
    server.close()


def test_docker_answers_where_its_daemon_does(
    monkeypatch: pytest.MonkeyPatch, daemon: str, tmp_path: Path
) -> None:
    monkeypatch.setattr(sandbox_module, "docker_host", lambda: f"unix://{daemon}")
    assert sandbox_module.docker_answers()
    monkeypatch.setattr(sandbox_module, "docker_host", lambda: f"unix://{tmp_path}/none.sock")
    assert not sandbox_module.docker_answers()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setattr(sandbox_module, "docker_host", lambda: f"tcp://127.0.0.1:{port}")
    assert not sandbox_module.docker_answers()
    monkeypatch.setattr(sandbox_module, "docker_host", lambda: "npipe:////./pipe/docker")
    assert not sandbox_module.docker_answers()
