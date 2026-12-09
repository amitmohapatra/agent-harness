"""Shell commands are allowed by default; ``TRELLIS_HOST_EXECUTION=deny`` is the
administrator's switch that turns off every shell outside a sandbox (``trellis.harness.host``).

* ``sandbox()`` with no provider is Docker when its daemon answers, else the layer the
  deployment installed (``host.install``) while it can isolate, else the run's own folder on
  this machine with no isolation, as the harness's own shell (said once); with no POSIX ``sh``
  there, no shell, each command refused with the reason.
* The frameworks' own shells (Claude Code's, Kimi Code's, an OpenAI local shell or Unix-local
  sandbox, LangChain's host shell) run as they do; a team's own Claude ``SandboxSettings`` is
  honoured as given.
* Deep Agents' ``LocalShellBackend`` runs with no isolation: refused at ``h.wrap`` whatever the
  setting, naming ``sandbox()``.
* ``deny`` refuses, per adapter, Claude Code's shell (``Bash``, ``PowerShell``, ``REPL``,
  ``Monitor``) and Kimi's ``Bash`` on the host, an OpenAI local shell tool or Unix-local
  sandbox, LangChain's host shell, the isolation layer's own commands, and a ``sandbox()``
  that would run in the run's own folder; commands in a sandbox are not affected."""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions

from tests.support.adapters import CLI
from tests.support.chat_model import ScriptedChatModel
from tests.support.claude_reads import read_fence, run_folders
from tests.support.sandbox import FakeSandboxes
from tests.unit.test_host_execution import HOST_PATHS
from trellis import Harness, ReAct, Runtime, Settings, current, sandbox
from trellis.contracts import ConfigurationError, RunStatus
from trellis.harness import host
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters.acp import kimi
from trellis.harness.sandbox import HostSandbox, SandboxRef
from trellis.harness.sandbox.local import LocalFolders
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


# --------------------------------------------------------------------------- sandbox()
@pytest.fixture
def plain(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LocalFolders:
    """No Docker daemon answers, and this machine could isolate (``HostSandbox``): the run's own
    folder is still the one a ``sandbox()`` given no provider works in, the harness's own
    shell's (``default_sandbox``), its runs' folders under the test's."""
    monkeypatch.setattr(sandbox_module, "docker_answers", lambda: False)
    monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: None)
    folders = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(folders))
    sandbox_module._said_once.cache_clear()  # said once a process: this test's process
    return folders


def said_plain(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "trellis.sandbox" and "in the run's own folder" in r.getMessage()
    ]


def test_a_sandbox_with_no_provider_is_docker_else_the_runs_own_folder_said_once(
    plain: LocalFolders, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(sandbox_module, "docker_answers", lambda: True)
    assert isinstance(sandbox().provider_for(), SharedDockerSandbox)
    monkeypatch.setattr(sandbox_module, "docker_answers", lambda: False)
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        first, second = sandbox().provider_for(), sandbox().provider_for()
    assert first is plain and second is plain  # never the isolation layer by itself
    [said] = said_plain(caplog)
    assert said.startswith("no Docker daemon answers") and "with no isolation" in said
    given = FakeSandboxes()
    assert sandbox(given).provider_for() is given


def test_a_layer_the_deployment_installed_is_used_while_it_can_isolate(
    plain: LocalFolders, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer = HostSandbox()
    before = host.install(layer)
    try:
        assert sandbox().provider_for() is layer
        monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: "no root here")
        assert sandbox().provider_for() is plain
    finally:
        host.install(before)


async def test_with_no_posix_shell_a_sandbox_with_no_provider_has_none_said_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No Docker daemon and no ``sh`` (Windows without Git for Windows'): no shell, as for the
    harness's own (``NO_POSIX_SHELL``, said once), each command refused with the reason."""
    monkeypatch.setattr(sandbox_module, "docker_answers", lambda: False)
    monkeypatch.setattr(HostSandbox, "cannot_isolate", lambda self: None)
    monkeypatch.setattr(sandbox_module, "_DEFAULT", {})
    found = sandbox_module.shutil.which
    monkeypatch.setattr(
        sandbox_module.shutil, "which", lambda name, *a, **k: None if name == "sh" else found(name)
    )
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        none = sandbox().provider_for()
        sandbox().provider_for()
    assert isinstance(none, sandbox_module.NoShell)
    assert caplog.text.count("no POSIX shell (sh)") == 1
    ref = SandboxRef(provider=none.name, id="trellis-r1", labels={})
    for call in (none.create(ref), none.attach(ref)):
        with pytest.raises(ConfigurationError, match=r"no Docker daemon answers.*no POSIX shell"):
            await call
    await none.delete(ref)
    assert await none.labelled({}) == []


async def test_with_no_docker_daemon_a_sandbox_runs_in_the_runs_own_folder(
    plain: LocalFolders,
) -> None:
    """A command runs in the run's folder on this machine, and a file it writes in ``outputs/``
    is the user's, as with the harness's own shell; the folder goes with the run."""
    harness = Harness(config=Settings(files_url=f"memory://plain-{id(object())}"), memory=False)
    seen: dict[str, Any] = {}

    async def work(input: str, agent: Runtime) -> str:
        await agent.tools.use(sandbox().tools())
        seen["ran"] = await agent.tools.call(
            "sandbox_exec", command="pwd; printf '6,7' > outputs/pair.csv"
        )
        seen["runtime"] = current()
        return "done"

    done = await harness.wrap(work, id="plain").run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert str(plain.root) in str(seen["ran"])  # ran here, in the run's own folder
    runtime = seen["runtime"]
    assert [f["name"] for f in runtime.replay.journal.files] == ["pair.csv"]
    assert await harness.files.size(runtime.files_folder(), "pair.csv") == 3
    assert not list(plain.root.glob("trellis-*"))  # removed with its run
    await harness.aclose()


async def test_deny_refuses_a_sandbox_that_would_run_in_the_runs_own_folder(
    plain: LocalFolders, tmp_path: Path
) -> None:
    """Under ``deny`` a ``sandbox()`` with no Docker daemon runs nothing on this machine: as a
    backend, its first call is refused (``HOST_DENIED``); as tools, the same."""
    marker = tmp_path / "ran"
    turns = [("execute", {"command": f"touch {marker}"}), "done"]
    scripted = ScriptedChatModel(turns=turns)
    agent = deny().wrap(ReAct("s", scripted, backend=sandbox()), id="plain-box")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert sandbox_module.HOST_DENIED in str(scripted.seen[-1][-1].content)

    async def work(input: str, agent: Runtime) -> str:
        await agent.tools.use(sandbox().tools())
        return str(await agent.tools.call("sandbox_exec", command=f"touch {marker}"))

    done = await deny().wrap(work, id="plain-tools").run("go", user="ada")
    assert done.answer == f"sandbox_exec failed: {sandbox_module.HOST_DENIED}", done.error
    assert not marker.exists() and not plain.root.exists()  # nothing ran, nothing was made


async def test_deny_refuses_kimis_terminal_in_a_sandbox_that_would_run_in_the_runs_own_folder(
    plain: LocalFolders, tmp_path: Path
) -> None:
    """Kimi's ``Bash`` in ``kimi(sandbox=sandbox())`` runs in the terminal the harness serves,
    in the run's sandbox: under ``deny`` with no Docker daemon, refused, nothing run here."""
    from tests.integration.test_acp import fake, recorded

    marker = tmp_path / "ran"
    script = [
        {"builtin": "Bash", "args": {"command": f"touch {marker}"}},
        {"text": "{last}"},
    ]
    target = fake(tmp_path, script, sandbox=sandbox(), env={"FAKE_ACP_RAW": "1"})
    async with deny() as h:
        done = await h.wrap(target, id="kimi-plain").run("work", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    [ran] = [t for t in recorded(tmp_path)["terminal"] if "exit" in t]
    assert ran["exit"] is None and sandbox_module.HOST_DENIED in ran["output"]
    assert not marker.exists() and not plain.root.exists()  # nothing ran, nothing was made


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
