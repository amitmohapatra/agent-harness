"""The harness as a library on any system: what macOS and Windows lack or do otherwise, each
simulated here on Linux (CI runs Linux only) — no ``O_NOFOLLOW``, no process groups, no load
average, no ``AF_UNIX``, no ``sh``, no system time-zone database, an OpenAI SDK module that
refuses to import, text read in a locale's encoding, a temporary folder behind a link, names
Windows keeps for its devices, a program found only by its extension, Python's ``Scripts``."""

from __future__ import annotations

import ast
import hashlib
import logging
import os
import subprocess
import sys
import time
import tomllib
import zoneinfo
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trellis.contracts import ToolError
from trellis.harness import files, host
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters import acp
from trellis.harness.admission import Machine
from trellis.harness.sandbox.base import SandboxRef
from trellis.harness.sandbox.local import LocalFolders

SRC = Path(__file__).resolve().parents[2] / "src" / "trellis"


# ------------------------------------------------------------------ a file, never a link
@pytest.mark.parametrize("nofollow", [True, False], ids=["O_NOFOLLOW", "none (Windows)"])
def test_a_file_is_read_as_its_bytes_and_a_link_there_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nofollow: bool
) -> None:
    if not nofollow:
        monkeypatch.delattr(os, "O_NOFOLLOW")
    written = tmp_path / "a.csv"
    written.write_bytes(b"sku,units\r\nA-1,4\r\n")  # its line ends as written: no text mode
    with files.unfollowed(written) as opened:
        assert opened.read() == b"sku,units\r\nA-1,4\r\n"
    assert files.digest_of(written) == hashlib.sha256(written.read_bytes()).hexdigest()
    link = tmp_path / "link.csv"
    link.symlink_to(written)
    with pytest.raises(OSError):
        files.unfollowed(link)
    assert files.digest_of(link) is None
    assert files.digest_of(tmp_path / "none.csv") is None


def test_without_O_NOFOLLOW_a_file_put_in_its_place_while_it_is_opened_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checked, then opened: the file opened must be the one checked (a link swapped in
    between is refused, as ``O_NOFOLLOW`` refuses it)."""
    monkeypatch.delattr(os, "O_NOFOLLOW")
    checked, other = tmp_path / "a.csv", tmp_path / "b.csv"
    checked.write_bytes(b"a")
    other.write_bytes(b"b")
    lstat = os.lstat

    def seen(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:  # the check saw another
        return lstat(other) if str(path) == str(checked) else lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", seen)
    with pytest.raises(OSError, match="replaced"):
        files.unfollowed(checked)


# ------------------------------------------------------------------ the machine's load
def test_the_cpu_is_not_known_without_a_cgroup_or_a_load_average(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = Machine(root=tmp_path / "no-cgroup", meminfo=tmp_path / "no-meminfo")
    assert isinstance(machine.cpu(), float)  # the load average, where there is one
    monkeypatch.delattr(os, "getloadavg")  # Windows: none
    assert machine.cpu() is None
    assert machine.memory() is None


# ------------------------------------------------------------------ the harness's own shell
@pytest.fixture
def fresh_default(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(sandbox_module, "_DEFAULT", {})
    yield


async def test_no_posix_shell_means_no_shell_of_the_harness_said_once(
    fresh_default: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Windows without Git for Windows' ``sh`` on ``PATH``: no shell is given (the harness
    reads the run's folder with ``sh``: every command would fail), why is said once, and a
    ``ReAct`` run answers as ever, offered no ``execute``."""
    from tests.support.chat_model import ScriptedChatModel
    from trellis import Harness, ReAct, Settings
    from trellis.harness.sandbox.backend import JournalBackend

    found = sandbox_module.shutil.which
    monkeypatch.setattr(
        sandbox_module.shutil, "which", lambda name, *a, **k: None if name == "sh" else found(name)
    )
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        assert sandbox_module.default_sandbox() is None
        assert sandbox_module.default_sandbox() is None
        assert isinstance(sandbox_module.default_files(), JournalBackend)
        model = ScriptedChatModel(turns=["Hi."])
        async with Harness(config=Settings()) as h:
            react = h.wrap(ReAct(system_prompt="Help.", model=model), id="r")
            result = await react.run("hello", user="ada")
    assert result.status.value == "SUCCESS" and result.answer == "Hi.", result.error
    assert all("execute" not in r.get("tools", []) for r in model.requests), model.requests
    assert caplog.text.count("no POSIX shell (sh)") == 1


def test_with_a_posix_shell_the_default_folder_is_given(fresh_default: None) -> None:
    assert sandbox_module.default_sandbox() is not None


@pytest.mark.parametrize("groups", [True, False], ids=["killpg", "none (Windows)"])
async def test_a_command_past_its_time_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, groups: bool
) -> None:
    if not groups:
        monkeypatch.delattr(os, "killpg")
    folders = LocalFolders(tmp_path)
    ref = SandboxRef(provider="local", id="trellis-kill", labels={})
    box = await folders.create(ref)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        await box.exec("sleep 30", timeout=0.5)
    assert time.monotonic() - began < 10


async def test_a_temporary_folder_behind_a_link_works_as_its_target(tmp_path: Path) -> None:
    """macOS: ``/var`` (``TMPDIR``'s) is a link to ``/private/var``. A run's folder there
    writes its outputs, reads them back, and keeps them by their digest."""
    real = tmp_path / "private"
    real.mkdir()
    linked = tmp_path / "var"
    linked.symlink_to(real, target_is_directory=True)
    folders = LocalFolders(linked / "trellis-runs")
    box = await folders.create(SandboxRef(provider="local", id="trellis-mac", labels={}))
    done = await box.exec(
        "mkdir -p /outputs && printf 'a,b\\n' > /outputs/r.csv && cat /outputs/r.csv"
    )
    assert done.exit_code == 0 and done.stdout == "a,b\n", done
    assert await box.read("/outputs/r.csv") == b"a,b\n"
    kept = real / "trellis-runs" / "trellis-mac" / "outputs" / "r.csv"
    assert files.digest_of(linked / "trellis-runs" / "trellis-mac" / "outputs" / "r.csv") == (
        hashlib.sha256(kept.read_bytes()).hexdigest()
    )


# ------------------------------------------------------------------ names Windows keeps
@pytest.mark.parametrize(
    "name", ["con", "CON.txt", "nul.tar.gz", "Aux.csv", "com1.xlsx", "com0", "lpt9.log", "report."]
)
def test_a_windows_device_or_a_name_ending_in_a_dot_is_no_file_name_and_a_part_of_it_digested(
    name: str,
) -> None:
    """Windows writes ``nul.txt`` to its null device and keeps ``report.`` as ``report``: such
    a name is refused (the model reads why), and a path's part so named (a user's id) is its
    digest - the same on every system, so a store moved between them reads the same."""
    with pytest.raises(ToolError, match="every system keeps"):
        files.file_name(name)
    assert files.part(name) == hashlib.sha256(name.encode()).hexdigest()[:32]


def test_a_name_that_only_starts_like_a_device_is_kept_as_it_is() -> None:
    for name in ("console.txt", "nullable.csv", "com10.log", "auxiliary", "con-report.xlsx", "lpt"):
        assert files.file_name(name) == name
        assert files.part(name) == name


# ------------------------------------------------------------------ programs
def test_an_agents_program_named_alone_is_named_where_its_path_finds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows starts a program named alone only as a ``.exe`` (npm installs Kimi Code's
    ``kimi`` as ``kimi.cmd``): the harness names it by where the agent's ``PATH`` finds it."""
    folder = tmp_path / "bin"
    folder.mkdir()
    program = folder / "agent"
    program.write_text("#!/bin/sh\n", encoding="utf-8")
    program.chmod(0o755)
    env = {"PATH": str(folder)}
    assert acp.launchable(("agent", "acp"), env) == (str(program), "acp")
    # named with its folder, or found nowhere: as it is (its start says why it fails)
    assert acp.launchable(("./agent", "acp"), env) == ("./agent", "acp")
    assert acp.launchable(("none", "acp"), env) == ("none", "acp")
    # no PATH of its own: this process's, as the ACP SDK starts it
    monkeypatch.setenv("PATH", str(folder))
    assert acp.launchable(("agent",), {}) == (str(program),)
    assert acp.missing(acp.KIMI, {}) is not None  # no ripgrep in that folder: said


def test_pythons_own_programs_are_trusted_where_its_scheme_keeps_them() -> None:
    """A Python keeps its programs in ``bin`` on POSIX, ``Scripts`` on Windows: the shell's
    trusted folders hold the folder its scheme names (Windows' scheme, ``nt``, simulated)."""
    code = (
        "import os, sys, sysconfig\n"
        "real = sysconfig.get_path\n"
        "sysconfig.get_path = lambda name, scheme=None, vars=None, expand=True: "
        "real(name, 'nt', vars, expand)\n"
        "from trellis.harness.governance import shell\n"
        "print(os.path.join(sys.prefix, 'Scripts') in shell.SYSTEM)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC.parent)}
    said = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert said.stdout.strip() == "True", said.stderr


# ------------------------------------------------------------------ Docker, OpenAI
@pytest.mark.parametrize("where", ["unix:///var/run/docker.sock", "npipe:////./pipe/docker_engine"])
def test_without_unix_sockets_docker_does_not_answer_and_nothing_fails(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    import socket

    windows = SimpleNamespace(
        SOCK_STREAM=socket.SOCK_STREAM,
        socket=socket.socket,
        create_connection=socket.create_connection,
    )
    monkeypatch.setattr(sandbox_module, "socket", windows)
    monkeypatch.setenv("DOCKER_HOST", where)
    assert sandbox_module.docker_answers() is False


def test_an_openai_agent_wraps_where_the_sdk_has_no_unix_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OpenAI Agents SDK refuses to import its Unix-local sandbox on Windows."""
    from agents import Agent

    monkeypatch.setitem(sys.modules, "agents.sandbox.sandboxes.unix_local", None)
    assert host._openai(Agent(name="a", instructions="Help."), {}) == []


# ------------------------------------------------------------------ time zones
def test_tzdata_is_a_dependency() -> None:
    """Windows has no system time-zone database (nor do some slim images): ``zoneinfo`` reads
    the ``tzdata`` package there."""
    project = tomllib.loads((SRC.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(
        d.split(";")[0].strip().startswith("tzdata") for d in project["project"]["dependencies"]
    )


@pytest.fixture
def no_system_zones() -> Iterator[None]:
    zoneinfo.reset_tzpath(to=[])
    zoneinfo.ZoneInfo.clear_cache()
    try:
        yield
    finally:
        zoneinfo.reset_tzpath()
        zoneinfo.ZoneInfo.clear_cache()


async def test_a_run_and_a_schedule_in_a_zone_without_a_system_tz_database(
    no_system_zones: None,
) -> None:
    """Without one, every ReAct run failed (``No time zone found with key UTC``), and so did
    every schedule in a zone."""
    from tests.support.chat_model import ScriptedChatModel
    from trellis import Harness, ReAct, Settings

    zoneinfo.ZoneInfo("Asia/Kolkata")
    async with Harness(config=Settings()) as h:
        react = h.wrap(ReAct(system_prompt="Help.", model=ScriptedChatModel(turns=["Hi."])), id="r")
        assert (await react.run("hello", user="ada")).answer == "Hi."

        async def chat(input: str, agent: Any) -> str:
            made = await agent.tools.call(
                "schedule_task", task="check", when="0 9 * * *", timezone="Asia/Kolkata"
            )
            return str(made)

        agent = h.wrap(chat, id="s")
        assert "Asia/Kolkata" in str((await agent.run("daily at 9", user="ada")).answer)
        [made] = h.runs._schedules.values()  # type: ignore[attr-defined]
        assert made.timezone == "Asia/Kolkata"


# ------------------------------------------------------------------ text, as UTF-8
#: Modules whose ``open`` reads no text in a locale's encoding (archives; ``os.open``'s flags).
BINARY_OPENERS = frozenset({"tarfile", "zipfile", "gzip", "bz2", "lzma", "os"})


def _text_io_without_encoding(tree: ast.AST) -> Iterator[int]:
    """The lines of calls that read or write text in the locale's encoding: ``open()`` or
    ``Path.open()`` in a text mode, ``read_text()``, ``write_text()``, without an encoding."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        named = {k.arg for k in node.keywords}
        if "encoding" in named:
            continue
        if (name == "read_text" and not node.args) or (name == "write_text" and len(node.args) < 2):
            yield node.lineno
        elif name == "open":
            owner = (
                func.value.id
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                else None
            )
            if owner in BINARY_OPENERS:
                continue
            builtin = isinstance(func, ast.Name) or owner == "io"  # open(file, mode)
            given = next((k.value for k in node.keywords if k.arg == "mode"), None)
            args = node.args[1:] if builtin else node.args  # Path.open(mode)
            mode = given or (args[0] if args else None)
            if mode is None or (
                isinstance(mode, ast.Constant)
                and isinstance(mode.value, str)
                and "b" not in mode.value
            ):
                yield node.lineno


def test_every_text_read_and_write_names_its_encoding() -> None:
    """Windows reads and writes text in its locale's encoding (cp1252) unless told: a Kimi
    config or a settings file with a non-ASCII path came back garbled, or not at all."""
    found = [
        f"{path.relative_to(SRC)}:{line}"
        for path in sorted(SRC.rglob("*.py"))
        for line in _text_io_without_encoding(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert not found, found


def test_the_scan_finds_text_io_without_an_encoding() -> None:
    said = ast.parse(
        "p.read_text()\np.write_text(t)\nopen(f)\nopen(f, 'w')\np.open('r')\n"
        "p.read_text(encoding='utf-8')\np.write_text(t, 'utf-8')\nopen(f, 'rb')\np.open('wb')\n"
        "os.open(f, 0)\ntarfile.open(fileobj=b, mode='w')\nio.open(f)\np.open()\n"
    )
    assert sorted(_text_io_without_encoding(said)) == [1, 2, 3, 4, 5, 12, 13]
