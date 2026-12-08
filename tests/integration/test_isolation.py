"""The isolation layer on this machine, with real processes and real uids (``HostSandbox``,
``isolated_run``): each run works in a workspace of its own (mode 0700) as an unprivileged uid
of its own, inside its tenant's base directory and uid range; it cannot read, list or write
another run's workspace, see or signal another run's processes, or read the service's files
or environment; the network is off; each limit stops a runaway command and says which, while
other runs keep working; a run's end kills its processes, deletes its workspace and frees its
uid; the reaper removes what ended runs left, and what a dead process left once its death is
proven (never while it lives, never where nothing proves it); a run's commands fail past its
disk budget until it deletes files, the model told why; every command is audited; and a
service that cannot switch uid refuses to run commands here at all. Run as root, or with a
password-less sudo (``tests/support/isolation.py``)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest

from tests.support.isolation import as_root, fresh_root, processes_of, root_helper
from trellis import Harness, Runtime, Settings
from trellis.contracts import ConfigurationError, RunEventType, RunStatus, ToolError
from trellis.harness.sandbox import ExecResult, SandboxLost, SandboxRef, SandboxSpec, base, reap
from trellis.harness.sandbox.base import LIMIT_HINTS, RUN, TENANT
from trellis.harness.sandbox.isolation import (
    AUDIT,
    MAKER,
    MAKERS,
    OUTPUT_BYTES,
    PATH,
    REGISTRY,
    HostSandbox,
    Limits,
    Ran,
    Runner,
    isolated_end,
    isolated_run,
    name_of,
)

SECRET: Final = "sk-service-0123456789"
#: A ``mkdir`` that succeeds on a folder that is there, as uutils' (``/bin/mkdir`` on Ubuntu
#: 26.04, GitHub's ubuntu-latest) does when two calls race to make one folder: it checks that the
#: folder is not there, then takes its EEXIST for success when the other call made it first.
NOT_EXCLUSIVE: Final = (
    'mkdir() { command mkdir "$@" 2>/dev/null; for d; do :; done; [ -d "$d" ]; }\n'
)


@pytest.fixture
def helper() -> tuple[str, ...]:
    return root_helper()


@pytest.fixture
def root(helper: tuple[str, ...]) -> Iterator[str]:
    yield from fresh_root(helper)


@pytest.fixture
async def layer(helper: tuple[str, ...], root: str) -> AsyncIterator[HostSandbox]:
    yield HostSandbox(root, helper=helper)


class Runs:
    """The run store, as the reaper reads it: whether each run it knows has ended."""

    def __init__(self, ended: dict[str, bool]) -> None:
        self.ended = ended

    async def get(self, run_id: str, *, tenant: str) -> Any:
        known = self.ended.get(run_id)
        return None if known is None else SimpleNamespace(final=known)


class RacingMkdir:
    """Root commands whose ``mkdir`` is not exclusive (:data:`NOT_EXCLUSIVE`): every call
    loses the race."""

    def __init__(self, runner: Runner) -> None:
        self.runner = runner

    async def run(
        self, argv: Sequence[str], *, stdin: bytes | None = None, keep: int | None = OUTPUT_BYTES
    ) -> Ran:
        shell, flag, script, *rest = argv
        return await self.runner.run(
            [shell, flag, NOT_EXCLUSIVE + script, *rest], stdin=stdin, keep=keep
        )


async def run(layer: HostSandbox, run_id: str, command: str, **kw: Any) -> ExecResult:
    return await isolated_run(kw.pop("tenant", "acme"), "ada", run_id, command, layer=layer, **kw)


async def test_each_run_works_as_a_uid_of_its_own_in_a_0700_workspace(layer: HostSandbox) -> None:
    one = await run(layer, "r1", "id -u; id -g; id -G; stat -c '%a %u' .; pwd")
    two = await run(layer, "r2", "id -u")
    uid, gid, groups, mode, home = one.stdout.splitlines()
    assert one.exit_code == 0 and int(uid) >= layer.isolation.uid_base
    assert gid == uid and groups == uid  # no group of the service's, none shared
    assert mode == f"700 {uid}"
    assert int(two.stdout) != int(uid) and int(uid) != os.getuid()
    assert home.startswith(f"{layer.isolation.root}/") and home.endswith(f"/{name_of('r1')}")
    again = await run(layer, "r1", "id -u")  # the same run: the same workspace and uid
    assert again.stdout.strip() == uid


async def test_one_run_cannot_read_list_or_write_another_runs_workspace(
    layer: HostSandbox,
) -> None:
    mine = await run(layer, "r1", "echo private > secret.txt; pwd")
    home = mine.stdout.strip()
    other = await run(
        layer,
        "r2",
        f"cat {home}/secret.txt; echo rc=$?; ls {home}; echo rc=$?; "
        f"echo x > {home}/planted; echo rc=$?; ls {os.path.dirname(home)}; echo rc=$?",
    )
    assert "private" not in other.stdout
    assert re.findall(r"rc=(\d+)", other.stdout) == ["1", "2", "2", "2"], other
    assert "Permission denied" in other.stderr
    with pytest.raises(ToolError, match="no file"):  # by its path, through the tool too
        await (await layer.workspace("acme", "ada", "r2")).read(f"{home}/secret.txt")


async def test_one_run_cannot_see_or_signal_another_runs_processes(layer: HostSandbox) -> None:
    sleeper = asyncio.create_task(run(layer, "r1", "exec sleep 30"))
    ws = await layer.workspace("acme", "ada", "r1")
    for _ in range(100):  # until its command runs
        if processes_of(ws.uid):
            break
        await asyncio.sleep(0.05)
    [line] = processes_of(ws.uid)
    pid = line.split()[0]
    seen = await run(layer, "r2", f"ps -e -o pid=,user=,args=; kill -9 {pid}; echo rc=$?")
    assert "sleep 30" not in seen.stdout  # only its own processes
    assert seen.stdout.strip().endswith("rc=1") and processes_of(ws.uid)  # still running
    assert len([p for p in seen.stdout.splitlines() if "rc=" not in p]) <= 3, seen.stdout
    await isolated_end("r1", layer=layer)  # its end kills it
    assert processes_of(ws.uid) == []
    assert (await sleeper).exit_code == 137


async def test_a_run_cannot_read_the_services_files_or_environment(
    layer: HostSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRELLIS_TEST_SECRET", SECRET)
    here = os.getcwd()
    registry = f"{layer.isolation.root}/{REGISTRY}"
    seen = await run(
        layer,
        "r1",
        f"env; ls -A {here}; echo rc=$?; ls {registry}; echo rc=$?; "
        "cat /proc/1/environ; echo rc=$?; ls /root; echo rc=$?",
        env={"GIVEN": "by-the-caller"},
    )
    assert SECRET not in seen.stdout + seen.stderr
    names = {
        line.split("=", 1)[0]
        for line in seen.stdout.splitlines()
        if "=" in line and not line.startswith("rc=")
    }
    assert {"PATH", "HOME", "TMPDIR", "LANG", "GIVEN"} <= names
    assert names <= {"PATH", "HOME", "TMPDIR", "LANG", "USER", "PWD", "SHLVL", "GIVEN", "_"}
    assert re.findall(r"rc=(\d+)", seen.stdout) == ["2", "2", "1", "2"], seen
    assert "pyproject.toml" not in seen.stdout  # the service's working folder is hidden


async def test_the_network_is_off_by_default_and_a_list_of_hosts_is_refused(
    layer: HostSandbox, helper: tuple[str, ...], root: str
) -> None:
    probe = (
        'python3 -c "import socket; s = socket.socket(); s.settimeout(3); '
        "s.connect(('1.1.1.1', 53))\""
    )
    off = await run(layer, "r1", probe)
    assert off.exit_code != 0 and "unreachable" in off.stderr, off
    listed = HostSandbox(root, helper=helper)
    ref = SandboxRef(provider="host", id=name_of("r2"), labels={TENANT: "acme", RUN: "r2"})
    with pytest.raises(ConfigurationError, match="cannot limit it to some hosts"):
        await listed.create(ref, SandboxSpec(network=("api.example.com",)))
    with pytest.raises(ConfigurationError, match="the administrator's network is none"):
        await listed.create(ref, SandboxSpec(network="open"))
    opened = HostSandbox(root, helper=helper, network="open")
    made = await opened.create(ref, SandboxSpec(network="open", files={"a.txt": "given"}))
    assert made.ref.id == name_of("r2") and await made.read("a.txt") == b"given"
    assert (await opened.attach(made.ref)).uid == made.uid  # a later attempt finds it


async def test_tenants_have_base_directories_and_uid_ranges_of_their_own(
    layer: HostSandbox,
) -> None:
    a = await layer.workspace("acme", "ada", "r1")
    b = await layer.workspace("globex", "bob", "r2")
    a2 = await layer.workspace("acme", "cy", "r3")
    per = layer.isolation.tenant_uids
    block = lambda uid: (uid - layer.isolation.uid_base) // per  # noqa: E731
    assert block(a.uid) == block(a2.uid) != block(b.uid)
    assert os.path.dirname(a.home) == os.path.dirname(a2.home) != os.path.dirname(b.home)
    seen = await run(layer, "r1", f"ls {os.path.dirname(b.home)}; echo rc=$?")
    assert seen.stdout.strip().endswith("rc=2")  # another tenant's base: not listed
    with pytest.raises(ConfigurationError, match="a tenant"):
        await layer.create(SandboxRef(provider="host", id="x"), SandboxSpec())


async def test_runs_and_tenants_never_share_a_uid_where_mkdir_is_not_exclusive(
    layer: HostSandbox,
) -> None:
    """A run's uid, its workspace and its tenant's uid range are claimed by a file made only if
    it is not there (the shell's own ``set -C``), never by ``mkdir`` alone: two runs started
    at once on a runner whose ``mkdir`` succeeds on a folder another call just made got one uid,
    and each one's start killed the other's ("the processes of uid ... do not end")."""
    layer.isolation.runner = RacingMkdir(layer.isolation.runner)
    one = await layer.workspace("acme", "ada", "r1")
    two, three = await asyncio.gather(
        layer.workspace("acme", "ada", "r2"), layer.workspace("acme", "ada", "r3")
    )
    other = await layer.workspace("globex", "bob", "r4")
    assert len({one.uid, two.uid, three.uid, other.uid}) == 4
    per = layer.isolation.tenant_uids
    assert one.uid // per == two.uid // per == three.uid // per != other.uid // per
    assert (await layer.workspace("acme", "ada", "r1")).uid == one.uid  # found again
    assert (await run(layer, "r2", "echo still here")).stdout == "still here\n"


@pytest.mark.parametrize(
    ("limits", "command", "limit"),
    [
        (Limits(cpu_seconds=1), "while :; do :; done", "cpu"),
        (
            Limits(memory_mib=64),
            'python3 -c "b = bytearray(512 * 1024 * 1024)"',
            "memory",
        ),
        (Limits(processes=8), "for i in $(seq 30); do sleep 2 & done; wait", "processes"),
        (Limits(file_mib=1), "head -c 3000000 /dev/zero > big", "file"),
        (Limits(open_files=16), "python3 -c \"[open('/dev/null') for _ in range(64)]\"", "files"),
    ],
)
async def test_each_limit_stops_a_runaway_command_and_says_which_while_others_work(
    layer: HostSandbox, limits: Limits, command: str, limit: str
) -> None:
    runaway = asyncio.create_task(run(layer, "r1", command, limits=limits))
    other = await run(layer, "r2", "echo still here")
    stopped = await runaway
    assert other.stdout.strip() == "still here"
    assert stopped.exit_code != 0 and stopped.limit == limit, stopped
    assert stopped.duration_ms is not None


async def test_a_command_past_its_time_is_killed_with_everything_it_started(
    layer: HostSandbox,
) -> None:
    with pytest.raises(TimeoutError):
        await run(layer, "r1", "sleep 30 & sleep 31 & sleep 32", timeout=0.5)
    ws = await layer.workspace("acme", "ada", "r1")
    for _ in range(40):
        if not processes_of(ws.uid):
            break
        await asyncio.sleep(0.05)
    assert processes_of(ws.uid) == []
    assert (await run(layer, "r1", "echo next")).stdout.strip() == "next"


async def test_a_background_process_does_not_outlive_its_command(layer: HostSandbox) -> None:
    started = await run(layer, "r1", "(sleep 30 &) ; echo started")
    ws = await layer.workspace("acme", "ada", "r1")
    assert started.stdout.strip() == "started" and processes_of(ws.uid) == []


async def test_a_runs_end_kills_its_processes_deletes_its_workspace_and_frees_its_uid(
    layer: HostSandbox, helper: tuple[str, ...]
) -> None:
    ws = await layer.workspace("acme", "ada", "r1")
    await ws.write("outputs/report.csv", b"a,b\n1,2\n")
    assert await ws.read("outputs/report.csv") == b"a,b\n1,2\n"
    registry = f"{layer.isolation.root}/{REGISTRY}"
    assert as_root(helper, "test", "-d", ws.home).returncode == 0
    await isolated_end("r1", layer=layer)
    assert as_root(helper, "test", "-e", ws.home).returncode == 1
    assert as_root(helper, "test", "-e", f"{registry}/uids/{ws.uid}").returncode == 1
    with pytest.raises(SandboxLost):
        await layer.attach(ws.ref)
    await isolated_end("r1", layer=layer)  # ending it again: nothing left to do
    fresh = await layer.workspace("acme", "ada", "r1")  # a later run: a fresh workspace
    assert (await fresh.exec("ls -A")).stdout.split() == [".results", ".tmp", "outputs"]


async def test_the_outputs_folder_named_from_the_root_is_the_runs_own(
    layer: HostSandbox, helper: tuple[str, ...]
) -> None:
    """A model whose framework names every file from the root (Deep Agents') writes the user's
    file at ``/outputs``, as it reads a kept result at ``/large_tool_results``: in the run's
    namespace that path is its workspace's ``outputs`` — a command's, a file written by its
    path, a file a script writes — and no other run's, nor the container's own. A workspace
    made before it had the folder gets one at its next command."""
    ws = await layer.workspace("acme", "ada", "r1")
    other = await layer.workspace("acme", "bob", "r2")
    ran = await ws.exec(
        "mkdir -p /outputs && echo made > /outputs/a.txt && "
        "python3 -c \"open('/outputs/b.txt', 'w').write('py')\""
    )
    assert ran.exit_code == 0, ran.stderr
    await ws.write("/outputs/c.csv", b"n\n1\n")
    assert (await ws.exec("ls outputs")).stdout.split() == ["a.txt", "b.txt", "c.csv"]
    assert await ws.read("/outputs/b.txt") == b"py"
    assert (await other.exec("ls -A /outputs")).stdout == ""  # its own, empty
    assert as_root(helper, "test", "-e", "/outputs/a.txt").returncode == 1  # nothing on the host
    old = await layer.workspace("acme", "cy", "r3")
    assert as_root(helper, "rm", "-rf", f"{old.home}/outputs").returncode == 0
    made = await old.exec("echo x > /outputs/d.txt && ls -ld outputs | cut -c1-4 && ls outputs")
    assert made.exit_code == 0, made.stderr
    assert made.stdout.split() == ["drwx", "d.txt"]  # the run's own folder, written as it


async def test_the_skills_a_run_was_given_are_found_at_their_path_and_no_other_runs(
    layer: HostSandbox, helper: tuple[str, ...]
) -> None:
    """A file of the run's skills written at ``/skills/<name>/`` is in a folder of its own
    workspace, found at that path by its commands — a script there runs by it and reads the
    file beside it — and by no other run, nor on the host. A run given no skill has no such
    folder: its workspace is as it was. The run's workspace opened again (a later attempt's,
    which writes nothing before its command) finds them all the same."""
    ws = await layer.workspace("acme", "ada", "r1")
    other = await layer.workspace("acme", "bob", "r2")
    script = b"import pathlib\nprint(pathlib.Path(__file__).with_name('n.txt').read_text())\n"
    await ws.write("/skills/report/scripts/n.txt", b"42")
    await ws.write("/skills/report/scripts/total.py", script)
    ran = await ws.exec("python3 /skills/report/scripts/total.py && ls -A")
    assert ran.exit_code == 0, ran.stderr
    assert ran.stdout.split() == ["42", ".results", ".skills", ".tmp", "outputs"]
    assert await ws.read("/skills/report/scripts/n.txt") == b"42"
    again = await layer.workspace("acme", "ada", "r1")
    later = await again.exec("python3 /skills/report/scripts/total.py")
    assert (later.exit_code, later.stdout.strip()) == (0, "42"), later.stderr
    theirs = await other.exec("ls -A; test -e /skills/report || echo none")
    assert theirs.stdout.split() == [".results", ".tmp", "outputs", "none"]
    assert as_root(helper, "test", "-e", "/skills/report").returncode == 1  # nothing on the host


async def test_reads_and_writes_are_the_runs_own_and_say_what_failed(layer: HostSandbox) -> None:
    ws = await layer.workspace("acme", "ada", "r1")
    await ws.write("a/b/c.txt", b"deep")
    assert await ws.read("a/b/c.txt") == b"deep"
    await ws.write("/large_tool_results/k1", b"kept")  # the run's results, at their path
    assert (await ws.exec("cat /large_tool_results/k1")).stdout == "kept"
    with pytest.raises(ToolError, match="no file /nowhere in the sandbox"):
        await ws.read("/nowhere")
    with pytest.raises(ToolError, match="is not a file"):
        await ws.read("a")
    with pytest.raises(ToolError, match="was not written"):
        await ws.write("/etc/planted", b"x")
    await ws.exec("chmod 000 a/b/c.txt")
    with pytest.raises(ToolError, match="Permission denied"):
        await ws.read("a/b/c.txt")
    with pytest.raises(ToolError, match="is not a variable name"):
        await ws.exec("true", env={"BAD NAME": "x"})


async def test_a_file_past_the_largest_read_is_refused(
    layer: HostSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.harness.sandbox import isolation

    monkeypatch.setattr(isolation, "READ_MAX_BYTES", 4)
    ws = await layer.workspace("acme", "ada", "r1")
    await ws.write("big.txt", b"123456789")
    with pytest.raises(ToolError, match="more than the 4 bytes read at once"):
        await ws.read("big.txt")


async def test_the_reaper_removes_what_ended_runs_left_and_nothing_else(
    layer: HostSandbox,
) -> None:
    runs = Runs({"r1": True, "r2": False})
    for run_id in ("r1", "r2", "r3"):  # r3: a run the store does not know is left alone
        await layer.workspace("acme", "ada", run_id)
    await layer.workspace("globex", "bob", "r4")  # another tenant's: not this round's
    reaped = await reap(layer, runs, tenant="acme")  # type: ignore[arg-type]
    assert [r.id for r in reaped] == [name_of("r1")]
    left = sorted(r.id for r in await layer.labelled({}))
    assert left == sorted(name_of(r) for r in ("r2", "r3", "r4"))
    assert [r.id for r in await layer.labelled({TENANT: "globex"})] == [name_of("r4")]


async def test_host_execution_refuses_to_start_when_it_cannot_switch_uid(
    monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    from trellis.harness.sandbox import isolation

    monkeypatch.setattr(isolation.os, "geteuid", lambda: 1000)
    plain = HostSandbox(root)
    why = plain.cannot_isolate()
    assert why is not None and "runs as uid 1000, not root" in why
    with pytest.raises(ConfigurationError, match="commands cannot be isolated on this machine"):
        await isolated_run("acme", "ada", "r1", "id", layer=plain)
    broken = HostSandbox(root, helper=("false",))
    assert "the helper false cannot run a command as root" in (broken.cannot_isolate() or "")
    monkeypatch.setattr(isolation.shutil, "which", lambda name: None)
    assert "unshare, setpriv, prlimit" in (HostSandbox(root).cannot_isolate() or "")
    monkeypatch.setattr(isolation.sys, "platform", "darwin")
    assert "Linux" in (HostSandbox(root).cannot_isolate() or "")


def test_a_layer_is_refused_a_root_or_path_it_cannot_keep(root: str) -> None:
    with pytest.raises(ConfigurationError, match="an absolute path"):
        HostSandbox("relative/root")
    with pytest.raises(ConfigurationError, match="hides the workspaces"):
        HostSandbox(root, hidden=("/var",))
    with pytest.raises(ConfigurationError, match="an absolute path"):
        HostSandbox(root, hidden=("etc",))
    with pytest.raises(ValueError, match="greater than 0"):
        Limits(cpu_seconds=0)


async def test_every_command_is_audited_in_the_log_and_on_its_runs_stream(
    layer: HostSandbox, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=AUDIT):
        await run(layer, "r1", "exit 3")
    [record] = [json.loads(r.getMessage()) for r in caplog.records if r.name == AUDIT]
    assert record["tenant"] == "acme" and record["user"] == "ada" and record["run"] == "r1"
    assert record["command"] == "exit 3" and record["exit_code"] == 3
    assert record["limit"] is None and isinstance(record["duration_ms"], int)
    assert record["uid"] >= layer.isolation.uid_base

    async def work(input: str, agent: Runtime) -> Any:
        said = await isolated_run(agent.tenant, agent.user, agent.run_id, "echo hi", layer=layer)
        await isolated_run(agent.tenant, agent.user, agent.run_id, "true", layer=layer)
        return said.stdout

    async with Harness(config=Settings()) as harness:
        agent = harness.wrap(work, id="host-shell")
        events = [e async for e in agent.stream("go", user="ada")]
        again = await agent.run("go", user="ada")  # reaped once: not again within 10 minutes
        await harness.writes.drain()
    finished = events[-1]
    assert finished.data["result"] == "hi\n"
    audited, _ = [
        e.data
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("name") == "sandbox_command"
    ]
    assert audited["user"] == "ada" and audited["run"] == finished.run_id
    assert audited["command"] == "echo hi" and audited["exit_code"] == 0
    # the run's end removed its workspace (its journal named it)
    assert await layer.labelled({RUN: finished.run_id}) == []
    assert await layer.labelled({RUN: again.run_id}) == []


async def test_the_layers_own_failures_are_errors_that_say_so(
    layer: HostSandbox, helper: tuple[str, ...], root: str
) -> None:
    tiny = HostSandbox(root, helper=helper, tenant_uids=1)
    await tiny.workspace("acme", "ada", "r1")
    with pytest.raises(ToolError, match="no uid is free for this tenant"):
        await tiny.workspace("acme", "ada", "r2")
    one = HostSandbox(f"{root}-one", helper=helper, tenants=1)
    try:
        await one.workspace("acme", "ada", "r1")
        with pytest.raises(ToolError, match="no uid range is left for a tenant"):
            await one.workspace("globex", "bob", "r2")
    finally:
        as_root(helper, "rm", "-rf", f"{root}-one")
    blocked = HostSandbox(f"{root}/file", helper=helper)
    as_root(helper, "mkdir", "-p", root)
    as_root(helper, "touch", f"{root}/file")
    with pytest.raises(ToolError, match="the workspace was not made"):
        await blocked.workspace("acme", "ada", "r1")
    assert as_root(helper, "test", "-f", f"{root}/file").returncode == 0


async def test_kimi_in_a_host_workspace_works_in_its_folder_as_the_runs_uid(
    helper: tuple[str, ...], root: str, tmp_path: Path
) -> None:
    """Kimi names its files by the folder it works in on this machine: in a workspace of the
    layer's that folder is the run's workspace, and where its commands start."""
    from tests.integration.test_acp import fake, recorded
    from trellis.harness.sandbox import sandbox

    layer = HostSandbox(root, helper=helper)
    script = [
        {"builtin": "Write", "args": {"path": "notes.txt", "content": "from kimi"}},
        {"builtin": "Bash", "args": {"command": "pwd; id -u; cat notes.txt"}},
        {"text": "{last}"},
    ]
    target = fake(tmp_path, script, sandbox=sandbox(layer), env={"FAKE_ACP_RAW": "1"})
    async with Harness(config=Settings()) as harness:
        done = await harness.wrap(target, id="kimi-host").run("work", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    work = recorded(tmp_path)["started"][0]["cwd"]
    [ran] = [t for t in recorded(tmp_path)["terminal"] if "exit" in t]
    folder, uid, said = ran["output"].split("\n")[:3]
    assert folder == work and int(uid) >= layer.isolation.uid_base and said == "from kimi"
    assert await layer.labelled({}) == []  # its end removed the workspace


def test_the_host_layer_is_one_given_or_one_with_every_default(
    helper: tuple[str, ...], root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.harness.sandbox import isolation

    given = HostSandbox(root, helper=helper)
    before = isolation.use_host(given)
    try:
        assert isolation.host_layer() is given
        unlabelled = SandboxRef(provider="host", id="trellis-x", labels={TENANT: "acme"})
        assert isolation.layer_of(unlabelled) is given
        assert isolation.use_host(None) is given
        default = isolation.host_layer()
        assert default.isolation.root == isolation.HOST_ROOT and default is not given
    finally:
        isolation.use_host(before)
    # a helper that runs a command as root: isolated through it (env: this process is root)
    through = HostSandbox(root, helper=helper or ("env",))
    assert through.cannot_isolate() is None and through.cannot_isolate() is None
    assert "cannot run a command as root" in (
        HostSandbox(root, helper=("/nonexistent/helper",)).cannot_isolate() or ""
    )
    # a root service needs no helper (its trial is faked here: this process may not be root;
    # the trial runs for real below)
    monkeypatch.setattr(isolation.os, "geteuid", lambda: 0)
    monkeypatch.setattr(HostSandbox, "_trial", lambda self: None)
    assert HostSandbox(root).cannot_isolate() is None


# ------------------------------------------------------------------------------- the trial
def trials(ran: list[list[str]]) -> list[list[str]]:
    from trellis.harness.sandbox.isolation import TRIAL

    return [argv for argv in ran if TRIAL in argv]


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Every command the layer starts with ``subprocess.run`` (its checks), run as ever."""
    import subprocess

    from trellis.harness.sandbox import isolation

    started: list[list[str]] = []
    real = subprocess.run

    def run(argv: Sequence[str], **kw: Any) -> Any:
        started.append(list(argv))
        return real(argv, **kw)

    monkeypatch.setattr(isolation.subprocess, "run", run)
    return started


def test_a_layer_isolates_once_a_trial_command_ran_as_commands_run(
    helper: tuple[str, ...], root: str, ran: list[list[str]]
) -> None:
    """Before a layer says it can isolate here, one command runs as every command does (its
    own namespaces, no network, the paths hidden, read-only filesystems, limits) as a uid no
    run gets (one past the runs' range: a run's start, which kills what its uid runs, never
    ends it), in a workspace made and removed for it. Once: what it found is kept."""
    layer = HostSandbox(root, helper=helper)
    assert layer.cannot_isolate() is None and layer.cannot_isolate() is None
    [trial] = trials(ran)
    isolation = layer.isolation
    past = isolation.uid_base + isolation.tenants * isolation.tenant_uids
    assert trial[trial.index("unshare") :][:7] == [
        *("unshare", "--pid", "--fork", "--mount-proc", "--kill-child", "--net", "--")
    ]
    assert str(past) in trial and str(isolation.uid_base) not in trial
    assert as_root(helper, "ls", "-A", root).stdout.split() == []  # its workspace removed


async def test_a_trial_that_fails_says_why_and_is_kept(
    helper: tuple[str, ...], root: str, ran: list[list[str]]
) -> None:
    """Root without ``SYS_ADMIN`` (a container not given it): the trial's own namespaces are
    refused, said in the tool's own words; the answer is kept (not tried again) and every
    command refused; its workspace is removed all the same."""
    bare = (*helper, "setpriv", "--bounding-set=-sys_admin", "--inh-caps=-sys_admin", "--")
    layer = HostSandbox(root, helper=bare)
    why = layer.cannot_isolate()
    assert why is not None and why.startswith("a trial command could not run isolated: ")
    assert "unshare" in why and "Operation not permitted" in why
    assert layer.cannot_isolate() == why and len(trials(ran)) == 1
    with pytest.raises(ConfigurationError, match="Operation not permitted"):
        await run(layer, "r1", "true")
    assert as_root(helper, "ls", "-A", root).stdout.split() == []


@pytest.mark.parametrize("kept", [False, True], ids=["out of time", "not started"])
def test_a_trial_out_of_time_is_tried_again_and_one_never_started_is_kept(
    helper: tuple[str, ...], root: str, monkeypatch: pytest.MonkeyPatch, kept: bool
) -> None:
    """A trial past :data:`TRIAL_SECONDS` (a machine slow for a moment) says so, its workspace
    removed, and is tried again on the next check; one whose command could not even start
    (``sh`` missing) is kept."""
    import subprocess

    from trellis.harness.sandbox import isolation

    real = subprocess.run

    def failing(argv: Sequence[str], **kw: Any) -> Any:
        if isolation.TRIAL in argv:
            if kept:
                raise FileNotFoundError(2, "No such file or directory", "sh")
            work = argv[argv.index(isolation.TRIAL) + 3]  # made, then stopped before its end
            assert as_root(helper, "mkdir", "-p", f"{work}/.tmp").returncode == 0
            raise subprocess.TimeoutExpired(list(argv), kw["timeout"])
        return real(argv, **kw)

    monkeypatch.setattr(isolation.subprocess, "run", failing)
    layer = HostSandbox(root, helper=helper)
    said = "No such file or directory" if kept else f"within {isolation.TRIAL_SECONDS} s"
    assert said in (layer.cannot_isolate() or "")
    assert as_root(helper, "ls", "-A", root).stdout.split() == []  # no trial's workspace left
    monkeypatch.setattr(isolation.subprocess, "run", real)
    assert (layer.cannot_isolate() is None) is not kept


# ----------------------------------------------------------- the harness's own shell, by default
@pytest.fixture
def installed(
    helper: tuple[str, ...], root: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[HostSandbox]:
    """The shell the harness gives agents by itself, as a deployment gets it: the host's
    isolation layer (``host.install``: here a root of the test's and its helper), the default
    made again from it (``tests/conftest.py`` gives none)."""
    from trellis.harness import host
    from trellis.harness import sandbox as sandbox_module

    monkeypatch.setattr(sandbox_module, "_DEFAULT", {})
    layer = HostSandbox(root, helper=helper)
    before = host.install(layer)
    yield layer
    host.install(before)


def outputs_of(model: Any) -> list[str]:
    from langchain_core.messages import ToolMessage

    return [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]


async def test_reacts_execute_runs_in_the_isolation_layer_by_default(
    installed: HostSandbox,
) -> None:
    """``ReAct``'s ``execute``, given by the harness: the command runs as an unprivileged uid of
    the run's, in its workspace, the service's folder hidden; what it wrote in ``outputs/`` is
    the user's; the run's end removes the workspace."""
    from tests.support.chat_model import ScriptedChatModel
    from trellis import ReAct

    service = os.getcwd()
    command = f"id -u; pwd; ls {service} 2>&1 | head -1; echo 6,7 > outputs/pair.csv"
    model = ScriptedChatModel(turns=[("execute", {"command": command}), "done"])
    async with Harness(config=Settings()) as harness:
        agent = harness.wrap(ReAct("You analyse data.", model), id="analyst")
        assert agent.code is not None and agent.code.provider is installed
        done = await agent.run("pair", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    [result] = outputs_of(model)
    uid, folder, hidden = result.splitlines()[:3]
    assert int(uid) >= installed.isolation.uid_base, result
    assert folder.startswith(f"{installed.isolation.root}/"), result
    assert "Permission denied" in hidden or "No such file" in hidden, result
    assert "for the user: pair.csv" in result
    assert await installed.labelled({}) == []


async def test_a_functions_and_a_deep_agents_shell_run_in_the_isolation_layer_by_default(
    installed: HostSandbox,
) -> None:
    """A function's ``sandbox_exec`` and a Deep Agent's own ``execute`` (turned on by the
    harness) run there too, and a graph built by hand is handed the same shell
    (``harness_tools()``)."""
    from deepagents import create_deep_agent

    from tests.support.chat_model import ScriptedChatModel
    from trellis.harness.sandbox import EXEC

    async def work(input: str, agent: Runtime) -> str:
        ran = await agent.tools.call(EXEC, command="id -u")
        return str(ran["stdout"]).strip()

    model = ScriptedChatModel(turns=[("execute", {"command": "id -u"}), "done"])
    async with Harness(config=Settings()) as harness:
        done = await harness.wrap(work, id="fn").run("go", user="ada")
        deep = harness.wrap(create_deep_agent(model=model, tools=[]), id="deep")
        ran = await deep.run("go", user="ada")
        handed = [t.name for t in await harness.harness_tools()]
    assert done.status is RunStatus.SUCCESS and int(done.answer) >= installed.isolation.uid_base
    assert ran.status is RunStatus.SUCCESS, ran.error
    assert int(outputs_of(model)[0].split()[0]) >= installed.isolation.uid_base
    assert EXEC in handed
    assert await installed.labelled({}) == []


async def test_names_and_paths_a_shell_would_split_are_refused(layer: HostSandbox) -> None:
    with pytest.raises(ConfigurationError, match="not /"):
        HostSandbox("/")
    with pytest.raises(ConfigurationError, match="characters a shell would split"):
        HostSandbox("/var/lib/my workspaces")
    with pytest.raises(ToolError, match="is not a workspace name"):
        await layer.isolation.release("bad name")
    ws = await layer.workspace("acme", "ada", "r1")
    with pytest.raises(ConfigurationError, match="characters a shell would split"):
        ws.alias("/a folder")


# ------------------------------------------------- what a dead process left, and the disk a run keeps
def ws_file(root: str, run_id: str, name: str) -> str:
    """A file of the registry's about the run ``run_id``'s workspace (root's alone)."""
    return f"{root}/{REGISTRY}/ws/{name_of(run_id)}/{name}"


def cat(helper: tuple[str, ...], path: str) -> str:
    return as_root(helper, "cat", path).stdout


def there(helper: tuple[str, ...], path: str) -> bool:
    return as_root(helper, "test", "-e", path).returncode == 0


async def reaped(layer: HostSandbox, runs: Runs, tenant: str | None) -> list[str]:
    """What the reaper removed: the ids of the workspaces."""
    return [r.id for r in await reap(layer, runs, tenant=tenant)]  # type: ignore[arg-type]


async def until(done: Callable[[], Any], seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, "not in time"
        await asyncio.sleep(0.05)


@contextlib.contextmanager
def maker(
    helper: tuple[str, ...], root: str, tenant: str, *runs: str
) -> Iterator[subprocess.Popen[str]]:
    """Another service process (``tests/support/workspace_maker.py``) that made ``runs``'
    workspaces, a command running in the first, and holds its maker until it is killed."""
    proc = subprocess.Popen(
        [
            *(sys.executable, "-m", "tests.support.workspace_maker", root),
            *(" ".join(helper) or "-", tenant, *runs),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        yield proc
    finally:
        proc.kill()
        proc.wait()


def killed(proc: subprocess.Popen[str]) -> None:
    """SIGKILL, as a crash or an evicted pod ends a service: nothing of its own runs."""
    proc.kill()
    proc.wait()


class Rewritten:
    """Root commands with one program answered by a script of the test's (``argv[0]`` →
    ``sh -c script``), or found first on a ``PATH`` of the test's (``bin``)."""

    def __init__(
        self, runner: Runner, *, program: str = "", script: str = "", bin: str = ""
    ) -> None:
        self.runner, self.program, self.script, self.bin = runner, program, script, bin

    async def run(
        self, argv: Sequence[str], *, stdin: bytes | None = None, keep: int | None = OUTPUT_BYTES
    ) -> Ran:
        if self.program and argv[:1] == [self.program]:
            argv = ["sh", "-c", self.script]
        if self.bin:
            argv = ["env", f"PATH={self.bin}:{PATH}", *argv]
        return await self.runner.run(argv, stdin=stdin, keep=keep)


async def test_what_a_killed_process_left_is_reaped_and_nothing_while_it_lives(
    helper: tuple[str, ...], root: str, layer: HostSandbox
) -> None:
    """A service killed (a crash) leaves its runs' workspaces and a command still running in
    one, and no store knows those runs (it kept them in its own memory). While it lives the
    reaper leaves them: its lock is held. Once it is dead they are released — the command
    killed, the folder deleted, the uid freed — but a run the store knows and has not ended is
    left for its next attempt; the dead maker's file goes once no workspace names it."""
    runs = Runs({"r2": False})
    with maker(helper, root, "acme", "r1", "r2") as proc:
        uid, home = (
            int(cat(helper, ws_file(root, "r1", "uid"))),
            cat(helper, ws_file(root, "r1", "home")),
        )
        made = cat(helper, ws_file(root, "r1", "maker"))
        assert MAKER.fullmatch(made) and cat(helper, ws_file(root, "r2", "maker")) == made
        await until(lambda: processes_of(uid))
        assert await reaped(layer, runs, None) == []  # its maker lives
        assert there(helper, home) and processes_of(uid)
        killed(proc)
    assert await reaped(layer, runs, None) == [name_of("r1")]
    assert not there(helper, home) and processes_of(uid) == []
    assert [r.id for r in await layer.labelled({})] == [name_of("r2")]
    assert there(helper, f"{root}/{MAKERS}/{made}")  # r2 names it: kept, its proof
    runs.ended["r2"] = True
    assert await reaped(layer, runs, "acme") == [name_of("r2")]
    assert not there(helper, f"{root}/{MAKERS}/{made}")
    assert (await layer.workspace("acme", "ada", "r3")).uid == uid  # freed: the next run's


async def test_a_workspace_is_left_where_nothing_proves_its_maker_dead(
    helper: tuple[str, ...], root: str, layer: HostSandbox, tmp_path: Path
) -> None:
    """Its maker dead, a workspace no store knows is still left where nothing proves it: no
    maker named (one made before makers were), a name that is not a maker's, its lock not
    tried (no ``flock``), its maker's file gone. Each proven again, it goes."""
    runs = Runs({})
    with maker(helper, root, "acme", "r1", "r2", "r3") as proc:
        made = cat(helper, ws_file(root, "r3", "maker"))
        killed(proc)
    assert as_root(helper, "rm", ws_file(root, "r1", "maker")).returncode == 0
    bad = f"printf %s 0/../../x > {ws_file(root, 'r2', 'maker')}"
    assert as_root(helper, "sh", "-c", bad).returncode == 0
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "flock").write_text("#!/bin/sh\nexit 1\n")
    (fake / "flock").chmod(0o755)
    real = layer.isolation.runner
    layer.isolation.runner = Rewritten(real, bin=str(fake))
    assert await reaped(layer, runs, None) == []  # no lock can be tried
    layer.isolation.runner = real
    assert as_root(helper, "mv", f"{root}/{MAKERS}/{made}", f"{root}/aside").returncode == 0
    assert await reaped(layer, runs, None) == []  # its maker's file gone
    assert as_root(helper, "mv", f"{root}/aside", f"{root}/{MAKERS}/{made}").returncode == 0
    assert await reaped(layer, runs, None) == [name_of("r3")]
    left = sorted(r.id for r in await layer.labelled({}))
    assert left == sorted(name_of(r) for r in ("r1", "r2"))


async def test_a_workspace_found_again_is_its_finders_from_then_on(
    helper: tuple[str, ...], root: str, layer: HostSandbox
) -> None:
    """A later attempt in another process that makes (``create``: found) or attaches the
    workspace a dead process made is its maker from then on: the reaper leaves it. One that is
    not a run's is never reaped, whatever its maker; a maker's name that is not one is
    refused."""
    with maker(helper, root, "acme", "r1", "r2") as proc:
        dead = cat(helper, ws_file(root, "r1", "maker"))
        killed(proc)
    labels = {TENANT: "acme", RUN: "r1"}
    found = await layer.create(SandboxRef(provider="host", id=name_of("r1"), labels=labels))
    labels = {TENANT: "acme", RUN: "r2"}
    await layer.attach(SandboxRef(provider="host", id=name_of("r2"), labels=labels))
    mine = await layer.maker()
    assert mine and await layer.maker() == mine  # one a process
    assert (
        cat(helper, ws_file(root, "r1", "maker"))
        == mine
        == cat(helper, ws_file(root, "r2", "maker"))
    )
    plain = await layer.create(SandboxRef(provider="host", id="plain", labels={TENANT: "acme"}))
    named = f"printf %s {dead} > {root}/{REGISTRY}/ws/plain/maker"
    assert as_root(helper, "sh", "-c", named).returncode == 0
    assert await reaped(layer, Runs({}), None) == []
    assert found.uid != plain.uid and len(await layer.labelled({})) == 3
    with pytest.raises(ConfigurationError, match="is not a maker's name"):
        await layer.isolation.open("acme", "x", {}, maker="../x")


async def test_a_process_holds_one_maker_and_a_forked_one_its_own(
    layer: HostSandbox, root: str
) -> None:
    """The maker's file is held locked (another open of it is kept out); a forked process
    lets go of its parent's (``_forget_makers``, on every fork) and takes its own, as a
    process whose id is not the holder's does."""
    import fcntl

    from trellis.harness.sandbox import isolation

    first = await layer.maker()
    probe = os.open(f"{root}/{MAKERS}/{first}", os.O_RDONLY)
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        isolation._forget_makers()  # as in a forked child: the only holder here
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(probe)
    second = await layer.maker()
    assert second not in ("", first)
    held = isolation._MAKERS[layer.isolation.root]
    isolation._MAKERS[layer.isolation.root] = dataclasses.replace(held, pid=held.pid + 1)
    assert (await layer.maker()) not in ("", second)


async def test_a_service_that_is_not_root_holds_a_maker_under_a_root_whose_folders_it_made(
    helper: tuple[str, ...], root: str
) -> None:
    """The layer makes its root and every folder above it that is not there, each 0711: the
    service, as its own uid, reaches its maker's file under them (a service that is not root
    held none: the folders above the root were root's alone). A folder that was there keeps
    its mode."""
    assert as_root(helper, "mkdir", "-p", "-m", "755", root).returncode == 0
    layer = HostSandbox(f"{root}/made/here", helper=helper)
    assert MAKER.fullmatch(await layer.maker())
    assert [os.stat(p).st_mode & 0o7777 for p in (root, f"{root}/made", f"{root}/made/here")] == [
        0o755,
        0o711,
        0o711,
    ]


@pytest.mark.parametrize("kept", ["nothing", "another file"])
async def test_a_maker_that_cannot_be_held_is_never_named(
    layer: HostSandbox,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kept: str,
) -> None:
    """A lock that keeps no other open of the file out (a file system that ignores it), or a
    file removed as it was locked: no maker (said in the log), so no workspace of the
    process's is ever taken for an orphan. A process forked from it has no file of it to let
    go of (``_forget_makers``): it tries for its own."""
    import fcntl

    from trellis.harness.sandbox import isolation

    real, calls = fcntl.flock, []

    def flock(fd: int, op: int) -> None:
        calls.append(fd)
        if kept == "nothing":
            return  # a lock that holds nothing
        if len(calls) == 2:  # the second open's (the probe's): another file put in its place
            path = os.readlink(f"/proc/self/fd/{fd}")
            os.replace(path, f"{path}.old")
            Path(path).touch()
        real(fd, op)

    monkeypatch.setattr(fcntl, "flock", flock)
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        assert await layer.maker() == ""
    said = "does not keep another open of it out" if kept == "nothing" else "removed as it"
    assert said in caplog.text
    await layer.workspace("acme", "ada", "r1")
    assert not there(layer.helper, ws_file(layer.isolation.root, "r1", "maker"))
    assert isolation._MAKERS[layer.isolation.root].fd is None
    isolation._forget_makers()  # as in a forked child
    assert layer.isolation.root not in isolation._MAKERS


async def test_a_processs_first_reap_takes_what_a_dead_process_left_of_every_tenant(
    helper: tuple[str, ...], root: str, layer: HostSandbox
) -> None:
    """The first time a run uses the host's layer in a process (``isolated_run``), the reaper
    goes over every tenant's workspaces, not only the run's tenant's: what the process before
    it left of another tenant goes too."""
    with maker(helper, root, "globex", "g1") as proc:
        killed(proc)

    async def work(input: str, agent: Runtime) -> Any:
        ran = await isolated_run(agent.tenant, agent.user, agent.run_id, "true", layer=layer)
        return ran.exit_code

    async with Harness(config=Settings()) as harness:
        done = await harness.wrap(work, id="host-shell").run("go", user="ada")
        await harness.writes.drain()
    assert done.status is RunStatus.SUCCESS and done.answer == 0, done.error
    assert await layer.labelled({}) == []


async def test_the_default_shells_first_reap_takes_what_a_dead_process_left_of_every_tenant(
    helper: tuple[str, ...], root: str, installed: HostSandbox
) -> None:
    """The same through the shell the harness gives agents by itself (``sandbox_exec``)."""
    from trellis.harness.sandbox import EXEC

    with maker(helper, root, "globex", "g1") as proc:
        killed(proc)

    async def work(input: str, agent: Runtime) -> Any:
        ran = await agent.tools.call(EXEC, command="true")
        return ran["exit_code"]

    async with Harness(config=Settings()) as harness:
        done = await harness.wrap(work, id="fn").run("go", user="ada")
        await harness.writes.drain()
    assert done.status is RunStatus.SUCCESS and done.answer == 0, done.error
    assert await installed.labelled({}) == []


# ---------------------------------------------------------------------------- the disk budget
@pytest.fixture
def small(helper: tuple[str, ...], root: str) -> HostSandbox:
    """A layer whose runs may keep 1 MiB of disk."""
    return HostSandbox(root, helper=helper, limits=Limits(workspace_mib=1))


FILL: Final = "head -c 2097152 /dev/zero > big"


async def test_a_runs_commands_fail_past_its_disk_budget_until_it_deletes_files(
    small: HostSandbox,
) -> None:
    """Past the run's budget, the model's command that took it there fails, said in its
    output — its own exit code kept when it failed itself — and so does each later one, the
    budget its workspace's (a call's own limits do not raise it); a command is never refused
    before it runs, so one that deletes files goes on. The harness's own commands are never
    failed by it."""
    ws = await small.workspace("acme", "ada", "r1")
    filled = await base.audited(ws, f"{FILL}; echo wrote", timeout=None)
    assert filled.exit_code == 1 and filled.limit == "disk" and filled.stdout == "wrote\n"
    assert "past the 1 MiB the run may keep" in filled.stderr
    own = await base.audited(ws, "exit 3", timeout=None)
    assert own.exit_code == 3 and own.limit == "disk"
    raised = await base.within_budget(ws, await ws.exec("true", limits=Limits(workspace_mib=99)))
    assert raised.limit == "disk" and raised.exit_code == 1
    assert (await ws.exec("true")).exit_code == 0  # the harness's own: as it ran
    freed = await base.audited(ws, "rm big", timeout=None)
    assert freed.exit_code == 0 and freed.limit is None and freed.stderr == ""


@pytest.mark.parametrize(
    "du",
    [
        "echo \"du: cannot access 'x': No such file or directory\" >&2; echo 99999 /w; exit 1",
        "echo many",
        "sleep 5",
    ],
    ids=["failed", "unread", "out of time"],
)
async def test_a_workspace_not_measured_is_never_taken_for_one_past_its_budget(
    small: HostSandbox,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    du: str,
) -> None:
    """``du`` failing (a file gone as it counted), answering what is not a size, or taking
    too long: the command's result is as it ran, and the log says the workspace was not
    measured."""
    from trellis.harness.sandbox import isolation

    monkeypatch.setattr(isolation, "DU_SECONDS", 0.5)
    ws = await small.workspace("acme", "ada", "r1")
    small.isolation.runner = Rewritten(small.isolation.runner, program="du", script=du)
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        ran = await base.audited(ws, FILL, timeout=None)
    assert ran.exit_code == 0 and ran.limit is None, ran
    assert f"the workspace {ws.home} was not measured" in caplog.text


@pytest.fixture
def installed_small(small: HostSandbox, monkeypatch: pytest.MonkeyPatch) -> Iterator[HostSandbox]:
    """:func:`installed`, its runs' budget 1 MiB."""
    from trellis.harness import host
    from trellis.harness import sandbox as sandbox_module

    monkeypatch.setattr(sandbox_module, "_DEFAULT", {})
    before = host.install(small)
    yield small
    host.install(before)


async def test_every_model_is_told_its_run_is_past_its_disk_budget(
    installed_small: HostSandbox,
) -> None:
    """What the model reads of a command that took its run past its budget: ``sandbox_exec``'s
    answer (its ``limit`` and ``hint``), ``ReAct``'s and a Deep Agent's ``execute``."""
    from deepagents import create_deep_agent

    from tests.support.chat_model import ScriptedChatModel
    from trellis import ReAct
    from trellis.harness.sandbox import EXEC

    async def work(input: str, agent: Runtime) -> Any:
        return await agent.tools.call(EXEC, command=FILL)

    react = ScriptedChatModel(turns=[("execute", {"command": FILL}), "done"])
    deep = ScriptedChatModel(turns=[("execute", {"command": FILL}), "done"])
    async with Harness(config=Settings()) as harness:
        done = await harness.wrap(work, id="fn").run("go", user="ada")
        reacted = await harness.wrap(ReAct("You analyse data.", react), id="analyst").run(
            "go", user="ada"
        )
        deeper = await harness.wrap(create_deep_agent(model=deep, tools=[]), id="deep").run(
            "go", user="ada"
        )
    assert done.status is RunStatus.SUCCESS, done.error
    answer = done.answer
    assert answer["exit_code"] == 1 and answer["limit"] == "disk", answer
    assert answer["hint"] == LIMIT_HINTS["disk"]
    assert "past the 1 MiB the run may keep" in answer["stderr"]
    for model, ran in ((react, reacted), (deep, deeper)):
        assert ran.status is RunStatus.SUCCESS, ran.error
        [said] = outputs_of(model)
        assert "past the 1 MiB the run may keep" in said and LIMIT_HINTS["disk"] in said, said


async def test_a_sandboxed_kimi_is_told_its_run_is_past_its_disk_budget(
    small: HostSandbox, tmp_path: Path
) -> None:
    """Kimi Code's ``Bash`` in the run's sandbox (its terminal, served by the harness): the
    command's output tells it the run is past its budget."""
    from tests.support.kimi import PlannedEndpoint, detached, kimi_target, text_of
    from trellis import sandbox

    def turns(body: dict[str, Any]) -> Any:
        tools = [m for m in body["messages"] if m.get("role") == "tool"]
        if not tools:
            return ("Bash", {"command": FILL})
        return f"said: {text_of(tools[-1].get('content'))}"

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path, sandbox=sandbox(small))
        async with Harness(config=Settings(host_execution="allow"), memory=False) as h:
            done = await h.wrap(target, id="kimi-disk").run("fill it", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert "past the 1 MiB the run may keep" in str(done.answer), done.answer
