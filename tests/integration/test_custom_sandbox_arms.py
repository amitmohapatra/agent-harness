"""A sandbox someone else provides (``sandbox(provider=...)``), on every arm: the remote double
(``tests.support.remote_sandbox``) given as the agent's sandbox tools, its model scripted.

Per arm: the model's commands and files go to the provider, never this machine (the test's
working folder stays empty, the CLIs' folders hold no output); each call is decided and
journaled; a file written in ``outputs/`` is kept in the file store; the sandbox is deleted when
the run ends — also when it times out; a run that waits for an answer pauses and snapshots it
(the pausing double) and a resume attaches it. Arm-independent: orphan reaping through
``labelled``; ``TRELLIS_HOST_EXECUTION=deny`` refuses no custom provider; a skill's script lands
in it (``ReAct``, a graph's ``sandbox_exec``)."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
from pathlib import Path
from typing import Any, Final

import pytest
from claude_agent_sdk import ClaudeAgentOptions

from tests.integration.test_acp_background import until
from tests.integration.test_every_call_decided import ACP_AGENT, ADAPTERS, target_of, undecided
from tests.integration.test_one_ask import NATIVE, asking
from tests.integration.test_one_ask import cli as asking_cli
from tests.support.adapters import CLI
from tests.support.arm import Governed, arm, declaring
from tests.support.planned import Call, PlannedModel
from tests.support.remote_sandbox import PausingRemoteSandboxes, RemoteSandboxes
from tests.support.skill_files import RUN, TOTAL, ToldChatModel, skill_folder
from trellis import Harness, ReAct, Settings, ask_user, sandbox
from trellis import skills as sk
from trellis.contracts import ConfigurationError, RunStatus
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.sandbox import DockerSandbox, docker_answers, reap
from trellis.harness.sandbox.base import AGENT, TENANT, SandboxRef, SandboxSpec
from trellis.harness.sandbox.base import RUN as RUN_LABEL

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

#: the model's three calls: a file written, a command that reads it into outputs/, a read
REPORT: Final = "cat notes/a.txt > outputs/report.txt && echo wrote"
PLAN: Final[list[Call]] = [
    ("sandbox_write", {"path": "notes/a.txt", "content": "remote-only-7"}),
    ("sandbox_exec", {"command": REPORT}),
    ("sandbox_read", {"path": "notes/a.txt"}),
]


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """This process's working folder: empty, and so it must stay."""
    here = tmp_path / "host"
    here.mkdir()
    monkeypatch.chdir(here)
    return here


async def built(
    h: Harness, adapter: str, tmp: Path, plan: list[Call], service: Any, *hooks: Any
) -> Any:
    sources = [sandbox(service).tools()]
    target = await target_of(h, adapter, tmp, plan, sources)
    return arm(h.wrap(target, id=f"remote-{adapter}", hooks=list(hooks)), sources)


def held(folder: Path) -> list[Path]:
    return list(folder.iterdir())


def on_host(tmp: Path, name: str) -> list[Path]:
    """Every file ``name`` under the test's folder, the service's disk left out."""
    return [p for p in tmp.rglob(name) if "service" not in p.relative_to(tmp).parts]


#: every arm whose commands the harness's sandbox tools take — not the ``SandboxAgent``, whose
#: shell runs on the client its ``RunConfig`` gives the SDK, its own (the provider's tools
#: beside it: :func:`test_an_openai_sandbox_agents_own_shell_stays_in_the_sdks_client_beside_a_provider`)
BOXED_ARMS: Final = (*ADAPTERS, "middleware")


@pytest.mark.parametrize("adapter", BOXED_ARMS)
async def test_an_arms_sandbox_calls_go_to_the_users_provider_and_end_with_the_run(
    harness: Harness, adapter: str, tmp_path: Path, host: Path
) -> None:
    service = RemoteSandboxes(tmp_path / "service")
    governed = Governed()
    agent = await built(harness, adapter, tmp_path, PLAN, service, governed)
    events = [e async for e in agent.stream("write the report", user="u", thread="t")]
    ended = events[-1].data
    assert ended.get("status", RunStatus.SUCCESS.value) == RunStatus.SUCCESS.value, ended
    # the provider ran them: the command, the write, the read, each a hop of its own
    assert REPORT in service.commands
    assert {"write", "exec", "read"} <= {what for what, _ in service.calls}
    # nothing on this machine: the working folder empty, no copy of the report anywhere
    assert held(host) == []
    assert on_host(tmp_path, "report.txt") == [] and on_host(tmp_path, "a.txt") == []
    # each call decided, and journaled
    assert undecided(events) == []
    assert governed.of(PLAN) == [name for name, _ in PLAN]
    assert [s for s in governed.steps if s.startswith("sandbox_")] == [n for n, _ in PLAN]
    # outputs/ kept for the user, then the sandbox deleted
    [(folder, _, _)] = await harness.files.files("")
    assert await harness.files.read(folder, "report.txt") == b"remote-only-7"
    assert service.alive() == []
    assert service.calls[-1][0] == "delete"


@pytest.mark.parametrize("adapter", BOXED_ARMS)
async def test_an_arms_sandbox_is_deleted_when_its_run_times_out(
    harness: Harness, adapter: str, tmp_path: Path, host: Path
) -> None:
    """The run's time limit passes while its command runs in the provider: the sandbox is
    deleted. The limit leaves room for what comes before the command (Kimi's process starting,
    the sandbox's environment read in it: 1.5 s was not always enough on a loaded machine, the
    command never reached); the command outlasts it."""
    service = RemoteSandboxes(tmp_path / "service")
    plan: list[Call] = [("sandbox_exec", {"command": "sleep 30"})]
    agent = await built(harness, adapter, tmp_path, plan, service)
    done = await agent.run("wait", user="u", thread="t", run_timeout=6)
    assert done.status is not RunStatus.SUCCESS
    assert "sleep 30" in service.commands
    assert service.alive() == [], service.calls
    assert ("delete", service.calls[0][1]) in service.calls


@pytest.mark.parametrize("adapter", BOXED_ARMS)
async def test_an_arms_sandbox_is_deleted_when_its_run_is_cancelled(
    harness: Harness, adapter: str, tmp_path: Path, host: Path
) -> None:
    service = RemoteSandboxes(tmp_path / "service")
    plan: list[Call] = [("sandbox_exec", {"command": "sleep 30"})]
    agent = await built(harness, adapter, tmp_path, plan, service)
    stream = agent.stream("wait", user="u", thread="t")
    first = await anext(stream)
    rest = asyncio.ensure_future(_drained(stream))
    await until(lambda: "sleep 30" in service.commands)
    record = await agent.cancel(first.run_id, reason="enough")
    async with asyncio.timeout(20):
        await rest
    final = await harness.runs.get(first.run_id)
    assert final is not None and final.status is RunStatus.CANCELLED, record
    assert service.alive() == [], service.calls


async def _drained(stream: Any) -> None:
    async for _ in stream:
        pass


@pytest.mark.parametrize("adapter", BOXED_ARMS)
async def test_an_arms_sandbox_is_snapshotted_and_paused_while_its_run_waits_for_an_answer(
    harness: Harness, adapter: str, tmp_path: Path, host: Path
) -> None:
    """A run nobody is known to read pauses durably at a question: its sandbox snapshotted and
    paused; the resume attaches it (unpaused), and the run's next command runs there."""
    service = PausingRemoteSandboxes(tmp_path / "service")
    before: Call = ("sandbox_exec", {"command": "echo one > one.txt"})
    after: Call = ("sandbox_exec", {"command": "cat one.txt"})
    sources = [sandbox(service).tools(), ask_user()]
    if adapter in NATIVE:  # the CLI's own question tool
        steps = [{"tool": n, "args": a} for n, a in (before,)]
        steps += [asking(adapter, "go on?"), {"tool": after[0], "args": after[1]}]
        target = asking_cli(adapter, tmp_path, [*steps, {"text": "Done."}])
    else:
        plan: list[Call] = [before, asking(adapter, "go on?"), after]
        target = await target_of(harness, adapter, tmp_path, plan, sources)
    agent = arm(harness.wrap(target, id=f"pausing-{adapter}"), sources)
    first = await agent.run("go", user="u", thread="t")
    assert first.status is RunStatus.PAUSED, first.error
    whats = [what for what, _ in service.calls]
    assert whats[-2:] == ["snapshot", "pause"], whats
    assert first.interrupt is not None
    done = await agent.resume(
        first.interrupt.interrupt_id, "answer", answer="amber-7", reviewer="u"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    resumed = [what for what, _ in service.calls][len(whats) :]
    assert resumed[0] == "attach" and "cat one.txt" in service.commands
    assert service.alive() == []


# --------------------------------------------------------------------------- the same for all
async def test_an_orphaned_remote_sandbox_is_reaped_through_labelled(
    harness: Harness, tmp_path: Path
) -> None:
    """A sandbox whose run ended without deleting it (its process died) is found by its labels
    and deleted; one whose run the store does not know is left."""
    service = RemoteSandboxes(tmp_path / "service")
    plan: list[Call] = [("sandbox_exec", {"command": "echo hi"})]
    agent = await built(harness, "react", tmp_path, plan, service)
    done = await agent.run("hi", user="u")
    assert done.status is RunStatus.SUCCESS
    labels = {RUN_LABEL: done.run_id, TENANT: "default", AGENT: "remote-react"}
    orphan = SandboxRef(provider=service.name, id="orphan-1", labels=labels)
    unknown = SandboxRef(
        provider=service.name, id="unknown-1", labels={**labels, RUN_LABEL: "no-such-run"}
    )
    await service.create(orphan, SandboxSpec())
    await service.create(unknown, SandboxSpec())
    reaped = await reap(service, harness.runs, tenant="default")
    assert [r.id for r in reaped] == ["orphan-1"]
    assert service.alive() == ["unknown-1"]


async def test_host_execution_deny_refuses_no_custom_provider(tmp_path: Path, host: Path) -> None:
    """``TRELLIS_HOST_EXECUTION=deny`` refuses commands on this machine, not a provider's."""
    service = RemoteSandboxes(tmp_path / "service")
    plan: list[Call] = [("sandbox_exec", {"command": "echo hi"})]
    async with Harness(config=Settings(host_execution="deny")) as h:
        agent = await built(h, "react", tmp_path, plan, service)
        done = await agent.run("hi", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "echo hi" in service.commands


def test_the_retired_require_sandbox_variable_refuses_the_start() -> None:
    """A deployment that still sets ``TRELLIS_REQUIRE_SANDBOX`` asked for a safeguard: it is
    refused at the start, naming ``TRELLIS_HOST_EXECUTION=deny``, never run with ``allow``; an
    empty value is unset."""
    with pytest.raises(ConfigurationError, match="TRELLIS_HOST_EXECUTION=deny"):
        Settings.from_env({"TRELLIS_REQUIRE_SANDBOX": "1"})
    assert Settings.from_env({"TRELLIS_REQUIRE_SANDBOX": " ", "K_SERVICE": "s"}) == Settings()


async def test_a_skills_script_lands_in_the_users_provider(tmp_path: Path, host: Path) -> None:
    """``ReAct(backend=sandbox(remote))``: the skill the model loaded is written into the remote
    sandbox at ``/skills/<name>``, and its script runs there by that path."""
    service = RemoteSandboxes(tmp_path / "service")
    model = ToldChatModel(
        turns=[("load_skill", {"name": "report"}), ("execute", {"command": RUN}), "done"]
    )
    src = sk.directory(skill_folder(tmp_path))
    async with Harness(memory=False) as h:
        agent = h.wrap(ReAct("Work.", model, skills=src, backend=sandbox(service)), id="react")
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert any("/skills/report/scripts/total.py" in c for c in service.commands)
    said = [str(m.content) for m in model.seen[-1] if m.type == "tool"]
    assert TOTAL in said[-1], said
    run_box = next(i for what, i in service.calls if what == "exec" and i.startswith("trellis-run"))
    assert ("write", run_box) in service.calls  # the skill's files, written there


# --------------------------------------------------------------------------- a framework's own
def own_cli(adapter: str, tmp: Path, steps: list[dict[str, Any]], **fields: Any) -> Any:
    """Claude Code's or Kimi Code's scripted stand-in playing ``steps``, working in ``tmp/work``."""
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    if adapter == "claude":
        env = {
            "FAKE_CLAUDE_SCRIPT": json.dumps(steps),
            "FAKE_CLAUDE_RECORD": str(tmp / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp),
            "FAKE_CLAUDE_BUILTINS": str(tmp / "builtins.jsonl"),
        }
        return ClaudeAgentOptions(cli_path=CLI, cwd=str(work), env=env)
    env = {"FAKE_ACP_SCRIPT": json.dumps(steps), "FAKE_ACP_RECORD": str(tmp / "record.json"),
           "KIMI_CODE_HOME": str(tmp / "home")}  # fmt: skip
    return ACPAgent(
        command=(sys.executable, ACP_AGENT), env=env, cwd=str(work), profile=KIMI, **fields
    )


async def test_claudes_own_bash_stays_on_this_machine_beside_a_users_provider(
    harness: Harness, tmp_path: Path, host: Path
) -> None:
    """Claude Code's ``Bash`` is its CLI's, run where the CLI runs: a provider given as the
    agent's tools gets ``sandbox_exec``'s commands, never ``Bash``'s (no plug-in point:
    ``adapters/claude.py`` takes no ``sandbox=``; only Claude's own ``SandboxSettings``)."""
    service = RemoteSandboxes(tmp_path / "service")
    steps = [
        {"builtin": "Bash", "args": {"command": "echo own > own.txt"}, "run": True},
        {"tool": "sandbox_exec", "args": {"command": "echo boxed > boxed.txt"}},
        {"text": "Done."},
    ]
    sources = [sandbox(service).tools()]
    agent = arm(harness.wrap(own_cli("claude", tmp_path, steps), id="claude-own"), sources)
    done = await agent.run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert (tmp_path / "work" / "own.txt").read_text().strip() == "own"  # on this machine
    assert "echo boxed > boxed.txt" in service.commands
    assert not any("own.txt" in c for c in service.commands)


@pytest.mark.live  # a real Docker daemon: never make test's (it may pull an image)
@pytest.mark.skipif(not docker_answers(), reason="no Docker daemon answers")
async def test_kimis_own_bash_and_write_go_to_a_sandbox_given_as_its_sandbox(
    harness: Harness, tmp_path: Path, host: Path
) -> None:
    """``kimi(sandbox=sandbox(provider))``: Kimi Code's ``Bash`` (the client's terminal) and
    ``Write`` (the client's file write) go to the provider. A provider on another filesystem is
    needed to see it — the remote double shares this one — so Docker stands in for it; the
    path the harness takes is a non-isolation-layer sandbox's (``acp.py`` ``LINKED_WORK``), as a
    custom provider's."""
    provider = DockerSandbox()
    steps = [
        {"builtin": "Bash", "args": {"command": "echo boxed > boxed.txt && hostname"}},
        {"builtin": "Write", "args": {"path": "notes.txt", "content": "hi"}},
        {"text": "Done. {last}"},
    ]
    target = own_cli("kimi", tmp_path, steps, sandbox=sandbox(provider))
    done = await harness.wrap(target, id="kimi-boxed").run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    ran_on = str(done.answer).removeprefix("Done. ").strip()  # the command's hostname
    assert ran_on and ran_on != socket.gethostname(), done.answer
    work = tmp_path / "work"
    assert not (work / "boxed.txt").exists() and not (work / "notes.txt").exists()
    assert await provider.labelled({TENANT: "default", AGENT: "kimi-boxed"}) == []  # deleted


async def test_an_openai_sandbox_agents_own_shell_stays_in_the_sdks_client_beside_a_provider(
    harness: Harness, tmp_path: Path, host: Path
) -> None:
    """A ``SandboxAgent``'s ``exec_command`` runs in the SDK's own sandbox client (here its
    Unix-local one: this machine); its plug-in point is ``SandboxRunConfig(client=...)``, an
    ``agents.sandbox`` ``BaseSandboxClient`` — no adapter from a ``SandboxProvider`` to it
    exists. The provider given as tools gets ``sandbox_exec``'s commands only."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Capabilities
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    service = RemoteSandboxes(tmp_path / "service")
    plan: list[Call] = [
        ("sandbox_exec", {"command": "echo boxed"}),
        ("exec_command", {"cmd": "hostname"}),
    ]
    target = SandboxAgent(
        name="box", instructions="Work.", model=PlannedModel(plan),
        capabilities=Capabilities.default(),
    )  # fmt: skip
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    governed = declaring(harness, exec_command="read")
    sources = [sandbox(service).tools()]
    wrapped = governed.wrap(target, id="oai-box", framework_options={"run_config": config})
    done = await arm(wrapped, sources).run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "echo boxed" in service.commands
    assert not any("hostname" in c for c in service.commands)
    assert socket.gethostname() in str(done.answer), done.answer  # ran on this machine
