"""Each adapter's sandbox against the real Docker daemon, with a scripted model (no model spend):
what the agent writes in ``outputs/`` of the folder it works in is given to its user, whichever
of its tools wrote it. Skipped without the daemon or the adapter's program."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from tests.live.conftest import needs_docker
from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.kimi import KIMI_BIN, PlannedEndpoint, detached, kimi_target
from trellis import Harness, ReAct, Settings
from trellis.contracts import RunEventType, RunStatus
from trellis.harness.sandbox import DELIVERS, DockerSandbox, sandbox
from trellis.harness.sandbox.docker import DEFAULT_IMAGE

pytestmark = [pytest.mark.live, needs_docker]


@pytest.mark.skipif(KIMI_BIN is None, reason="the kimi program is not installed")
async def test_kimis_outputs_in_a_docker_sandbox_are_given_to_its_user(tmp_path: Path) -> None:
    """Kimi names its files by the folder it works in on this machine; in a plain Docker
    sandbox (whose commands start in its own working directory) that folder is the sandbox's
    working directory too: a file Kimi's own ``Write`` puts in ``outputs/`` and one its
    ``Bash`` does are both the user's, and each sees the other's."""
    plan = [
        ("Write", {"path": "outputs/written.csv", "content": "a,b\n1,2\n"}),
        ("Bash", {"command": "mkdir -p outputs && echo 42 > outputs/ran.csv"}),
        ("Bash", {"command": "cat outputs/written.csv"}),
    ]
    store = (tmp_path / "files").as_uri()
    async with PlannedEndpoint(plan).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path, sandbox=sandbox(DockerSandbox()))
        async with Harness(config=Settings(host_execution="allow", files_url=store)) as h:
            done = await h.wrap(target, id="kimi-docker").run("make the report", user="u1")
            kept = sorted(name for _, name, _ in await h.files.files(""))
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert kept == ["ran.csv", "written.csv"]
    assert "1,2" in str(endpoint.requests[-1]["messages"][-1]["content"])  # Bash read Write's


@pytest.mark.skipif(KIMI_BIN is None, reason="the kimi program is not installed")
async def test_kimis_outputs_before_and_after_a_pause_in_a_docker_sandbox_are_given(
    tmp_path: Path,
) -> None:
    """A run paused for a person keeps its sandbox as a snapshot, made again at the resume: the
    folder Kimi works in is the sandbox's working directory there too, and what it wrote before
    the pause and after are both the user's once the run succeeds."""
    plan = [
        ("Write", {"path": "outputs/before.csv", "content": "x\n"}),
        ("Write", {"path": "/srv/elsewhere.md", "content": "asked"}),  # a person's to allow
        ("Bash", {"command": "echo y > outputs/after.csv"}),
    ]
    store = (tmp_path / "files").as_uri()
    async with PlannedEndpoint(plan).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path, sandbox=sandbox(DockerSandbox()))
        async with Harness(config=Settings(host_execution="allow", files_url=store)) as h:
            agent = h.wrap(target, id="kimi-docker-paused")
            paused = await agent.run("make the report", user="u1")
            assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
            assert await h.files.files("") == []  # still in its sandbox
            done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
            kept = sorted(name for _, name, _ in await h.files.files(""))
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert kept == ["after.csv", "before.csv"]


async def test_an_openai_sandbox_agents_docker_sandbox_gives_its_outputs_and_keeps_it_in(
    tmp_path: Path,
) -> None:
    """An OpenAI ``SandboxAgent`` in a Docker sandbox the SDK makes (its ``DockerSandboxClient``,
    no network): what its shell writes in ``outputs/`` is given to the user; nothing it writes
    reaches this machine, and it reaches no network."""
    docker = pytest.importorskip("docker")
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    from tests.support.openai_model import ScriptedModel

    escape = Path(f"/tmp/trellis-escape-{uuid.uuid4().hex}")  # on this machine
    fetch = "import urllib.request as u; u.urlopen('http://example.com', timeout=5)"
    script = (
        "mkdir -p outputs && echo 42 > outputs/report.csv && echo x > beside.txt; "
        f'echo out > {escape}; python3 -c "{fetch}" 2>&1 | tail -1'
    )
    model = ScriptedModel([("exec_command", {"cmd": script}), "done"])
    target = SandboxAgent(name="box", instructions="Work.", model=model, capabilities=[Shell()])
    options = DockerSandboxClientOptions(image=DEFAULT_IMAGE, network_mode="none")
    client = DockerSandboxClient(docker.from_env())
    config = RunConfig(sandbox=SandboxRunConfig(client=client, options=options))
    store = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=store)) as h:
        agent = h.wrap(target, id="openai-docker", framework_options={"run_config": config})
        done = await agent.run("make the report", user="u1")
        kept = sorted(name for _, name, _ in await h.files.files(""))
    assert done.status is RunStatus.SUCCESS, done.error
    assert kept == ["report.csv"]
    assert not escape.exists()  # noqa: ASYNC240
    said = str(model.outputs()[-1])
    assert "URLError" in said or "Errno" in said, said  # no network


def _work(escape: Path) -> str:
    """A command of the run's code: a file for the user in ``outputs/`` and one beside it, one
    written to ``escape`` (a path of this machine), and a request to the network (its error's
    last line said)."""
    fetch = "import urllib.request as u; u.urlopen('http://example.com', timeout=5)"
    return (
        "mkdir -p outputs && echo 42 > outputs/report.csv && echo x > beside.txt; "
        f'echo out > {escape}; python3 -c "{fetch}" 2>&1 | tail -1'
    )


def _offline(said: str) -> bool:
    return "URLError" in said or "Errno" in said


@pytest.mark.parametrize("way", ["react", "deep_agents"])
async def test_react_and_a_deep_agents_graph_in_a_docker_sandbox_give_outputs_and_keep_it_in(
    way: str, tmp_path: Path
) -> None:
    """``ReAct(backend=sandbox())``, and a Deep Agents graph of your own given
    ``sandbox().deep_agent()``: Deep Agents' ``execute`` runs in the run's Docker container. What
    the code writes in ``outputs/`` is given to the user; nothing it writes reaches this machine,
    and it reaches no network."""
    from deepagents import create_deep_agent

    escape = Path(f"/tmp/trellis-escape-{uuid.uuid4().hex}")  # on this machine
    model = ScriptedChatModel(turns=[("execute", {"command": _work(escape)}), "done"])
    box = sandbox(DockerSandbox())
    store = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=store)) as h:
        target: Any = (
            ReAct("Work.", model, backend=box)
            if way == "react"
            else create_deep_agent(model=model, tools=await h.harness_tools(), **box.deep_agent())
        )
        done = await h.wrap(target, id=f"{way}-docker").run("make the report", user="u1")
        kept = sorted(name for _, name, _ in await h.files.files(""))
    assert done.status is RunStatus.SUCCESS, done.error
    assert kept == ["report.csv"]
    assert not escape.exists()  # noqa: ASYNC240
    said = str(model.seen[-1][-1].content)
    assert _offline(said) and "beside.txt" in said, said
    # ReAct's ``execute`` says what is given to the user (``SandboxCard``); a graph of your
    # own keeps Deep Agents' words, and its user is given the file all the same
    assert (DELIVERS in model.described[0]["execute"]) is (way == "react")


@pytest.mark.parametrize("named", [True, False], ids=["named", "not-named"])
@pytest.mark.parametrize("framework", list(BUILDERS))
async def test_every_adapters_calls_to_a_docker_sandbox_give_outputs_and_keep_it_in(
    framework: str, named: bool, tmp_path: Path
) -> None:
    """Each adapter's model calling the run's sandbox tools (``sandbox().tools()``), the
    sandbox a Docker container: the command runs there, what it writes in ``outputs/`` is given
    to the user, nothing it writes reaches this machine, it reaches no network, and the tool
    says what is given to the user. The file it writes beside ``outputs/`` is given too when the
    answer names it (the scripted answer is the last result, whose note names it), and only
    then: with another command run last, the answer does not name it."""
    escape = Path(f"/tmp/trellis-escape-{uuid.uuid4().hex}")  # on this machine
    plan: list[Any] = [("sandbox_exec", {"command": _work(escape)})]
    if not named:
        plan.append(("sandbox_exec", {"command": "echo over"}))
    tools = sandbox(DockerSandbox()).tools()
    store = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(host_execution="allow", files_url=store)) as h:
        target, given = await BUILDERS[framework](h, [tools], tmp_path, plan)
        agent = arm(h.wrap(target, id=f"{framework}-docker"), given)
        events = [e async for e in agent.stream("make the report", user="u1")]
        kept = sorted(name for _, name, _ in await h.files.files(""))
        described = {t.spec.name: t.spec.description for t in await tools.resolve()}
    await detached()
    assert events[-1].type is RunEventType.RUN_FINISHED, events[-1]
    assert ("beside.txt" in str(events[-1].data["result"])) is named, events[-1]
    assert kept == (["beside.txt", "report.csv"] if named else ["report.csv"])
    assert not escape.exists()  # noqa: ASYNC240
    results = [e.data["output"] for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert len(results) == len(plan), results
    ran = results[0]
    assert ran["exit_code"] == 0 and _offline(ran["stdout"]), ran
    assert DELIVERS in described["sandbox_exec"]
