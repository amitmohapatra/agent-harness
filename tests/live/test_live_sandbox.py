"""Sandboxes against the real Docker daemon: a run's tools work in a container made for the run
(its files written, its CPU and memory limited, no network unless opened) and deleted at its
end; a command out of time is killed with what it started; a run paused for a person keeps its
container snapshotted and paused, and its resume works in the same one; a worker that dies
leaves the container to the next attempt; the reaper deletes what an ended run left; fifty runs
leave no container and no volume behind, and the process's memory steady."""

from __future__ import annotations

import json
import resource
from collections.abc import AsyncIterator
from typing import Any, Final

import httpx
import pytest

from tests.integration.test_progress import Crash, crash_once
from tests.live.conftest import DOCKER_UDS, DOCKER_URL, needs_docker
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings
from trellis.contracts import RunStatus
from trellis.harness.journal import Journal
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox import DockerSandbox, SandboxRef, SandboxSpec, reap, sandbox
from trellis.harness.sandbox.base import RUN, TENANT
from trellis.harness.sandbox.docker import API_VERSION

pytestmark = [pytest.mark.live, needs_docker]

#: The sandboxes, of the provider's default image.
PROVIDER: Final = DockerSandbox()
UNKNOWN: Final = "it may or may not have taken effect: check before calling it again"
#: Lists the processes of the sandbox (its image has no ps): their command lines.
PROCESSES: Final = (
    "for p in /proc/[0-9]*; do tr '\\0' ' ' < $p/cmdline 2>/dev/null; echo; done | grep -v '^$'"
)


async def engine(method: str, path: str, **kwargs: Any) -> httpx.Response:
    """A call of the daemon's Engine API, to look at what the provider did."""
    transport = httpx.AsyncHTTPTransport(uds=DOCKER_UDS)
    async with httpx.AsyncClient(transport=transport, base_url=DOCKER_URL) as client:
        return await client.request(method, f"/{API_VERSION}{path}", **kwargs)


async def state(name: str) -> str | None:
    """The container's state, ``None`` once it is gone."""
    found = await engine("GET", f"/containers/{name}/json")
    return None if found.status_code == 404 else found.json()["State"]["Status"]


async def images(run_id: str) -> list[str]:
    filters = json.dumps({"label": [f"{RUN}={run_id}"]})
    return [
        i["Id"] for i in (await engine("GET", "/images/json", params={"filters": filters})).json()
    ]


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    async with Harness(config=Settings()) as h:
        yield h


async def test_a_run_works_in_its_own_limited_offline_container_deleted_at_its_end(
    harness: Harness,
) -> None:
    seen: dict[str, Any] = {}

    async def analyse(input: str, agent: Runtime) -> Any:
        script = "import csv; print(sum(int(r['n']) for r in csv.DictReader(open('data.csv'))))"
        await agent.tools.call("sandbox_write", path="sum.py", content=script)
        total = await agent.tools.call("sandbox_exec", command="python sum.py > out.txt")
        seen["config"] = (await engine("GET", f"/containers/trellis-{agent.run_id}/json")).json()
        seen["network"] = await agent.tools.call("sandbox_exec", command="ls /sys/class/net")
        seen["online"] = await agent.tools.call(
            "sandbox_exec",
            command="python -c 'import socket; socket.create_connection((\"1.1.1.1\", 53), 3)'",
        )
        return [total["exit_code"], await agent.tools.call("sandbox_read", path="out.txt")]

    spec = SandboxSpec(files={"data.csv": "n\n1\n2\n39\n"}, cpu=0.5, memory=128)
    agent = arm(harness.wrap(analyse, id="analyst"), [sandbox(PROVIDER, spec=spec).tools()])
    result = await agent.run("add them up", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == [0, "42\n"]
    config = seen["config"]
    assert config["State"]["Status"] == "running"
    assert config["Config"]["Labels"][RUN] == result.run_id
    limits = {k: config["HostConfig"][k] for k in ("Memory", "NanoCpus", "NetworkMode", "CapDrop")}
    assert limits == {
        "Memory": 128 * 1024 * 1024,
        "NanoCpus": 500_000_000,
        "NetworkMode": "none",
        "CapDrop": ["ALL"],
    }
    assert seen["network"]["stdout"].split() == ["lo"]  # no network but the loopback
    assert seen["online"]["exit_code"] != 0 and "Network is unreachable" in seen["online"]["stderr"]
    assert await state(f"trellis-{result.run_id}") is None  # deleted with the run


async def test_an_open_network_has_an_interface_and_a_command_out_of_time_is_killed(
    harness: Harness,
) -> None:
    async def work(input: str, agent: Runtime) -> Any:
        net = await agent.tools.call("sandbox_exec", command="ls /sys/class/net")
        late = await agent.tools.call("sandbox_exec", command="sleep 300 & sleep 301; echo never")
        left = await agent.tools.call("sandbox_exec", command=PROCESSES)
        return [net["stdout"].split(), late, left["stdout"]]

    source = sandbox(PROVIDER, spec=SandboxSpec(network="open"), call_timeout=10)
    agent = arm(harness.wrap(work, id="opener"), [source.tools()])
    result = await agent.run("go", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    interfaces, late, left = result.answer
    assert "eth0" in interfaces
    assert late == f"sandbox_exec timed out after 10s; {UNKNOWN}"
    assert "sleep 30" not in left  # killed, with the command it started in the background


async def test_a_paused_run_keeps_its_container_snapshotted_and_paused_and_resumes_in_it(
    harness: Harness,
) -> None:
    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_exec", command="echo draft > report.md")
        await agent.ask("Publish the draft?")
        return await agent.tools.call("sandbox_exec", command="cat report.md")

    agent = arm(harness.wrap(work, id="publisher"), [sandbox(PROVIDER).tools()])
    waiting = await agent.run("write it", user="u")
    assert waiting.interrupt is not None
    name = f"trellis-{waiting.run_id}"
    assert await state(name) == "paused"
    [snapshot] = await images(waiting.run_id)
    record = await harness.runs.get(waiting.run_id, tenant="default")
    assert record is not None and record.checkpoint is not None
    journal = await Journal.read(record.checkpoint, harness.runs.artifacts, tenant="default")
    assert journal.sandbox is not None and journal.sandbox["snapshot"] == snapshot
    done = await agent.resume(waiting.interrupt.interrupt_id, "approve", reviewer="u")
    assert done.answer == {"exit_code": 0, "stdout": "draft\n", "stderr": ""}
    assert await state(name) is None and await images(waiting.run_id) == []


async def test_a_worker_that_dies_leaves_the_container_to_the_next_attempt(
    harness: Harness,
) -> None:
    crashes = [Crash()]

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_exec", command="echo 1 >> attempts")
        if crashes:
            raise crashes.pop()
        return (await agent.tools.call("sandbox_exec", command="cat attempts"))["stdout"]

    store = harness.runs
    assert isinstance(store, LocalRuns)
    agent = arm(harness.wrap(work, id="survivor"), [sandbox(PROVIDER).tools()])
    handle = await agent.start("go", user="u")
    await crash_once(store, agent, handle)
    name = f"trellis-{handle.id}"
    made = (await engine("GET", f"/containers/{name}/json")).json()["Id"]
    assert await harness.worker([agent]).run_once()
    done = await handle.result(wait=60)
    assert done.answer == "1\n"  # the command ran once, in the one container
    assert await state(name) is None and made


async def test_the_reaper_deletes_the_container_an_ended_run_left(harness: Harness) -> None:
    async def work(input: str, agent: Runtime) -> str:
        return "done"

    ended = await harness.wrap(work, id="ended").run("x", user="u")
    ref = SandboxRef(
        provider="docker",
        id=f"trellis-{ended.run_id}",
        labels={RUN: ended.run_id, TENANT: "default"},
    )
    await PROVIDER.create(ref, SandboxSpec())  # its process died before deleting it
    assert await state(ref.id) == "running"
    deleted = await reap(PROVIDER, harness.runs, tenant="default")
    assert ref in deleted and await state(ref.id) is None


async def test_the_environment_card_is_read_from_the_image_and_its_sandbox_deleted() -> None:
    card = await sandbox(PROVIDER).card()
    assert card.startswith("Its environment: Python 3.")
    assert card.endswith("It has no network: nothing else can be installed.")
    filters = json.dumps({"label": ["trellis.probe=1"]})
    assert (
        await engine("GET", "/containers/json", params={"all": "true", "filters": filters})
    ).json() == []


async def test_a_file_the_code_writes_in_outputs_is_kept_for_the_user(tmp_path: Any) -> None:
    async with Harness(config=Settings(files_url=tmp_path.as_uri())) as h:

        async def work(input: str, agent: Runtime) -> Any:
            script = (
                "import csv, os; os.makedirs('outputs', exist_ok=True); "
                "csv.writer(open('outputs/totals.csv', 'w')).writerows([['n'], [42]])"
            )
            return await agent.tools.call("sandbox_exec", command=f'python -c "{script}"')

        agent = arm(h.wrap(work, id="outputs"), [sandbox(PROVIDER).tools()])
        result = await agent.run("x", user="u")
    assert result.answer["exit_code"] == 0, result.answer
    [kept] = list(tmp_path.rglob("totals.csv"))
    assert kept.read_bytes() == b"n\r\n42\r\n" and kept.parent.name == result.run_id


async def test_a_file_written_at_the_root_outputs_is_the_users_unless_the_image_has_its_own(
    tmp_path: Any,
) -> None:
    """A model whose framework names every file from the root (Deep Agents') writes the user's
    file at ``/outputs``, as it reads a kept result at ``/large_tool_results``: in the container
    that is a link to the working directory's ``outputs/`` — a command's file, a script's, one
    written by its path, read back by it — kept for the user. An image with its own
    ``/outputs`` keeps it: what is written there is not the user's, and the command is told."""
    async with Harness(config=Settings(files_url=tmp_path.as_uri())) as h:

        async def work(input: str, agent: Runtime) -> Any:
            made = await agent.tools.call(
                "sandbox_exec",
                command="mkdir -p /outputs && echo n > /outputs/a.csv && "
                "python -c \"open('/outputs/b.txt', 'w').write('py')\" && readlink /outputs",
            )
            await agent.tools.call("sandbox_write", path="/outputs/c.txt", content="c")
            read = await agent.tools.call("sandbox_read", path="/outputs/b.txt")
            return [made, read]

        agent = arm(h.wrap(work, id="root-outputs"), [sandbox(PROVIDER).tools()])
        result = await agent.run("x", user="u")
        assert result.status is RunStatus.SUCCESS, result.error
        made, read = result.answer
        assert made["exit_code"] == 0 and made["stdout"] == "/workspace/outputs\n", made
        assert made["outputs"].startswith("In /workspace/outputs/ for the user: "), made
        assert read == "py"
        kept = sorted(p.name for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".json")
        assert kept == ["a.csv", "b.txt", "c.txt"], kept

        image = "trellis-test-own-outputs:1"
        build = await engine(  # the default image with a folder of its own at /outputs
            "POST",
            "/containers/create",
            json={"Image": DockerSandbox().image, "Cmd": ["mkdir", "/outputs"]},
        )
        made_id = build.json()["Id"]
        await engine("POST", f"/containers/{made_id}/start")
        await engine("POST", f"/containers/{made_id}/wait")
        repo, tag = image.split(":")
        await engine("POST", "/commit", params={"container": made_id, "repo": repo, "tag": tag})
        await engine("DELETE", f"/containers/{made_id}", params={"force": "true"})
        try:

            async def own(input: str, agent: Runtime) -> Any:
                ran = await agent.tools.call(
                    "sandbox_exec",
                    command="echo n > /outputs/d.csv; test -d /outputs && ! test -L /outputs",
                )
                wrote = await agent.tools.call("sandbox_write", path="/outputs/e.txt", content="e")
                return [ran, wrote]

            spec = SandboxSpec(image=image)
            boxed = arm(h.wrap(own, id="own-outputs"), [sandbox(PROVIDER, spec=spec).tools()])
            ran, wrote = (await boxed.run("x", user="u")).answer
            assert ran["exit_code"] == 0, ran  # the image's folder, as it was
            assert ran["outputs"].startswith("No file is in /workspace/outputs/ yet"), ran
            # a path a file tool is given is the kept folder's all the same, and said so
            assert wrote.endswith("In /workspace/outputs/ for the user: e.txt (1 bytes)."), wrote
        finally:
            await engine("DELETE", f"/images/{image}", params={"force": "true"})


async def test_a_command_killed_past_its_memory_or_missing_a_module_says_why(
    harness: Harness,
) -> None:
    async def work(input: str, agent: Runtime) -> Any:
        hog = "python -c 'a = bytearray(512 * 1024 * 1024); print(len(a))'"
        return [
            await agent.tools.call("sandbox_exec", command=hog),
            await agent.tools.call("sandbox_exec", command="python -c 'import polars'"),
        ]

    spec = SandboxSpec(memory=64)
    agent = arm(harness.wrap(work, id="why"), [sandbox(PROVIDER, spec=spec).tools()])
    killed, missing = (await agent.run("x", user="u")).answer
    assert killed["exit_code"] == 137 and "memory limit (64 MiB)" in killed["hint"]
    assert missing["exit_code"] == 1 and missing["hint"].startswith(
        "The module polars is not installed in the sandbox, and the sandbox has no network"
    )


async def volumes() -> set[str]:
    return {v["Name"] for v in (await engine("GET", "/volumes")).json()["Volumes"] or []}


async def test_fifty_runs_leave_no_container_or_volume_and_memory_steady(harness: Harness) -> None:
    # an image that declares a volume (as many data images do): each container gets its own
    probe = await engine("POST", "/containers/create", json={"Image": DockerSandbox().image})
    probe_id = probe.json()["Id"]
    committed = await engine(
        "POST",
        "/commit",
        params={"container": probe_id, "repo": "trellis-volume-probe", "tag": "1"},
        json={"Volumes": {"/data": {}}},
    )
    await engine("DELETE", f"/containers/{probe_id}", params={"force": "true", "v": "true"})
    image = committed.json()["Id"]
    before, runs, rss = await volumes(), [], []

    async def work(input: str, agent: Runtime) -> Any:
        done = await agent.tools.call(
            "sandbox_exec", command=f"echo {input} > /data/x; cat /data/x"
        )
        return done["stdout"].strip()

    agent = arm(harness.wrap(work, id="leaks"), [sandbox(DockerSandbox(image)).tools()])
    try:
        for n in range(50):
            result = await agent.run(str(n), user=f"user-{n % 5}")
            assert result.answer == str(n), result.error  # each user's run, its own sandbox
            runs.append(result.run_id)
            if n in (9, 49):
                rss.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        left = [run for run in runs if await state(f"trellis-{run}") is not None]
        assert left == []
        assert await volumes() - before == set()
        assert rss[1] - rss[0] < 32 * 1024  # KiB: steady after the first ten runs
    finally:
        await engine("DELETE", f"/images/{image}", params={"force": "true"})
