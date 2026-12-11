"""What every sandbox provider keeps (``sandbox/base.py``'s contract), one set of checks run
over each: the remote double (``tests.support.remote_sandbox``: a provider someone else gives),
its pausing variant, and the shipped providers that run free here — ``LocalFolders``,
``HostSandbox`` (needs root and util-linux), ``DockerSandbox`` and ``SharedDockerSandbox`` (need
a Docker daemon; only the image already pulled, ``python:3.12-slim``, and only containers and
images this module made are removed).

Each check: ``create`` (its spec's files there before the first command, idempotent by id),
``attach`` from a provider made again (as after a restart), ``delete`` (twice), ``labelled``,
a command's exit code and its time limit (killed, with what it started), a missing file read
(``ToolError``), a write that makes its folders, ``/outputs`` as the working folder's, a gone
sandbox (``SandboxLost``), and pause and snapshot where the provider says it can. The last
test shows the suite failing a provider that breaks the contract."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.isolation import fresh_root, root_helper
from tests.support.remote_sandbox import PausingRemoteSandboxes, RemoteBox, RemoteSandboxes
from trellis.contracts import ToolError
from trellis.harness.sandbox import docker_answers
from trellis.harness.sandbox.base import (
    AGENT,
    RUN,
    TENANT,
    SandboxLost,
    SandboxProvider,
    SandboxRef,
    SandboxSpec,
    SupportsPause,
    SupportsSnapshot,
)
from trellis.harness.sandbox.docker import DockerSandbox
from trellis.harness.sandbox.isolation import HostSandbox
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.sandbox.shared import POOL, SharedDockerSandbox

#: this module's tenant: every container and image it makes is labelled with it
TENANT_ID = f"conform-{uuid.uuid4().hex[:10]}"
DOCKER = ("docker", "docker-shared")


@dataclass
class Under:
    """A provider under test: ``again()`` is another of it over the same state (a restart);
    ``vanish(ref)`` removes the sandbox behind the provider's back, its snapshots kept."""

    provider: SandboxProvider
    again: Callable[[], SandboxProvider]
    vanish: Callable[[SandboxRef], Awaitable[None]] | None = None


def _docker(*argv: str) -> str:
    return subprocess.run(
        ["docker", *argv], check=False, capture_output=True, text=True, timeout=60
    ).stdout


def _docker_cleanup() -> None:
    """Every container and image labelled with this module's tenant, removed."""
    for label in (f"{TENANT}={TENANT_ID}", f"{POOL}={TENANT_ID}"):
        held = _docker("ps", "-aq", "--filter", f"label={label}").split()
        if held:
            _docker("rm", "-f", *held)
        images = _docker("images", "-q", "--filter", f"label={label}").split()
        if images:
            _docker("rmi", "-f", *images)


@pytest.fixture(scope="module")
def docker_made() -> Iterator[None]:
    yield
    if shutil.which("docker"):
        _docker_cleanup()


async def _rm_container(ref: SandboxRef) -> None:
    await asyncio.to_thread(_docker, "rm", "-f", ref.id)


#: a real Docker daemon is a live test's (``tests/live``'s gate: ``-m live``), never ``make test``'s:
#: its image may have to be pulled
ON_DOCKER: Final = [pytest.param(kind, marks=pytest.mark.live) for kind in DOCKER]


@pytest.fixture(params=["remote", "remote-pausing", "local", "host", *ON_DOCKER])
async def under(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Under]:
    kind = request.param
    if kind in DOCKER:
        if not docker_answers():
            pytest.skip("no Docker daemon answers")
        request.getfixturevalue("docker_made")
    if kind == "remote":
        made: Any = RemoteSandboxes(tmp_path / "service")
        yield Under(made, lambda: RemoteSandboxes(tmp_path / "service"))
    elif kind == "remote-pausing":
        made = PausingRemoteSandboxes(tmp_path / "service")

        async def vanish(ref: SandboxRef) -> None:
            made.lose(ref.id)

        yield Under(made, lambda: PausingRemoteSandboxes(tmp_path / "service"), vanish)
    elif kind == "local":
        yield Under(LocalFolders(tmp_path / "runs"), lambda: LocalFolders(tmp_path / "runs"))
    elif kind == "host":
        helper = root_helper()
        roots = fresh_root(helper)
        root = next(roots)
        try:
            layer = HostSandbox(root, helper=helper)
            if layer.cannot_isolate() is not None:
                pytest.skip(f"the isolation layer cannot isolate here: {layer.cannot_isolate()}")
            yield Under(layer, lambda: HostSandbox(root, helper=helper))
        finally:
            next(roots, None)
    elif kind == "docker":
        yield Under(DockerSandbox(), DockerSandbox, _rm_container)
    else:
        yield Under(SharedDockerSandbox(), SharedDockerSandbox)


def ref() -> SandboxRef:
    name = f"conform-{uuid.uuid4().hex[:12]}"
    return SandboxRef(
        provider="", id=name, labels={RUN: name, TENANT: TENANT_ID, AGENT: "conformance"}
    )


async def created(under: Under, spec: SandboxSpec | None = None) -> tuple[SandboxRef, Any]:
    given = ref().model_copy(update={"provider": under.provider.name})
    box = await under.provider.create(given, spec or SandboxSpec())
    return box.ref, box


# --------------------------------------------------------------------------- the checks
async def check_create_writes_files_first_and_adopts(under: Under) -> None:
    spec = SandboxSpec(files={"seed.txt": "seeded", "deep/er.txt": b"bytes"})
    named, box = await created(under, spec)
    try:
        said = await box.exec("cat seed.txt deep/er.txt")
        assert (said.exit_code, said.stdout) == (0, "seededbytes"), said
        await box.write("mine.txt", b"kept")
        again = await under.provider.create(named, spec)  # an attempt after a crash
        assert await again.read("mine.txt") == b"kept"
        assert await again.read("seed.txt") == b"seeded"
    finally:
        await under.provider.delete(named)


async def check_attach_after_restart_then_delete_twice(under: Under) -> None:
    named, box = await created(under)
    await box.write("a.txt", b"one")
    restarted = under.again()
    attached = await restarted.attach(named)
    assert await attached.read("a.txt") == b"one"
    await restarted.delete(named)
    await restarted.delete(named)  # gone already: succeeds
    with pytest.raises(SandboxLost):
        await under.again().attach(named)


async def check_labelled_finds_it_with_its_labels(under: Under) -> None:
    named, _ = await created(under)
    try:
        # with the tenant, as the reaper asks (``sandbox.reap``)
        wanted = {TENANT: TENANT_ID, RUN: named.labels[RUN]}
        found = await under.again().labelled(wanted)
        assert [r.id for r in found] == [named.id]
        held = found[0].labels
        assert {k: held.get(k) for k in (RUN, TENANT, AGENT)} == {
            k: named.labels[k] for k in (RUN, TENANT, AGENT)
        }
        assert found[0].provider == under.provider.name
    finally:
        await under.provider.delete(named)
    assert await under.provider.labelled(wanted) == []


async def check_exit_code_and_time_limit(under: Under) -> None:
    named, box = await created(under)
    try:
        failed = await box.exec("echo out; echo err >&2; exit 3", env={"X": "1"})
        assert (failed.exit_code, failed.stdout.strip(), failed.stderr.strip()) == (3, "out", "err")
        with pytest.raises(TimeoutError):
            await box.exec("(sleep 0.8; echo late > late.txt) & wait", timeout=0.3)
        await asyncio.sleep(1.0)  # what the command started was killed with it
        with pytest.raises(ToolError):
            await box.read("late.txt")
    finally:
        await under.provider.delete(named)


async def check_read_missing_and_write_makes_folders(under: Under) -> None:
    named, box = await created(under)
    try:
        with pytest.raises(ToolError):
            await box.read("no/such.txt")
        await box.write("made/of/folders.txt", b"deep")
        assert await box.read("made/of/folders.txt") == b"deep"
        listed = await box.exec("cat made/of/folders.txt")
        assert listed.stdout == "deep"
    finally:
        await under.provider.delete(named)


async def check_outputs_path_is_the_working_folders(under: Under) -> None:
    named, box = await created(under)
    try:
        wrote = await box.exec("mkdir -p /outputs && echo chart > /outputs/c.txt")
        assert wrote.exit_code == 0, wrote
        assert (await box.read("outputs/c.txt")).strip() == b"chart"
    finally:
        await under.provider.delete(named)


async def check_gone_sandbox_is_lost(under: Under) -> None:
    named, box = await created(under)
    await under.again().delete(named)  # gone behind this handle's back
    with pytest.raises(SandboxLost):
        await box.exec("echo still here")
    with pytest.raises(SandboxLost):
        await under.provider.attach(named)


async def check_pause_and_snapshot_where_supported(under: Under) -> None:
    provider = under.provider
    named, box = await created(under)
    try:
        await box.write("kept.txt", b"before")
        if isinstance(provider, SupportsPause):
            await provider.pause(named)
            resumed = await provider.attach(named)
            assert (await resumed.exec("cat kept.txt")).stdout == "before"
        if isinstance(provider, SupportsSnapshot) and under.vanish is not None:
            snap = await provider.snapshot(named)
            await under.vanish(named)
            with pytest.raises(SandboxLost):
                await provider.attach(named)
            again = await provider.create(
                named.model_copy(update={"snapshot": snap}), SandboxSpec()
            )
            assert await again.read("kept.txt") == b"before"
        if not isinstance(provider, SupportsPause | SupportsSnapshot):
            assert not hasattr(provider, "pause") and not hasattr(provider, "snapshot")
    finally:
        await provider.delete(named)


CHECKS = [
    check_create_writes_files_first_and_adopts,
    check_attach_after_restart_then_delete_twice,
    check_labelled_finds_it_with_its_labels,
    check_exit_code_and_time_limit,
    check_read_missing_and_write_makes_folders,
    check_outputs_path_is_the_working_folders,
    check_gone_sandbox_is_lost,
    check_pause_and_snapshot_where_supported,
]


#: (provider, check) pairs that fail today, and why
KNOWN: dict[tuple[str, str], str] = {
    (kind, "gone_sandbox_is_lost"): (
        "a workspace of the isolation layer that was released answers a command with exit 126 "
        "('its workspace cannot be mounted', the host path in stderr) and a read with a plain "
        "ToolError, never SandboxLost: sandbox/isolation.py:245 (STAGE), :566 (Workspace.exec)"
    )
    for kind in ("host", "docker-shared")
}


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.removeprefix("check_"))
async def test_a_provider_keeps_the_contract(
    under: Under, check: Any, request: pytest.FixtureRequest
) -> None:
    kind = request.node.callspec.params["under"]
    why = KNOWN.get((kind, check.__name__.removeprefix("check_")))
    if why is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=why))
    await check(under)


@pytest.mark.live
@pytest.mark.xfail(
    strict=True,
    reason="SharedDockerSandbox.labelled execs in every pool container the filter finds; a "
    "stopped one (a daemon restart) answers 409 and the listing raises, so the reaper finds "
    "nothing of the tenant's: sandbox/shared.py:205 (isolation(pool).listed() unguarded)",
)
async def test_the_shared_providers_listing_survives_a_stopped_pool_container(
    docker_made: None,
) -> None:
    if not docker_answers():
        pytest.skip("no Docker daemon answers")
    provider = SharedDockerSandbox()
    named, _ = await created(Under(provider, SharedDockerSandbox))
    pool = provider.pool_of(TENANT_ID, SandboxSpec())
    await asyncio.to_thread(_docker, "stop", "-t", "1", pool.id)
    try:
        found = await provider.labelled({TENANT: TENANT_ID})
        assert named.id in [r.id for r in found]
    finally:
        await provider.delete(named)


async def test_the_remote_double_never_names_its_disk_to_the_harness(tmp_path: Path) -> None:
    """Nothing the harness keeps of a remote sandbox (its ref: the run's checkpoint) names where
    the service holds it."""
    service = RemoteSandboxes(tmp_path / "service")
    named, _ = await created(Under(service, lambda: service))
    assert str(tmp_path) not in named.model_dump_json()
    service.down = True
    with pytest.raises(ConnectionError):
        await service.attach(named)


# --------------------------------------------------------------------------- it can fail
class BlankOnAttach(RemoteSandboxes):
    """Breaks the contract: a gone sandbox attached is a blank new one, not ``SandboxLost``."""

    async def attach(self, ref: SandboxRef) -> RemoteBox:
        try:
            return await super().attach(ref)
        except SandboxLost:
            return await self.create(ref, SandboxSpec())


async def test_the_suite_fails_a_provider_that_gives_a_blank_sandbox_for_a_lost_one(
    tmp_path: Path,
) -> None:
    broken = BlankOnAttach(tmp_path / "service")
    with pytest.raises(pytest.fail.Exception):
        await check_gone_sandbox_is_lost(Under(broken, lambda: broken))
