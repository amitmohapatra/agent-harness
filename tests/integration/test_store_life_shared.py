"""The shared per-tenant container's own faults, found by the conformance suite: a workspace
released under a caller's handle is lost, never a host path; a stopped container of a
tenant's pool does not stop the listing, nor the reaper."""

from __future__ import annotations

import logging

import httpx
import pytest

from tests.integration.test_shared_sandbox import (  # its fixtures
    engine,  # noqa: F401
    helper,  # noqa: F401
    provider,  # noqa: F401
    root,  # noqa: F401
)
from tests.integration.test_shared_sandbox import ref as shared_ref
from tests.support.local_engine import LocalEngine
from trellis import Harness
from trellis.harness.sandbox import SandboxLost, SandboxSpec, reap
from trellis.harness.sandbox.base import TENANT
from trellis.harness.sandbox.shared import POOL_OF, SharedDockerSandbox


async def test_a_released_workspace_held_by_a_handle_is_lost_and_names_no_host_path(
    provider: SharedDockerSandbox,  # noqa: F811 - the fixture imported above
    root: str,  # noqa: F811
) -> None:
    """F1: a workspace the layer released (its run ended, the reaper took it) on a handle a
    caller still holds: each command, read and write is ``SandboxLost``, as for any gone
    sandbox — never a failed command (exit 126) or a plain error naming the host's path."""
    box = await provider.create(shared_ref("gone1"), SandboxSpec())
    await provider.delete(box.ref)
    for call in (box.exec("echo hi"), box.read("a.txt"), box.write("a.txt", b"x")):
        with pytest.raises(SandboxLost) as lost:
            await call
        assert root not in str(lost.value) and "is gone" in str(lost.value)


async def test_a_stopped_pool_container_is_passed_over_by_the_listing_and_the_reaper(
    provider: SharedDockerSandbox,  # noqa: F811 - the fixture imported above
    engine: LocalEngine,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F2: one of the tenant's containers stopped (a daemon restart) answers a command with
    409: the listing passes it over, said once in the log, and lists the running ones' — the
    reaper still finds the tenant's leftovers there."""
    running = await provider.create(shared_ref("up1"), SandboxSpec())
    stopped = await provider.create(shared_ref("down1"), SandboxSpec(image="registry.test/x:1"))
    pool = stopped.ref.labels[POOL_OF]
    made = engine._exec

    async def refused(request: httpx.Request, name: str) -> httpx.Response:
        if name == pool:
            return httpx.Response(409, json={"message": f"container {name} is not running"})
        return await made(request, name)

    monkeypatch.setattr(engine, "_exec", refused)
    with caplog.at_level(logging.WARNING, logger="trellis.sandbox"):
        found = await provider.labelled({TENANT: "acme"})
    assert [r.id for r in found] == [running.ref.id]
    assert caplog.text.count(f"{pool} was not listed") == 1
    monkeypatch.setattr(engine, "_exec", made)
    for ref in (running.ref, stopped.ref):
        await provider.delete(ref)


async def test_a_stopped_pools_workspaces_are_reaped_once_a_later_run_starts_it(
    provider: SharedDockerSandbox,  # noqa: F811 - the fixture imported above
    engine: LocalEngine,  # noqa: F811
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2 follow-up: an ended run's workspace in a pool container that stopped (a daemon's
    restart) is not reaped while it is stopped; the tenant's next run on that container
    starts it again (``create``), and the reaper's next pass removes the workspace."""
    from tests.integration.test_store_life import _ended_runs

    [ended] = await _ended_runs(harness, 1)
    left = await provider.create(shared_ref(ended, tenant="default"), SandboxSpec())
    pool = left.ref.labels[POOL_OF]
    made = engine._exec

    async def stopped(request: httpx.Request, name: str) -> httpx.Response:
        if engine.containers[name].state != "running":
            return httpx.Response(409, json={"message": f"container {name} is not running"})
        return await made(request, name)

    monkeypatch.setattr(engine, "_exec", stopped)
    engine.containers[pool].state = "exited"
    assert await reap(provider, harness.runs, tenant="default") == []
    later = await provider.create(shared_ref("later", tenant="default"), SandboxSpec())
    assert engine.containers[pool].state == "running"
    assert [r.id for r in await reap(provider, harness.runs, tenant="default")] == [left.ref.id]
    await provider.delete(later.ref)
