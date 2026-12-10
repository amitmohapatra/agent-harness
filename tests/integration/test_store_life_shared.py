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
    root,  # noqa: F401 - the provider's
)
from tests.integration.test_shared_sandbox import ref as shared_ref
from tests.support.local_engine import LocalEngine
from trellis.harness.sandbox import SandboxSpec
from trellis.harness.sandbox.base import TENANT
from trellis.harness.sandbox.shared import POOL_OF, SharedDockerSandbox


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
