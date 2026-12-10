"""A tenant's shared container against the real Docker daemon, run after run: each run's
working data goes at its end (the container's disk, measured with ``du`` inside it, back to
where it started), the run's disk budget stops a run that keeps too much, a full disk is the
command's own failure, said as the disk's, and the tenant's later runs work again.

The workspaces' root is a volume of a fixed size (``docs/sandbox.md``: a runaway command fills
that volume, not the service's disk): here a tmpfs of :data:`VOLUME_MIB`. Sizes are a few MiB."""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any, Final

import pytest

from tests.live.conftest import needs_docker
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, sandbox
from trellis.contracts import RunStatus
from trellis.harness.sandbox import Limits, SandboxSpec
from trellis.harness.sandbox.shared import POOL, ROOT, SharedDockerSandbox, _Pools
from trellis.memory.models import KeyInfo

pytestmark = [pytest.mark.live, needs_docker]

#: The workspaces' volume, the run's budget, and what one run writes, in MiB.
VOLUME_MIB: Final = 8
BUDGET_MIB: Final = 3
WRITES_MIB: Final = 1


@pytest.fixture
def volume(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The tenants' containers made with their workspaces' root a tmpfs of its own size."""
    made = _Pools._config

    def config(self: _Pools, ref: Any, spec: SandboxSpec) -> dict[str, Any]:
        found = made(self, ref, spec)
        found["HostConfig"]["Tmpfs"] = {ROOT: f"size={VOLUME_MIB}m"}
        return found

    monkeypatch.setattr(_Pools, "_config", config)
    yield


@pytest.fixture
async def tenant(volume: None) -> AsyncIterator[str]:
    """A tenant of the test's own; its container removed afterwards (its label names it)."""
    name = f"live-store-{uuid.uuid4().hex[:6]}"
    yield name
    subprocess.run(  # noqa: ASYNC221 - the test's end
        ["sh", "-c", f"docker rm -f $(docker ps -aq --filter label={POOL}={name})"],
        capture_output=True,
        check=False,
    )


def _used_kib(tenant: str) -> int:
    """What the tenant's container's workspaces take, in KiB (``du`` inside it, as root)."""
    found = subprocess.run(
        ["sh", "-c", f"docker exec $(docker ps -q --filter label={POOL}={tenant}) du -sk {ROOT}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(found.stdout.split()[0])


async def _platform() -> KeyInfo:
    return KeyInfo(key_id="k", tenant_id=None, principal="platform", role="service")


async def _ran(input: str, agent: Runtime) -> Any:
    said = await agent.tools.call("sandbox_exec", command=input)
    return {"exit_code": said["exit_code"], "limit": said.get("limit"), "err": said["stderr"]}


async def test_a_tenants_container_returns_to_its_disk_after_each_run_and_a_full_one_recovers(
    tenant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = SharedDockerSandbox(limits=Limits(cpu_seconds=10, workspace_mib=BUDGET_MIB))
    roomy = SharedDockerSandbox(limits=Limits(cpu_seconds=10, workspace_mib=4 * VOLUME_MIB))
    write = (
        f"head -c {WRITES_MIB * 1024 * 1024} /dev/zero > outputs/out.bin && cp outputs/out.bin x"
    )
    async with Harness(config=Settings(files_url=f"memory://live-store-{tenant}")) as h:
        monkeypatch.setattr(h, "_key_info", _platform)  # runs in the test's own tenant
        agent = arm(h.wrap(_ran, id="disk"), [sandbox(provider).tools()])
        first = await agent.run("true", user="u", tenant=tenant)
        assert first.status is RunStatus.SUCCESS, first.error
        baseline = _used_kib(tenant)
        used = []
        for _ in range(5):
            done = await agent.run(write, user="u", tenant=tenant)
            assert done.status is RunStatus.SUCCESS and done.answer["exit_code"] == 0, done
            used.append(_used_kib(tenant))
        assert used == [baseline] * 5, (baseline, used)
        # the run's budget: past it, the command fails, said as the disk's
        over = await agent.run(
            f"head -c {(BUDGET_MIB + 1) * 1024 * 1024} /dev/zero > big", user="u", tenant=tenant
        )
        assert (over.answer["limit"], over.answer["exit_code"] != 0) == ("disk", True), over
        assert _used_kib(tenant) == baseline
        # the volume full: the command's own failure, said as the disk's
        full = arm(h.wrap(_ran, id="full"), [sandbox(roomy).tools()])
        filled = await full.run(
            f"head -c {2 * VOLUME_MIB * 1024 * 1024} /dev/zero > big", user="u", tenant=tenant
        )
        assert filled.answer["exit_code"] != 0, filled
        assert "No space left on device" in filled.answer["err"], filled
        assert filled.answer["limit"] == "disk", filled
        # later runs work again, the disk back where it started
        again = await agent.run(write, user="u", tenant=tenant)
        assert again.status is RunStatus.SUCCESS and again.answer["exit_code"] == 0, again
        assert _used_kib(tenant) == baseline
        print(f"B3 measured: baseline {baseline} KiB, after runs {used}")
