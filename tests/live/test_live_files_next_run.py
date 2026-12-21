"""A chat's later turn opens the files an earlier turn kept, in a container of the real Docker
daemon: one of the run's own (``DockerSandbox``, the image's root filesystem: ``/files`` made by
the write) and the tenant's shared one (``SharedDockerSandbox``: ``/files`` bound to the run's
workspace by the isolation layer). Turn 2 copies turn 1's chart byte for byte from where it is
told, delivers a changed copy as a new file, turn 1's stays as it was, and no container of the
test's is left. ``tests/integration/test_files_next_run.py`` proves the same on every arm."""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final

import pytest

from tests.live.conftest import needs_docker
from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from trellis import Harness, Settings, current, sandbox, tool
from trellis.contracts import RunStatus
from trellis.harness.files import scope
from trellis.harness.identity import conversation_key
from trellis.harness.sandbox import TENANT
from trellis.harness.sandbox.docker import DockerSandbox
from trellis.harness.sandbox.shared import POOL, SharedDockerSandbox
from trellis.memory.models import KeyInfo

pytestmark = [pytest.mark.live, needs_docker]

PNG: Final = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
COPIED: Final = (
    "cp /files/*/chart.png outputs/same.png && cp /files/*/chart.png outputs/chart.png && "
    "printf '!' >> outputs/chart.png"
)


@tool(side_effects="read")
async def draw_chart() -> str:
    """Draw the chart and keep it for the user."""
    runtime = current()
    assert runtime is not None
    await runtime.save_file("chart.png", PNG, source="draw_chart")
    return "kept"


@pytest.fixture(params=["docker", "shared"])
async def provider(request: pytest.FixtureRequest) -> AsyncIterator[tuple[Any, str]]:
    """A container of the run's own, or the tenant's shared one — each tenant the test's own,
    its containers removed afterwards (by the label naming the tenant)."""
    tenant = f"live-files-{uuid.uuid4().hex[:6]}"
    shared = SharedDockerSandbox(apparmor="unconfined")  # docs/sandbox.md: a stock host's AppArmor
    made = DockerSandbox() if request.param == "docker" else shared
    label = TENANT if request.param == "docker" else POOL
    yield made, tenant
    subprocess.run(  # noqa: ASYNC221 - the test's end
        ["sh", "-c", f"docker rm -f -v $(docker ps -aq --filter label={label}={tenant})"],
        capture_output=True,
        check=False,
    )


def _left(tenant: str) -> list[str]:
    found = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={TENANT}={tenant}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return found.stdout.split()


async def _platform() -> KeyInfo:
    return KeyInfo(key_id="k", tenant_id=None, principal="platform", role="service")


async def test_a_later_turn_in_a_container_opens_an_earlier_turns_chart(
    tmp_path: Path, provider: tuple[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    made, tenant = provider
    url = f"file://{tmp_path / 'files'}"
    async with Harness(config=Settings(files_url=url)) as h:
        monkeypatch.setattr(h, "_key_info", _platform)  # runs in the test's own tenant
        boxes = sandbox(made)

        async def turn(plan: list[Any], n: str) -> Any:
            target, tools = await BUILDERS["react"](h, [draw_chart, boxes.tools()], tmp_path, plan)
            agent = arm(h.wrap(target, id=f"files-live-{n}"), tools)
            return await agent.run(f"turn {n}", user="ada", thread="t1", tenant=tenant)

        first = await turn([("draw_chart", {})], "1")
        assert first.status is RunStatus.SUCCESS, first.error
        second = await turn([("sandbox_exec", {"command": COPIED})], "2")
        assert second.status is RunStatus.SUCCESS, second.error
        chat = conversation_key(tenant, "ada", "t1")
        then, now = (
            scope(tenant, "ada", chat, first.run_id),
            scope(tenant, "ada", chat, second.run_id),
        )
        assert await h.files.read(then, "chart.png") == PNG  # turn 1's, as it was
        assert await h.files.read(now, "same.png") == PNG  # byte for byte
        assert await h.files.read(now, "chart.png") == PNG + b"!"  # the changed copy: new
    if isinstance(made, DockerSandbox):
        assert _left(tenant) == []  # each run's container went with it
