"""Another service process on the host's layer, killed by its test (SIGKILL: none of its own
clean-up runs) — what a crash or a restart leaves: ``python -m tests.support.workspace_maker
<root> <helper or -> <tenant> <run>...`` makes each run's workspace through a layer of its own,
starts a command in the first that outlives it, prints ``ready`` and waits on its input."""

from __future__ import annotations

import asyncio
import sys

from trellis.harness.sandbox.isolation import HostSandbox


async def main(root: str, helper: tuple[str, ...], tenant: str, runs: list[str]) -> None:
    layer = HostSandbox(root, helper=helper)
    boxes = [await layer.workspace(tenant, "ada", run) for run in runs]
    running = asyncio.ensure_future(boxes[0].exec("sleep 300"))
    print("ready", flush=True)
    await asyncio.to_thread(sys.stdin.read)
    running.cancel()


if __name__ == "__main__":
    root, helper, tenant, *runs = sys.argv[1:]
    asyncio.run(main(root, tuple(helper.split()) if helper != "-" else (), tenant, runs))
