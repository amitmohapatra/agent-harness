"""Main's own fault (02a5806e, 2a98566), no engine changed and, once recovered, no crash: a
parent's code calls sub-agents at once (`asyncio.gather`), all of them had paused as a worker
died, and each answer is approved as it is asked. While the parent goes on with one answer, the
next question cuts that sub-agent's run: it is asked again, and its payment may be made twice.

Copy into tests/integration/ of a checkout of main; run it several times (it depends on timing).
"""

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, tool
from trellis.contracts import RunStatus
from trellis.harness.runs import LocalRuns
from trellis.runs import Job

paid: list[int] = []


class Crash(BaseException):
    pass


@tool(side_effects="irreversible")
def pay(amount: int) -> str:
    """Pay."""
    paid.append(amount)
    return f"paid {amount}"


@pytest.mark.parametrize("calls", [2, 3])
async def test_each_payment_is_approved_and_made_once(
    monkeypatch: pytest.MonkeyPatch, calls: int
) -> None:
    paid.clear()
    runs = LocalRuns()
    pause = LocalRuns.pause

    async def dies(self: LocalRuns, interrupt: Any, **kwargs: Any) -> Any:
        if interrupt.run_id == run_id:
            while len([s async for s in runs.iterate(status=RunStatus.PAUSED)]) < calls:
                await asyncio.sleep(0.01)
            raise Crash
        return await pause(self, interrupt, **kwargs)

    def pays(n: int) -> Any:
        async def kid(input: str, agent: Runtime) -> str:
            return str(await agent.tools.call("pay", amount=n))

        return kid

    async with Harness(config=Settings(), runs=runs) as h:
        kids = [arm(h.wrap(pays(n), id=f"kid{n}"), [pay]) for n in range(calls)]

        async def at_once(input: str, agent: Runtime) -> str:
            done = await asyncio.gather(*(kid.run("go", user="ada") for kid in kids))
            return " ".join(str(one.answer) for one in done)

        lead = h.wrap(at_once, id="lead")
        run_id = (await lead.start("go", user="ada")).id
        claimed = await runs.claim("dying", ["lead"])
        job = Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
        with monkeypatch.context() as died:
            died.setattr(LocalRuns, "pause", dies)
            with contextlib.suppress(BaseException):
                await lead.execute(job)
        runs._leases[run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
        assert await h.worker([lead]).run_once()
        asked = 0
        while (await runs.get(run_id)).status is RunStatus.PAUSED and asked < 12:
            asked += 1
            await lead.resume(run_id, "approve", reviewer="ada")
            assert await h.worker([lead]).run_once()
    print("asked", asked, "paid", paid)
    assert asked == calls and sorted(paid) == list(range(calls))
