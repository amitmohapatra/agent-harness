"""Main's own fault (02a5806e and 2a98566), no engine changed: two sub-agent runs of one parent
get the same table name after a worker died between a sub-agent's pause and its parent's.

`subagents._prefix` numbers a run by how many the parent's journal knows of that agent. A run
found paused after the crash carries its own name in its own journal and is not counted, so a
later one is given that name again, and a query on one's file answers with the other's rows.

Copy into tests/integration/ of a checkout of main and run it with pytest. `cut` is the call that
had paused, `calls` how many there are. Expected on main: (1, 3) and (2, 4) fail, (2, 3) and
(3, 4) pass.
"""

import contextlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tests.support.arm import arm
from tests.support.models import ScriptedChat
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.harness.runs import LocalRuns
from trellis.runs import Job

paid: list[int] = []


class Crash(BaseException):
    pass


@tool(side_effects="read")
def rows(n: int) -> str:
    """More rows than a model is shown."""
    return json.dumps([{"sku": f"S{i}", "n": n} for i in range(6000)])


@tool(side_effects="irreversible")
def pay(amount: int) -> str:
    """Pay."""
    paid.append(amount)
    return f"paid {amount}"


@pytest.mark.parametrize(("cut", "calls"), [(1, 3), (2, 3), (2, 4), (3, 4)])
async def test_each_calls_rows_are_its_own(
    monkeypatch: pytest.MonkeyPatch, cut: int, calls: int
) -> None:
    runs = LocalRuns()
    turns: list[Any] = []
    for n in range(1, calls + 1):
        turns += [("rows", {"n": n}), *([("pay", {"amount": 5})] if n == cut else []), str(n)]
    asks = ScriptedChat([("inner", {"message": "go"})])
    named: dict[str, str] = {}

    async def inner(input: str, agent: Runtime) -> str:
        for n in range(1, calls + 1):
            await kid.run(str(n), user="ada")
        named.update(agent.replay.journal.named)
        return "looked"

    async with Harness(config=Settings(), runs=runs) as h:
        kid = arm(h.wrap(ReAct("You look.", ScriptedChat(turns)), id="kid"), [rows, pay])
        asks.turns.append("done")
        lead = h.wrap(ReAct("You lead.", asks, subagents=[h.wrap(inner, id="inner")]), id="lead")
        run_id = (await lead.start("go", user="ada")).id
        claimed = await runs.claim("dying", ["lead"])
        pause, count = LocalRuns.pause, iter(range(100))

        async def dies(self: LocalRuns, *args: Any, **kwargs: Any) -> Any:
            if next(count) == 1:  # the sub-agent's pause is kept, its parent's is not
                raise Crash
            return await pause(self, *args, **kwargs)

        with monkeypatch.context() as died:
            died.setattr(LocalRuns, "pause", dies)
            with contextlib.suppress(BaseException):
                await lead.execute(
                    Job(record=claimed.run, worker_id="dying", lease_seconds=60, store=runs)
                )
        runs._leases[run_id] = ("dying", datetime.now(UTC) - timedelta(seconds=1))
        assert await h.worker([lead]).run_once()
        await lead.resume(run_id, "approve", reviewer="ada")
        assert await h.worker([lead]).run_once()
    assert (await runs.get(run_id)).output == "done"
    assert len(set(named.values())) == len(named), named
