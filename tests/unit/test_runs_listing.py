"""``LocalRuns`` lists a thread's runs as agent-runs does: newest first by ``created_at`` (its
keyset ``created_at, run_id``, both descending: a run never moves between pages). A run that
ended after a newer one began (it waited for a person) is still listed after it.

Found while building the conversation's session (own-session step 1): ``LocalRuns`` sorts by
``updated_at``, so the run that changed last comes first — and a reader that takes "the newest
turn" from the first entry reads another turn than it would on agent-runs. Not fixed here."""

from __future__ import annotations

import asyncio

import pytest

from trellis.contracts import RunStart, RunStatus
from trellis.harness.runs import LocalRuns


@pytest.mark.xfail(
    strict=True,
    reason="LocalRuns lists by updated_at, agent-runs by created_at (finding, not fixed here)",
)
async def test_a_threads_runs_are_listed_newest_first_by_when_each_began() -> None:
    runs = LocalRuns()

    def started(run_id: str) -> RunStart:
        return RunStart(
            run_id=run_id, tenant_id="t", agent_id="a", user_id="u", input="hi", thread_id="c"
        )

    await runs.start(started("run_older"))
    await asyncio.sleep(0.01)
    await runs.start(started("run_newer"))
    await runs.finish("run_newer", RunStatus.SUCCESS, output="b", tenant="t")
    await asyncio.sleep(0.01)
    await runs.finish("run_older", RunStatus.SUCCESS, output="a", tenant="t")  # ended last
    listed = [r.run_id async for r in runs.iterate(thread_id="c", tenant="t")]
    assert listed == ["run_newer", "run_older"]
