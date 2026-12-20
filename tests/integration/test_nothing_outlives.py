"""Nothing of a harness's runs outlives it in the process (invariant I9: a long-lived process
keeps a bounded amount of each thing): on every adapter, a run whose write paused for approval
and was resumed approved leaves no attempt (``Runtime``) and no harness alive once the harness
is closed. A process-wide table keyed by an attempt, or by an object a framework made for one,
kept both for good where its value reached its key (``bounded.Attached``): a model step's calls
holding the pause's exception, whose traceback holds the attempt's frames; a Claude server's
tools, whose live session holds the server; a ``SandboxAgent``'s sessions, whose hooks hold the
attempt. Each test runs its harness on an event loop of its own, closed before it looks: an
ended run's cancelled timers stay in a loop's queue a while, each holding the run's context."""

from __future__ import annotations

import asyncio
import gc
import weakref
from pathlib import Path
from typing import Any

import pytest

from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm
from tests.support.kimi import detached
from trellis import Harness, Hooks, Runtime, Settings, tool
from trellis.contracts import RunStatus


@tool(side_effects="write")
def note(text: str) -> str:
    """Write a note down."""
    return f"noted {text}"


class Attempts(Hooks):
    """Each attempt of the runs, held weakly."""

    def __init__(self) -> None:
        self.made: list[weakref.ref[Runtime]] = []

    async def on_run_start(self, run: Runtime) -> None:
        self.made.append(weakref.ref(run))


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
def test_an_approved_runs_attempts_go_with_their_harness(framework: str, tmp_path: Path) -> None:
    attempts = Attempts()

    async def served() -> weakref.ref[Harness]:
        async with Harness(config=Settings(host_execution="allow")) as h:
            plan: list[Any] = [("note", {"text": "a"})]
            target, tools = await ARMS[framework](h, [note], tmp_path, plan)
            wrapped = h.wrap(
                target, id=f"noter-{framework}", hooks=[attempts],
                framework_options=options_of(target),
            )  # fmt: skip
            agent = arm(wrapped, tools)
            paused = await agent.run("note a", user="ada", thread="t1")
            assert paused.interrupt is not None, paused
            done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lee")
            assert done.status is RunStatus.SUCCESS, done
            await detached()  # a Kimi target's model endpoint
            return weakref.ref(h)

    harness = asyncio.run(served())
    gc.collect()
    assert len(attempts.made) == 2  # the paused attempt and the resumed one
    assert [a() for a in attempts.made] == [None, None]
    assert harness() is None
