"""What the harness costs per run, measured against calling the agent directly.

Writes ``build/benchmark-results.json`` and fails when a median or p95 is more than
:data:`MAX_REGRESSION` (1.75) times the committed baseline (``benchmark-results.json``). The machine
that runs it is not the one the baseline was measured on (a shared CI runner was twice as slow
at the same commit), so each percentile is first scaled by a fixed :func:`reference` workload
timed in the same process (its median on the baseline's machine over its median here): what
fails is the harness getting slower than the machine it runs on, not a slower machine. Each
call is timed in this process's CPU time (``time.process_time``), not the wall clock: the
harness's in-process overhead is CPU work, and the wall clock of a runner shared with other
jobs adds their time slices (a p95 of 4 ms for a run of 0.4). A job beside it still slows the
CPU for a moment (caches, the core's clock), so the cases and the reference take turns in
rounds and each percentile is the median of its rounds (:func:`measure`). A process's code and
data land at addresses of its own, which can time the reference fast against the harness's
calls for the whole process, so the gate measures in :data:`PROCESSES` processes, one after
another, and each figure is the median of theirs (:func:`regressions`). The numbers are the
harness's own overhead (nothing configured: in-process runs, memory off), not a service's.
Whether an *agent* got worse is Langfuse's question (experiments over datasets with its
evaluators), not this benchmark's.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, tool

ITERATIONS = 1000
#: The rounds :func:`measure` times each call in: a median of five leaves out two rounds slowed
ROUNDS = 5
#: Untimed calls before each call's turn in a round
WARMUP = 10
#: The processes the gate measures in, each figure the median of theirs: a process's code and
#: data land at addresses of its own, and 2 of 20 processes on 30 November, nothing changed,
#: timed the reference a fifth faster against the harness's calls and failed the gate alone.
#: Resampled from those 20, a gate on one process failed 9.8% of the time, on 5 0.24%, on 7
#: 0.03% (about 80 s, beside the test jobs' minutes)
PROCESSES = 7
#: Set in a process :func:`test_harness_overhead` started: the file it writes its measure to
ONE_PROCESS = "TRELLIS_OVERHEAD_PROCESS"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "benchmark-results.json"
BASELINE = ROOT / "benchmark-results.json"
#: How many times the baseline a percentile may reach, scaled to its machine, before the
#: benchmark fails: under 2, so that twice the overhead fails
MAX_REGRESSION = 1.75
#: Below this many milliseconds a percentile is noise, whatever its ratio.
FLOOR_MS = 0.5


@tool(side_effects="read")
def lookup(sku: str) -> int:
    """Units in stock."""
    return 7


async def answer(input: str, agent: Runtime) -> str:
    return input


async def with_tool(input: str, agent: Runtime) -> Any:
    return await agent.tools.call("lookup", sku=input)


async def reference() -> None:
    """A fixed workload of the kind a run's own code does (objects, JSON, awaits), the same on
    every commit: how fast this machine runs Python here and now."""
    for i in range(20):
        payload = {"id": i, "items": [{"sku": str(j), "units": j} for j in range(8)]}
        json.loads(json.dumps(payload))
        await asyncio.sleep(0)


def regressions(processes: Sequence[Mapping[str, Any]], baseline: Mapping[str, Any]) -> list[str]:
    """Each baseline case's p50 and p95 past :data:`MAX_REGRESSION` times the baseline's (and
    past :data:`FLOOR_MS`): the median of the ``processes``' figures, each scaled to the
    baseline's machine by its own process's :func:`reference` median (the baseline's own is
    ``baseline["reference"]``). Each process is :func:`overhead`'s measure."""
    scales = [baseline["reference"]["p50"] / each["reference"]["p50"] for each in processes]
    said = ", ".join(f"{scale:.2f}" for scale in scales)
    found = []
    for case, was in baseline["results"].items():
        for p in ("p50", "p95"):
            figures = [e["results"][case][p] * k for e, k in zip(processes, scales, strict=True)]
            now = round(statistics.median(figures), 4)
            if now > max(was[p] * MAX_REGRESSION, FLOOR_MS):
                found.append(f"{case} {p}: {now} ms vs {was[p]} ms (scaled by {said})")
    return found


def median_of(processes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The ``processes``' measures as one, each figure the median of theirs: what
    ``benchmark-results.json`` is (``build/benchmark-results.json``, copied)."""
    cases = processes[0]["results"]
    return {
        "reference": {"p50": round(statistics.median(e["reference"]["p50"] for e in processes), 4)},
        "results": {
            case: {
                k: round(statistics.median(e["results"][case][k] for e in processes), 4) for k in ps
            }
            for case, ps in cases.items()
        },
    }


def percentiles(samples: list[float]) -> dict[str, float]:
    q = statistics.quantiles(samples, n=100)
    return {
        "p50": q[49],
        "p90": q[89],
        "p95": q[94],
        "p99": q[98],
        "mean": statistics.fmean(samples),
    }


async def measure(
    calls: dict[str, Callable[[], Awaitable[Any]]], rounds: int = ROUNDS
) -> dict[str, dict[str, float]]:
    """Each call's percentiles, in milliseconds of CPU time over :data:`ITERATIONS` calls timed
    in ``rounds`` rounds, the calls taking turns within each round: each percentile is the
    median of its rounds'. A stretch of a shared runner slowed by a job beside it lands in one
    round of one or two calls, which the median leaves out; timed in one stretch per call, it
    made a whole measurement's p95. Taking turns also times the calls compared (a case and the
    :func:`reference`, a run and the same run again) on the same moments of the machine."""
    per_round = ITERATIONS // rounds
    by_call: dict[str, list[dict[str, float]]] = {name: [] for name in calls}
    for _ in range(rounds):
        for name, call in calls.items():
            for _ in range(WARMUP):  # what the other calls left cold is warm again
                await call()
            samples = []
            for _ in range(per_round):
                started = time.process_time()
                await call()
                samples.append((time.process_time() - started) * 1000)
            by_call[name].append(percentiles(samples))
    return {
        name: {k: round(statistics.median(r[k] for r in each), 4) for k in each[0]}
        for name, each in by_call.items()
    }


async def overhead() -> dict[str, Any]:
    """This process's measure: its :func:`reference` median and each case's percentiles."""
    async with Harness(config=Settings()) as h:
        plain = h.wrap(answer, id="plain")
        tooled = arm(h.wrap(with_tool, id="tooled"), [lookup])

        async def stream() -> None:
            async for _ in plain.stream("hi", user="u"):
                pass

        kid = arm(h.wrap(with_tool, id="kid"), [lookup])

        async def nests(input: str, agent: Runtime) -> Any:
            return (await kid.run(input, user="u")).answer  # one child run

        nested = arm(h.wrap(nests, id="nested"), [kid])
        results = await measure(
            {
                "reference": reference,
                "run": lambda: plain.run("hi", user="u"),
                "run_with_tool": lambda: tooled.run("a", user="u"),
                "stream": stream,
                # a run whose code starts one child run (``admission.branch``, ``child_run``):
                # less "run_with_tool", the overhead of a child run in process
                "child_run": lambda: nested.run("a", user="u"),
            }
        )
    return {"reference": {"p50": results.pop("reference")["p50"]}, "results": results}


def one_process(n: int) -> dict[str, Any]:
    """The measure of a process of its own: this test, run by pytest (with the fixtures every
    test has) and told to measure once (:data:`ONE_PROCESS`)."""
    written = OUT.parent / f"benchmark-process-{n}.json"
    written.unlink(missing_ok=True)  # what an earlier run left is not this one's
    test = f"{__file__}::test_harness_overhead"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", test, "-m", "performance", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT,
        env={**os.environ, ONE_PROCESS: str(written)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(written.read_text())


@pytest.mark.performance
def test_harness_overhead() -> None:
    """Measured in :data:`PROCESSES` processes, one after another, each figure the median of
    theirs (:func:`regressions`); a process this test started measures once and writes it
    where :data:`ONE_PROCESS` says."""
    OUT.parent.mkdir(exist_ok=True)
    if written := os.environ.get(ONE_PROCESS):
        Path(written).write_text(json.dumps(asyncio.run(overhead())))
        return
    processes = [one_process(n) for n in range(PROCESSES)]
    report = {"iterations": ITERATIONS, **median_of(processes), "processes": processes}
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    found = regressions(processes, json.loads(BASELINE.read_text()))
    assert not found, found


BASELINE_FOR_CHECK: dict[str, Any] = {
    "reference": {"p50": 0.2},
    "results": {"run": {"p50": 0.3, "p95": 0.5}, "run_with_tool": {"p50": 0.4, "p95": 0.6}},
}


def measured(results: dict[str, dict[str, float]], machine: float) -> dict[str, Any]:
    """One process's measure, as :func:`overhead` gives it: its :func:`reference` median and
    each case's percentiles."""
    return {"reference": {"p50": machine}, "results": results}


def test_a_slower_machine_is_not_a_regression_and_a_doubled_overhead_is() -> None:
    same = {"run": {"p50": 0.3, "p95": 0.5}, "run_with_tool": {"p50": 0.4, "p95": 0.6}}
    slower = {case: {p: v * 2.5 for p, v in ps.items()} for case, ps in same.items()}
    assert regressions([measured(same, 0.2)], BASELINE_FOR_CHECK) == []
    # the machine, 2.5 times slower
    assert regressions([measured(slower, 0.5)], BASELINE_FOR_CHECK) == []
    doubled = {**same, "run_with_tool": {"p50": 0.85, "p95": 0.6}}
    assert regressions([measured(doubled, 0.2)], BASELINE_FOR_CHECK) == [
        "run_with_tool p50: 0.85 ms vs 0.4 ms (scaled by 1.00)"
    ]
    on_slower = {**slower, "run_with_tool": {"p50": 0.85 * 2.5, "p95": 1.5}}
    assert regressions([measured(on_slower, 0.5)], BASELINE_FOR_CHECK) == [
        "run_with_tool p50: 0.85 ms vs 0.4 ms (scaled by 0.40)"
    ]
    small = {"reference": {"p50": 0.2}, "results": {"run": {"p50": 0.1, "p95": 0.2}}}
    tiny = {"run": {"p50": 0.3, "p95": 0.45}}  # three times, under the floor: noise
    assert regressions([measured(tiny, 0.2)], small) == []


def test_a_process_measured_off_is_not_a_regression_and_every_one_doubled_is() -> None:
    """A process can time the reference fast against the harness's calls, its code and data at
    addresses of its own: 2 of 20 processes on 30 November, nothing changed, timed the
    reference a fifth faster and the runs up to a half slower, and each alone failed the gate.
    The median of the processes leaves out fewer than half such; the harness doing twice its
    work in the others still fails it."""
    same = {"run": {"p50": 0.3, "p95": 0.5}, "run_with_tool": {"p50": 0.4, "p95": 0.6}}
    off = measured({case: {p: v * 1.5 for p, v in ps.items()} for case, ps in same.items()}, 0.16)
    assert len(regressions([off], BASELINE_FOR_CHECK)) == 4  # alone, as each failed main
    assert regressions([off, off, *[measured(same, 0.2)] * 3], BASELINE_FOR_CHECK) == []
    doubled = measured({case: {p: v * 2 for p, v in ps.items()} for case, ps in same.items()}, 0.2)
    scales = "scaled by 1.25, 1.25, 1.00, 1.00, 1.00"
    assert regressions([off, off, doubled, doubled, doubled], BASELINE_FOR_CHECK) == [
        f"run p50: 0.6 ms vs 0.3 ms ({scales})",
        f"run p95: 1.0 ms vs 0.5 ms ({scales})",
        f"run_with_tool p50: 0.8 ms vs 0.4 ms ({scales})",
        f"run_with_tool p95: 1.2 ms vs 0.6 ms ({scales})",
    ]


@pytest.mark.performance
async def test_the_check_catches_the_harness_doing_twice_its_work_on_this_machine() -> None:
    """Measured here, not made up: a run that does a run's work twice against this machine's
    own measure of one run is a regression; the same run measured again is not. The gate fails
    on any percentile past its bound, so that is what is asserted: two runs back to back cost
    about 1.9 times one (the second runs warm), close to the 1.75 bound, and a check that the
    p50 was the one past it failed with the p95 past it and the doubling caught."""
    async with Harness(config=Settings()) as h:
        tooled = arm(h.wrap(with_tool, id="tooled"), [lookup])

        async def twice() -> None:
            await tooled.run("a", user="u")
            await tooled.run("a", user="u")

        found = await measure(
            {
                "reference": reference,
                "once": lambda: tooled.run("a", user="u"),
                "again": lambda: tooled.run("a", user="u"),
                "doubled": twice,
            }
        )
    machine = found["reference"]["p50"]
    here = {"reference": {"p50": machine}, "results": {"run_with_tool": found["once"]}}
    assert regressions([measured({"run_with_tool": found["again"]}, machine)], here) == []
    assert regressions([measured({"run_with_tool": found["doubled"]}, machine)], here)


def spin(ms: float) -> None:
    """``ms`` milliseconds of this process's CPU time, the clock :func:`measure` reads."""
    end = time.process_time() + ms / 1000
    while time.process_time() < end:
        pass


async def test_a_stretch_of_a_slowed_runner_is_not_a_regression_and_every_call_slowed_is() -> None:
    """A call slowed for 8% of its calls in a row (a job beside it on a shared runner for a
    moment) is not a regression; timed in one stretch, as main timed every case, the same calls
    are one, as the p95s of runs 999 and 1008 failed main on 30 November with nothing changed;
    the same call slowed every time is a regression. The slowed calls are the first timed calls
    of the first round, whatever :data:`WARMUP` and :data:`ITERATIONS` are."""
    stretch = range(WARMUP + 1, WARMUP + 1 + ITERATIONS * 8 // 100)
    assert len(stretch) <= ITERATIONS // ROUNDS  # one round holds all of them

    def slowed_for_a_stretch() -> Callable[[], Awaitable[None]]:
        calls = 0

        async def call() -> None:
            nonlocal calls
            calls += 1
            spin(4.0 if calls in stretch else 0.6)

        return call

    async def steady() -> None:
        spin(0.6)

    async def slowed_every_time() -> None:
        spin(1.5)

    def flagged(found: dict[str, dict[str, float]], case: str) -> list[str]:
        """The percentiles of ``case`` past the bound, against ``steady`` measured with it."""
        here = {"reference": {"p50": 1.0}, "results": {"steady": found["steady"]}}
        return [
            line.split(":")[0]
            for line in regressions([measured({"steady": found[case]}, 1.0)], here)
        ]

    found = await measure(
        {"steady": steady, "stretch": slowed_for_a_stretch(), "every": slowed_every_time}
    )
    one_stretch = await measure({"steady": steady, "stretch": slowed_for_a_stretch()}, rounds=1)
    assert flagged(found, "stretch") == []
    assert flagged(one_stretch, "stretch") == ["steady p95"]
    assert flagged(found, "every") == ["steady p50", "steady p95"]
