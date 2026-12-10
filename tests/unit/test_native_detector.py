"""``feature_used`` stays off for every feature on every arm when the same case is scripted
without it: each case the free proof (``test_bench_native.py``) shows used is run again with
the calls its feature's detector reads (``Turn.uses``) taken out of the script, the rest as
it was; the run answers and the detector is off."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, Final

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import native
from tests.unit.test_bench_native import (
    CLAUDE,
    EXPECTED,
    KIMI,
    LANGCHAIN_OPENAI,
    USED,
    _case,
    _claude,
    _cli_case,
    _cli_expected,
    _in_process,
    _kimi,
    cli_roots,  # noqa: F401 - the fixture
    offline,  # noqa: F401 - the fixture
)

#: Each in-process arm's cases the free proof shows used.
IN_PROCESS: Final = sorted(
    (arm, cid) for arm, rows in EXPECTED.items() for cid, row in rows.items() if row == USED
)
CLI: Final = sorted(
    (cli, cid) for cli, scripts in (("claude", CLAUDE), ("kimi", KIMI)) for cid in scripts
    if _cli_expected(cid) == USED
)  # fmt: skip


def _uses(case: Any) -> tuple[str, ...]:
    return tuple(p for t in case.turns for p in t.uses)


def _named(name: str, uses: tuple[str, ...]) -> bool:
    return any(re.fullmatch(p, name) for p in uses)


def _without(case: Any) -> Any:
    """``case`` with every gold call its detector reads taken out (a round left empty: gone)."""
    uses = _uses(case)

    def turn(t: Any) -> Any:
        rounds = tuple(
            kept for rnd in t.calls if (kept := tuple(c for c in rnd if not _named(c[0], uses)))
        )
        return dataclasses.replace(t, calls=rounds, decide=None)

    return dataclasses.replace(case, turns=tuple(map(turn, case.turns)))


def _step_name(step: dict[str, Any]) -> str | None:
    """The tool a scripted CLI's step calls: a sub-agent is Claude's ``Agent``, a plan put up
    for review Kimi's ``ExitPlanMode``, a question Kimi's ``AskUserQuestion`` (a usage line
    names its agent: no call)."""
    if "agent" in step and ("prompt" in step or not isinstance(step["agent"], str)):
        return "Agent"
    if "review" in step:
        return "ExitPlanMode"
    if "question" in step:  # the scripted ACP agent's question: Kimi's AskUserQuestion's form
        return "AskUserQuestion"
    return step.get("builtin") or step.get("tool")


@pytest.mark.parametrize(("arm", "cid"), IN_PROCESS)
async def test_the_detector_stays_off_on_each_in_process_arm_without_the_feature(
    arm: str,
    cid: str,
    offline: None,  # noqa: F811
) -> None:
    case = _without(_case(cid))
    native.RETIRED.clear()
    adapter, variant = LANGCHAIN_OPENAI[arm]
    row = await _in_process(case, adapter, variant)
    used = [t.get("feature_used") for t in row["turns"]]
    assert not any(used), (row["turns"][0]["status"], used)
    assert all(t["status"] == "SUCCESS" for t in row["turns"]), [t["status"] for t in row["turns"]]


@pytest.mark.parametrize(("cli", "cid"), CLI)
async def test_the_detector_stays_off_on_each_cli_without_the_feature(
    cli: str,
    cid: str,
    cli_roots: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _without(_case(cid))
    uses = _uses(_case(cid))
    if cli == "claude":
        script = [[s for s in t if not _named(str(_step_name(s)), uses)] for t in CLAUDE[cid]]
        adapt = _claude(cli_roots, case, script)
    else:
        adapt = _kimi(cli_roots, [s for s in KIMI[cid] if not _named(str(_step_name(s)), uses)])
    row = await _cli_case(case, cli, adapt, monkeypatch)
    used = [t.get("feature_used") for t in row["turns"]]
    assert not any(used), (row["turns"][0]["status"], used)
    assert all(t["status"] == "SUCCESS" for t in row["turns"]), [t["status"] for t in row["turns"]]


def test_the_large_result_detector_cannot_tell_an_ordinary_read_from_a_kept_results() -> None:
    """``LARGE`` names ``read_file``/``Read``: reading an ordinary file counts as using the
    large-result feature (the case's own check, its kept rows queried, is what scores it)."""
    assert cx.feature_used(native.LARGE, [], {"Read"})
    assert cx.feature_used(native.LARGE, [{"tool": "read_file"}], ())
