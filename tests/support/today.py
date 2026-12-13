"""What a model's instructions read under the harness: the day it is, after them."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from trellis.harness import schedules, snapshots
from trellis.harness.middleware import KEPT_SAID
from trellis.harness.settings import Settings


def dated(instructions: str = "", *, hour: bool = True) -> str:
    """``instructions`` as the model is sent them: the day it is after them
    (``snapshots.today``), in UTC — a test's run has no app that says its user's zone — and the
    hour, where the run is offered ``schedule_task`` (``hour``: a graph built by hand that binds
    none of the harness's tools is told the day alone), with what it is told of schedules
    before it (``schedules.told``: the default limits)."""
    day = snapshots.said(snapshots.now(), None, hour=hour)
    return "\n\n".join(part for part in (instructions, told() if hour else "", day) if part)


def told() -> str:
    """What a run offered the schedule tools is told of them, at the default limits
    (``schedules.told``)."""
    settings = Settings()
    held = schedules.ScheduleLimits(
        **{
            f.name: getattr(settings, f"schedule_{f.name}")
            for f in dataclasses.fields(schedules.ScheduleLimits)
        }
    )
    run = SimpleNamespace(
        toolbox=dict.fromkeys(schedules.SCHEDULE_TOOLS),
        schedule_limits=held,
    )
    said = schedules.told(run)  # type: ignore[arg-type]
    assert said is not None
    return said


def kept_dated(instructions: str = "") -> str:
    """``instructions`` as a run whose results the harness keeps sends them, its tools offered:
    what it is told of a large result (``middleware.KEPT_SAID``), then the day."""
    return dated("\n\n".join(part for part in (instructions, KEPT_SAID) if part))


def noted() -> str:
    """What the turn's note to Claude Code or Kimi Code says after its context, the run offered
    the schedule tools (``bridges.note``): what it is told of schedules, then the day and the
    hour, as the one to use (``schedules.USE_THIS``: those CLIs say the machine's date too)."""
    return f"{dated()} {schedules.USE_THIS}"
