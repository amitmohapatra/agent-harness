"""Tool results as snapshots: a value a tool returned is what it was when it was fetched, and a
conversation that replays it in a later turn says so.

* **fetched** — when a call returned (``Runtime.fetched``) is said in one place: the run's
  record of the call (``Said.facts``, :data:`FETCHED`), which the run writes with its turn
  (``pipeline._with_facts``) and the memory service's steps list shows on the call's line. A
  result's own text is never stamped with it.
* **earlier values** — a tool's data is live unless it declares otherwise
  (``tools.base.max_age``: 0 by default, ``max_age`` seconds, or none for
  ``freshness="static"`` reference data), so an earlier result replayed past that age — of a
  call that returned a value: a failed call has none — says what the harness knows of it: read
  in an earlier turn, current then, it may have changed (:data:`STALE`); the run's context says
  the same in one line naming the tool, and how a current value is got: call the tool again
  (:func:`note`); the tool stays offered. Neither says the value is out of date, nor never to
  answer with an earlier one. Memory is never
  the source of a tool's data; a repeated call is served from an earlier one only within its
  own model step (``tools.bridge.same``) and run (the journal), never across turns.
* **today** — the dates all of these carry mean something only against the day it is, which
  the run's model is told once, in its instructions (:func:`today`: the run's start, to the
  day — the hour too where it is offered ``schedule_task``), where its framework does not say
  it itself (:func:`said`, the one wording of when it is).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any, Final
from zoneinfo import ZoneInfo

from trellis.harness.history import Said, Speaker

#: The run-record fact of when a call returned (UTC, :data:`TIME`), and of how long its value
#: stays current (seconds; absent for a tool whose data is static).
FETCHED: Final = "fetched"
MAX_AGE: Final = "max_age"
#: The line a replayed result past its tool's max age starts with: what the harness knows of
#: it, and no more — read in an earlier turn (when: its run record, said in the steps list),
#: current then, from a tool whose values can change (live by default). Not that it is out of
#: date, nor to call the tool: told "out of date: call it again" on every such result, a
#: careful model said its own right answers of the turn before were wrong, unasked, and
#: started again a job it had started.
STALE: Final = (
    "[{tool}'s result from an earlier turn: current when fetched; it may have changed since]"
)
#: The mark of a live tool's result from an earlier turn of a thread its framework keeps (a
#: graph's checkpointer: no fetch time is kept with it): the same words.
EARLIER: Final = STALE
#: What the context says, with the question, of the tools whose earlier results are past
#: their age: what :data:`STALE` says, and how a current value is got. Not that the values are
#: out of date, nor never to answer with an earlier one. Without its call ("for a current
#: value, call the tool again"), "which has more right now" was answered from the earlier
#: counts (real Haiku, the four freshness cases).
NOTE: Final = (
    "The values {tools} returned in earlier turns were current when fetched and may have "
    "changed since: for a current value, call the tool again."
)
#: What the note says too where an earlier result of a tool it names is kept, which the run can
#: name (:func:`note`): told only "call the tool again", a model fetched the same rows again to
#: redraw them.
KEPT_SAID: Final = (
    "To show, narrow or redraw what was already fetched, no new call is needed: name its kept "
    "result in a data reference or a query."
)
#: A result marked as from an earlier turn (:data:`STALE`), its tool the group.
_MARKED: Final = re.compile(re.escape(STALE).replace(re.escape("{tool}"), "(.+?)"))
#: The time format of a fetch time: to the second, UTC.
TIME: Final = "%Y-%m-%dT%H:%M:%SZ"


def declared_max_age(runtime: Any, name: str) -> float | None:
    """How long a value of ``runtime``'s tool ``name`` stays current, as it declared it
    (``tools.base.max_age``; ``None``: it did not say, or it is not the run's tool) — the one
    lookup of a tool's freshness: the run's toolbox, its framework's own tools, then the tools
    its model requests bind themselves (``Runtime.bound``: a graph built by hand binding the
    harness's tools)."""
    from trellis.harness.tools.base import max_age  # noqa: PLC0415 - the tools import this

    found = runtime.toolbox.get(name)
    spec = found.spec if found is not None else runtime.native.get(name) or runtime.bound.get(name)
    return None if spec is None else max_age(spec)


def now() -> datetime:
    """The current time, in UTC (one place, so a test sets it)."""
    return datetime.now(UTC)


def zone(runtime: Any) -> str | None:
    """The user's zone, as their app said it (``Frontend.timezone``: a valid one, or none); a
    fired run has no app: its schedule's zone (never silently UTC)."""
    if runtime.frontend is not None and runtime.frontend.timezone:
        return runtime.frontend.timezone
    return getattr(getattr(runtime, "scheduled", None), "zone", None)


def said(when: datetime, zone: str | None, *, hour: bool = False) -> str:
    """When it is, as a model reads it: the day — ``hour``: and the hour, as a range — in the
    user's ``zone``, or in UTC, said as not theirs. Never the minute: the text stays the same
    for the day (the hour), as a prompt cache keeps it."""
    local = when.astimezone(ZoneInfo(zone or "UTC"))
    at = f", {local:%H}:00-{local:%H}:59" if hour else ""
    whose = f"{zone}, the user's zone" if zone else "UTC; the user's zone is not known"
    return f"It is now {local:%a %Y-%m-%d}{at} ({whose})."


#: The tool whose run is told the hour beside the day (:func:`today`): it sets clock times.
SCHEDULE_TASK: Final = "schedule_task"


def said_at(when: datetime, zone: str | None) -> str:
    """When something happened, as a model reads it: the day and the second in the user's
    ``zone``, named, or in UTC — the one way the harness's tools say it (``chats``: when a
    message was said; ``list_runs``: when a run started and ended; ``list_schedules``: its last
    run). To the second: runs started in one minute say their order, as memory's own times
    do (a message's ``said_at``)."""
    local = when.astimezone(ZoneInfo(zone or "UTC"))
    return f"{local:%a %Y-%m-%d %H:%M:%S} {zone or 'UTC'}"


def today(runtime: Any, *, hour: bool | None = None) -> str:
    """The day it is, as ``runtime``'s model is told in its instructions: the day its run
    started (``Runtime.started_at``), so every model call of the run reads the same line — and
    the hour, where the run is offered ``schedule_task`` (as ``schedules.now_said`` says it;
    ``hour``: whether it is, else read of its toolbox)."""
    hour = SCHEDULE_TASK in runtime.toolbox if hour is None else hour
    return said(runtime.started_at or now(), zone(runtime), hour=hour)


def out_of_date(
    history: Sequence[Said], max_age: Callable[[str], float | None]
) -> tuple[list[Said], list[str]]:
    """``history`` with each tool result whose recorded fetch time (``Said.facts``,
    :data:`FETCHED`) is past its tool's ``max_age`` (seconds; ``None``: the tool did not say)
    starting with :data:`STALE` — its age, where ``max_age`` cannot say, the one its call's
    record says (:data:`MAX_AGE`) —, and those tools, in the order met. The result of a call that
    failed (its recorded status) is left as it is: it returned no value to be out of date."""
    from trellis.harness.tools.base import FAILED  # noqa: PLC0415 - the tools import this

    at = now()
    tools = {c.id: c.name for m in history for c in m.tool_calls}
    stale: dict[str, None] = {}

    def one(m: Said) -> Said:
        tool = tools.get(m.tool_call_id or "") if m.role is Speaker.TOOL else None
        facts = m.facts or {}
        when = None if facts.get("status") in FAILED else _parsed(facts.get(FETCHED))
        # what the run says of the tool now, else what its call's record says it declared
        limit = None if tool is None else _first(max_age(tool), facts.get(MAX_AGE))
        if tool is None or when is None or limit is None or (at - when).total_seconds() <= limit:
            return m
        stale[tool] = None
        return dataclasses.replace(m, content=f"{STALE.format(tool=tool)}\n{m.content}")

    marked = [one(m) for m in history]
    return marked, list(stale)


def marked(history: Sequence[Said]) -> list[str]:
    """The tools whose results ``history`` replays marked as from an earlier turn
    (:data:`STALE`, :func:`out_of_date`), in the order met."""
    found = (_MARKED.match(m.content) for m in history if m.role is Speaker.TOOL)
    return list(dict.fromkeys(m.group(1) for m in found if m is not None))


def aged(
    results: Iterable[tuple[str, datetime]], max_age: Callable[[str], float | None]
) -> list[str]:
    """The tools of ``results`` (each a tool and when its result was fetched) whose result is
    past the tool's ``max_age`` (``None``: its values do not age), in the order met."""
    at = now()
    return list(
        dict.fromkeys(
            tool
            for tool, when in results
            if (limit := max_age(tool)) is not None and (at - when).total_seconds() > limit
        )
    )


def _first(said: float | None, recorded: object) -> float | None:
    if said is not None:
        return said
    return float(recorded) if isinstance(recorded, int | float) else None


def note(tools: Iterable[str], *, kept: Collection[str] = ()) -> str | None:
    """The context's line for the tools whose earlier results are past their age (``None``:
    none); :data:`KEPT_SAID` after it where a result of one of them is kept (``kept``: the
    tools of the results the run keeps)."""
    named = list(dict.fromkeys(tools))
    if not named:
        return None
    said = NOTE.format(tools=", ".join(named))
    return f"{said} {KEPT_SAID}" if any(t in kept for t in named) else said


#: The note as a context holds it, whatever tools it names (the group), :data:`KEPT_SAID` or not.
_NOTED: Final = re.compile(
    re.escape(NOTE).replace(re.escape("{tools}"), "(.+?)") + f"(?: {re.escape(KEPT_SAID)})?"
)


def with_note(text: str, said: str) -> str:
    """``text`` with the note ``said`` after it, set apart by a blank line — or, where it holds
    a note already, that note naming the tools of both, in the order met, each once: a request
    is sent one note (the middleware's of a thread its framework keeps, the run's context's)."""
    found = _NOTED.search(text)
    new = _NOTED.fullmatch(said)
    if found is None or new is None:
        return f"{text}\n\n{said}"
    tools = [*found.group(1).split(", "), *new.group(1).split(", ")]
    kept = tools if KEPT_SAID in found.group(0) or KEPT_SAID in said else ()
    return f"{text[: found.start()]}{note(tools, kept=kept)}{text[found.end() :]}"


def parted(context: str) -> tuple[str, str | None]:
    """``context`` without its freshness note (:func:`note`), and the note (``None``: it has
    none) — said after the question where the harness assembles the question
    (``middleware.with_question``, the OpenAI Agents adapter's input), as a thread the
    framework keeps is told it (``middleware._stale_noted``): told it in the context, before
    the question, a model answered follow-ups from earlier values five times as often."""
    found = _NOTED.search(context)
    if found is None:
        return context, None
    rest = f"{context[: found.start()].rstrip()}\n\n{context[found.end() :].lstrip()}".strip()
    return rest, found.group(0)


def _parsed(text: object) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        return datetime.strptime(text, TIME).replace(tzinfo=UTC)
    except ValueError:
        return None


__all__ = [
    "EARLIER",
    "FETCHED",
    "KEPT_SAID",
    "MAX_AGE",
    "NOTE",
    "STALE",
    "TIME",
    "aged",
    "declared_max_age",
    "marked",
    "note",
    "now",
    "out_of_date",
    "parted",
    "said",
    "today",
    "with_note",
    "zone",
]
