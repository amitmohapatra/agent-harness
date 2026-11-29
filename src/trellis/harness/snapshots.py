"""Tool results as snapshots: a value a tool returned is what it was when it was fetched, and a
conversation that replays it in a later turn says so.

* **fetched** — when a call returned (``Runtime.fetched``) is said in one place: the run's
  record of the call (``Said.facts``, :data:`FETCHED`), which the run writes with its turn
  (``pipeline._with_facts``) and the memory service's steps list shows on the call's line. A
  result's own text is never stamped with it.
* **out of date** — a tool's data is live unless it declares otherwise (``tools.base.max_age``:
  0 by default, ``max_age`` seconds, or none for ``freshness="static"`` reference data), so an
  earlier result replayed past that age — of a call that returned a value: a failed call has
  none — says it is out of date (:data:`STALE`), the run's
  context says the same in one line naming the tool (:func:`note`), and the tool stays offered
  — the model fetches the value again instead of answering from the old one. Memory is never
  the source of a tool's data; a repeated call is served from an earlier one only within its
  own model step (``tools.bridge.same``) and run (the journal), never across turns.
* **today** — the dates all of these carry mean something only against the day it is, which
  the run's model is told once, in its instructions (:func:`today`: the run's start, to the
  day), where its framework does not say it itself; ``schedule_task`` says the hour too
  (:func:`said`, the one wording of when it is).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any, Final
from zoneinfo import ZoneInfo

from trellis.harness.history import Said, Speaker

#: The run-record fact of when a call returned (UTC, :data:`TIME`), and of how long its value
#: stays current (seconds; absent for a tool whose data is static).
FETCHED: Final = "fetched"
MAX_AGE: Final = "max_age"
#: The line a replayed result past its tool's max age starts with.
STALE: Final = "[out of date: call {tool} again for the current value]"
#: The mark of a live tool's result from an earlier turn of a thread its framework keeps (a
#: graph's checkpointer: no fetch time is kept with it, and it is from before this turn).
EARLIER: Final = (
    "[{tool}'s result from an earlier turn: out of date, {tool}'s values change — call {tool} "
    "again for the current value]"
)
#: What the context says of the tools whose replayed results are out of date.
NOTE: Final = (
    "The values {tools} returned in earlier turns are out of date (older than they stay "
    "current): for a value the question needs, call its tool again; never answer with an "
    "earlier one."
)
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


def said_at(when: datetime, zone: str | None) -> str:
    """When something was said, as a model reads it: the day and the minute in the user's
    ``zone``, named, or in UTC (``chats``: when a message of a conversation was said)."""
    local = when.astimezone(ZoneInfo(zone or "UTC"))
    return f"{local:%a %Y-%m-%d %H:%M} {zone or 'UTC'}"


#: What a question says first in a framework session the conversation keeps: when it was asked
#: (:func:`said_at`), written once with it (``adapters.langgraph``: the session holds each
#: turn's time as it holds the turn).
ASKED_AT: Final = "[asked {at}]\n"
_ASKED_AT: Final = re.compile(r"^\[asked (\w{3} \d{4}-\d{2}-\d{2} \d{2}:\d{2}) ([^\]\n]+)\]\n")


def stamped(text: str, when: datetime, zone: str | None) -> str:
    """``text`` (a question) saying first when it was asked (:data:`ASKED_AT`); one that says
    so already as it is."""
    return text if _ASKED_AT.match(text) else ASKED_AT.format(at=said_at(when, zone)) + text


def unstamped(text: str) -> str:
    """``text`` without the time :func:`stamped` put before it."""
    return _ASKED_AT.sub("", text, count=1)


def asked_when(text: str) -> datetime | None:
    """When a question :func:`stamped` says it was asked (to the minute); ``None``: it does not
    say."""
    found = _ASKED_AT.match(text)
    if found is None:
        return None
    try:
        local = datetime.strptime(found.group(1), "%a %Y-%m-%d %H:%M")
        return local.replace(tzinfo=ZoneInfo(found.group(2)))
    except (ValueError, KeyError):
        return None


def today(runtime: Any) -> str:
    """The day it is, as ``runtime``'s model is told in its instructions: the day its run
    started (``Runtime.started_at``), so every model call of the run reads the same line."""
    return said(runtime.started_at or now(), zone(runtime))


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


def _first(said: float | None, recorded: object) -> float | None:
    if said is not None:
        return said
    return float(recorded) if isinstance(recorded, int | float) else None


def note(tools: Iterable[str]) -> str | None:
    """The context's line for the tools whose replayed results are out of date (``None``:
    none)."""
    named = ", ".join(tools)
    return NOTE.format(tools=named) if named else None


#: The note as a context holds it, whatever tools it names.
_NOTED: Final = re.compile(re.escape(NOTE).replace(re.escape("{tools}"), ".+?"))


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
    "MAX_AGE",
    "NOTE",
    "STALE",
    "TIME",
    "declared_max_age",
    "note",
    "now",
    "out_of_date",
    "parted",
    "said",
    "today",
    "zone",
]
