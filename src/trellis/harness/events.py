"""A run's event stream: numbered ``RunEvent``s, delivered to whoever is listening.

Nothing is built when nobody listens (``run()`` without a stream costs a length check per
event); only a warning's code and message are kept all the same (:attr:`RunEvents.warned`:
what ``list_runs`` says a run at work warned of). Delivery is synchronous and non-blocking: a
listener is a callable that enqueues.

Two kinds of listeners: the people watching (``listen``: a stream, a surface) and the run's
log (``record``: agent-runs' event log, ``runlog.py``), which must have an attempt's last events
before the run store records the pause or the ending — it takes nothing after. So the pipeline
holds the watchers' copies of those last events (:meth:`~RunEvents.settle`), has the log
write them, records the ending, and only then releases them: whoever reads
``RUN_FINISHED`` finds the run already paused or ended.

Events carry values as they are: what tools were called with, a preview of what they returned
(cut, not masked), the data of custom events, the answer. What a user is shown passes the
``on_output`` hooks at the edge that shows it (``agent.stream``, ``agent.events``, AG-UI), so
a team masks its own personal data there; A2A and the run's log get the events as they are.
Traces mask credentials (``redaction.py``).
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Final, Protocol, TypeVar

from trellis.contracts import (
    AgentError,
    AgentExecutionContext,
    Interrupt,
    RunEvent,
    RunEventType,
    RunOutcome,
)
from trellis.harness import telemetry

Listener = Callable[[RunEvent], None]
_Written = TypeVar("_Written")


class Sink(Protocol):
    """The run's log (``runlog.RunLog``): every event at once, closed once the attempt's last
    events are in."""

    def __call__(self, event: RunEvent) -> None: ...

    async def close(self) -> None: ...


#: The ``CUSTOM`` event name a degraded side effect (a failed memory write...) is reported as.
WARNING: Final = "warning"
#: The ``CUSTOM`` event name of a write-tier tool call, announced to the people watching.
NOTICE: Final = "tool_notice"
#: The ``CUSTOM`` event name of what a framework's agent writes to its own stream for its
#: caller (LangGraph's ``custom`` stream mode: ``get_stream_writer()``), its ``value`` the write.
STREAMED: Final = "custom"
#: The ``CUSTOM`` event name of ``trellis.current().log(...)``.
LOG: Final = "log"
#: The ``CUSTOM`` event name of a shell command's audit record (the isolation layer's
#: ``sandbox_command``): also put on the tool call's span (``telemetry.command``).
COMMAND: Final = "sandbox_command"
#: The ``CUSTOM`` event name of a person's decision the run goes on with: at the start of the
#: attempt that continues after it (``decision``, ``reviewer``, ``comment``, ``remember``), and
#: for a call approved without asking because a reviewer approved its tool for the rest of the
#: run (``tool``, ``remembered: true``). Every other call the harness decides has its entry too:
#: one approved in its framework's own gate (``framework: true``), one skipped in an
#: unattended run (``REJECT``, ``unattended: true``), one its risk and the rules let run without
#: asking or announcing — a read — (``side_effects``), and a call of the graph's own state its
#: hooks let through (``state: true``); a write let run announced has its ``tool_notice``.
DECISION: Final = "decision"
#: How much of a tool result rides on the event stream.
PREVIEW_CHARS: Final = 2000


#: The most decisions a run's journal holds (each a short event's fields).
DECISIONS_KEPT: Final = 500


def kept_decision(decisions: list[dict[str, Any]], data: Mapping[str, Any]) -> None:
    """A ``decision`` event's fields, kept in the run's journal (``Journal.decisions``, what
    ``trail.py`` keeps of the run past its end): one the attempt says again (a replayed call)
    is kept once, and no more than :data:`DECISIONS_KEPT`."""
    entry = dict(data)
    if len(decisions) < DECISIONS_KEPT and entry not in decisions:
        decisions.append(entry)


class RunEvents:
    """One attempt's emitter. ``sequence`` is per attempt, as the contract orders it."""

    __slots__ = (
        "_held",
        "_listeners",
        "_sinks",
        "attempt",
        "context",
        "decided",
        "sequence",
        "trace_run",
        "unsent",
        "warned",
        "written",
    )

    def __init__(self, context: AgentExecutionContext, attempt: int = 1) -> None:
        self.context = context
        self.attempt = attempt
        self.sequence = 0
        #: the run whose trace the attempt's spans are in (a sub-agent's: its parent's)
        self.trace_run: str | None = None
        self._listeners: list[Listener] = []
        self._sinks: list[Sink] = []
        self._held: list[RunEvent] | None = None
        #: the run's events not in its log yet (``runlog.RunLog.unsent``, set where agent-runs
        #: keeps the log): a progress save sends them with its checkpoint, in one transaction
        self.unsent: Callable[[], list[RunEvent]] | None = None
        #: the run's journal's decisions (``Journal.decisions``), where each ``decision`` event
        #: is kept too, watched or not (:func:`kept_decision`)
        self.decided: list[dict[str, Any]] | None = None
        #: what the attempt warned of so far, the latest message of each kind (its code), kept
        #: whether or not anyone listens: what ``list_runs`` says of a run at work here
        self.warned: dict[str, str] = {}
        #: the attempt's pause or end is written (:meth:`settle`): what follows it is finished
        #: even when the attempt is cancelled then (``pipeline._to_its_end``)
        self.written = False

    def listen(self, listener: Listener) -> None:
        """Someone watching: every event from now on."""
        self._listeners.append(listener)

    def record(self, sink: Sink) -> None:
        """The run's log: every event from now on, at once, even while the watchers' copies
        are held."""
        self._sinks.append(sink)

    @property
    def quiet(self) -> bool:
        """Nobody listens: no event is built."""
        return not self._listeners and not self._sinks

    def hold(self) -> None:
        """Keep the watchers' copies of the events from now on until :meth:`release`."""
        self._held = []

    def release(self, *, deliver: bool = True) -> None:
        """Hand the watchers what was held (``deliver=False``: drop it — the ending it
        announced was not recorded), and deliver at once again."""
        held, self._held = self._held or [], None
        for event in held if deliver else ():
            for listener in self._listeners:
                listener(event)

    async def settle(
        self, last: Callable[[], None], write: Callable[[], Awaitable[_Written]]
    ) -> _Written:
        """An attempt's end: emit its ``last`` events, have the run's log take them, then
        ``write`` the pause or the ending to the run store; the watchers get those events once
        it is written (none, when the write raises)."""
        self.hold()
        try:
            last()
            for sink in self._sinks:
                await sink.close()
            written = await write()
        except BaseException:
            self.release(deliver=False)
            raise
        self.written = True
        self.release()
        return written

    def emit(self, type: RunEventType, **fields: Any) -> None:
        if self.quiet:
            return
        event = RunEvent.of(self.context, type, self.sequence, attempt=self.attempt, **fields)
        self.sequence += 1
        for sink in self._sinks:
            sink(event)
        if self._held is not None:
            self._held.append(event)
            return
        for listener in self._listeners:
            listener(event)

    # ------------------------------------------------------------------ the vocabulary
    def text(self, type: RunEventType, message_id: str, delta: str | None = None) -> None:
        data: dict[str, Any] = {"role": "assistant"}
        if delta is not None:
            data["delta"] = delta
        self.emit(type, message_id=message_id, data=data)

    def tool(
        self, type: RunEventType, tool_call_id: str, message_id: str | None = None, **data: Any
    ) -> None:
        """A step of a tool call: its ``args`` and ``output``, the output a preview (marked
        ``truncated`` when cut); its result's ``message_id`` the one the result keeps
        (``conversation.result_id``)."""
        if self.quiet:
            return
        if "output" in data:
            whole = data["output"]
            data["output"] = preview(whole)
            if data["output"] is not whole:
                data["truncated"] = True
        self.emit(type, tool_call_id=tool_call_id, message_id=message_id, data=data)

    def custom(self, name: str, **data: Any) -> None:
        if name == COMMAND:  # a command's audit record: on the tool call's span too
            telemetry.command(data)
        if name == DECISION and self.decided is not None:
            kept_decision(self.decided, data)
        if not self.quiet:
            self.emit(RunEventType.CUSTOM, data={"name": name, **data})

    def helper(self, phase: str, **data: Any) -> None:
        """A child run's step on the live task tree (``admission.py``), the ``CUSTOM`` event
        ``helper_<phase>``: waiting for a slot (``queued``), working (``started``) and ended
        (``finished``: its status, seconds, tokens and cost) — every engine's (a sub-agent's
        call, a framework's own helper)."""
        self.custom(f"helper_{phase}", **data)

    def warning(self, code: str, message: str) -> None:
        self.warned[code] = message
        self.custom(WARNING, code=code, message=message)

    def finished(
        self,
        outcome: RunOutcome,
        *,
        error: AgentError | None = None,
        interrupt: Interrupt | None = None,
        **data: Any,
    ) -> None:
        if interrupt is not None:
            data["interrupt"] = interrupt.awaiting()
        self.emit(RunEventType.RUN_FINISHED, outcome=outcome, error=error, data=data)


def preview(output: Any) -> Any:
    """A tool result as the stream carries it: a short one as it is (the same object); a longer
    text its first :data:`PREVIEW_CHARS` characters; a longer dict or list a copy cut to that
    many characters of JSON at element boundaries (:func:`_fit`). The run's trajectory keeps
    the same (``Journal``)."""
    if output is None or isinstance(output, bool | int | float):
        return output
    if isinstance(output, dict | list):
        with contextlib.suppress(TypeError, ValueError):  # not JSON (a key not text): its text
            return _structured(output)
    text = output if isinstance(output, str) else repr(output)
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "…"


def _structured(output: dict[Any, Any] | list[Any]) -> Any:
    """A dict or list as it is when short (its repr, as before, or its JSON), else cut."""
    if len(repr(output)) <= PREVIEW_CHARS or _size(output) <= PREVIEW_CHARS:
        return output
    return _fit(output, PREVIEW_CHARS)


def _size(value: Any) -> int:
    """How many characters of JSON ``value`` is."""
    return len(json.dumps(value, default=str))


def _fit(value: Any, room: int) -> Any:
    """``value`` in at most ``room`` characters of JSON: a dict's or list's leading entries
    that fit whole, then the next one cut to the room left (a text with "…"); a value that
    cannot be cut (a number) and does not fit is ``None``."""
    if isinstance(value, str):
        return value[: max(room - 8, 0)] + "…"  # its quotes and the "…" (six characters as JSON)
    if not isinstance(value, dict | list):
        return None
    keyed = isinstance(value, dict)
    entries = list(value.items()) if keyed else list(enumerate(value))
    kept: list[tuple[Any, Any]] = []
    used = 2  # the brackets
    for key, item in entries:  # pragma: no branch - a value is cut only when some entry is over
        label = _size(str(key)) + 2 if keyed else 0  # '"key": '
        cost = label + (2 if kept else 0)  # ', ' before every entry but the first
        whole = cost + _size(item)
        if used + whole <= room:
            kept.append((key, item))
            used += whole
            continue
        cut = _fit(item, room - used - cost)
        if cut is not None and used + cost + _size(cut) <= room:
            kept.append((key, cut))
        break
    return dict(kept) if keyed else [item for _, item in kept]
