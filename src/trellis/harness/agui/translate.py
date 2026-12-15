"""From the harness's ``RunEvent`` stream to AG-UI events, one to one.

The contracts already use the AG-UI spellings; what the transport adds is the shape
(camelCase members, ``outcome`` as the protocol's discriminated object), the two events
AG-UI does not have (``CONTEXT_LOADED`` becomes ``CUSTOM``; ``INTERRUPT`` is folded into
``RUN_FINISHED{outcome: {type: "interrupt", interrupts}}``), a view the run shows (the
``CUSTOM`` event ``render``) as AG-UI's own ``ACTIVITY_SNAPSHOT`` keyed by its id, and the
failure outcomes, which AG-UI reports as ``RUN_ERROR`` (a cancellation is its own outcome, not
an error).
"""

from __future__ import annotations

import json
from typing import Any, Final
from urllib.parse import quote

from trellis.contracts.runs import RunEvent, RunEventType, RunOutcome
from trellis.contracts.views import RENDER_EVENT
from trellis.harness.agui.events import (
    AGUIEvent,
    AGUIEventType,
    InterruptEntry,
    Outcome,
    OutcomeType,
)
from trellis.harness.files import EVENT as FILE_EVENT
from trellis.harness.frontend import FRONTEND_TOOL
from trellis.harness.tools.bridge import PAUSED

#: Outcomes an AG-UI client hears as ``RUN_ERROR`` rather than ``RUN_FINISHED``.
FAILURE_OUTCOMES: Final = frozenset({RunOutcome.ERROR, RunOutcome.REJECTED, RunOutcome.TIMEOUT})
#: Harness events ``RUN_FINISHED`` already carries, so a client does not hear them twice.
FOLDED: Final = frozenset({RunEventType.INTERRUPT, RunEventType.RUN_ERROR})
#: The ``activityType`` a view the run shows (a tool's own: ``tools.tool_view``) is carried
#: as: AG-UI's own addressable activity, its name the harness's own, prefixed as the protocol
#: asks of a name it does not define.
VIEW_ACTIVITY: Final = "trellis.view"
#: Harness events an AG-UI client sees as ``CUSTOM`` events of that name.
CUSTOM_EVENTS: Final = {RunEventType.CONTEXT_LOADED: "context_loaded"}
_STEP_EVENTS: Final = frozenset({RunEventType.STEP_STARTED, RunEventType.STEP_FINISHED})
_TEXT_EVENTS: Final = frozenset(
    {
        RunEventType.TEXT_MESSAGE_START,
        RunEventType.TEXT_MESSAGE_CONTENT,
        RunEventType.TEXT_MESSAGE_END,
    }
)
#: What a ``TOOL_CALL_RESULT`` carries beside its ``content``: whether that preview was cut,
#: the call whose whole result the results route serves (``result``), where the whole result is
#: kept, and what the result carries for a screen only (and whether that was cut). In its
#: ``metadata`` under :data:`METADATA_KEY`: AG-UI 1.0's member for extra data on any event
#: (``BaseEvent``); the event's own members are closed (``unevaluatedProperties: false``).
SHOWN_BESIDE: Final = ("truncated", "result", "artifacts", "meta", "meta_truncated")
#: The harness's key in an event's ``metadata`` (``ag-ui`` is the protocol's own).
METADATA_KEY: Final = "trellis"
_TOOL_EVENTS: Final = frozenset(
    {
        RunEventType.TOOL_CALL_START,
        RunEventType.TOOL_CALL_ARGS,
        RunEventType.TOOL_CALL_END,
        RunEventType.TOOL_CALL_RESULT,
    }
)


def translate(event: RunEvent, *, files: str | None = None) -> AGUIEvent | None:
    """The AG-UI event for a harness event; None for events the transport does not carry
    (the harness's own ``INTERRUPT``, which the finish event folds in). ``files``: the path the
    chat surface is mounted at; a ``file`` event then says where the file is fetched
    (``url``)."""
    base: dict[str, Any] = {
        "timestamp": int(event.timestamp.timestamp() * 1000),
        "thread_id": event.thread_id,
        "run_id": event.run_id,
    }
    kind = event.type
    if kind in FOLDED or _paused_result(event):
        return None
    if kind is RunEventType.RUN_FINISHED:
        return _finished(event, base)
    if kind is RunEventType.CUSTOM and (view := _view(event)) is not None:
        return _view_activity(view, base["timestamp"])
    if kind in CUSTOM_EVENTS:
        return AGUIEvent(
            type=AGUIEventType.CUSTOM, name=CUSTOM_EVENTS[kind], value=event.data, **base
        )
    if kind.value not in AGUIEventType.__members__:
        return None
    fields: dict[str, Any] = {"type": AGUIEventType(kind.value), **base, **_members(event)}
    if files is not None and fields.get("name") == FILE_EVENT:
        fields["value"] = _fetched_at(files, event.run_id, fields["value"])
    return AGUIEvent(**fields)


def _view(event: RunEvent) -> dict[str, Any] | None:
    """The view a ``render`` event carries (``tools.tool_view``); ``None`` for any other event, or
    a ``render`` with no view that names its id (sent as the ``CUSTOM`` event it is)."""
    view = event.data.get("view")
    if event.data.get("name") != RENDER_EVENT or not isinstance(view, dict):
        return None
    return view if view.get("view_id") else None


def _view_activity(view: dict[str, Any], timestamp: int) -> AGUIEvent:
    """A view as AG-UI's ``ACTIVITY_SNAPSHOT``: its ``messageId`` the view's id, so a later
    view of that id (a later step's, a later turn's, an action's) replaces it on screen. No
    thread or run: the 1.0 schema allows neither on an activity."""
    return AGUIEvent(
        type=AGUIEventType.ACTIVITY_SNAPSHOT,
        timestamp=timestamp,
        message_id=str(view["view_id"]),
        activity_type=VIEW_ACTIVITY,
        content=view,
        replace=True,
    )


def file_url(files: str, run_id: str, name: str) -> str:
    """Where the surface mounted at ``files`` serves the file ``name`` run ``run_id`` kept."""
    return f"{files}/runs/{quote(run_id, safe='')}/files/{quote(name, safe='')}"


def _fetched_at(files: str, run_id: str, value: dict[str, Any]) -> dict[str, Any]:
    """A ``file`` event's value with the link its file is fetched at, for a client to show it
    (an image) or offer it to save."""
    name = value.get("file")
    return {**value, "url": file_url(files, run_id, name)} if isinstance(name, str) else value


def _paused_result(event: RunEvent) -> bool:
    """A call that paused the run has no result yet (a front end runs it now, or a person is
    asked): its ``TOOL_CALL_RESULT`` comes when the run resumes."""
    return event.type is RunEventType.TOOL_CALL_RESULT and event.data.get("status") == PAUSED


def _members(event: RunEvent) -> dict[str, Any]:
    """The members a type carries besides the run and thread."""
    kind, data = event.type, dict(event.data)
    if kind in _STEP_EVENTS:
        return {"step_name": event.step}
    if kind in _TEXT_EVENTS:
        return _text_members(event, data)
    if kind in _TOOL_EVENTS:
        return _tool_members(event, data)
    return _state_members(kind, data)


def _text_members(event: RunEvent, data: dict[str, Any]) -> dict[str, Any]:
    members: dict[str, Any] = {"message_id": event.message_id}
    if event.type is RunEventType.TEXT_MESSAGE_START:
        members["role"] = data.get("role", "assistant")
    if event.type is RunEventType.TEXT_MESSAGE_CONTENT:
        members["delta"] = data.get("delta", "")
    return members


def _tool_members(event: RunEvent, data: dict[str, Any]) -> dict[str, Any]:
    members: dict[str, Any] = {"tool_call_id": event.tool_call_id}
    if event.type is RunEventType.TOOL_CALL_START:
        members["tool_call_name"] = data.get("tool")
        members["parent_message_id"] = event.message_id
    elif event.type is RunEventType.TOOL_CALL_ARGS:
        members["delta"] = _json(data.get("args", {}))
    elif event.type is RunEventType.TOOL_CALL_RESULT:
        members["message_id"] = event.message_id or f"result_{event.tool_call_id}"
        members["content"] = _json(data.get("output"))
        members["role"] = "tool"
        beside = {k: data[k] for k in SHOWN_BESIDE if k in data}
        if beside:
            members["metadata"] = {METADATA_KEY: beside}
    return members


def _state_members(kind: RunEventType, data: dict[str, Any]) -> dict[str, Any]:
    if kind is RunEventType.STATE_SNAPSHOT:
        return {"snapshot": data.get("snapshot", data)}
    if kind is RunEventType.STATE_DELTA:
        return {"delta": data.get("delta", [])}
    if kind is RunEventType.MESSAGES_SNAPSHOT:
        return {"messages": data.get("messages", [])}
    if kind is RunEventType.RAW:
        return {"event": data.get("event", data), "source": data.get("source")}
    if kind is RunEventType.CUSTOM:
        return {
            "name": data.get("name", "custom"),
            "value": {k: v for k, v in data.items() if k != "name"},
        }
    return {}


def _finished(event: RunEvent, base: dict[str, Any]) -> AGUIEvent:
    outcome = event.outcome or RunOutcome.SUCCESS
    if outcome in FAILURE_OUTCOMES:
        error = event.error
        return AGUIEvent(
            type=AGUIEventType.RUN_ERROR,
            message=error.message if error else outcome.value,
            code=str(error.code) if error else outcome.value.upper(),
            **base,
        )
    if outcome is RunOutcome.CANCELLED:
        return AGUIEvent(
            type=AGUIEventType.RUN_FINISHED, outcome=Outcome(type=OutcomeType.CANCELLED), **base
        )
    if outcome is RunOutcome.INTERRUPT:
        return AGUIEvent(
            type=AGUIEventType.RUN_FINISHED,
            outcome=Outcome(
                type=OutcomeType.INTERRUPT,
                interrupts=[interrupt_entry(event.data.get("interrupt") or {})],
            ),
            **base,
        )
    # cut by its budget: said beside the protocol's own outcome, as every extra is
    partial = {METADATA_KEY: {"outcome": outcome.value}} if outcome is RunOutcome.PARTIAL else None
    return AGUIEvent(
        type=AGUIEventType.RUN_FINISHED,
        outcome=Outcome(type=OutcomeType.SUCCESS),
        result=event.data.get("result"),
        metadata=partial,
        **base,
    )


#: What of an interrupt an AG-UI client gets under ``metadata``: the control and the
#: options, several picks, the form's widget hints, the asker's own screen and its data, the
#: data shown (inline or by reference), the call under approval, and whose it is by when.
SHOWN: Final = (
    "ui",
    "options",
    "multiple",
    "ui_schema",
    "component",
    "props",
    "payload",
    "payload_ref",
    "tool_call",
    "assignee",
    "deadline",
)


def interrupt_entry(raw: dict[str, Any]) -> InterruptEntry:
    """A contracts ``Interrupt`` (as ``awaiting()`` spells it) as the protocol's entry: the
    reason lower-cased (``frontend_tool`` for a call the front end runs), the question as the
    message, ``expects`` as the response schema, the tool call's id, and the rest under
    ``metadata`` — what a client renders, as it is (:data:`SHOWN`)."""
    call = raw.get("tool_call") or {}
    metadata = {k: raw[k] for k in SHOWN if raw.get(k) not in (None, [], False)}
    frontend = FRONTEND_TOOL in (raw.get("payload") or {})
    return InterruptEntry(
        id=str(raw.get("interrupt_id")),
        reason=FRONTEND_TOOL if frontend else str(raw.get("reason", "QUESTION")).lower(),
        message=raw.get("question"),
        tool_call_id=call.get("idempotency_key") if isinstance(call, dict) else None,
        response_schema=raw.get("expects"),
        metadata=metadata or None,
    )


def _json(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)
