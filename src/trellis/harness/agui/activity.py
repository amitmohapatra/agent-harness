"""What a run did, grouped as AG-UI's ``ACTIVITY_SNAPSHOT``: one line a chat UI shows
collapsed above the answer — "used 3 tools · ran 1 command" — replaced as each tool call ends.
And each view a run showed (the ``CUSTOM`` event ``render``, ``tools.show``) as an activity of
its own, keyed by the view's id (:func:`view_of`), which a later view of that id replaces.

It is derived from the tool events the stream already carries (each call once, by its id), so
nothing is recorded for it: a run's line counts its calls in every attempt this replica served
(``hub.RunBuffer.activity``), and a reconnect served from agent-runs' event log (another
replica) derives it again from the whole log. Each line shares the number of
the result it follows (``hub.number_of``).
"""

from __future__ import annotations

from typing import Final

from trellis.contracts import RunEvent, RunEventType
from trellis.contracts.views import RENDER_EVENT
from trellis.harness.agui.events import AGUIEvent, AGUIEventType
from trellis.harness.sandbox import EXEC
from trellis.harness.tools.bridge import PAUSED
from trellis.harness.tools.results import EXECUTE

#: The ``activityType`` of the line.
ACTIVITY_TYPE: Final = "tools"
#: The ``activityType`` of a view.
VIEW_TYPE: Final = "view"
#: The tools that run a command: the harness's sandbox, Deep Agents' backend, Claude's shell.
COMMANDS: Final = frozenset({EXEC, EXECUTE, "Bash"})


class Activity:
    """One run's line, as its tool calls end."""

    def __init__(self) -> None:
        #: the calls that ended, by id, and how many of them ran a command
        self.calls: set[str] = set()
        self.commands = 0

    def seen(self, event: RunEvent) -> AGUIEvent | None:
        """The line again after ``event`` when it ends a call not counted yet; else ``None``."""
        call = event.tool_call_id
        if (
            event.type is not RunEventType.TOOL_CALL_RESULT
            or event.data.get("status") == PAUSED  # it ends when the run resumes
            or call is None
            or call in self.calls
        ):
            return None
        self.calls.add(call)
        self.commands += event.data.get("tool") in COMMANDS
        commands, tools = self.commands, len(self.calls) - self.commands
        return AGUIEvent(
            type=AGUIEventType.ACTIVITY_SNAPSHOT,
            timestamp=int(event.timestamp.timestamp() * 1000),
            thread_id=event.thread_id,
            run_id=event.run_id,
            message_id=f"{event.run_id}:activity",
            activity_type=ACTIVITY_TYPE,
            content={"summary": summary(tools, commands), "tools": tools, "commands": commands},
            replace=True,
        )


def summary(tools: int, commands: int) -> str:
    """``used 3 tools · ran 1 command`` (a part with nothing to say left out)."""
    parts = [
        f"{verb} {n} {noun}{'' if n == 1 else 's'}"
        for verb, n, noun in (("used", tools, "tool"), ("ran", commands, "command"))
        if n
    ]
    return " · ".join(parts)


def view_of(event: RunEvent) -> AGUIEvent | None:
    """A view the run showed (the ``CUSTOM`` event ``render``) as AG-UI's own addressable
    activity: an ``ACTIVITY_SNAPSHOT`` whose ``messageId`` is the view's id, replacing what an
    earlier view of that id showed — a later step's, a later turn's of the conversation, an
    action's (``tools.actions``). ``None`` for any other event. Sent beside the ``render``
    event, which a client that reads it keeps."""
    view = event.data.get("view") if event.type is RunEventType.CUSTOM else None
    if event.data.get("name") != RENDER_EVENT or not isinstance(view, dict):
        return None
    if not view.get("view_id"):
        return None
    return AGUIEvent(
        type=AGUIEventType.ACTIVITY_SNAPSHOT,
        timestamp=int(event.timestamp.timestamp() * 1000),
        thread_id=event.thread_id,
        run_id=event.run_id,
        message_id=str(view["view_id"]),
        activity_type=VIEW_TYPE,
        content=view,
        replace=True,
    )
