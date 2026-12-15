"""The AG-UI vocabulary, spelled as the protocol spells it (camelCase on the wire; the
schemas are ``ag-ui-protocol/ag-ui`` ``sdks/typescript/packages/core/src/generated/schemas.ts``)."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

from trellis.contracts import InterruptDecision, InterruptRemember


class AGUIEventType(StrEnum):
    TEXT_MESSAGE_START = "TEXT_MESSAGE_START"
    TEXT_MESSAGE_CONTENT = "TEXT_MESSAGE_CONTENT"
    TEXT_MESSAGE_END = "TEXT_MESSAGE_END"
    TOOL_CALL_START = "TOOL_CALL_START"
    TOOL_CALL_ARGS = "TOOL_CALL_ARGS"
    TOOL_CALL_END = "TOOL_CALL_END"
    TOOL_CALL_RESULT = "TOOL_CALL_RESULT"
    STATE_SNAPSHOT = "STATE_SNAPSHOT"
    STATE_DELTA = "STATE_DELTA"
    MESSAGES_SNAPSHOT = "MESSAGES_SNAPSHOT"
    RAW = "RAW"
    CUSTOM = "CUSTOM"
    RUN_STARTED = "RUN_STARTED"
    RUN_FINISHED = "RUN_FINISHED"
    RUN_ERROR = "RUN_ERROR"
    STEP_STARTED = "STEP_STARTED"
    STEP_FINISHED = "STEP_FINISHED"
    ACTIVITY_SNAPSHOT = "ACTIVITY_SNAPSHOT"


class OutcomeType(StrEnum):
    """``RunFinished.outcome.type``: the three endings the protocol knows."""

    SUCCESS = "success"
    INTERRUPT = "interrupt"
    CANCELLED = "cancelled"


class Role(StrEnum):
    """``Message.role``: who said a message of the thread."""

    DEVELOPER = "developer"
    SYSTEM = "system"
    ASSISTANT = "assistant"
    USER = "user"
    TOOL = "tool"
    ACTIVITY = "activity"
    REASONING = "reasoning"


class ResumeStatus(StrEnum):
    """``ResumeEntry.status``: the interrupt was answered, or the run is abandoned."""

    RESOLVED = "resolved"
    CANCELLED = "cancelled"


class _Wire(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="allow")


class InterruptEntry(_Wire):
    """One entry of ``RunFinished.outcome.interrupts``."""

    id: str
    reason: str
    message: str | None = None
    tool_call_id: str | None = None
    response_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class Outcome(_Wire):
    """``RunFinished.outcome``: a discriminated object, never a bare string."""

    type: OutcomeType
    interrupts: list[InterruptEntry] | None = None
    pending_tool_call_ids: list[str] | None = None
    #: The run's own ending where the protocol's ``type`` does not name it: ``partial``, a
    #: ``success`` whose answer came when the run's budget was spent (the ``budget`` warning
    #: says which limit).
    run_outcome: str | None = None


class AGUIEvent(_Wire):
    """One event on the wire. Only the members a type uses are set."""

    type: AGUIEventType
    timestamp: int | None = None
    thread_id: str | None = None
    run_id: str | None = None
    step_name: str | None = None
    message_id: str | None = None
    role: str | None = None
    delta: Any = None
    tool_call_id: str | None = None
    tool_call_name: str | None = None
    parent_message_id: str | None = None
    #: a tool result's text; an activity's object
    content: Any = None
    activity_type: str | None = None
    replace: bool | None = None
    snapshot: Any = None
    messages: list[dict[str, Any]] | None = None
    name: str | None = None
    value: Any = None
    event: Any = None
    source: str | None = None
    outcome: Outcome | None = None
    result: Any = None
    message: str | None = None
    code: str | None = None
    #: extra data on the event (``BaseEvent.metadata``), open by key
    metadata: dict[str, Any] | None = None

    def wire(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True, exclude_none=True)


class TextPart(_Wire):
    """``TextPart``: text of a message."""

    type: Literal["text"] = "text"
    text: str


class PartSource(_Wire):
    """``PartSource``: where a media part's bytes are — inline (``data``), at a URL (``url``),
    or already with the provider, named by the handle it issued (``file``: here, a document id
    of the memory service)."""

    type: Literal["data", "url", "file"]
    value: str
    mime_type: str | None = None
    provider: str | None = None


class MediaPart(_Wire):
    """``ImagePart``, ``AudioPart``, ``VideoPart``, ``DocumentPart``: a file of a message."""

    type: Literal["image", "audio", "video", "document"]
    id: str | None = None
    source: PartSource


ContentPart = Annotated[TextPart | MediaPart, Field(discriminator="type")]


class InputMessage(_Wire):
    """A message of the thread: its content a text, or parts (AG-UI 1.0 ``ContentPart`` items).
    A ``tool`` message carries the result of the tool call ``toolCallId`` (``error``: why it
    failed)."""

    id: str | None = None
    role: Role
    content: str | list[ContentPart] | None = None
    tool_call_id: str | None = None
    error: str | None = None

    def text(self) -> str | None:
        """The message's text: the content, or its text parts joined (``None``: none)."""
        if not isinstance(self.content, list):
            return self.content or None
        return "\n".join(p.text for p in self.content if isinstance(p, TextPart)) or None

    def attached(self) -> list[str]:
        """The document ids its file parts name (a ``file`` source: a document of the memory
        service, uploaded before). A part with its bytes inline or at a URL is refused
        (``ValueError``): the surface uploads nothing and fetches nothing."""
        parts = self.content if isinstance(self.content, list) else []
        ids: list[str] = []
        for part in parts:
            if not isinstance(part, MediaPart):
                continue
            if part.source.type != "file":
                raise ValueError(
                    f"a {part.type} part is attached by its document id (source type file): "
                    "upload the file to the memory service first (POST /v1/documents, or "
                    f"h.add_document), not as a {part.source.type} source"
                )
            ids.append(part.source.value)
        return ids


class Resume(_Wire):
    """``ResumeEntry``: the answer to an interrupt of an earlier run on the same thread.
    ``payload`` is the answer (a question's value; ``true``/``false`` or edited arguments for
    an approval); ``decision`` is the harness's optional extension naming the contracts
    decision outright. The reviewer is the authenticated caller, so no field for it."""

    interrupt_id: str
    status: ResumeStatus = ResumeStatus.RESOLVED
    payload: Any = None
    metadata: dict[str, Any] | None = None
    decision: InterruptDecision | None = Field(
        default=None,
        description="the contracts decision outright (any case): answer, approve, reject, "
        "edit or cancel",
    )
    comment: str | None = Field(
        default=None, max_length=4000, description="the reviewer's remark on the decision"
    )
    remember: InterruptRemember = Field(
        default="once",
        description="run: an approval of a tool call approves that tool's later calls in this "
        "conversation without asking; always (with a memory service): in every conversation "
        "of the user, until revoked; never for an irreversible tool",
    )

    @field_validator("decision", mode="before")
    @classmethod
    def _any_case(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value


class ActionInput(_Wire):
    """The body of a shown view's action (``POST {path}/runs/{run}/views/{view}/actions/
    {name}``): what the event carries (the row clicked, the box ticked...), which fills the
    action's argument template (``{{row.region}}``)."""

    event: dict[str, Any] = Field(default_factory=dict)


class CallInput(_Wire):
    """The body of an event on what a tool call put on the screen (``POST {path}/runs/{run}/
    calls/{call}/actions/{tool}``): the arguments the front end calls the tool with."""

    args: dict[str, Any] = Field(default_factory=dict)


class FrontendTool(_Wire):
    """``Tool``: a tool the front end runs, which the model may call (``parameters``: its
    arguments' JSON Schema)."""

    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str = ""
    parameters: dict[str, Any] | None = None


class ContextEntry(_Wire):
    """``Context``: a named piece of what the front end shows, for the run."""

    description: str
    value: str


#: What ``forwardedProps.mode`` may say: what the message does while another run of the thread
#: works (``conversation.Mode``).
ModeName = Literal["queue", "interrupt", "steer"]


class Forwarded(_Wire):
    """``forwardedProps`` as the harness reads them: ``mode`` and ``timezone`` (the person's
    IANA zone, e.g. the browser's ``Intl.DateTimeFormat().resolvedOptions().timeZone``). The
    rest is the client's own."""

    mode: ModeName = "queue"
    timezone: str | None = None


class RunAgentInput(_Wire):
    """``RunAgentInput`` as the protocol defines it. ``runId`` is echoed on every event of the
    run; without one the harness names the run itself."""

    thread_id: str
    run_id: str | None = None
    parent_run_id: str | None = None
    messages: list[InputMessage] = Field(default_factory=list)
    tools: list[FrontendTool] = Field(default_factory=list)
    context: list[ContextEntry] = Field(default_factory=list)
    state: Any = None
    forwarded_props: Any = None
    resume: list[Resume] = Field(default_factory=list)

    @property
    def forwarded(self) -> Forwarded:
        """What of ``forwardedProps`` the harness reads (``ValueError``: a mode it does not
        know)."""
        props = self.forwarded_props if isinstance(self.forwarded_props, dict) else {}
        return Forwarded.model_validate(props)

    def tool_result(self) -> InputMessage | None:
        """The front end's result of a tool call, when the thread's latest message is one."""
        last = self.messages[-1] if self.messages else None
        return last if last is not None and last.role is Role.TOOL and last.tool_call_id else None

    def latest_user(self) -> InputMessage | None:
        """The latest user message that says or attaches something."""
        for message in reversed(self.messages):
            if message.role is Role.USER and message.content:
                return message
        return None

    def latest_user_text(self) -> str | None:
        latest = self.latest_user()
        return latest.text() if latest is not None else None
