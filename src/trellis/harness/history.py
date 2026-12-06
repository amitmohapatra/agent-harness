"""Who owns a conversation's history across runs: one policy for every adapter.

A framework that keeps a conversation keeps it in a *thread store* — a LangGraph checkpointer,
an OpenAI Agents session, a conversation on OpenAI's servers. The memory service keeps it too:
its thread, given back as the *window* of the pushed context. One of the two owns it, never
both, and :func:`owner` says which:

* ``Owner.FRAMEWORK`` — the framework was given a durable store (it survives a worker restart,
  and a replica elsewhere reads it): memory's window is left out;
* ``Owner.MEMORY`` — the framework keeps no store, or one kept in this process's memory only
  (:data:`IN_RAM`), lost on a restart, or its store is memory's own thread
  (:data:`MEMORY_THREAD`: an OpenAI Agents run's session): memory owns the history, and each
  run's turns are written before it returns. A store kept in RAM is said once per agent and
  store type.

A store of a type :data:`IN_RAM` does not name is taken as durable: the harness cannot see
where an unknown store keeps its data, and a team that brings one (``PostgresSaver``, a Redis
session) chose it for that.

When memory owns it, the history travels as messages:

* :class:`Said` — one message; :class:`Called` — one tool call an assistant message made;
* :func:`from_window` — the memory service's window (``window_format="messages"``) as
  messages, which each adapter turns into its framework's own (``prepare_input(history=)``);
* :func:`recorded` — a message as the memory service stores it, and :func:`said_of` back
  from that stored form (the write spool keeps it, a restart replays it); the run-record
  facts a message carries (``Said.facts``: a tool result's status, seconds and sources, the
  turn's last message the run's) go with it under ``custom_metadata`` (:data:`RUN_RECORD`),
  which the service's steps list of the turn shows.

When memory owns a conversation's history and the framework keeps no store at all, the run's
window is the thread's recent messages as these (a store kept in RAM replays the thread itself
while the process lives, so there the window comes as the context's text, never twice), and
the run's own messages — its question,
its tool calls and their results, its answer — are written back before the run returns, so
the next turn's window holds them wherever it runs (:meth:`Agent.recorded_run`).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Final

from trellis.harness.bounded import SAID_ONCE
from trellis.memory.models import WindowMessage

#: A run's context as it is sent in the user's own message, before the question: marked off, so
#: the message after it reads as the question, not one more note (:func:`marked`).
_MARKED: Final = (
    "<{tag}>\n{holds} for this message (background; not the user's message, which follows):"
    "\n\n{{context}}\n</{tag}>"
)
#: The context marked off with memory on: memory's, and what the run notes besides.
ASKED_WITH: Final = _MARKED.format(tag="memory_context", holds="What memory holds")
#: The context marked off with memory off: only what the run itself notes (the conversation's
#: turns, what still waits, how old a result is), none of it memory's.
NOTED_WITH: Final = _MARKED.format(tag="context", holds="What is known")
#: How a context marked off begins, either way (a message already sent with one starts so).
MARKED_HEADS: Final = tuple(w.partition("{context}")[0] for w in (ASKED_WITH, NOTED_WITH))
#: A context marked off, either way, where a text holds one (what a reader of the user's own
#: words leaves out: a scripted model's, a benchmark's).
MARKED_OFF: Final = re.compile(
    "|".join(f"<{t}>.*?</{t}>" for t in (w[1 : w.index(">")] for w in (ASKED_WITH, NOTED_WITH))),
    re.DOTALL,
)


def marked(context: str, *, memory: bool) -> str:
    """``context`` marked off ahead of the user's message (a ``create_agent`` graph's,
    ``middleware.with_question``; an OpenAI agent's turn; an ACP agent's prompt): as
    :data:`ASKED_WITH` when the run has memory, else as :data:`NOTED_WITH`, which does not call
    it memory's."""
    return (ASKED_WITH if memory else NOTED_WITH).format(context=context)


log = logging.getLogger("trellis.harness")


#: The path of SQLite's in-memory database.
SQLITE_IN_MEMORY: Final = ":memory:"


class Owner(StrEnum):
    """Who keeps a conversation's history across runs."""

    FRAMEWORK = "framework"
    MEMORY = "memory"


def _always(store: Any) -> bool:
    return True


def _sqlite_in_memory(store: Any) -> bool:
    return str(getattr(store, "db_path", "")) == SQLITE_IN_MEMORY


#: The stores known to keep a thread in the process's memory only, by their type's qualified
#: name (a subclass matches too), each with what makes an instance one.
IN_RAM: Final[Mapping[str, Callable[[Any], bool]]] = {
    "langgraph.checkpoint.memory.InMemorySaver": _always,
    "agents.memory.sqlite_session.SQLiteSession": _sqlite_in_memory,
    "claude_agent_sdk._internal.session_store.InMemorySessionStore": _always,
}


class MemoryThread:
    """The thread store that is the memory service's own thread, which the framework reads
    through a slot of its own (an OpenAI Agents run's ``bridges.session.MemorySession``):
    memory owns the history, and its window is not pushed again."""


#: The one :class:`MemoryThread`: what an adapter's ``thread_store`` names.
MEMORY_THREAD: Final = MemoryThread()


def in_ram(store: Any) -> bool:
    """Whether ``store`` keeps what it holds in the process's memory only (:data:`IN_RAM`)."""
    for kind in type(store).__mro__:
        check = IN_RAM.get(f"{kind.__module__}.{kind.__qualname__}")
        if check is not None:
            return check(store)
    return False


def owner(store: Any | None, *, agent_id: str) -> Owner:
    """Who owns the history, given the thread ``store`` the framework keeps (``None``: none)."""
    if store is None or store is MEMORY_THREAD:
        return Owner.MEMORY
    if in_ram(store):
        _said_in_ram(agent_id, type(store).__name__)
        return Owner.MEMORY
    return Owner.FRAMEWORK


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent and store type, of the most recent
def _said_in_ram(agent_id: str, store: str) -> None:
    log.warning(
        "the framework's thread store keeps the conversation in this process's memory only, "
        "lost when the worker restarts: memory's window keeps the history instead; give it a "
        "durable store (a LangGraph PostgresSaver, a SQLiteSession on a file) to keep it there",
        extra={"agent_id": agent_id, "store": store},
    )


class Speaker(StrEnum):
    """Who said a message, as the frameworks name them."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM = "system"


@dataclass(frozen=True, slots=True)
class Called:
    """A tool call an assistant message made: its id (the result names it), the tool and its
    arguments."""

    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Said:
    """One message: an assistant's carries the tool calls it made (``tool_calls``), a tool's
    the call it answers (``tool_call_id``)."""

    role: Speaker
    content: str
    tool_calls: tuple[Called, ...] = ()
    tool_call_id: str | None = None
    #: what the run's record says of this message (:data:`RUN_RECORD`), when it says anything
    facts: Mapping[str, Any] | None = None
    #: the harness's id of the message (``conversation.message_id``): the same wherever the
    #: message is seen — the AG-UI stream, the memory service's thread, an attempt after a
    #: resume — ``None`` until the run's transcript names it (``conversation.identified``)
    id: str | None = None
    #: a user-role message the harness added, which the user did not type (a background
    #: task's update): its notification metadata — langchain-core's ``NotificationMetadata``,
    #: ``{"source", "data"}`` — kept with it wherever it goes (:data:`NOTIFICATION`)
    notified: Mapping[str, Any] | None = None
    #: a user-role message an agent wrote, not the person: a sub-agent's question (the hand-off
    #: of the agent above it). The memory service keeps it as an agent's message
    #: (:data:`DELEGATED`), never the person's words, and no window replays it
    delegated: bool = False
    #: a user-role message the person did not type, by who put it together (the memory
    #: service's ``origin``): ``"schedule"`` (a scheduled run's task, with nobody present) or
    #: ``"app"``; ``None``: the person's own. Only the person's own becomes their memory
    origin: str | None = None


#: The memory service's role of each speaker, and the reverse.
MEMORY_ROLES: Final[Mapping[Speaker, str]] = {
    Speaker.USER: "USER",
    Speaker.ASSISTANT: "ASSISTANT",
    Speaker.TOOL: "TOOL",
    Speaker.SYSTEM: "SYSTEM",
}
SPEAKERS: Final[Mapping[str, Speaker]] = {role: speaker for speaker, role in MEMORY_ROLES.items()}
#: The memory service's role of a user-role message an agent wrote (``Said.delegated``): one
#: of the roles the service never forms the person's memories from, and a window leaves out.
DELEGATED: Final = "AGENT"
#: The kind the memory service keeps a tool result as: not chat, but replayed with its call.
INTERNAL: Final = "INTERNAL"
#: The ``custom_metadata`` key the memory service reads a message's run-record facts under.
RUN_RECORD: Final = "run_record"
#: The ``custom_metadata`` key a stored message keeps its harness id under (``Said.id``).
MESSAGE_ID: Final = "message_id"
#: The run-record key a message the user did not type keeps its notification metadata under
#: (``Said.notified``): in the run record, which the service gives back with the window, so a
#: replayed notification is one again, never the user's words. Kept as its JSON text: the
#: service's ``custom_metadata`` nests two levels at most, and ``{"source", "data": {...}}``
#: under the run record is four.
NOTIFICATION: Final = "notification"
#: The memory service's origin of a user-role message an application put together.
APP: Final = "app"
#: ... and of a scheduled run's task.
SCHEDULE: Final = "schedule"


def from_window(messages: Sequence[WindowMessage]) -> list[Said]:
    """The memory service's window as messages, in its order, each with the run record the
    service keeps of it (``Said.facts``), the harness's id its run record names (a chat
    message's: :func:`recorded`) and — a notification — its notification metadata; a role the
    window does not replay is left out."""
    out: list[Said] = []
    for m in [m for m in messages if m.role in SPEAKERS]:
        facts, named = _named(getattr(m, RUN_RECORD, None))
        out.append(
            _noted(
                Said(
                    role=SPEAKERS[m.role],
                    content=m.text,
                    tool_calls=tuple(Called(c.id, c.name, dict(c.arguments)) for c in m.tool_calls),
                    tool_call_id=m.tool_call_id,
                    id=named,
                ),
                facts,
            )
        )
    return out


def _named(record: Mapping[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    """A stored run record (:func:`recorded`) as the message's facts and the id it names."""
    facts = dict(record or {})
    named = facts.pop(MESSAGE_ID, None)
    return facts or None, named


def _noted(said: Said, record: Mapping[str, Any] | None) -> Said:
    """``said`` with what its stored run record says: its facts, and — a notification — its
    notification metadata (:data:`NOTIFICATION`), apart from them."""
    facts = {k: v for k, v in (record or {}).items() if k != NOTIFICATION}
    notified = (record or {}).get(NOTIFICATION)
    if isinstance(notified, str):
        try:
            notified = json.loads(notified)
        except ValueError:
            notified = None
    return dataclasses.replace(
        said,
        facts=facts or None,
        notified=notified if isinstance(notified, Mapping) else None,
    )


def answered(said: Sequence[Said]) -> list[Said]:
    """``said`` (oldest first) as a model API takes it: an assistant message whose calls are
    not all answered in it (a run stopped between a call and its result, a read that cut one
    off) is kept without its calls, and not at all when it said nothing; a result whose call
    is not kept is left out."""
    results = {s.tool_call_id for s in said if s.role is Speaker.TOOL}
    kept: list[Said] = []
    for s in said:
        whole = not s.tool_calls or all(c.id in results for c in s.tool_calls)
        message = s if whole else Said(s.role, s.content, id=s.id)
        if message.role is Speaker.TOOL or message.content or message.tool_calls:
            kept.append(message)
    calls = {c.id for s in kept for c in s.tool_calls}
    return [s for s in kept if s.role is not Speaker.TOOL or s.tool_call_id in calls]


def notification_in(input: Any) -> Said | None:
    """A run's input that is one notification — a message the user did not type, in
    LangChain's message shape with langchain-core's notification metadata (a turn of a chat's
    own for a background task's outcome: ``background.input_of``) — as the message it is: its
    text and its notification metadata (``Said.notified``). ``None`` for any other input."""
    if not isinstance(input, list) or len(input) != 1 or not isinstance(input[0], Mapping):
        return None
    given = input[0].get("additional_kwargs") or {}
    source = given.get("lc_source") if isinstance(given, Mapping) else None
    if not isinstance(source, str):
        return None
    content = input[0].get("content")
    text = (
        content
        if isinstance(content, str)
        else "".join(str(b.get("text", "")) for b in content or () if isinstance(b, Mapping))
    )
    data = given.get("lc_data")
    notified = {"source": source, **({"data": data} if isinstance(data, Mapping) else {})}
    return Said(Speaker.USER, text, notified=notified)


#: What a message a surface's client gives says: who speaks, what, and the calls it made or
#: answers — never the marks a framework or the harness writes on a message of its own
#: (``additional_kwargs``: notification metadata; ``response_metadata``).
CLIENT_MESSAGE: Final = frozenset(
    {"role", "type", "content", "name", "id", "tool_calls", "tool_call_id"}
)


def from_client(input: Any) -> Any:
    """A run's input as a client of a surface gave it (AG-UI ``state``, an A2A message's
    data), which may be anything: its messages — a list, or a mapping's ``messages`` — keep
    what a message says (:data:`CLIENT_MESSAGE`) and nothing else, so a client's message is
    never read as one the harness or a framework wrote (a notification: :func:`notification_in`)."""
    if isinstance(input, list):
        return [_said_by_client(message) for message in input]
    if isinstance(input, Mapping) and isinstance(input.get("messages"), list):
        return {**input, "messages": from_client(input["messages"])}
    return input


def _said_by_client(message: Any) -> Any:
    if not isinstance(message, Mapping):
        return message
    return {key: value for key, value in message.items() if key in CLIENT_MESSAGE}


def recorded(said: Said) -> dict[str, Any]:
    """``said`` as the memory service's message: a tool result is INTERNAL, as the service
    keeps every tool step, and so is a sub-agent's question (:data:`DELEGATED`: an agent's
    message is never visible chat); the rest is the visible chat."""
    delegated = said.delegated and said.role is Speaker.USER
    role = DELEGATED if delegated else MEMORY_ROLES[said.role]
    message: dict[str, Any] = {"role": role, "content": said.content}
    if said.role is Speaker.TOOL or delegated:
        message["kind"] = INTERNAL
    if said.tool_calls:
        message["tool_calls"] = [
            {"id": c.id, "name": c.name, "arguments": dict(c.arguments)} for c in said.tool_calls
        ]
    if said.tool_call_id is not None:
        message["tool_call_id"] = said.tool_call_id
    if (origin := _origin(said, delegated)) is not None:
        message["origin"] = origin
    if metadata := _metadata(said):
        message["custom_metadata"] = metadata
    return message


def _metadata(said: Said) -> dict[str, Any]:
    """``said``'s ``custom_metadata``: its run record and its harness id, when it has them."""
    metadata: dict[str, Any] = {}
    facts = dict(said.facts or {})
    if said.id is not None and said.role is not Speaker.TOOL:
        # in its run record too: the one part of a message the window gives back (``from_window``)
        facts[MESSAGE_ID] = said.id
    if said.notified:
        facts[NOTIFICATION] = json.dumps(dict(said.notified), default=str)
    if facts:
        metadata[RUN_RECORD] = facts
    if said.id is not None:
        metadata[MESSAGE_ID] = said.id
    return metadata


def _origin(said: Said, delegated: bool) -> str | None:
    """Who put a user-role message together when it was not the person typing: a
    notification the harness added is no one's words, and a schedule's task is said again
    each time it fires - neither is what the person tells their memory."""
    if said.role is not Speaker.USER or delegated:
        return None
    return said.origin or (APP if said.notified else None)


def said_of(stored: Mapping[str, Any] | Sequence[Any]) -> Said:
    """A message back from its :func:`recorded` form - or from the ``[role, content]`` pair a
    spool written before tool calls were kept holds."""
    if not isinstance(stored, Mapping):
        role, content = stored
        return Said(Speaker(role), content)
    delegated = stored["role"] == DELEGATED
    said = Said(
        role=Speaker.USER if delegated else SPEAKERS[stored["role"]],
        content=stored["content"],
        tool_calls=tuple(
            Called(c["id"], c["name"], c.get("arguments") or {})
            for c in stored.get("tool_calls") or ()
        ),
        tool_call_id=stored.get("tool_call_id"),
        id=(stored.get("custom_metadata") or {}).get(MESSAGE_ID),
        delegated=delegated,
        origin=stored.get("origin"),
    )
    said = _noted(said, _named((stored.get("custom_metadata") or {}).get(RUN_RECORD))[0])
    # a notification's origin is its being one (:func:`recorded` says it): not kept twice
    return replace(said, origin=None) if said.notified and said.origin == APP else said


__all__ = [
    "ASKED_WITH",
    "DELEGATED",
    "INTERNAL",
    "IN_RAM",
    "MARKED_HEADS",
    "MARKED_OFF",
    "MEMORY_THREAD",
    "MESSAGE_ID",
    "NOTED_WITH",
    "NOTIFICATION",
    "RUN_RECORD",
    "Called",
    "MemoryThread",
    "Owner",
    "Said",
    "Speaker",
    "answered",
    "from_client",
    "from_window",
    "in_ram",
    "marked",
    "notification_in",
    "owner",
    "recorded",
    "said_of",
]
