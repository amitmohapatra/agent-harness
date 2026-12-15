"""MCP servers of an agent's own, as ``ReAct(tools=[...])`` entries — one entry type for every
MCP server the harness reaches itself:

* ``mcp("https://host/mcp")`` — a server over HTTP (streamable), ``headers=`` for its auth;
* ``mcp(stdio("npx", "@mcp/files"))`` — a local server the harness starts and talks to over
  its stdin and stdout.

The gateway's MCP tools are every run's: the ones the Bifrost virtual key allows (Bifrost's
admin chooses them, per key), Code Mode included where it fits (``tools.toolbox``).

A server the harness reaches itself (HTTP, stdio) is reached with the official MCP SDK
(``mcp.Client``, the ``mcp`` extra): one connection per server and event loop, opened at the
first listing and kept — a stdio server is one process — and opened again after it breaks.
With ``Harness(credentials=)`` an HTTP server's connections are per tenant, user and the hook's
headers (a session is the identity's that opened it), each closed after
:data:`~trellis.harness.credentials.IDLE_SECONDS` unused (``credentials.py``).
A server that says its tools changed (``notifications/tools/list_changed``: the SDK's message
handler on a handshake-era connection, a ``subscriptions/listen`` stream held beside the
connection on 2026-07-28, where the server serves one) marks the agent's listing stale, and so
does a call it answers with an unknown tool or arguments that no longer fit (``fresh.Changed``:
listed again at the next run, the model reading the error meanwhile; the call is not made
again).
Its tools are named ``<server>-<tool>`` (``server`` from ``name=``, else the name the server
gives itself), their side effects come from their annotations as the protocol reads them
(``readOnlyHint``: ``read``; else ``irreversible`` — a person approves each call — unless the
tool says ``destructiveHint: false``: ``write``; a tool with no annotations at all says nothing,
so it is undeclared, as any tool that says nothing is: it asks, and can be allowed for the
conversation or always; the catalog has the last word), and
every call goes through the bridge as any other: governance, the journal, retries of reads,
paging, the run's records.

A server that asks the person in the middle of a call (MCP elicitation: the client says it can
be asked, so a server asks only then) pauses the run as ``trellis.current().ask`` does
(``tools.elicit``: one field of a few values a choice, else a form with the server's schema);
the call is made again when the run resumes, and the answer goes back to the server. On the
protocol of 2026-07-28 the question comes back in the call's result, with its call; before it,
the question is a request of the server's own, which says no call: it is the call's that is under
way on the connection, and a question while several are is refused (:data:`WHOSE`)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import mimetypes
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from trellis.contracts import ConfigurationError, ToolError, ToolSpec, is_pause_signal
from trellis.harness.asking import RunCancelled
from trellis.harness.credentials import IDLE_SECONDS, Target, headers_for
from trellis.harness.fresh import Changed
from trellis.harness.runtime import current
from trellis.harness.tools import resources
from trellis.harness.tools.base import (
    REMOTE_TIMEOUT_SECONDS,
    UNDECLARED,
    Sourced,
    Tool,
    data_of,
)
from trellis.harness.tools.elicit import elicited
from trellis.harness.tools.pages import MAX_PAGES

if TYPE_CHECKING:
    from mcp import Client

log = logging.getLogger("trellis.tools")

#: The annotations a tool's risk is read from, by their names on the wire.
READ_ONLY: Final = "readOnlyHint"
DESTRUCTIVE: Final = "destructiveHint"
#: An HTTP server's address.
URL: Final = re.compile(r"^https?://", re.IGNORECASE)
#: What a server that asks while several of its calls are under way is told (before
#: 2026-07-28 its question names no call).
WHOSE: Final = (
    "several calls to this server are under way, and the question names none of them: "
    "ask again when one call is"
)
#: What a server is told when the person answers later: the run pauses, and the call is made
#: again, with the answer, when it resumes.
LATER: Final = "the person answers later: the call is made again then"
#: How the MCP SDK's servers answer a call of a tool they do not have, or with arguments that do
#: not fit its schema (a tool's error, not the protocol's): a sign its listing changed.
SUSPECT: Final = ("Unknown tool", "Input validation error")


@dataclass(frozen=True)
class Stdio:
    """A local MCP server: the command the harness starts, its arguments, environment and
    working directory."""

    command: str
    args: tuple[str, ...] = ()
    env: Mapping[str, str] | None = None
    cwd: str | None = None


def stdio(
    command: str, *args: str, env: Mapping[str, str] | None = None, cwd: str | None = None
) -> Stdio:
    """A local MCP server started as ``command *args`` (``env`` merged over the SDK's safe
    defaults, ``cwd`` its folder), for ``mcp(stdio(...))``."""
    if not command:
        raise ConfigurationError("stdio(...) needs the command that starts the server")
    return Stdio(command, tuple(args), None if env is None else dict(env), cwd)


def server_name(text: str) -> str:
    """A server's name as tool names carry it: lower case, ``_`` for anything else."""
    return re.sub(r"[^a-z0-9_]+", "_", text.strip().lower()).strip("_")


def side_effects_of(annotations: Any) -> str:
    """An MCP tool's side effects from its server's annotations — the MCP SDK's or, through the
    gateway, bifrost-sdk's ``ToolAnnotations`` — read as the protocol defines them: a hint a
    tool does not give has the protocol's default (``readOnlyHint`` false, ``destructiveHint``
    true), so a tool with annotations is ``irreversible`` unless it says it only reads or is
    not destructive. A tool with no annotations at all says nothing: it is undeclared
    (``UNDECLARED``), as a function without ``side_effects`` is — a person approves its calls,
    and may allow it for the conversation or always. Hints, not guarantees (the catalog has the
    last word)."""
    if annotations is None:
        return UNDECLARED
    if _hint(annotations, "read_only_hint", READ_ONLY, default=False):
        return "read"
    if _hint(annotations, "destructive_hint", DESTRUCTIVE, default=True):
        return "irreversible"
    return "write"


def annotations_of(side_effects: str | None) -> dict[str, bool] | None:
    """The annotations that say ``side_effects`` as :func:`side_effects_of` reads them back
    (``read``: ``readOnlyHint``; ``write``: not destructive; ``irreversible``: destructive);
    ``None`` for a risk not declared."""
    return {
        "read": {READ_ONLY: True},
        "write": {DESTRUCTIVE: False},
        "irreversible": {DESTRUCTIVE: True},
    }.get(side_effects or "")


def data_of_listed(listed: Any) -> dict[str, Any]:
    """An MCP tool's declared freshness (``tools.base.data_of``): in its ``_meta`` (MCP's place
    for what the protocol does not name: ``{"freshness": "live"}``, ``{"maxAge": 60}``), else
    in its annotations where the SDK keeps keys it does not know; a value of another kind is
    not read."""
    return data_of(getattr(listed, "meta", None), strict=False) or data_of(
        getattr(listed, "annotations", None), strict=False
    )


def _hint(annotations: Any, attribute: str, key: str, *, default: bool) -> bool:
    """An annotation's hint: an SDK object's attribute, or a mapping's key (the wire's name,
    else the attribute's: a model dumped without its aliases); the protocol's ``default``
    where the tool does not give it."""
    if isinstance(annotations, Mapping):
        found = annotations.get(key, annotations.get(attribute))
    else:
        found = getattr(annotations, attribute, None)
    return default if found is None else bool(found)


class MCPSource:
    """One ``mcp(...)`` entry (see the module)."""

    def __init__(
        self,
        target: str | Stdio,
        *,
        name: str | None = None,
        timeout: float | None = REMOTE_TIMEOUT_SECONDS,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.target = target
        self.timeout = timeout
        self.headers = dict(headers or {})
        transport = next((t for t in TRANSPORTS if t.accepts(target)), None)
        if transport is None:
            raise ConfigurationError(
                f"mcp({target!r}): give a server's URL (https://...), or stdio(command, ...) for "
                "a local server (the gateway's MCP tools are the ones the virtual key allows: "
                "every run has them)"
            )
        self.transport = transport
        self.server = None if name is None else server_name(name)
        if name is not None and not self.server:
            raise ConfigurationError(f"mcp(name={name!r}) has no letter or digit to name tools")
        #: each listed tool's annotations, as the catalog takes them (``tools.toolbox``)
        self.annotations: dict[str, dict[str, Any]] = {}
        #: the server's word that its tools changed (the toolbox lists them again)
        self.changed = Changed()
        self._connection = _Connection(self._client, self.changed, headers=self.headers)
        #: with a credentials hook: an HTTP server's connections per tenant, user and headers
        self._sessions: dict[tuple[str, str, str], _Connection] = {}
        #: the calls under way, which a server's question is for
        self._calls: set[_Call] = set()

    def __repr__(self) -> str:
        return f"mcp({self.target!r})"

    @property
    def kind(self) -> McpKind:
        return self.transport.kind

    async def resolve(self) -> list[Tool]:
        """The server's tools, listed through the connection (every page) as any request is
        (:meth:`_request`): a connection that broke is opened again at the next listing."""
        return await self._request(self._listed)

    async def _listed(self, client: Client) -> list[Tool]:
        server = self.server or self._own_name(client)
        listed: list[Any] = []
        cursor = None
        while True:
            page = await client.list_tools(cursor=cursor)
            listed.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        self.server = server
        self.annotations = {
            f"{server}-{t.name}": t.annotations.model_dump(by_alias=True, exclude_none=True)
            for t in listed
            if t.annotations is not None
        }
        tools = [self._tool(server, t) for t in listed]
        has = getattr(client.server_capabilities, "resources", None) is not None
        if has and resources.READ not in {t.name for t in listed}:
            reader = await self._reader(client, server)
            if reader is not None:
                tools.append(reader)
                self.annotations[reader.name] = {"readOnlyHint": True, "idempotentHint": True}
        return tools

    async def _reader(self, client: Client, server: str) -> Tool | None:
        """The read tool of a server that has resources (``tools.resources``): its description
        from the first page of each listing; ``None`` when the server lists none."""
        listed = await client.list_resources()
        templates = await client.list_resource_templates()
        if not listed.resources and not templates.resource_templates:
            return None
        more = bool(listed.next_cursor or templates.next_cursor)
        spec = ToolSpec(
            name=f"{server}-{resources.READ}",
            description=resources.described(
                server, listed.resources, templates.resource_templates, more=more
            ),
            input_schema=resources.SCHEMA,
            source="mcp",
            server=server,
            side_effects="read",
            idempotent=True,
        )
        return Tool(spec, self._read, timeout=self.timeout, feature="mcp")

    async def _read(self, args: dict[str, Any]) -> Any:
        """A resource's text by its URI; every resource and template, as rows, without one."""
        uri = args.get("uri")
        if uri:
            return resources.text_of(await self._request(lambda c: c.read_resource(uri)))
        return await self._request(self._every)

    async def _every(self, client: Client) -> list[dict[str, Any]]:
        """Every resource and template the server lists (every page, up to ``MAX_PAGES``)."""
        rows: list[dict[str, Any]] = []
        for listing, field_name in (
            (client.list_resources, "resources"),
            (client.list_resource_templates, "resource_templates"),
        ):
            cursor = None
            for _ in range(MAX_PAGES):
                page = await listing(cursor=cursor)
                rows.extend(resources.row(item) for item in getattr(page, field_name))
                cursor = page.next_cursor
                if not cursor:
                    break
        return rows

    def _tool(self, server: str, listed: Any) -> Tool:
        annotations = listed.annotations
        spec = ToolSpec(
            name=f"{server}-{listed.name}",
            description=listed.description or listed.title or listed.name,
            input_schema=listed.input_schema or {"type": "object"},
            output_schema=getattr(listed, "output_schema", None),
            source="mcp",
            server=server,
            side_effects=side_effects_of(annotations),
            idempotent=bool(annotations is not None and annotations.idempotent_hint),
            **data_of_listed(listed),
        )

        async def run(args: dict[str, Any]) -> Any:
            return await self._call(listed.name, args)

        return Tool(spec, run, timeout=self.timeout, feature="mcp")

    async def _call(self, name: str, args: dict[str, Any]) -> Any:
        from mcp import MCPError  # noqa: PLC0415 - the mcp extra
        from mcp.types import INVALID_PARAMS  # noqa: PLC0415

        try:
            result = await self._request(lambda client: client.call_tool(name, args))
        except ToolError as exc:
            cause = exc.__cause__
            if isinstance(cause, MCPError) and cause.code == INVALID_PARAMS:
                self.changed.suspected()  # the protocol's unknown tool, or bad arguments
            raise
        if result.is_error:
            said = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
            if said.startswith(SUSPECT):
                self.changed.suspected()
            raise ToolError(said or f"{name} failed")
        answer = await kept_answer(name, result)
        if result.meta:  # for a screen to bind, not for the model
            return Sourced(answer, [], meta=result.meta)
        return answer

    async def _request(self, made: Callable[[Client], Awaitable[Any]]) -> Any:
        """One request through the connection, the questions the server asks in it answered
        (:class:`_Call`): an error the server answers is the model's to read, a connection
        that broke is opened again at the next request (and a read is tried again)."""
        from mcp import MCPError  # noqa: PLC0415 - the mcp extra
        from mcp.types import CONNECTION_CLOSED  # noqa: PLC0415

        connection = await self._session()
        call = _Call()
        self._calls.add(call)
        try:
            client = await connection.client()  # opened again here: a server down fails it
            return await call.answering(made(client))
        except Exception as exc:
            if is_pause_signal(exc) or isinstance(exc, RunCancelled):
                raise  # the server asked, and the person answers later
            if isinstance(exc, MCPError) and exc.code != CONNECTION_CLOSED:
                raise ToolError(f"{self._named}: {exc}") from exc  # the server's answer
            connection.broken()  # opened again at the next call
            raise ToolError(
                f"the MCP server {self._named} cannot be reached: {_said(exc)}", retryable=True
            ) from exc
        finally:
            self._calls.discard(call)

    async def _session(self) -> _Connection:
        """The connection this call goes through: the server's one, or with a credentials hook
        (an HTTP server, in a run) the run's user's, those idle too long closed."""
        runtime = current()
        if (
            self.kind is not McpKind.HTTP
            or runtime is None
            or not runtime.agent.harness.credentials
        ):
            return self._connection
        headers = await headers_for(Target(self._named, str(self.target), "mcp"), self.headers)
        digest = hashlib.sha256(json.dumps(headers, sort_keys=True).encode()).hexdigest()
        key, now = (runtime.tenant, runtime.user, digest), time.monotonic()
        for other, idle in list(self._sessions.items()):
            if other != key and now - idle.used > IDLE_SECONDS:
                del self._sessions[other]
                await idle.aclose()
        session = self._sessions.get(key)
        if session is None:
            session = self._sessions[key] = _Connection(self._client, self.changed, headers=headers)
        session.used = now
        return session

    @property
    def _named(self) -> str:
        """The server's name as its tools carry it, before its first listing too."""
        return self.server or self.transport.fallback_name(self.target) or UNNAMED

    def _own_name(self, client: Client) -> str:
        info = client.server_info
        named = server_name(info.name) if info is not None and info.name else ""
        return named or self.transport.fallback_name(self.target) or UNNAMED

    def _client(self, connection: _Connection) -> Client:
        return self.transport.client(self, connection)

    async def _notified(self, message: Any) -> None:
        """The SDK's message handler: a handshake-era server's ``tools/list_changed``."""
        from mcp.types import ToolListChangedNotification  # noqa: PLC0415 - the mcp extra

        if isinstance(message, ToolListChangedNotification):
            self.changed.said()

    async def _elicited(self, context: Any, params: Any) -> Any:
        """The SDK's elicitation callback: the server's question, handed to the call it is
        for and answered there (:meth:`_Call.answering`)."""
        from mcp.types import INVALID_REQUEST, ErrorData  # noqa: PLC0415 - the mcp extra

        call = _CALL.get() or (next(iter(self._calls)) if len(self._calls) == 1 else None)
        if call is None:
            return ErrorData(code=INVALID_REQUEST, message=WHOSE)
        answered: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        call.asked.put_nowait((params, answered))
        return await answered

    async def aclose(self) -> None:
        """Close the connections (a stdio server's process ends with it)."""
        sessions, self._sessions = list(self._sessions.values()), {}
        for connection in [self._connection, *sessions]:
            await connection.aclose()


class McpKind(StrEnum):
    HTTP = "http"
    STDIO = "stdio"


@dataclass(frozen=True)
class Transport:
    """One kind of ``mcp(...)`` target: what it accepts, the SDK client a server of it is
    reached with, and a name for a server that gives itself none."""

    kind: McpKind
    accepts: Callable[[Any], bool]
    client: Callable[[MCPSource, _Connection], Client]
    fallback_name: Callable[[Any], str]


def _sdk() -> Any:
    try:
        import mcp  # noqa: PLC0415 - the mcp extra
        import mcp.client.stdio  # noqa: PLC0415
        import mcp.client.streamable_http  # noqa: PLC0415
        import mcp.shared._httpx_utils  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - the mcp extra installs it
        raise ConfigurationError(
            "mcp(...) needs the mcp extra: pip install 'trellis-harness[mcp]'"
        ) from exc
    return mcp


def _http_client(source: MCPSource, connection: _Connection) -> Client:
    sdk = _sdk()
    heard = {"elicitation_callback": source._elicited, "message_handler": source._notified}
    if not connection.headers:
        return sdk.Client(source.target, **heard)
    http = sdk.shared._httpx_utils.create_mcp_http_client(headers=connection.headers)
    connection.closing.append(http)
    transport = sdk.client.streamable_http.streamable_http_client(source.target, http_client=http)
    return sdk.Client(transport, **heard)


def _stdio_client(source: MCPSource, connection: _Connection) -> Client:
    sdk = _sdk()
    target = source.target
    assert isinstance(target, Stdio)
    params = sdk.client.stdio.StdioServerParameters(
        command=target.command,
        args=list(target.args),
        env=None if target.env is None else dict(target.env),
        cwd=target.cwd,
    )
    return sdk.Client(
        params, elicitation_callback=source._elicited, message_handler=source._notified
    )


def _host_name(target: Any) -> str:
    return server_name((urlsplit(target).hostname or "").split(".")[0])


def _command_name(target: Any) -> str:
    return server_name(PurePath(target.args[-1] if target.args else target.command).stem)


#: The kinds of ``mcp(...)`` target, registered here and only here, tried in this order.
TRANSPORTS: Final[tuple[Transport, ...]] = (
    Transport(McpKind.STDIO, lambda t: isinstance(t, Stdio), _stdio_client, _command_name),
    Transport(
        McpKind.HTTP, lambda t: isinstance(t, str) and bool(URL.match(t)), _http_client, _host_name
    ),
)
#: A server that gives no name, at an address with none to take.
UNNAMED: Final = "mcp"


def _said(exc: BaseException) -> str:
    """What an error says: the first error a task group's holds (the SDK's transports raise
    them, saying only "unhandled errors in a TaskGroup"), with its kind."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


def answer_of(result: Any) -> Any:
    """A call's answer: its structured content when it has one (a value the server wrapped as
    ``{"result": ...}`` unwrapped), else its text, with any other content after it."""
    data = _data(result)
    if result.structured_content is not None:
        return data
    others = [c.model_dump(exclude_none=True) for c in result.content if c.type != "text"]
    return data if not others else {"text": data, "content": others}


def _data(result: Any) -> Any:
    """A call's data: its structured content (unwrapped), else its text."""
    structured = result.structured_content
    if structured is not None:
        if isinstance(structured, dict) and list(structured) == ["result"]:
            return structured["result"]
        return structured
    return "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")


#: Where a result that holds more than text says what else it held, a line each: a key with a
#: ``/`` in it (no field of ordinary data), first, so a kept result's preview shows it.
CONTENT: Final = "trellis/content"


async def kept_answer(tool: str, result: Any) -> Any:
    """``tool``'s answer (:func:`answer_of`) — where it holds content that is no text (an
    image, audio, an embedded resource, a resource link) and the call is a run's, that content
    kept as what it is, never the result's data nor base64 the model reads: a file kept for the
    run's user (``Runtime.save_file``, which the screen shows by the files route), a link as
    its URI — a line each under :data:`CONTENT`, before the result's data (its structured
    content, or its text read as the JSON it holds), which stays its tables."""
    others = [c for c in result.content if c.type != "text"]
    runtime = current()
    if not others or runtime is None:
        return answer_of(result)
    said = [await _kept(runtime, tool, block) for block in others]
    return {CONTENT: said, **_object(_data(result))}


def _object(data: Any) -> dict[str, Any]:
    """A call's data as an object the lines of :data:`CONTENT` go beside: its own, or its
    text's JSON — ``{"result": ...}`` when that is no object, ``{"text": ...}`` when the text
    is no JSON."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return {"text": data} if data else {}
    return data if isinstance(data, dict) else {"result": data}


async def _kept(runtime: Any, tool: str, block: Any) -> str:
    """A block of a result that is no text, as the model reads it: a link its URI; any other
    content kept as a file for the run's user, named by ``tool`` and its content."""
    if block.type == "resource_link":
        return f"resource_link {block.uri}"
    held = getattr(block, "resource", block)  # an embedded resource's contents
    text = getattr(held, "text", None)
    encoded = getattr(held, "data", None) or getattr(held, "blob", "")
    data = text.encode() if text is not None else base64.b64decode(encoded)
    kind = held.mime_type or "application/octet-stream"
    digest = hashlib.blake2b(data, digest_size=6).hexdigest()
    named = re.sub(r"[^A-Za-z0-9_.-]", "_", tool)
    name = f"{named}-{digest}{mimetypes.guess_extension(kind) or ''}"
    stored = await runtime.save_file(name, data, source=tool, content_type=kind)
    return f"{block.type} {kind}, {stored.size} bytes: kept for the user as the file {stored.name}"


def mcp(
    target: str | Stdio,
    *,
    name: str | None = None,
    call_timeout: float | None = REMOTE_TIMEOUT_SECONDS,
    headers: Mapping[str, str] | None = None,
) -> MCPSource:
    """An MCP server's tools, as a ``ReAct(tools=[...])`` entry: ``target`` is its URL, or a
    local server (:func:`stdio`). ``name`` names its tools (``<name>-<tool>``; else the
    server's own name), ``call_timeout`` is the most one call may take, ``headers`` go with
    every HTTP request (its auth)."""
    return MCPSource(target, name=name, timeout=call_timeout, headers=headers)


#: The call under way in this task: the SDK asks a server's question (2026-07-28) in a task of
#: the call's own, which sees it.
_CALL: ContextVar[_Call | None] = ContextVar("trellis_mcp_call", default=None)


@dataclass(eq=False)
class _Call:
    """One call under way, and the questions its server asks in it."""

    asked: asyncio.Queue[tuple[Any, asyncio.Future[Any]]] = field(default_factory=asyncio.Queue)

    async def answering(self, made: Awaitable[Any]) -> Any:
        """The call's result, each question the server asks in it answered here, in the run's
        task: the person is asked (``ask``), and when they answer later the server is told
        :data:`LATER`, the call stops and the pause goes on to the bridge, which makes the
        call again when the run resumes (its answer then in the journal)."""
        token = _CALL.set(self)
        try:
            task = asyncio.ensure_future(made)
        finally:
            _CALL.reset(token)
        try:
            while True:
                question = asyncio.ensure_future(self.asked.get())
                await asyncio.wait({task, question}, return_when=asyncio.FIRST_COMPLETED)
                if task.done():
                    question.cancel()
                    return task.result()
                await _answer(*question.result())
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def _answer(params: Any, answered: asyncio.Future[Any]) -> None:
    """Ask the person the server's question; their answer, or :data:`LATER`, to the server."""
    from mcp.types import INVALID_REQUEST, ElicitResult, ErrorData  # noqa: PLC0415

    asking = elicited(params)
    runtime = current()
    assert runtime is not None, "a harness tool runs in a run (the bridge)"
    try:
        answer = await runtime.ask(asking.question, **asking.asking)
    except BaseException:
        answered.set_result(ErrorData(code=INVALID_REQUEST, message=LATER))
        raise
    answered.set_result(ElicitResult.model_validate(asking.result(answer)))


@dataclass
class _Connection:
    """One MCP client held open in a task of its own (the SDK's client is entered and left in
    one task), used from any task of the same event loop; opened again in another loop, or
    after :meth:`broken`."""

    make: Any
    #: the server's word that its tools changed, which a listen stream of it says
    changed: Changed = field(default_factory=Changed)
    #: the headers every HTTP request of it carries
    headers: dict[str, str] = field(default_factory=dict)
    closing: list[Any] = field(default_factory=list)
    #: when a call last took it (``time.monotonic``)
    used: float = 0.0
    _client: Any = None
    _loop: asyncio.AbstractEventLoop | None = None
    _task: asyncio.Task[None] | None = None
    _stop: asyncio.Event | None = None
    _lock: asyncio.Lock | None = None

    async def client(self) -> Any:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop, self._lock, self._client = loop, asyncio.Lock(), None
        assert self._lock is not None
        async with self._lock:
            if self._client is None or self._task is None or self._task.done():
                self._client = await self._open(loop)
        return self._client

    async def _open(self, loop: asyncio.AbstractEventLoop) -> Any:
        ready: asyncio.Future[Any] = loop.create_future()
        stop = self._stop = asyncio.Event()
        client = self.make(self)
        extra = list(self.closing)
        self.closing.clear()

        async def hold() -> None:
            try:
                async with client as opened:
                    ready.set_result(opened)
                    heard = loop.create_task(self._heard(opened))
                    try:
                        await stop.wait()
                    finally:
                        heard.cancel()
                        await asyncio.gather(heard, return_exceptions=True)
            except BaseException as exc:  # the server's failure, said to whoever waits
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    log.info("an MCP connection closed: %s", exc)
            finally:
                for http in extra:
                    await http.aclose()

        self._task = loop.create_task(hold())
        return await ready

    async def _heard(self, opened: Any) -> None:
        """The server's tool changes, on a 2026-07-28 connection: a ``subscriptions/listen``
        stream (no polling), held while the connection is. A server that serves none — or a
        handshake-era one, whose notifications reach the message handler — is not listened
        to: its listing is kept for the TTL, or until it notifies."""
        tools = getattr(opened.server_capabilities, "tools", None)
        if not getattr(tools, "list_changed", False):
            return
        try:
            async with opened.listen(tools_list_changed=True) as events:
                async for _ in events:
                    self.changed.said()
        except Exception as exc:  # not served, or the stream lost: the TTL stands
            log.info("an MCP server's tool changes are not heard: %s", exc)

    def broken(self) -> None:
        """The connection failed: the next call opens another."""
        self._client = None
        if self._stop is not None:
            self._stop.set()

    async def aclose(self) -> None:
        task, stop = self._task, self._stop
        self._client = self._task = None
        if stop is not None:
            stop.set()
        if task is not None and task.get_loop() is asyncio.get_running_loop():
            await asyncio.gather(task, return_exceptions=True)
