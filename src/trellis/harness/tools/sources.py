"""The tools the harness runs itself — ``ReAct(tools=[...])``'s, and what a function target
calls (``agent.tools.call``): ``tool(fn)`` (a bare function is ``tool(fn)``), ``a2a(url)`` (a
remote agent) and ``openapi(spec)``; a wrapped agent is a sub-agent
(``trellis.harness.subagents``), and ``mcp(...)`` an MCP server's tools (``tools.mcp``) —
besides them, every run has the MCP tools the agent's Bifrost virtual key allows, loaded
automatically (``tools.toolbox``).

Each resolves to :class:`~trellis.harness.tools.base.Tool`\\ s once per agent. A local
function says what it does (``side_effects``; one that does not asks a person at each call)
and an OpenAPI operation is judged by its method;
the tool catalog may override either (``trellis.harness.governance``). Each takes a
``call_timeout``: the most one call may take (an OpenAPI operation and an A2A exchange have one
by default, the same: :data:`~trellis.harness.tools.base.REMOTE_TIMEOUT_SECONDS`; a function
:data:`~trellis.harness.tools.base.FUNCTION_TIMEOUT_SECONDS`; ``None`` is no limit).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import re
import typing
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, get_args, overload
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, create_model

from trellis.contracts import ConfigurationError, ToolError, ToolSpec
from trellis.harness.credentials import Target, headers_for
from trellis.harness.fresh import Changed
from trellis.harness.runtime import current
from trellis.harness.tools.base import (
    FUNCTION_TIMEOUT_SECONDS,
    REMOTE_TIMEOUT_SECONDS,
    UNDECLARED,
    SideEffects,
    Source,
    Sourced,
    Tool,
    citations,
    data_of,
    invoked,
    kept_file,
)

log = logging.getLogger("trellis.tools")

#: How a function tool returns its result (LangChain's ``response_format``): the content the
#: model reads, or that and an artifact — the result's sources (``tools.base.Citation``).
ResponseFormat = Literal["content", "content_and_artifact"]

#: What an OpenAPI method does, as a risk tier.
METHOD_SIDE_EFFECTS: Final[dict[str, SideEffects]] = {
    "get": "read",
    "head": "read",
    "options": "read",
    "post": "write",
    "put": "write",
    "patch": "write",
    "delete": "irreversible",
}
#: The statuses an OpenAPI operation answers that may pass on their own: a call that only
#: reads is tried again after one (``tools.base.retried``).
RETRYABLE_STATUSES: Final = frozenset({408, 425, 429, 500, 502, 503, 504})
#: The answers to an OpenAPI call that suggest the app's operations changed (no such path or
#: method, a body or parameters it no longer takes): its document is listed again at the next
#: run (``fresh.Changed``).
SUSPECT_STATUSES: Final = frozenset({400, 404, 405, 422})


# --------------------------------------------------------------------------- local functions


class FunctionTool:
    """A Python function as a tool. Still callable as the function it wraps."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        side_effects: SideEffects | None = None,
        idempotent: bool = False,
        timeout: float | None = FUNCTION_TIMEOUT_SECONDS,
        response_format: ResponseFormat = "content",
        freshness: Literal["live", "static"] | None = None,
        max_age: float | None = None,
        paged: bool = False,
    ) -> None:
        if response_format not in get_args(ResponseFormat):
            raise ConfigurationError(
                f"response_format is 'content' or 'content_and_artifact', not {response_format!r}"
            )
        self.fn = fn
        named = name or fn.__name__
        self.response_format = response_format
        self.model = _arguments_model(fn)
        said, params = documented(inspect.getdoc(fn) or "")
        self.spec = ToolSpec(
            name=named,
            description=description or said,
            input_schema=_described(self.model.model_json_schema(), params),
            output_schema=output_schema(fn),
            source="local",
            side_effects=side_effects or UNDECLARED,
            idempotent=idempotent,
            **data_of({"freshness": freshness, "max_age": max_age, "paged": paged}, name=named),
        )
        self.tool = Tool(self.spec, self._run, timeout=timeout)
        functools.update_wrapper(self, fn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    async def resolve(self) -> list[Tool]:
        return [self.tool]

    async def _run(self, args: dict[str, Any]) -> Any:
        validated = self.model.model_validate(args)
        values = {name: getattr(validated, name) for name in type(validated).model_fields}
        returned = await invoked(self.fn, **values)
        if self.response_format == "content":
            return returned
        if not isinstance(returned, tuple) or len(returned) != 2:
            raise ToolError(
                f"{self.spec.name} is a content_and_artifact tool: it returns (content, "
                f"artifact), not a {type(returned).__name__}",
                source="tools",
            )
        content, artifact = returned
        return Sourced(content, citations(artifact))


@overload
def tool(
    fn: Callable[..., Any],
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    side_effects: SideEffects | None = None,
    idempotent: bool = False,
    call_timeout: float | None = FUNCTION_TIMEOUT_SECONDS,
    response_format: ResponseFormat = "content",
    freshness: Literal["live", "static"] | None = None,
    max_age: float | None = None,
    paged: bool = False,
) -> FunctionTool: ...
@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    side_effects: SideEffects | None = None,
    idempotent: bool = False,
    call_timeout: float | None = FUNCTION_TIMEOUT_SECONDS,
    response_format: ResponseFormat = "content",
    freshness: Literal["live", "static"] | None = None,
    max_age: float | None = None,
    paged: bool = False,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...
def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    side_effects: SideEffects | None = None,
    idempotent: bool = False,
    call_timeout: float | None = FUNCTION_TIMEOUT_SECONDS,
    response_format: ResponseFormat = "content",
    freshness: Literal["live", "static"] | None = None,
    max_age: float | None = None,
    paged: bool = False,
) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
    """A function as a tool: ``@tool(side_effects="read")``, ``tool(fn, side_effects="read")``
    — or ``@tool`` and ``tool(fn)``, which say nothing of what it does.

    ``side_effects`` is what a call does — ``"read"`` (it changes nothing: it runs),
    ``"write"`` (it changes what can be changed back: a person approves it once, or for
    the conversation) or ``"irreversible"`` (it cannot be undone: a person approves each
    call). A tool that does
    not say (a bare function in ``tools=[...]`` too) is held to nothing: a person approves
    each of its calls, and the toolbox says so once, naming it (``tools.toolbox``).
    The schema comes from the signature (pydantic validates the model's arguments), each
    parameter described by the docstring's ``Args:`` (or ``:param x:``) unless an
    ``Annotated[..., Field(description=...)]`` says; the description is the docstring without
    its sections (``Args:``, ``Returns:``...), every other paragraph kept — "use it when / not
    when" included. ``idempotent``: a call repeated with the
    same idempotency key (``trellis.current().idempotency_key``) has its effect once, so it is
    retried like a read and run again after a crash. ``call_timeout``: the most one call may take,
    in seconds (:data:`~trellis.harness.tools.base.FUNCTION_TIMEOUT_SECONDS` unless given;
    ``None``: no limit; a sync function runs in a worker thread, which cannot be stopped: its result
    is dropped). A result that comes from outside the run (a person, another system) is an
    ``ask`` in the function: ``return await trellis.current().ask(question, expects=...)``.
    ``response_format="content_and_artifact"`` (LangChain's): the function returns ``(content,
    artifact)`` — the content the model reads, and where it came from, a
    ``trellis.Citation(name=, date=, link=)`` or a list of them — the run keeps the sources with
    the call (an answer's ``Result.sources``, ``docs/explanations.md``); an artifact that names
    no source is not kept.
    A tool's data is live by default: an earlier result of it that the conversation replays is
    a dated snapshot, marked out of date, and the model calls it again
    (``trellis.harness.snapshots``); ``max_age`` (the seconds a value stays current) or
    ``freshness="static"`` (reference data that does not change) say otherwise;
    ``freshness="live"`` says it in the tool's description too. ``paged``: it returns its rows
    a page at a time (a cursor argument, the next cursor in its result): one call fetches every
    page (``tools.pages``).
    """
    made = functools.partial(
        FunctionTool,
        name=name,
        description=description,
        side_effects=side_effects,
        idempotent=idempotent,
        timeout=call_timeout,
        response_format=response_format,
        freshness=freshness,
        max_age=max_age,
        paged=paged,
    )
    return made(fn) if fn is not None else made


#: A docstring's section headers (Google style): its ``Args`` describe the parameters, and none
#: of them is the tool's description.
_SECTION: Final = re.compile(
    r"^(Args|Arguments|Parameters|Params|Keyword Args|Returns?|Yields?|Raises|Examples?|"
    r"Notes?|Todo|See Also|Attributes):\s*$"
)
_ARG_SECTIONS: Final = frozenset({"Args", "Arguments", "Parameters", "Params", "Keyword Args"})
#: An argument's entry in an ``Args`` section (``name (type): what it is``), and a Sphinx field.
_ARG: Final = re.compile(r"^\s+\**(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_PARAM: Final = re.compile(r"^:param\s+(?:[^:]*\s)?(\w+):\s*(.*)$")
_FIELD: Final = re.compile(r"^:(\w+)(\s[^:]*)?:")


def documented(doc: str) -> tuple[str, dict[str, str]]:
    """A function's docstring as a tool's: its description — every paragraph but the sections
    (``Args:``, ``Returns:``, ``Raises:``... and Sphinx ``:param x:`` fields), so a "use it
    when / not when" paragraph reaches the model — and each parameter's description, from
    ``Args:`` (Google style) or ``:param x:`` (Sphinx)."""
    kept: list[str] = []
    params: dict[str, str] = {}
    section: str | None = None  # the section the line is in
    indent: int | None = None  # its entries' indent
    current: str | None = None  # the parameter a line goes on describing
    for line in doc.splitlines():
        stripped = line.strip()
        header = _SECTION.match(line)
        if header:
            section, indent, current = header.group(1), None, None
            continue
        if section is not None and (not stripped or line[0].isspace()):
            if stripped and section in _ARG_SECTIONS:
                width = len(line) - len(line.lstrip())
                indent = width if indent is None else indent
                entry = _ARG.match(line) if width == indent else None
                if entry:
                    current = str(entry.group(1))
                    params[current] = entry.group(2).strip()
                elif current is not None:
                    params[current] = f"{params[current]} {stripped}".strip()
            continue
        section = None
        field = _FIELD.match(line)
        if field:
            param = _PARAM.match(line)
            current = param.group(1) if param else None
            if param:
                params[param.group(1)] = param.group(2).strip()
            continue
        if current is not None and stripped and line[0].isspace():
            params[current] = f"{params[current]} {stripped}".strip()  # a field goes on
            continue
        current = None
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), params


def _described(schema: dict[str, Any], params: Mapping[str, str]) -> dict[str, Any]:
    """The arguments' schema with each documented parameter's description, where the
    signature gave none (an ``Annotated[..., Field(description=...)]`` wins)."""
    properties = schema.get("properties") or {}
    for name, text in params.items():
        found = properties.get(name)
        if isinstance(found, dict) and text and "description" not in found:
            found["description"] = text
    return schema


def _arguments_model(fn: Callable[..., Any]) -> type[BaseModel]:
    fields: dict[str, Any] = {}
    try:  # the annotations as the function's module means them (``from __future__ import
        # annotations`` leaves them strings, which pydantic cannot resolve from here)
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:  # a name it cannot resolve: the annotations as written
        hints = {}
    for param in inspect.signature(fn).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = hints.get(param.name, param.annotation)
        annotation = Any if annotation is inspect.Parameter.empty else annotation
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param.name] = (annotation, default)
    return create_model(  # type: ignore[call-overload]
        f"{fn.__name__}_arguments", __config__=ConfigDict(extra="forbid"), **fields
    )


def output_schema(fn: Callable[..., Any]) -> dict[str, Any] | None:
    """The JSON schema of what ``fn`` returns, from its return annotation (pydantic's
    ``TypeAdapter``; an async function's, what it resolves to): what tool chains read
    (``tools.links``). ``None`` when it declares nothing, ``Any`` or ``None``, a name that
    cannot be resolved, or a type no schema says."""
    try:
        returned = typing.get_type_hints(fn).get("return", inspect.Signature.empty)
    except Exception:
        returned = inspect.signature(fn).return_annotation
    if returned in (inspect.Signature.empty, Any, None, type(None)) or isinstance(returned, str):
        return None
    try:
        return TypeAdapter(returned).json_schema()
    except Exception:  # a type pydantic has no schema for: nothing is said of it
        return None


# --------------------------------------------------------------------------- A2A


class A2ASource:
    """A remote A2A agent: one tool (a message in, its answer out) for ``ReAct(tools=,
    subagents=)``, and an async callable anywhere (``await a2a(url)("message")``)."""

    def __init__(self, url: str, name: str | None, timeout: float) -> None:
        self.url = url
        self.name = name
        self.timeout = timeout

    async def resolve(self) -> list[Tool]:
        from trellis.harness.a2a.client import remote_agent_tool  # noqa: PLC0415

        return [await remote_agent_tool(self.url, name=self.name, timeout=self.timeout)]

    async def __call__(
        self,
        message: Any,
        *,
        user: str | None = None,
        tenant: str | None = None,
        thread: str | None = None,
        on_input: Callable[[str], Awaitable[Any]] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """The remote agent's answer to ``message``. Inside a run, as the run (its tenant, user
        and thread; a remote question is the run's ``ask``); outside one, as ``tenant`` and
        ``user`` (and ``thread``, the A2A context), a remote question answered by
        ``on_input`` (else ``InputRequired``). ``headers`` go on every request (an edge's
        ``Authorization``)."""
        from trellis.harness.a2a.client import RemoteAgent  # noqa: PLC0415
        from trellis.harness.runtime import current  # noqa: PLC0415 - runtime imports tools

        runtime = current()
        if runtime is not None:
            tenant, user = runtime.tenant, runtime.user
            thread, on_input = runtime.thread or runtime.run_id, runtime.ask
        if tenant is None or user is None:
            raise ConfigurationError(
                f"a2a({self.url!r}) called outside a run: pass tenant= and user="
            )
        async with RemoteAgent(
            self.url,
            tenant=tenant,
            user=user,
            thread=thread,
            on_input=on_input,
            name=self.name,
            headers=headers,
            timeout=self.timeout,
        ) as agent:
            return await agent(message)


def a2a(
    url: str, *, name: str | None = None, call_timeout: float = REMOTE_TIMEOUT_SECONDS
) -> A2ASource:
    """The A2A agent whose card is at ``url`` (its base URL): a tool, a sub-agent
    (``ReAct(subagents=)``), or called directly (``await a2a(url)("message")``).
    ``call_timeout``: the most one exchange may take, in seconds."""
    return A2ASource(url, name, call_timeout)


# --------------------------------------------------------------------------- OpenAPI


class OpenAPISource:
    """Operations of an OpenAPI 3 document, each a tool named by its ``operationId``."""

    def __init__(
        self,
        spec: str | Mapping[str, Any],
        *,
        only: Sequence[str] | None,
        base_url: str | None,
        headers: Mapping[str, str] | None,
        timeout: float,
    ) -> None:
        self.spec = spec
        self.only = None if only is None else frozenset(only)
        self.base_url = base_url
        self.headers = dict(headers or {})
        self.timeout = timeout
        #: the app's word that its operations changed: a call's answer that suggests it
        self.changed = Changed()
        self._client: httpx.AsyncClient | None = None
        #: the base URL the client was made for
        self._base: str | None = None

    @property
    def named(self) -> str:
        """The app as a warning names it: the host (and port) of its base URL or document URL,
        never their credentials or path."""
        url = self.base_url or (self.spec if isinstance(self.spec, str) else "")
        parts = urlsplit(url)
        host = parts.hostname or "an inline document"
        return f"{host}:{parts.port}" if parts.port else host

    async def resolve(self) -> list[Tool]:
        document = await self._document()
        base = self.base_url or _server_url(document)
        if not base:
            raise ValueError("the OpenAPI document names no server; pass base_url=")
        if base != self._base:  # the first listing, or the document moved the app
            if self._base is not None:
                log.warning(
                    "the OpenAPI app %s moved: its calls go to %s now, with its headers",
                    self.named,
                    urlsplit(base).netloc.rpartition("@")[2],
                )
            self._client = httpx.AsyncClient(
                base_url=base, headers=self.headers, timeout=self.timeout
            )
            self._base = base
        target = Target(urlsplit(base).hostname or base, base, "openapi")
        tools: list[Tool] = []
        for path, item in (document.get("paths") or {}).items():
            for method, operation in item.items():
                if method not in METHOD_SIDE_EFFECTS or not isinstance(operation, dict):
                    continue
                name = operation.get("operationId")
                if not name or (self.only is not None and name not in self.only):
                    continue
                tools.append(_operation_tool(self, path, method, operation, target=target))
        return tools

    async def _document(self) -> Mapping[str, Any]:
        if isinstance(self.spec, Mapping):
            return self.spec
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(self.spec, headers=self.headers)
            response.raise_for_status()
            return response.json()


def openapi(
    spec: str | Mapping[str, Any],
    *,
    only: Iterable[str] | None = None,
    base_url: str | None = None,
    headers: Mapping[str, str] | None = None,
    call_timeout: float = REMOTE_TIMEOUT_SECONDS,
) -> OpenAPISource:
    """The operations of an OpenAPI 3 document (a URL or the parsed document) as tools.
    ``call_timeout``: the most one operation may take, in seconds."""
    return OpenAPISource(
        spec,
        only=None if only is None else list(only),
        base_url=base_url,
        headers=headers,
        timeout=call_timeout,
    )


def _server_url(document: Mapping[str, Any]) -> str | None:
    servers = document.get("servers") or []
    return servers[0].get("url") if servers and isinstance(servers[0], dict) else None


def _operation_tool(
    source: OpenAPISource,
    path: str,
    method: str,
    operation: Mapping[str, Any],
    *,
    target: Target,
) -> Tool:
    """Path and query parameters and a JSON body, flattened into one argument object. A call
    that does more than read sends the call's idempotency key as ``Idempotency-Key``; an
    answer that may pass (:data:`RETRYABLE_STATUSES`) is an error that says so. The run's
    credentials (``credentials.headers_for``) go over the client's ``headers=``."""
    parameters = [p for p in operation.get("parameters") or [] if isinstance(p, dict)]
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param in parameters:
        properties[param["name"]] = param.get("schema") or {"type": "string"}
        if param.get("required") or param.get("in") == "path":
            required.append(param["name"])
    body = (
        ((operation.get("requestBody") or {}).get("content") or {}).get("application/json") or {}
    ).get("schema")
    if body is not None:
        properties["body"] = body
        if (operation.get("requestBody") or {}).get("required"):
            required.append("body")
    located = {p["name"]: p.get("in", "query") for p in parameters}
    side_effects = METHOD_SIDE_EFFECTS[method]

    async def run(args: dict[str, Any]) -> Any:
        url = path.format(**{k: v for k, v in args.items() if located.get(k) == "path"})
        query = {k: v for k, v in args.items() if located.get(k) == "query"}
        runtime = current()
        key = runtime.idempotency_key if runtime is not None else None
        headers = await headers_for(target, {})
        if key and side_effects != "read":
            headers["Idempotency-Key"] = key
        client = source._client
        assert client is not None, "made by the listing the tool is from"
        response = await client.request(
            method.upper(), url, params=query, json=args.get("body"), headers=headers
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if response.status_code in SUSPECT_STATUSES:
                source.changed.suspected()
            retryable = response.status_code in RETRYABLE_STATUSES
            raise ToolError(str(exc), source="tools", retryable=retryable) from exc
        return await body_of(response, str(operation["operationId"]), runtime)

    return Tool(
        ToolSpec(
            name=str(operation["operationId"]),
            description=str(operation.get("summary") or operation.get("description") or ""),
            input_schema={"type": "object", "properties": properties, "required": required},
            source="openapi",
            side_effects=side_effects,
        ),
        run,
        timeout=source.timeout,
    )


# --------------------------------------------------------------------------- normalising


@dataclass(frozen=True)
class EntryKind:
    """One kind of ``tools=[...]`` entry: what it is (``accepts``) and the source it becomes
    (``source``)."""

    name: str
    accepts: Callable[[Any], bool]
    source: Callable[[Any], Source]


#: Media types whose body is text however they are named (beside ``text/*``): XML, CSV, NDJSON,
#: YAML, JavaScript and every ``+json`` or ``+xml`` type.
TEXTUAL: Final = re.compile(r"^text/|json|xml|csv|yaml|javascript")


async def body_of(response: httpx.Response, tool: str, runtime: Any) -> Any:
    """An operation's response as its result: JSON, the value it holds (a body with no media
    type too, when it is JSON); text — CSV, XML, NDJSON, JSON labelled as text — the text as it
    is, which the reader finds rows in; any other body (a PDF, an image, octets) a file kept
    for the run's user (``base.kept_file``), never its bytes. ``None``: no body."""
    if not response.content:
        return None
    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if kind == "application/json" or kind.endswith("+json"):
        return response.json()
    if not kind:  # said nothing: JSON as it was read before, else its text
        with contextlib.suppress(ValueError):
            return response.json()
        return response.text
    if TEXTUAL.search(kind):
        return response.text
    if runtime is None:
        raise ToolError(f"{tool} returned {kind}, which is kept only in a run", source="tools")
    return await kept_file(runtime, tool, response.content, kind)


def _is_agent(item: Any) -> bool:
    from trellis.harness.agent import Agent  # noqa: PLC0415 - the agent imports the sources

    return isinstance(item, Agent)


def _sub_agent(item: Any) -> Source:
    from trellis.harness.subagents import SubAgent  # noqa: PLC0415

    return SubAgent(item, name=None, description=None, side_effects=None)


#: The kinds of tool entry, registered here and only here, tried in this order: a wrapped
#: agent (a sub-agent), anything that resolves to tools itself (``tool``, ``mcp``, ``a2a``,
#: ``openapi``, ``sandbox().tools()``, a source of yours), a bare function.
ENTRY_KINDS: Final[tuple[EntryKind, ...]] = (
    EntryKind("agent", _is_agent, _sub_agent),
    EntryKind("source", lambda item: hasattr(item, "resolve"), lambda item: item),
    EntryKind("function", callable, FunctionTool),
)


def as_source(item: Source | Callable[..., Any] | Any) -> Source:
    """A tool entry as a source, by the first :data:`ENTRY_KINDS` that accepts it."""
    for kind in ENTRY_KINDS:
        if kind.accepts(item):
            return kind.source(item)
    raise ConfigurationError(
        f"not a tool: {item!r} — give a function, tool(...), mcp(...), a2a(...), openapi(...), "
        "sandbox().tools() or a wrapped agent"
    )
