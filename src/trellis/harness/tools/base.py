"""A tool as the harness holds it: what it is (a contracts ``ToolSpec``) and how to run it.

Every source — a local function, an MCP tool the Bifrost virtual key allows, an A2A agent, an
OpenAPI operation, the memory service's agent tools — resolves to :class:`Tool`\\ s. The native
converters (``tools.convert``) wrap a ``Tool`` in the framework's own tool type, and every
call goes through the bridge (governance, approval, journal, recording) before ``run``.

How a call is run is the same for every source, wrapped (the bridge) or not (``governed``):
one executor, :func:`execute` — at most its ``timeout``, a call that only reads (or is
idempotent) tried again after an error that may pass (:func:`retried`), a sync function in a
worker thread (:func:`invoked`), and a call that timed out told to the model as
:func:`timed_out` says (for one that does more than read: its effect is unknown).

Where a result came from travels beside it, never in what the model reads: a tool that knows
its source returns it as LangChain's ``content_and_artifact`` does — the content, and an
artifact that is its :class:`Citation` (or a list of them) — and the outcome keeps the
citations in its ``metadata`` (:data:`SOURCES`), which the run's trajectory keeps.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import inspect
import json
import mimetypes
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from pydantic import ValidationError as PydanticError
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception, stop_after_attempt

from trellis.contracts import (
    AgentError,
    ConfigurationError,
    ErrorCategory,
    ToolError,
    ToolOutcome,
    ToolSpec,
    ToolStatus,
    is_pause_signal,
)
from trellis.harness.events import previewed
from trellis.harness.features import Feature
from trellis.harness.redaction import DEFAULT as REDACTOR
from trellis.harness.tools import pages

SideEffects = Literal["read", "write", "irreversible"]

#: What a tool that has not said what it does is held to do (the contracts' ``ToolSpec``
#: default): nothing known, so a person approves each of its calls (``governance.decision``)
#: — a function made a tool without ``side_effects``, a framework's own tool object, an MCP
#: server's or a CLI's the harness has no word on, alike. Saying it lets it run: where the tool
#: is defined, or — a tool nobody can annotate — as its risk in the tool catalog.
UNDECLARED: Final = "unknown"

Runner = Callable[[dict[str, Any]], Awaitable[Any]]

#: How long a value a tool returns stays current, as the tool declares it beside its other
#: metadata (``tool(freshness="live")``, ``tool(max_age=)``, a LangChain tool's ``metadata``,
#: an MCP tool's annotations, camel case there: ``maxAge``): kept on its ``ToolSpec`` as
#: :data:`MAX_AGE`, in seconds — 0 for a live tool, whose every earlier value is out of date.
#: A tool that says nothing is a snapshot like any other (``None``).
MAX_AGE: Final = "max_age"
FRESHNESS: Final = "freshness"
#: A tool that returns its rows a page at a time, declared so (``tool(paged=True)``, a
#: LangChain tool's ``metadata``, an MCP tool's ``_meta``): the harness follows its cursor to
#: the last page (``tools.pages``).
PAGED: Final = "paged"
LIVE: Final = "live"
#: A tool's data that does not change (reference data): its earlier values stay current.
STATIC: Final = "static"
#: What a tool that declares it adds to its description, so every framework's model reads it
#: where it reads how to use the tool.
CHANGES: Final = (
    "Its values change: call it again for the current value whenever one is asked for; a "
    "value it returned earlier (in this conversation, or remembered) is out of date."
)
CHANGES_AFTER: Final = (
    "Its values change: a value it returned more than {age} ago is out of date: call it "
    "again for the current value."
)

#: A JSON schema ``type`` and the Python values that are one (a bool is not a number).
JSON_TYPES: Final[dict[str, tuple[type, ...]]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}
#: The one key of an object that stands, in a tool call's arguments, for a stored table's rows
#: (a data reference, ``tools.bound``): its type is the rows it is filled with, checked then.
ROWS_KEY: Final = "trellis/rows"


#: Retries of a call that only reads (or is idempotent) after an error that may pass (the
#: error's own ``retryable``, or its category's): within the call's timeout, after a random
#: wait under :data:`RETRY_BACKOFF_SECONDS`, doubled for each retry. A call that does more
#: than read runs once.
READ_RETRIES: Final = 2
RETRY_BACKOFF_SECONDS: Final = 0.5
#: How long one call of a remote tool may take unless its ``call_timeout=`` says: an OpenAPI
#: operation (and the fetch of its document), an A2A exchange and an MCP tool's call (``mcp()``'s
#: and the gateway's) alike.
REMOTE_TIMEOUT_SECONDS: Final = 120.0
#: How long one call of a function tool (``tool(fn)``, a bare function) may take unless its
#: ``call_timeout=`` says (``None``: no limit).
FUNCTION_TIMEOUT_SECONDS: Final = 600.0
#: The outcomes of a call that failed (a streak of them stops ``ReAct``; an eval's coverage
#: does not count them).
FAILED: Final = frozenset({ToolStatus.ERROR, ToolStatus.TIMEOUT})
#: The ``ToolOutcome.metadata`` flag of a call whose effect is not known: it does more than
#: read, and timed out or was running when its worker died. Its ``error_class`` says so too
#: (:data:`OUTCOME_UNKNOWN`), which the memory service's tool records keep.
UNKNOWN: Final = "unknown"
OUTCOME_UNKNOWN: Final = "OutcomeUnknown"
#: The ``ToolOutcome.metadata`` key of the sources a call's result came from (each a
#: :class:`Citation`, as JSON).
SOURCES: Final = "sources"
#: The ``ToolOutcome.metadata`` key of what a result carries for a screen only (an MCP
#: result's ``_meta``): on its ``TOOL_CALL_RESULT`` event, never in what the model reads.
META: Final = "meta"
#: The ``ToolOutcome.metadata`` flag (and event member) saying :data:`META` was cut.
META_TRUNCATED: Final = "meta_truncated"


class Citation(BaseModel):
    """Where a tool's result came from: what the source is called (``name``), when what it said
    was true or published (``date``, as the source gives it) and where to find it (``link``: a
    URL, or a reference such as a document and page)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    date: str | None = None
    link: str | None = None


_CITED: Final = TypeAdapter(Citation | list[Citation])


def citations(artifact: Any) -> list[Citation]:
    """The sources an artifact names: a :class:`Citation`, or a list of them (as objects or as
    JSON); anything else names none (a LangChain tool's artifact may be any value)."""
    try:
        found = _CITED.validate_python(artifact)
    except PydanticError:
        return []
    return found if isinstance(found, list) else [found]


@dataclass(frozen=True, slots=True)
class Sourced:
    """What a tool's run returns when it knows where its result came from: the ``content`` the
    model reads and the ``sources`` it came from, and ``meta`` for a screen only (:func:`execute`
    keeps them apart)."""

    content: Any
    sources: list[Citation]
    meta: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Tool:
    spec: ToolSpec
    run: Runner = field(repr=False)
    #: the part of what the harness does that this tool is (``without=`` turns it off): an
    #: MCP tool, a Bifrost Code Mode meta-tool (its nested calls are recorded from the
    #: gateway's log), a skill's or the memory service's tool; ``None``: the agent's own
    feature: Feature | None = None
    #: The most one call may take, in seconds, retries included (``None``: no limit of its
    #: own; the run's time still bounds it).
    timeout: float | None = None
    #: A call cut by a crash continues where it was when it runs again (a sub-agent: its run
    #: keeps a journal of its own), so it is run again rather than reported of unknown effect.
    resumable: bool = False
    #: Its writes keep to what the run owns, so they are announced rather than asked (governance
    #: ``Decision.unasked``): a harness built-in — its sandbox, its schedules (confirmed when
    #: made), its memory, a sub-agent (whose own calls are governed) — or a framework's own tool
    #: (Deep Agents' files and ``execute``, an OpenAI ``SandboxAgent``'s shell). A risk the
    #: catalog declares for it still asks as it says. Set by the harness only.
    confined: bool = False
    #: A framework's own tool whose error goes back to its framework (a LangGraph graph's: raised
    #: into it), which may try the call again itself: tried once here, the harness trying it
    #: again around the framework's handling where the framework did not (:class:`Deferring`).
    #: Set by the harness.
    deferring: Deferring | None = field(default=None, repr=False)
    #: A framework's own tool whose library tries a failed call again itself (an OpenAI agent's
    #: MCP server with ``max_retry_attempts``): the library owns its tries, so it is tried once
    #: here. Set by the harness.
    retried: bool = False

    def __post_init__(self) -> None:
        if self.timeout is not None and self.timeout <= 0:
            raise ConfigurationError(f"{self.spec.name}: a timeout is a number of seconds over 0")
        age = (self.spec.model_extra or {}).get(MAX_AGE)  # said only of what a tool declared
        said = CHANGES if age == 0 else CHANGES_AFTER.format(age=_duration(age or 0))
        if age is not None and said not in self.spec.description:
            described = f"{self.spec.description.rstrip()} {said}".strip()
            object.__setattr__(
                self, "spec", self.spec.model_copy(update={"description": described})
            )

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def side_effects(self) -> str:
        return self.spec.side_effects


def max_age(spec: ToolSpec) -> float | None:
    """How long a value the tool returns stays current, in seconds: as it declared it
    (:data:`MAX_AGE`); ``None`` for a tool that declared its data static (reference data: an
    earlier value is as good as a new one), and for a write that declared no age (its result
    is the record of what it did: "call it again for the current value" would do it again);
    else 0 — live, by default: a tool's data changes, so a value of an earlier turn, a
    replayed window or memory is a dated snapshot."""
    extra = spec.model_extra or {}
    found = extra.get(MAX_AGE)
    if isinstance(found, int | float) and not isinstance(found, bool):
        return float(found)
    return None if extra.get(FRESHNESS) == STATIC or spec.side_effects in _WRITES else 0.0


#: The risks of a tool that does more than read (:data:`SideEffects`).
_WRITES: Final = frozenset(get_args(SideEffects)) - {"read"}


def data_of(declared: Any, *, name: str = "the tool", strict: bool = True) -> dict[str, Any]:
    """What a tool declares of the data it returns, as its ``ToolSpec`` keeps it: how long it
    stays current (``{MAX_AGE: seconds}``: ``freshness`` ``"live"``, 0, or ``max_age`` /
    ``maxAge`` seconds) and whether it returns its rows a page at a time (``{PAGED: True}``:
    ``paged``, fetched to completion by the harness: ``tools.pages``) — read from a
    mapping (a LangChain tool's ``metadata``, an MCP tool's annotations on the wire), or an
    object's attributes and pydantic extras (the MCP SDK's ``ToolAnnotations``). A value of
    another kind is refused, naming the tool — or, not ``strict`` (what a server says of its
    tools), not read."""
    if declared is None:
        return {}
    if isinstance(declared, dict):
        found = dict(declared)
    else:
        found = {**(getattr(declared, "model_extra", None) or {}), **vars_of(declared)}
    age = next((found[k] for k in (MAX_AGE, "maxAge") if found.get(k) is not None), None)
    freshness = found.get(FRESHNESS)
    problem = None
    if freshness is not None and freshness not in (LIVE, STATIC):
        problem = f"{name}: freshness is {LIVE!r} or {STATIC!r} (or give max_age in seconds)"
    elif age is not None and (isinstance(age, bool) or not isinstance(age, int | float) or age < 0):
        problem = f"{name}: max_age is a number of seconds, 0 or more"
    if problem is not None:
        if strict:
            raise ConfigurationError(problem)
        return {}
    paging = {PAGED: True} if found.get(PAGED) is True else {}
    if freshness == STATIC:
        return {FRESHNESS: STATIC, **paging}
    if freshness == LIVE:
        return {MAX_AGE: 0.0, **paging}
    return paging if age is None else {MAX_AGE: float(age), **paging}


def vars_of(declared: Any) -> dict[str, Any]:
    """An object's own attributes (``__dict__``, or a ``__slots__`` class's), as a mapping."""
    try:
        return dict(vars(declared))
    except TypeError:
        return {}


def _duration(seconds: float) -> str:
    """Seconds as a person says them: ``30 seconds``, ``5 minutes``, ``2 hours``, ``3 days``."""
    for unit, size in (("day", 86_400), ("hour", 3_600), ("minute", 60)):
        if seconds >= size and seconds % size == 0:
            count = int(seconds // size)
            return f"{count} {unit}{'s' if count != 1 else ''}"
    count = round(seconds)
    return f"{count} second{'s' if count != 1 else ''}"


class Deferring(Protocol):
    """Where the tries again of a framework's own tool are made (``Tool.deferring``): around
    the framework's handling of its error (``middleware.govern_tool_nodes``), each try one
    attempt of the one call of the run — started once, counted once against the run's budget,
    ended and recorded once, with the attempts it took (``tools.bridge``)."""

    #: the tries of the call made before this one (0: this is its first)
    tried: int

    async def owe(
        self, error: Exception, times: int, finish: Callable[[], Awaitable[None]]
    ) -> None:
        """This try failed with ``error``, after which the call is tried again up to ``times``
        times (:func:`retries_of`, :func:`may_pass`): ``finish`` ends it on the run's stream and
        records it — awaited when no try follows."""


class Source(Protocol):
    """Something ``tools=[...]`` accepts. Resolved again each time the toolbox lists its
    definitions (``toolbox.TOOLS_TTL_SECONDS``)."""

    async def resolve(self) -> list[Tool]: ...


class ToolTimeout(ToolError):
    """A call that did not finish in its time (``governed``). ``unknown``: it does more than
    read, so it may or may not have taken effect."""

    code = "TOOL_TIMEOUT"
    category = ErrorCategory.TIMEOUT

    def __init__(self, message: str, *, unknown: bool) -> None:
        super().__init__(message, source="tools")
        self.unknown = unknown


def retries_of(spec: ToolSpec, *, reads: bool) -> int:
    """How often a call is tried again: :data:`READ_RETRIES` for one that only ``reads`` (its
    risk as governance sees it) or is idempotent, none for anything else."""
    return READ_RETRIES if reads or spec.idempotent else 0


def failed_output(tool: str, exc: BaseException) -> str:
    """What the model reads of a call of ``tool`` that raised ``exc``."""
    return f"{tool} failed: {exc}"


@dataclass(slots=True)
class NodeRetries:
    """A call made inside a LangGraph node whose own ``RetryPolicy`` runs it again
    (``retries``: whether it does on an error): the harness does not try such an error again
    itself — one layer retries — and keeps it (``error``) for the tool to raise once the call
    has ended and been recorded (``tools.convert.langchain``)."""

    retries: Callable[[Exception], bool]
    error: Exception | None = None


_NODE: contextvars.ContextVar[NodeRetries | None] = contextvars.ContextVar(
    "trellis_node_retries", default=None
)


@contextlib.contextmanager
def node_retries(retries: Callable[[Exception], bool]) -> Iterator[NodeRetries]:
    """The calls made in the block are inside a node whose ``RetryPolicy`` ``retries`` some
    errors (:class:`NodeRetries`)."""
    node = NodeRetries(retries)
    token = _NODE.set(node)
    try:
        yield node
    finally:
        _NODE.reset(token)


async def kept_file(runtime: Any, tool: str, data: bytes, kind: str | None) -> str:
    """``data`` that ``tool`` returned and that is no text (an image, audio, a PDF) kept as a
    file for the run's user (``Runtime.save_file``: its ``file`` event, the files route),
    named by the tool and its content; what the model reads in its place."""
    kind = kind or "application/octet-stream"
    digest = hashlib.blake2b(data, digest_size=6).hexdigest()
    named = re.sub(r"[^A-Za-z0-9_.-]", "_", tool)
    name = f"{named}-{digest}{mimetypes.guess_extension(kind) or ''}"
    stored = await runtime.save_file(name, data, source=tool, content_type=kind)
    return f"{kind}, {stored.size} bytes: kept for the user as the file {stored.name}"


def for_screen(meta: Any) -> dict[str, Any]:
    """What a result carries for a screen only (:data:`META`) as its outcome keeps it, and so
    its event and the run's journal: bounded as a result's preview is (``events.previewed``,
    marked :data:`META_TRUNCATED` when cut), then its credentials masked as a trace's are
    (``redaction.py``)."""
    shown, cut = previewed(meta)
    kept = {META: REDACTOR.redact_whole(shown)}
    return {**kept, META_TRUNCATED: True} if cut else kept


async def execute(
    tool: Tool,
    args: dict[str, Any],
    *,
    reads: bool,
    within: AbstractAsyncContextManager[Any] | None = None,
) -> tuple[ToolOutcome, Exception | None]:
    """One call of ``tool`` within its time — ``within`` (a run's call: ``Runtime.limited``,
    the tool's ``timeout`` and the run's), else the tool's ``timeout`` — tried again after an
    error that may pass when it ``reads`` (or is idempotent). The outcome, and what the call
    raised: an error (``ERROR``), or out of time a :class:`ToolTimeout` (``TIMEOUT``: for a
    call that does more than read, its effect is unknown — ``metadata["unknown"]``)."""
    attempts = 0

    async def once() -> Any:
        nonlocal attempts
        attempts += 1
        if tool.spec.model_extra and tool.spec.model_extra.get(PAGED):
            return await pages.every_page(tool.spec, args, tool.run)  # every page, as one call
        return await tool.run(args)

    began = time.monotonic()
    retries = retries_of(tool.spec, reads=reads)
    # a read inside a node whose own policy runs it again on the error: that one layer retries
    node = _NODE.get() if retries else None
    try:
        async with within or asyncio.timeout(tool.timeout):
            output = await retried(
                once,
                retries=0 if tool.deferring or tool.retried else retries,
                unless=None if node is None else node.retries,
            )
    except Exception as exc:
        if is_pause_signal(exc):  # it asked a person: the caller lets it through
            return ToolOutcome(tool=tool.name, status=ToolStatus.CANCELLED), exc
        if node is not None and node.retries(exc):
            node.error = exc
        if AgentError.of(exc).category is not ErrorCategory.TIMEOUT:
            failed = ToolOutcome(
                tool=tool.name,
                status=ToolStatus.ERROR,
                output=failed_output(tool.name, exc),
                error_class=type(exc).__name__,
                attempts=attempts,
            )
            return failed, exc
        took = time.monotonic() - began
        text = timed_out(tool.name, took=took, limit=tool.timeout, unknown=not reads)
        late = ToolOutcome(
            tool=tool.name,
            status=ToolStatus.TIMEOUT,
            output=text,
            error_class=type(exc).__name__ if reads else OUTCOME_UNKNOWN,
            attempts=attempts,
            metadata={} if reads else {UNKNOWN: True},
        )
        timeout = ToolTimeout(text, unknown=not reads)
        timeout.__cause__ = exc
        return late, timeout
    if isinstance(output, Sourced):
        cited = [c.model_dump(mode="json", exclude_none=True) for c in output.sources]
        kept: dict[str, Any] = {SOURCES: cited} if cited else {}
        if output.meta:
            kept.update(for_screen(output.meta))
        sourced = ToolOutcome(
            tool=tool.name, output=output.content, attempts=attempts, metadata=kept
        )
        return sourced, None
    return ToolOutcome(tool=tool.name, output=output, attempts=attempts), None


async def retried(
    call: Callable[[], Awaitable[Any]],
    *,
    retries: int,
    left: Callable[[], float | None] | None = None,
    unless: Callable[[Exception], bool] | None = None,
) -> Any:
    """``call()``, tried again up to ``retries`` times after an error that may pass, with a
    jittered backoff — or, when the error says when to come back (``Retry-After``), then: a
    wait longer than the time ``left`` (the run's, the call's) is not waited, the error is
    raised; an error ``unless`` says another layer tries again is raised at once. The caller's
    timeout bounds the whole of it."""

    def passes(exc: BaseException) -> bool:
        if unless is not None and isinstance(exc, Exception) and unless(exc):
            return False  # tried again by whoever ``unless`` says does (a node's policy)
        return may_pass(exc, left)

    def wait(state: RetryCallState) -> float:
        error = state.outcome.exception() if state.outcome is not None else None
        return backoff(state.attempt_number, error)

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(retries + 1),
        retry=retry_if_exception(passes),
        wait=wait,
        sleep=asyncio.sleep,
        reraise=True,
    ):
        with attempt:
            return await call()
    raise AssertionError("unreachable: tenacity returns or raises")  # pragma: no cover


def may_pass(exc: BaseException, left: Callable[[], float | None] | None = None) -> bool:
    """Whether a call that raised ``exc`` is tried again: an error that may pass (its own
    ``retryable``, or its category's) and does not say to come back later than the time
    ``left`` (the run's, the call's). Never a pause."""
    if is_pause_signal(exc) or not isinstance(exc, Exception):
        return False
    if not AgentError.of(exc).retryable:
        return False
    after, remaining = retry_after(exc), (left or _left)()
    return after is None or remaining is None or after <= remaining


def backoff(attempt: int, error: BaseException | None) -> float:
    """How long to wait before trying a call again after its ``attempt``-th try failed with
    ``error``: a random wait under :data:`RETRY_BACKOFF_SECONDS`, doubled for each try, or the
    error's own ``Retry-After`` when longer."""
    waited = random.uniform(0, RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    return max(waited, (retry_after(error) if error is not None else None) or 0.0)


def retry_after(exc: BaseException) -> float | None:
    """When an error says to come back, in seconds: its own ``retry_after``, or the
    ``Retry-After`` header of the HTTP response it carries (seconds; a date is not read)."""
    for held in (exc, exc.__cause__):
        if held is None:
            continue
        said = getattr(held, "retry_after", None)
        response = getattr(held, "response", None)
        headers = getattr(response, "headers", None)
        if said is None and headers is not None:
            said = headers.get("retry-after")
        if said is None:
            continue
        try:
            return max(0.0, float(said))
        except (TypeError, ValueError):
            return None
    return None


def _left() -> float | None:
    """The time the code running now may still take (``Runtime.remaining``), in a run."""
    from trellis.harness.runtime import current  # noqa: PLC0415 - runtime imports tools

    runtime = current()
    return runtime.remaining() if runtime is not None else None


async def invoked(fn: Callable[..., Any], /, **kwargs: Any) -> Any:
    """What ``fn(**kwargs)`` returns: an async function awaited, a sync one run in a worker
    thread (so it blocks neither the run's other work nor its timeout — though a thread,
    once started, cannot be stopped: it runs on after a timeout, its result unused)."""
    if inspect.iscoroutinefunction(fn):
        return await fn(**kwargs)
    result = await asyncio.to_thread(fn, **kwargs)
    return await result if inspect.isawaitable(result) else result


def timed_out(tool: str, *, took: float, limit: float | None, unknown: bool) -> str:
    """What the model reads about a call that ran out of time — its ``limit``, once it ``took``
    that long, or a timeout of its own (after what it took) —: for one that does more than
    read (``unknown``), that it may have taken effect."""
    seconds = limit if limit is not None and took >= limit else round(took, 1)
    text = f"{tool} timed out after {seconds:g}s"
    if unknown:
        text += "; it may or may not have taken effect: check before calling it again"
    return text


def interrupted(tool: str) -> str:
    """What the model reads about a call that does more than read and was running when its
    worker died: whether it took effect is not known."""
    return (
        f"{tool} was interrupted by a crash; it may or may not have taken effect: check "
        "before calling it again"
    )


#: What the model is told after the arguments of its call could not be used.
FIX_ARGUMENTS: Final = "Call it again with arguments that fit its schema."


def not_run(tool: str, problem: str) -> str:
    """What the model reads about a call that was not run for its arguments' ``problem``."""
    return f"{tool} was not run: {problem}. {FIX_ARGUMENTS}"


#: What the model is told of a call whose arguments were refused when the reply that made it
#: reached the model's output limit: the call was cut, which the model cannot see for itself
#: (told an argument was missing, it wrote the same long reply again).
CUT_SHORT: Final = (
    "{tool} was not run: your reply reached the output limit before this call's arguments "
    "were complete ({problem}). Make the call again."
)


def cut_short(tool: str, said: str) -> str | None:
    """What a refusal for a call's arguments (``said``: :func:`not_run`'s) reads as when the
    call was cut at the output limit (:data:`CUT_SHORT`); ``None``: ``said`` is no such
    refusal (the call ran, or was not run for another reason)."""
    start, end = f"{tool} was not run: ", f". {FIX_ARGUMENTS}"
    if not (said.startswith(start) and said.endswith(end)):
        return None
    return CUT_SHORT.format(tool=tool, problem=said[len(start) : -len(end)])


def arguments_of(raw: str | None) -> dict[str, Any] | str:
    """The arguments of a call, from the text the model wrote, as an object — or what is wrong
    with them."""
    try:
        args = json.loads(raw) if raw else {}
    except ValueError as exc:
        return f"its arguments are not valid JSON ({exc})"
    return args if isinstance(args, dict) else "its arguments must be a JSON object"


def arguments_problem(schema: dict[str, Any], args: dict[str, Any]) -> str | None:
    """Why ``args`` do not fit a tool's input ``schema``, or ``None``: a light check — required
    fields, the basic types of the declared ones, unknown fields where none are allowed; the
    tool itself validates the rest (a local tool through pydantic). What every call is checked
    with before it runs (``tools.bridge``), and a reviewer's edited arguments
    (``Agent.resume``). A data reference (an object of :data:`ROWS_KEY` alone) is no value of
    a type yet: its type is checked on the rows it is filled with (``tools.bridge``)."""
    missing = [name for name in schema.get("required") or [] if name not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    properties: dict[str, Any] = schema.get("properties") or {}
    if schema.get("additionalProperties") is False:
        unknown = [name for name in args if name not in properties]
        if unknown:
            return f"unknown argument(s): {', '.join(unknown)}"
    for name, value in args.items():
        expected = (properties.get(name) or {}).get("type")
        allowed = JSON_TYPES.get(expected) if isinstance(expected, str) else None
        if allowed is None or (isinstance(value, dict) and list(value) == [ROWS_KEY]):
            continue
        wrong_bool = isinstance(value, bool) and expected != "boolean"
        if wrong_bool or not isinstance(value, allowed):
            return f"{name} must be of type {expected}"
    return None
