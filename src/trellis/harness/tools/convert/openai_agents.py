"""Harness tools as OpenAI Agents SDK ``FunctionTool``\\ s. Each is enabled per turn only while
the run offers it (``Runtime.offers``: the tool hints' candidates, the memory tools, the tools
already used), so the model sees the tool schemas that fit the task — and none on the turn
after a stall (``tools.bridge.stalled``: the same call refused as a loop), so the model's
reply to ``bridge.STALLED`` is the run's answer, as ``StallGuard``'s last call on LangChain.

The SDK hands a ``FunctionTool`` the model's arguments as the text the model wrote; text that
is not a JSON object is what the model reads back (:func:`arguments_of`), as the SDK's own
``@function_tool`` does it — the call is not run, and the run goes on — rather than an
exception, which ends a run (the SDK raises everything a ``FunctionTool`` raises).

A harness tool's result longer than ``tools.results.MAX_CHARS`` is kept in the run and the
model reads a preview naming where; ``read_file`` (with them, enabled once the run keeps one)
pages it. A harness tool's call repeating an earlier one of its model reply (the same tool, the
same arguments: ``Runtime.repeats``) does not run: the model reads that its result is the
earlier call's (``tools.bridge.same``). An agent's own ``FunctionTool`` is neither: its result
is what its function returned, as the SDK hands it on, and each call it is asked runs
(:func:`governed`)."""

from __future__ import annotations

import asyncio
import copy
import inspect
import io
import json
import weakref
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Final, cast

from agents import FunctionTool
from agents.sandbox.capabilities import Shell
from agents.tool_context import ToolContext

from trellis.contracts import AgentPaused, ToolOutcome, ToolSpec
from trellis.harness import budget
from trellis.harness.bridges.helpers import Helpers, Kind, text_of
from trellis.harness.journal import content_key
from trellis.harness.runtime import Paused, Runtime, current
from trellis.harness.tools import bridge, query, results
from trellis.harness.tools.base import (
    FIX_ARGUMENTS,
    UNDECLARED,
    SideEffects,
    Tool,
    arguments_of,
    not_run,
)
from trellis.harness.tools.convert.openai_local import (
    Carried,
    given_shell,
    run_here,
    with_fields,
)


# what the model reads about arguments that are not an object (``tools.base``, as ``ReAct``)
def sdk_shell(helpers: Helpers | None) -> Any:
    """The SDK's own ``ShellTool`` on the working folder the harness gives the current run's
    agent (``Agent.code``, a ``SandboxSource``: ``openai_local.given_shell``), governed as a
    shell the agent brings is — the name the run's shell is offered by (``Runtime.shell``)."""
    runtime = current()
    source = getattr(runtime.agent, "code", None) if runtime is not None else None
    assert runtime is not None and source is not None  # where the run was given the shell
    made = governed(given_shell(source.command), helpers)
    runtime.shell = made.name
    return made


__all__ = [
    "FIX_ARGUMENTS",
    "WaitsInside",
    "arguments_of",
    "asked_again",
    "convert",
    "governed",
    "held",
    "waits_inside",
]

#: The attribute marking the invoke function of a ``FunctionTool`` the harness made (its calls
#: run through the bridge already): kept by a copy of the tool (``dataclasses.replace``).
MADE: Final = "_trellis_made"
#: The attribute the SDK marks an agent called as a tool with (``Agent.as_tool``), and the one
#: holding that agent.
AGENT_TOOL: Final = "_is_agent_tool"
AGENT_OF_TOOL: Final = "_agent_instance"
#: The attribute marking a ``needs_approval`` policy :func:`held` made (governance's gate).
HELD: Final = "_trellis_held"
#: A ``FunctionTool``'s invoke: the call's context and its arguments as the model wrote them.
Invoke = Callable[[ToolContext[Any], str], Awaitable[Any]]
#: Where the invoke of a tool ``function_tool`` built keeps the tool's own function: under the
#: SDK's failure policy for it (the invoke turns what the function raises into what the model
#: reads, or raises it: ``failure_error_function``).
FUNCTION: Final = "_invoke_tool_impl"


class WaitsInside(AgentPaused):
    """An agent tool's call whose own run the SDK holds paused on an approval of its own (a
    ``needs_approval`` tool of the agent it runs): the call is not over — the SDK pauses the
    calling run on that approval and, approved or rejected, makes the call again to continue
    the run inside. To the bridge it is a pause (nothing journaled, nothing recorded: the
    call made again runs); to the SDK, ``answer`` is what the call returned."""

    def __init__(self, tool: str, answer: Any) -> None:
        super().__init__(f"{tool} waits on an approval inside the agent it runs")
        self.answer = answer


def convert(tools: Sequence[Tool]) -> list[FunctionTool]:
    made = [*(_one(t) for t in tools), *(_reader(*r) for r in results.readers())]
    for tool in made:
        setattr(tool.on_invoke_tool, MADE, True)
    return made


def governed(tool: Any, helpers: Helpers | None = None) -> Any:
    """An agent's own ``FunctionTool`` (one not built with ``h.tools``), its calls run as the
    harness's are — governance (the catalog's risk; the SDK's tool has nowhere to say what it
    does, so without one each call asks), a person when it asks, the journal (a resume does
    not run a call again), its time and its trace — and offered per turn only while the run
    offers it (not one held back at its stall), as a copy: the
    agent's own tool is not changed. Its result is what its function returned, unchanged — an
    image or a file the model sees, a typed result the SDK hands its ``tool_use_behavior``,
    output guardrails and hooks — the record keeping its readable form; a call the journal
    already answered (a call made before a pause) returns the journal's result. An agent
    called as a tool (``Agent.as_tool``) is, with ``helpers``, a native helper of the run for
    each call (:func:`_helped`). Anything else is returned as it is.

    What the tool's own function raises is the call's failure — recorded as one — and then
    the SDK's to tell, as without the harness (:func:`_told`): the model reads what the tool's
    ``failure_error_function`` makes of it (the SDK's default text when it names none), and
    with ``failure_error_function=None``, or a ``FunctionTool`` whose invoke raises, the run
    ends with the error. The run's ``after_tool`` hooks have the last word on what the model
    reads (``bridge.hooked``): a failure they reword is told in their words, the SDK's policy
    deciding whether the run goes on; one they make a result is that result. A call past the
    tool's own ``timeout`` is recorded as timed out
    (:func:`_own_time_is_up`) and is then the SDK's timeout (its text, or its
    ``ToolTimeoutError``). An agent called as a tool is no different: its failure ends its
    child run as failed, and is then told as its own ``failure_error_function`` says (the SDK's
    default text; ``None`` ends the run).

    A tool the SDK runs on this machine (a shell, a patch editor, a computer, a custom tool)
    has each call go through the bridge where the SDK hands it to the tool's own code
    (``tools.convert.openai_local.run_here``)."""
    if not isinstance(tool, FunctionTool):
        return run_here(tool)
    if getattr(tool.on_invoke_tool, MADE, False):
        return tool
    original = tool.on_invoke_tool
    function = getattr(original, FUNCTION, None)
    ran = cast("Invoke", function) if callable(function) else original
    if helpers is not None and getattr(tool, AGENT_TOOL, False):
        ran = _helped(tool, ran, helpers)

    def invoke(context: ToolContext[Any], arguments: str) -> Awaitable[Any]:
        # called in the step in which the SDK starts its own clock for the call (its
        # ``asyncio.wait_for`` around what this returns, for a tool with a ``timeout``): the
        # call is due then, however late the SDK's task for it begins (:func:`_own_time_is_up`)
        return _invoked(tool, original, ran, context, arguments, due=_due(tool))

    setattr(invoke, MADE, True)
    return with_fields(
        tool, on_invoke_tool=invoke, is_enabled=_narrowed(tool.name, tool.is_enabled)
    )


async def _invoked(
    tool: FunctionTool,
    original: Invoke,
    ran: Invoke,
    context: ToolContext[Any],
    arguments: str,
    *,
    due: float | None,
) -> Any:
    """One call of a governed ``FunctionTool`` (:func:`governed`): through the bridge, then
    handed to the SDK as the tool itself would (:func:`_handed_on`). Arguments that are not a
    JSON object, and a call outside a run, are the tool's own to deal with (``original``)."""
    args = arguments_of(arguments)
    runtime = current()
    if isinstance(args, str) or runtime is None:
        return await original(context, arguments)

    session = getattr(tool, "session", None) if getattr(tool, CAPABILITY_TOOL, None) else None

    async def run(given: dict[str, Any]) -> Any:
        if session is not None:  # a capability's tool, bound to the SDK's sandbox
            await with_results(runtime, session)
        try:
            answer = await ran(context, json.dumps(given))
        except asyncio.CancelledError as cut:
            if not _own_time_is_up(runtime, due):
                raise
            raise PastItsOwnLimit(tool.name) from cut
        if waits_inside(context):
            raise WaitsInside(tool.name, answer)
        return answer

    carried = Carried(run)
    try:
        outcome = await bridge.call(
            Tool(own_spec(runtime, tool), carried, confined=shell_of_sandbox(tool)),
            args,
            call_id=context.tool_call_id,
        )
    except WaitsInside as waiting:
        return waiting.answer
    answer = await _handed_on(carried, outcome, original, context, arguments)
    return _readable(tool, context, answer, args)


def _readable(
    tool: FunctionTool, context: ToolContext[Any], answer: Any, args: dict[str, Any]
) -> Any:
    """What the model reads of a sandbox capability's call (:data:`CAPABILITY_TOOL`: a command's
    output): as the tool returned it — unless it is text longer than a model reads whole
    (``results.MAX_CHARS``) and the agent is offered the harness's reader (:func:`reads_kept`):
    then kept in the run as a converted tool's result is (``results.readable``), the model
    reading the stub, its call (``args``) kept with it. An agent's own function's result is
    its own, whatever its length."""
    long = isinstance(answer, str) and not results.fits(answer, results.MAX_CHARS)
    if not long or not getattr(tool, CAPABILITY_TOOL, None):
        return answer
    offered = getattr(getattr(context, "agent", None), "tools", ())
    if not any(map(reads_kept, offered)):
        return answer
    return results.readable(answer, tool.name, call=(tool.name, args))


def reads_kept(tool: Any) -> bool:
    """Whether ``tool`` is the harness's ``read_file`` (``tools.results.readers``, made with the
    run's tools: :func:`convert`): an agent carrying it reads back a result the run keeps."""
    invoke = getattr(tool, "on_invoke_tool", None)
    return getattr(tool, "name", None) == results.READ_FILE and getattr(invoke, MADE, False)


#: The results written into each SDK sandbox session (:func:`with_results`), by their path.
_WRITTEN: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()


async def with_results(runtime: Runtime, session: Any) -> None:
    """The results the run keeps (its conversation's earlier turns' too: ``tools.query.saved``)
    written into ``session`` — the SDK's sandbox a ``SandboxAgent``'s capability is bound to —
    in its workspace at ``.results/<name>`` (``tools.query.KEPT_FOLDER``; the SDK writes
    nowhere outside its workspace) before a command runs there, as the harness's own sandbox
    is given them (``SandboxSource.with_results``): its code reads one whole. Each once per
    session; one that cannot be written is said in a warning."""
    written = _WRITTEN.setdefault(session, set())
    await query.load(runtime)  # those its conversation's earlier turns kept, by reference
    kept = query.saved(runtime)
    for path in [p for p in kept if p not in written]:
        written.add(path)
        where = f"{query.KEPT_FOLDER}/{path.removeprefix(query.KEPT_PREFIX)}"
        try:
            await session.write(Path(where), io.BytesIO(kept[path].encode()))
        except Exception as exc:  # any failure of the SDK's sandbox is said
            # imported here: the sandbox imports the tools
            from trellis.harness.sandbox import EVENT

            runtime.events.warning(EVENT, f"{path} was not written in the sandbox: {exc}")


async def _handed_on(
    carried: Carried, outcome: ToolOutcome, original: Invoke, context: Any, arguments: str
) -> Any:
    """What the SDK is handed of a governed function tool's call: what the tool returned, as
    the SDK takes it from the tool itself — an image or a file the model sees, a typed result
    its ``tool_use_behavior``, guardrails and hooks are handed (the record keeps its readable
    form); a failure of the tool's own, told as the SDK tells it (:func:`_told`); else what the
    bridge says (the journal's result of a call made before a pause, the hooks' word,
    governance's)."""
    hooked = bridge.hooked(outcome)
    if carried.raised and not outcome.ok:
        error = carried.raised[-1]
        said = text_of(outcome.output) if hooked else None
        # a call the SDK cut at the tool's own limit: its cancellation, the SDK's to act on
        cut = error.__cause__ if isinstance(error, PastItsOwnLimit) else None
        return await _told(original, cut or error, context, arguments, said=said)
    return carried.live[-1] if carried.live and outcome.ok and not hooked else outcome.output


#: What a ``SandboxAgent`` capability's own tools do, as governance sees them (the tool
#: catalog's word overrides it), for a tool the SDK's capability made (:data:`CAPABILITY_TOOL`;
#: a function of the agent's own of the same name says nothing): loading a skill and viewing an
#: image read; a command run, typed into, or a patch applied writes — a command announced
#: (:data:`CAPABILITY_SHELLS`), a patch asked once a conversation, as any write. A team that
#: wants every command approved gives ``exec_command`` the risk ``irreversible`` (or an
#: ``approve_when``) in the catalog.
CAPABILITY_SIDE_EFFECTS: Final[dict[str, SideEffects]] = {
    "load_skill": "read",
    "view_image": "read",
    "exec_command": "write",
    "write_stdin": "write",
    "apply_patch": "write",
}
#: The mark of a tool a sandbox capability made (``adapters.openai_agents._governing``): the
#: capability's class.
CAPABILITY_TOOL: Final = "_trellis_capability_tool"
#: The SDK's ``Shell`` capability's tools: its commands run in the run's sandbox, as Claude
#: Code's and Kimi Code's ``Bash``, Deep Agents' ``execute`` and the harness's ``sandbox_exec``
#: do — run unasked and announced (``Tool.confined``), whatever they do. A risk the catalog
#: declares for them (``write``: asked once a conversation; ``irreversible``: every call) or an
#: ``approve_when`` asks as it says. A patch applied to files asks, as their ``Write`` does.
CAPABILITY_SHELLS: Final = frozenset({"exec_command", "write_stdin"})


def shell_of_sandbox(tool: Any) -> bool:
    """Whether ``tool`` is the SDK's sandbox shell (:data:`CAPABILITY_SHELLS`, made by its
    ``Shell`` capability): a tool of another capability, or a function of the agent's own, of
    the same name says what it does itself."""
    made_by = getattr(tool, CAPABILITY_TOOL, None)
    return (
        isinstance(made_by, type) and issubclass(made_by, Shell) and tool.name in CAPABILITY_SHELLS
    )


def own_spec(runtime: Runtime, tool: FunctionTool) -> ToolSpec:
    """An agent's own ``FunctionTool`` as the run's tool set has it (an agent tool: a helper,
    read), else what the tool says of itself (:func:`told`)."""
    return runtime.native.get(tool.name) or told(tool)


def told(tool: Any) -> ToolSpec:
    """What a tool says of itself, as a spec: its description, its schema (a function tool's)
    and — a sandbox capability's tool (:data:`CAPABILITY_TOOL`), whatever the SDK's class of
    it — its risk (:data:`CAPABILITY_SIDE_EFFECTS`), else undeclared."""
    risk = CAPABILITY_SIDE_EFFECTS.get(tool.name) if getattr(tool, CAPABILITY_TOOL, False) else None
    return ToolSpec(
        name=tool.name,
        description=getattr(tool, "description", None) or tool.name,
        input_schema=getattr(tool, "params_json_schema", None) or {"type": "object"},
        side_effects=risk or UNDECLARED,
    )


class PastItsOwnLimit(TimeoutError):
    """A call the SDK cut at its tool's own time limit (``function_tool(timeout=...)``): to
    the bridge a call out of time (recorded so, a write's effect unknown), not tried again —
    the SDK has stopped waiting for it."""

    retryable = False


def _due(tool: FunctionTool) -> float | None:
    """When the SDK stops waiting for a call of ``tool`` starting now, on the event loop's clock
    — as the SDK sets it: ``asyncio.wait_for(task, timeout=tool.timeout_seconds)`` in the step
    that makes the call's coroutine — or ``None`` for a tool with no time limit of its own."""
    limit = tool.timeout_seconds
    return None if limit is None else asyncio.get_running_loop().time() + limit


def _own_time_is_up(runtime: Runtime, due: float | None) -> bool:
    """Whether a call cut short while it ran was cut by the SDK at the tool's own time limit
    (``function_tool(timeout=...)``: the SDK cancels the call's task when its ``wait_for``
    runs out, at ``due`` — :func:`_due`, from the moment the SDK made the call, not from when
    its task began, which a call beside it holding the loop can make late) and not with its
    run (cancelled, out of time)."""
    return (
        due is not None
        and runtime.cancelled is None
        and runtime.remaining() != 0
        and asyncio.get_running_loop().time() >= due
    )


async def _told(
    invoker: Any, error: BaseException, context: Any, arguments: str, *, said: str | None = None
) -> Any:
    """What the SDK makes of ``error``, which a tool's own function raised (the harness has
    recorded the call as failed): raised as it is when the SDK is to act on it itself — a call
    it cut at the tool's time limit, or a tool whose invoke has no failure policy of the SDK's
    (the run ends) — else given to the tool's own invoke in place of its function, which tells
    the model what its ``failure_error_function`` says, or raises. ``said``: what the run's
    ``after_tool`` hooks made the failure say (``bridge.hooked``) — the SDK's policy still
    decides whether the run goes on (it raises, or it tells the model), and what it tells the
    model is the hooks' words in place of its own."""
    if not isinstance(error, Exception) or not callable(getattr(invoker, FUNCTION, None)):
        raise error

    async def failed(_context: Any, _arguments: str) -> Any:
        raise error

    failing = copy.copy(invoker)
    setattr(failing, FUNCTION, failed)
    told = await failing(context, arguments)
    return told if said is None else said


def held(tool: Any, spec: ToolSpec, *, confined: bool = False) -> Any:
    """``tool`` (a ``FunctionTool``) held at the SDK's own approval gate (``needs_approval``)
    whenever governance asks a person about a call of it (``bridge.asks_first``: asked then,
    governance's question): the SDK pauses its run before the call and keeps its
    ``RunState``, and the resume continues it — the approved call runs, the model is not asked
    again. A tool with a gate of its own keeps it; anything else is returned as it is. A
    ``confined`` one (a sandbox's shell) is held only where governance asks of it as it runs
    (:func:`bridge.asks_first`)."""
    if not isinstance(tool, FunctionTool) or tool.needs_approval is not False:
        return tool

    async def asks(_context: Any, args: dict[str, Any], call_id: str) -> bool:
        if not await bridge.asks_first(spec, args, confined=confined, call_id=call_id):
            return False
        runtime = current()
        assert runtime is not None and runtime.pending is not None  # it asked: the run's pause
        if runtime.pending.native_id is None and runtime.pending.key == content_key(
            "approve", spec.name, args
        ):  # this call's: the SDK's handle on it, for the resume to approve
            runtime.pending = runtime.pending.model_copy(update={"native_id": call_id})
        return True

    setattr(asks, HELD, True)
    return with_fields(tool, needs_approval=asks)


def waits_inside(context: ToolContext[Any]) -> bool:
    """Whether the SDK holds the run of the agent tool this call made (``Agent.as_tool``)
    paused on an approval of its own — a ``needs_approval`` tool inside it: what the SDK
    itself reads after the call to pause the calling run (its record of the call's pending
    agent run, ``agents.agent_tool_state``). Never so for any other tool's call."""
    from agents.agent_tool_state import get_agent_tool_state_scope, peek_agent_tool_run_result

    # as the SDK reads it: a call made with its ``ToolContext``, which names the call
    call = context.tool_call if isinstance(context, ToolContext) else None
    held = call is not None and peek_agent_tool_run_result(
        call, scope_id=get_agent_tool_state_scope(context)
    )
    return bool(getattr(held, "interruptions", None))


async def asked_again(item: Any, context: Any) -> bool | None:
    """Whether governance asks now about a call :func:`held` held in an earlier model reply
    (``item``: the SDK's ``ToolApprovalItem`` for it), asked as the gate asks (``True``: asked
    — governance's pause, with its choices; ``False``: it may run). The calls of one reply
    wait at the gate together, and a resumed run keeps each one's pending approval without
    asking the gate again, so the person's answer to the first (an approval for the
    conversation) would never reach the others. ``None``: a call this gate did not hold (your
    own gate's, the SDK's to ask), or one whose arguments it cannot read."""
    tool = next((t for t in item.agent.tools if getattr(t, "name", None) == item.name), None)
    gate = getattr(tool, "needs_approval", None)
    args = arguments_of(item.arguments)
    if not getattr(gate, HELD, False) or isinstance(args, str):
        return None
    assert gate is not None
    return bool(await gate(context, args, item.call_id))


def _narrowed(name: str, own: Any) -> Any:
    """An agent's own tool enabled per turn as it was (``own``: a bool, or a sync or async
    callable) and only while the run offers it (``Runtime.offers``: not one held back at its
    stall, the framework's own tools too)."""

    async def enabled(context: Any, agent: Any) -> bool:
        if not _offered(name):
            return False
        if callable(own):
            given = own(context, agent)
            return bool(await given if inspect.isawaitable(given) else given)
        return bool(own)

    return enabled


def _helped(tool: FunctionTool, invoke: Any, helpers: Helpers) -> Any:
    """An agent tool's ``invoke`` as a helper of the run (``bridges.helpers``): started with the
    call's input, given the memory context for it before it, its tool calls recorded under its
    run while it works, ended with the agent's answer or its error, and what its own run spent
    — the SDK adds it to the calling run's usage — counted toward the run's budget. A pause
    inside leaves it to the next attempt, and stops the calling agent too (the SDK hands the
    agent tool's pause back as an error text); so does an approval of the SDK's own inside it
    (:func:`waits_inside`): the helper stays open, and the call made again ends it."""
    inner = getattr(tool, AGENT_OF_TOOL, None)
    model = getattr(inner, "model", None)

    async def helped(context: ToolContext[Any], arguments: str) -> Any:
        args = arguments_of(arguments)
        task = args.get("input") if isinstance(args, dict) else None
        key = context.tool_call_id
        helper = await helpers.start(
            key, kind=Kind.AGENT_TOOL, name=tool.name, task=str(task or arguments)
        )
        if isinstance(args, dict) and isinstance(task, str):
            arguments = json.dumps({**args, "input": helpers.briefed(helper, task)})
        before = _spent(context.usage)
        try:
            with helpers.working(helper):
                answer = await invoke(context, arguments)
        except Exception as exc:  # a pause leaves it open (``Helpers.end``: the run is pausing)
            await helpers.end(key, error=f"{type(exc).__name__}: {exc}")
            pending = helpers.runtime.pending
            if pending is not None:  # paused inside, the pause wrapped in the SDK's error
                raise Paused(pending.interrupt) from exc
            raise
        finally:
            given, said, cached = (
                a - b for a, b in zip(_spent(context.usage), before, strict=True)
            )
            budget.account(
                helpers.runtime,
                model=model if isinstance(model, str) else None,
                input_tokens=given,
                output_tokens=said,
                cached=cached,
            )
        if helpers.runtime.pending is not None:  # paused inside: the SDK told it as an error text
            raise Paused(helpers.runtime.pending.interrupt)
        if waits_inside(context):  # the run pauses on the SDK's approval: this helper's call
            helpers.held = helper
        else:
            await helpers.end(key, output=text_of(answer))
        return answer

    return helped


def _spent(usage: Any) -> tuple[int, int, int]:
    """A run's usage so far: input, output and cached input tokens."""
    details = getattr(usage, "input_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0)
    return usage.input_tokens, usage.output_tokens, cached


def _one(tool: Tool) -> FunctionTool:
    async def invoke(context: ToolContext[Any], arguments: str) -> str:
        args = arguments_of(arguments)
        if isinstance(args, str):
            return not_run(tool.name, args)
        outcome = _repeat(context, arguments, args)
        if outcome is None:
            outcome = await bridge.call(tool, args, call_id=context.tool_call_id)
        return results.readable(outcome.output, tool.name, call=(tool.name, args))

    return FunctionTool(
        name=tool.name,
        description=tool.spec.description or tool.name,
        params_json_schema=tool.spec.input_schema or {"type": "object", "properties": {}},
        on_invoke_tool=invoke,
        # the schema is the tool's own (MCP, OpenAPI...), not one written for strict mode
        strict_json_schema=False,
        is_enabled=lambda _context, _agent: _offered(tool.name),
    )


def _repeat(context: ToolContext[Any], arguments: str, args: dict[str, Any]) -> ToolOutcome | None:
    """The outcome of a call repeating an earlier one of its model reply (``Runtime.repeats``):
    not run (``bridge.same``); ``None`` for any other call."""
    runtime = current()
    key = (context.tool_call_id, context.tool_name, arguments)
    first = runtime.repeats.pop(key, None) if runtime is not None else None
    if runtime is None or first is None:
        return None
    return bridge.same(runtime, context.tool_name, args, call_id=context.tool_call_id, first=first)


def _reader(
    name: str,
    description: str,
    schema: dict[str, Any],
    answer: results.Answer,
) -> FunctionTool:
    """A tool reading a large result the run keeps (``tools.results.readers``: ``read_file``
    its pages, ``query_result`` SQL over its rows — saving them as a file in a run with no tool
    that runs code), enabled once the run keeps one."""

    async def invoke(context: ToolContext[Any], arguments: str) -> str:
        args = arguments_of(arguments)
        # recorded under the model's id of the call
        ref = context.tool_call_id
        return not_run(name, args) if isinstance(args, str) else await answer(args, ref=ref)

    return FunctionTool(
        name=name,
        description=description,
        params_json_schema=schema,
        on_invoke_tool=invoke,
        strict_json_schema=False,
        is_enabled=lambda _context, _agent: results.kept() and _offered(name),
    )


def _offered(name: str) -> bool:
    """Whether the run offers ``name`` this turn: none after a stall (``bridge.stalled``), so
    the model's next reply answers."""
    runtime = current()
    return runtime is None or (runtime.offers(name) and not bridge.stalled(runtime))
