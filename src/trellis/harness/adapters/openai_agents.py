"""OpenAI Agents SDK ``Agent``\\ s.

* input: a message list, the memory context first as a ``system`` message — the run's to place:
  sent in the user's turn (:func:`_asked_with`), or, with a ``session`` of the developer's own,
  left out of the input that session keeps and said in each model call's instructions
  (:func:`_turn`); the run's skills listing (``skills.told``) is never part of it: it is said
  after the instructions, before the day (:func:`_options`); where memory keeps the
  conversation (no ``session`` given), its recent messages follow as the SDK's own input
  items — messages, ``function_call`` and ``function_call_output`` — as a session replays
  them;
* transcript: the run's new items — its answers, its tool calls and their results — in order;
* run: ``Runner.run``/``Runner.run_streamed`` on a clone of the agent carrying the harness
  tools next to its own (the caller's agent is never changed) — and every agent it can hand off
  to cloned too, recursively, each one's own tools governed (:func:`governed_agents`) — with
  the harness's ``RunHooks`` always (``hooks.openai_agents``): every reply's usage counted
  toward the run's budget, and the run's own ``RunHooks`` (``hooks=``, a framework option)
  called as the SDK calls them;
* history: a ``session``, ``conversation_id``, ``previous_response_id`` or
  ``auto_previous_response_id`` given as a run option is the framework keeping the thread
  (``history``): memory's window is left out, unless the session is kept in RAM only. Given
  none, while memory is on, the run's session is the memory service's thread
  (``bridges.session.MemorySession``), which owns the history the same way;
* helpers: an agent called as a tool (``Agent.as_tool``) is a child run of the run
  (``bridges.helpers``): its call under the catalog's rules, what it spent on the run's budget,
  its run record naming the run, its memory context, tool records and outcome. It runs the
  governed copy of its agent; where the SDK's agent tool cannot be pointed at it, its own tools'
  calls are not governed, which is said once;
* pause: ``trellis.current().ask`` stops the run and a resume re-runs it against the journal,
  its model told which call the person answered about (``bridges.resumed.RESUMED_ASKED``, as a
  resumed Claude session is: a model run again from the same input may decide otherwise);
  that call, made again in other words, runs as it was (``Replay.made``);
  a call governance asks about is held at the SDK's own gate (:func:`_gated`: a
  ``needs_approval`` policy asking governance, ``tools.convert.openai_agents.held``), as are
  the SDK's own ``needs_approval`` tools: they pause with the SDK's ``RunState``, and a resume
  approves or rejects on that state and continues it (``RunState.approve``/``reject``) — the
  other calls governance's gate held in the same reply decided again then, one by one
  (:func:`_decided`: the SDK keeps them waiting and does not ask the gate again). The SDK
  takes no edited arguments and no answer in place of a tool's result, so: a reject carries the
  reviewer's reason (``rejection_message``, the text the model reads); an answer is a reject
  whose message is the answer. An edit of governance's question approves the call on that
  state, and the call runs with the edited arguments (the bridge reads the edit from the
  journal, as for a harness pause); an edit of the SDK's own gate is a reject telling the
  model to call the tool again with the edited arguments — and that call, when the model
  makes it with exactly those arguments, is approved in the same attempt instead of asking
  again;
* framework options: keyword arguments of ``Runner.run``/``run_streamed`` (``max_turns``,
  ``run_config``, ``context``, ``hooks``...), except the ones the harness gives itself
  (:data:`OWN_ARGUMENTS`), which are refused; a call to a tool the model made up is an error
  the model reads (``RunConfig.tool_not_found_behavior``), as on every other adapter.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import functools
import inspect
import io
import json
import logging
import posixpath
import shlex
import types
import weakref
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, cast

from trellis.contracts import (
    ConfigurationError,
    InterruptDecision,
    InterruptResolution,
    PolicyDeniedError,
    ToolError,
    ToolOutcome,
    ToolSpec,
    ToolStatus,
)
from trellis.harness import budget, schedules, snapshots
from trellis.harness import sandbox as boxes
from trellis.harness.adapters.base import (
    Code,
    Extracted,
    HistoryIn,
    Invocation,
    Keeps,
    Left,
    Narrowing,
    NativePause,
    Output,
    ToolFormat,
    helper,
    unique,
)
from trellis.harness.bounded import LRU, SAID_ONCE, Attached
from trellis.harness.bridges.helpers import Helpers, helping
from trellis.harness.bridges.resumed import resumed_call
from trellis.harness.bridges.session import MemorySession, input_items
from trellis.harness.conversation import remembered
from trellis.harness.features import MEMORY_TOOLS
from trellis.harness.gateways import Capability, per_loop
from trellis.harness.history import MEMORY_THREAD, Called, Said, Speaker, answered, marked
from trellis.harness.journal import Pending, governance_held
from trellis.harness.runtime import Runtime, current, reason_of
from trellis.harness.skills import apart, carried, carried_by_tool
from trellis.harness.tools import bridge, query, results
from trellis.harness.tools.base import arguments_of
from trellis.harness.tools.convert.openai_local import through
from trellis.harness.tools.mcp import data_of_listed, side_effects_of
from trellis.harness.tools.query import KEPT_FOLDER, KEPT_PREFIX
from trellis.harness.tools.results import coding_tool

log = logging.getLogger("trellis.harness")

#: ``Runner.run``'s arguments the harness gives itself: the agent (a clone carrying the harness
#: tools) and its input (with the memory context, or the resumed state).
OWN_ARGUMENTS: Final = ("starting_agent", "input")
#: ``Runner.run``'s arguments that keep the conversation on OpenAI's servers: the framework's
#: thread, durable (``history``).
SERVER_THREAD: Final = ("conversation_id", "previous_response_id", "auto_previous_response_id")
#: The raw streaming event that carries a text delta.
TEXT_DELTA = "response.output_text.delta"
#: What the model reads for a call a reviewer edited (the SDK cannot run it with other
#: arguments): call it again with these, and that call runs approved.
EDITED = (
    "A reviewer changed the arguments of this {tool} call, so it was not run. Call {tool} "
    "again with exactly these arguments: {args}"
)


@dataclass(frozen=True, slots=True)
class _Continue:
    """A resume from the SDK's serialised run state."""

    state: dict[str, Any]
    call_id: str | None
    approve: bool
    #: what the model reads instead of the tool's result: a reject's reason, an answer, an edit
    message: str | None = None
    #: an edit: the tool and its edited arguments, approved when the model calls it with them
    tool: str | None = None
    edited: dict[str, Any] | None = None
    #: the person's decision covers the tool's later calls (``remember`` beyond ``"once"``):
    #: the SDK's own ``always_approve``/``always_reject`` for the rest of its run
    always: bool = False


@dataclass(frozen=True, slots=True)
class _Again:
    """A resume that runs the agent again from its input, its model told (``told``) which call
    the person answered about."""

    input: Any
    told: str


@dataclass(frozen=True, slots=True)
class ServerThread:
    """A conversation OpenAI's servers keep (``key``: the run option that names it): durable."""

    key: str


#: What the harness says once when the SDK's own tracing is on (:func:`sdk_tracing_said`).
SDK_TRACING: Final = (
    "the OpenAI Agents SDK's own tracing is on: it exports every run's spans to OpenAI, tool "
    "inputs and outputs and model inputs included (RunConfig.trace_include_sensitive_data "
    "defaults to True), outside the harness's redaction. The harness leaves the SDK's default "
    "as it is; to turn it off call agents.set_tracing_disabled(True) or set "
    "OPENAI_AGENTS_DISABLE_TRACING=1 (or RunConfig(tracing_disabled=True) per run; "
    "RunConfig(trace_include_sensitive_data=False), or "
    "OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA=false, keeps the spans without the data). The "
    "run's own trace is the harness's and the gateway's"
)


@functools.cache
def sdk_tracing_said() -> bool:
    """Warn once, when an agent is wrapped, that the SDK's own tracing — which exports to
    OpenAI, tool inputs and outputs included, unless turned off — is left as the application
    set it (:data:`SDK_TRACING`: the exact switches; ``True`` when said)."""
    from agents.tracing import get_trace_provider

    provider = get_trace_provider()
    disabled = getattr(provider, "_disabled", False)
    if disabled:
        return False
    log.warning(SDK_TRACING)
    return True


if TYPE_CHECKING:
    from trellis.harness.gateways import Bifrost
    from trellis.harness.sandbox.base import Sandbox

#: Bifrost's model providers, per event loop, by gateway (:func:`bifrost_provider`).
_PROVIDERS: weakref.WeakKeyDictionary[Any, LRU[Any, Any]] = weakref.WeakKeyDictionary()
#: How many of them one event loop keeps.
PROVIDERS_KEPT: Final = 8


class OpenAIAgentsAdapter(Keeps):
    name: ClassVar[str] = "openai_agents"
    tool_format: ToolFormat = "openai_agents"
    fixed_tools: bool = False
    narrows: Narrowing = "turn"
    #: its history comes through its session: the run's own, or the memory service's thread
    #: (``bridges.session.MemorySession``), never as messages in the input
    replays_history = False
    #: with memory off and no session, the conversation's earlier turns come as input items
    history_in: HistoryIn = "messages"
    sessions = False

    def __init__(self, target: Any = None) -> None:
        #: the tools the agents declare (:meth:`native`), once read
        self._static: list[ToolSpec] | None = None
        #: the harness's model route, once the agent is wrapped (:meth:`wrapped`)
        self.gateway: Any = None
        if target is not None:  # every agent it reaches can be read, or ``h.wrap`` says why
            reachable(target)

    def wrapped(self, target: Any, options: Mapping[str, Any], gateway: Any) -> None:
        """Where the agent is wrapped (``h.wrap``), with the options every one of its runs is
        given and the harness's model route (``gateway``, kept: who keeps a server-side thread
        depends on it, :meth:`thread_store`): the SDK's own tracing said once
        (:func:`sdk_tracing_said`); a ``session`` its runs would share made each
        conversation's own, or refused when it cannot be (:func:`per_conversation`); a live
        sandbox session or a sandbox state to resume, one sandbox for every user, refused
        (:func:`_one_sandbox`); and what the agents use that their model route cannot carry
        refused (:func:`unserved`)."""
        self.gateway = gateway
        sdk_tracing_said()
        session = options.get("session")
        if session is not None:
            _scoped_id(session)  # refused here when it cannot be one per conversation
        config = options.get("run_config")
        if config is not None:
            _one_sandbox(_coerced(config))
        unserved(gateway, target, dict(options))
        _memory_said(target)

    def names_model(self, target: Any, options: Mapping[str, Any]) -> str | None:
        """The model a run starts with (:func:`_model_of`): its name, a model object's own
        (the SDK's ``model``), or the SDK's default where none is given."""
        from agents.models import get_default_model

        model = _model_of(target, options)
        named = get_default_model() if model is None else getattr(model, "model", model)
        return named if isinstance(named, str) else None

    def thread_store(self, target: Any, options: Mapping[str, Any]) -> Any | None:
        """The run's ``session``, or the conversation OpenAI's servers keep
        (:data:`SERVER_THREAD`) when the run's model route keeps it (:func:`keeps_thread`: a
        route that ignores it keeps none, and memory keeps the history as with no thread);
        else the memory service's thread, the session a run with memory on is given
        (``bridges.session``)."""
        return _thread_store(options, keeps_thread(self.gateway, target, options))

    def own_tools(self, target: Any, sources: Sequence[Any]) -> bool:
        return bool(target.tools or target.handoffs)

    def code(self, target: Any, options: Mapping[str, Any]) -> Code:
        """An agent's own: a sandbox in its run config, or an agent it reaches with a sandbox
        (a ``SandboxAgent``'s capabilities), a hosted code interpreter or a shell tool."""
        boxed = _sandbox_of(options.get("run_config")) is not None
        return "own" if boxed or any(map(_codes, reachable(target))) else "none"

    def carried_skills(self, target: Any) -> tuple[Any, list[Any]]:
        """A ``SandboxAgent``'s ``Skills`` capability's (``skills.openai``), then the skill
        tools' (``skills.function_tools``), of every agent the run can reach
        (:func:`reachable`: one handed off to, one an agent tool runs): the first agent's
        skill tools taken off a copy of it, the harness giving each run the two as its own
        tools are given (``give``); another agent's left on it, reading the run's skills."""
        found: list[Any] = []
        for agent in reachable(target):
            capabilities = getattr(agent, "capabilities", None) or ()
            found += [s for c in capabilities if (s := carried(getattr(c, "lazy_from", None)))]
            found += [s for t in agent.tools if (s := carried_by_tool(_invoked(t)))]
        bound = [(t, carried_by_tool(_invoked(t))) for t in target.tools]
        if any(s is not None for _, s in bound):
            target = target.clone(tools=[t for t, s in bound if s is None])
        return target, found

    def give_skills(self, target: Any, given: Any) -> Any | None:
        """A ``SandboxAgent``'s slot, the SDK's ``Skills`` capability (``skills_openai``, added
        to a copy of the agent); a plain ``Agent`` has none."""
        capabilities = getattr(target, "capabilities", None)
        if capabilities is None:
            return None
        from agents.sandbox.capabilities.skills import Skills

        if any(isinstance(c, Skills) for c in capabilities):
            return target
        from trellis.harness.skills_openai import capability

        return target.clone(capabilities=[*capabilities, capability(given)])

    def steers(self, target: Any) -> bool:
        """Every agent: a steered message joins the input of its next model call
        (``RunConfig.call_model_input_filter``, :func:`_steering`)."""
        return True

    def asks(self, target: Any) -> bool:
        return False  # the SDK pauses for an approval, never for a question of the model's

    def prepare_input(
        self, target: Any, input: Any, context: str | None, history: Sequence[Said] = ()
    ) -> Any:
        system: list[Any] = [{"role": "system", "content": context}] if context else []
        system += [item for said in answered(history) for item in input_items(said)]
        if isinstance(input, str):
            return [*system, {"role": "user", "content": input}] if system else input
        if isinstance(input, list):
            return [*system, *input]
        return [*system, {"role": "user", "content": json.dumps(input, default=str)}]

    async def invoke(self, target: Any, native_input: Any, run: Invocation) -> Any:
        from agents import Runner
        from agents.exceptions import MaxTurnsExceeded

        gated, hooks, options, native_input = await self._prepared(target, native_input, run)
        shell = self._own_shell(target, run)
        async with helping(run.runtime, self.name) as helpers:
            agent = self._agent(target, run, helpers, gated, shell=shell[1] if shell else None)
            try:
                given = await self._input(agent, native_input)
                try:
                    result = await Runner.run(agent, given, hooks=hooks, **options)
                except Exception as refused:
                    if not _shell_refused(shell, refused, run.runtime):
                        raise
                    # the model takes no hosted shell: nothing ran, asked again without it
                    agent = self._agent(target, run, helpers, gated)
                    given = await self._input(agent, native_input)
                    result = await Runner.run(agent, given, hooks=hooks, **options)
                    _without_shell(run.runtime, shell)
                resumed = native_input
                while (state := await _continued(result, resumed, run.runtime)) is not None:
                    resumed = None  # an edited call is approved once
                    result = await Runner.run(agent, state, hooks=hooks, **options)
            except MaxTurnsExceeded as exc:
                result = _at_turn_limit(run.runtime, exc, options)
            # paused on an approval of the SDK's own (its ``interruptions``), an agent tool
            # waiting on one inside it (``tools.convert.openai_agents.waits_inside``) stays
            # open: the resume, which makes its call again, ends it
            helpers.left_open = bool(result.interruptions)
        return result

    async def stream(self, target: Any, native_input: Any, run: Invocation) -> AsyncIterator[Any]:
        from agents import Runner
        from agents.exceptions import MaxTurnsExceeded

        gated, hooks, options, native_input = await self._prepared(target, native_input, run)
        shell = self._own_shell(target, run)
        async with helping(run.runtime, self.name) as helpers:
            agent = self._agent(target, run, helpers, gated, shell=shell[1] if shell else None)
            given = await self._input(agent, native_input)
            result = Runner.run_streamed(agent, given, hooks=hooks, **options)
            streamed = result
            try:
                try:
                    async for delta in _deltas(result):
                        yield delta
                except Exception as refused:
                    if not _shell_refused(shell, refused, run.runtime):
                        raise
                    # the model takes no hosted shell: nothing ran, asked again without it
                    await asyncio.wait({streamed.run_loop_task})  # type: ignore[arg-type]
                    agent = self._agent(target, run, helpers, gated)
                    given = await self._input(agent, native_input)
                    result = streamed = Runner.run_streamed(agent, given, hooks=hooks, **options)
                    async for delta in _deltas(result):
                        yield delta
                    _without_shell(run.runtime, shell)
                resumed = native_input
                while (state := await _continued(result, resumed, run.runtime)) is not None:
                    resumed = None
                    result = streamed = Runner.run_streamed(agent, state, hooks=hooks, **options)
                    async for delta in _deltas(result):
                        yield delta
            except MaxTurnsExceeded as exc:
                result = _at_turn_limit(run.runtime, exc, options)
            finally:
                # cut short (cancelled, out of time), the SDK stops its run without waiting for
                # it: its tool calls end (on the run's stream too) before the helpers close
                assert streamed.run_loop_task is not None  # set by run_streamed
                await asyncio.wait({streamed.run_loop_task})
                await _sandbox_closed(streamed, run.runtime)
            helpers.left_open = bool(result.interruptions)  # as :meth:`invoke` leaves them
        yield Output(result)

    def extract(self, target: Any, output: Any) -> Extracted:
        transcript = said_in(output.new_items)
        pause = None
        if output.interruptions:
            item = output.interruptions[0]
            pause = NativePause(
                value=None,
                native_id=item.call_id,
                state=output.to_state().to_json(),
                tool=item.name,
                args=_asked_about(item),
            )
        return Extracted(answer=output.final_output, transcript=transcript, pause=pause)  # type: ignore[arg-type]

    def resume_input(
        self,
        target: Any,
        native_input: Any,
        pending: Pending,
        resolution: InterruptResolution,
    ) -> Any:
        if pending.native_state is None:
            call = pending.call
            if call is None or pending.interrupt.tool_call is not None:
                return native_input
            # a question a tool asked while it ran: the model makes that call again
            return _Again(native_input, resumed_call(call, call.tool, denied=False, asked=True))
        state, call_id = pending.native_state, pending.native_id
        decision = resolution.decision
        always = remembered(pending.interrupt, resolution)
        # an edit of governance's question: the call runs, edited where it asks again (the
        # bridge reads the person's edit from the journal, as for any harness pause); a
        # rejection of it is refused there alike (:func:`_refused_there`)
        edited = decision is InterruptDecision.EDIT and governance_held(pending)
        refused = _refused_there(pending, resolution, always)
        if decision is InterruptDecision.APPROVE or edited or refused:
            return _Continue(state, call_id, approve=True, always=always and not edited)
        if decision is InterruptDecision.EDIT and pending.interrupt.tool_call is not None:
            tool = pending.interrupt.tool_call.tool
            edited = resolution.payload or {}
            message = EDITED.format(tool=tool, args=json.dumps(edited, default=str))
            return _Continue(
                state, call_id, approve=False, message=message, tool=tool, edited=edited
            )
        if decision is InterruptDecision.ANSWER and resolution.answer is not None:
            answer = resolution.answer
            message = answer if isinstance(answer, str) else json.dumps(answer, default=str)
            return _Continue(state, call_id, approve=False, message=message)
        return _Continue(
            state, call_id, approve=False, message=reason_of(resolution), always=always
        )

    def workdir(self, target: Any, options: Mapping[str, Any]) -> Path | None:
        return None  # no folder of its own: a sandbox's outputs/ are its outputs

    async def outputs(self, runtime: Runtime) -> list[Left]:
        """The files in ``outputs/`` of the sandboxes the run's ``SandboxAgent``\\ s
        worked in (:func:`_watched`): what the SDK's own pre-stop hook read of each sandbox the
        SDK made and deleted, and what a session the app keeps holds now, taken from it once
        kept; and the files beside ``outputs/`` the run's answer names (:func:`_beside_in`)."""
        left = _LEFT.pop(runtime, None)
        if left is None:
            return []
        found = dict(left.staged)
        for session in left.kept:
            found.update(await _left_in(session, runtime, left.answer, now=False))
        return list(found.values())

    async def native(self, target: Any) -> list[ToolSpec]:
        """The tools of every agent the run can reach (:func:`reachable`: ``target``, the agents
        it hands off to and the agents its agent tools run): their function and hosted tools, a
        ``SandboxAgent``'s capabilities' (:func:`_made`), the handoffs themselves
        (``transfer_to_...``), and their MCP servers' tools — listed
        from each server (a server that cannot list them now, not connected, is left out and
        said once). The harness's own tools are not among them."""
        if self._static is None:
            self._static = [spec for agent in reachable(target) for spec in _specs(agent)]
        listed: list[ToolSpec] = []
        for agent in reachable(target):
            for server in agent.mcp_servers:
                listed.extend(await _listed(server))
        return unique([*self._static, *listed])

    def check_options(self, options: Mapping[str, Any]) -> None:
        from agents import Runner
        from agents.lifecycle import RunHooksBase

        own = [key for key in options if key in OWN_ARGUMENTS]
        if own:
            raise ConfigurationError(
                f"framework_options {', '.join(map(repr, own))}: the harness gives Runner.run "
                "its agent and its input itself"
            )
        hooks = options.get("hooks")
        if hooks is not None and not isinstance(hooks, RunHooksBase):
            raise ConfigurationError(
                f"framework_options 'hooks': Runner.run's hooks are the SDK's RunHooks, not "
                f"{type(hooks).__name__} (the harness's own hooks go on h.wrap(hooks=))"
            )
        taken = inspect.signature(Runner.run).parameters
        unknown = [key for key in options if key not in taken]
        if unknown:
            raise ConfigurationError(
                f"framework_options {', '.join(map(repr, unknown))}: Runner.run takes no such "
                f"argument (it takes {', '.join(k for k in taken if k not in OWN_ARGUMENTS)})"
            )

    # ------------------------------------------------------------------ internals
    async def _prepared(
        self, target: Any, native_input: Any, run: Invocation
    ) -> tuple[Mapping[str, ToolSpec], Any, dict[str, Any], Any]:
        """What an attempt runs with, streamed or not, made before its helpers open (options
        the SDK does not take fail the attempt before any helper work): the tools the catalog
        gates, the harness's ``RunHooks`` around the run's own, ``Runner.run``'s options, and
        the input it is given (:func:`_turn`)."""
        runtime = run.runtime
        options = _options(runtime, target, native_input)
        hooks = _hooks(options.pop("hooks", None))
        options = _answered_at_limit(runtime, options, hooks)
        return await _gated(run), hooks, options, _turn(runtime, native_input)

    def _own_shell(self, target: Any, run: Invocation) -> tuple[str, str] | None:
        """The model the run starts with (:func:`_shell_key`) and the name of the harness's
        shell tool, when the run's shell is the SDK's own ``ShellTool`` in that tool's place:
        the run is given the harness's shell by itself (``sandbox.code_for``: the agent has
        none of its own, and no sandbox it was built with), its model takes the SDK's hosted
        tools (not the SDK's chat completions model, which refuses them: :func:`keeps_thread`'s
        reading of it) and has not refused the shell before (:data:`_SHELL_REFUSED`).
        ``None``: the harness's shell tool."""
        runtime = run.runtime
        options = runtime.framework_options
        given = getattr(runtime.agent, "code", None) is not None and runtime.uses("code")
        named = [t.spec.name for t in run.tools if t.feature == "code"]
        if not given or not named or not keeps_thread(self.gateway, target, options):
            return None
        key = _shell_key(target, options)
        return None if key in _SHELL_REFUSED else (key, named[0])

    @staticmethod
    def _agent(
        target: Any,
        run: Invocation,
        helpers: Helpers,
        gated: Mapping[str, ToolSpec],
        *,
        shell: str | None = None,
    ) -> Any:
        # the memory tools (pull, tool_search) go to every agent the run can reach: an agent
        # it hands off to answers from memory as the one it started with
        memory = {t.spec.name for t in run.tools if t.feature in MEMORY_TOOLS}
        shared = [t for t in run.native_tools or () if t.name in memory]
        # an agent handed off to answers the user in the first one's place: the harness's own
        # tools too (scheduling, ``list_runs``, ``ask_user``, the shell), not those given the
        # first agent (its ``openapi()``, ``mcp()`` and tools)
        harness = {t.spec.name for t in run.tools if t.feature in {*MEMORY_TOOLS, *HANDED}}
        handed = [t for t in run.native_tools or () if t.name in harness]
        runtime = run.runtime
        return governed_agents(
            target,
            added=list(run.native_tools or ()),
            shell=shell,
            shared=shared,
            handed=handed,
            agent_id=runtime.agent_id,
            helpers=helpers,
            gated=gated,
            nested=lambda agent, own: _child_config(runtime, agent, own),
        )

    @staticmethod
    async def _input(agent: Any, native_input: Any) -> Any:
        if isinstance(native_input, _Again):
            return native_input.input
        if not isinstance(native_input, _Continue):
            return native_input
        from agents import RunState

        state = await RunState.from_json(agent, _restorable(native_input.state))
        for item in state.get_interruptions():
            if item.call_id != native_input.call_id:
                continue  # still waiting: the run pauses on it next
            if native_input.approve:
                state.approve(item, always_approve=native_input.always)
            else:
                state.reject(
                    item, always_reject=native_input.always, rejection_message=native_input.message
                )
        return state


#: The features of the harness's own tools (``Agent.tools``), which an agent a run hands off to
#: is offered beside the memory tools: scheduling and ``list_runs``, ``ask_user``, the shell.
HANDED: Final[frozenset[str]] = frozenset({"runs", "ask", "code"})
#: The models (:func:`_shell_key`) that refused the SDK's own shell, for this process: their
#: runs are given ``sandbox_exec`` from the first request.
_SHELL_REFUSED: set[str] = set()
#: What a run is told when its model refused the SDK's own shell.
SHELL_REFUSED: Final = (
    "the model {model} takes no hosted shell tool ({why}): the run uses {tool} instead"
)


#: How long a streamed run's end waits for the SDK to close its sandbox (:func:`_sandbox_closed`).
SANDBOX_CLOSE_SECONDS: Final = 30.0


async def _sandbox_closed(result: Any, runtime: Runtime) -> None:
    """The SDK's sandbox of a streamed run, closed before the run ends. A run cut short
    (cancelled, out of time) has the SDK close it in a task of its own once the run's task
    ends (``RunResultStreaming._run_sandbox_cleanup``, idempotent): waited here, never
    cancelled — cancelled while it starts a command, Python 3.12's subprocess waits on pipes
    never connected, without end — at most :data:`SANDBOX_CLOSE_SECONDS`; one still closing
    then is said in a warning and left to finish."""
    closing = asyncio.ensure_future(result._run_sandbox_cleanup())
    done, _ = await asyncio.wait({closing}, timeout=SANDBOX_CLOSE_SECONDS)
    if not done:
        said = f"the sandbox was still closing after {SANDBOX_CLOSE_SECONDS:g}s: left to finish"
        log.warning("run %s: %s", runtime.run_id, said)
        runtime.events.warning(boxes.EVENT, said)


def _shell_key(target: Any, options: Mapping[str, Any]) -> str:
    """The model a run starts with, as the refusals of the SDK's shell are remembered by: its
    name, or a model object's class and name."""
    model = _model_of(target, options)
    if model is None or isinstance(model, str):
        return str(model or "default")
    return f"{type(model).__name__}:{getattr(model, 'model', '')}"


def _shell_refused(shell: tuple[str, str] | None, error: Exception, runtime: Runtime) -> bool:
    """Whether ``error`` may be the model refusing the SDK's shell the harness gave the run
    (``shell``: its model): the SDK's own refusal of a hosted tool (``UserError``), or the
    API's answer to a request it does not take (a 4xx that is not about the key or the rate)
    — with no tool call made yet, so asking again without the shell repeats nothing."""
    from agents.exceptions import UserError
    from openai import APIStatusError

    if shell is None or runtime.repeating[1] or runtime.failing[1] or runtime.pending is not None:
        return False
    if isinstance(error, APIStatusError):
        return 400 <= error.status_code < 500 and error.status_code not in (401, 403, 429)
    return isinstance(error, UserError)


def _without_shell(runtime: Runtime, shell: tuple[str, str] | None) -> None:
    """The run went on without the SDK's shell: said once, and remembered for its model."""
    assert shell is not None
    model, tool = shell
    _SHELL_REFUSED.add(model)
    runtime.shell = None  # the harness's own shell is offered now
    said = SHELL_REFUSED.format(model=model, why="its request was refused", tool=tool)
    log.warning("run %s: %s", runtime.run_id, said)
    runtime.events.warning("openai_shell", said)


def governed_agents(
    target: Any,
    *,
    added: list[Any],
    agent_id: str,
    shared: Sequence[Any] = (),
    handed: Sequence[Any] | None = None,
    helpers: Helpers | None = None,
    gated: Mapping[str, ToolSpec] | None = None,
    nested: Callable[[Any, Any], Any],
    shell: str | None = None,
) -> Any:
    """``target`` and every agent reachable through its handoffs and its agent tools
    (``Agent.as_tool``), each a copy whose own tools are governed
    (``tools.convert.openai_agents.governed``: hooks, the catalog's rules, the journal, and
    offered per turn only while the run offers them: not one held back at its stall), whose MCP
    servers' calls are governed the same way (:class:`GovernedServer`), whose sandbox
    capabilities' tools — made inside the SDK's run (``exec_command``, ``apply_patch``...) —
    are governed as the SDK makes them (:func:`governed_capability`), and whose agent tools
    run the governed copy of their agent — recursively, each agent copied once, so handoffs that
    lead back are kept — ``added`` (the run's tools: those given with ``target`` and the
    harness's) on ``target``'s; ``handed`` (the harness's own tools: ``shared`` where none are
    given) on every agent a handoff leads to from it, which answers the user in its place; and
    ``shared`` (the run's memory tools) on an agent tool's agent and those it hands off to —
    after the agent's own, in the order the agent gives them. A tool an agent carries already
    (its own of the name, or one built with the harness) is not added to it. The harness's
    shell is among them only where no agent the run reaches has one of its own (``code``). A
    ``Handoff`` object (``handoff(agent, ...)``) is kept with all it gives the SDK — its name,
    its input filter, its callback — and hands off to the governed copy of its agent
    (:func:`_handed`). With ``helpers``, each agent tool's call is a helper of the run; its
    child run's config is the one ``nested`` makes of its agent and its own
    (:func:`_child_config`), and its model calls are watched (:func:`_running`). The function
    tools ``gated`` names (those governance may ask about, :func:`_gated`) are held at the
    SDK's own approval gate when it asks (``tools.convert.openai_agents.held``). An agent's own
    model object answers its calls to unknown tools (``openai_sdk.answering``). The agents you
    wrapped are not changed."""
    from trellis.harness.tools.convert.openai_agents import sdk_shell

    onward = list(shared if handed is None else handed)
    if shell is not None:  # the SDK's own ``ShellTool``, in the place of the harness's shell
        theirs = sdk_shell(helpers)
        added = [theirs if t.name == shell else t for t in added]
        onward = [theirs if t.name == shell else t for t in onward]
    copies = _Copies(agent_id, shared, helpers, gated or {}, nested)
    return copies.copied(target, added, onward)


@dataclass(slots=True)
class _Copies:
    """The governed copies :func:`governed_agents` makes, each agent's once."""

    agent_id: str
    shared: Sequence[Any]
    helpers: Helpers | None
    gates: Mapping[str, ToolSpec]
    nested: Callable[[Any, Any], Any]
    #: by the ``id`` of the agent copied
    made: dict[int, Any] = field(default_factory=dict)

    def gate(self, tool: Any) -> Any:
        """``tool``, held at the SDK's own approval gate where governance may ask about it."""
        from trellis.harness.tools.convert.openai_agents import held

        spec = self.gates.get(getattr(tool, "name", ""))
        return tool if spec is None else held(tool, spec)

    def copied(self, agent: Any, extra: Sequence[Any], onward: Sequence[Any]) -> Any:
        """``agent``'s governed copy, ``extra`` after its own tools, and ``onward`` after those of
        every agent a handoff leads to from it."""
        from agents import Agent
        from agents import handoff as sdk_handoff
        from agents.models.interface import Model

        from trellis.harness.adapters.openai_sdk import answering
        from trellis.harness.tools.convert.openai_agents import AGENT_OF_TOOL, governed, reads_kept

        found = self.made.get(id(agent))
        if found is not None:
            return found
        copy = self.made[id(agent)] = agent.clone()
        if isinstance(agent.model, Model):  # a name's is the run config's provider's
            copy.model = answering(agent.model)
        own = []
        for tool in agent.tools:
            inner = getattr(tool, AGENT_OF_TOOL, None)
            ran = (
                _running(tool, self.copied(inner, self.shared, self.shared), self.nested)
                if isinstance(inner, Agent)
                else None
            )
            if inner is not None and ran is None:
                _ungoverned_inside(self.agent_id, tool)
            own.append(self.gate(governed(ran or tool, self.helpers)))
        carried = {getattr(t, "name", None) for t in agent.tools}
        copy.tools = [*own, *(self.gate(t) for t in extra if t.name not in carried)]
        paged = any(map(reads_kept, copy.tools))
        copy.mcp_servers = [GovernedServer.of(s, paged=paged) for s in agent.mcp_servers]
        capabilities = getattr(agent, "capabilities", None)
        if capabilities is not None:  # a SandboxAgent's
            copy.capabilities = [governed_capability(c) for c in capabilities]
        # every handoff a ``Handoff`` object (an ``Agent`` as the SDK makes it one each turn:
        # ``handoff(agent)``), so that each is decided where it is made (:func:`_handed`)
        copy.handoffs = [
            _handed(
                sdk_handoff(h) if isinstance(h, Agent) else h,
                lambda a: self.copied(a, onward, onward),
                self.agent_id,
            )
            for h in agent.handoffs
        ]
        return copy


def governed_capability(capability: Any) -> Any:
    """A ``SandboxAgent``'s capability on the run's copy (the SDK's seam: what its ``tools()``
    makes inside the SDK's run, bound to the run's sandbox — ``exec_command``, ``write_stdin``,
    ``view_image``, ``apply_patch``, ``load_skill``...), each tool governed as the agent's own
    are (``tools.convert.openai_agents.governed``: the catalog, a person when it asks, the
    journal, the record, the stream) without changing what it does; refused before the first
    model call when the model's route would drop it (:func:`_capability_served`). A sandbox
    ``Memory``'s own model calls — its extraction and consolidation agents, run by the SDK when
    the sandbox closes — are made through the run's model route with their usage counted
    (:func:`through_run`). Everything else is the capability's own; the agent's capability is
    not changed."""
    from agents.sandbox.capabilities.memory import Memory

    made = capability.model_copy()
    if isinstance(made, Memory) and made.generate is not None:
        generate = made.generate
        runtime = current()
        assert runtime is not None  # the run's copy of an agent is made inside the run
        provider = _provider_of(runtime)
        made.generate = dataclasses.replace(
            generate,
            phase_one_model=through_run(generate.phase_one_model, provider),
            phase_two_model=through_run(generate.phase_two_model, provider),
        )
    object.__setattr__(made, "__class__", _governing(type(capability)))
    return made


#: What a ``SandboxAgent``'s shell is told once its run keeps a result: the file its code
#: reads (:func:`_with_results`).
KEPT_FILES: Final = (
    f"Each result this run keeps ({KEPT_PREFIX}<name>, which read_file and query_result read) "
    f"is a file in this sandbox too, at {KEPT_FOLDER}/<name> in its workspace: code reads it "
    "whole."
)
#: How many sandbox capability classes are kept in their governed form (:func:`_governing`):
#: the SDK has under ten; one left out is made again.
CAPABILITY_KINDS: Final = 64


@functools.lru_cache(maxsize=CAPABILITY_KINDS)
def _governing(kind: type) -> type:
    """``kind`` (a sandbox ``Capability`` class) whose tools are governed
    (:func:`governed_capability`) and, like the agent's own (:func:`_gated`), held at the SDK's
    approval gate when governance asks — the approved call continues the SDK's paused run, in
    the same sandbox; the run's tool hooks decide first, at the gate (``bridge.asks_first``)."""
    from agents import FunctionTool

    from trellis.harness.tools.convert.openai_agents import (
        governed,
        held,
        marked,
        own_spec,
        shell_of_sandbox,
    )

    class Governing(kind):  # type: ignore[misc,valid-type]
        def tools(self) -> list[Any]:
            own = super().tools()
            marked(own, kind, _writer(self.session), _teller(self.session))
            made = [governed(tool) for tool in own]
            runtime = current()
            # the SDK makes them as it prepares the run's sandbox agent, in ``Runner.run``
            assert runtime is not None
            return [
                held(tool, own_spec(runtime, tool), confined=shell_of_sandbox(tool))
                if isinstance(tool, FunctionTool)
                else tool
                for tool in made
            ]

        def sampling_params(self, sampling_params: dict[str, Any]) -> dict[str, Any]:
            asked = super().sampling_params(sampling_params)
            _capability_served(self, sampling_params.get("model"), asked)
            return asked

        def bind(self, session: Any) -> None:
            super().bind(session)
            runtime = current()
            assert runtime is not None  # the SDK binds the run's sandbox inside the run
            _watched(runtime, session)

        async def instructions(self, manifest: Any) -> str | None:
            own = await super().instructions(manifest)
            if not issubclass(kind, Shell):
                return own
            # which of the files its commands write the user is given, as a library's shell
            # is told after its own words (``sandbox.DELIVERED``); that the folder goes with
            # the turn only where the SDK made the session (it deletes it as the run ends): one
            # the app keeps (``SandboxRunConfig(session=...)``) outlives the run
            runtime = current()
            assert runtime is not None  # the SDK asks inside the run
            given = _sandbox_of(runtime.framework_options.get("run_config"))
            kept = (
                given.get("session")
                if isinstance(given, Mapping)
                else getattr(given, "session", None)
            )
            said = boxes.WORKS_IN if kept is not None else boxes.DELIVERED
            # where its code finds the results the run keeps, once it keeps one
            # (:func:`_with_results`) — a run without ``results`` reads none of them
            journal = runtime.replay.journal
            held = query.saved(runtime) or journal.result_refs
            files = KEPT_FILES if held and results.used(runtime) else None
            return "\n".join(part for part in (own, said, files) if part)

    from agents.sandbox.capabilities.shell import Shell

    Governing.__name__ = Governing.__qualname__ = kind.__name__
    return Governing


def _writer(session: Any) -> Any:
    """What writes the run's kept results into ``session``, the SDK's sandbox a capability's
    tools are bound to (:func:`_with_results`); ``None`` for a capability bound to none."""
    return None if session is None else functools.partial(_with_results, session=session)


def _teller(session: Any) -> Any:
    """What a command of the SDK's shell in ``session`` is told after it (:func:`_said_after`);
    ``None`` for a capability bound to no sandbox."""
    return None if session is None else functools.partial(_said_after, session=session)


class _Box:
    """The SDK's sandbox ``session`` as the harness reads one of its own after a command
    (``SandboxSource.outputs_said``): a POSIX command run in its working directory (the run
    config's ``cwd`` in its workspace), its output as text."""

    def __init__(self, session: Any, cwd: str) -> None:
        self.session, self.cwd = session, cwd

    async def exec(self, command: str, *, timeout: float | None = None) -> Any:  # noqa: ASYNC109
        here = f"cd {shlex.quote(self.cwd)} && " if self.cwd else ""
        found = await self.session.exec(here + command, timeout=timeout)
        return types.SimpleNamespace(stdout=found.stdout.decode("utf-8", errors="replace"))


@functools.cache
def _look() -> boxes.SandboxSource:
    """What reads an SDK sandbox as the harness reads its own after a command: no provider of
    its own, only its readings (:class:`_Box`), told apart from the run's own sandbox's."""
    look = boxes.sandbox()
    look.place = "openai_agents"
    return look


def _folder_of(runtime: Runtime) -> str:
    """The SDK's sandbox's working directory in its workspace (the run config's ``cwd``)."""
    given = _sandbox_of(runtime.framework_options.get("run_config"))
    return getattr(given, "cwd", None) or ""


def _box_of(runtime: Runtime, session: Any) -> Sandbox:
    """``session`` as the harness's readings take a sandbox: they only run commands in it."""
    return cast("Sandbox", _Box(session, _folder_of(runtime)))


async def _said_after(runtime: Runtime, given: Mapping[str, Any], *, session: Any) -> str | None:
    """What a command of the SDK's shell in ``session`` (``given``: its arguments) is told with
    its result, as a command of the harness's own sandbox is (``SandboxSource.outputs_said``):
    a file it left beside ``outputs/``, or wrote by a path it names outside the workspace, is
    not the user's — noted for the run's end too (``sandbox.left_out``). A sandbox that cannot
    be read is said in a warning, the command's result as it was."""
    try:
        box, command = _box_of(runtime, session), str(given.get("cmd") or "")
        return await _look().outputs_said(runtime, box, command)
    except Exception as exc:  # any failure of the SDK's sandbox is said
        runtime.events.warning(boxes.EVENT, f"the sandbox was not read after its command: {exc}")
        return None


#: The results written into each SDK sandbox session (:func:`_with_results`), by their path.
_WRITTEN: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()


async def _with_results(runtime: Runtime, *, session: Any) -> None:
    """The results the run keeps (its conversation's earlier turns' too: ``tools.query.saved``)
    written into ``session`` — the SDK's sandbox a ``SandboxAgent``'s capability is bound to —
    in its workspace at ``.results/<name>`` (``tools.query.KEPT_FOLDER``; the SDK writes
    nowhere outside its workspace) before a call of the capability's tool runs there, as the
    harness's own sandbox is given them (``SandboxSource.with_results``): its code reads one
    whole. Each once per session; one that cannot be written is said in a warning."""
    written = _WRITTEN.setdefault(session, set())
    await query.load(runtime)  # those its conversation's earlier turns kept, by reference
    kept = query.saved(runtime)
    for path in [p for p in kept if p not in written]:
        written.add(path)
        where = f"{KEPT_FOLDER}/{path.removeprefix(KEPT_PREFIX)}"
        try:
            await session.write(Path(where), io.BytesIO(kept[path].encode()))
        except Exception as exc:  # any failure of the SDK's sandbox is said
            runtime.events.warning(boxes.EVENT, f"{path} was not written in the sandbox: {exc}")
    try:  # what its commands leave beside outputs/ is what is new from here (``_said_after``)
        await _look().seen(runtime, _box_of(runtime, session))
    except Exception as exc:  # any failure of the SDK's sandbox is said
        runtime.events.warning(boxes.EVENT, f"the sandbox was not read before its command: {exc}")


@dataclass
class _Sessions:
    """What one attempt of a run left in the sandbox sessions its ``SandboxAgent``\\ s were
    bound to (:func:`_watched`)."""

    #: every session watched, once each (several capabilities bind the same one)
    watched: list[Any] = field(default_factory=list)
    #: the files read of the sessions the SDK made, at their pre-stop hook (:func:`_left_in`)
    staged: dict[tuple[bool, str], Left] = field(default_factory=dict)
    #: the sessions the app keeps, which outlive the run: read when it ends
    kept: list[Any] = field(default_factory=list)
    #: what the run answered with (:func:`_answered`); ``None``: it paused, or has not ended
    answer: Any = None


#: Each attempt's sandbox sessions (:class:`_Sessions`), until its outputs are read. Kept on the
#: attempt: a session's hooks hold the attempt (:class:`Attached`).
_LEFT: Attached[Runtime, _Sessions] = Attached("sandbox_sessions")


def _watched(runtime: Runtime, session: Any) -> None:
    """``session``, a sandbox the SDK just bound a capability of ``runtime``'s run to, watched
    for what its commands write in ``outputs/`` (``Adapter.outputs``): one the SDK made for the
    run — and deletes when the run ends or pauses, its workspace kept in a snapshot to resume
    from — read at its pre-stop hook (the SDK's seam to act before a session stops, where its
    ``Memory`` flushes), the last read of each file winning; one the app keeps for its
    conversation (``SandboxRunConfig(session=...)``), never stopped by the SDK, read once the
    run succeeds."""
    sessions = _LEFT.setdefault(runtime, _Sessions())
    if any(seen is session for seen in sessions.watched):
        return
    sessions.watched.append(session)
    given = _sandbox_of(runtime.framework_options.get("run_config"))
    if given is not None and getattr(given, "session", None) is session:
        sessions.kept.append(session)
        return

    async def staged() -> None:
        sessions.staged.update(await _left_in(session, runtime, sessions.answer, now=True))

    session.register_pre_stop_hook(staged)


async def _left_in(
    session: Any, runtime: Runtime, answer: Any, *, now: bool
) -> dict[tuple[bool, str], Left]:
    """What the run left for its user in ``session``: the files of its ``outputs/``
    (:func:`_outputs_in`) and those beside it the ``answer`` names (:func:`_beside_in`)."""
    found = [
        *await _outputs_in(session, runtime, now=now),
        *await _beside_in(session, runtime, answer, now=now),
    ]
    return {(f.beside, f.name): f for f in found}


async def _beside_in(session: Any, runtime: Runtime, answer: Any, *, now: bool) -> list[Left]:
    """The files the run wrote beside ``outputs/`` in ``session``'s working directory that its
    ``answer`` names, read as a harness's sandbox is (``SandboxSource.beside``): ``now``, or
    when they are kept; none for a run that has not answered. Never raises, as
    :func:`_outputs_in`: a sandbox that cannot be read is said in a warning."""
    if answer is None:
        return []
    box, found = _box_of(runtime, session), []
    try:
        named = await _look().beside(runtime, box, answer)
    except Exception as exc:  # any failure of the SDK's sandbox is said
        runtime.events.warning(boxes.EVENT, f"the sandbox was not read for its files: {exc}")
        return []
    for size, name in named:
        read = functools.partial(_read_from, session, posixpath.join(_folder_of(runtime), name))
        if now and size <= boxes.OUTPUT_MAX_BYTES:
            read = functools.partial(_given, await _outcome(read))
        found.append(Left(name, size, read, beside=True))
    return found


async def _outputs_in(session: Any, runtime: Runtime, *, now: bool) -> list[Left]:
    """The files in ``outputs/`` of ``session``'s working directory (the run config's ``cwd`` in
    its workspace), at any depth (hidden folders left out), each by its path there: read
    ``now`` (the session is about to be deleted) or when they are kept, and then taken from it
    (a session that outlives the run). Never raises — a pre-stop hook that raised would leave
    the SDK's sandbox running: a listing that fails is said in a warning (no ``outputs/`` is no
    file), a read that fails when its file is kept."""
    from agents.sandbox.errors import ExecNonZeroError
    from agents.sandbox.files import EntryKind

    folder = posixpath.join(_folder_of(runtime), boxes.OUTPUTS)
    try:
        entries = await session.ls(folder)
    except ExecNonZeroError:
        return []  # no such folder: nothing written there
    except Exception as exc:  # any failure of the SDK's sandbox is said
        runtime.events.warning(boxes.EVENT, f"the sandbox's {folder}/ was not read: {exc}")
        return []
    found: list[Left] = []
    listed = [(posixpath.basename(e.path), e) for e in entries]
    while listed:  # at any depth, hidden folders left out: each file by its path below the folder
        name, entry = listed.pop(0)
        path = posixpath.join(folder, name)
        if entry.kind is EntryKind.DIRECTORY and not posixpath.basename(name).startswith("."):
            try:
                below = await session.ls(path)
            except Exception as exc:  # any failure of the SDK's sandbox is said
                runtime.events.warning(boxes.EVENT, f"the sandbox's {path}/ was not read: {exc}")
                continue
            listed += [(posixpath.join(name, posixpath.basename(e.path)), e) for e in below]
        if entry.kind is not EntryKind.FILE:
            continue
        read = functools.partial(_read_from, session, path)
        if now:
            read = functools.partial(_given, await _outcome(read))
        taken = None if now else functools.partial(_taken_from, session, path, runtime)
        found.append(Left(name, entry.size, read, taken))
    return found


async def _read_from(session: Any, path: str) -> bytes:
    """The file at ``path`` in ``session``, at most the largest output kept; a failure is the
    tools' (``sandbox._kept`` says it in a warning)."""
    try:
        return bytes(await session.read_bounded(path, max_bytes=boxes.OUTPUT_MAX_BYTES))
    except Exception as exc:  # any failure of the SDK's sandbox
        raise ToolError(str(exc), source="tools") from exc


async def _outcome(read: Callable[[], Any]) -> bytes | ToolError:
    """What ``read`` reads, or how it failed: read before the sandbox is gone."""
    try:
        return await read()
    except ToolError as exc:
        return exc


async def _given(outcome: bytes | ToolError) -> bytes:
    if isinstance(outcome, ToolError):
        raise outcome
    return outcome


async def _taken_from(session: Any, path: str, runtime: Runtime) -> None:
    """The file at ``path`` taken from ``session``, the app's, once kept for the user: its
    conversation's next run does not give it again — a failure said in a warning."""
    try:
        await session.rm(path)
    except Exception as exc:  # any failure of the SDK's sandbox is said
        runtime.events.warning(boxes.EVENT, f"{path} was kept but left in the sandbox: {exc}")


def _capability_served(capability: Any, model: Any, asked: Mapping[str, Any]) -> None:
    """Refuse, as the SDK prepares the run's sandbox agent (before its first model call), a
    capability whose tools or request parameters (``asked``) its model's route drops: a name
    the harness routes through Bifrost, which serves it on chat completions only
    (:func:`_whole`), which keeps function tools only and no Responses parameter (a
    ``Compaction``'s ``context_management``)."""
    from agents.exceptions import UserError
    from agents.models.chatcmpl_converter import Converter

    if not isinstance(model, str):
        return
    runtime = current()
    assert runtime is not None  # the SDK prepares the run's sandbox agent inside the run
    gateway = runtime.agent.harness.model_gateway
    route = _route_of(gateway, runtime.framework_options)
    if route is None or not routes(route, model) or _whole(gateway, model):
        return
    found = [f"its request parameters ({', '.join(asked)})"] if asked else []
    for tool in capability.tools():
        try:
            Converter.tool_to_openai(tool)
        except UserError:
            found.append(f"its tool {getattr(tool, 'name', type(tool).__name__)!r}")
    if found:
        raise ConfigurationError(
            f"the sandbox capability {type(capability).__name__} needs the Responses API, and "
            f"Bifrost serves {model!r} through chat completions, which would drop "
            f"{' and '.join(found)}: use a model Bifrost serves on the Responses API "
            "(openai/...), or leave the capability out"
        )


def through_run(model: Any, provider: Any) -> Any:
    """A sandbox ``Memory``'s model (its ``phase_one_model``/``phase_two_model``) asked through
    the model route of the run whose sandbox it summarises: a name, through ``provider`` (the
    run's, :func:`_provider_of` — the route it was made with, so a sandbox you keep and close
    after the run still asks through it), each reply's
    usage counted toward the budget of the run it is asked in and its call watched for a
    stall. Two of one name are the same model (the SDK compares a session's memory configs).
    A model object is your own: as it is."""
    return _through_run_class()(model, provider) if isinstance(model, str) else model


def _provider_of(runtime: Runtime) -> Any:
    """The model provider of ``runtime``'s run as the harness routes it (:func:`_routed`): its
    ``RunConfig.model_provider``, on Bifrost for the names a ``MultiProvider`` leaves to its
    default provider."""
    from agents import RunConfig

    gateway = runtime.agent.harness.model_gateway
    route = _route_of(gateway, runtime.framework_options)
    if route is not None:
        return routed_provider(cast("Bifrost", gateway), route)
    given = runtime.framework_options.get("run_config")
    return (RunConfig() if given is None else _coerced(given)).model_provider


@functools.cache
def _through_run_class() -> type:
    from agents.models.interface import Model

    from trellis.harness.hooks.openai_agents import counted

    class ThroughRun(Model):  # type: ignore[misc]
        def __init__(self, name: str, provider: Any) -> None:
            self.name = name
            self._provider = provider

        def __eq__(self, other: object) -> bool:
            return isinstance(other, ThroughRun) and other.name == self.name

        def __hash__(self) -> int:
            return hash(self.name)

        def _model(self) -> Any:
            return self._provider.get_model(self.name)

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            runtime = current()
            if runtime is None:  # after its run: asked through the run's route, no run to count
                return await self._model().get_response(*args, **kwargs)
            step = f"openai_agents:memory:{self.name}"
            runtime.model_started(step)
            try:
                response = await self._model().get_response(*args, **kwargs)
            finally:
                runtime.model_ended(step)
            counted(runtime, self.name, response.usage)
            return response

        def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            # the SDK's ``Model`` interface; its memory agents are not streamed
            return cast("AsyncIterator[Any]", self._model().stream_response(*args, **kwargs))

    return ThroughRun


def _memory_said(target: Any) -> None:
    """Say once, where an agent is wrapped, of a sandbox ``Memory`` that generates memories:
    its consolidation agent writes the memory files in the sandbox with tools the SDK makes
    for it outside any seam the harness has, so those writes are the SDK's own, not governed or
    recorded (its model calls go through the run: :func:`through_run`)."""
    from agents.sandbox.capabilities.memory import Memory

    for agent in reachable(target):
        for capability in getattr(agent, "capabilities", None) or ():
            if isinstance(capability, Memory) and capability.generate is not None:
                _said_memory(agent.name)


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent name, of the most recent
def _said_memory(name: str) -> None:
    log.warning(
        "the sandbox agent %r has a Memory that generates memories: its model calls go through "
        "the run's model route and budget, but the SDK's consolidation agent writes the memory "
        "files in the sandbox itself, with tools the harness cannot reach, so those writes are "
        "not governed or recorded (Memory(generate=None) reads memories only; the memory "
        "service keeps long-term memory governed)",
        name,
        extra={"agent": name},
    )


async def _gated(run: Invocation) -> dict[str, ToolSpec]:
    """The run's tools — the harness's and the agents' own — whose calls governance may ask a
    person about, as the catalog says now (``Governance.may_ask``), by name: these are held at
    the SDK's own approval gate, so an approved call continues the paused run — the run's tool
    hooks decide first, at the gate (``bridge.asks_first``). Any other tool the SDK runs as
    ever (a call it cannot read the arguments of is not held for a person); a call the catalog
    starts asking about later in the run, and one a tool hook rewrites or asks about, pause as
    a harness pause does."""
    runtime = run.runtime
    own = [t.spec for t in run.tools if not t.confined]  # a confined write is announced
    specs = {s.name: s for s in [*runtime.native.values(), *own]}
    governance = runtime.agent.harness._governance(runtime.tenant)
    asks = await governance.may_ask(list(specs.values()), agent_id=runtime.agent_id)
    return {name: specs[name] for name in asks}


class GovernedServer:
    """An OpenAI agent's MCP server as the harness runs it: every call of its tools inside a
    run goes through the bridge (``tools.bridge.call``: hooks, the catalog's rules — its tools'
    annotations as they were listed for their risk —, a person when governance asks, the
    journal, the record), the server itself as it was (connected, listed, its prompts and
    resources read, cleaned up by its owner). A tool's own error (the server's result) is the
    result the model reads, as before. A call the server could not take (the call itself
    raised) is recorded as the call's failure and is then the SDK's to tell, as without the
    harness: the model reads what the server's — else the agent's — ``failure_error_function``
    makes of it, and with ``failure_error_function=None`` the run ends with the error — the
    model reading the words of the run's ``after_tool`` hooks instead when they reworded the
    failure, and the result when they made it one (``bridge.hooked``). A call that pauses
    the run raises out of the SDK's run whatever that function is. Made by
    :meth:`of`, a subclass of the SDK's ``MCPServer`` built when first needed."""

    @staticmethod
    def of(server: Any, *, paged: bool = False) -> Any:
        """``server`` governed (a server already governed is kept as it is) — ``paged``: on an
        agent offered the harness's reader of a kept result (``tools.convert.openai_agents``
        ``.reads_kept``), where a result too large to read whole is kept and the model reads a
        stub naming where."""
        cls = _governed_server()
        return server if isinstance(server, cls) else cls(server, paged=paged)


#: The attribute of the error a failed MCP call raised holding what the run's ``after_tool``
#: hooks made the call say (``bridge.hooked``): the SDK tells the model of that error in these
#: words (:func:`_worded`).
WORDED: Final = "_trellis_worded"


def _worded(error: BaseException) -> str | None:
    """What the run's hooks made an MCP call's failure say, for ``error`` as the SDK hands it to
    a ``failure_error_function``: the error the call raised, or the SDK's own error raised from
    it (``AgentsException(...) from``); ``None`` when they said nothing of it."""
    for held in (error, error.__cause__):
        said = getattr(held, WORDED, None)
        if isinstance(said, str):
            return said
    return None


#: The SDK's ``MCPServer`` method that says how a failed call is told to the model, which the
#: governed server wraps (a private name: checked where the class is made).
FAILURE_FUNCTION: Final = "_get_failure_error_function"


def _wraps_failure_function(server: type) -> None:
    """Refuse an SDK whose ``MCPServer`` no longer has :data:`FAILURE_FUNCTION`: the governed
    server's override of it would never be called, and a pause inside an MCP call would become
    an error text the model reads instead of stopping the run."""
    if not hasattr(server, FAILURE_FUNCTION):
        raise ConfigurationError(
            f"this OpenAI Agents SDK's MCPServer no longer has {FAILURE_FUNCTION}, which the "
            "harness wraps so a pause inside an MCP call stops the run: use a tested SDK "
            "release (docs/versioning.md)"
        )


@functools.cache
def _governed_server() -> type:
    """The governed server's class (``adapters.openai_sdk``: it subclasses the SDK's
    ``MCPServer``, so it is loaded when first needed), on an SDK that still has the private
    method it overrides (:func:`_wraps_failure_function`)."""
    from agents.mcp import MCPServer

    from trellis.harness.adapters.openai_sdk import GovernedMCPServer

    _wraps_failure_function(MCPServer)
    return GovernedMCPServer


#: The name of the agent an agent tool's (``Agent.as_tool``) invoke runs, in its code.
RUNS_AGENT: Final = "self"
#: The names of the run config and the ``RunHooks`` its child run is given, in its code.
CHILD_CONFIG: Final = "run_config"
CHILD_HOOKS: Final = "hooks"


def _running(tool: Any, agent: Any, nested: Callable[[Any, Any], Any]) -> Any | None:
    """An agent tool (``Agent.as_tool``) as a copy that runs ``agent`` — the governed copy of
    its own — with everything else as it was given (its input, its run options, its output
    extractor): ``None`` when its invoke is not of the shape this SDK release builds (its own
    agent then runs as it is, said once). Its child run is given the config ``nested`` makes
    of ``agent`` and the tool's own ``run_config`` (:func:`_child_config`) in place of the
    calling run's, and the harness's ``RunHooks`` around its own ``hooks`` —
    every model call of the child watched for a stall (its usage the agent tool's helper
    counts: ``tools.convert.openai_agents._helped``)."""
    from agents import FunctionTool

    from trellis.harness.hooks.openai_agents import ChildModelHooks
    from trellis.harness.tools.convert.openai_agents import AGENT_OF_TOOL, AGENT_TOOL

    invoker = tool.on_invoke_tool
    impl = getattr(invoker, "_invoke_tool_impl", None)
    code = getattr(impl, "__code__", None)
    closes = {RUNS_AGENT, CHILD_CONFIG, CHILD_HOOKS}
    if not isinstance(tool, FunctionTool) or code is None or not closes <= set(code.co_freevars):
        return None
    assert impl is not None
    cells = dict(zip(code.co_freevars, impl.__closure__ or (), strict=True))
    given = {
        RUNS_AGENT: agent,
        CHILD_CONFIG: nested(agent, cells[CHILD_CONFIG].cell_contents),
        CHILD_HOOKS: ChildModelHooks(cells[CHILD_HOOKS].cell_contents),
    }
    closure = tuple(
        types.CellType(given[name]) if name in given else cell for name, cell in cells.items()
    )
    running = types.FunctionType(code, impl.__globals__, impl.__name__, impl.__defaults__, closure)
    running.__kwdefaults__ = impl.__kwdefaults__
    copied_invoker = copy.copy(invoker)
    copied_invoker._invoke_tool_impl = running
    made = dataclasses.replace(tool, on_invoke_tool=copied_invoker)
    copied_invoker._function_tool = made
    setattr(made, AGENT_TOOL, True)
    setattr(made, AGENT_OF_TOOL, agent)
    return made


#: The field of the SDK's ``Handoff`` that holds the agent a ``handoff(agent, ...)`` hands off
#: to (a weak reference; the SDK's own run state finds the agent by it). The SDK has no public
#: way to read it, so it is checked where an agent is wrapped (:func:`handed_to`).
HANDOFF_AGENT: Final = "_agent_ref"


def handed_to(handoff: Any) -> Any | None:
    """The agent a ``Handoff`` object hands off to, as the SDK keeps it (:data:`HANDOFF_AGENT`);
    ``None`` for one built by hand, which names none before it runs. An SDK whose ``Handoff``
    no longer has that field is refused: its agents would run ungoverned."""
    from agents import Handoff

    if HANDOFF_AGENT not in {f.name for f in dataclasses.fields(Handoff)}:
        raise ConfigurationError(
            "this OpenAI Agents SDK's Handoff no longer says the agent it hands off to "
            f"({HANDOFF_AGENT}), so that agent's tools cannot be governed: hand off to the "
            "Agent itself, or use a tested SDK release (docs/versioning.md)"
        )
    ref = getattr(handoff, HANDOFF_AGENT, None)
    return ref() if callable(ref) else None


def _handed(handoff: Any, copied: Callable[[Any], Any], agent_id: str) -> Any:
    """A ``Handoff`` object as the run's copy: everything it gives the SDK kept, the agent it
    returns when invoked replaced by that agent's governed copy (``copied``) — and the agent it
    names (:func:`handed_to`) the copy too, which the SDK's run state finds it by on a resume.
    One built by hand, which names no agent before it runs, is governed from the moment it
    hands off; its agent's tools are not of the run's tool set before then (said once).

    Each handoff is a call at the decision point (``openai_local.through``: the run's hooks,
    the catalog's rules, a person when it asks, the budget, the journal and the trajectory),
    under its tool name, with the arguments the model wrote (none when they are not a JSON
    object: a typed handoff's own input check reads its text, as the SDK's alone does, an untyped
    one hands off); the handoff is made where the call runs. The SDK has no way for a handoff
    to tell its model it was not made — what its invoke raises ends the run — so a handoff
    that is not to be made (denied, rejected, past the budget, refused) ends the run with
    ``PolicyDeniedError`` saying why (:func:`_not_handed`).
    A handoff made before a resume (the journal's record) is made again, as decided then."""
    from agents import Agent

    target = handed_to(handoff)
    governed_target = copied(target) if isinstance(target, Agent) else None
    if governed_target is None:
        _hidden_handoff(agent_id, str(getattr(handoff, "agent_name", "")))
    original = handoff.on_invoke_handoff
    name = handoff.tool_name

    async def invoke(context: Any, input_json: str | None = None) -> Any:
        handed: list[Any] = []
        args = arguments_of(input_json or "{}")
        # not an object: the handoff decided on as one of none; its own input check (a typed
        # one's) reads the model's text, as the SDK's alone does, an untyped one ignores it
        shown = args if isinstance(args, dict) else {}

        async def run(given: dict[str, Any]) -> dict[str, Any]:
            said = input_json if given == shown else json.dumps(given)  # a hook's, an approver's
            returned = await original(context, said)
            # the copy is held here (the SDK's handle on it is weak), the one ``copied`` gives
            handed.append(governed_target if returned is target else copied(returned))
            return {"assistant": handed[-1].name}  # what the SDK tells the model

        await through(name, shown, run, on_refusal=functools.partial(_not_handed, name))
        if not handed:  # its record from before a resume: made again, as decided then
            await run(shown)
        return handed[-1]

    made = dataclasses.replace(handoff, on_invoke_handoff=invoke)
    if governed_target is not None:
        setattr(made, HANDOFF_AGENT, weakref.ref(governed_target))
    return made


def _not_handed(name: str, said: str) -> Any:
    """A handoff the decision point did not make (``said``: why, as a call's refusal says it):
    the run ends with it, one log line with the run's id."""
    runtime = current()
    log.info("run %s: the handoff %s was not made", runtime.run_id if runtime else None, name)
    raise PolicyDeniedError(said, source="tools", details={"tool": name})


def _refused_there(pending: Pending, resolution: InterruptResolution, always: bool) -> bool:
    """Whether a rejection of governance's own question (``governance_held``; an edit is
    alike) is the bridge's to apply: the SDK makes the call, which asks again where the bridge
    reads the person's answer from the journal and refuses it there — on the run's record,
    the model reading why. One rejected for good (``always``) is the SDK's."""
    rejected = resolution.decision is InterruptDecision.REJECT
    return rejected and not always and governance_held(pending)


def _sandbox_of(config: Any) -> Any:
    """The sandbox a run config names, given as an object or as the dict ``Runner.run`` takes."""
    return (
        config.get("sandbox") if isinstance(config, Mapping) else getattr(config, "sandbox", None)
    )


def _codes(agent: Any) -> bool:
    """Whether an OpenAI ``agent`` runs code of its own: a ``SandboxAgent``'s capabilities, a
    hosted code interpreter, a shell tool (hosted or local)."""
    from agents import CodeInterpreterTool, LocalShellTool, ShellTool

    shells = (CodeInterpreterTool, LocalShellTool, ShellTool)
    return getattr(agent, "capabilities", None) is not None or any(
        isinstance(t, shells) for t in agent.tools
    )


def _invoked(tool: Any) -> Any:
    """What a tool runs when it is called (a ``FunctionTool``'s), else ``None``."""
    return getattr(tool, "on_invoke_tool", None)


def reachable(target: Any) -> list[Any]:
    """``target`` and every agent it can reach: those it hands off to (an ``Agent``, or the
    agent a ``Handoff`` object names: :func:`handed_to`) and those its agent tools run,
    recursively, each once."""
    from agents import Agent

    from trellis.harness.tools.convert.openai_agents import AGENT_OF_TOOL

    found: dict[int, Any] = {}
    pending = [target]
    while pending:
        agent = pending.pop()
        if id(agent) in found:
            continue
        found[id(agent)] = agent
        for handoff in agent.handoffs:
            to = handoff if isinstance(handoff, Agent) else handed_to(handoff)
            if isinstance(to, Agent):
                pending.append(to)
        inner = (getattr(tool, AGENT_OF_TOOL, None) for tool in agent.tools)
        pending.extend(i for i in inner if isinstance(i, Agent))
    return list(found.values())


def _specs(agent: Any) -> list[ToolSpec]:
    """One agent's own tools, as specs: its sandbox capabilities' (:func:`_made`, whatever the
    SDK's class of each), its function tools (the harness's left out), its hosted tools (a
    hosted MCP server's allowed tools by name, from it), its handoffs."""
    from agents import Agent, FunctionTool, Handoff, HostedMCPTool

    from trellis.harness.tools.convert.openai_agents import AGENT_TOOL, MADE, told

    found = [told(tool) for tool in _made(agent)]
    for tool in agent.tools:
        if isinstance(tool, FunctionTool):
            if getattr(tool.on_invoke_tool, MADE, False):
                continue  # the harness's own
            spec = told(tool)
            found.append(helper(spec) if getattr(tool, AGENT_TOOL, False) else spec)
        elif isinstance(tool, HostedMCPTool):
            config = dict(tool.tool_config)
            allowed = config.get("allowed_tools")
            names = allowed if isinstance(allowed, list) else []
            server = str(config.get("server_label") or tool.name)
            found.extend(ToolSpec(name=str(n), source="mcp", server=server) for n in names)
        else:  # a hosted tool, a computer, a shell: by its name
            found.append(ToolSpec(name=str(tool.name), description=type(tool).__name__))
    for handoff in agent.handoffs:
        if isinstance(handoff, Agent):
            name, said = Handoff.default_tool_name(handoff), handoff.handoff_description
            schema = None
        else:
            name, said = handoff.tool_name, handoff.tool_description
            schema = handoff.input_json_schema or None
        found.append(helper(ToolSpec(name=name, description=said or name, input_schema=schema)))
    return found


class _Unstarted:
    """What a sandbox capability is bound to while its tools are made before the run
    (:func:`_made`), in the place of the sandbox the SDK makes and binds inside the run: a pty,
    as the SDK's own sandboxes have (``write_stdin``); nothing else — a capability that needs
    more of it is left out."""

    def supports_pty(self) -> bool:
        return True


def _made(agent: Any) -> list[Any]:
    """A ``SandboxAgent``'s capabilities' tools, as the SDK makes them (``Capability.tools()``,
    on a copy of each bound to :class:`_Unstarted`), each marked its capability's
    (``CAPABILITY_TOOL``); none for any other agent. A capability whose tools cannot be made
    before its sandbox is (:func:`_unmade`) is left out of the run's tool set — its tools are
    governed all the same as the SDK makes them in the run (:func:`governed_capability`)."""
    from trellis.harness.tools.convert.openai_agents import CAPABILITY_TOOL

    made: list[Any] = []
    for capability in getattr(agent, "capabilities", None) or ():
        bound = capability.clone()
        try:
            bound.bind(_Unstarted())
            tools = bound.tools()
        except Exception as exc:
            _unmade(type(capability).__name__, type(exc).__name__)
            continue
        for tool in tools:
            with contextlib.suppress(AttributeError, TypeError):
                setattr(tool, CAPABILITY_TOOL, type(capability))
        made.extend(tools)
    return made


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per capability and reason
def _unmade(capability: str, reason: str) -> None:
    log.info(
        "a sandbox capability's tools could not be made before its sandbox is: they are left "
        "out of the tool hints and the catalog, and governed as the SDK makes them in the run",
        extra={"capability": capability, "reason": reason},
    )


#: The MCP servers whose tools could not be listed for the run's tool set (said once each).
_UNLISTED: set[str] = set()


async def _listed(server: Any) -> list[ToolSpec]:
    """An MCP server's tools, as the server lists them now (``[]``: it cannot, said once)."""
    try:
        tools = await server.list_tools()
    except Exception as exc:
        if server.name not in _UNLISTED:
            _UNLISTED.add(server.name)
            log.info(
                "an MCP server's tools could not be listed for the run's tool set: they are "
                "left out of the tool hints and the catalog until it can",
                extra={"server": server.name, "reason": type(exc).__name__},
            )
        return []
    return [
        ToolSpec(
            name=tool.name,
            description=tool.description or tool.name,
            input_schema=dict(tool.input_schema or {"type": "object"}),
            source="mcp",
            server=server.name,
            side_effects=side_effects_of(tool.annotations),
            **data_of_listed(tool),
        )
        for tool in tools
    ]


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent and handoff, of the most recent
def _hidden_handoff(agent_id: str, to: str) -> None:
    log.warning(
        "a Handoff object built by hand names no agent until it is invoked: that agent's own "
        "tools are governed once it hands off, but are not of the run's tool set (tool hints, "
        "catalog) before (use handoff(agent, ...), or hand off to the Agent itself)",
        extra={"agent_id": agent_id, "handoff": to},
    )


def _ungoverned_inside(agent_id: str, tool: Any) -> None:
    """Say once when an agent tool's agent has tools of its own the harness did not make and
    the agent tool could not be pointed at the governed copy: the SDK runs that agent itself,
    so their calls are not governed."""
    from agents import FunctionTool

    from trellis.harness.tools.convert.openai_agents import AGENT_OF_TOOL, MADE

    inner = getattr(tool, AGENT_OF_TOOL, None)
    plain = [
        t.name
        for t in getattr(inner, "tools", ())
        if isinstance(t, FunctionTool) and not getattr(t.on_invoke_tool, MADE, False)
    ]
    if plain:
        _said_inside(agent_id, tool.name, ", ".join(plain))


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent and agent tool, of the most recent
def _said_inside(agent_id: str, tool: str, tools: str) -> None:
    log.warning(
        "an agent called as a tool runs its own tools inside the SDK, where the harness cannot "
        "govern them: hand off to the agent instead, or give its tools to the agent calling it",
        extra={"agent_id": agent_id, "agent_tool": tool, "tools": tools},
    )


def _options(runtime: Runtime, target: Any, native_input: Any) -> dict[str, Any]:
    """``Runner.run``'s options: the run's framework options — a ``run_config`` given as a dict
    made the SDK's ``RunConfig`` as ``Runner.run`` makes it (:func:`_coerced`), a ``session``
    the agent was wrapped with made the conversation's own (:func:`per_conversation`) — with
    the memory service's thread as the session (``bridges.session``) when the run keeps no
    thread of its own and memory is on, the run's skills listing (``Runtime.skills_said``)
    after each agent's instructions and before the day — where the SDK's own ``Skills``
    capability puts its listing, never beside the question —, the rest of the pushed context
    said in the user's turn (:func:`_asked_with`) — or, with a session of the developer's own
    (:func:`_yours`), after the instructions and the day (:func:`_instructed`; its input is
    given without it, :func:`_turn`) —, the model names routed through Bifrost when it serves
    the harness (:func:`_routed`), and the model of a run resumed from its input told which
    call the person answered about (:class:`_Again`)."""
    options = dict(runtime.framework_options)
    given = options.get("run_config")
    if given is not None:
        options["run_config"] = _coerced(given)
    session = options.get("session")
    if session is not None and session is runtime.agent.framework_options.get("session"):
        options["session"] = per_conversation(session, runtime.conversation)
    gateway = runtime.agent.harness.model_gateway
    kept = _thread_store(options, keeps_thread(gateway, target, options))
    if runtime.run_memory is not None and kept is MEMORY_THREAD:
        options["session"] = MemorySession(runtime)
    skills = runtime.skills_said
    # what it is told of schedules, then the day (``schedules.dated``): the run's own agent's
    told = _instructed(
        _instructed(_told_unknown_tools(options, given), skills),
        schedules.dated(runtime),
        schedules.dated(runtime, commands=False),
    )
    if _yours(runtime):
        asked = _instructed(told, apart(runtime.pushed_context or "", skills))
    else:
        asked = _asked_with(runtime, told, _question(native_input, runtime.pushed_context))
    again = native_input.told if isinstance(native_input, _Again) else None
    return _answering(
        _routed(runtime, target, _usage_asked(_steering(runtime, asked, again), target))
    )


def _coerced(config: Any) -> Any:
    """A ``run_config`` as ``Runner.run`` takes it: a ``RunConfig``, or a dict of its fields,
    made one the SDK's way (its own ``TypeError`` for a field it does not have)."""
    from agents.run_config import _coerce_run_config

    return _coerce_run_config(config)


@dataclass(frozen=True, slots=True)
class TurnLimit:
    """A run the SDK stopped at its turn limit (``MaxTurnsExceeded``) with no answer of its
    closing call (:func:`_answered_at_limit`), as its outcome: what it did up to there
    (``new_items``, the SDK's ``run_data``) and no final output of the SDK's — the run ends
    ``PARTIAL`` (:func:`_at_turn_limit`), its answer the last thing its model said, if it said
    anything."""

    final_output: Any
    new_items: list[Any]
    interruptions: tuple[Any, ...] = ()


def _at_turn_limit(runtime: Runtime, error: Any, options: Mapping[str, Any]) -> TurnLimit:
    """The SDK's outcome of a run that reached its ``max_turns`` (``error``: its
    ``MaxTurnsExceeded``) and was not answered at it (:func:`_answered_at_limit`), as the
    harness ends it: ``PARTIAL`` (:func:`_limited`), its answer the last message the model
    wrote (``None`` when it wrote none)."""
    items = list(error.run_data.new_items)  # the SDK's, set wherever it raises the error
    said = [s.content for s in said_in(items) if s.role is Speaker.ASSISTANT and s.content]
    _limited(runtime, options)
    return TurnLimit(final_output=said[-1] if said else None, new_items=items)


def _limited(runtime: Runtime, options: Mapping[str, Any]) -> None:
    """A run stopped at its ``max_turns``, said: the turn limit is the
    run's budget of turns, a ``step_limit`` warning (as Claude's and Kimi's own limits are) and
    the budget's — the run ends ``PARTIAL``."""
    from agents.run_config import DEFAULT_MAX_TURNS

    limit = options.get("max_turns", DEFAULT_MAX_TURNS)
    stopped = f"its turn limit (max_turns={limit}) was reached"
    log.warning("run %s stopped: the turn limit (%s) was reached", runtime.run_id, limit)
    runtime.events.warning("step_limit", f"stopped: {stopped}")
    runtime.budget_spent = stopped


def _answered_at_limit(runtime: Runtime, options: dict[str, Any], hooks: Any) -> dict[str, Any]:
    """The options with a run that reaches its ``max_turns`` answering: the SDK's own
    ``error_handlers["max_turns"]`` — unless the run gives its own, which answers it as in the
    SDK — makes one call more of the model, told the limit is reached (``budget.LIMIT``, as
    ``ReAct``'s step limit tells it) and offered no tool, and its reply is the run's answer
    (``PARTIAL``: :func:`_limited`). The SDK stops a run there only after a reply that called
    tools, so the run has no answer yet, as Claude's and Kimi's limits ask theirs once more when
    nothing answers. That call is made as the run's next one would be: the instructions its last
    call was given before the run's input filter (a ``SandboxAgent``'s as its sandbox made
    them), everything the run said and did, its filter, model route and hooks; a reply that
    still calls a tool is not run, and the run ends as at the limit (:func:`_at_turn_limit`),
    as it does with no call where the run's budget is spent (``budget.reached``)."""
    from agents import Agent, RunConfig, Runner
    from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError
    from agents.run_config import DEFAULT_MAX_TURNS

    theirs = options.get("error_handlers") or {}
    if "max_turns" in theirs:
        return options
    config = options.get("run_config") or RunConfig()
    given: Any = config.call_model_input_filter  # the harness's own, always (:func:`_options`)
    instructions: list[str | None] = [None]

    async def kept(data: Any) -> Any:  # the instructions as the SDK gives the run's call
        instructions[0] = data.model_data.instructions
        filtered = given(data)
        return await filtered if inspect.isawaitable(filtered) else filtered

    async def answered(data: Any) -> Any:
        if budget.reached(runtime) is not None:
            return None  # its budget spent: no call more (:func:`_at_turn_limit`)
        agent = data.run_data.last_agent
        closing = Agent(
            name=agent.name,
            instructions=instructions[0],
            model=agent.model,
            model_settings=dataclasses.replace(agent.model_settings, tool_choice=None),
            output_type=agent.output_type,
        )
        limit = options.get("max_turns", DEFAULT_MAX_TURNS)
        told: Any = {"role": "user", "content": budget.LIMIT.format(limit=limit)}
        try:
            result = await Runner.run(
                closing,
                [*data.run_data.history, told],
                hooks=hooks,
                max_turns=1,
                context=options.get("context"),
                run_config=dataclasses.replace(config, sandbox=None),
            )
        except (MaxTurnsExceeded, ModelBehaviorError):
            return None  # it called a tool: ended at the limit (:func:`_at_turn_limit`)
        _limited(runtime, options)
        return result.final_output

    handled = {**theirs, "max_turns": answered}
    kept_config = dataclasses.replace(config, call_model_input_filter=kept)
    return {**options, "run_config": kept_config, "error_handlers": handled}


def _told_unknown_tools(options: dict[str, Any], given: Any) -> dict[str, Any]:
    """The options with a call to a tool the model made up answered as an error the model
    reads, so the run goes on — as on every other adapter — and not a ``ModelBehaviorError``
    that ends it: the SDK's own ``RunConfig.tool_not_found_behavior="return_error_to_model"``
    (its message: ``Tool '<name>' not found.``) — unless the run says its own (``given``: the
    ``run_config`` as it was given; a dict naming the field, or a ``RunConfig`` whose value is
    not the field's default — the one value a ``RunConfig`` object cannot tell from unset). The
    calls that field does not cover: :func:`_answering`."""
    from agents import RunConfig

    config = options.get("run_config") or RunConfig()
    default = next(f.default for f in dataclasses.fields(RunConfig) if f.name == UNKNOWN_TOOLS)
    if (isinstance(given, Mapping) and UNKNOWN_TOOLS in given) or getattr(
        config, UNKNOWN_TOOLS
    ) != default:
        return options
    told = dataclasses.replace(config, tool_not_found_behavior="return_error_to_model")
    return {**options, "run_config": told}


def _answering(options: dict[str, Any]) -> dict[str, Any]:
    """The options (their ``run_config`` set: :func:`_told_unknown_tools`) with the calls the SDK
    raises for whatever its ``tool_not_found_behavior`` says answered too, in the models the
    run's config gives (``openai_sdk.answering``; an agent's own model object on its copy,
    :func:`governed_agents`) — unless the run says such a call ends it."""
    from agents.models.interface import Model

    from trellis.harness.adapters.openai_sdk import answering, answering_provider

    config = options["run_config"]
    if getattr(config, UNKNOWN_TOOLS) != "return_error_to_model":
        return options
    model = answering(config.model) if isinstance(config.model, Model) else config.model
    provider = answering_provider(config.model_provider)
    told = dataclasses.replace(config, model=model, model_provider=provider)
    return {**options, "run_config": told}


#: The ``RunConfig`` field that says what a call to a tool the model made up does.
UNKNOWN_TOOLS: Final = "tool_not_found_behavior"


def _child_config(runtime: Runtime, agent: Any, own: Any) -> Any:
    """The run config of an agent tool's child run (``Agent.as_tool``): the tool's own
    ``run_config`` — else the calling run's as it was given, as the SDK passes it on — with
    what the harness gives every model call of the run that is not the calling conversation's:
    the model route (:func:`_routed`), the day (:func:`_dated`) and a made-up tool's error
    (:func:`_told_unknown_tools`, unless it says its own). The messages steered into the
    conversation, the memory context the run was pushed and why a computer action did not run
    are the calling run's, and are not given to the child (its helper is given its own
    memory context, ``bridges.helpers``)."""
    from agents import RunConfig

    theirs = runtime.framework_options.get("run_config") if own is None else own
    options: dict[str, Any] = {"run_config": RunConfig() if theirs is None else _coerced(theirs)}
    told = _told_unknown_tools(options, theirs)
    return _answering(_routed(runtime, agent, _usage_asked(_dated(runtime, told), agent)))[
        "run_config"
    ]


def _filtered(options: dict[str, Any], change: Callable[[Any, Any], Any]) -> dict[str, Any]:
    """The options with ``change`` made to the input of each model call (its
    ``ModelInputData``: the items and the instructions; and the agent making it), after the
    run's own filter (``RunConfig.call_model_input_filter``). Only the model's input changes;
    the input a session keeps does not."""
    from agents import RunConfig

    config = options.get("run_config") or RunConfig()
    theirs = config.call_model_input_filter

    async def changed(data: Any) -> Any:
        given = data.model_data
        if theirs is not None:
            given = theirs(data)
            if inspect.isawaitable(given):
                given = await given
        return change(given, data.agent)

    return {**options, "run_config": dataclasses.replace(config, call_model_input_filter=changed)}


def _question(native_input: Any, context: str | None) -> Any:
    """What this run asked — the content of the last user message of the input the harness
    made (``prepare_input``: after the memory context's system message), as a resumed run's
    saved state holds it too — or ``None`` when it cannot be read."""
    if isinstance(native_input, _Again):
        native_input = native_input.input
    elif isinstance(native_input, _Continue):
        native_input = native_input.state.get("original_input")
    if not isinstance(native_input, list):
        return None
    items = [i for i in native_input if isinstance(i, dict)]
    start = next(
        (
            n
            for n, i in enumerate(items)
            if i.get("role") == "system" and i.get("content") == context
        ),
        0,
    )
    asked = [i for i in items[start:] if i.get("role") == "user"]
    return asked[-1].get("content") if asked else None


def _asked_with(runtime: Runtime, options: dict[str, Any], question: Any = None) -> dict[str, Any]:
    """The options with the pushed context sent as the first part of the user's turn, marked
    off (``history.marked``), as ``ReAct``'s and ``create_agent``'s
    (``middleware.with_question``), and not as a system message of its own (:func:`_filtered`).
    Haiku, a question 14 products match: given the context as its own system message it
    answered for one of them 9 times in 10, given it in the user's turn it asked which one was
    meant. The turn is this run's question (``question``: its content, :func:`_question`) —
    the first user message after the context that says it, wherever the run's
    ``session_input_callback`` put the earlier turns —, else the last user message after the
    context. The run's skills listing is not sent with it (said after the instructions:
    :func:`_options`); a context that is only the listing leaves the turn as it is."""
    from agents.run_config import ModelInputData

    context = runtime.pushed_context
    if not context:
        return options
    memory = runtime.run_memory is not None

    def asked(given: Any, _agent: Any) -> Any:
        items: list[Any] = list(given.input)
        at = next(
            (
                n
                for n, i in enumerate(items)
                if isinstance(i, dict) and i.get("role") == "system" and i.get("content") == context
            ),
            None,
        )
        after = range(at + 1, len(items)) if at is not None else range(0)
        users = [n for n in after if isinstance(items[n], dict) and items[n].get("role") == "user"]
        said_it = [n for n in users if question is not None and items[n].get("content") == question]
        found = said_it[0] if said_it else users[-1] if users else None
        if at is None or found is None:
            return given
        rest = apart(context, runtime.skills_said)
        if rest:
            said = _told_with(items[found].get("content"), rest, memory=memory)
            items[found] = {**items[found], "content": said}
        del items[at]
        return ModelInputData(input=items, instructions=given.instructions)

    return _filtered(options, asked)


def _told_with(said: Any, context: str, *, memory: bool) -> list[Any]:
    """The user's turn's content ``said``, as its parts, after the pushed ``context`` marked
    off (``history.marked``: as memory's only with ``memory``) — and the freshness note the
    context carries after it, a part of its own, as a thread the framework keeps is told it
    (``middleware._stale_noted``), not in the context before it (``snapshots.parted``): the
    user's words stay a part as they gave them, as the SDK alone sends them."""
    told, note = snapshots.parted(context)
    parts = said if isinstance(said, list) else [{"type": "input_text", "text": str(said)}]
    noted = [{"type": "input_text", "text": note}] if note is not None else []
    ahead = [{"type": "input_text", "text": marked(told, memory=memory)}] if told else []
    return [*ahead, *parts, *noted]


def _restorable(state: Mapping[str, Any]) -> dict[str, Any]:
    """A paused run's saved SDK state (``RunState.to_json``) as ``RunState.from_json`` takes it
    back on any model route: the earlier answers its input holds as the harness gave them
    (:func:`_written`). openai-agents saves an assistant message of a run's input in the
    Responses shape — ``output_text`` parts and a ``status``, no ``type``
    (``RunState._serialize_input``) — which its own Chat Completions conversion refuses
    ("Unhandled item type or structure"): a chat's later turn on a Chat Completions route (a
    gateway, an OpenAI-compatible endpoint), paused at the SDK's gate, ended ERROR on its
    resume."""
    given = state.get("original_input")
    if not isinstance(given, list):
        return dict(state)
    return {**state, "original_input": [_written(item) for item in given]}


def _written(item: Any) -> Any:
    """An assistant message of a saved run's input as the harness wrote it (``bridges.session.
    input_items``: its role and its text), where the SDK's saving gave it ``output_text`` parts
    and a ``status`` and no ``type``; any other item as it is — an output message of the SDK's
    own (its ``type`` and ``id`` said) among them."""
    if not isinstance(item, Mapping) or item.get("role") != "assistant" or "type" in item:
        return item
    parts = item.get("content")
    if not isinstance(parts, list) or not all(
        isinstance(p, Mapping) and p.get("type") == "output_text" for p in parts
    ):
        return item
    return {"role": "assistant", "content": "".join(str(p.get("text", "")) for p in parts)}


def _yours(runtime: Runtime) -> bool:
    """Whether the run's session is the developer's own (``framework_options={"session":
    ...}``, per run or on ``h.wrap``), not the memory service's thread the harness gives it
    (``bridges.session.MemorySession``, which keeps nothing the SDK adds): their session keeps
    the input the SDK is given as each turn, and replays it on the turns after."""
    return runtime.framework_options.get("session") is not None


def _turn(runtime: Runtime, native_input: Any) -> Any:
    """The input ``Runner.run`` is given: ``native_input`` — with a session of the developer's
    own (:func:`_yours`), without the pushed memory context ``prepare_input`` put first (a run
    resumed from its input, :class:`_Again`, the same; one continued from the SDK's run state
    has its first attempt's input): that session keeps only the conversation, as without the
    harness — no turn replays an earlier turn's context, and a session that matches what it
    keeps to what the model was sent (the SDK's ``OpenAIResponsesCompactionSession``) finds
    it — and each model call is told the context in its instructions instead
    (:func:`_options`)."""
    context = runtime.pushed_context
    if not context or not _yours(runtime):
        return native_input
    if isinstance(native_input, _Again):
        return dataclasses.replace(native_input, input=_turn(runtime, native_input.input))
    if isinstance(native_input, _Continue):
        return native_input
    return [item for item in native_input if item != {"role": "system", "content": context}]


def _dated(runtime: Runtime, options: dict[str, Any]) -> dict[str, Any]:
    """The options with the day it is said after each agent's instructions
    (``snapshots.today``: the run's start, the same line for every model call of the run, the
    instructions before it the same from day to day, as a prompt cache keeps them)."""
    return _instructed(options, snapshots.today(runtime))


def _instructed(
    options: dict[str, Any], said: str | None, uncommanded: str | None = None
) -> dict[str, Any]:
    """The options with ``said`` after each agent's instructions on every model call (the
    SDK's own per-call instructions, ``ModelInputData.instructions``), the input as it is;
    the options as they are when there is nothing to say. An agent offered no tool that runs
    the run's commands (``results.coding_tool``: one a run hands off to may have none) is told
    ``uncommanded`` in its place, where given: ``said`` without what speaks of commands."""
    from agents.run_config import ModelInputData

    if not said:
        return options

    def instructed(given: Any, agent: Any) -> Any:
        commands = uncommanded is None or coding_tool() in {t.name for t in agent.tools}
        told = "\n\n".join(
            part for part in (given.instructions, said if commands else uncommanded) if part
        )
        return ModelInputData(input=given.input, instructions=told)

    return _filtered(options, instructed)


def _steering(runtime: Runtime, options: dict[str, Any], again: str | None) -> dict[str, Any]:
    """The options with the messages steered into the run (``Runtime.steered``) joining the
    input of each model call where they were taken, as the user's (:func:`_filtered`): the SDK
    keeps a filter's input for that call only, so each call is given them again, in place.
    ``again``: what a run resumed from its input is told first, the same way (no session keeps
    it); and so is why a computer action did not run (``openai_local.unsaid``)."""
    from agents.run_config import ModelInputData

    from trellis.harness.tools.convert.openai_local import unsaid

    kept: list[tuple[int, dict[str, Any]]] = []
    said = [again] if again else []

    def steered(given: Any, _agent: Any) -> Any:
        items: list[Any] = list(given.input)
        said.extend(s.text for s in runtime.steered())
        said.extend(unsaid(runtime))  # computer actions not run since: why (the bridge's words)
        kept.extend((len(items), {"role": "user", "content": text}) for text in said)
        said.clear()
        for offset, (at, item) in enumerate(kept):
            items.insert(at + offset, item)
        return ModelInputData(input=items, instructions=given.instructions)

    return _filtered(options, steered)


def _usage_asked(options: dict[str, Any], target: Any) -> dict[str, Any]:
    """The options asking a streamed reply for its usage (``ModelSettings.include_usage``):
    the SDK asks only OpenAI's own endpoint for it, and a reply with none counted 0 tokens, so
    no token or cost budget tripped on a run streamed through any other (a gateway). The run's
    word, or an agent's, where it says one, is kept."""
    from agents import Agent, ModelSettings, RunConfig

    config = options.get("run_config") or RunConfig()
    settings = config.model_settings or ModelSettings()
    agents = [a for a in reachable(target) if isinstance(a, Agent)]
    if settings.include_usage is not None or any(
        a.model_settings.include_usage is not None for a in agents
    ):
        return options
    asked = dataclasses.replace(settings, include_usage=True)
    return {**options, "run_config": dataclasses.replace(config, model_settings=asked)}


def _routed(runtime: Runtime, target: Any, options: dict[str, Any]) -> dict[str, Any]:
    """With Bifrost serving the harness (a route with ``Capability.ATTRIBUTION``), the model
    names the run leaves to the SDK's default provider go through it
    (``RunConfig.model_provider``: :func:`routed_provider` over the run's ``MultiProvider``,
    the name mapped to Bifrost's ``provider/model``) — every other choice of the run's kept: a
    model provider of its own (code over the environment), the ``MultiProvider``'s own
    ``provider_map`` and its ``litellm/`` and ``any-llm/`` prefixes. A model object (an
    agent's, or ``RunConfig.model``) calls its provider directly, which is said once. What an
    agent uses that its route cannot carry is refused before the run's first model call
    (:func:`unserved`)."""
    from agents import Agent, RunConfig
    from agents.models.multi_provider import MultiProvider

    gateway = runtime.agent.harness.model_gateway
    unserved(gateway, target, options)
    if not gateway.has(Capability.ATTRIBUTION):
        return options
    config = options.get("run_config") or RunConfig()
    if config.model is not None and not isinstance(config.model, str):
        _unrouted(runtime.agent_id, "RunConfig.model", type(config.model).__name__)
    if not isinstance(config.model_provider, MultiProvider):
        return options  # the run's own provider
    for agent in reachable(target):
        model = agent.model if isinstance(agent, Agent) else None
        if model is not None and not isinstance(model, str):
            _unrouted(runtime.agent_id, agent.name, type(model).__name__)
    provider = routed_provider(cast("Bifrost", gateway), config.model_provider)
    return {**options, "run_config": dataclasses.replace(config, model_provider=provider)}


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent, of the most recent
def _unrouted(agent_id: str, name: str, model: str) -> None:
    log.warning(
        "%s: the OpenAI agent %r has a model object (%s), which calls its provider directly, "
        "not Bifrost: give it a model name to route it through LLM_BASE_URL",
        agent_id,
        name,
        model,
        extra={"agent_id": agent_id, "agent": name},
    )


def routed_provider(gateway: Bifrost, theirs: Any) -> Any:
    """The run's model provider on Bifrost: ``theirs`` (the run's ``MultiProvider``) for every
    name it gives a provider of its own, Bifrost (:func:`bifrost_provider`) for the names it
    leaves to its OpenAI provider (:meth:`_Routed.routes`)."""
    return _routed_class()(theirs, bifrost_provider(gateway))


@functools.cache
def _routed_class() -> type:
    from agents.models.interface import ModelProvider

    class Routed(ModelProvider):  # type: ignore[misc]
        def __init__(self, theirs: Any, bifrost: Any) -> None:
            self.theirs = theirs
            self.bifrost = bifrost

        def get_model(self, model_name: str | None) -> Any:
            if routes(self.theirs, model_name):
                return self.bifrost.get_model(model_name)
            return self.theirs.get_model(model_name)

    return Routed


def routes(theirs: Any, name: str | None) -> bool:
    """Whether the run's ``MultiProvider`` (``theirs``) leaves the model ``name`` to its
    default provider, which Bifrost stands in for: a bare name, an ``openai/`` one, or a name
    whose prefix it gives no provider of its own (a name in Bifrost's ``provider/model``
    form) — and not one its ``provider_map``, ``litellm/`` or ``any-llm/`` gives a provider
    (the SDK's own resolution, ``MultiProvider._resolve_prefixed_model``)."""
    from agents.exceptions import UserError

    prefix, stripped = theirs._get_prefix_and_model_name(name)
    if prefix is None:
        return True
    try:
        provider, _ = theirs._resolve_prefixed_model(
            original_model_name=name, prefix=prefix, stripped_model_name=stripped
        )
    except UserError:  # a prefix it cannot place: the gateway's provider
        return True
    return bool(provider is theirs.openai_provider)


def bifrost_provider(gateway: Bifrost) -> Any:
    """The OpenAI Agents SDK's model provider for Bifrost: each model name (the SDK's default
    for an agent naming none) mapped to Bifrost's form, asked on the SDK's default API — the
    Responses API (``/v1/responses``), or chat completions for a model the gateway answers it
    does not serve there (``_learning_class``), unless the application set another
    (``set_default_openai_api``) — with the virtual key,
    the deny-all MCP scope and the run's dimensions and ``traceparent`` (read per request), no
    retries of the client's own (the gateway retries). One per gateway and event loop (a
    client's pooled connections belong to the loop that opened them)."""
    providers = per_loop(_PROVIDERS, PROVIDERS_KEPT)
    key = (gateway.url, gateway.key)
    found = providers.get(key)
    if found is None:
        found = providers[key] = _bifrost_provider_class()(gateway)
    return found


@functools.cache
def _bifrost_provider_class() -> type:
    import openai
    from agents.models import get_default_model
    from agents.models._openai_shared import get_use_responses_by_default
    from agents.models.interface import ModelProvider
    from agents.models.openai_provider import OpenAIProvider

    from trellis.harness.gateways import BIFROST_CLIENT_RETRIES, NO_KEY
    from trellis.harness.prompts import GatewayHeaders

    class BifrostProvider(ModelProvider):
        def __init__(self, gateway: Bifrost) -> None:
            self.gateway = gateway
            client = openai.AsyncOpenAI(
                base_url=gateway.url,
                api_key=gateway.key or NO_KEY,
                default_headers=GatewayHeaders(),  # type: ignore[arg-type] # read per request
                max_retries=BIFROST_CLIENT_RETRIES,
            )
            self.inner = OpenAIProvider(openai_client=client)  # the SDK's default API
            self.chat = OpenAIProvider(openai_client=client, use_responses=False)

        def get_model(self, model_name: str | None) -> Any:
            name = self.gateway.routed(model_name or get_default_model())
            model = self.inner.get_model(name)
            if not get_use_responses_by_default():  # the application's own choice of API
                return model
            return _learning_class()(self.gateway, name, model, self.chat.get_model(name))

    return BifrostProvider


#: What a gateway answers a request on a route it does not serve (no such route, no such
#: method on it, not implemented): the model is then asked on chat completions.
NOT_SERVED: Final = frozenset({404, 405, 501})


def _learning_class() -> type:
    """The class of a model name on Bifrost that learns its route (``adapters.openai_sdk``:
    it subclasses the SDK's ``Model``, so it is loaded when first needed)."""
    from trellis.harness.adapters.openai_sdk import Learning

    return Learning


def _whole(gateway: Any, name: str | None) -> bool:
    """Whether a model name the harness routes through Bifrost is asked with all a Responses
    request carries kept — hosted tools, a stored prompt, server-side threads, compaction: the
    SDK's default API is the Responses API (else the application chose chat completions, whose
    limits are the SDK's own) and the gateway has not answered that it serves the model on
    chat completions only (``Bifrost.keeps_responses``: learned from its first call)."""
    from agents.models import _openai_shared, get_default_model

    if not _openai_shared.get_use_responses_by_default():
        return True
    return cast("Bifrost", gateway).keeps_responses(name or get_default_model())


def _route_of(gateway: Any, options: Mapping[str, Any]) -> Any | None:
    """The run's ``MultiProvider`` when the harness routes its default names through Bifrost
    (:func:`_routed`); ``None`` when it routes none (another route, a provider of the run's)."""
    from agents import RunConfig
    from agents.models.multi_provider import MultiProvider

    if gateway is None or not gateway.has(Capability.ATTRIBUTION):
        return None
    given = options.get("run_config")
    config = RunConfig() if given is None else _coerced(given)
    provider = config.model_provider
    return provider if isinstance(provider, MultiProvider) else None


def _model_of(agent: Any, options: Mapping[str, Any]) -> Any:
    """The model ``agent`` is called with in a run with these options: ``RunConfig.model``,
    else its own."""
    given = options.get("run_config")
    model = _coerced(given).model if given is not None else None
    return model if model is not None else getattr(agent, "model", None)


def keeps_thread(gateway: Any, target: Any, options: Mapping[str, Any]) -> bool:
    """Whether the model the run starts with keeps a conversation OpenAI's servers hold
    (:data:`SERVER_THREAD`): not the SDK's chat completions model, which ignores the ids (and
    says so) — a model object of that class, or a name the SDK's OpenAI provider answers on
    chat completions (the application's default API, or the provider's own) — nor a name the
    harness routes through Bifrost to a provider it converts to chat completions
    (:func:`_whole`). Any other model or provider is taken at its word, as a thread store the
    harness cannot see into is (``history``)."""
    from agents import RunConfig
    from agents.models import _openai_shared
    from agents.models.multi_provider import MultiProvider
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

    model = _model_of(target, options)
    if model is not None and not isinstance(model, str):
        return not isinstance(model, OpenAIChatCompletionsModel)
    given = options.get("run_config")
    provider = (RunConfig() if given is None else _coerced(given)).model_provider
    if not isinstance(provider, MultiProvider) or not routes(provider, model):
        return True
    if _route_of(gateway, options) is None:  # the SDK's OpenAI provider, on the API it was given
        return bool(provider.openai_provider._use_responses)
    return _openai_shared.get_use_responses_by_default() and _whole(gateway, model)


def _converted(gateway: Any, route: Any, agent: Any, options: Mapping[str, Any]) -> bool:
    """Whether ``agent``'s model is a name the harness routes through Bifrost (``route``: the
    run's ``MultiProvider``) which the gateway serves on chat completions only (:func:`_whole`)."""
    model = _model_of(agent, options)
    named = model is None or isinstance(model, str)
    return named and routes(route, model) and not _whole(gateway, model)


#: A ``ModelSettings`` field a Responses request carries and a chat completions one does not.
RESPONSES_SETTINGS: Final = ("truncation", "response_include", "context_management")


def unserved(gateway: Any, target: Any, options: Mapping[str, Any]) -> None:
    """Refuse, before any model call, what a run's agents use that their model route drops: on
    Bifrost, a provider it calls by converting the request to chat completions (:func:`_whole`)
    keeps function tools only, and no stored prompt, Responses settings, sandbox request
    parameters or server-side thread — each named, with what to do, rather than dropped
    without a word or failing mid-run."""
    route = _route_of(gateway, options)
    if route is None:
        return
    found: list[str] = []
    for agent in reachable(target):
        if _converted(gateway, route, agent, options):
            found.extend(f"{agent.name!r}: {said}" for said in _chat_only(agent, options))
    server = [key for key in SERVER_THREAD if options.get(key)]
    if server and _converted(gateway, route, target, options):
        found.append(f"{target.name!r}: {', '.join(server)} (a server thread)")
    if found:
        raise ConfigurationError(DROPPED.format(found="; ".join(found)))


#: What a refusal says of what a chat completions request would drop (:func:`unserved`).
DROPPED: Final = (
    "the gateway serves these models on chat completions only (it answered that it does not "
    "serve them on /v1/responses), which would drop: {found}. Use a model the gateway serves "
    "on the Responses API, a model object of your own, or leave these out"
)


def _chat_only(agent: Any, options: Mapping[str, Any]) -> list[str]:
    """What ``agent`` uses that a chat completions request cannot carry (:func:`_dropped`):
    its tools, its stored prompt and its model settings as the run resolves them."""
    from agents import RunConfig

    given = options.get("run_config")
    config = RunConfig() if given is None else _coerced(given)
    settings = agent.model_settings.resolve(config.model_settings)
    return _dropped(agent.tools, agent.prompt, settings)


def _dropped(tools: Sequence[Any], prompt: Any, settings: Any) -> list[str]:
    """What a chat completions request cannot carry of a model call: each tool the SDK's own
    chat completions converter refuses (a hosted tool, a shell, a patch editor, a computer, a
    custom tool, a deferred or namespaced function tool: its words), a stored prompt and
    Responses settings (:data:`RESPONSES_SETTINGS`, ``reasoning.mode``/``context``)."""
    from agents.exceptions import UserError
    from agents.models.chatcmpl_converter import Converter

    found = []
    for tool in tools:
        try:
            Converter.tool_to_openai(tool)
        except UserError as exc:
            found.append(f"tool {getattr(tool, 'name', type(tool).__name__)!r} ({exc})")
    if prompt is not None:
        found.append("a stored prompt (Agent.prompt)")
    found += [f"ModelSettings.{name}" for name in RESPONSES_SETTINGS if getattr(settings, name)]
    reasoning = settings.reasoning
    found += [
        f"ModelSettings.reasoning.{name}"
        for name in ("mode", "context")
        if getattr(reasoning, name, None) is not None
    ]
    return found


def _refused_on_chat(model: str, asked: Mapping[str, Any]) -> None:
    """Refuse a model call about to fall back to chat completions (``_learning_class``) when
    that request cannot carry it: what the call's tools, prompt and settings need
    (:func:`_dropped`) and a server-side thread (``asked``: the call's arguments by name, as
    the SDK's ``Model.get_response`` takes them), each named."""
    found = _dropped(asked["tools"], asked["prompt"], asked["model_settings"])
    server = [key for key in SERVER_THREAD if asked.get(key)]
    if server:
        found.append(f"{', '.join(server)} (a server thread)")
    if found:
        raise ConfigurationError(DROPPED.format(found=f"{model!r}: " + "; ".join(found)))


def _thread_store(options: Mapping[str, Any], keeps: bool) -> Any:
    """The thread store of a run with these options (``OpenAIAgentsAdapter.thread_store``):
    ``keeps``, whether the run's model keeps a server-side thread (:func:`keeps_thread`) —
    when it does not, the ids are not a thread, and none is kept (``None``)."""
    if options.get("session") is not None:
        return options["session"]
    server = next((key for key in SERVER_THREAD if options.get(key)), None)
    if server is None:
        return MEMORY_THREAD
    return ServerThread(server) if keeps else None


def per_conversation(session: Any, conversation: str) -> Any:
    """A session the agent was wrapped with (``h.wrap(framework_options={"session": ...})``,
    one object for every run) as the conversation's own: a copy of it — its class, its storage
    — whose ``session_id`` is its own and the conversation's key (``Runtime.conversation``:
    the tenant's, the user's and the thread's; a run with no thread, its own), and a session
    it wraps (an encrypted session's) made the conversation's the same way, so two users, or
    two threads, never read each other's turns (:func:`_scoped_id` refuses a session that
    cannot be made so, where it is wrapped)."""
    from agents.memory.session import Session

    # its attributes on a new object of its class: ``copy.copy`` asks a blank object for its
    # ``__setstate__``, which a session that hands unknown attributes on to the one it wraps
    # (the SDK's ``EncryptedSession``) answers by recursing
    scoped = object.__new__(type(session))
    scoped.__dict__.update(vars(session))
    for name, value in vars(session).items():
        if isinstance(value, Session) and value is not session:
            setattr(scoped, name, per_conversation(value, conversation))
    scoped.session_id = _scoped_id(session) + f":{conversation}"
    return scoped


def _scoped_id(session: Any) -> str:
    """The ``session_id`` a session given on ``h.wrap`` keeps each conversation under, after
    its own (:func:`per_conversation`) — refused (``ConfigurationError``) when a copy with
    another id would still share its storage: its id is not a plain attribute of it (a
    property, a server's conversation), or it keeps a value made from its id when it was made
    (a key prefix), which a copy keeps too. A session it wraps is checked the same way."""
    from agents.memory.session import Session

    held = getattr(session, "__dict__", {})
    own = held.get("session_id")
    if not isinstance(own, str):
        raise ConfigurationError(_SHARED.format(kind=type(session).__name__, why=_NOT_ITS_OWN))
    for name, value in held.items():
        if isinstance(value, Session) and value is not session:
            _scoped_id(value)
        elif name != "session_id" and own and isinstance(value, str) and own in value:
            why = _MADE_FROM.format(name=name)
            raise ConfigurationError(_SHARED.format(kind=type(session).__name__, why=why))
    return own


#: Why a session given on ``h.wrap`` cannot be kept per conversation (:func:`_scoped_id`).
_SHARED: Final = (
    "framework_options 'session': a session given on h.wrap is every run's, so the harness "
    "keeps each conversation (tenant, user, thread) under its own session_id in it, and a "
    "{kind} cannot be: {why}. Give it per run instead (agent.run(..., framework_options="
    "{{'session': ...}}), one per conversation), or leave it out (memory keeps the thread)"
)
_NOT_ITS_OWN: Final = "its session_id is not a plain attribute a copy can change"
_MADE_FROM: Final = "its {name} was made from its session_id, and a copy would keep it"


def _one_sandbox(config: Any) -> None:
    """Refuse a sandbox that would be every user's: a ``SandboxRunConfig`` given on ``h.wrap``
    with a live ``session`` (one sandbox, its files and processes, for every run) or a
    ``session_state`` (every run resumed into the same one)."""
    sandbox = getattr(config, "sandbox", None)
    pinned = [
        name for name in ("session", "session_state") if getattr(sandbox, name, None) is not None
    ]
    if pinned:
        raise ConfigurationError(
            f"framework_options 'run_config': a SandboxRunConfig({pinned[0]}=...) on h.wrap "
            "is one sandbox — its files and its processes — for every user and thread. Give "
            "the sandbox client on h.wrap (SandboxRunConfig(client=...): the SDK makes a "
            "sandbox for each run), or the session you keep for a conversation per run "
            "(agent.run(..., framework_options={'run_config': RunConfig(sandbox="
            "SandboxRunConfig(session=...))}))"
        )


def _hooks(theirs: Any = None) -> Any:
    """The harness's ``RunHooks``, always: every model call watched for a stall, its hosted
    tool calls recorded, its usage counted toward the run's budget (``budget.py``) — and the
    run's own ``RunHooks`` (``theirs``: the ``hooks=`` framework option) called with everything
    the SDK reports."""
    from trellis.harness.hooks.openai_agents import ModelHooks

    return ModelHooks(theirs, _answered)


def _answered(output: Any) -> None:
    """What an agent of the current run answered with, as it ends: the files its answer names
    are read before the SDK deletes the sandbox they are in (:func:`_beside_in`). The last to
    end is the run's own."""
    sessions = _LEFT.get(current())  # type: ignore[arg-type] # inside the run, always
    if sessions is not None:
        sessions.answer = output


async def _deltas(result: Any) -> AsyncIterator[str]:
    async for event in result.stream_events():
        data = getattr(event, "data", None)
        if event.type == "raw_response_event" and getattr(data, "type", None) == TEXT_DELTA:
            yield data.delta  # type: ignore[union-attr]


async def _continued(result: Any, native_input: Any, runtime: Runtime) -> Any | None:
    """The SDK's run state to continue with when its run paused on a call a person already
    decided: the call a reviewer edited, made again with exactly the edited arguments
    (:func:`_edited_call`), or the next call governance's gate held in the same model reply as
    the one just answered (:func:`_decided`); else ``None``."""
    state = _edited_call(result, native_input)
    return state if state is not None else await _decided(result, runtime)


async def _decided(result: Any, runtime: Runtime) -> Any | None:
    """The run state with the first held call governance now lets run approved
    (``RunState.approve``), when the run paused again on calls its gate held in an earlier
    reply (``tools.convert.openai_agents.asked_again``) — the SDK keeps their pending
    approvals on a resume and does not ask the gate again: each is decided now, in order,
    after the answer to the one before (an approval for the conversation lets the rest of its
    tool's calls run). A call the SDK's own ``needs_approval`` holds runs unasked, its tool's
    later calls in the run too (``always_approve``), when the person allowed that tool beyond
    one call (``bridge.unasked``: for the conversation, its schedule or always, never an
    ``irreversible`` tool — the one rule governance's own questions follow). ``None`` when
    none waits, or the first asks: its pause is governance's, as the first call's was."""
    from trellis.harness.tools.convert.openai_agents import asked_again
    from trellis.harness.tools.convert.openai_local import spec_of

    if runtime.pending is not None:  # a call of this attempt's reply asked: the run's pause
        return None
    for item in result.interruptions:
        asks = await asked_again(item, result.context_wrapper)
        if asks is None:  # the SDK's own gate: unasked when its tool was allowed beyond a call
            spec = spec_of(runtime, item.name)
            if not await bridge.unasked(spec, _asked_about(item)):
                continue
            state = result.to_state()
            state.approve(item, always_approve=True)
            return state
        if asks:
            return None
        state = result.to_state()
        state.approve(item)
        return state
    return None


def _edited_call(result: Any, native_input: Any) -> Any:
    """The run state with the edited call approved, when the run paused on the call a reviewer
    edited, made again with exactly the edited arguments (else ``None``)."""
    if not isinstance(native_input, _Continue) or native_input.edited is None:
        return None
    for item in result.interruptions:
        if item.name == native_input.tool and _arguments(item) == native_input.edited:
            state = result.to_state()
            state.approve(item)
            return state
    return None


def said_in(items: Sequence[Any]) -> list[Said]:
    """A run's new items as messages, in order: the function calls one model response made,
    together, on one assistant message (with what it said, when it said something first), and
    their results. A hosted tool's call and result (web search, a computer) are the SDK's own
    and are not replayed."""
    from agents import ItemHelpers, MessageOutputItem, ToolCallItem, ToolCallOutputItem
    from openai.types.responses import ResponseFunctionToolCall

    out: list[Said] = []
    for item in items:
        if isinstance(item, MessageOutputItem):
            if text := ItemHelpers.text_message_output(item):
                out.append(Said(Speaker.ASSISTANT, text))
        elif isinstance(item, ToolCallItem) and isinstance(item.raw_item, ResponseFunctionToolCall):
            raw = item.raw_item
            args = _arguments(raw)
            call = Called(
                raw.call_id,
                raw.name,
                args if isinstance(args, dict) else {"arguments": raw.arguments},
            )
            last = out[-1] if out else None
            if last is not None and last.role is Speaker.ASSISTANT:
                # no result between them: the same model response
                out[-1] = Said(Speaker.ASSISTANT, last.content, (*last.tool_calls, call))
            else:
                out.append(Said(Speaker.ASSISTANT, "", (call,)))
        elif isinstance(item, ToolCallOutputItem) and (answers := _function_output(item.raw_item)):
            out.append(Said(Speaker.TOOL, _output(item.output), tool_call_id=answers))
    return out


def _function_output(raw: Any) -> str | None:
    """The call a function call's result answers; ``None`` for a hosted tool's result."""
    if isinstance(raw, dict) and raw.get("type") == "function_call_output":
        return str(raw["call_id"])
    return None


def _output(output: Any) -> str:
    return output if isinstance(output, str) else json.dumps(output, default=str)


def _asked_about(item: Any) -> dict[str, Any]:
    """What a person is shown of the call the SDK waits on (its ``ToolApprovalItem``): its
    arguments — the SDK pauses on a call before reading them, so ones that are not a JSON
    object reach the person as the model wrote them — and, for a call that has none of that
    name (the SDK's tools that run here: a shell's commands, a patch's operation), what the
    call does as the model made it (``openai_local.call_args``: what governance decides on
    when it runs, so the person's answer is the one answer the call needs)."""
    if item.arguments is None:
        from trellis.harness.tools.convert.openai_local import call_args

        return call_args(item.raw_item)
    args = _arguments(item)
    return args if isinstance(args, dict) else {"arguments": item.arguments}


def _arguments(item: Any) -> Any:
    try:
        return json.loads(item.arguments or "{}")
    except ValueError:
        return None


#: The tools a provider runs itself, inside the model's step, by the type of the item that
#: reports a call of one: the name it is recorded under (a hosted MCP server's tool: its own).
HOSTED: Final[dict[str, str]] = {
    "file_search_call": "file_search",
    "web_search_call": "web_search",
    "code_interpreter_call": "code_interpreter",
    "image_generation_call": "image_generation",
    "mcp_call": "hosted_mcp",
}
#: A hosted call's status that is no failure.
HOSTED_DONE: Final = frozenset({"completed", "searching", "in_progress", "interpreting"})


async def hosted_calls(runtime: Runtime, items: Sequence[Any], *, started: float) -> None:
    """The provider's hosted tool calls in one model reply (``items``: its output), recorded
    as the run's tool calls (``tools.bridge.observed``): each with what it was asked, what it
    found (its results, never an image's bytes), whether it failed, and the duration of the
    step it ran in (``started``: when the step began)."""
    for item in items:
        kind = getattr(item, "type", None)
        name = HOSTED.get(kind) if isinstance(kind, str) else None
        if name is None:
            continue
        server = None
        if kind == "mcp_call":  # a hosted MCP server's tool: by its own name, from its server
            name, server = str(item.name), str(item.server_label)
        args, output = _hosted(item)
        failed = getattr(item, "status", "completed") not in HOSTED_DONE or bool(
            getattr(item, "error", None)
        )
        outcome = ToolOutcome(
            tool=name,
            status=ToolStatus.ERROR if failed else ToolStatus.OK,
            output=output,
            error_class="HostedToolError" if failed else None,
        )
        source = "local" if server is None else "mcp"
        spec = ToolSpec(name=name, source=source, server=server)
        ref = str(getattr(item, "id", None) or f"{runtime.run_id}:{name}")
        await bridge.observed(runtime, spec, args, outcome, ref=ref, started=started)


def _hosted(item: Any) -> tuple[dict[str, Any], Any]:
    """What a hosted call was asked (its arguments) and what came of it, as plain data."""
    kind = item.type
    if kind == "file_search_call":
        results = [
            {"file": r.filename, "score": r.score} for r in (item.results or ()) if r is not None
        ]
        return {"queries": list(item.queries or ())}, {"results": results}
    if kind == "web_search_call":
        action = item.action.model_dump(exclude_none=True) if item.action is not None else {}
        return action, {"status": item.status}
    if kind == "code_interpreter_call":
        outputs = [o.model_dump(exclude_none=True) for o in item.outputs or ()]
        return {"code": item.code or ""}, {"outputs": outputs}
    if kind == "image_generation_call":
        return {}, {"revised_prompt": getattr(item, "revised_prompt", None)}
    args = _arguments(item)
    error = item.error
    output = item.output if error is None else error.model_dump(mode="json", exclude_none=True)
    return (args if isinstance(args, dict) else {"arguments": item.arguments}), output
