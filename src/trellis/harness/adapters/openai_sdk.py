"""The OpenAI adapter's subclasses of the SDK's own classes: an agent's MCP server governed
(:class:`GovernedMCPServer`), a model name on Bifrost that learns its route
(:class:`Learning`), a run's model whose calls to unknown tools are all answered
(:func:`answering`), and a run's governed copies of its agents (:class:`Copies`). They import
the SDK where the module is loaded, so ``adapters.openai_agents`` — which a harness with no
OpenAI agent imports too — loads this module only when it first needs one
(``_governed_server``, ``_learning_class``, ``_answering``, ``governed_agents``)."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import inspect
import json
import re
import types
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, cast

import openai
from agents import Agent, ApplyPatchTool, FunctionTool
from agents import handoff as sdk_handoff
from agents.mcp import MCPServer
from agents.models.interface import Model, ModelProvider
from mcp.types import CallToolResult, TextContent
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseCustomToolCall,
    ResponseFunctionToolCall,
    ResponseOutputItemDoneEvent,
)

from trellis.contracts import ToolError, ToolOutcome, ToolSpec, is_pause_signal
from trellis.harness.adapters.openai_agents import (
    NOT_SERVED,
    WORDED,
    GovernedServer,
    _handed,
    _refused_on_chat,
    _ungoverned_inside,
    _worded,
    governed_capability,
)
from trellis.harness.hooks.openai_agents import ChildModelHooks
from trellis.harness.runtime import current
from trellis.harness.tools import bridge, results
from trellis.harness.tools.base import Tool, arguments_of, data_of
from trellis.harness.tools.convert.openai_agents import (
    AGENT_OF_TOOL,
    AGENT_TOOL,
    governed,
    held,
    reads_kept,
)
from trellis.harness.tools.mcp import side_effects_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from trellis.harness.bridges.helpers import Helpers
    from trellis.harness.gateways import Bifrost


class GovernedMCPServer(MCPServer, GovernedServer):  # type: ignore[misc]
    """An OpenAI agent's MCP server whose calls go through the bridge (``GovernedServer``):
    everything else is the inner server's own."""

    def __init__(self, inner: Any, *, paged: bool = False) -> None:
        # the SDK's own state is the inner server's
        self._inner = inner
        #: whether its agent reads a kept result back (``GovernedServer.of``)
        self._paged = paged
        self._annotations: dict[str, Any] = {}

    def _get_failure_error_function(self, agent_failure_error_function: Any) -> Any:
        """The server's own way of telling the model a call failed (else its agent's),
        except while the run is pausing: a pause raises out of the SDK's run rather than
        becoming an error text."""
        theirs = self._inner._get_failure_error_function(agent_failure_error_function)
        if theirs is None:
            return None

        def told(context: Any, error: Exception) -> Any:
            runtime = current()
            if runtime is not None and runtime.pending is not None:
                raise error
            text = theirs(context, error)  # the server's own way, which still runs
            worded = _worded(error)
            return text if worded is None else worded

        return told

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def name(self) -> str:
        return str(self._inner.name)

    async def connect(self) -> None:
        await self._inner.connect()

    async def cleanup(self) -> None:
        await self._inner.cleanup()

    async def list_tools(self, run_context: Any = None, agent: Any = None) -> Any:
        tools = await self._inner.list_tools(run_context, agent)
        self._annotations.update((t.name, t.annotations) for t in tools)
        return tools

    async def list_prompts(self) -> Any:
        return await self._inner.list_prompts()

    async def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        return await self._inner.get_prompt(name, arguments)

    # what the SDK's base class answers itself (no tools cached, no resources): the inner
    # server's own
    @property
    def cached_tools(self) -> Any:
        return self._inner.cached_tools

    async def list_resources(self, cursor: str | None = None) -> Any:
        return await self._inner.list_resources(cursor)

    async def list_resource_templates(self, cursor: str | None = None) -> Any:
        return await self._inner.list_resource_templates(cursor)

    async def read_resource(self, uri: str) -> Any:
        return await self._inner.read_resource(uri)

    def _spec(self, tool_name: str) -> ToolSpec:
        """The server's tool as it listed it: its annotations for its risk and what it says."""
        annotations = self._annotations.get(tool_name)
        return ToolSpec(
            name=tool_name,
            source="mcp",
            server=self.name,
            side_effects=side_effects_of(annotations),
            **data_of(annotations, strict=False),
        )

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None, meta: Any = None
    ) -> Any:
        inner = self._inner
        if current() is None:
            return await inner.call_tool(tool_name, arguments, meta)
        raised: list[Exception] = []

        async def run(args: dict[str, Any]) -> Any:
            try:
                result = await inner.call_tool(tool_name, args, meta)
            except Exception as error:
                raised.append(error)
                raise
            if result.is_error:
                said = "".join(getattr(c, "text", "") for c in result.content)
                raise ToolError(said or f"{tool_name} failed", source="mcp")
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)

        # the server's own tries, when it makes them (``max_retry_attempts``), are its only
        retried = bool(getattr(inner, "max_retry_attempts", 0))
        tool = Tool(self._spec(tool_name), run, retried=retried)
        outcome = await bridge.call(tool, dict(arguments or {}))
        made = _mcp_result(outcome, raised)
        if not self._paged:  # its model reads no kept result back: whole, as the SDK has it
            return made
        structured = bool(getattr(inner, "use_structured_content", False))
        return _readable(made, tool_name, structured)


def _mcp_result(outcome: ToolOutcome, raised: list[Exception]) -> CallToolResult:
    """What the SDK is handed of a governed MCP call: the server's result; a failure of the
    call itself raised again — the SDK's to tell, or to raise, in the words of the run's
    ``after_tool`` hooks when they worded it (``_worded``); else what the bridge says, as the
    tool's result."""
    if outcome.ok and isinstance(outcome.output, dict):
        return CallToolResult.model_validate(outcome.output)
    text = outcome.output if isinstance(outcome.output, str) else json.dumps(outcome.output)
    hooked = bridge.hooked(outcome)
    if raised and not is_pause_signal(raised[-1]) and not (hooked and outcome.ok):
        if hooked:
            setattr(raised[-1], WORDED, text)
        raise raised[-1]
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=not outcome.ok)


def _readable(result: CallToolResult, tool: str, structured: bool) -> CallToolResult:
    """``result`` as the SDK hands it to the model, unchanged — unless what the model reads of
    it (its structured content where the server uses it, ``use_structured_content``; else its
    text) is longer than a model reads whole (``results.MAX_CHARS``): then kept in the run as a
    converted tool's result is (``results.readable``) — its structured content where it has
    some (its text is a copy of it, at best), else its text — and the model reads the stub
    naming where, beside the result's parts that are not text (an image); ``tool``: its
    tool's name."""
    if result.is_error:  # what the bridge says, or a hook's words
        return result
    data = result.structured_content
    texts = [c.text for c in result.content if isinstance(c, TextContent)]
    read = json.dumps(data) if structured and data else "".join(texts)
    if results.fits(read, results.MAX_CHARS):
        return result
    stub = results.readable(json.dumps(data) if data else "".join(texts), tool)
    others = [c for c in result.content if not isinstance(c, TextContent)]
    return CallToolResult(content=[TextContent(type="text", text=stub), *others])


class Learning(Model):  # type: ignore[misc]
    """A model name on Bifrost, asked on the Responses API until the gateway answers that it
    does not serve the route for it (``NOT_SERVED``, on the model's first call there: nothing
    was asked, no tool has run for it) — then, and from then on for this gateway and model
    (``Bifrost.served``), on chat completions, as before the Responses route. What a chat
    completions request cannot carry is refused first, each feature named
    (``_refused_on_chat``). One fallback per call at most; a model that has answered on
    Responses never falls back (its refusal is the run's error)."""

    def __init__(self, gateway: Bifrost, name: str, responses: Any, chat: Any) -> None:
        self.gateway, self.name, self.responses, self.chat = gateway, name, responses, chat

    def _falls_back(self, error: Exception, args: Any, kwargs: Any) -> bool:
        unserved = isinstance(error, openai.APIStatusError) and error.status_code in NOT_SERVED
        if not unserved or not self.gateway.falls_back(self.name):
            return False
        asked = inspect.signature(Model.get_response).bind(self, *args, **kwargs)
        _refused_on_chat(self.name, asked.arguments)
        return True

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        if not self.gateway.keeps_responses(self.name):
            return await self.chat.get_response(*args, **kwargs)
        try:
            response = await self.responses.get_response(*args, **kwargs)
        except Exception as error:
            if not self._falls_back(error, args, kwargs):
                raise
        else:
            self.gateway.served(self.name, responses=True)
            return response
        response = await self.chat.get_response(*args, **kwargs)
        self.gateway.served(self.name, responses=False)  # it answered there: kept
        return response

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        if self.gateway.keeps_responses(self.name):
            try:
                async for event in self.responses.stream_response(*args, **kwargs):
                    self.gateway.served(self.name, responses=True)
                    yield event
                return
            except Exception as error:  # refused before its first event: nothing was said
                if not self._falls_back(error, args, kwargs):
                    raise
        async for event in self.chat.stream_response(*args, **kwargs):
            self.gateway.served(self.name, responses=False)
            yield event


#: What the SDK takes a call of its patch tool by, whatever tools it gave (``is_apply_patch_name``).
PATCH_NAME: Final = "apply_patch"
#: What a call the SDK would read as its patch tool's has before its name (:func:`_plain_item`).
MARKED: Final = "_"
_MARK: Final = re.compile(f"^{MARKED}(?={PATCH_NAME})", re.IGNORECASE)


def answering(model: Model) -> Model:
    """``model`` for a run in which every call to a tool its model was not given is answered
    (``openai_agents._told_unknown_tools``). The SDK's ``tool_not_found_behavior`` covers a
    function call only, and raises whatever it says for a custom tool's call and for one named
    as its patch tool: each of those a reply holds, when no such tool was offered, reaches the
    SDK as the plain call of an unknown tool it is (:func:`_plain`), for that behaviour to
    decide. A copy, so the developer's object is not changed and its class is what the SDK reads;
    every method is still the object's own, which keeps its state (its client, a socket)."""
    made = copy.copy(model)
    for name, _ in inspect.getmembers(type(model), inspect.isfunction):
        if not name.startswith("__"):
            setattr(made, name, getattr(model, name))
    offered = inspect.signature(Model.get_response)  # ``stream_response`` takes the same

    async def get_response(*args: Any, **kwargs: Any) -> Any:
        response = await model.get_response(*args, **kwargs)
        asked = offered.bind(model, *args, **kwargs).arguments
        return dataclasses.replace(response, output=_plain(response.output, asked))

    def stream_response(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        asked = offered.bind(model, *args, **kwargs).arguments
        return _plain_events(cast(Any, model.stream_response(*args, **kwargs)), asked)

    cast(Any, made).get_response = get_response
    cast(Any, made).stream_response = stream_response
    return made


def answering_provider(provider: ModelProvider) -> ModelProvider:
    """``provider``, each model it gives :func:`answering`: one for each of its models, as the
    SDK ends a run with each model it was given."""
    made = copy.copy(provider)
    given: dict[int, tuple[Model, Model]] = {}  # each model kept, so its id stays its own

    def get_model(name: str | None) -> Model:
        model = provider.get_model(name)
        if id(model) not in given:
            given[id(model)] = (model, answering(model))
        return given[id(model)][1]

    cast(Any, made).get_model = get_model
    return made


async def _plain_events(events: Any, asked: Mapping[str, Any]) -> AsyncIterator[Any]:
    """A streamed reply's ``events``, the items they carry as :func:`_plain` has them."""
    async with contextlib.aclosing(events):
        async for event in events:
            if isinstance(event, ResponseCompletedEvent):
                output = _plain(event.response.output, asked)
                said = event.response.model_copy(update={"output": output})
                yield event.model_copy(update={"response": said})
            elif isinstance(event, ResponseOutputItemDoneEvent):
                yield event.model_copy(update={"item": _plain([event.item], asked)[0]})
            else:
                yield event


def _plain(output: Sequence[Any], asked: Mapping[str, Any]) -> list[Any]:
    """A reply's items (:func:`_plain_item`), by the tools the call was ``asked`` with."""
    return [_plain_item(item, asked["tools"]) for item in output]


def _plain_item(item: Any, tools: Sequence[Any]) -> Any:
    """An item of a reply, a call the SDK would raise for — a custom tool's, or one named as its
    patch tool, no tool of the name among ``tools`` — as a function call the SDK looks up and
    does not find: its name kept, but one the SDK reads as its patch tool's, which is marked
    with :data:`MARKED` before it. What it was called with is the run's to name
    (:func:`recording`)."""
    if not isinstance(item, ResponseCustomToolCall | ResponseFunctionToolCall):
        return item
    if item.name in {t.name for t in tools}:
        return item
    name = item.name
    if name.strip().lower().startswith(PATCH_NAME):
        if any(isinstance(t, ApplyPatchTool) for t in tools):
            return item  # the SDK's to match to the patch tool it was given
        name = f"{MARKED}{name.strip()}"
    if isinstance(item, ResponseFunctionToolCall):
        plain = item.model_copy(update={"name": name})
    else:
        plain = ResponseFunctionToolCall(
            type="function_call",
            id=item.id,
            call_id=item.call_id,
            name=name,
            arguments=json.dumps({"input": item.input}),
        )
    runtime = current()
    if runtime is not None:  # the SDK says of a call it does not find its id, not its arguments
        args = arguments_of(plain.arguments)
        given = args if isinstance(args, dict) else {"arguments": plain.arguments}
        runtime.replay.begun(plain.call_id, given)
    return plain


def recording(theirs: Any) -> Any:
    """The run's ``RunConfig.tool_error_formatter`` (``theirs``, if it has one: what its model
    reads of each kind of failed call), with every call the SDK does not find a tool for
    refused at the decision point too (:func:`_not_found`): the one place the SDK says it
    answers such a call."""
    return functools.partial(_told_of, theirs or _unworded)


def _unworded(args: Any) -> None:
    """The words of a run with no formatter: the SDK's own."""


def _told_of(theirs: Callable[[Any], Any], args: Any) -> Any:
    """What the model reads of a failed call: ``theirs``, one with no tool recorded besides."""
    return _not_found(theirs, args) if args.kind == "tool_not_found" else theirs(args)


async def _not_found(theirs: Callable[[Any], Any], args: Any) -> str:
    """A call the SDK found no tool for, refused in the words of ``theirs``, else the SDK's
    (``bridge.unoffered``): what its model reads."""
    said = args.default_message
    try:
        found = theirs(args)
        found = await found if inspect.isawaitable(found) else found
        said = found if isinstance(found, str) else said
    finally:  # theirs raised: the SDK logs it, and its model reads the SDK's own words
        runtime = current()
        assert runtime is not None  # the config is the run's
        name = _MARK.sub("", args.tool_name)
        given = dict(runtime.replay.journal.seen.begun.get(args.call_id, {}))
        outcome = bridge.unoffered(runtime, name, given, call_id=args.call_id, said=said)
    return str(outcome.output)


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
    of ``agent`` and the tool's own ``run_config`` (``openai_agents._child_config``) in place of the
    calling run's, and the harness's ``RunHooks`` around its own ``hooks`` —
    every model call of the child watched for a stall (its usage the agent tool's helper
    counts: ``tools.convert.openai_agents._helped``)."""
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


@dataclass(slots=True)
class Copies:
    """The governed copies ``openai_agents.governed_agents`` makes, each agent's once."""

    agent_id: str
    shared: Sequence[Any]
    helpers: Helpers | None
    gates: Mapping[str, ToolSpec]
    nested: Callable[[Any, Any], Any]
    #: by the ``id`` of the agent copied
    made: dict[int, Any] = field(default_factory=dict)

    def gate(self, tool: Any) -> Any:
        """``tool``, held at the SDK's own approval gate where governance may ask about it."""
        spec = self.gates.get(getattr(tool, "name", ""))
        return tool if spec is None else held(tool, spec)

    def copied(self, agent: Any, extra: Sequence[Any], onward: Sequence[Any]) -> Any:
        """``agent``'s governed copy, ``extra`` after its own tools, and ``onward`` after those of
        every agent a handoff leads to from it."""
        found = self.made.get(id(agent))
        if found is not None:
            return found
        governed_copy = self.made[id(agent)] = agent.clone()
        if isinstance(agent.model, Model):  # a name's is the run config's provider's
            governed_copy.model = answering(agent.model)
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
        governed_copy.tools = [*own, *(self.gate(t) for t in extra if t.name not in carried)]
        paged = any(map(reads_kept, governed_copy.tools))
        governed_copy.mcp_servers = [GovernedServer.of(s, paged=paged) for s in agent.mcp_servers]
        capabilities = getattr(agent, "capabilities", None)
        if capabilities is not None:  # a SandboxAgent's
            governed_copy.capabilities = [governed_capability(c) for c in capabilities]
        # every handoff a ``Handoff`` object (an ``Agent`` as the SDK makes it one each turn:
        # ``handoff(agent)``), so that each is decided where it is made (``_handed``)
        governed_copy.handoffs = [
            _handed(
                sdk_handoff(h) if isinstance(h, Agent) else h,
                lambda a: self.copied(a, onward, onward),
                self.agent_id,
            )
            for h in agent.handoffs
        ]
        return governed_copy
