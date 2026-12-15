"""``ReAct(...)``: a tool-calling agent for teams with no framework — Deep Agents'
``create_deep_agent`` with the harness's middleware: lean alone, its Deep Agents machinery held
until the run shows a long task, and Deep Agents from the first step when a Deep Agents
capability is asked for:

    agent = h.wrap(
        ReAct("You answer stock questions.", "gpt-4o", tools=[quote], subagents=[research]),
        id="stock",
    )

It returns the compiled graph (a LangGraph target: ``LangGraphAdapter`` runs it); nothing of the
loop is the harness's. What it is built with:

* **LangChain's loop** — ``create_agent`` under Deep Agents' graph, dangling tool calls
  answered (Deep Agents' ``PatchToolCallsMiddleware``), ``response_format``, parallel tool
  calls; alone, ``ReAct`` sends what ``create_agent`` with ``middleware()`` sends, the base
  measured best on a small model (``docs/frameworks/react.md#the-base``): large results kept by
  the run, the window fitted by ``FitWindow``, Deep Agents' own tools offered once the
  conversation is past half the window (``automatic.long_task``); Anthropic's prompt cache
  (LangChain's ``AnthropicPromptCachingMiddleware``) for an Anthropic chat model, a model name
  too (``middleware.PromptCache``, in Deep Agents' graph in its own one's place);
* **Deep Agents, on purpose** — given ``backend=`` (its file tools on the graph's state, a disk, a
  store, a composite, or the run's sandbox: ``sandbox()``), a sub-agent of its own
  (``subagents=``: the ``task`` tool), ``memory_files=`` (its ``AGENTS.md``-style
  memory) or ``permissions=``, it is ``create_deep_agent``: a large tool result saved as a file
  with a preview in its place, summarization near the window's end, prompt caching, and its
  tools and planning from the first call;
* **the harness's** — :func:`middleware`, what neither has a piece for: the run's tools per
  model call (offered per turn, the memory and gateway MCP tools among them), governed
  with full parity; the model call's span, ``call_timeout`` and model routing; ``max_steps`` then a
  final answer; ``max_repeats``; older results cleared past half the window and read back; the
  request fitted to the window; the run's budget; planning on a long task
  (``trellis.harness.automatic``); and the graph's checkpoint in the run
  (:class:`~.middleware.RunCheckpointer`: a resume continues in place);
* **yours** — ``middleware=[...]``: any LangChain or Deep Agents middleware, added before
  ``ModelHooks``; one named as the harness's is refused (naming the parameter that sets it;
  ``middleware()`` itself, saying ReAct already has it), one named as Deep Agents' replaces
  it, as Deep Agents does (an ``AnthropicPromptCachingMiddleware``, its settings kept, is the
  prompt cache's).

``middleware(...)`` is the harness's part on its own: ``create_agent(...,
middleware=middleware(...))`` or ``create_deep_agent(..., middleware=middleware(...))``.

A model name is routed per call as the harness running it says (``trellis.harness.gateways``):
to the endpoint ``LLM_BASE_URL`` names (by ``LLM_GATEWAY``'s route: as given, or Bifrost's
``provider/model``; ``LLM_API_KEY``, ``LLM_AUTH``), else to its provider through the provider's
own SDK and key. Any LangChain chat model is used as it is. The context
window is ``context_window``, else the model's LangChain profile; when neither says, the
window-scaled features are off, said once.
"""

from __future__ import annotations

import contextlib
import functools
import logging
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, Final, cast

from pydantic import BaseModel

from trellis.contracts import ConfigurationError
from trellis.harness.adapters.base import (
    BACKGROUND_ATTRIBUTE,
    MODEL_METADATA,
    PROMPT_METADATA,
    PROVIDER_TOOLS,
    SUMMARIZED_METADATA,
    TOOLS_ATTRIBUTE,
    WINDOW_METADATA,
    context_window,
)
from trellis.harness.bounded import SAID_ONCE
from trellis.harness.conversation import Mode
from trellis.harness.gateways import routed_chat_model
from trellis.harness.prompts import Stored
from trellis.harness.removed import removed
from trellis.harness.skills import SkillSet, given_set

log = logging.getLogger("trellis.models")

#: The share of the window past which older tool results are cleared from the request (oldest
#: first, never the last :data:`KEEP_RESULTS`), and the share whose freeing stops a clearing
#: (LangChain's ``clear_at_least``: more than the last results may stay; the cached prompt
#: breaks only when it pays).
CLEAR_AT: Final = 0.5  # where a task is long, too: ``automatic.LONG_AT``
KEEP_RESULTS: Final = 3
MIN_FREED: Final = 0.1
#: What a cleared result reads as, ``{path}`` its own (``/large_tool_results/<its call's
#: id>``, written out: a model is not shown its calls' ids).
CLEARED: Final = (
    '[result cleared to keep the context small: read_file(file_path="{path}") reads it again]'
)
#: What ``ReAct`` and :func:`middleware` say of a switch they no longer take (``removed``).
_NO_GUIDANCE: Final = (
    "the tool guidance was removed, measured as no better and slower: say how to choose among "
    "the tools in system_prompt and in each tool's description"
)
_NO_CHECK: Final = (
    "the answer check was removed, measured as lowering tool coverage at a model call more "
    "per answer: measure answers with h.evaluate (tool_coverage) instead"
)


def _checked(
    *,
    max_steps: int,
    max_repeats: int,
    call_timeout: float | None,
    context_window: int | None,
    system_prompt: Any,
) -> None:
    """The loop settings ``ReAct`` and :func:`middleware` share, checked once, the same way."""
    if call_timeout is not None and call_timeout <= 0:
        raise ConfigurationError("call_timeout is a number of seconds over 0")
    for name, value, least in (("max_steps", max_steps, 1), ("max_repeats", max_repeats, 2)):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ConfigurationError(f"{name} is a number of steps, {least} or more: not {value!r}")
    if context_window is not None and context_window <= 0:
        raise ConfigurationError("context_window is a number of tokens over 0")
    if system_prompt is not None and not isinstance(system_prompt, Stored):
        raise ConfigurationError(
            "middleware(system_prompt=) is a stored prompt (stored(...)): give a text to the "
            "graph's own system_prompt"
        )


@removed(
    capabilities="say what the agent can and cannot do in the graph's own system_prompt",
    tool_guidance=_NO_GUIDANCE,
    answer_check=_NO_CHECK,
)
def middleware(
    *,
    max_steps: int = 12,
    max_repeats: int = 3,
    call_timeout: float | None = None,
    context_window: int | None = None,
    system_prompt: Stored | None = None,
    skills: Any = None,
) -> list[Any]:
    """The harness's middleware for a ``create_agent`` or ``create_deep_agent`` graph — what
    ``ReAct`` adds to Deep Agents, the same settings meaning the same:

        graph = create_deep_agent(model, tools=[quote], middleware=middleware(max_steps=20),
                                  checkpointer=RunCheckpointer())
        agent = h.wrap(graph, id="stock")

    In order: planning on a long task (:class:`~.automatic.Planning`: in ``create_agent``; in
    ``create_deep_agent`` it steps aside, Deep Agents' planning being the ``TodoListMiddleware``
    a team adds beside it, offered at every window); the run's tools per
    model call, offered per turn, the memory and gateway MCP tools among them
    (:class:`~.middleware.HarnessTools`); the graph's own tools governed with full parity
    (:class:`~.middleware.GovernTools`); ``max_repeats`` (:class:`~.middleware.StallGuard`);
    ``max_steps`` model calls (LangChain's ``ModelCallLimitMiddleware``,
    :func:`~.middleware.step_limit`: counted per invocation here, per run in ``ReAct``); the run's
    budget (:class:`~.automatic.Budgeted`); on a known ``context_window``, older tool results
    cleared past half of it (LangChain's ``ClearToolUsesEdit``) and ``read_file`` to read them
    back; the request made to fit the window, never failing for its size
    (:class:`~.middleware.FitWindow`: the tools narrowed and compacted, the longest results
    cut, older turns left out — only as far as
    needed); and
    :class:`~.middleware.ModelHooks` (the run's hooks, the span, ``call_timeout`` and the
    run's time left, a ``stored(...)`` ``system_prompt`` pinned for the run, the gateway's
    headers on a routed model); last, the prompt cache (:class:`~.middleware.PromptCache`:
    LangChain's ``AnthropicPromptCachingMiddleware`` for an Anthropic model, a routed name too,
    in Deep Agents' own one's place, as ``ReAct`` has it). Outside a harness run each steps
    aside. ``skills`` (a skill source, or several combined: ``trellis.skills``) gives each run
    ``list_skills`` and ``load_skill`` and tells it the listing, as ``ReAct(skills=)``."""
    from trellis.harness.middleware import PromptCache

    return [
        *_middleware(
            max_steps=max_steps,
            max_repeats=max_repeats,
            call_timeout=call_timeout,
            context_window=context_window,
            system_prompt=system_prompt,
            yields=True,
            skills=given_set(skills),
        ),
        PromptCache(),
    ]


def _middleware(
    *,
    max_steps: int,
    max_repeats: int,
    call_timeout: float | None,
    context_window: int | None,
    system_prompt: Stored | None,
    held: frozenset[str] = frozenset(),
    planned: bool = False,
    files: bool = True,
    summarization: Any = None,
    card: Any = None,
    scoped: bool = False,
    yields: bool = False,
    skills: SkillSet | None = None,
) -> list[Any]:
    """:func:`middleware`, and what only ``ReAct`` knows: the Deep Agents tools held until a
    long task (``held``: with no Deep Agents capability asked for, the scratch file tools and
    the general-purpose ``task`` helper), whether planning and ``read_file`` are offered from
    the start (``planned``, ``files``: a capability was asked for), and Deep Agents'
    ``summarization``, placed after what narrows the tools so it counts what the model is
    sent; and whether its thread is the run (``scoped``: ``max_steps`` counts the run, a
    resume included — :func:`~.middleware.step_limit`). ``yields`` (:func:`middleware`'s, never
    ``ReAct``'s): planning steps aside in a ``create_deep_agent`` graph, whose planning is the
    ``TodoListMiddleware`` a team adds (:class:`~.automatic.Planning`). ``skills``: carried by
    its :class:`~.middleware.HarnessTools`, where the harness finds them (``skills.give``)."""
    _checked(
        max_steps=max_steps,
        max_repeats=max_repeats,
        call_timeout=call_timeout,
        context_window=context_window,
        system_prompt=system_prompt,
    )
    from trellis.harness import automatic
    from trellis.harness import middleware as ours

    window = context_window
    clearing = (
        [
            ours.SentEditing(
                edits=[
                    ours.ThisTurnsResults(
                        trigger=int(CLEAR_AT * window),
                        clear_at_least=int(MIN_FREED * window),
                        keep=KEEP_RESULTS,
                        exclude_tools=(ours.READ_FILE,),
                        placeholder=CLEARED,
                    )
                ],
                # what it counts: with a summarization after it, its summary in its place
                summarized=summarization is not None,
            )
        ]
        if window is not None
        else []
    )
    reads = (
        [ours.ReadTools(cleared=window is not None, files=files)]
        if window is not None or not files
        else []
    )
    return [
        # what a long task is offered, decided before anything reads the request's tools
        automatic.Planning(window=window, always=planned, yields=yields),
        *([automatic.LongTaskTools(window=window, tools=held)] if held else []),
        ours.HarnessTools(context_window=window, skills=skills),
        ours.GovernTools(),
        ours.StallGuard(max_repeats),
        ours.step_limit(max_steps, scoped=scoped),
        automatic.Budgeted(),
        *clearing,
        *reads,
        # the sandbox's environment card in execute's description (``sandbox.backend``)
        *([card] if card is not None else []),
        # the request made to fit the window, after everything that adds to it; a
        # summarization after it summarizes the older turns, else it leaves them out
        ours.FitWindow(window, turns=summarization is None, finder=True),
        *([ours.StateKept(), summarization] if summarization is not None else []),
        ours.ModelHooks(timeout=call_timeout, prompt=system_prompt),
    ]


@removed(
    checkpointer="a ReAct graph keeps its checkpoint in the run; for a graph with a "
    "checkpointer of your own, create_agent(..., middleware=middleware(), checkpointer=...)",
    store="a wrapped ReAct's store is the memory service; for a graph with a store of your own, "
    "create_agent(..., middleware=middleware(), store=...)",
    capabilities="say what the agent can and cannot do in system_prompt",
    tool_guidance=_NO_GUIDANCE,
    answer_check=_NO_CHECK,
)
def ReAct(
    system_prompt: str | Stored,
    model: str | Any,
    *,
    tools: Sequence[Any] = (),
    subagents: Sequence[Any] = (),
    memory_files: list[str] | None = None,
    permissions: list[Any] | None = None,
    backend: Any = None,
    response_format: type[BaseModel] | dict[str, Any] | None = None,
    state_schema: type[Any] | None = None,
    context_schema: type[Any] | None = None,
    cache: Any = None,
    max_steps: int = 12,
    max_repeats: int = 3,
    call_timeout: float | None = None,
    context_window: int | None = None,
    effort: str | None = None,
    middleware: Sequence[Any] = (),
    skills: Any = None,
) -> Any:
    """A Deep Agents graph (``create_deep_agent``) — lean alone, its Deep Agents machinery
    offered once the run shows a long task; Deep Agents from the first step when a Deep Agents
    capability is asked for: ``backend``, a sub-agent of its own, ``memory_files``,
    ``permissions`` — answering with ``system_prompt`` (its
    instructions: a string, or ``stored("name", **vars)``, a stored prompt of the gateway pinned
    for each run) and ``model`` (a model name, routed per call — Bifrost, else the provider's own
    key — or a LangChain chat model), its answer a ``response_format`` (a pydantic model or a
    JSON schema) when given.

    ``tools`` are what it may call: functions, ``tool(...)``, ``mcp(...)``, ``openapi(...)`` —
    run by the harness (governed, journaled, recorded) — and LangChain tools, which the graph
    runs itself (governed as the harness's). ``subagents`` are what it hands tasks to: Deep
    Agents' own (a ``SubAgent`` dict — ``name``, ``description``, ``system_prompt``, ``mode``,
    ``tools``, ``model``, ``middleware``, ``skills``, ``permissions``, ``response_format``; its
    ``interrupt_on`` is Deep Agents' own approval gate, asked once — a
    ``CompiledSubAgent`` ``{"name", "description", "runnable"}``, a ``ReAct`` graph among them),
    each called through Deep Agents' ``task`` tool, and wrapped agents (``h.wrap(...)``) and
    ``a2a(url)``, each a tool of its own; every one a child run. Code runs in
    ``backend=sandbox()``, the run's own sandbox. Every run also has the MCP tools the virtual
    key allows and the memory tools.

    ``skills`` (a skill source, or several combined: ``trellis.skills``) gives its runs
    ``list_skills`` and ``load_skill``, its helpers too, and tells each the listing. Deep
    Agents' own, passed as they are, any of them making it Deep Agents from its first step:
    ``memory_files`` (its ``memory``: ``AGENTS.md``-style files loaded into the instructions),
    ``permissions``, ``backend`` (``JournalBackend()``: the graph's state, kept in the run's
    journal); LangChain's: ``state_schema``, ``context_schema``, ``cache``. Its checkpoint is kept
    in the run (:class:`~.middleware.RunCheckpointer`) and its store is the memory service.

    The loop's settings are :func:`middleware`'s: ``max_steps``, ``max_repeats``,
    ``call_timeout`` (each model call's), ``context_window`` (else the model's profile);
    ``effort`` is the reasoning effort sent with every call of a model name. ``middleware``
    adds yours; one named as the harness's is refused."""
    try:
        from deepagents import create_deep_agent
        from deepagents.backends import StateBackend
        from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
        from deepagents.middleware.summarization import (
            compute_summarization_defaults,
            create_summarization_middleware,
        )

        from trellis.harness import automatic
        from trellis.harness import middleware as ours
    except ImportError as exc:  # pragma: no cover - the react extra installs them
        raise ConfigurationError(
            "ReAct needs the react extra: pip install 'trellis-harness[react]'"
        ) from exc
    _checked(
        max_steps=max_steps,
        max_repeats=max_repeats,
        call_timeout=call_timeout,
        context_window=context_window,
        system_prompt=None,
    )
    given = given_set(skills)
    backend, files_backend = _backend(backend)
    if effort is not None and not isinstance(model, str):
        raise ConfigurationError("effort is for a model name: set it on your own chat model")
    named = model if isinstance(model, str) else None
    # the model call's bound is ``ModelHooks``' (with the run's time left): applied once, not
    # again by the model's own client
    chat = routed_chat_model(model, effort=effort) if isinstance(model, str) else model
    window = _window(chat, context_window, named)
    own, run = _split(tools)
    provided = _provided(own)
    strategies = _strategies(subagents)
    native, helpers = _subagents(
        subagents,
        call_timeout=call_timeout,
        max_steps=max_steps,
        max_repeats=max_repeats,
        provided=provided,
    )
    tasks = _background(native, helpers, strategies, max_steps=max_steps)
    own_helpers = {s.get("name") for s in native}
    profiled = _profiled(chat, window)
    cached, middleware = ours.prompt_cache(middleware)
    stored_prompt = system_prompt if isinstance(system_prompt, Stored) else None
    instructions = system_prompt if not isinstance(system_prompt, Stored) else None
    asked = _deep(
        backend=backend,
        native=native,
        memory_files=memory_files,
        permissions=permissions,
    )
    card = _card(files_backend)
    # Deep Agents' general-purpose helper, given as a sub-agent of the same name is (its own
    # way to say what it is): the run's tools and the loop's guards, as any other of ReAct's
    general = _native(
        dict(GENERAL_PURPOSE_SUBAGENT),
        call_timeout=call_timeout,
        max_steps=max_steps,
        max_repeats=max_repeats,
        provided=provided,
    )
    _carded([general, *native], card)  # ``execute`` on the harness's code, in each helper
    # a Deep Agents capability asked for: Deep Agents' tools from the first step (files
    # outside the graph's state — a disk, a store, a sandbox — governed) and its summarization
    # of the older turns, unless the window is known to have no room for them
    # (``automatic.MIN_WINDOW``): one owner of the window either way. None asked for, or no
    # room: the same graph, its scratch tools, its general-purpose helper and planning held
    # until the run shows a long task (``automatic.long_task``), large results kept by the run
    # and the window fitted by ``FitWindow``, as on ``create_agent`` with ``middleware()`` —
    # under that window Deep Agents' summarization measured worse than ``FitWindow`` (it saved
    # again the results the run keeps and spent model calls on summaries: 6 of 8 small-window
    # cases right against 8 of 8, one out of time)
    outside = not isinstance(files_backend, StateBackend)
    first = asked and (window is None or window >= automatic.MIN_WINDOW)
    held = (
        frozenset()
        if first
        else (frozenset() if outside else automatic.SCRATCH)
        | (frozenset() if native else frozenset({automatic.TASK}))
    )
    defaults = _middleware(
        max_steps=max_steps,
        max_repeats=max_repeats,
        call_timeout=call_timeout,
        context_window=window,
        system_prompt=stored_prompt,
        held=held,
        planned=first,
        files=first or outside or bool(memory_files),
        summarization=(
            _placed(create_summarization_middleware(profiled, files_backend), PLACED)
            if first
            else None
        ),
        card=card,
        scoped=True,
        skills=given,
    )
    graph = create_deep_agent(
        profiled,
        tools=own,
        system_prompt=instructions,
        # Deep Agents' summarization stands after the harness's narrowing, which it counts;
        # the prompt cache in its own caching middleware's place
        middleware=[
            _nothing(SUMMARIZATION),
            *([tasks] if tasks is not None else []),
            *([provided] if provided is not None else []),
            *stacked(defaults, middleware),
            cached,
        ],
        # Deep Agents' own dicts, as given, and its general-purpose helper unless one is named
        subagents=cast(Any, native if general["name"] in own_helpers else [general, *native]),
        memory=memory_files,
        permissions=permissions,
        # the harness's code: the paths of its working folder routed there, one file each
        backend=getattr(files_backend, "routed", lambda: files_backend)(),
        response_format=response_format,
        state_schema=state_schema,
        context_schema=context_schema,
        checkpointer=ours.RunCheckpointer(),
        cache=cache,
        name="react",
    )
    _declared(graph, backend=files_backend, outside=outside, helper_only=not native, kept=not asked)
    if tasks is not None:
        tasks.compiled(_compiled(graph))
    # where its summarization starts: its own tools are counted in what a request holds, so
    # the replay alone never sets it off (one owner of the window, ``Agent.conversation_budget``)
    # (a fraction where the window is known, which ``_profiled`` gives the model; else a count
    # of tokens of no window, whose share cannot be said)
    kind, share = compute_summarization_defaults(profiled)["trigger"]
    summarized = float(share) if first and kind == "fraction" else None
    described = _described(
        graph, named, window, instructions, [*run, *helpers], summarized=summarized
    )
    if provided is not None:  # of the run's tool set, beside what its tool nodes run
        setattr(described, PROVIDER_TOOLS, list(provided.specs.values()))
    if tasks is not None:  # the agents it starts in the background (``list_runs`` lists them)
        setattr(described, BACKGROUND_ATTRIBUTE, tasks.offered)
    return described


def _provided(own: Sequence[Any]) -> Any:
    """The middleware that governs and records the provider's own tools among ``own`` (each a
    ``dict``: ``provider_tools.ProviderTools``); none when there are none."""
    from trellis.harness.provider_tools import ProviderTools, checked

    given = [t for t in own if isinstance(t, dict)]
    return ProviderTools(checked(given)) if given else None


#: What Deep Agents' ``update_strategy`` says a follow-up does with the task's run at work, as
#: the conversation's modes: ``interrupt`` stops it, ``enqueue`` waits for it.
UPDATE_STRATEGIES: Final[Mapping[str, Mode]] = {
    "interrupt": Mode.INTERRUPT,
    "enqueue": Mode.QUEUE,
}


def _strategies(subagents: Sequence[Any]) -> dict[str, Mode]:
    """Each Deep Agents sub-agent's ``update_strategy`` (Deep Agents' ``AsyncSubAgent`` key,
    taken by one that runs in the harness too, for its tasks' follow-ups:
    :data:`UPDATE_STRATEGIES`), out of its spec: an ``AsyncSubAgent`` keeps its own, which Deep
    Agents reads."""
    found: dict[str, Mode] = {}
    for given in subagents:
        if isinstance(given, dict) and "update_strategy" in given and "graph_id" not in given:
            strategy = given.pop("update_strategy")
            if strategy not in UPDATE_STRATEGIES:
                raise ConfigurationError(
                    f"{given.get('name')}: update_strategy is 'interrupt' or 'enqueue', "
                    f"not {strategy!r}"
                )
            found[str(given["name"])] = UPDATE_STRATEGIES[strategy]
    return found


def _background(
    native: Sequence[Mapping[str, Any]],
    helpers: Sequence[Any],
    strategies: Mapping[str, Mode],
    *,
    max_steps: int,
) -> Any:
    """Background tasks for ``ReAct``'s own sub-agents — its wrapped agents and the Deep Agents
    sub-agents that run in the harness — with Deep Agents' async sub-agent tools
    (``bridges.background_tasks.BackgroundTasks``); none without such a sub-agent, nor with a
    remote one (an ``AsyncSubAgent``, ``graph_id``): its tasks are Deep Agents' own, on its
    server, with the same tools, and the two are not mixed."""
    from trellis.harness.agent import Agent

    agents = [h for h in helpers if isinstance(h, Agent)]
    if any("graph_id" in s for s in native) or not (native or agents):
        return None
    from trellis.harness.bridges.background_tasks import BackgroundTasks
    from trellis.harness.subagents import described

    found: dict[str, Agent | None] = {str(s["name"]): None for s in native}
    found |= {a.id: a for a in agents}
    said = {str(s["name"]): str(s["description"]) for s in native} | {
        a.id: described(a) for a in agents
    }
    return BackgroundTasks(found, described=said, strategies=strategies, max_steps=max_steps)


def _compiled(graph: Any) -> dict[str, Any]:
    """The compiled graphs of ``graph``'s Deep Agents sub-agents, by name (its ``task`` tool's)."""
    from trellis.harness.adapters.langgraph import TASK_TOOL, bound_tools, named_subagent_graphs

    found: dict[str, Any] = {}
    for tool in bound_tools(graph):
        if getattr(tool, "name", None) == TASK_TOOL:
            found |= named_subagent_graphs(tool)
    return found


def _deep(
    *,
    backend: Any,
    native: Sequence[Any],
    memory_files: Sequence[str] | None,
    permissions: Sequence[Any] | None,
) -> bool:
    """Whether a Deep Agents capability is asked for — files on a backend, a sub-agent of its
    own, memory files, permissions — so ``ReAct`` is Deep Agents from its first step."""
    return backend is not None or bool(native or memory_files or permissions)


def _card(backend: Any) -> Any:
    """The middleware that describes ``execute`` with the run's sandbox's environment card,
    for a backend that is one (``sandbox.backend.SandboxCard``); on the harness's own code
    (``CodeBackend``), in a few words, and off in a run without code (``CodeCard``)."""
    from trellis.harness.sandbox.backend import CodeBackend, CodeCard, SandboxBackend, SandboxCard

    if isinstance(backend, CodeBackend):
        return CodeCard()
    return SandboxCard(backend.source) if isinstance(backend, SandboxBackend) else None


def _carded(helpers: Sequence[dict[str, Any]], card: Any) -> None:
    """Each declarative helper of the graph (its own ``middleware``) given ``card`` too, when it
    is the harness's code's (``CodeCard.helpers``): their ``execute`` is the same backend's."""
    for spec in (h for h in helpers if "middleware" in h and getattr(card, "helpers", False)):
        spec["middleware"] = [*spec["middleware"], card]


def _backend(given: Any) -> tuple[Any, Any]:
    """``backend=`` as Deep Agents takes it — ``sandbox()`` is the run's sandbox as its backend
    (``sandbox().deep_agent()``'s), any other as it is — and the graph's files backend: the
    one given, else the harness's (``sandbox.default_files``: its ``execute`` in the sandbox
    the harness gives the run's agent, where one can be made)."""
    from trellis.harness.sandbox import SandboxSource, default_files

    given = given.deep_agent()["backend"] if isinstance(given, SandboxSource) else given
    return given, given if given is not None else default_files()


def _window(chat: Any, given: int | None, named: str | None) -> int | None:
    """The model's context window (:func:`window_of`), said in the log — or, unknown, said once
    with what it turns off (:func:`_unknown`)."""
    window, source = window_of(chat, given)
    if window is None:
        _unknown(named or type(chat).__name__)
    else:
        log.info("the context window of %s: %d tokens (%s)", named or "the model", window, source)
    return window


def _described(
    graph: Any,
    named: str | None,
    window: int | None,
    instructions: str | None,
    run: list[Any],
    *,
    summarized: float | None,
) -> Any:
    """What the harness reads of the graph: the model's name, the window when known (the
    pushed memory context's budget is a share of it, and the replayed conversation's is what
    is left of it, under the share at which its own summarization starts: ``summarized``),
    its instructions' text, and the tools it runs for the agent."""
    graph = graph.with_config(
        metadata={
            MODEL_METADATA: named,
            WINDOW_METADATA: window,
            PROMPT_METADATA: instructions,
            SUMMARIZED_METADATA: summarized,
        }
    )
    setattr(graph, TOOLS_ATTRIBUTE, run)
    return graph


def _split(tools: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """``tools`` as the graph's own (LangChain tools: its tool node runs them, governed) and
    the harness's (functions, ``tool()``, ``mcp()``, ``openapi()``: the run's toolbox). A
    sandbox is a backend, and an agent a sub-agent: either given here is refused, saying so."""
    from langchain_core.tools import BaseTool

    from trellis.harness.agent import Agent
    from trellis.harness.sandbox import SandboxSource, SandboxTools
    from trellis.harness.tools.sources import A2ASource

    for given in tools:
        if isinstance(given, SandboxSource | SandboxTools):
            raise ConfigurationError(
                "ReAct runs code in its backend: ReAct(backend=sandbox()), not tools="
            )
        if isinstance(given, Agent | A2ASource):
            raise ConfigurationError(
                f"an agent is a sub-agent: ReAct(subagents=[...]), not tools= ({given!r})"
            )
    # a provider's own tool (a ``dict``: web search, code execution) is the graph's, bound to
    # the model as LangChain binds it (``provider_tools``)
    own = [t for t in tools if isinstance(t, BaseTool | dict)]
    return own, [t for t in tools if not isinstance(t, BaseTool | dict)]


def _subagents(
    subagents: Sequence[Any],
    *,
    call_timeout: float | None,
    max_steps: int,
    max_repeats: int,
    provided: Any,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """``subagents=`` as Deep Agents' (its ``SubAgent``, ``CompiledSubAgent`` and
    ``AsyncSubAgent`` dicts, :func:`_native`) and the harness's (wrapped agents and
    ``a2a(url)``, each a tool whose call is a child run)."""
    from langgraph.pregel import Pregel

    from trellis.harness.agent import Agent
    from trellis.harness.tools.sources import A2ASource

    native: list[dict[str, Any]] = []
    helpers: list[Any] = []
    for given in subagents:
        if isinstance(given, Agent | A2ASource):
            helpers.append(given)
        elif isinstance(given, Mapping) and {"name", "description"} <= set(given):
            native.append(
                _native(
                    dict(given),
                    call_timeout=call_timeout,
                    max_steps=max_steps,
                    max_repeats=max_repeats,
                    provided=provided,
                )
            )
        elif isinstance(given, Pregel):
            raise ConfigurationError(
                "a graph is a sub-agent with its name and what it is for: "
                '{"name": ..., "description": ..., "runnable": graph} (Deep Agents\' '
                "CompiledSubAgent)"
            )
        else:
            raise ConfigurationError(
                "subagents= takes Deep Agents' sub-agents (a dict with name and description), "
                f"wrapped agents (h.wrap(...)) and a2a(url), not a {type(given).__name__}"
            )
    return native, helpers


def _native(
    spec: dict[str, Any],
    *,
    call_timeout: float | None,
    max_steps: int,
    max_repeats: int,
    provided: Any = None,
) -> dict[str, Any]:
    """A Deep Agents sub-agent as ``ReAct`` gives it: a compiled one (``runnable``) or a remote
    one (``graph_id``) as it is; a declarative one with its model name routed as ``ReAct``'s,
    the loop's guards (``StallGuard``, ``ModelCallLimitMiddleware``, ``ModelHooks``: its own
    middleware of those names kept), the prompt cache (``middleware.PromptCache``, around its
    own ``AnthropicPromptCachingMiddleware``); its ``interrupt_on`` is Deep Agents' own
    (LangChain's ``HumanInTheLoopMiddleware`` in the sub-agent: its ``when``,
    ``allowed_decisions`` and ``description`` as given), an approval the harness asks once —
    governance takes the gate's decision for its own. One that names no ``tools`` has the
    run's, as Deep
    Agents gives it the main agent's: ``ReAct``'s are offered per model call
    (``HarnessTools``, governed: ``GovernTools``), so it is given those two; one that names
    its own tools has exactly those. The provider's own tools it is given — its own, else the
    main agent's (``provided``), which Deep Agents hands it — are governed and recorded as the
    main agent's are (``provider_tools.ProviderTools``)."""
    if "graph_id" in spec:  # an async sub-agent on a server: what it is told to call
        return _remote(spec)
    if "runnable" in spec:
        return spec
    from trellis.harness import middleware as ours

    if isinstance(spec.get("model"), str):
        spec["model"] = routed_chat_model(spec["model"])
    cache, given = ours.prompt_cache(spec.get("middleware") or [])
    names = {m.name for m in given}
    served = _provided(spec["tools"]) if "tools" in spec else provided
    guards = [
        *([] if "tools" in spec else [ours.HarnessTools(), ours.GovernTools()]),
        *([] if served is None else [served]),
        ours.StallGuard(max_repeats),
        ours.step_limit(max_steps),
        ours.ModelHooks(timeout=call_timeout),
        cache,
    ]
    spec["middleware"] = [*given, *(g for g in guards if g.name not in names)]
    return spec


def _remote(spec: dict[str, Any]) -> dict[str, Any]:
    """A Deep Agents async sub-agent (``AsyncSubAgent``) as it is: its ``webhook`` — the URL its
    server is told to call with each run's outcome — checked as every URL the harness hands on
    is (``outbound.validate_url``: https, public); a refused one is refused here."""
    from trellis.harness.outbound import TargetRefused, validate_url

    if spec.get("webhook"):
        try:
            validate_url(str(spec["webhook"]))
        except TargetRefused as exc:
            raise ConfigurationError(f"{spec.get('name')}: its webhook: {exc}") from exc
    return spec


def _declared(
    graph: Any,
    *,
    backend: Any,
    outside: bool,
    helper_only: bool,
    kept: bool = False,
) -> None:
    """What the harness reads of Deep Agents' tools — the agent's and its sub-agents' — set on
    them: on a ``backend`` outside the graph's state (``outside``) the file tools are governed
    as any tool, reading or writing (``middleware.OUTSIDE_STATE``); ``execute`` on a backend
    that runs nothing, and the ``task`` tool when its only helper is the general-purpose one
    (``helper_only``: offered on a long task), are the graph's machinery, not tools of the
    agent's set (``middleware.MACHINERY``). ``task`` says what it does whichever helper it
    hands to: the hand-over is a read (``adapters.base.helper`` — each call the helper then
    makes is governed on its own). Left out of the run's set as machinery, it had said
    nothing, and a call of a tool that says nothing asks a person: every task handed to the
    general-purpose helper paused for an approval of nothing."""
    from deepagents.middleware.filesystem import supports_execution

    from trellis.harness.adapters.base import helper
    from trellis.harness.adapters.langgraph import TASK_TOOL, graph_tools
    from trellis.harness.middleware import (
        FILE_TOOLS,
        KEPT_BY_RUN,
        MACHINERY,
        READ_FILE,
        framework_made,
        outside_state,
        spec_of,
    )

    runs = supports_execution(backend)
    for tool in graph_tools(graph):
        marks: dict[str, Any] = {}
        if not framework_made(tool):
            continue  # the agent's own tool of that name: it says what it does itself
        if outside and tool.name in FILE_TOOLS:
            marks = outside_state(tool.name)
        elif tool.name == TASK_TOOL:
            marks = {"side_effects": helper(spec_of(tool)).side_effects}
            marks |= {MACHINERY: True} if helper_only else {}
        elif tool.name == "execute" and not runs:
            marks = {MACHINERY: True}
        elif kept and tool.name == READ_FILE:
            marks = {KEPT_BY_RUN: True}
        if marks:
            tool.metadata = {**(tool.metadata or {}), **marks}


#: What a default middleware of ``ReAct`` is set by, where a parameter sets it: a given one of
#: the same name is refused, naming it (it would have replaced the default silently).
SET_BY: Final = {
    "ModelCallLimitMiddleware": "max_steps=",
    "StallGuard": "max_repeats=",
    "ModelHooks": "call_timeout= and system_prompt=stored(...) (and h.wrap(hooks=) for the hooks)",
    "ContextEditingMiddleware": "context_window=",
}


#: The harness's middleware that runs the run's tools: given to ``ReAct(middleware=)``, it is
#: :func:`middleware`'s whole part given again.
HARNESS_TOOLS: Final = "HarnessTools"


#: The default middleware a measurement turns off (:func:`defaults_off`), by name.
_OFF: ContextVar[frozenset[str]] = ContextVar("trellis_react_off", default=frozenset())


@contextlib.contextmanager
def defaults_off(*names: str) -> Iterator[None]:
    """``ReAct`` graphs built inside leave out the default middleware ``names`` — the
    harness's, and Deep Agents' (replaced by one that does nothing: Deep Agents replaces a
    middleware of the same name) — a measurement of what each is worth (``benchmark.cost``'s
    ``main-<piece>`` variants). Not an option of ``ReAct``: a graph built for an agent has every
    default."""
    token = _OFF.set(frozenset(names))
    try:
        yield
    finally:
        _OFF.reset(token)


def stacked(defaults: Sequence[Any], given: Sequence[Any]) -> list[Any]:
    """The middleware the graph is built with: the defaults, then the given ones, added before
    the last default (``ModelHooks``, so its span shows what the model is sent). A given one
    named as a default is refused, naming what sets that default: it never replaces it."""
    names = {m.name for m in defaults}
    taken = [m.name for m in given if m.name in names]
    if HARNESS_TOOLS in taken:  # only middleware() gives it: the harness's part, again
        raise ConfigurationError(
            "ReAct(middleware=) got middleware(): middleware() is the harness's part for your "
            "own create_agent or create_deep_agent graph, and ReAct already has it (its "
            "settings are ReAct's own parameters)"
        )
    if taken:
        said = "; ".join(
            f"{name} is the harness's ({SET_BY.get(name, 'always on')})" for name in taken
        )
        raise ConfigurationError(
            f"ReAct(middleware=) adds your middleware and replaces none of the harness's: {said}"
        )
    off = _OFF.get()
    kept = [m for m in defaults[:-1] if m.name not in off]
    stand_ins = [_nothing(name) for name in sorted(off - names)]
    return [*kept, *stand_ins, *given, defaults[-1]]


#: Deep Agents' summarization, by its name, and by the name ``ReAct`` places it under: after
#: the harness's middleware that narrow the tools, so its budget counts what the model is sent.
SUMMARIZATION: Final = "SummarizationMiddleware"
PLACED: Final = "ReActSummarization"


def _placed(found: Any, name: str) -> Any:
    """``found`` (a middleware) named ``name``: Deep Agents keeps one middleware per name."""
    found.__class__ = _named_class(type(found), name)
    return found


def _nothing(name: str) -> Any:
    """A middleware that does nothing, named ``name`` (the Deep Agents one it stands in for)."""
    from langchain.agents.middleware import AgentMiddleware

    return _named_class(AgentMiddleware, name)()


@functools.lru_cache(maxsize=SAID_ONCE)  # one class per (base, name), not one per build
def _named_class(base: type, name: str) -> type:
    """A subclass of ``base`` whose middleware ``name`` is ``name``."""
    return type(name, (base,), {"__module__": __name__, "name": property(lambda self: name)})


def window_of(model: Any, given: int | None = None) -> tuple[int | None, str]:
    """The context window ``ReAct`` builds with, and what said so: ``given``, else the chat
    model's profile (``profile``: LangChain's, or for a model name it has none of, what the
    route says — ``gateways.routed_chat_model``); ``(None, "unknown")`` when neither says."""
    if given is not None:
        return given, "given"
    found = context_window(model)
    return (found, "profile") if found is not None else (None, "unknown")


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per name, of the most recent
def _unknown(name: str) -> None:
    log.warning(
        "the context window of %s is not known: clearing old tool results and the long-task "
        "tools are off (ReAct(context_window=) turns them on)",
        name,
    )


def _profiled(model: Any, window: int | None) -> Any:
    """The model, its profile naming the window ReAct uses (what Deep Agents' summarization's
    thresholds are shares of): a copy, when it is given and the model says otherwise — the
    window the model said kept beside it (``middleware.OWN_WINDOW``) —; the model as it is
    when the window is not known (Deep Agents' own thresholds)."""
    from trellis.harness.middleware import OWN_WINDOW

    profile = getattr(model, "profile", None)
    if window is None or (isinstance(profile, dict) and profile.get("max_input_tokens") == window):
        return model
    # the model's own window stays known beside the one given: a reply is reserved out of it
    said = (profile or {}).get("max_input_tokens")
    own = {OWN_WINDOW: said} if said else {}
    return model.model_copy(
        update={"profile": {**(profile or {}), **own, "max_input_tokens": window}}
    )
