"""What ``ReAct`` turns on by itself, from what a run shows — each a LangChain or Deep Agents
middleware used as it is, the harness's code only the trigger and the glue that keeps it
governed, journaled and resumable. A task that does not need one never sees it: a short task's
model calls are what they were before any of these existed (the tools, the instructions).

* **A long task** — :func:`long_task`: a conversation that has outgrown :data:`LONG_AT` of
  the model's window, where ``ReAct`` starts clearing old tool results — on a model whose
  window is known and has room for them (:data:`MIN_WINDOW`; an unknown window: off) gets:

  * ``planning`` — LangChain's ``TodoListMiddleware`` (:class:`Planning`): the ``write_todos``
    tool and its instructions;
  * ``files`` — Deep Agents' scratch file tools (:data:`SCRATCH`: ``ls``, ``write_file``,
    ``edit_file``, ``delete``, ``glob``, ``grep``) beside ``read_file``, and its
    general-purpose ``task`` helper when the agent has no sub-agents of its own
    (:class:`LongTaskTools` offers them; Deep Agents' ``FilesystemMiddleware`` and
    ``SubAgentMiddleware`` have them all along), on a :class:`JournalBackend`: the files are
    the graph's state, so the run's journal keeps them (a pause, a crash, another worker), each
    at most :data:`MAX_FILE_CHARS` and all of a run's at most :data:`MAX_RUN_CHARS`.

* **A budget** given (``h.wrap(budget=)``) — :class:`Budgeted`: once it is spent, one more call
  without tools for the best answer with what the run has.

"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from typing import Any, Final

from deepagents.backends import StateBackend
from deepagents.backends.protocol import EditResult, WriteResult
from deepagents.backends.utils import file_data_to_string
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain.agents.middleware.todo import TodoListMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.config import get_config

from trellis.harness import budget
from trellis.harness.middleware import _named, no_tool
from trellis.harness.runtime import current

#: The smallest context window the long-task tools are offered in, in tokens: together they
#: cost about 2,600 tokens of instructions and definitions on every call, which a smaller
#: window cannot spare.
MIN_WINDOW: Final = 32_000
#: The share of the window a conversation fills from which its task is long — where ``ReAct``
#: starts clearing old tool results (``ThisTurnsResults``' trigger): the tools join a request
#: that is edited anyway, so a provider's prompt cache is rewritten once, not once more. The
#: priced pilot's switch after three model calls rewrote it on half of 12 long cases (cached
#: input 456,000 tokens down to 337,000, the cost up a third) for tools no model call used.
LONG_AT: Final = 0.5
#: ``write_todos``: the planning tool.
TODOS: Final = "write_todos"
#: The ``configurable`` key of a run in plan mode (``framework_options={"configurable":
#: {"plan_mode": True}}``: ``plan_mode.PlanMode``), whose plan is ``write_todos``.
PLAN_MODE: Final = "plan_mode"
#: Deep Agents' scratch file tools a long task is offered (``read_file`` reads saved results
#: anyway: ``ReadTools``).
SCRATCH: Final = frozenset({"ls", "write_file", "edit_file", "delete", "glob", "grep"})
#: Deep Agents' sub-agent tool: its general-purpose helper is a long task's.
TASK: Final = "task"
#: A file the model writes holds at most this many characters; all of a run's at most
#: :data:`MAX_RUN_CHARS`. What the harness saves itself (a large result, a summarized
#: history) is not counted.
MAX_FILE_CHARS: Final = 100_000
MAX_RUN_CHARS: Final = 1_000_000
RESERVED: Final = ("/large_tool_results/", "/conversation_history/")


def long_task(request: ModelRequest[Any], window: int) -> bool:
    """Whether the conversation has outgrown :data:`LONG_AT` of ``window``, counted as
    LangChain's context editing counts it (the request's messages, approximately). It is the
    run's own behaviour, never the request's wording, and it holds for the rest of the thread:
    a conversation only grows."""
    return count_tokens_approximately(request.messages) > int(LONG_AT * window)


def plan_mode_asked() -> bool:
    """Whether the graph run this is called in (a middleware's hook, a node) entered plan mode
    (:data:`PLAN_MODE`, in its config)."""
    return bool((get_config().get("configurable") or {}).get(PLAN_MODE))


class _LongTasks:
    """What the long-task middleware share: the model's context window (``None``: not known —
    no room is assumed, so they are off), and whether this call gets their tools."""

    window: int | None = None

    def wanted(self, request: ModelRequest[Any]) -> bool:
        window = self.window
        return window is not None and window >= MIN_WINDOW and long_task(request, window)


def without_tools(request: ModelRequest[Any], names: Collection[str]) -> ModelRequest[Any]:
    """The request without the tools ``names`` (the same request when it offers none)."""
    kept = [t for t in request.tools if _named(t) not in names]
    return request if len(kept) == len(request.tools) else request.override(tools=kept)


# --------------------------------------------------------------------------- the budget
class Budgeted(AgentMiddleware):
    """The run's budget (``budget``; ``trellis.harness.budget``; ``ModelHooks`` counts what
    every model reply spent): once it — the run's, or a run it works inside — is spent, one
    more call with no tool, told to answer with what it has (``SPENT``); the run then ends
    ``PARTIAL`` (``BUDGET_EXCEEDED``)."""

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        runtime = current()
        spent = budget.reached(runtime) if runtime is not None else None
        if runtime is not None and spent is not None:
            budget.stopped(runtime, spent)
            told = [*request.messages, HumanMessage(content=budget.SPENT)]
            request = request.override(
                messages=told, tools=[] if request.response_format is not None else request.tools
            )
            if request.tools:
                request = request.override(tool_choice=no_tool(request.model))
        return await handler(request)


# --------------------------------------------------------------------------- planning
class Planning(_LongTasks, TodoListMiddleware):
    """LangChain's ``TodoListMiddleware``, offered on a long task (``planning``): until then
    the model is not sent ``write_todos`` — or from the first call (``always``: a ``ReAct``
    asked for a Deep Agents capability is Deep Agents' from its first step). Its guidance
    travels in the tool's own description (LangChain's), never in the instructions: the system
    prompt stays the same from the first call to the last, so a provider's prompt cache keeps
    its prefix. Named as LangChain's in ``ReAct`` (a team's own there is refused, naming it).

    ``yields`` (``middleware()``'s): named as itself, so a team's ``TodoListMiddleware`` beside
    it is no duplicate, and it steps aside for one — the team's planning works as it does
    alone, offered from the first call: in a ``create_deep_agent`` graph always
    (:meth:`bind_backend`: Deep Agents' planning is the ``TodoListMiddleware`` a team adds), in
    a ``create_agent`` graph where the team adds one (:meth:`beside`, when it is wrapped)."""

    def __init__(
        self, *, window: int | None = None, always: bool = False, yields: bool = False
    ) -> None:
        super().__init__()
        self.window = window
        self.always = always
        self.yields = yields
        self.aside = False
        #: the team's ``write_todos`` it stepped aside for (:meth:`beside`): the one offered
        self.theirs: Any = None

    def bind_backend(self, backend: Any) -> None:
        """Deep Agents' hook (``BackendConsumer``): ``create_deep_agent`` calls it on each
        middleware it is given. One that ``yields`` steps aside there — no ``write_todos`` of
        its own, not named as LangChain's (a team's ``TodoListMiddleware`` beside it is not a
        duplicate), and the team's tool let through as it is."""
        if self.yields:
            self.aside = True
            self.tools = []

    def beside(self, theirs: TodoListMiddleware) -> None:
        """A team's own planning (``theirs``) is in the graph beside it: it steps aside as in
        a Deep Agent, and the model is offered the team's ``write_todos`` — ``create_agent``
        keeps one tool per name, its own or the team's by their order, the same tool but for
        the description the team may have given."""
        self.aside = True
        self.theirs = theirs.tools[0]

    @property
    def name(self) -> str:
        return type(self).__name__ if self.yields else TodoListMiddleware.__name__

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> Any:
        if self.theirs is not None:  # the team's, as it gives it
            tools = [self.theirs if _named(t) == TODOS else t for t in request.tools]
            return await handler(request.override(tools=tools))
        if self.aside or self.always or self.wanted(request) or plan_mode_asked():
            return await handler(request)  # the tool, its description its guidance
        return await handler(without_tools(request, {TODOS}))

    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """LangChain's check of parallel ``write_todos`` calls — the team's own, when aside."""
        return None if self.aside else await super().aafter_model(state, runtime)


def beside_their_planning(graph: Any) -> None:
    """A graph with ``middleware()``'s planning and a team's own ``TodoListMiddleware``
    (``create_agent``, which has no hook to tell it as Deep Agents' ``bind_backend`` does):
    the harness's steps aside for the team's (:meth:`Planning.beside`). Each is found by the
    graph's nodes, as LangChain builds them of its middleware's hooks."""
    nodes = (getattr(graph, "nodes", None) or {}).values()
    found = {id(o): o for o in map(_owner, nodes) if isinstance(o, TodoListMiddleware)}
    theirs = [o for o in found.values() if not isinstance(o, Planning)]
    for ours in (o for o in found.values() if isinstance(o, Planning) and o.yields):
        if theirs:
            ours.beside(theirs[0])


def _owner(node: Any) -> Any:
    """The middleware whose hook a graph node runs (``None``: no middleware's)."""
    return getattr(getattr(getattr(node, "bound", None), "func", None), "__self__", None)


# --------------------------------------------------------------------------- files
class JournalBackend(StateBackend):
    """Deep Agents' ``StateBackend`` — the files are the graph's state, which a ``ReAct`` run
    keeps in its journal (``RunCheckpointer``): they survive a pause, a crash and a move to
    another worker — with the model's files capped: one at most ``max_file`` characters, all
    of the run's at most ``max_run``. What the harness saves itself (:data:`RESERVED`: a large
    result, a summarized history) is not capped here."""

    def __init__(self, *, max_file: int = MAX_FILE_CHARS, max_run: int = MAX_RUN_CHARS) -> None:
        super().__init__()
        self.max_file = max_file
        self.max_run = max_run

    def _too_large(self, file_path: str, size: int) -> str | None:
        if file_path.startswith(RESERVED):
            return None
        if size > self.max_file:
            return (
                f"Error: {file_path} would hold {size} characters; a file holds at most "
                f"{self.max_file}. Write it in parts, or keep only what is needed."
            )
        others = sum(
            len(file_data_to_string(data))
            for path, data in self._read_files().items()
            if path != file_path and data is not None and not path.startswith(RESERVED)
        )
        if others + size > self.max_run:
            return (
                f"Error: this run's files would hold {others + size} characters; a run's "
                f"files hold at most {self.max_run}. Edit or shorten the files already written."
            )
        return None

    def write(self, file_path: str, content: str) -> WriteResult:
        problem = self._too_large(file_path, len(content))
        return WriteResult(error=problem) if problem else super().write(file_path, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        data = self._read_files().get(file_path)
        if data is not None and old_string:
            text = file_data_to_string(data)
            edited = text.replace(old_string, new_string, -1 if replace_all else 1)
            problem = self._too_large(file_path, len(edited))
            if problem:
                return EditResult(error=problem)
        return super().edit(file_path, old_string, new_string, replace_all)


class LongTaskTools(_LongTasks, AgentMiddleware):
    """Deep Agents' tools that only a long task is offered (``tools``: the scratch file tools,
    and ``task`` when its only sub-agent is its general-purpose one): until then the model is
    sent neither them nor what they cost. Deep Agents' ``FilesystemMiddleware`` and
    ``SubAgentMiddleware`` have them all along."""

    def __init__(self, *, window: int | None = None, tools: Collection[str] = SCRATCH) -> None:
        super().__init__()
        self.window = window
        self.held = frozenset(tools)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        if self.wanted(request):
            return await handler(request)
        return await handler(without_tools(request, self.held))
