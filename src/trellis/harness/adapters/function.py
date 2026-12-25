"""A plain async function ``(input, agent) -> answer``, where ``agent`` is the run's
:class:`~trellis.harness.runtime.Runtime` (the same object ``trellis.current()`` returns).

The memory context is ``agent.context`` (and a leading system message when the input is a
message list); tools are called with ``await agent.tools.call(name, **args)``; a pause is
``await agent.ask(...)``, and a resume calls the function again against the journal.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from trellis.contracts import InterruptResolution, ToolSpec
from trellis.harness.adapters.base import (
    Code,
    Extracted,
    HistoryIn,
    Invocation,
    Keeps,
    Narrowing,
    Output,
    ToolFormat,
    no_options,
)
from trellis.harness.history import Said
from trellis.harness.journal import Pending
from trellis.harness.skills import carried


class FunctionAdapter(Keeps):
    name: ClassVar[str] = "function"
    tool_format: ToolFormat = "none"
    fixed_tools: bool = False
    narrows: Narrowing = "none"
    #: the function reads its input as it is: memory's window is in ``agent.context``
    replays_history = False
    #: with memory off, the conversation's earlier turns are ``agent.history``
    history_in: HistoryIn = "messages"
    sessions = False

    def __init__(self) -> None:
        # the function's own LangChain chat models, where LangChain is installed: accounted to
        # the run's budget and watched for a stall (``accounting``), as a graph's are
        with contextlib.suppress(ImportError):
            from trellis.harness import accounting  # noqa: F401
            from trellis.harness.middleware import govern_tool_nodes

            # and a graph it runs itself governed, tool node by tool node
            govern_tool_nodes()

    def thread_store(self, target: Any, options: Mapping[str, Any]) -> Any | None:
        return None

    def own_tools(self, target: Any, sources: Sequence[Any]) -> bool:
        return not sources  # its code calls what it calls (``agent.tools.call``)

    def carried_skills(self, target: Any) -> tuple[Any, list[Any]]:
        """The skills the function is given (``@skills.given(src)``)."""
        found = carried(target)
        return target, [found] if found is not None else []

    def code(self, target: Any, options: Mapping[str, Any]) -> Code:
        return "none"  # ``agent.tools.call("sandbox_exec", ...)``: the harness's, by default

    def steers(self, target: Any) -> bool:
        return False  # a function has no step the harness sees between its calls

    def asks(self, target: Any, options: Mapping[str, Any]) -> bool:
        return False  # its code asks with ``agent.ask``; a model it calls, with ``ask_user``

    def prepare_input(
        self, target: Any, input: Any, context: str | None, history: Sequence[Said] = ()
    ) -> Any:
        if context and isinstance(input, list):
            return [{"role": "system", "content": context}, *input]
        return input

    async def invoke(self, target: Any, native_input: Any, run: Invocation) -> Any:
        return await target(native_input, run.runtime)

    async def stream(self, target: Any, native_input: Any, run: Invocation) -> AsyncIterator[Any]:
        yield Output(await target(native_input, run.runtime))

    def extract(self, target: Any, output: Any) -> Extracted:
        # no transcript of its own: the run's is the calls its journal ran, then its answer
        return Extracted(answer=output)

    def resume_input(
        self,
        target: Any,
        native_input: Any,
        pending: Pending,
        resolution: InterruptResolution,
    ) -> Any:
        return native_input

    def check_options(self, options: Mapping[str, Any]) -> None:
        no_options(options, "a function target", "it reads what it needs from its input")

    def workdir(self, target: Any, options: Mapping[str, Any]) -> Path | None:
        return None  # no folder of its own: a sandbox's outputs/ are its outputs

    async def native(self, target: Any) -> list[ToolSpec]:
        return []  # a function calls the run's tools, nothing of its own the harness can read
