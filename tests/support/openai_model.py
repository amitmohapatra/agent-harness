"""A scripted OpenAI Agents SDK ``Model``: the real ``Runner`` drives it, turn by turn."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from agents import Model, ModelResponse, Usage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
)

#: a call's arguments: an object, or the text the model wrote (which may not be JSON)
Args = dict[str, Any] | str


class Items:
    """A turn given as the response's output items themselves (a provider's hosted tool calls
    beside its message)."""

    def __init__(self, *items: Any) -> None:
        self.items = items


Turn = str | tuple[str, Args] | list[tuple[str, Args]] | Items


class ScriptedModel(Model):
    """Each call answers with the next turn: text, ``(tool, args)`` for a tool call (``args``
    as text: the arguments exactly as written), or a list of them for several calls in one
    response. ``usage`` is every reply's (none counted by default); ``ids`` prefixes its call
    ids (two models in one run each their own)."""

    def __init__(
        self, turns: list[Turn], usage: Usage | None = None, ids: str = "", stall: float = 0.0
    ) -> None:
        self.turns = list(turns)
        #: how long every call takes before it answers (a stalled provider)
        self.stall = stall
        self.usage = usage or Usage()
        self.ids = ids
        self.inputs: list[Any] = []
        self.system: list[str | None] = []
        #: the tool names each call was offered
        self.tools: list[list[str]] = []
        #: and each one's description, by name
        self.described: list[dict[str, str]] = []
        #: whether the latest call was offered nothing to call (no tool, no handoff)
        self.bare = False

    def outputs(self) -> list[Any]:
        """The tool outputs in the input of its latest call: what the model read of the calls
        its replies made, in order."""
        return [
            item["output"]
            for item in self.inputs[-1]
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        ]

    def _next(self, input: Any, system: str | None) -> list[Any]:
        self.inputs.append(input)
        self.system.append(system)
        turn = self.turns.pop(0)
        if isinstance(turn, Items):  # the response's output items as they are (hosted calls)
            return list(turn.items)
        if isinstance(turn, str):
            return [
                ResponseOutputMessage(
                    id=f"msg_{len(self.inputs)}",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[ResponseOutputText(type="output_text", text=turn, annotations=[])],
                )
            ]
        calls = turn if isinstance(turn, list) else [turn]
        return [
            ResponseFunctionToolCall(
                id=f"fc_{self.ids}{len(self.inputs)}" + (f"_{n}" if n else ""),
                call_id=f"call_{self.ids}{len(self.inputs)}" + (f"_{n}" if n else ""),
                type="function_call",
                name=name,
                arguments=args if isinstance(args, str) else json.dumps(args),
                status="completed",
            )
            for n, (name, args) in enumerate(calls)
        ]

    def _offered(
        self, tools: Any, _schema: Any = None, handoffs: Any = (), *_: Any, **k: Any
    ) -> None:
        """What the call was offered (the SDK's arguments after the settings: tools, output
        schema, handoffs)."""
        self.tools.append([t.name for t in tools])
        self.described.append({t.name: getattr(t, "description", "") for t in tools})
        self.bare = not tools and not k.get("handoffs", handoffs)

    async def get_response(
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any = None,
        tools: Any = (),
        *args: Any,
        **kwargs: Any,
    ) -> ModelResponse:
        self._offered(tools, *args, **kwargs)
        if self.stall:
            await asyncio.sleep(self.stall)
        return ModelResponse(
            output=self._next(input, system_instructions), usage=self.usage, response_id=None
        )

    async def stream_response(  # type: ignore[override]
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any = None,
        tools: Any = (),
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        self._offered(tools, *args, **kwargs)
        if self.stall:
            await asyncio.sleep(self.stall)
        output = self._next(input, system_instructions)
        for item in output:
            if isinstance(item, ResponseOutputMessage):
                for index, word in enumerate(item.content[0].text.split(" ")):  # type: ignore[union-attr]
                    yield ResponseTextDeltaEvent(
                        type="response.output_text.delta",
                        item_id=item.id,
                        output_index=0,
                        content_index=0,
                        delta=word if index == 0 else f" {word}",
                        logprobs=[],
                        sequence_number=index,
                    )
        yield ResponseCompletedEvent(
            type="response.completed",
            sequence_number=99,
            response=Response(
                id="resp_1",
                created_at=0,
                model="scripted",
                object="response",
                output=output,
                tool_choice="auto",
                tools=[],
                parallel_tool_calls=False,
            ),
        )
