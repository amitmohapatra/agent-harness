"""A scripted LangChain chat model: ``create_agent`` and Deep Agents drive it like a real one."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any, Final

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
)
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from trellis.harness.history import MARKED_OFF

Turn = str | tuple[str, dict[str, Any]] | list[tuple[str, dict[str, Any]]]


#: The bound keyword holding the tools a call was offered, as given (``ScriptedChatModel.spends``).
OFFERED: Final = "offered_tools"


class ScriptedChatModel(BaseChatModel):
    """Each call answers with the next turn: text, ``(tool, args)`` for a tool call, a list
    of them for several calls in one message, or a message as it is."""

    #: each a :data:`Turn`, or an ``AIMessage`` given as it is (``Any``: so pydantic leaves both)
    turns: list[Any]
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    #: what each call was bound with: the tools' names, ``tool_choice`` and the settings
    requests: list[dict[str, Any]] = Field(default_factory=list)
    #: each binding's tools' descriptions, by name
    described: list[dict[str, str]] = Field(default_factory=list)
    #: the input and output tokens every reply reports (none by default); an input of ``None``:
    #: the size of the request it was sent, counted as ``middleware.FitWindow`` counts one (its
    #: messages and its tools), so the window fitting learns no false ratio from it
    spends: tuple[int | None, int] | None = None
    #: how long every call takes before it answers (a stalled provider: longer than its bound)
    stall: float = 0.0
    #: an answer sent back for its figures (``middleware.FIGURES``) is given again as it was,
    #: taking no turn of the script: a script replaying reference answers computes nothing
    repeats: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @staticmethod
    def _again(messages: list[BaseMessage]) -> str | None:
        """The answer the model just gave, when it was sent back for its figures."""
        from trellis.harness.middleware import FIGURES

        if len(messages) < 2 or not isinstance(messages[-1], HumanMessage):
            return None
        told = _said(messages[-1].content).startswith(FIGURES.partition("{")[0])
        return _said(messages[-2].content) if told and isinstance(messages[-2], AIMessage) else None

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, Any]:  # type: ignore[override]
        functions = [convert_to_openai_tool(t)["function"] for t in tools]
        self.described.append({f["name"]: f.get("description", "") for f in functions})
        return self.bind(tools=[f["name"] for f in functions], **{OFFERED: list(tools)}, **kwargs)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.stall:
            await asyncio.sleep(self.stall)
        return self._generate(messages, stop, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        offered = kwargs.pop(OFFERED, None)  # counted, not recorded: requests stay as bound
        self.seen.append(list(messages))
        self.requests.append(kwargs)
        turn = self._again(messages) if self.repeats else None
        if turn is None and not self.turns:
            # an IndexError, as an emptied list raised, saying so (``models.Script.next``)
            planned = len(self.seen) - 1
            raise IndexError(f"the script planned {planned} model calls; another was asked")
        if turn is None:
            turn = self.turns.pop(0)
        if isinstance(turn, AIMessage):
            message = turn.model_copy()
        elif isinstance(turn, str):
            message = AIMessage(content=turn)
        else:
            calls = turn if isinstance(turn, list) else [turn]
            message = AIMessage(
                content="",
                tool_calls=[
                    {"name": name, "args": args, "id": f"call_{len(self.seen)}_{n}"}
                    for n, (name, args) in enumerate(calls)
                ],
            )
        if self.spends is not None:
            given, said = self.spends
            if given is None:
                given = count_tokens_approximately(messages, tools=offered or None)
            message.usage_metadata = {
                "input_tokens": given,
                "output_tokens": said,
                "total_tokens": given + said,
            }
        return ChatResult(generations=[ChatGeneration(message=message)])


#: A string argument holding this is given the path of the last saved large result the model
#: was told of (the tool message names it), so a scripted call can read it back: the kept
#: result's own name, or its file in a CLI's own folder (``tools.query.told_path``:
#: ``<cwd>/.results/<id>``, what Kimi's and Claude's runs are told).
SAVED: Final = "{saved}"
_SAVED_PATH: Final = re.compile(r"(?:/large_tool_results/|/[^\s'\"`]*?/\.results/)[^\s'\"`),;]+")
#: ... and one holding this the first run named whole by the last message that names one (a
#: ``list_runs`` reply: its ``runs``, in the order asked; a query of its saved rows, where a
#: window cut it short), so a scripted call reads it at its address (``/runs/{run}/question``).
RUN: Final = "{run}"
_LISTED_RUN: Final = re.compile(r"\brun_[0-9a-f]{32}\b")


def own_words(content: Any) -> str:
    """A user message's own words: without the run's context sent with it, which quotes the
    conversation's earlier questions (``chats``)."""
    return MARKED_OFF.sub("", _said(content)).strip()


def _said(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return str(content)


class KeyedChatModel(ScriptedChatModel):
    """Answers by the conversation it is given, not by the order of its calls: ``script`` holds
    each user message (a run's question, a steered message, a helper's task) with its rounds,
    the answer last. A call is answered with the round of the latest user message the script
    holds (its k-th time said: the script's k-th entry of it), counted by the assistant
    messages since — so runs that interleave, are steered or are cut short each still get
    their own rounds; a call offered no tool gets the answer. A call no scripted message is
    in is answered from ``turns``, in order. A string argument holding :data:`SAVED` gets the
    last saved result's path, one holding :data:`RUN` the run the last message naming one
    names first."""

    script: list[tuple[str, list[Turn]]] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        humans = [n for n, m in enumerate(messages) if isinstance(m, HumanMessage)]
        asked = _asked_this_turn(messages)
        for n in reversed(humans):
            if _notified(messages[n]) and asked is not None and asked < n:
                continue  # a task's news pulled into a turn a person asked: the turn is theirs
            text = own_words(messages[n].content)
            entries = [r for key, r in self.script if key == text or (key.strip() and key in text)]
            if not entries:
                continue
            said = sum(own_words(messages[k].content) == text for k in humans if k <= n)
            rounds = entries[min(max(said, 1), len(entries)) - 1]
            done = sum(isinstance(m, AIMessage) for m in messages[n + 1 :])
            chosen = rounds[min(done, len(rounds) - 1)]
            if not isinstance(chosen, str) and _no_tools(kwargs):
                chosen = rounds[-1]  # offered no tool: it answers
            self.turns.insert(0, _with_path(chosen, messages))
            break
        if not self.turns:
            self.turns.append("I have nothing more to add.")
        return super()._generate(messages, stop, run_manager, **kwargs)


def _notified(message: BaseMessage) -> bool:
    """Whether a user-role message is a background task's news (langchain-core's
    notification metadata), not a person's words."""
    return "lc_source" in (message.additional_kwargs or {})


def _asked_this_turn(messages: list[BaseMessage]) -> int | None:
    """The person's message the current turn began with: the last user message that is no
    task's news, after the last answer (an assistant message with no tool call)."""
    ended = max(
        (n for n, m in enumerate(messages) if isinstance(m, AIMessage) and not m.tool_calls),
        default=-1,
    )
    found = [
        n for n, m in enumerate(messages)
        if n > ended and isinstance(m, HumanMessage) and not _notified(m)
    ]  # fmt: skip
    return found[-1] if found else None


def _no_tools(kwargs: dict[str, Any]) -> bool:
    """Whether the call was offered no tool (none bound, or ``tool_choice="none"``)."""
    return not kwargs.get("tools") or kwargs.get("tool_choice") == "none"


def _with_path(turn: Turn, messages: list[BaseMessage]) -> Turn:
    if isinstance(turn, str):
        return turn
    # a tool's message names it, or the run's note of earlier turns' calls (a user or system
    # message, where a turn's history is that note), as a model reads either
    found = [
        p.rstrip(".:")
        for m in messages
        if not isinstance(m, AIMessage)
        for p in _SAVED_PATH.findall(_said(m.content))
    ]
    path = found[-1] if found else SAVED
    listed = [
        named[0]
        for m in messages
        if not isinstance(m, AIMessage)
        for named in [_LISTED_RUN.findall(_said(m.content))]
        if named
    ]
    run = listed[-1] if listed else RUN

    def filled(call: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        name, args = call
        return name, {
            k: v.replace(SAVED, path).replace(RUN, run) if isinstance(v, str) else v
            for k, v in args.items()
        }

    return [filled(c) for c in turn] if isinstance(turn, list) else filled(turn)


class StreamingChatModel(ScriptedChatModel):
    """Streams each scripted reply as a provider does, in pieces of ``piece`` characters: as
    plain string chunks (``blocks=False``), or as Anthropic's content blocks (``blocks=True``:
    ChatAnthropic streams a list of blocks whenever tools, documents or thinking are in the
    request, and OpenAI's Responses API does too) — led, with ``thinking``, by a thinking block
    the model reasons in before it answers."""

    blocks: bool = True
    thinking: str = ""
    piece: int = 6

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        message = self._generate(messages, stop, **kwargs).generations[0].message
        assert isinstance(message, AIMessage)
        meta = {"model_provider": "anthropic"} if self.blocks else {}
        for n, c in enumerate(message.tool_calls):  # each call as Anthropic streams a tool_use
            args = json.dumps(c["args"])
            started: dict[str, Any] = {"type": "tool_use", "id": c["id"], "name": c["name"]}
            for block, chunk in (
                ({**started, "input": {}}, tool_call_chunk(name=c["name"], args="", id=c["id"])),
                ({"type": "input_json_delta", "partial_json": args}, tool_call_chunk(args=args)),
            ):
                chunk["index"] = n
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=[{**block, "index": n}] if self.blocks else "",
                        response_metadata=meta,
                        tool_call_chunks=[chunk],
                    )
                )
        if message.tool_calls:
            return
        text = message.content if isinstance(message.content, str) else message.text
        said: list[tuple[str, str]] = [("thinking", self.thinking)] if self.thinking else []
        said.append(("text", text))
        for index, (kind, whole) in enumerate(said):
            for start in range(0, len(whole), self.piece):
                part = whole[start : start + self.piece]
                content: Any = [{"type": kind, kind: part, "index": index}] if self.blocks else part
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content=content, response_metadata=meta)
                )
