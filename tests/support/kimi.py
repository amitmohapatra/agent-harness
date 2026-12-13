"""Kimi Code for the tests: the real ``kimi acp`` (``@moonshot-ai/kimi-code``, the version
``compat.BINARIES`` pins) driving a planned model behind a local OpenAI-compatible endpoint.

:class:`PlannedEndpoint` answers Kimi's chat completions (streamed, as Kimi asks for them) the
way ``tests.support.planned`` models do: it counts the tool results the conversation holds and
makes the plan's next call, or answers ``final`` with ``{last}`` the last result it read. A
call Kimi did not run (the run paused on it, or stopped the turn) is no result; what the
harness tells Kimi in a prompt of its own after a rejection is that call's result, and a
reviewer's edit is followed (the call made again with the edited arguments) — what a model
told so does. A harness tool is called as Kimi names it (``mcp__trellis__<tool>``); Kimi's
own tools (``Bash``, ``Agent``...) by their names. ``turns`` answers by the request instead,
for a test that scripts a sub-agent's requests too; ``stall`` holds each reply that long (a
function of the request: a sub-agent's alone), and ``arrived`` says when each request came.

:func:`kimi_target` is the target: Kimi in a home and a working directory of the test's own,
its model the endpoint. Without the ``kimi`` program the tests that need it are skipped — in CI
it is installed, and ``CI`` set makes its absence a failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import time
import weakref
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from pathlib import Path
from typing import Any, Final

import pytest
import uvicorn
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import convert_to_messages
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from tests.support.planned import CUT, CUT_REPLY, FINAL, Call, worded
from trellis.contracts import stable_id
from trellis.harness.adapters.acp import (
    COMPACTED,
    KIMI_BUILTINS,
    KIMI_OUTLIVES_THE_TURN,
    ACPAgent,
    UsageLog,
    _json_line,
    kimi,
)
from trellis.harness.bridges.acp_live import chosen
from trellis.harness.bridges.resumed import RESUMED, RESUMED_DENIED
from trellis.harness.tools.bridge import STALLED, TURN_STALLED
from trellis.harness.tools.convert import NOT_RUN as PAUSED_AT_ANOTHER
from trellis.harness.tools.convert.mcp import STOPPED

#: The ``kimi`` program, when it is installed.
KIMI_BIN: Final = shutil.which("kimi")
needs_kimi = pytest.mark.skipif(
    KIMI_BIN is None and not os.environ.get("CI"),
    reason="the kimi program is not installed (npm install -g @moonshot-ai/kimi-code@2.8.1)",
)
#: The tokens every reply reports, as Kimi's usage log keeps them.
REPLY_USAGE: Final = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
#: What Kimi writes before a tool's result, and around an MCP result's extras.
_WALL_TIME = re.compile(r"^Wall time: [0-9.]+ seconds\n")
_EXTRAS = re.compile(r"\n?<mcp-result-extras>.*</mcp-result-extras>\s*$", re.DOTALL)
#: What Kimi puts before a failed tool's result.
_FAILED = re.compile(r"^<system>ERROR: [^<]*</system>\n?")
#: A tool result of a call that did not run: the run paused on it, or on another call made
#: before it (``tools.convert.NOT_RUN``: told to make it again), or stopped the turn.
#: (Kimi's own words for a call it aborted when the turn was stopped before the call's result
#: reached it: its ``abortedToolOutput``; and its ``Bash``'s for a command whose turn was
#: stopped while it waited for approval — a pause sends its answer, then ``session/cancel``,
#: and Kimi may take the cancel first, on a loaded machine.)
NOT_RUN: Final = (
    "approval request was cancelled",
    "Waiting for a person's approval.",
    PAUSED_AT_ANOTHER,
    "The user manually interrupted",
    "Aborted before command started",
)
#: The harness's prompts after a rejection and an edit (``adapters.acp``) and a denied resume.
_REJECTED = re.compile(r"^Your call to \S+ was not run: ")
_DENIED = "the person denied it"
#: A paused call's result (:data:`NOT_RUN`), and the fixed words of the harness's when the
#: person denied it on resume (``bridges.resumed.RESUMED_DENIED``, after its first ``{tool}``:
#: its start is the approved resume's too, ``RESUMED_CALL``).
_PAUSED = "Waiting for a person's approval."
_DENIED_END = RESUMED_DENIED.split("{tool}")[1]
#: A prompt that tells it the user answered its question in words (``adapters.acp.ANSWERED``):
#: what they said is the question's result.
_ANSWERED = "The user answered your question"
#: Kimi's word to its model that its question's form was declined: a run that paused on it
#: (the turn ends there, a later prompt resumes it) has it asked again, as a model does.
DISMISSED = "User dismissed the question without answering."
#: The harness's prompts at a step limit (``budget.TURN_LIMIT``) and after a loop
#: (``bridge.TURN_STALLED``): a model told so answers.
_TOLD_TO_ANSWER = ("This turn has reached its limit", TURN_STALLED)
_EDITED = re.compile(
    r"Call (?P<tool>\S+) again now with exactly these arguments: (?P<args>\{.*\})$"
)
#: Kimi's word, from Kimi Code 2.8, that it did not run the call its model just made: its
#: arguments do not fit the tool's schema (its ``invalidToolArgumentsError``). It drops that
#: reply and asks again with this system message last, until a reply fits (or its attempts end).
_CORRECTED = "was not executed because its arguments were invalid"

Turn = str | Call | list[Call] | dict[str, Any]


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or () if isinstance(p, dict))


def result_text(content: Any) -> str:
    """A tool result as the model reads it, less Kimi's wall time and MCP extras."""
    return _FAILED.sub("", _EXTRAS.sub("", _WALL_TIME.sub("", text_of(content)))).strip()


def kimi_name(tool: str) -> str:
    """A tool as Kimi names it: its own by name, the harness's through the ``trellis`` server."""
    own = tool in KIMI_BUILTINS or tool in KIMI_OUTLIVES_THE_TURN or tool.startswith("mcp__")
    return tool if own else f"mcp__trellis__{tool}"


def offered_name(tool: str, offered: Collection[str]) -> str:
    """A planned call's tool named as the request offered it: by its own name where the agent
    has a tool of that name (an OpenAI Agents SDK agent's harness tools), else as Kimi names it
    (:func:`kimi_name`, its tools through the ``trellis`` server)."""
    bare = tool.removeprefix("mcp__trellis__")
    return bare if bare in offered else kimi_name(tool)


class PlannedEndpoint:
    """A chat completions endpoint following ``plan`` (or ``turns``: a function of the request's
    body to its turn), every request kept (``requests``, ``headers``)."""

    def __init__(
        self,
        plan: Sequence[Any] = (),
        *,
        final: str = FINAL,
        turns: Callable[[dict[str, Any]], Turn] | None = None,
        stall: float | Callable[[dict[str, Any]], float] = 0.0,
        streamed: bool = False,
    ) -> None:
        #: each step a call, or the calls made in one message
        self.plan: list[Any] = list(plan)
        #: a call's arguments streamed in pieces after its name, as a provider streams them
        #: (Anthropic's, OpenAI's), instead of whole in one chunk
        self.streamed = streamed
        self.final = final
        self.turns = turns
        self.stall = stall
        self.requests: list[dict[str, Any]] = []
        #: when each request came (``time.monotonic``), with its body
        self.arrived: list[tuple[float, dict[str, Any]]] = []
        self.headers: list[dict[str, str]] = []
        self.url = ""
        #: the :data:`CUT` steps already answered with a reply cut at the output limit
        self.cut = 0
        #: the plan's steps Kimi did not run, their arguments not fitting the tool's schema
        #: (:data:`_CORRECTED`): its history keeps no trace of them, so the model remembers
        self.corrected: set[int] = set()

    def said(self) -> str:
        """Everything the model was sent, as one text."""
        return "\n".join(
            text_of(m.get("content")) for body in self.requests for m in body["messages"]
        )

    def offered(self) -> list[list[str]]:
        return [[t["function"]["name"] for t in b.get("tools") or ()] for b in self.requests]

    def next(self, body: dict[str, Any]) -> Turn:
        if self.turns is not None:
            return self.turns(body)
        results: list[str] = []
        edited: Call | None = None
        users = 0
        remade = _remade(body["messages"])
        for message in body["messages"]:
            role, text = message.get("role"), text_of(message.get("content"))
            if role == "tool":
                found = result_text(message.get("content"))
                if not _not_run(found, remade):
                    results.append(found)
            elif role == "user":
                users += 1
                if users > 1 and results and DISMISSED in results[-1]:
                    results.pop()  # its question cut short by the run's pause: asked again
                said = unreminded(text)
                matched = _EDITED.search(said)
                if matched:
                    edited = (matched["tool"], json.loads(matched["args"]))
                elif users > 1 and (_REJECTED.match(said) or _DENIED in said or _ANSWERED in said):
                    results.append(said)
        if _told_to_answer(body):  # told its turn is stopped: it answers, calling nothing
            return self.final.replace("{last}", results[-1] if results else "")
        step, turn = self._step(results, edited)
        if step is not None and _corrected(body):  # that step, just made, was not run: told
            self.corrected.add(step)  # why, the model goes on to the next
            step, turn = self._step(results, edited)
        return turn

    def _step(self, results: list[str], edited: Call | None) -> tuple[int | None, Turn]:
        """The plan's next step after ``results`` (and the steps Kimi did not run,
        :attr:`corrected`), with its place in the plan: its call (``edited``: as a reviewer
        changed it), a reply cut at the output limit, or — every call made — the answer
        (``None``, no step)."""
        done = cuts = 0
        for index, step in enumerate(self.plan):  # a step is a call, or several in one message
            if step == CUT:  # cut at the output limit once: Kimi asks again itself
                cuts += 1
                if self.cut < cuts:
                    self.cut += 1
                    return None, CUT_REPLY
                continue
            if index in self.corrected:
                continue
            # a step of several calls part run (a later call of it held for a person): the
            # model makes again the calls of it that have no result, as a model would
            ran = len(results) - done
            if isinstance(step, list) and 0 < ran < len(step):
                return index, [(kimi_name(n), a) for n, a in step[ran:]]
            if len(results) <= done:
                if edited is not None:
                    return index, edited
                if isinstance(step, list):
                    return index, [(kimi_name(n), a) for n, a in step]
                name, args = worded(step)
                return index, (kimi_name(name), args)
            done += len(step) if isinstance(step, list) else 1
        return None, self.final.replace("{last}", results[-1] if results else "")

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(body)
        turn = self.next(body)
        if isinstance(turn, str):
            message: dict[str, Any] = {"role": "assistant", "content": turn}
        elif isinstance(turn, tuple | list):
            calls = turn if isinstance(turn, list) else [turn]
            n = len(self.requests)
            offered = {t["function"]["name"] for t in body.get("tools") or ()}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{n}_{i}",
                        "type": "function",
                        "function": {
                            "name": offered_name(name, offered),
                            "arguments": json.dumps(args),
                        },
                    }
                    for i, (name, args) in enumerate(calls)
                ],
            }
        else:
            message = dict(turn)
        finish = message.pop("finish_reason", None) or (
            "tool_calls" if message.get("tool_calls") else "stop"
        )
        return {
            "id": f"chatcmpl-{len(self.requests)}",
            "created": 0,
            "model": "scripted",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": REPLY_USAGE,
        }

    async def _chat(self, request: Request) -> Any:
        body = await request.json()
        self.arrived.append((time.monotonic(), body))
        self.headers.append(dict(request.headers))
        stall = self.stall(body) if callable(self.stall) else self.stall
        if stall:
            await asyncio.sleep(stall)
        reply = self.reply(body)
        if not body.get("stream"):
            return JSONResponse({**reply, "object": "chat.completion"})
        return StreamingResponse(
            _chunks(reply, streamed=self.streamed), media_type="text/event-stream"
        )

    async def attached(self) -> PlannedEndpoint:
        """This endpoint on the event loop's shared server (made the first time, stopped at the
        test's end: :func:`detached`): for a target built where nothing can close a server of
        its own."""
        loop = asyncio.get_running_loop()
        shared = _SHARED.get(loop)
        if shared is None:
            shared = _SHARED[loop] = _Shared()
            await shared.start()
        self.url = shared.add(self)
        return self

    @contextlib.asynccontextmanager
    async def serving(self) -> AsyncIterator[PlannedEndpoint]:
        app = Starlette(routes=[Route("/v1/chat/completions", self._chat, methods=["POST"])])
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign]
        task = asyncio.create_task(server.serve())
        while not server.started:  # noqa: ASYNC110 - uvicorn says so with a flag only
            await asyncio.sleep(0.01)
        self.url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/v1"
        try:
            yield self
        finally:
            server.should_exit = True
            await task


class _Shared:
    """One server per event loop, each endpoint under a path of its own."""

    def __init__(self) -> None:
        self.endpoints: dict[str, PlannedEndpoint] = {}
        self.origin = ""

    async def _chat(self, request: Request) -> Any:
        return await self.endpoints[request.path_params["name"]]._chat(request)

    async def start(self) -> None:
        app = Starlette(routes=[Route("/{name}/v1/chat/completions", self._chat, methods=["POST"])])
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign]
        self.server = server
        self.task = asyncio.create_task(server.serve())
        while not server.started:  # noqa: ASYNC110 - uvicorn says so with a flag only
            await asyncio.sleep(0.01)
        self.origin = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

    async def stop(self) -> None:
        self.server.should_exit = True
        await self.task

    def add(self, endpoint: PlannedEndpoint) -> str:
        name = f"e{len(self.endpoints)}"
        self.endpoints[name] = endpoint
        return f"{self.origin}/{name}/v1"


#: The shared servers, by event loop (each test has its own loop).
_SHARED: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _Shared] = weakref.WeakKeyDictionary()


async def detached() -> None:
    """This loop's shared server stopped, if a test started one: at the test's end, before its
    loop closes (a server left serving there is cancelled mid-lifespan)."""
    shared = _SHARED.pop(asyncio.get_running_loop(), None)
    if shared is not None:
        await shared.stop()


def attached_endpoints() -> list[PlannedEndpoint]:
    """The endpoints on this loop's shared server: what every Kimi of the test was sent."""
    shared = _SHARED.get(asyncio.get_running_loop())
    return list(shared.endpoints.values()) if shared is not None else []


def unreminded(text: str) -> str:
    """A user message less the reminders Kimi puts before it."""
    return re.sub(r"<system-reminder>.*?</system-reminder>\s*", "", text, flags=re.DOTALL).strip()


async def _chunks(reply: dict[str, Any], *, streamed: bool = False) -> AsyncIterator[str]:
    """``reply`` as stream chunks; ``streamed``: each call's arguments in pieces after a chunk
    with its name and empty arguments, as a provider streams them."""
    [choice] = reply["choices"]
    message = choice["message"]
    delta: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    pieces: list[dict[str, Any]] = []
    calls = message.get("tool_calls") or []
    if calls and not streamed:
        delta["tool_calls"] = [{"index": n, **c} for n, c in enumerate(calls)]
    elif calls:
        delta["tool_calls"] = [
            {"index": n, **c, "function": {**c["function"], "arguments": ""}}
            for n, c in enumerate(calls)
        ]
        for n, c in enumerate(calls):
            text = c["function"]["arguments"]
            half = len(text) // 2
            pieces += [
                {"tool_calls": [{"index": n, "function": {"arguments": part}}]}
                for part in (text[:half], text[half:])
            ]
    base = {key: reply[key] for key in ("id", "created", "model")}
    chunk = "chat.completion.chunk"
    for part in (
        {**base, "object": chunk, "choices": [{"index": 0, "delta": delta}]},
        *({**base, "object": chunk, "choices": [{"index": 0, "delta": d}]} for d in pieces),
        {
            **base,
            "object": chunk,
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
        },
        {**base, "object": chunk, "choices": [], "usage": reply["usage"]},
    ):
        yield f"data: {json.dumps(part)}\n\n"
    yield "data: [DONE]\n\n"


def kimi_env(endpoint: PlannedEndpoint, home: Path) -> dict[str, str]:
    """Kimi in ``home`` (its sessions, its usage log), its model the endpoint."""
    return {
        "KIMI_CODE_HOME": str(home),
        "KIMI_MODEL_PROVIDER_TYPE": "openai",
        "KIMI_MODEL_BASE_URL": endpoint.url,
        "KIMI_MODEL_API_KEY": "scripted",
        "KIMI_MODEL_NAME": "scripted",
        "KIMI_DISABLE_TELEMETRY": "1",
        "KIMI_CODE_NO_AUTO_UPDATE": "1",
    }


def answered_by(chat: BaseChatModel) -> Callable[[dict[str, Any]], Turn]:
    """``PlannedEndpoint(turns=)`` answered by a LangChain chat model (the complex suite's
    scripted one, ``tests.support.chat_model``): each request's messages as LangChain's, bound
    with the names of the tools it offers — none once the harness told it to answer (its step
    limit, a loop, a call it stopped repeating: what a model told so does); its reply's calls
    are named as Kimi names them.
    A call Kimi did not run (the run paused on it, or stopped the turn) is left out of what the
    model is given, as :class:`PlannedEndpoint` counts no result for it: told to make it again,
    the model makes it again."""

    def turn(body: dict[str, Any]) -> Turn:
        last = body["messages"][-1] if body["messages"] else {}
        stalled = last.get("role") == "tool" and _STALLED.search(result_text(last.get("content")))
        offered = [] if _told_to_answer(body) or stalled else body.get("tools") or ()
        tools = [t["function"]["name"] for t in offered]
        reply = chat.invoke(convert_to_messages(_ran(body["messages"])), tools=tools)
        if reply.tool_calls:
            cwd = _cwd_of(body)
            schemas = {t["function"]["name"]: t["function"].get("parameters") for t in offered}
            return [
                (c["name"], _offered_args(kimi_args(c["name"], c["args"], cwd),
                                          schemas.get(offered_name(c["name"], schemas))))
                for c in reply.tool_calls
            ]  # fmt: skip
        return text_of(reply.content)

    return turn


def _offered_args(args: dict[str, Any], schema: Any) -> dict[str, Any]:
    """``args`` without those a closed ``schema`` (``additionalProperties: false``) has no
    property for: Kimi Code checks a call against its tool's schema itself and ends the turn
    on one it forbids, so a gold argument the offered tool lacks (``query_result``'s
    ``save_as``, offered only where no code runs: ``tools.query.saving``) is left out, as a
    model given that schema would. A wrong type is left as it is (advres-01's malformed call)."""
    if not isinstance(schema, dict) or schema.get("additionalProperties") is not False:
        return args
    known = schema.get("properties") or {}
    return {k: v for k, v in args.items() if k in known}


#: The arguments of Kimi Code 2.8.1's own tools where a case's gold call names them as Claude
#: Code does: ``Write`` takes ``path``, not ``file_path``; ``ExitPlanMode`` takes no ``plan``.
#: (A relative ``Write`` path is resolved too: :func:`kimi_args`.)
_KIMI_ARGS: Final[dict[str, Callable[[dict[str, Any]], dict[str, Any]]]] = {
    "Write": lambda a: {("path" if k == "file_path" else k): v for k, v in a.items()},
    "ExitPlanMode": lambda a: {k: v for k, v in a.items() if k != "plan"},
}


def kimi_args(name: str, args: dict[str, Any], cwd: str | None = None) -> dict[str, Any]:
    """``args`` of a call to ``name`` as Kimi Code's own tool takes them (:data:`_KIMI_ARGS`):
    its ``Write`` refuses a relative path outside its folder ("not an absolute path"), so a
    relative one is resolved against ``cwd``, the folder Kimi says it works in."""
    named = _KIMI_ARGS.get(name)
    out = named(args) if named is not None else args
    path = out.get("path")
    if name == "Write" and cwd and isinstance(path, str) and not os.path.isabs(path):
        out = {**out, "path": os.path.normpath(os.path.join(cwd, path))}
    return out


#: Where Kimi Code's system prompt names the folder it works in.
_CWD: Final = re.compile(r"The current working directory is `([^`]+)`")


def _cwd_of(body: dict[str, Any]) -> str | None:
    """The working directory Kimi's own system prompt names, if any."""
    for m in body["messages"]:
        if m.get("role") == "system" and (found := _CWD.search(text_of(m.get("content")))):
            return found.group(1)
    return None


#: The harness's words to a model whose call it stopped repeating (``bridge.STALLED``).
_STALLED: Final = re.compile(
    re.escape(STALLED).replace(r"\{tool\}", r"\S+").replace(r"\{times\}", r"\d+")
)


def _remade(messages: list[dict[str, Any]]) -> bool:
    """Whether the harness's resumed prompt (``bridges.resumed.RESUMED``) is among
    ``messages``: told to make again a call whose result says the run ended before it
    finished (``tools.convert.mcp.STOPPED``), the model makes it again."""
    return any(m.get("role") == "user" and RESUMED in text_of(m.get("content")) for m in messages)


def _not_run(result: str, remade: bool) -> bool:
    """Whether a call whose result is ``result`` did not run, to the model: its result says so
    (:data:`NOT_RUN`), or the run's end cut it short and the model is told to make it again
    (``remade``: :func:`_remade`)."""
    return any(mark in result for mark in NOT_RUN) or (remade and STOPPED in result)


def _ran(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` less the calls Kimi did not run (their result says so, :data:`NOT_RUN`, or
    there is none) and those results — but a call paused for a person (:data:`_PAUSED`) that a
    later user message says the person denied (:data:`_DENIED_END`) is kept with its result:
    the script goes on past it rather than making it again."""
    results = {
        m.get("tool_call_id"): result_text(m.get("content"))
        for m in messages
        if m.get("role") == "tool"
    }
    remade = _remade(messages)
    denied = _denied_after(messages)
    unrun = {
        i
        for i, said in results.items()
        if _not_run(said, remade) and not (_PAUSED in said and i in denied)
    }
    kept = []
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id") in unrun:
            continue
        calls = m.get("tool_calls") or []
        if calls and all(c.get("id") not in results or c.get("id") in unrun for c in calls):
            continue
        kept.append(m)
    return kept


def _denied_after(messages: list[dict[str, Any]]) -> set[Any]:
    """The calls whose result came before a user message that holds the words of the
    harness's denied resume (``bridges.resumed.RESUMED_DENIED``)."""
    out: set[Any] = set()
    seen: list[Any] = []
    for m in messages:
        if m.get("role") == "tool":
            seen.append(m.get("tool_call_id"))
        elif m.get("role") == "user" and _DENIED_END in text_of(m.get("content")):
            out.update(seen)
    return out


def _corrected(body: dict[str, Any]) -> bool:
    """Whether Kimi asks again after a reply whose call it did not run (:data:`_CORRECTED`):
    its last message, a system message, says so."""
    last = body["messages"][-1]
    return last.get("role") == "system" and _CORRECTED in text_of(last.get("content"))


def _told_to_answer(body: dict[str, Any]) -> bool:
    """Whether a later user message tells the model to answer now (its step limit, a loop)."""
    users = [m for m in body["messages"] if m.get("role") == "user"]
    return any(unreminded(text_of(m.get("content"))).startswith(_TOLD_TO_ANSWER) for m in users[1:])


def kimi_home_of(user: str, tenant: str = "default") -> Path:
    """Kimi's home of ``tenant``'s ``user`` under the harness (``adapters.acp.kimi_home``): its
    sessions and its logs; the test's own XDG data folder holds it (``tests/conftest.py``)."""
    return (
        Path(os.environ["XDG_DATA_HOME"])
        / "trellis"
        / "kimi"
        / stable_id(tenant, user, prefix="u_")
    )


class Client:
    """A team's plainest ACP client: every permission allowed once, updates dropped."""

    async def request_permission(
        self, options: list[Any], session_id: str, tool_call: Any, **kwargs: Any
    ) -> Any:
        return chosen(options, "allow_once")

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        return None


def _session_folder(home: Path) -> Path:
    """The one session Kimi keeps in its ``home``: its folder (``sessions/<workspace>/<id>``)."""
    [folder] = [path for path in home.glob("sessions/*/*") if (path / "agents").is_dir()]
    return folder


def _compactions(log: UsageLog) -> list[dict[str, Any]]:
    """Kimi's compaction records (:data:`COMPACTED`) in the main agent's log, in order (a line
    still being written is not one yet)."""
    lines = [line for path in log._files("main") for line in path.read_bytes().splitlines()]
    return [entry for line in lines if (entry := _json_line(line)).get("type") == COMPACTED]


async def compaction_after(log: UsageLog, before: int, seconds: float) -> dict[str, Any] | None:
    """The first compaction record past the ``before`` the main agent's log held, read until
    it is there or ``seconds`` pass; ``None`` when none is by then."""
    deadline = time.monotonic() + seconds
    while True:
        found = _compactions(log)[before:]
        if found or time.monotonic() >= deadline:
            return found[0] if found else None
        await asyncio.sleep(0.05)


def no_compaction(folder: Path) -> str:
    """Why :func:`compacted` fails when Kimi's log has no new compaction record."""
    return f"Kimi's log in {folder} holds no compaction record ({COMPACTED}) after /compact"


async def compacted(target: ACPAgent, home: Path) -> dict[str, Any]:
    """Kimi's own ``/compact`` of the one session in its ``home``, sent as a client of the
    team's own sends it (the harness never does: a user's ``/`` is words there) — Kimi
    summarizes the session's history as it does when it nears its window. Returns the
    compaction record Kimi logged for it (:data:`COMPACTED`), waited for while Kimi runs and
    after it stops (it may write it as it does): the next turn reads that log."""
    import acp
    from acp import PROTOCOL_VERSION, text_block

    assert KIMI_BIN is not None and target.cwd is not None
    folder, work = _session_folder(home), target.cwd
    log = UsageLog(home, folder.name)
    before = len(_compactions(log))
    environ = {**os.environ, **target.env, "KIMI_CODE_HOME": str(home)}
    client: Any = Client()  # the SDK's protocol, by its methods
    async with acp.spawn_agent_process(client, KIMI_BIN, "acp", env=environ, cwd=work) as (
        conn,
        _,
    ):
        await conn.initialize(protocol_version=PROTOCOL_VERSION)
        await conn.resume_session(session_id=folder.name, cwd=work, mcp_servers=[])
        await conn.prompt(session_id=folder.name, prompt=[text_block("/compact")])
        entry = await compaction_after(log, before, 10)
    entry = entry or await compaction_after(log, before, 10)
    if entry is None:
        pytest.fail(no_compaction(folder))
    return entry


def kimi_target(endpoint: PlannedEndpoint, tmp: Path, **fields: Any) -> ACPAgent:
    """Kimi Code working in ``tmp/work``, its home ``tmp/home``, its model ``endpoint``."""
    home, work = tmp / "kimi-home", tmp / "kimi-work"
    home.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    env = {**kimi_env(endpoint, home), **fields.pop("env", {})}
    return kimi(env=env, cwd=str(work), **fields)
