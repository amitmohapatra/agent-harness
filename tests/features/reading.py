"""The model that reads a person's message for the memory service, scripted (no model is paid
for): an OpenAI-compatible endpoint registered as the tenant's model, the way an operator
registers a real one, allowed only ``contextual_extraction``.

With no model, memory is recall-only (memory ADR 0056): a message is kept as said and nothing
is read from it. A test of what memory learns from a chat registers this reader first
(:func:`registered`), and the service asks it about each of the person's messages
(``modules/memory/gapfill.py``: the MESSAGE, the turns before it, the KNOWN memories).

It answers from the request alone, by a fixed script. A sentence the speaker says of
themselves (its first word ``I``, ``my``, ``we`` or ``our``; not a question) is a statement
and one reading in the message's own words: a preference when it names a liking, a profile
when it names who the speaker is (``my name``, ``my email``, ``my role``, ``I am a``,
``I work as``...), else a fact. A sentence KNOWN already holds adds nothing; one giving a
new value for what a KNOWN memory says of the same thing (its words before ``is``) updates
that memory. A message with no such sentence is a request."""

from __future__ import annotations

import contextlib
import json
import re
import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, Final

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from trellis.memory import MemoryClient

#: how the memory service's reading request begins (``gapfill.SYSTEM``)
SYSTEM: Final = "You keep a person's long-term memory."
#: the words a correction opens with, left out of the fact
_OPENING: Final = re.compile(r"^(?:no|actually|correction|update)\s*[,:]\s*", re.IGNORECASE)
_SPEAKER: Final = frozenset({"i", "i'm", "my", "we", "our"})
_SENTENCE: Final = re.compile(r"(?<=[.!?])\s+")


def _fact(sentence: str) -> str:
    said = _OPENING.sub("", sentence.strip())
    return said[:1].upper() + said[1:]


def _own(sentence: str) -> bool:
    """A sentence the speaker says of themselves, not a question."""
    words = _fact(sentence).split()
    return bool(words) and words[0].lower() in _SPEAKER and not sentence.rstrip().endswith("?")


#: the script's types (``gapfill.TYPES``): a liking is a preference, who the speaker is
#: (name, contact, role, what they work as) their profile
_LIKING: Final = re.compile(r"\b(?:like|love|prefer|favou?rite|hate)", re.IGNORECASE)
_PROFILE: Final = re.compile(
    r"\b(?:my name|my email|my phone|my role|my title|i am an?|i'm an?|i work as)\b",
    re.IGNORECASE,
)


def _type(fact: str) -> str:
    if _LIKING.search(fact):
        return "preference"
    return "profile" if _PROFILE.search(fact) else "fact"


def _about(fact: str) -> str:
    """What a fact is a value of: its words before ``is`` (``my favourite warehouse``)."""
    head, sep, _ = fact.lower().partition(" is ")
    return head.strip() if sep else ""


def _same(a: str, b: str) -> bool:
    return " ".join(a.lower().rstrip(".").split()) == " ".join(b.lower().rstrip(".").split())


def read(payload: dict[str, Any]) -> dict[str, Any]:
    """The reading of one MESSAGE: its kind and the operations it needs (the service's
    ``SCHEMA``), against the KNOWN memories it was given."""
    known = payload.get("known") or []
    said = [s for s in _SENTENCE.split(str(payload.get("message") or "")) if _own(s)]
    if not said:
        return {"kind": "request", "ops": []}
    ops = []
    for quote in said:
        fact = _fact(quote)
        if any(_same(k["text"], fact) for k in known):
            continue  # already held
        about = _about(fact)
        target = next((k["n"] for k in known if about and _about(k["text"]) == about), 0)
        ops.append(
            {
                "op": "update" if target else "add",
                "fact": fact,
                "quote": quote.strip(),
                "type": _type(fact),
                "subject": "",
                "date": "",
                "until": "",
                "confidence": 0.9,
                "target": target,
            }
        )
    return {"kind": "statement", "ops": ops}


class ScriptedReading:
    """An OpenAI-compatible endpoint answering the memory service's reading of a message."""

    def __init__(self) -> None:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        self.requests: list[dict[str, Any]] = []

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        if not str(body["messages"][0]["content"]).startswith(SYSTEM):
            return {}
        return read(json.loads(body["messages"][-1]["content"]))

    def app(self) -> Starlette:
        async def models(request: Request) -> JSONResponse:
            return JSONResponse({"object": "list", "data": [{"id": "scripted", "object": "model"}]})

        async def chat(request: Request) -> JSONResponse:
            body = await request.json()
            self.requests.append(body)
            message = {"role": "assistant", "content": json.dumps(self.answer(body))}
            return JSONResponse(
                {
                    "id": f"chatcmpl-{len(self.requests)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "scripted",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
            )

        return Starlette(
            routes=[
                Route("/v1/models", models),
                Route("/v1/chat/completions", chat, methods=["POST"]),
            ]
        )

    @contextlib.contextmanager
    def serving(self) -> Iterator[ScriptedReading]:
        server = uvicorn.Server(
            uvicorn.Config(self.app(), host="127.0.0.1", port=self.port, log_level="error")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.05)
        try:
            yield self
        finally:
            server.should_exit = True
            thread.join(timeout=10)


@contextlib.asynccontextmanager
async def registered(
    memory_url: str, admin_key: str, tenant: str
) -> AsyncIterator[ScriptedReading]:
    """The reader, serving and registered as ``tenant``'s model for ``contextual_extraction``
    alone (no other use of the service's is sent to it, no read assisted). After, its
    endpoint is revoked and the tenant's policy is what it was: recall-only again."""
    with ScriptedReading().serving() as model:
        async with MemoryClient(memory_url, api_key=admin_key, timeout=60) as admin:
            t = admin.administer(tenant)
            before = await t.model_policy()
            await t.set_model_policy(["contextual_extraction"], read_assist=False)
            await t.set_model_key(
                {
                    "base_url": f"http://127.0.0.1:{model.port}/v1",
                    "gateway": "openai-compatible",
                    "auth": "bearer",
                    "model": "scripted",
                    "api_key": "scripted",
                }
            )
            try:
                yield model
            finally:
                await t.revoke_model_key()
                await t.set_model_policy(
                    before.uses, read_assist=before.read_assist, models=before.models
                )
