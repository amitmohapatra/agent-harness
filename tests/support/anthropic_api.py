"""Anthropic's Messages API in this process, for a ``ChatAnthropic`` (LangChain's own client,
its own reading of each reply): every request's body kept, each answered by the test — a
streamed request as the API streams one (its whole usage in ``message_start``; in
``message_delta`` the counts the SDK's ``MessageDeltaUsage`` holds, which LangChain reads). A
``ChatAnthropic``'s client is the SDK's httpx fork, which ``respx`` does not reach: it is given
a mock transport of that library."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

#: What answers a request: the bodies sent so far (the request's own last) to the reply.
Answer = Callable[[list[dict[str, Any]]], dict[str, Any]]


def reply(text: str, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    """A Messages API reply that says ``text``, with ``usage`` (Anthropic's own keys) or 10
    input tokens and 3 output."""
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-x",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 10, "output_tokens": 3},
    }


def messages_api(monkeypatch: pytest.MonkeyPatch, answer: Answer) -> list[dict[str, Any]]:
    """Every async ``ChatAnthropic`` of the test calls this in-process API, its key
    ``test-key``: the bodies it was sent, in order."""
    from langchain_anthropic import _client_utils, chat_models

    sent: list[dict[str, Any]] = []

    def response(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "test-key"
        sent.append(json.loads(request.content))
        answered = answer(sent)
        if not sent[-1].get("stream"):
            return httpx2.Response(200, json=answered)
        events = "".join(
            f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in streamed(answered)
        )
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=events)

    def client(**kwargs: Any) -> Any:
        kwargs.pop("anthropic_proxy", None)
        return _client_utils._AsyncHttpxClientWrapper(
            transport=httpx2.MockTransport(response), **kwargs
        )

    monkeypatch.setattr(chat_models, "_get_default_async_httpx_client", client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return sent


def streamed(answer: dict[str, Any]) -> list[dict[str, Any]]:
    """A text reply as the Messages API streams it: the message with its usage, its text,
    then its stop reason and its counts so far (no cache writes by lifetime: the SDK's
    ``MessageDeltaUsage`` has none)."""
    from anthropic.types import MessageDeltaUsage

    usage = answer["usage"]
    counted = {k: v for k, v in usage.items() if k in MessageDeltaUsage.model_fields}
    text = answer["content"][0]["text"]
    started = {**answer, "content": [], "stop_reason": None, "usage": {**usage, "output_tokens": 0}}
    return [
        {"type": "message_start", "message": started},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": answer["stop_reason"], "stop_sequence": None},
            "usage": counted,
        },
        {"type": "message_stop"},
    ]
