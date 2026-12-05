"""Claude Code itself for the tests: the CLI the Claude Agent SDK bundles (the one a deployment
runs), driven against :class:`ClaudeEndpoint`, a stand-in Anthropic Messages endpoint in this
process. No model and no key: each request is kept as Claude Code sent it, so a test sees what
Claude Code itself sends its model — its own system prompt, tools and stored history — alone and
wrapped.

The endpoint answers the way ``tests.support.planned`` models do: it counts the tool results the
conversation holds and makes the plan's next call, else answers ``Done. {last}`` (the last
result read). A request without tools (a side request Claude Code makes: a title, a summary)
is answered with text and kept apart (:attr:`ClaudeEndpoint.side`).

:func:`isolated` keeps the test's Claude Code from everything of the machine's own: its
``CLAUDE_*`` and ``ANTHROPIC_*`` environment (the SDK passes the parent's environment to the
CLI), its home and data folders. Without the bundled CLI the tests that need it are skipped —
in CI it is installed with the SDK, and ``CI`` set makes its absence a failure.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final

import pytest

try:
    import claude_agent_sdk

    _BUNDLED = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
except ImportError:  # pragma: no cover - the extra is in the dev environment
    _BUNDLED = Path("/nonexistent")

#: The CLI the SDK bundles; ``None`` where it is not installed.
CLAUDE_BIN: Final = str(_BUNDLED) if _BUNDLED.is_file() else None
needs_claude_cli = pytest.mark.skipif(
    CLAUDE_BIN is None and not os.environ.get("CI"),
    reason="the Claude Agent SDK's bundled CLI is not installed",
)
#: The model name the tests give Claude Code: sent to the endpoint as it is.
MODEL: Final = "scripted"
#: How Claude Code marks a hook's added context in the message it stores.
HOOK_CONTEXT: Final = "UserPromptSubmit hook additional context:"

Call = tuple[str, dict[str, Any]]


class ClaudeEndpoint:
    """A stand-in Anthropic Messages endpoint: every request kept, each answered from ``plan``
    (one call per request, counted by the tool results the conversation holds), then text."""

    def __init__(self, plan: Sequence[Call] = ()) -> None:
        self.plan = list(plan)
        self.requests: list[dict[str, Any]] = []
        self.side: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_GET(self) -> None:
                self._json(404, {"type": "error", "error": {"type": "not_found_error"}})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                body = json.loads(raw or b"{}")
                path = self.path.split("?")[0]
                if path.endswith("/count_tokens"):
                    return self._json(200, {"input_tokens": len(raw) // 4})
                if not path.endswith("/messages"):
                    return self._json(404, {"type": "error", "error": {"type": "not_found_error"}})
                with endpoint._lock:
                    (endpoint.requests if body.get("tools") else endpoint.side).append(body)
                    serial = len(endpoint.requests) + len(endpoint.side)
                return self._stream(endpoint.reply(body), body.get("model", MODEL), serial)

            def _json(self, code: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _stream(self, block: dict[str, Any], model: str, serial: int) -> None:
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for name, data in _events(block, model, f"msg_scripted_{serial}"):
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        """The next planned call, or the answer with the last result read."""
        done = results_of(body)
        if body.get("tools") and len(done) < len(self.plan):
            tool, args = self.plan[len(done)]
            return {"type": "tool_use", "id": f"toolu_{len(done)}", "name": tool, "input": args}
        return {"type": "text", "text": f"Done. {done[-1][:200] if done else ''}"}

    def env(self, config: Path | None = None) -> dict[str, str]:
        """What Claude Code needs to call this endpoint (and, ``config``, its folder)."""
        env = {
            "ANTHROPIC_BASE_URL": self.url,
            "ANTHROPIC_API_KEY": "scripted",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_TELEMETRY": "1",
        }
        if config is not None:
            config.mkdir(parents=True, exist_ok=True)
            env["CLAUDE_CONFIG_DIR"] = str(config)
        return env

    def __enter__(self) -> ClaudeEndpoint:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()


def results_of(body: dict[str, Any]) -> list[str]:
    """The tool results a request's conversation holds, in order, as text."""
    found = []
    for message in body.get("messages") or []:
        content = message.get("content")
        for block in content if isinstance(content, list) else ():
            if isinstance(block, dict) and block.get("type") == "tool_result":
                inner = block.get("content")
                found.append(inner if isinstance(inner, str) else json.dumps(inner))
    return found


def _events(block: dict[str, Any], model: str, ident: str) -> list[tuple[str, dict[str, Any]]]:
    """``block`` as the Messages API streams one reply of it, ``ident`` its message's id (each
    reply's own, as the API's: Claude Code joins the blocks of replies of one id)."""
    message = {
        "id": ident, "type": "message", "role": "assistant", "model": model,
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }  # fmt: skip
    if block["type"] == "tool_use":
        start = {**block, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        stop = "tool_use"
    else:
        start, delta, stop = (
            {"type": "text", "text": ""},
            {"type": "text_delta", "text": block["text"]},
            "end_turn",
        )
    return [
        ("message_start", {"type": "message_start", "message": message}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": start}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 1}}),
        ("message_stop", {"type": "message_stop"}),
    ]  # fmt: skip


@contextmanager
def isolated(monkeypatch: pytest.MonkeyPatch, tmp: Path) -> Iterator[None]:
    """Claude Code kept from the machine's own: no ``CLAUDE_*`` or ``ANTHROPIC_*`` of this
    process reaches it (the SDK passes the parent's environment on), and its home and data
    folders are the test's."""
    for name in list(os.environ):
        if name.startswith(("CLAUDE_", "ANTHROPIC_")):
            monkeypatch.delenv(name)
    home = tmp / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp / "data"))
    yield


def system_text(body: dict[str, Any]) -> list[str]:
    """A request's system blocks, each as text (the CLI's billing line left out: it names the
    CLI's build, not anything the run sends)."""
    system = body.get("system")
    blocks = [system] if isinstance(system, str) else [b.get("text", "") for b in system or ()]
    return [b for b in blocks if not b.startswith("x-anthropic-billing-header")]


def texts(message: dict[str, Any]) -> list[str]:
    """A stored message's text blocks."""
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    return [
        b.get("text", "") for b in content or () if isinstance(b, dict) and b.get("type") == "text"
    ]


def tool_names(body: dict[str, Any]) -> list[str]:
    return sorted(t.get("name", "") for t in body.get("tools") or ())
