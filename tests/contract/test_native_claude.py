"""Contract: what the harness adds to Claude Code changes nothing else of Claude Code's own
behaviour ([frameworks/capabilities.md](../../docs/frameworks/capabilities.md), "What the
harness adds to each request").

Claude Code itself — the CLI the SDK bundles — runs the same options alone (the SDK's own
``ClaudeSDKClient``) and wrapped (``h.wrap``), against a stand-in endpoint
(``tests.support.claude_endpoint``). Two things are compared:

* the options the SDK hands the CLI (:func:`seen`): a field, environment variable, setting or
  disallowed tool the harness changes must be on the allow-list below, which mirrors the doc's;
* the requests the CLI then sends its model: with the allow-list's own changes made to the
  alone run too (Claude's auto memory off, the tools the harness turns off), the wrapped
  run's system prompt is the alone run's with the ``outputs/`` note after the team's text, its
  tools are the same tools, word for word, and the conversation it stores is the alone run's
  with the harness's per-turn notes added — nothing of Claude's own moved or removed.

Two tests mark what step 1 (send only what is new) fixes, red until then: a line of the
per-turn note is stored once, not again each turn; and a turn whose calls were Claude's own
(its ``Bash``) is not said to have had none.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, PermissionResultAllow
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

from tests.support.claude_endpoint import (
    CLAUDE_BIN,
    HOOK_CONTEXT,
    MODEL,
    ClaudeEndpoint,
    isolated,
    needs_claude_cli,
    results_of,
    system_text,
    texts,
)
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness.adapters import claude as claude_adapter
from trellis.harness.sandbox import DELIVERS_HERE
from trellis.harness.tools.convert import SERVER

pytestmark = [needs_claude_cli, pytest.mark.host_execution]

SYSTEM = "You are the store assistant."
TURNS = ("What is the capital of France?", "And of Spain?", "And of Italy?")

# The allow-list, written out here (not the adapter's own names for it, which a change to the
# adapter changes too): what the doc lists, each with its reason.

#: The options fields the harness may change.
CHANGED_FIELDS = frozenset({
    "env",  # its config folder, Claude's auto memory off, the MCP result limit
    "hooks",  # governance, steering, the per-turn note
    "system_prompt",  # the outputs/ note after the team's text
    "can_use_tool",  # Claude's questions and approvals answered as the run's
    "permission_prompt_tool_name",  # set by the SDK itself wherever can_use_tool is
    "settings",  # other sessions' messages refused, transcripts kept a bounded time
    "sandbox",  # refuse to start rather than run unsandboxed
    "verbatim_prompts",  # the user's text runs no /command and reads no @file
    "mcp_servers",  # the harness's own server beside the team's
    "disallowed_tools",  # tools whose work outlives the query or reaches other sessions
    "session_store", "session_store_flush",  # each step mirrored to the run's journal
    "resume", "resume_session_at", "session_id",  # the run's own session
    "max_buffer_size",  # a result as large as the run keeps fits one CLI message
})  # fmt: skip
#: The environment variables the harness may add (never change one the team set).
AUTO_MEMORY_OFF = "CLAUDE_CODE_DISABLE_AUTO_MEMORY"
ADDED_ENV = frozenset({
    "CLAUDE_CONFIG_DIR",  # a folder of the run's tenant and user
    AUTO_MEMORY_OFF,  # Claude's own memory folder is one worker's
    "MAX_MCP_OUTPUT_TOKENS",  # step 2 takes it away: Claude's own limit and file first
})  # fmt: skip
#: The settings the harness may add.
ADDED_SETTINGS = frozenset({
    "crossSessionInbound",  # other Claude sessions' messages refused
    "cleanupPeriodDays",  # the worker's copy of a transcript kept a bounded number of days
})  # fmt: skip
#: The tools the harness may turn off.
TURNED_OFF = frozenset({
    "CronCreate", "CronDelete", "CronList", "ScheduleWakeup", "RemoteTrigger",  # outlive the query
    "SendMessage", "ListAgents", "TeamCreate", "TeamDelete",  # reach agents no run holds
    "AskUserQuestion",  # in a run nobody is known to read
})  # fmt: skip


def project(tmp: Path) -> Path:
    """A working folder with Claude Code's own CLAUDE.md and skill."""
    root = tmp / "project"
    skill = root / ".claude" / "skills" / "sql-review"
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(
        "---\nname: sql-review\ndescription: Review a SQL query for mistakes.\n---\nJoins first.\n"
    )
    (root / "CLAUDE.md").write_text("Always answer in British English.\n")
    return root


def options(endpoint: ClaudeEndpoint, cwd: Path, **more: Any) -> ClaudeAgentOptions:
    """The team's options: Claude Code's preset with their text, their project's settings
    (Claude Code's own folder is the test's home, :func:`isolated`)."""
    env = {**endpoint.env(), **more.pop("env", {})}
    return ClaudeAgentOptions(
        cli_path=CLAUDE_BIN,
        system_prompt={"type": "preset", "preset": "claude_code", "append": SYSTEM},
        model=MODEL,
        env=env,
        cwd=str(cwd),
        setting_sources=["project"],
        **more,
    )


@contextmanager
def seen(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[ClaudeAgentOptions]]:
    """The options the SDK hands each CLI process it starts, in order."""
    kept: list[ClaudeAgentOptions] = []
    started = SubprocessCLITransport.__init__

    def init(self: Any, prompt: Any, options: ClaudeAgentOptions) -> None:
        kept.append(options)
        started(self, prompt=prompt, options=options)

    monkeypatch.setattr(SubprocessCLITransport, "__init__", init)
    yield kept


async def alone(endpoint: ClaudeEndpoint, cwd: Path, turns: tuple[str, ...], **more: Any) -> None:
    """Claude Code run by the SDK alone: one session, a query per turn."""
    async with ClaudeSDKClient(options=options(endpoint, cwd, **more)) as client:
        for said in turns:
            await client.query(said)
            async for _ in client.receive_response():
                pass


async def wrapped(
    harness: Harness, endpoint: ClaudeEndpoint, cwd: Path, turns: tuple[str, ...]
) -> list[Any]:
    """The same options wrapped: a run per turn, one conversation."""
    agent = harness.wrap(options(endpoint, cwd), id="store")
    return [await agent.run(said, user="ada", thread="t1") for said in turns]


def changed(mine: ClaudeAgentOptions, theirs: ClaudeAgentOptions) -> set[str]:
    return {
        f.name for f in dataclasses.fields(mine) if getattr(mine, f.name) != getattr(theirs, f.name)
    }


def settings_of(given: ClaudeAgentOptions) -> dict[str, Any]:
    """The settings the options give as JSON (the harness gives its own so)."""
    raw = given.settings or "{}"
    return json.loads(raw) if raw.lstrip().startswith("{") else {}


def note_of(text: str) -> str | None:
    """The per-turn note a stored text holds (a hook's added context), else ``None``."""
    at = text.find(HOOK_CONTEXT)
    return text[at + len(HOOK_CONTEXT) :] if at >= 0 else None


def claudes_own(body: dict[str, Any], notes: list[str]) -> list[dict[str, Any]]:
    """``body``'s stored conversation with what the harness added taken out: each per-turn note
    it gave (``notes``, as Claude Code stores a hook's context: in a message of its own, or
    after Claude's environment message on the first turn), and its own server's tools in Claude's
    list of the tools it defers. A text or message left empty is dropped, and the cache marks
    left out (Claude Code marks the last message: with a note added, the note)."""
    marks = [f"{HOOK_CONTEXT} {note}" for note in notes]
    ours = f"mcp__{SERVER}__"

    def cut(text: str) -> str:
        for mark in marks:
            text = text.replace(f"\n\n{mark}", "").replace(mark, "")
        return "\n".join(line for line in text.split("\n") if not line.startswith(ours)).strip()

    kept = []
    for message in body.get("messages") or ():
        content = message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        blocks = [{k: v for k, v in b.items() if k != "cache_control"} for b in content or ()]
        blocks = [{**b, "text": cut(b["text"])} if b.get("type") == "text" else b for b in blocks]
        blocks = [b for b in blocks if b.get("type") != "text" or b["text"]]
        if blocks:
            kept.append({**message, "content": blocks})
    return kept


@contextmanager
def notes_given(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """The per-turn notes the harness gives Claude Code's ``UserPromptSubmit`` hook, in order."""
    given: list[str] = []
    hooked = claude_adapter.with_context

    def recorded(hooks: Any, context: str) -> dict[str, Any]:
        given.append(context)
        return hooked(hooks, context)

    monkeypatch.setattr(claude_adapter, "with_context", recorded)
    yield given


async def allow(tool: str, given: dict[str, Any], context: Any) -> PermissionResultAllow:
    """A team's own ``can_use_tool`` that lets every call run (Claude Code offers its plan tools
    only to a client that answers its questions, as the harness does)."""
    return PermissionResultAllow()


def told(body: dict[str, Any], notes: list[str]) -> dict[str, int]:
    """How many times each line of the per-turn notes the harness gave (``notes``) is in
    ``body``'s stored conversation."""
    stored = "\n".join(text for message in body.get("messages") or () for text in texts(message))
    lines = {line.strip() for note in notes for line in note.splitlines() if line.strip()}
    return {line: stored.count(line) for line in lines}


def plain(value: Any, root: Path) -> str:
    """``value`` as JSON with the test's folder and Claude Code's per-folder names of it made
    one, Claude's own date made one (the two runs may straddle midnight), and the cache marks
    (where the CLI puts them follows the conversation's length) left out."""
    text = json.dumps(value, sort_keys=True).replace(str(root), "<root>")
    text = text.replace(re.sub(r"[^A-Za-z0-9]", "-", str(root)), "<root>")
    text = re.sub(r"Today's date is \d{4}-\d{2}-\d{2}", "Today's date is <date>", text)
    return re.sub(r'"cache_control": \{[^}]*\}(, )?', "", text)


async def test_options_change_only_listed(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every option the harness changes is on the allow-list, and of those, only by adding."""
    with isolated(monkeypatch, tmp_path), seen(monkeypatch) as kept, ClaudeEndpoint() as endpoint:
        cwd = project(tmp_path)
        await alone(endpoint, cwd, TURNS[:1])
        await wrapped(harness, endpoint, cwd, TURNS[:1])
    mine, theirs = kept[0], kept[1]
    assert isinstance(mine.system_prompt, dict)

    assert changed(mine, theirs) <= CHANGED_FIELDS
    assert set(theirs.env) - set(mine.env) <= ADDED_ENV
    assert {k: theirs.env[k] for k in mine.env} == mine.env
    assert set(settings_of(theirs)) - set(settings_of(mine)) <= ADDED_SETTINGS
    assert set(theirs.disallowed_tools) - set(mine.disallowed_tools) <= TURNED_OFF
    assert theirs.system_prompt == {**mine.system_prompt, "append": f"{SYSTEM}\n\n{DELIVERS_HERE}"}


async def test_requests_are_claudes_own_with_listed_additions(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code's own requests are the same alone and wrapped, but for the listed additions:
    the outputs/ note after the team's text and the per-turn notes."""
    with (
        isolated(monkeypatch, tmp_path),
        seen(monkeypatch) as kept,
        notes_given(monkeypatch) as notes,
    ):
        cwd = project(tmp_path)
        with ClaudeEndpoint() as wrapped_end:
            await wrapped(harness, wrapped_end, cwd, TURNS)
        # the allow-list's own changes, made by the team's options alone
        turned_off = [n for n in kept[0].disallowed_tools if n in TURNED_OFF]
        with ClaudeEndpoint() as alone_end:
            await alone(
                alone_end,
                cwd,
                TURNS,
                env={AUTO_MEMORY_OFF: "1"},
                disallowed_tools=turned_off,
                can_use_tool=allow,
            )

    assert len(wrapped_end.requests) == len(alone_end.requests) == len(TURNS)
    assert wrapped_end.side == alone_end.side == []
    for mine, theirs in zip(alone_end.requests, wrapped_end.requests, strict=True):
        assert plain(theirs["tools"], tmp_path) == plain(mine["tools"], tmp_path)
        expected = [b.replace(SYSTEM, f"{SYSTEM}\n\n{DELIVERS_HERE}") for b in system_text(mine)]
        assert plain(system_text(theirs), tmp_path) == plain(expected, tmp_path)
        assert plain(claudes_own(theirs, notes), tmp_path) == plain(claudes_own(mine, []), tmp_path)
        for key in set(mine) - {"system", "tools", "messages", "metadata"}:
            assert theirs[key] == mine[key], key


@pytest.mark.xfail(reason="step 1: a per-turn note is stored again each turn", strict=True)
async def test_a_note_line_is_stored_once(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code stores each turn's hook context in its transcript, so a line of the note
    told again is in every later request as many times as it was told."""
    with (
        isolated(monkeypatch, tmp_path),
        notes_given(monkeypatch) as notes,
        ClaudeEndpoint() as endpoint,
    ):
        await wrapped(harness, endpoint, project(tmp_path), TURNS)
    counted = told(endpoint.requests[-1], notes)
    assert counted
    assert {line: n for line, n in counted.items() if n != 1} == {}


@pytest.mark.xfail(reason="step 1: Claude's own calls are not in the harness's steps", strict=True)
async def test_a_turn_of_claudes_own_calls_is_not_said_to_have_none(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn whose one call was Claude Code's own ``Bash`` is not listed with "no tool
    calls" in the next turn's note."""
    plan = [("Bash", {"command": "ls"})]
    with (
        isolated(monkeypatch, tmp_path),
        notes_given(monkeypatch) as notes,
        ClaudeEndpoint(plan) as endpoint,
    ):
        done = await wrapped(
            harness, endpoint, project(tmp_path), ("List the files here.", "Thanks.")
        )
    assert [d.status for d in done] == [RunStatus.SUCCESS, RunStatus.SUCCESS]
    assert results_of(endpoint.requests[-1])  # the Bash call ran, in Claude's own history
    assert [line for line in notes[-1].splitlines() if "no tool calls" in line] == []
