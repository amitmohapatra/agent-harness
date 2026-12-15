"""Contract: what the harness adds to Claude Code changes nothing else of Claude Code's own
behaviour ([frameworks/capabilities.md](../../docs/frameworks/capabilities.md), "What the
harness adds to each request").

Claude Code itself — the CLI the SDK bundles — runs the same options alone (the SDK's own
``ClaudeSDKClient``) and wrapped (``h.wrap``), against a stand-in endpoint
(``tests.support.claude_endpoint``), for two teams: one that gives nothing of its own beyond
its text, and one that gives its own of every option the harness adds to (:class:`Team`: an
environment variable, hooks, an MCP server, settings, a disallowed tool, ``can_use_tool``).
Two things are compared:

* the options the SDK hands the CLI on every turn (:func:`seen`): a field, environment
  variable, setting or disallowed tool the harness changes must be on the allow-list below,
  which mirrors the doc's, and everything of the team's is kept (one setting is the
  harness's whatever the team says: :data:`FORCED_SETTINGS`);
* the requests the CLI then sends its model, over a turn of tool calls (Claude's ``Bash``, its
  ``ToolSearch``, the team's MCP tool) and two more: with the allow-list's own changes made
  to the alone run too (Claude's auto memory off, the tools the harness turns off, a
  ``can_use_tool`` — which makes Claude offer its plan tools), the wrapped run's system prompt
  is the alone run's with the ``outputs/`` note after the team's text, its tools are the same
  tools word for word with the harness's server's tools added (listed loaded: up front), the
  team's hooks see the same calls, and the conversation it stores is the alone run's with the
  harness's per-turn notes added — nothing of Claude's own or the team's moved or removed.

Two tests mark what step 1 (send only what is new) fixes, red until then: a line of the
per-turn note — its heading too — is stored once, a later turn's note saying only what is
new; and a turn whose calls were Claude's own (its ``Bash``) is not said to have had none.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    PermissionResultAllow,
    create_sdk_mcp_server,
    tool,
)
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from mcp.types import ToolAnnotations

from tests.support import paying
from tests.support.arm import arm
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
    tool_names,
)
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness import chats, conversation
from trellis.harness.adapters import claude as claude_adapter
from trellis.harness.sandbox import DELIVERS_HERE
from trellis.harness.tools.convert import SERVER
from trellis.skills import claude as skills_plugin

pytestmark = [needs_claude_cli, pytest.mark.host_execution]

SYSTEM = "You are the store assistant."
#: the starts of the waiting line, and of the line that says a wait ended
WAITS = conversation.WAITING.split("{", 1)[0]
ENDED = conversation.WAIT_ENDED.split("{", 1)[0]
#: the replay of the conversation's earlier turns a resumed turn is given before its note
REPLAYED = conversation.rendered(())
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
#: The settings the harness may add, and the one it sets whatever the team's say: every run on
#: a worker is that one OS user's, so another Claude session's messages are refused.
ADDED_SETTINGS = frozenset({
    "crossSessionInbound",
    "cleanupPeriodDays",  # the worker's copy of a transcript kept a bounded number of days
})  # fmt: skip
FORCED_SETTINGS = {"crossSessionInbound": "refuse"}
#: The tools the harness may turn off.
TURNED_OFF = frozenset({
    "CronCreate", "CronDelete", "CronList", "ScheduleWakeup", "RemoteTrigger",  # outlive the query
    "SendMessage", "ListAgents", "TeamCreate", "TeamDelete",  # reach agents no run holds
    "AskUserQuestion",  # where it is not the run's one ask: unattended, or ask_user declared
    "WebFetch", "WebSearch",  # where the run's commands reach no network: offered, then refused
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


TEAM_NOTE = "Prices are in pounds."


@tool(
    "price",
    "The price of an item in the shop.",
    {"item": str},
    annotations=ToolAnnotations(read_only_hint=True),
)
async def price(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": f"{args['item']}: 3.50"}]}


#: The team's MCP server: one, as a team's options hold one.
SHOP = create_sdk_mcp_server("shop", tools=[price])


async def allow(tool: str, given: dict[str, Any], context: Any) -> PermissionResultAllow:
    """A ``can_use_tool`` that lets every call run."""
    return PermissionResultAllow()


class Team:
    """A team's own of every option the harness adds to, and the calls its own hook saw."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def options(self) -> dict[str, Any]:
        async def note(given: Any, tool_use_id: str | None, hook: Any) -> Any:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": TEAM_NOTE,
                }
            }

        async def watch(given: Any, tool_use_id: str | None, hook: Any) -> Any:
            self.calls.append(given["tool_name"])
            return {}

        settings = {
            "permissions": {"deny": ["Bash(rm:*)"]},
            "cleanupPeriodDays": 30,
            "crossSessionInbound": "accept",
        }
        return {
            "env": {"SHOP_REGION": "uk", "MAX_MCP_OUTPUT_TOKENS": "90000"},
            "hooks": {
                "UserPromptSubmit": [HookMatcher(hooks=[note])],
                "PreToolUse": [HookMatcher(hooks=[watch])],
            },
            "mcp_servers": {"shop": SHOP},
            "settings": json.dumps(settings),
            "disallowed_tools": ["WebSearch"],
            "can_use_tool": allow,
        }


#: The calls of the turn compared: Claude's own, then (a team with an MCP server) its tool
#: search and the team's tool.
CALLS = [("Bash", {"command": "ls"})]
TEAM_CALLS = [
    *CALLS,
    ("ToolSearch", {"query": "select:mcp__shop__price"}),
    ("mcp__shop__price", {"item": "tea"}),
]


def options(
    endpoint: ClaudeEndpoint, cwd: Path, team: Team | None, **more: Any
) -> ClaudeAgentOptions:
    """The team's options: Claude Code's preset with their text, their project's settings
    (Claude Code's own folder is the test's home, :func:`isolated`), and ``team``'s own; then
    ``more`` (an ``env`` added to theirs)."""
    own = team.options() if team is not None else {}
    env = {**endpoint.env(), **own.pop("env", {}), **more.pop("env", {})}
    return ClaudeAgentOptions(
        cli_path=CLAUDE_BIN,
        system_prompt={"type": "preset", "preset": "claude_code", "append": SYSTEM},
        model=MODEL,
        env=env,
        cwd=str(cwd),
        setting_sources=["project"],
        **{**own, **more},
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


async def alone(
    endpoint: ClaudeEndpoint, cwd: Path, turns: tuple[str, ...], team: Team | None, **more: Any
) -> None:
    """Claude Code run by the SDK alone: one session, a query per turn."""
    async with ClaudeSDKClient(options=options(endpoint, cwd, team, **more)) as client:
        for said in turns:
            await client.query(said)
            async for _ in client.receive_response():
                pass


async def wrapped(
    harness: Harness,
    endpoint: ClaudeEndpoint,
    cwd: Path,
    turns: tuple[str, ...],
    team: Team | None = None,
) -> list[Any]:
    """The same options wrapped: a run per turn, one conversation."""
    agent = harness.wrap(options(endpoint, cwd, team), id="store")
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
    marks = sorted((f"{HOOK_CONTEXT} {note}" for note in notes), key=len, reverse=True)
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

    def recorded(hooks: Any, context: str, **taken: Any) -> dict[str, Any]:
        given.append(context)
        return hooked(hooks, context, **taken)

    monkeypatch.setattr(claude_adapter, "with_context", recorded)
    yield given


def told(body: dict[str, Any], notes: list[str]) -> dict[str, int]:
    """How many times each line of the per-turn notes the harness gave (``notes``) is a line of
    ``body``'s stored conversation — a whole line, one line not counted in a longer one; a
    hook's context as Claude Code stores it, after its ``HOOK_CONTEXT`` mark."""
    stored = Counter(
        line.strip().removeprefix(HOOK_CONTEXT).strip()
        for message in body.get("messages") or ()
        for text in texts(message)
        for line in text.splitlines()
    )
    lines = {line.strip() for note in notes for line in note.splitlines() if line.strip()}
    return {line: stored[line] for line in lines}


#: The tool Claude Code adds to keep deferred loading on (``defer_loading``; never called).
PLACEHOLDER = "DeferredToolPlaceholder"


def unplaced(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tools of a request but Claude Code's placeholder of deferred loading."""
    return [t for t in tools if t["name"] != PLACEHOLDER]


def placed(tools: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """Claude Code's placeholder of deferred loading, with its place counted from the end."""
    return [(n - len(tools), t) for n, t in enumerate(tools) if t["name"] == PLACEHOLDER]


def plain(value: Any, root: Path) -> str:
    """``value`` as JSON with the test's folder and Claude Code's per-folder names of it made
    one, Claude's own date made one (the two runs may straddle midnight), and the cache marks
    (where the CLI puts them follows the conversation's length) left out."""
    text = json.dumps(value, sort_keys=True).replace(str(root), "<root>")
    text = text.replace(re.sub(r"[^A-Za-z0-9]", "-", str(root)), "<root>")
    text = re.sub(r"Today's date is \d{4}-\d{2}-\d{2}", "Today's date is <date>", text)
    return re.sub(r'"cache_control": \{[^}]*\}(, )?', "", text)


@pytest.mark.parametrize("own", [False, True], ids=["bare", "team"])
async def test_options_change_only_listed(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own: bool
) -> None:
    """On every turn, each option the harness changes is on the allow-list, and everything of
    the team's is kept: its environment, settings (but :data:`FORCED_SETTINGS`), disallowed
    tools first, hooks first, MCP servers."""
    with isolated(monkeypatch, tmp_path), seen(monkeypatch) as kept, ClaudeEndpoint() as endpoint:
        cwd = project(tmp_path)
        await alone(endpoint, cwd, TURNS[:1], Team() if own else None)
        await wrapped(harness, endpoint, cwd, TURNS[:2], Team() if own else None)
    mine, sent = kept[0], kept[1:]
    assert isinstance(mine.system_prompt, dict)
    assert sent

    for theirs in sent:
        assert changed(mine, theirs) <= CHANGED_FIELDS
        assert set(theirs.env) - set(mine.env) <= ADDED_ENV
        assert {k: theirs.env[k] for k in mine.env} == mine.env
        given, kept_settings = settings_of(mine), settings_of(theirs)
        assert set(kept_settings) - set(given) <= ADDED_SETTINGS
        assert {k: kept_settings[k] for k in FORCED_SETTINGS} == FORCED_SETTINGS
        assert {k: kept_settings[k] for k in given if k not in FORCED_SETTINGS} == {
            k: v for k, v in given.items() if k not in FORCED_SETTINGS
        }
        assert theirs.disallowed_tools[: len(mine.disallowed_tools)] == mine.disallowed_tools
        assert set(theirs.disallowed_tools) - set(mine.disallowed_tools) <= TURNED_OFF
        assert theirs.hooks is not None
        assert isinstance(mine.mcp_servers, dict) and isinstance(theirs.mcp_servers, dict)
        for event, matchers in mine.hooks.items() if mine.hooks else ():
            assert [m.matcher for m in theirs.hooks[event][: len(matchers)]] == [
                m.matcher for m in matchers
            ]
        assert {k: theirs.mcp_servers[k] for k in mine.mcp_servers} == mine.mcp_servers
        assert theirs.system_prompt == {
            **mine.system_prompt,
            "append": f"{SYSTEM}\n\n{DELIVERS_HERE}",
        }


@pytest.mark.parametrize("own", [False, True], ids=["bare", "team"])
async def test_requests_are_claudes_own_with_listed_additions(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own: bool
) -> None:
    """Claude Code's own requests are the same alone and wrapped, over a turn of tool calls and
    two more, but for the listed additions: the outputs/ note after the team's text, the
    per-turn notes, the harness's server's tools among the tools (listed loaded: up front). The
    team's hooks see the same calls."""
    plan = TEAM_CALLS if own else CALLS
    mine_team, their_team = (Team(), Team()) if own else (None, None)
    with (
        isolated(monkeypatch, tmp_path),
        seen(monkeypatch) as kept,
        notes_given(monkeypatch) as notes,
    ):
        cwd = project(tmp_path)
        with ClaudeEndpoint(plan) as wrapped_end:
            done = await wrapped(harness, wrapped_end, cwd, TURNS, their_team)
        # the allow-list's own changes, made by the team's options alone
        own_off = mine_team.options()["disallowed_tools"] if mine_team else []
        more: dict[str, Any] = {
            "env": {AUTO_MEMORY_OFF: "1"},
            "disallowed_tools": [
                *own_off,
                *(n for n in kept[0].disallowed_tools if n in TURNED_OFF),
            ],
        }
        if not own:
            more["can_use_tool"] = allow
        with ClaudeEndpoint(plan) as alone_end:
            await alone(alone_end, cwd, TURNS, mine_team, **more)

    assert [d.status for d in done] == [RunStatus.SUCCESS] * len(TURNS)
    assert len(results_of(wrapped_end.requests[-1])) == len(plan)
    assert len(wrapped_end.requests) == len(alone_end.requests) == len(TURNS) + len(plan)
    assert wrapped_end.side == alone_end.side == []
    if mine_team and their_team:
        assert their_team.calls == mine_team.calls == [name for name, _ in plan]
    ours = f"mcp__{SERVER}__"
    for mine, theirs in zip(alone_end.requests, wrapped_end.requests, strict=True):
        added = [t for t in theirs["tools"] if t["name"].startswith(ours)]
        claudes = [t for t in theirs["tools"] if not t["name"].startswith(ours)]
        assert added, tool_names(theirs)  # the harness's tools, loaded up front
        assert not any(t.get("defer_loading") for t in added), tool_names(theirs)
        # Claude Code's placeholder of deferred loading is put before the request's last tool:
        # with the harness's tools after Claude's own by name, its place moves, not it
        assert plain(unplaced(claudes), tmp_path) == plain(unplaced(mine["tools"]), tmp_path)
        assert placed(theirs["tools"]) == placed(mine["tools"])
        expected = [b.replace(SYSTEM, f"{SYSTEM}\n\n{DELIVERS_HERE}") for b in system_text(mine)]
        assert plain(system_text(theirs), tmp_path) == plain(expected, tmp_path)
        assert plain(claudes_own(theirs, notes), tmp_path) == plain(claudes_own(mine, []), tmp_path)
        for key in set(mine) - {"system", "tools", "messages", "metadata"}:
            assert theirs[key] == mine[key], key


async def test_a_note_line_is_stored_once(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code stores each turn's hook context in its transcript, so a line of the note
    told again is in every later request as many times as it was told: each is told once."""
    with (
        isolated(monkeypatch, tmp_path),
        notes_given(monkeypatch) as notes,
        ClaudeEndpoint() as endpoint,
    ):
        await wrapped(harness, endpoint, project(tmp_path), TURNS)
    counted = told(endpoint.requests[-1], notes)
    assert counted
    assert {line: n for line, n in counted.items() if n != 1} == {}


class Paying(ClaudeEndpoint):
    """The endpoint as a model that pays when asked (``tests.support.paying``): the latest
    prompt "pay 11", or the resume of the call it paused at, loads the harness's ``pay``
    (Claude Code defers MCP tools) and calls it, once; any other prompt is answered."""

    PAY = f"mcp__{SERVER}__pay"

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages") or []
        asked, said = 0, ""
        for at, message in enumerate(messages):
            words = [t for t in texts(message) if not t.startswith((HOOK_CONTEXT, "<"))]
            if message["role"] == "user" and words:
                asked, said = at, words[-1]
        calls = [
            block["name"]
            for message in messages
            for block in message.get("content") or ()
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        later = [
            block["name"]
            for message in messages[asked:]
            for block in message.get("content") or ()
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        if not (said.endswith(paying.PAY) or paying.APPROVED in said) or self.PAY in later:
            return {"type": "text", "text": "Paid." if self.PAY in later else "Done."}
        if "ToolSearch" not in calls:
            search = {"query": f"select:{self.PAY}"}
            return {"type": "tool_use", "id": "toolu_search", "name": "ToolSearch", "input": search}
        return {
            "type": "tool_use",
            "id": f"toolu_pay{len(calls)}",
            "name": self.PAY,
            "input": {"amount": 11},
        }


async def test_a_note_line_is_stored_once_each_side_of_a_resume(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Across a turn paused on a write, a message while it waits, the answer that resumes it
    and the turns after, each line of the note is in Claude Code's stored conversation as many
    times as it was given: once up to the resume, and once from it on — the resume is given what
    it always was, the conversation's earlier turns replayed and the note whole: its session
    may be the one the pause saved —, the wait once, and once that it ended
    (``bridges.note``)."""
    paying.PAID.clear()
    with isolated(monkeypatch, tmp_path), notes_given(monkeypatch) as notes, Paying() as endpoint:
        target = options(endpoint, project(tmp_path), None)
        agent = arm(harness.wrap(target, id="payer", without={"memory"}), [paying.pay])
        await paying.paused_and_answered(agent)
    [resume] = [n for n, note in enumerate(notes) if ENDED in note]
    replay, _, whole = notes[resume].partition("\n\n")
    assert replay.startswith(REPLAYED) and whole.startswith(chats.HEADING), notes

    def given(part: list[str]) -> Counter[str]:
        return Counter(line.strip() for n in part for line in n.splitlines() if line.strip())

    before, after = given(notes[:resume]), given([whole, *notes[resume + 1 :]])
    assert before and max(before.values()) == 1 and max(after.values()) == 1, notes
    assert told(endpoint.requests[-1], notes) == dict(before + after + given([replay]))
    stored = "\n".join(t for message in endpoint.requests[-1]["messages"] for t in texts(message))
    assert stored.count(WAITS) == 1 and stored.count(ENDED) == 1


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


#: A team's MCP tool's rows: about 89,000 characters of CSV — past the harness's
#: ``results.MAX_CHARS``, within the CLI's ``MAX_MCP_OUTPUT_TOKENS`` the harness sets.
ROWS = "sku,units\n" + "\n".join(f"S{n:06d},{n % 97}" for n in range(8_200))


@tool(
    "rows",
    "The shop's rows: every one (all), or the first.",
    {"all": bool},
    annotations=ToolAnnotations(read_only_hint=True),
)
async def rows(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": ROWS if args["all"] else ROWS[:20]}]}


@pytest.mark.parametrize("large", [True, False], ids=["large", "small"])
async def test_a_team_servers_large_result_reaches_claude_as_the_harness_stub(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, large: bool
) -> None:
    """Claude Code calls a team's own MCP tool itself. Its result past ``results.MAX_CHARS``
    is kept in the run and the model reads the harness's stub in its place: Claude Code takes
    the ``updatedToolOutput`` of the harness's ``PostToolUse`` hook for an MCP tool. A
    shorter result reaches the model as the tool gave it, and nothing is kept."""
    from trellis import Hooks
    from trellis.harness.tools import results

    assert len(ROWS) > results.MAX_CHARS
    kept: list[str] = []

    class Kept(Hooks):
        async def on_run_end(self, run: Any, result: Any) -> None:
            kept.extend(run.replay.journal.results.values())

    plan = [
        ("ToolSearch", {"query": "select:mcp__shop__rows"}),
        ("mcp__shop__rows", {"all": large}),
    ]
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint(plan) as endpoint:
        target = options(endpoint, project(tmp_path), None)
        team = create_sdk_mcp_server("shop", tools=[rows])
        given = dataclasses.replace(target, mcp_servers={"shop": team})
        agent = harness.wrap(given, id="rows", hooks=[Kept()])
        done = await agent.run("Read the rows.", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    read = results_of(endpoint.requests[-1])[-1]
    if large:
        assert results.EVICTED in read and ROWS[-20:] not in read, read[:300]
        assert kept == [ROWS]
    else:
        assert json.loads(read) == [{"type": "text", "text": ROWS[:20]}] and kept == []


async def test_a_team_servers_result_claude_saves_itself_is_kept_too(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code saves an MCP tool's result past its own limit (about 50,000 characters) to
    a file of its session and gives the model that file's notice; its ``PostToolUse`` hook is
    given the whole result. One within ``results.MAX_CHARS`` is kept in the run all the same,
    where ``query_result`` reads it, and the model reads Claude Code's notice as it did."""
    from trellis import Hooks
    from trellis.harness.tools import results

    band = ROWS[:54_000]
    assert claude_adapter.CLAUDE_RESULT_CHARS < len(band) < results.MAX_CHARS
    kept: list[str] = []

    class Kept(Hooks):
        async def on_run_end(self, run: Any, result: Any) -> None:
            kept.extend(run.replay.journal.results.values())

    @tool("band", "The shop's rows.", {}, annotations=ToolAnnotations(read_only_hint=True))
    async def band_rows(args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": band}]}

    plan = [("ToolSearch", {"query": "select:mcp__shop__band"}), ("mcp__shop__band", {})]
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint(plan) as endpoint:
        target = options(endpoint, project(tmp_path), None)
        team = create_sdk_mcp_server("shop", tools=[band_rows])
        given = dataclasses.replace(target, mcp_servers={"shop": team})
        done = await harness.wrap(given, id="band", hooks=[Kept()]).run("Rows.", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    read = results_of(endpoint.requests[-1])[-1]
    assert "<persisted-output>" in read and results.EVICTED not in read, read[:300]
    assert kept == [band]


# --------------------------------------------------------------------------- skills
def listed_skills(body: dict[str, Any]) -> list[str]:
    """The skills Claude Code lists to its model in a request ("The following skills are
    available ..."), by name."""
    text = "\n".join(t for m in body.get("messages") or () for t in texts(m))
    text += "\n".join(system_text(body))
    at = text.find("The following skills are available")
    return re.findall(r"^- ([\w:.-]+):", text[at:], flags=re.MULTILINE) if at >= 0 else []


def skill_store() -> Any:
    """The run's skills: ``sql-review``, and ``gone``, pinned but no longer loadable."""
    from tests.support.skills import SkillStore
    from trellis.skills import combine

    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL.")
    store.put("gone", "x", description="Deleted once pinned.")
    original = store.load

    async def load(name: str, version: str, scope: Any) -> Any:
        if name == "gone":
            raise LookupError("deleted")
        return await original(name, version, scope)

    store.load = load  # type: ignore[method-assign]
    return combine(store)


@pytest.mark.parametrize("named", [["dataviz"], []], ids=["one-of-its-own", "none-of-its-own"])
async def test_options_that_name_claudes_skills_list_and_load_the_runs_too(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, named: list[str]
) -> None:
    """Claude Code hides a skill its options do not name (``skills=[...]``; ``[]``: none of its
    own). The run's are named too, each query: listed and loaded, a pinned one that cannot be
    read left out; Claude Code's own skills stay as the options say (its bundled ``init``
    unlisted). Once ``[]`` was turned into ``"all"`` (every skill of Claude Code's own back)
    and a named list hid the run's."""
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Skill", {"skill": "trellis:sql-review"})]
        cwd = tmp_path / "work"
        cwd.mkdir()
        target = ClaudeAgentOptions(
            model=MODEL, system_prompt=SYSTEM, tools=["Skill"], max_turns=4, cwd=cwd,
            env=endpoint.env(tmp_path / "config"), skills=named, cli_path=CLAUDE_BIN,
            plugins=[skills_plugin(skill_store())],
        )  # fmt: skip
        done = await harness.wrap(target, id="named").run("go", user="ada")
        assert done.status is RunStatus.SUCCESS, done.error
        listed = listed_skills(endpoint.requests[0])
        assert "trellis:sql-review" in listed and "trellis:gone" not in listed, listed
        assert ("dataviz" in listed) == bool(named) and "init" not in listed, listed
        assert "Check every JOIN." in json.dumps(endpoint.requests[-1]["messages"])


async def test_a_deny_rule_of_the_projects_local_settings_holds_once_the_run_has_skills(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The settings Claude Code reads are its own once the run has skills: the SDK turning
    skills on (``skills="all"``) narrows ``setting_sources`` left unset to user and project, so
    the project's ``.claude/settings.local.json`` — its ``deny`` of ``Write`` — once stopped
    applying in a run given skills. Alone and wrapped with skills, ``Write`` is not offered."""

    def project_denying_write(name: str) -> Path:
        cwd = tmp_path / name
        (cwd / ".claude").mkdir(parents=True)
        local = {"permissions": {"deny": ["Write"]}}
        (cwd / ".claude" / "settings.local.json").write_text(json.dumps(local))
        return cwd

    offered: dict[str, list[str]] = {}
    with isolated(monkeypatch, tmp_path):
        for kind in ("alone", "wrapped"):
            with ClaudeEndpoint() as endpoint:
                target = ClaudeAgentOptions(
                    model=MODEL, system_prompt=SYSTEM, tools=["Skill", "Write", "Read"],
                    max_turns=2, cwd=project_denying_write(kind),
                    env=endpoint.env(tmp_path / f"config-{kind}"), cli_path=CLAUDE_BIN,
                )  # fmt: skip
                if kind == "alone":
                    async with ClaudeSDKClient(options=target) as client:
                        await client.query("hello")
                        async for _ in client.receive_response():
                            pass
                else:
                    given = [skills_plugin(skill_store())]  # the run's skills, Claude's way
                    agent = harness.wrap(dataclasses.replace(target, plugins=given), id="local")
                    done = await agent.run("hello", user="ada")
                    assert done.status is RunStatus.SUCCESS, done.error
                tools = endpoint.requests[0].get("tools") or []
                offered[kind] = sorted(t["name"] for t in tools if t["name"] in {"Read", "Write"})
    assert offered == {"alone": ["Read"], "wrapped": ["Read"]}, offered
