"""Contract: what the harness adds to Kimi Code changes nothing else of Kimi Code's own behaviour
([frameworks/capabilities.md](../../docs/frameworks/capabilities.md), "What the harness adds
to each request").

Kimi Code itself (``kimi acp``) runs alone — an ACP client of the test's own that allows what
Kimi asks — and wrapped (``h.wrap``), against a planned endpoint (``tests.support.kimi``), for a
team whose Kimi home holds its own ``AGENTS.md``, skill and ``config.toml``; once with nothing
else of its own, once with its own environment and MCP server too. Two things are compared:

* what the harness tells Kimi on every turn (:func:`heard`): the process's environment (a
  variable it adds or sets must be on the allow-list below, the team's others kept), the Kimi
  home it runs in (the team's own linked, its ``config.toml`` the team's with only listed
  settings after it), ``initialize``, the session's MCP servers (the team's first) and the
  prompt (the user's words as they are, after the harness's blocks);
* the requests Kimi then sends its model, over a turn of Kimi's ``Bash`` and two more (the
  team's MCP tools offered; a call of one is governance's to decide, which its own tests
  check): with the listed changes made to the alone run too (Kimi's schedule
  tools off; a process a turn, the session resumed, as the harness runs Kimi), the wrapped
  run's system prompt is the alone run's, word for word, its tools the same tools and the
  harness's, and the conversation it stores the alone run's with the harness's prompt blocks.

Two tests mark what step 1 (send only what is new) fixes, red until then: a line of the
per-turn note — its heading too — is stored once, a later turn's note saying only what is
new; and a turn whose call was Kimi's own (its ``Bash``) is not said to have had none.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import acp
import pytest
from acp import PROTOCOL_VERSION, text_block
from acp.client.connection import ClientSideConnection
from acp.schema import (
    ClientCapabilities,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
    HttpHeader,
    HttpMcpServer,
)

from tests.integration.test_mcp_servers import http_server  # noqa: F401 - a fixture
from tests.support.kimi import KIMI_BIN, Client, PlannedEndpoint, kimi_env, needs_kimi, text_of
from trellis import Harness
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import kimi
from trellis.harness.history import MARKED_HEADS, NOTED_WITH
from trellis.harness.sandbox import DELIVERS_HERE

pytestmark = needs_kimi

TURNS = ("List the files here.", "And of Spain?", "And of Italy?")
#: The call of the turn compared: Kimi's own.
CALLS = [("Bash", {"command": "ls"})]
TEAM_CONFIG = "[loop_control]\nmax_steps_per_turn = 40\n"
TEAM_ENV = {
    "SHOP_REGION": "uk",
    "KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY": "2",
    "KIMI_DISABLE_CRON": "0",
}

# The allow-list, written out here (not the adapter's own names for it, which a change to the
# adapter changes too): what the doc lists, each with its reason.

#: The variables the harness sets whatever the team's say.
FORCED_ENV = {
    "KIMI_DISABLE_CRON": "1",  # a schedule that fires only while the process lives
    "KIMI_CODE_EXPERIMENTAL_TOWER": "0",  # its tower workers ask about nothing
    "KIMI_CODE_NO_AUTO_UPDATE": "1",  # the version the harness was checked with
    "KIMI_DISABLE_TELEMETRY": "1",  # what is recorded of a run is the harness's to keep
}
#: The variables it may add, only where the team's say nothing.
ADDED_ENV = frozenset({
    *FORCED_ENV,
    "KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY",  # the harness's limit of child runs
})  # fmt: skip
#: The variable it changes: the run's own Kimi home, over the team's.
HOME_ENV = "KIMI_CODE_HOME"
#: What of the team's home the run's own links to.
LINKED = ("credentials", "skills", "agents", "plugins", "AGENTS.md", "mcp.json")
#: Kimi's schedule tools, off in the run's config (where the team's says nothing of [tools]).
CRON = ["CronCreate", "CronDelete", "CronList"]
#: With its question tool, off in a run nobody is known to read, and the web tools, off where
#: the run's commands reach no network (offered, then refused).
OFF = [*CRON, "AskUserQuestion", "FetchURL", "WebSearch"]
#: The settings it may add after the team's config: the schedule tools off, an MCP call held
#: while a person decides, ``ask`` rules so governance decides each call.
ADDED_CONFIG = frozenset({"tools", "mcp", "permission"})
#: What the harness's client says it can do: show a form (Kimi's questions asked as the run's).
FORMS = ClientCapabilities(elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities()))
#: The harness's MCP server.
SERVER = "trellis"
#: A message of Kimi's own reminders.
REMINDER = re.compile(r"(<system-reminder>.*?</system-reminder>\s*)+", re.DOTALL)
#: One of Kimi's reminders.
ONE_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
#: How Kimi's reminder of the session's project (its working folder's AGENTS.md) begins.
PROJECT = "<system-reminder>\nThe active project context is now "
#: What the team's Kimi home's AGENTS.md says, and the working folder's.
TEAM_AGENTS: Final = "Always answer in British English."
WORK_AGENTS: Final = "Give every amount in metric units."


def notes(url: str) -> dict[str, Any]:
    """The team's own MCP server, over HTTP, as the harness's ``mcp_servers`` and ACP give it."""
    return {
        "type": "http",
        "name": "notes",
        "url": url,
        "headers": [{"name": "Authorization", "value": "Bearer t0k"}],
    }


def team_home(tmp: Path) -> Path:
    """A team's Kimi home: its own AGENTS.md, skill and config."""
    home = tmp / "team-home"
    skill = home / "skills" / "sql-review"
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(
        "---\nname: sql-review\ndescription: Review a SQL query for mistakes.\n---\nJoins first.\n"
    )
    (home / "AGENTS.md").write_text(f"{TEAM_AGENTS}\n")
    (home / "config.toml").write_text(TEAM_CONFIG)
    return home


def work_folder(tmp: Path) -> Path:
    work = tmp / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "notes.txt").write_text("hello\n")
    (work / "AGENTS.md").write_text(f"{WORK_AGENTS}\n")
    return work


Heard = list[tuple[str, dict[str, Any]]]


@contextmanager
def heard(monkeypatch: pytest.MonkeyPatch) -> Iterator[Heard]:
    """What each client tells Kimi over ACP — the process it starts (command, environment,
    folder), ``initialize``, the session it opens, each prompt — in order."""
    said: Heard = []
    spawn = acp.spawn_agent_process

    def spawned(client: Any, *command: str, **options: Any) -> Any:
        said.append(("spawn", {"command": list(command), **options}))
        return spawn(client, *command, **options)

    monkeypatch.setattr(acp, "spawn_agent_process", spawned)
    connection = ClientSideConnection
    for name in ("initialize", "new_session", "resume_session", "load_session", "prompt"):
        method = getattr(connection, name)

        def kept(
            self: Any, *args: Any, _name: str = name, _method: Any = method, **kwargs: Any
        ) -> Any:
            said.append((_name, kwargs))
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(connection, name, kept)
    yield said


def of(said: Heard, name: str) -> list[dict[str, Any]]:
    return [kw for n, kw in said if n == name]


async def alone(
    endpoint: PlannedEndpoint,
    home: Path,
    work: Path,
    turns: tuple[str, ...],
    own: str | None,
    *,
    resumed: bool = False,
    env: dict[str, str] | None = None,
) -> None:
    """Kimi run by an ACP client of the team's own: one process, a prompt per turn — or
    (``resumed``) a process a turn, the session resumed, as the harness runs Kimi; ``own``
    the team's MCP server's address (its environment too), or none."""
    assert KIMI_BIN is not None
    environ = {**os.environ, **kimi_env(endpoint, home), **(TEAM_ENV if own else {}), **(env or {})}
    servers: list[Any] = []
    if own:
        given = notes(own)
        headers = [HttpHeader(**h) for h in given["headers"]]
        servers = [
            HttpMcpServer(name=given["name"], url=given["url"], headers=headers, type="http")
        ]
    session: str | None = None
    client: Any = Client()  # the SDK's protocol, by its methods
    for at in range(len(turns)) if resumed else [0]:
        async with acp.spawn_agent_process(client, KIMI_BIN, "acp", env=environ, cwd=str(work)) as (
            conn,
            _,
        ):
            await conn.initialize(protocol_version=PROTOCOL_VERSION)
            if session is None:
                session = (await conn.new_session(cwd=str(work), mcp_servers=servers)).session_id
            else:
                await conn.resume_session(session_id=session, cwd=str(work), mcp_servers=servers)
            for said in turns[at : at + 1] if resumed else turns:
                await conn.prompt(session_id=session, prompt=[text_block(said)])


async def wrapped(
    harness: Harness,
    endpoint: PlannedEndpoint,
    home: Path,
    work: Path,
    turns: tuple[str, ...],
    *,
    own: str | None,
) -> list[Any]:
    """The same Kimi wrapped: a run per turn, one conversation."""
    env = {**kimi_env(endpoint, home), **(TEAM_ENV if own else {})}
    target = kimi(env=env, cwd=str(work), mcp_servers=[notes(own)] if own else [])
    agent = harness.wrap(target, id="store")
    return [await agent.run(said, user="ada", thread="t1") for said in turns]


def notes_of(said: Heard) -> list[str]:
    """The harness's prompt blocks: every block of each prompt but its last, the user's words."""
    return [text_of([b.model_dump()]) for kw in of(said, "prompt") for b in kw["prompt"][:-1]]


#: How long Kimi says a call took, at the head of its result.
WALL_TIME: Final = re.compile(r"Wall time: [0-9.]+ seconds")


def plain(value: Any, tmp: Path) -> str:
    """``value`` as JSON with the test's folders, Kimi homes and sessions each made one, and
    the time Kimi says a call took (its ``Wall time``: 2.8 says it at the head of each result of
    its shell's and of an MCP server's tools) made one."""
    text = WALL_TIME.sub("Wall time: <seconds>", json.dumps(value, sort_keys=True))
    text = re.sub(re.escape(str(tmp)) + r"/data/trellis/kimi/u_[0-9a-f]+", "<home>", text)
    text = text.replace(f"{tmp}/alone-home", "<home>").replace(f"{tmp}/team-home", "<home>")
    text = text.replace(str(tmp), "<tmp>")
    return re.sub(r"session_[0-9a-f-]{36}", "<session>", text)


def theirs(body: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    """``body``'s stored conversation with the harness's prompt blocks (``notes``) taken out (a
    user message left one text, as Kimi stores a prompt of one text block): its messages in
    order, but Kimi's own reminders (a user message of ``<system-reminder>`` alone) apart and
    sorted, and its project's reminder apart again. When Kimi binds the session to its folder
    (2.6 does once the session is open; 2.8 opens it bound, and adds no reminder), it
    reads the folder's ``AGENTS.md`` files in the background (``probeProjectContext``, not
    awaited) and adds that reminder when the read ends: at once if its agent loop is idle,
    else at the loop's next quiet point (``flushReminders``) — before the first model request
    or after the first tool result, as it happens; once added it is stored like any other."""
    said, reminders, project = [], [], []
    for message in body.get("messages") or ():
        content = message.get("content")
        if isinstance(content, list):
            content = [
                p for p in content if not (p.get("type") == "text" and p.get("text") in notes)
            ]
            if len(content) == 1 and content[0].get("type") == "text":
                content = content[0]["text"]
        if message.get("role") == "user" and REMINDER.fullmatch(text_of(content).strip()):
            for one in ONE_REMINDER.findall(text_of(content)):
                (project if one.startswith(PROJECT) else reminders).append(one)
        else:
            said.append({**message, "content": content})
    return {"said": said, "reminders": sorted(reminders), "project": project}


def tools_of(body: dict[str, Any]) -> dict[str, str]:
    """``body``'s tools, each as JSON with the harness's tools left out of Kimi's sub-agents'
    lists in its ``Agent`` tool (where Kimi names an MCP server's tools)."""
    ours = re.compile(rf"mcp__{SERVER}__\w+, ")
    return {
        t["function"]["name"]: ours.sub("", json.dumps(t, sort_keys=True))
        for t in body.get("tools") or ()
    }


@pytest.fixture
def homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The team's Kimi home and the working folder; the process's own home and data folder the
    test's (where the harness makes the run's Kimi home)."""
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return team_home(tmp_path), work_folder(tmp_path)


@pytest.fixture(params=[False, True], ids=["bare", "team"])
def own(request: pytest.FixtureRequest) -> str | None:
    """The team's MCP server's address (and its environment), or none."""
    return request.getfixturevalue("http_server") if request.param else None


async def test_what_kimi_is_told_is_listed(
    harness: Harness, homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, own: str | None
) -> None:
    """On every turn, what the harness tells Kimi differs from what the team's client tells it
    only by the allow-list, and everything of the team's is kept."""
    home, work = homes
    with heard(monkeypatch) as said:
        endpoint = PlannedEndpoint([])
        async with endpoint.serving():
            await alone(endpoint, home, work, TURNS[:1], own)
            mark = len(said)
            await wrapped(harness, endpoint, home, work, TURNS[:2], own=own)
    mine, sent = said[:mark], said[mark:]
    [given] = of(mine, "spawn")
    assert len(of(sent, "spawn")) == 2

    for spawn in of(sent, "spawn"):
        env, team = spawn["env"], given["env"]
        assert spawn["command"][1:] == given["command"][1:] and spawn["cwd"] == given["cwd"]
        assert set(env) - set(team) <= ADDED_ENV
        assert {k: env[k] for k in FORCED_ENV} == FORCED_ENV
        assert {k: env[k] for k in team if k not in FORCED_ENV and k != HOME_ENV} == {
            k: v for k, v in team.items() if k not in FORCED_ENV and k != HOME_ENV
        }
        run = Path(env[HOME_ENV])
        assert run != Path(team[HOME_ENV])
        for name in LINKED:
            if (home / name).exists():
                assert (run / name).resolve() == (home / name).resolve(), name
        config = (run / "config.toml").read_text()
        assert config.startswith(TEAM_CONFIG)
        added = tomllib.loads(config[len(TEAM_CONFIG) :])
        assert set(added) <= ADDED_CONFIG
        assert added["tools"] == {"disabled": OFF}
        assert {rule["decision"] for rule in added["permission"]["rules"]} == {"ask"}
    for init in of(sent, "initialize"):
        assert init == {"protocol_version": PROTOCOL_VERSION, "client_capabilities": FORMS}
    [opened] = of(mine, "new_session")
    for session in [*of(sent, "new_session"), *of(sent, "resume_session")]:
        servers = session["mcp_servers"]
        assert session["cwd"] == opened["cwd"]
        assert servers[: len(opened["mcp_servers"])] == opened["mcp_servers"]
        assert [s.name for s in servers[len(opened["mcp_servers"]) :]] == [SERVER]
    prompts = [[text_of([b.model_dump()]) for b in p["prompt"]] for p in of(sent, "prompt")]
    for blocks, said_by_user in zip(prompts, TURNS[:2], strict=True):
        assert blocks[-1] == said_by_user
        # the user's words never start a prompt (a ``/`` there is a command of Kimi's)
        assert blocks[0] == DELIVERS_HERE or blocks[0].startswith(MARKED_HEADS)
        assert len(blocks) <= 3  # the outputs/ note, the per-turn note, the user's words
    # the outputs/ note told once, with the session's first prompt: each later one has a note
    assert [DELIVERS_HERE in blocks for blocks in prompts] == [True, False]


async def test_requests_are_kimis_own_with_listed_additions(
    harness: Harness,
    homes: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    own: str | None,
) -> None:
    """Kimi's own requests are the same alone and wrapped, over a turn of its ``Bash`` and two
    more, but for the listed additions: the harness's tools, and its prompt blocks."""
    home, work = homes
    plan = CALLS
    # the listed changes made by the team alone: its schedule tools off, a process a turn
    mine = tmp_path / "alone-home"
    shutil.copytree(home, mine)
    (mine / "config.toml").write_text(f"{TEAM_CONFIG}\n[tools]\ndisabled = {json.dumps(OFF)}\n")
    with heard(monkeypatch) as said:
        their_end, alone_end = PlannedEndpoint(plan), PlannedEndpoint(plan)
        async with their_end.serving():
            done = await wrapped(harness, their_end, home, work, TURNS, own=own)
        notes = notes_of(said)
        async with alone_end.serving():
            await alone(alone_end, mine, work, TURNS, own, resumed=True, env=FORCED_ENV)

    assert [d.status for d in done] == [RunStatus.SUCCESS] * len(TURNS)
    assert len(their_end.requests) == len(alone_end.requests) == len(TURNS) + len(plan)
    projects: list[tuple[list[str], list[str]]] = []
    for kimis, ours in zip(alone_end.requests, their_end.requests, strict=True):
        added = set(tools_of(ours)) - set(tools_of(kimis))
        assert added and all(name.startswith(f"mcp__{SERVER}__") for name in added)
        assert plain(
            {n: t for n, t in tools_of(ours).items() if n not in added}, tmp_path
        ) == plain(tools_of(kimis), tmp_path)
        told, own_told = theirs(ours, notes), theirs(kimis, [])
        projects.append((told.pop("project"), own_told.pop("project")))
        assert plain(told, tmp_path) == plain(own_told, tmp_path)
        for key in set(kimis) - {"messages", "tools"}:
            assert plain(ours[key], tmp_path) == plain(kimis[key], tmp_path), key
    # Kimi's project reminder (a pointer to the AGENTS.md files it read: 2.6 adds one when it
    # binds the session's folder, 2.8 opens the session bound to it and adds none), wherever
    # its own timing put it: said at most once, kept from then on, and the same alone and
    # wrapped. What the files say is in its system prompt, alone and wrapped, either way.
    for side in zip(*projects, strict=True):
        assert len(side[-1]) <= 1
        assert all(not said or said == side[-1] for said in side)
        assert [bool(said) for said in side] == sorted(bool(said) for said in side)
    assert plain(projects[-1][0], tmp_path) == plain(projects[-1][1], tmp_path)
    for body in [*alone_end.requests, *their_end.requests]:
        system = body["messages"][0]
        assert system["role"] == "system"
        assert all(said in text_of(system["content"]) for said in (TEAM_AGENTS, WORK_AGENTS))


def stored(body: dict[str, Any]) -> str:
    return "\n".join(text_of(m.get("content")) for m in body.get("messages") or ())


async def test_a_note_line_is_stored_once(
    harness: Harness, homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi stores each prompt block as the user's words (and keeps them word for word through
    its compaction up to 20,000 tokens of them), so a line of the note told again is in every
    later request as many times as it was told: each line the note says is told once, and the
    lines that mark a note off (``history.NOTED_WITH``) once with each prompt that gives one."""
    home, work = homes
    with heard(monkeypatch) as said:
        endpoint = PlannedEndpoint([])
        async with endpoint.serving():
            await wrapped(harness, endpoint, home, work, TURNS, own=None)
    text = stored(endpoint.requests[-1])
    notes = notes_of(said)
    marks = {line for line in NOTED_WITH.format(context="").splitlines() if line.strip()}
    noted = sum(note.startswith(MARKED_HEADS) for note in notes)
    lines = {line.strip() for note in notes for line in note.splitlines() if line.strip()}
    counted = {line: text.count(line) for line in lines}
    assert noted == len(TURNS) and len(counted) > len(marks)
    assert counted == {line: noted if line in marks else 1 for line in lines}


async def test_a_turn_of_kimis_own_calls_is_not_said_to_have_none(
    harness: Harness, homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn whose one call was Kimi's own ``Bash`` is not listed with "no tool calls" in the
    next turn's note."""
    home, work = homes
    with heard(monkeypatch) as said:
        endpoint = PlannedEndpoint(CALLS)
        async with endpoint.serving():
            done = await wrapped(harness, endpoint, home, work, TURNS[:2], own=None)
    assert [d.status for d in done] == [RunStatus.SUCCESS] * 2
    assert any(m.get("role") == "tool" for m in endpoint.requests[-1]["messages"])
    assert [line for line in notes_of(said)[-1].splitlines() if "no tool calls" in line] == []
