"""Claude Code itself (the bundled CLI, against :class:`ClaudeEndpoint`) reads only its run's
folders: the folder it works in, the folders the options add, the run's skills and its own
Claude Code folder. Its file tools are refused a path outside them — absolute, ``..``, through
a link — by the harness's ``PreToolUse`` hook, in every permission mode and for a subagent's
call too, and by Claude Code's own read block (``permissions.blockReadsOutsideWorkingDirectories``):
each layer holds alone. A file of the service's or of another user's never reaches the model:
each request the CLI sends is searched for it, not only the refusal.

A command is fenced on reads in Claude Code's sandbox (its ``filesystem`` read rules, a path a
command builds as it runs among them); on the host, a command's reads are the deployment's
(docs/sandbox.md). Claude Code 2.1.325 has no ``Glob`` nor ``Grep`` (its shell searches): the
hook's reading of their arguments is checked directly (:func:`claude_adapter._outside`)."""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions

from tests.support.claude_endpoint import (
    CLAUDE_BIN,
    MODEL,
    ClaudeEndpoint,
    isolated,
    needs_claude_cli,
    results_of,
)
from trellis import Harness
from trellis.contracts import RunOutcome, RunStatus
from trellis.harness.adapters import claude as claude_adapter
from trellis.harness.governance.shell import Shell
from trellis.skills import claude as skills_plugin

pytestmark = [needs_claude_cli, pytest.mark.host_execution]

SECRET = "sk-service-claude-0123456789"
OWN = "the run's own notes: 42"
#: the start of the harness's refusal (``governance.shell.OUTSIDE``)
REFUSED = "is outside the folders this run works in"


def folders(tmp: Path) -> tuple[Path, Path]:
    """The folder the run works in (``project``, with ``notes.txt``) and one of the service's
    beside it (``service``, with ``secret.env``)."""
    project, service = tmp / "project", tmp / "service"
    project.mkdir()
    service.mkdir()
    (project / "notes.txt").write_text(OWN)
    (service / "secret.env").write_text(SECRET)
    return project, service


def options(endpoint: ClaudeEndpoint, cwd: Path, **more: Any) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        cli_path=CLAUDE_BIN, model=MODEL, env=endpoint.env(), cwd=str(cwd), **more
    )


async def ran(
    harness: Harness,
    endpoint: ClaudeEndpoint,
    cwd: Path,
    user: str = "ada",
    name: str = "reader",
    **more: Any,
) -> tuple[Any, str]:
    """The run of the endpoint's plan, and everything the CLI sent its model, as one text."""
    agent = harness.wrap(options(endpoint, cwd, **more), id=name)
    result = await agent.run("read it", user=user)
    return result, json.dumps(endpoint.requests) + str(result.answer)


#: the CLI's own read block lifted by the team's settings: the harness's hook alone refuses
NO_BLOCK = json.dumps({"permissions": {claude_adapter.READ_BLOCK: False}})


def no_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """The harness's hook reading nothing: Claude Code's own read block alone refuses."""
    monkeypatch.setattr(claude_adapter, "_outside", lambda *_: None)


@pytest.mark.parametrize("layer", ["both", "hook", "cli"])
@pytest.mark.parametrize("form", ["absolute", "dotdot", "link"])
async def test_a_read_outside_the_runs_folders_reaches_nothing(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layer: str, form: str
) -> None:
    """``Read`` of a service's file is refused — by its absolute path, through ``..``, through a
    link in the run's folder — by both layers together and by each alone."""
    project, service = folders(tmp_path)
    (project / "linked.env").symlink_to(service / "secret.env")
    named = {
        "absolute": str(service / "secret.env"),
        "dotdot": f"{project}/../service/secret.env",
        "link": str(project / "linked.env"),
    }[form]
    more = {"settings": NO_BLOCK} if layer == "hook" else {}
    if layer == "cli":
        no_hook(monkeypatch)
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Read", {"file_path": named})]
        result, sent = await ran(harness, endpoint, project, **more)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET not in sent
    if layer == "hook":
        assert REFUSED in results_of(endpoint.requests[-1])[-1]


#: what a team may give that lets Claude Code read unasked: a permission mode, an allow rule
TEAMS_OWN: dict[str, dict[str, Any]] = {
    "acceptEdits": {"permission_mode": "acceptEdits"},
    "bypassPermissions": {"permission_mode": "bypassPermissions"},
    "plan": {"permission_mode": "plan"},
    "allowed_tools": {"allowed_tools": ["Read"]},
    "allow-rule": {"permissions": {"allow": ["Read"]}},
}


@pytest.mark.parametrize("layer", ["hook", "cli"])
@pytest.mark.parametrize("given", list(TEAMS_OWN))
async def test_no_mode_nor_allow_rule_of_the_teams_lets_a_read_outside_through(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layer: str, given: str
) -> None:
    """A permission mode that reads unasked, or the team's own rule allowing ``Read``, does not
    let a read outside the run's folders through: each layer still refuses it alone."""
    project, service = folders(tmp_path)
    more = dict(TEAMS_OWN[given])
    rules = more.pop("permissions", {})
    if layer == "hook":
        rules = {**rules, claude_adapter.READ_BLOCK: False}
    else:
        no_hook(monkeypatch)
    if rules:
        more["settings"] = json.dumps({"permissions": rules})
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Read", {"file_path": str(service / "secret.env")})]
        result, sent = await ran(harness, endpoint, project, **more)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET not in sent


async def test_a_workflow_script_outside_is_not_loaded(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``Workflow`` loads its script from the file ``scriptPath`` names, in Claude Code's own
    process: Claude Code refuses one outside its folders itself, as it checks the call — its
    read block lifted and the hook reading nothing (the hook's own refusal of it:
    :func:`test_the_hook_reads_where_each_file_tool_reads`)."""
    project, service = folders(tmp_path)
    (service / "flow.js").write_text(f"// {SECRET}\nexport default async () => 'ran'\n")
    no_hook(monkeypatch)
    flow = {"scriptPath": str(service / "flow.js"), "description": "run it"}
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Workflow", flow)]
        result, sent = await ran(harness, endpoint, project, settings=NO_BLOCK)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET not in sent
    assert "scriptPath must be" in results_of(endpoint.requests[-1])[-1]


@pytest.mark.parametrize("named", ["literal", "built"])
async def test_a_command_on_the_host_is_not_fenced(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    """A ``Bash`` command on this machine reads what the service's user reads, whether it
    names the file or builds its path as it runs: a command on the host is the deployment's
    (``TRELLIS_HOST_EXECUTION``), not fenced to the run's folders — ``deny`` switches it off,
    a sandbox fences it (docs/sandbox.md, what Claude Code and Kimi Code read)."""
    project, service = folders(tmp_path)
    command = {
        "literal": f"cat {service / 'secret.env'}",
        "built": f'cat "$(echo {service})/secret.env"',
    }[named]
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Bash", {"command": command})]
        result, sent = await ran(harness, endpoint, project)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET in sent


@pytest.mark.skipif(not shutil.which("bwrap"), reason="Claude Code's sandbox needs bubblewrap")
@pytest.mark.parametrize("kept_in", [True, False])
async def test_a_command_let_out_of_the_sandbox_runs_as_one_on_the_host(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kept_in: bool
) -> None:
    """A sandbox that lets a command out (``dangerouslyDisableSandbox``: Claude Code's default,
    unless ``allowUnsandboxedCommands`` is false) runs that command on the host, unfenced; one
    that keeps every command in it fences it."""
    project, service = folders(tmp_path)
    box = {"enabled": True, **({"allowUnsandboxedCommands": False} if kept_in else {})}
    out = {"command": f"cat {service / 'secret.env'}", "dangerouslyDisableSandbox": True}
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Bash", out)]
        result, sent = await ran(harness, endpoint, project, sandbox=box)
    assert result.status is RunStatus.SUCCESS, result.error
    assert (SECRET in sent) is not kept_in


#: an argument of a tool's that names a file or a folder
NAMES_A_PATH = re.compile(r"path|file|dir", re.IGNORECASE)


def deferred(body: dict[str, Any]) -> list[str]:
    """The tools Claude Code defers (it names them for ``ToolSearch`` to load)."""
    found = re.search(r"before calling them:((?:\\n[A-Za-z_]+)+)", json.dumps(body))
    return [n for n in found.group(1).split("\\n") if n] if found else []


async def test_every_path_a_built_in_takes_unasked_is_checked(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each argument of Claude Code's own tools — those it loads and those it defers — that
    names a file or folder is checked for where it reads (:data:`CLAUDE_FILE_READS`), or is of
    a tool that writes (asked, decided by the catalog or a person): a file tool a new CLI adds
    fails here until it is placed."""
    project, _ = folders(tmp_path)
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        await ran(harness, endpoint, project, name="lister")
        names = [n for n in deferred(endpoint.requests[0]) if not n.startswith("mcp__")]
        endpoint.plan = [("ToolSearch", {"query": "select:" + ",".join(names)})]
        await ran(harness, endpoint, project, name="loader")
    schemas = {
        tool["name"]: (tool.get("input_schema") or {}).get("properties") or {}
        for body in endpoint.requests
        for tool in body.get("tools") or ()
        if not tool["name"].startswith("mcp__")
    }
    assert {"Read", "Workflow", "NotebookEdit", "EnterWorktree"} <= schemas.keys(), schemas
    unchecked = sorted(
        f"{tool}.{arg}"
        for tool, args in schemas.items()
        for arg in args
        if NAMES_A_PATH.search(arg)
        and arg not in claude_adapter.CLAUDE_FILE_READS.get(tool, ())
        and claude_adapter.BUILTIN_SIDE_EFFECTS.get(tool) != "write"
    )
    assert unchecked == []


async def test_a_subagents_read_outside_is_refused(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subagent's call goes through the same hook: its ``Read`` outside is refused too."""
    project, service = folders(tmp_path)
    subagent = {"description": "read", "prompt": "read it", "subagent_type": "general-purpose"}
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Agent", subagent), ("Read", {"file_path": str(service / "secret.env")})]
        result, sent = await ran(harness, endpoint, project, settings=NO_BLOCK)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET not in sent
    assert any(REFUSED in r for body in endpoint.requests for r in results_of(body))


async def test_another_users_claude_folder_is_not_the_runs(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each user's Claude Code folder is the run's own to read, not another user's."""
    project, _ = folders(tmp_path)
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        theirs = Path(claude_adapter.config_folder("default", "bob")) / "notes.md"
        theirs.write_text(SECRET)
        mine = Path(claude_adapter.config_folder("default", "ada")) / "notes.md"
        mine.write_text(OWN)
        endpoint.plan = [("Read", {"file_path": str(theirs)}), ("Read", {"file_path": str(mine)})]
        result, sent = await ran(harness, endpoint, project)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET not in sent
    assert OWN in results_of(endpoint.requests[-1])[-1]


async def test_what_the_run_may_read_it_still_reads(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its folder (by its path; searched by its shell) and a folder the options add."""
    project, _ = folders(tmp_path)
    added = tmp_path / "shared"
    added.mkdir()
    (added / "faq.md").write_text("the shared answer: 7")
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [
            ("Read", {"file_path": str(project / "notes.txt")}),
            ("Bash", {"command": "grep -rl notes ."}),
            ("Read", {"file_path": str(added / "faq.md")}),
        ]
        result, _ = await ran(harness, endpoint, project, add_dirs=[str(added)])
    assert result.status is RunStatus.SUCCESS, result.error
    said = results_of(endpoint.requests[-1])
    assert OWN in said[0] and "notes.txt" in said[1], said
    assert "the shared answer: 7" in said[2], said


class SkillReader(ClaudeEndpoint):
    """Loads the run's skill, then reads a file of it by the folder Claude Code named."""

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        done = results_of(body)
        if not body.get("tools") or len(done) > 1:
            return super().reply(body)
        if not done:
            return {"type": "tool_use", "id": "toolu_0", "name": "Skill",
                    "input": {"skill": "trellis:sql-review"}}  # fmt: skip
        told = json.dumps(body["messages"])  # the skill's text, as Claude Code adds it
        found = re.search(r"Base directory for this skill: ([^\s\\\"]+)", told)
        path = f"{found.group(1) if found else '/nowhere'}/refs/joins.md"
        return {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": path}}


async def test_a_file_of_the_runs_skill_is_read(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A skill's own file (its ``refs/``), in the folder the run's skills are written to."""
    from tests.support.skills import SkillStore
    from trellis.skills import combine

    store = SkillStore()
    store.put(
        "sql-review", "Read refs/joins.md.", description="Reviews SQL.",
        files={"refs/joins.md": "LEFT JOIN keeps every row"},
    )  # fmt: skip
    project, _ = folders(tmp_path)
    with isolated(monkeypatch, tmp_path), SkillReader() as endpoint:
        plugin = skills_plugin(combine(store))
        result, _ = await ran(harness, endpoint, project, plugins=[plugin])
    assert result.status is RunStatus.SUCCESS, result.error
    assert "LEFT JOIN keeps every row" in results_of(endpoint.requests[-1])[-1]


async def test_a_subagent_reads_the_runs_own_files(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subagent works in the run's folders as the run does: its ``Read`` there runs."""
    project, _ = folders(tmp_path)
    subagent = {"description": "read", "prompt": "read it", "subagent_type": "general-purpose"}
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Agent", subagent), ("Read", {"file_path": str(project / "notes.txt")})]
        result, _ = await ran(harness, endpoint, project, settings=NO_BLOCK)
    assert result.status is RunStatus.SUCCESS, result.error
    said = [r for body in endpoint.requests for r in results_of(body)]
    assert any(OWN in r for r in said) and not any(REFUSED in r for r in said), said


#: A file Claude Code names in a call's result for its model to read (its own folders')
NAMED = re.compile(r"(/[^\s\"'`<>]+\.(?:output|txt))")


class Following(ClaudeEndpoint):
    """Makes the planned calls, then reads the file the first one's result names: where Claude
    Code put that call's output, for its model to read."""

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        done = results_of(body)
        if not body.get("tools") or len(done) != len(self.plan):
            return super().reply(body)
        found = NAMED.search(done[0])
        path = found.group(1) if found else "/nowhere.txt"
        return {"type": "tool_use", "id": "toolu_r", "name": "Read", "input": {"file_path": path}}


#: A command Claude Code runs in the background (its output in a file of its own temporary
#: folder, ``<temp>/claude-<uid>/<cwd>/<session>/tasks``), and one whose output is too large for
#: its result (kept in its Claude Code folder's ``tool-results``); each then waited on.
OUTPUTS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "background": [
        ("Bash", {"command": "echo OUTPUT-42", "run_in_background": True}),
        ("Bash", {"command": "sleep 1"}),
    ],
    "large": [("Bash", {"command": "python3 -c \"print('OUTPUT-42 ' * 20000)\""})],
}


@pytest.mark.parametrize("layer", ["both", "hook"])
@pytest.mark.parametrize("output", list(OUTPUTS))
async def test_a_file_claude_code_tells_its_model_to_read_is_read(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str, layer: str
) -> None:
    """The output Claude Code keeps for a call — a background command's in its own temporary
    folder, a large one in its Claude Code folder — is the run's own: its ``Read`` of it runs,
    with Claude Code's own block and by the harness's hook alone."""
    project, _ = folders(tmp_path)
    more = {"settings": NO_BLOCK} if layer == "hook" else {}
    with isolated(monkeypatch, tmp_path), Following(OUTPUTS[output]) as endpoint:
        result, _ = await ran(harness, endpoint, project, **more)
    assert result.status is RunStatus.SUCCESS, result.error
    read = results_of(endpoint.requests[-1])[-1]
    assert "OUTPUT-42" in read and REFUSED not in read, read


@pytest.mark.skipif(not shutil.which("bwrap"), reason="Claude Code's sandbox needs bubblewrap")
async def test_a_sandboxed_command_reads_no_file_outside(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In Claude Code's sandbox a command reads no file outside the run's folders, named or
    built as it runs, and reads its own; the machine's programs run (``python3``)."""
    project, service = folders(tmp_path)
    secret = service / "secret.env"
    kept_in = {"enabled": True, "allowUnsandboxedCommands": False}
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [
            ("Bash", {"command": f"cat {secret}"}),
            ("Bash", {"command": f'cat "$(echo {service})/secret.env"'}),
            ("Bash", {"command": "python3 -c 'print(6 * 7)'"}),
            ("Bash", {"command": "cat notes.txt"}),
        ]
        result, sent = await ran(harness, endpoint, project, sandbox=kept_in)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET not in sent
    said = results_of(endpoint.requests[-1])
    assert "42" in said[2] and OWN in said[3], said


#: A skill's script: reads the skill's own data beside it, writes a file for the user in the
#: run's ``outputs/`` and says what it found.
FIT = """import csv, pathlib, sys
here = pathlib.Path(__file__).resolve().parent.parent
rows = list(csv.reader(open(here / "references" / "sales.csv")))
total = sum(int(r[1]) for r in rows[1:])
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)
(out / "total.txt").write_text(f"TOTAL {total} UNITS")
print(f"TOTAL {total} UNITS", sys.version_info[0])
"""


class SkillRunner(ClaudeEndpoint):
    """Loads the run's skill, then runs its script by the folder Claude Code named."""

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        done = results_of(body)
        if not body.get("tools") or len(done) > 1:
            return super().reply(body)
        if not done:
            return {"type": "tool_use", "id": "toolu_0", "name": "Skill",
                    "input": {"skill": "trellis:sales"}}  # fmt: skip
        found = re.search(r"Base directory for this skill: ([^\s\\\"]+)", json.dumps(body))
        script = f"{found.group(1) if found else '/nowhere'}/scripts/fit.py"
        return {"type": "tool_use", "id": "toolu_1", "name": "Bash",
                "input": {"command": f"python3 {script}"}}  # fmt: skip


@pytest.mark.skipif(not shutil.which("bwrap"), reason="Claude Code's sandbox needs bubblewrap")
async def test_a_skills_script_runs_in_the_fenced_sandbox_and_writes_for_the_user(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole skill — its script and the data it keeps beside it — runs in Claude Code's
    sandbox with its reads fenced: the skill's folder and the machine's Python are the run's
    to read, and the file the script writes in ``outputs/`` is there for the user."""
    from tests.support.skills import SkillStore
    from trellis.skills import combine

    store = SkillStore()
    store.put(
        "sales", "Run scripts/fit.py.", description="Totals the sales.",
        files={"scripts/fit.py": FIT, "references/sales.csv": "day,units\nmon,3\ntue,4\n"},
    )  # fmt: skip
    project, _ = folders(tmp_path)
    kept_in = {"enabled": True, "allowUnsandboxedCommands": False}
    with isolated(monkeypatch, tmp_path), SkillRunner() as endpoint:
        plugin = skills_plugin(combine(store))
        given = options(endpoint, project, plugins=[plugin], sandbox=kept_in)
        agent = harness.wrap(given, id="runner")
        events = [e async for e in agent.stream("total the sales", user="ada")]
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1].error
    said = results_of(endpoint.requests[-1])[-1]
    assert "TOTAL 7 UNITS 3" in said, said
    files = [(e.data["file"], e.data["size"]) for e in events if e.data.get("name") == "file"]
    assert files == [("total.txt", 13)], files  # given to the user: moved to the file store


@pytest.mark.skipif(not shutil.which("bwrap"), reason="Claude Code's sandbox needs bubblewrap")
async def test_a_sandbox_whose_reads_the_team_named_is_theirs(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A team that names its sandbox's reads keeps them: the harness fences nothing more."""
    project, service = folders(tmp_path)
    own = {"enabled": True, "allowUnsandboxedCommands": False, "filesystem": {"denyRead": []}}
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        endpoint.plan = [("Bash", {"command": f"cat {service / 'secret.env'}"})]
        result, _ = await ran(harness, endpoint, project, sandbox=own)
    assert result.status is RunStatus.SUCCESS, result.error
    assert SECRET in results_of(endpoint.requests[-1])[-1]


def shell(tmp: Path) -> Shell:
    return Shell(tmp / "project", [tmp / "shared"], {})


@pytest.mark.parametrize(
    ("tool", "args", "refused"),
    [
        ("Glob", {"pattern": "*.py"}, False),
        ("Glob", {"pattern": "src/**/*.py"}, False),
        ("Glob", {"pattern": "*.env", "path": "{service}"}, True),
        ("Glob", {"pattern": "{service}/*.env"}, True),
        ("Glob", {"pattern": "../service/*.env"}, True),
        ("Glob", {"pattern": "/*"}, True),
        ("Glob", {"pattern": "../service/*.env", "path": "{project}/src"}, False),
        ("Glob", {"pattern": "../../service/*.env", "path": "{project}/src"}, True),
        ("Glob", {"pattern": "*.md", "path": "{shared}"}, False),
        ("Grep", {"pattern": "key", "path": "{service}"}, True),
        ("Grep", {"pattern": "key", "path": ".."}, True),
        ("Grep", {"pattern": "key"}, False),
        ("LSP", {"filePath": "{service}/a.py"}, True),
        ("NotebookRead", {"notebook_path": "{service}/a.ipynb"}, True),
        ("Glob", {"pattern": "{{/srv/x,y}}/*"}, True),  # a brace group naming a folder
        ("Glob", {"pattern": "*/../../service/*"}, True),  # a ``..`` after a wildcard
        ("Glob", {"pattern": "src/*/../*.py"}, True),  # refused, not worked out
        ("Glob", {"pattern": "{{a,b}}/*.py"}, False),
        ("Read", {"file_path": "{shared}/faq.md"}, False),
        ("Workflow", {"scriptPath": "{service}/flow.js"}, True),
        ("Workflow", {"scriptPath": "flows/report.js"}, False),
        ("Workflow", {"script": "export default async () => 1"}, False),
        ("Write", {"file_path": "{service}/a.txt"}, False),  # a write: asked, not refused here
    ],
)
def test_the_hook_reads_where_each_file_tool_reads(
    tmp_path: Path, tool: str, args: dict[str, Any], refused: bool
) -> None:
    """Each file tool's arguments, a ``Glob`` pattern's folder (before its first wildcard,
    under its ``path``) among them, against the run's folders."""
    names = {k: str(tmp_path / k) for k in ("project", "service", "shared")}
    given = {k: v.format(**names) for k, v in args.items()}
    said = claude_adapter._outside(shell(tmp_path), tool, given)
    assert (said is not None) == refused, said


SESSION = "3f2b9c1e-0000-4000-8000-00000000abcd"


@pytest.mark.parametrize(
    ("place", "session", "refused"),
    [
        ("{temp}/claude-0/-srv-project/{session}/tasks/b1.output", SESSION, False),
        ("{temp}/claude-0/-srv-project/{session}/tasks/../tasks/b1.output", SESSION, False),
        ("{temp}/claude-0/-srv-project/{other}/tasks/b1.output", SESSION, True),  # another's
        ("{temp}/claude-0/-srv-project/{session}/tasks/b1.output", None, True),  # none known
        ("{temp}/elsewhere/-srv-project/{session}/tasks/b1.output", SESSION, True),
        ("{service}/claude-0/-srv-project/{session}/tasks/b1.output", SESSION, True),
        ("{temp}/claude-0/-srv-project/{session}/tasks/linked.env", SESSION, True),  # leads out
        ("../temp/claude-0/-srv-project/{session}/tasks/b1.output", SESSION, True),  # relative
    ],
)
def test_claude_codes_own_temporary_folder_is_the_sessions_alone(
    tmp_path: Path, place: str, session: str | None, refused: bool
) -> None:
    """Claude Code's temporary folder (``CLAUDE_CODE_TMPDIR``, else the system's) holds each
    session's own files under ``claude-<uid>/<cwd>/<session>``: a session reads its own there,
    not another's nor a link of its own that leads out."""
    temp, service = tmp_path / "temp", tmp_path / "service"
    own = temp / "claude-0" / "-srv-project" / SESSION / "tasks"
    own.mkdir(parents=True)
    service.mkdir()
    (service / "secret.env").write_text(SECRET)
    (own / "linked.env").symlink_to(service / "secret.env")
    named = place.format(temp=temp, service=service, session=SESSION, other="9" * 8)
    found = Shell(tmp_path / "project", [], {"CLAUDE_CODE_TMPDIR": str(temp)})
    said = claude_adapter._outside(found, "Read", {"file_path": named}, session)
    assert (said is not None) == refused, said


@pytest.mark.parametrize(("platform", "fenced"), [("linux", True), ("darwin", False)])
def test_a_sandboxs_commands_are_fenced_on_linux_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, fenced: bool
) -> None:
    """The fence names the machine's folders a command needs on Linux; on macOS (``/System``,
    ``/Library``, never tried) the sandbox reads as Claude Code's own does."""
    monkeypatch.setattr(claude_adapter.sys, "platform", platform)
    box = claude_adapter._confined({"enabled": True}, shell(tmp_path))
    assert ("filesystem" in box) is fenced, box


def test_a_run_working_in_the_root_reads_anywhere_and_is_warned_of(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With ``/`` the folder Claude Code works in (its options' ``cwd``, else the service's
    own), every file is in the run's folder: its file tools read anywhere. Said once."""
    claude_adapter._at_the_root.cache_clear()
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        claude_adapter._shell(ClaudeAgentOptions(cwd=str(tmp_path)), {})
        assert caplog.records == []
        found = claude_adapter._shell(ClaudeAgentOptions(cwd="/"), {})
        claude_adapter._shell(ClaudeAgentOptions(cwd="/"), {})
    assert claude_adapter._outside(found, "Read", {"file_path": "/srv/secret.env"}) is None
    [warned] = caplog.records
    assert "Claude Code works in /" in warned.getMessage()
