"""The told-path contract of the CLI adapters: the path the model is told a saved result is at
(a kept table's note, a large result's stub) is taken from what the model was actually sent,
and opened by the tool that would open it, where that tool runs — Claude Code's ``Bash`` and
``Read`` in the CLI's folder on this machine, Kimi Code's ``Bash`` and ``Read`` there too, or in
the run's sandbox when it is given one (its ``Grep`` on this machine all the same), the
harness's ``sandbox_exec`` in the sandbox a Claude run is given, and ``read_file`` the
harness's own (still answering a told path, though a CLI is told to open it with its own
tools: ``test_cli_own_read.py``). Each case with no sandbox (a plain folder of the run's) and with a sandbox
provider (the in-process double, and the local folders). The scripted CLIs
(``tests/support/fake_claude_cli.py``, ``tests/support/fake_acp_agent.py``) run here; no
model, no real CLI."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Final

import pytest
from claude_agent_sdk import ClaudeAgentOptions

from tests.support.arm import arm
from tests.support.kept import kept_at
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.journal import content_key
from trellis.harness.sandbox import sandbox
from trellis.harness.sandbox.local import LocalFolders

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

SUPPORT: Final = Path(__file__).resolve().parents[1] / "support"
CLAUDE_CLI: Final = str(SUPPORT / "fake_claude_cli.py")
ACP_AGENT: Final = str(SUPPORT / "fake_acp_agent.py")
#: a table the harness keeps (``results.TABLE_ROWS`` rows or more): its note names the file
ROWS: Final = "sku,stock\n" + "\n".join(f"S{n:04d},{n % 7}" for n in range(40))
#: a result over every cut (the harness's 80,000 characters, Kimi's 50,000): its stub names it
LONG: Final = "\n".join(f"row {n}" for n in range(1, 30_001))
#: where a kept table's note and a stub name the file
TOLD: Final = {"note": r"also saved at (\S+?)\. ", "stub": r"at this path: (\S+)"}
TEXT: Final = {"note": ROWS, "stub": LONG}
#: where the note says the sandbox's tool finds it (``results.CODE``)
SANDBOX_TOLD: Final = r"also the file (\S+) in your sandbox"
#: a line of each only the whole file holds (the stub's preview has the last, not this)
INSIDE: Final = {"note": "S0021,0", "stub": "row 15000"}


@tool(side_effects="read")
def stock_list() -> str:
    """Every SKU's stock."""
    return ROWS


@tool(side_effects="read")
def dump() -> str:
    """Dump every row."""
    return LONG


FETCH: Final = {"note": "stock_list", "stub": "dump"}
TOOLS: Final = {"note": [stock_list], "stub": [dump]}


def told_paths(text: str, kind: str) -> set[str]:
    """Every path ``text`` names the saved result at: wherever its id is named."""
    ident = content_key("result", TEXT[kind])
    return set(re.findall(rf"([^\s\"'(=]*/{ident})\b", text))


def claude(tmp_path: Path, script: list[dict[str, Any]]) -> ClaudeAgentOptions:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    return ClaudeAgentOptions(
        cli_path=CLAUDE_CLI,
        cwd=str(work),
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp_path),
            "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
        },
    )


def kimi(tmp_path: Path, script: list[dict[str, Any]], **fields: Any) -> ACPAgent:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(script),
        "FAKE_ACP_RECORD": str(tmp_path / "record.json"),
        "KIMI_CODE_HOME": str(tmp_path / "home"),
        **fields.pop("env", {}),
    }
    return ACPAgent(
        command=(sys.executable, ACP_AGENT), env=env, cwd=str(work), profile=KIMI, **fields
    )


def provider(name: str, tmp_path: Path) -> Any:
    return FakeSandboxes() if name == "double" else LocalFolders(tmp_path / "boxes")


#: how each tool opens the told file (``{told}``), and how its answer shows the file was read
OPENS: Final = {
    # a long output's head is cut (the terminal's, the harness's): its last line is the file's
    "Bash": lambda kind: (
        {"builtin": "Bash", "args": {"command": "cat {told}"}},
        TEXT[kind].splitlines()[-1],
    ),
    "Read": lambda kind: ({"builtin": "Read", "args": {"file_path": "{told}"}}, TEXT[kind]),
    "Grep": lambda kind: (
        {"builtin": "Grep", "args": {"pattern": f"^{INSIDE[kind]}$", "path": "{told}"}},
        INSIDE[kind],
    ),
    "read_file": lambda kind: (
        {"tool": "read_file", "args": {"file_path": "{told}", "offset": 1, "limit": 1}},
        TEXT[kind].splitlines()[1],
    ),
    "sandbox_exec": lambda kind: (
        {"tool": "sandbox_exec", "args": {"command": "cat {told}"}},
        # a long one's output is cut, then kept: what its preview shows is the file's rows
        {"note": "sku,stock", "stub": "row 29"}[kind],
    ),
}


def opening(name: str, kind: str, *, kimi_read: bool = False) -> tuple[dict[str, Any], str]:
    step, shows = OPENS[name](kind)
    if kimi_read and name == "Read":  # Kimi's Read names its file ``path``
        step = {**step, "args": {"path": "{told}"}}
    builtin = "builtin" in step
    # the sandbox's tool opens the file the sentence naming it names (``results.CODE``)
    told = SANDBOX_TOLD if name == "sandbox_exec" else TOLD[kind]
    return {**step, "told": told, "ask": True} | ({"run": True} if builtin else {}), shows


def script(kind: str, step: dict[str, Any]) -> list[dict[str, Any]]:
    """The fetch, the path it told opened by ``step``, and an answer saying what that read."""
    fetch = {"tool": FETCH[kind], "args": {}}
    return [fetch, step, {"text": "{last}"}]


# ------------------------------------------------------------------------------- Claude
@pytest.mark.parametrize("kind", ["note", "stub"])
@pytest.mark.parametrize("opener", ["Bash", "Read", "read_file"])
async def test_claude_with_no_sandbox_opens_a_saved_result_at_the_path_it_is_told(
    harness: Harness, tmp_path: Path, kind: str, opener: str
) -> None:
    step, shows = opening(opener, kind)
    agent = arm(harness.wrap(claude(tmp_path, script(kind, step)), id="opens"), TOOLS[kind])
    result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert shows in result.answer, result.answer[-500:]


@pytest.mark.parametrize("kind", ["note", "stub"])
@pytest.mark.parametrize("box", ["double", "local"])
@pytest.mark.parametrize("opener", ["Bash", "Read", "sandbox_exec"])
async def test_claude_given_a_sandbox_opens_a_saved_result_at_the_path_it_is_told(
    harness: Harness, tmp_path: Path, kind: str, box: str, opener: str
) -> None:
    """Given the harness's sandbox tools, Claude Code's own ``Bash`` and ``Read`` still run in
    the CLI's folder on this machine, and ``sandbox_exec`` in the sandbox: the path it is told
    is the file in both."""
    step, shows = opening(opener, kind)
    tools = [*TOOLS[kind], sandbox(provider(box, tmp_path)).tools()]
    agent = arm(harness.wrap(claude(tmp_path, script(kind, step)), id="boxed"), tools)
    result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert shows in result.answer, result.answer[-500:]


# --------------------------------------------------------------------------------- Kimi
@pytest.mark.parametrize("kind", ["note", "stub"])
@pytest.mark.parametrize("opener", ["Bash", "Read", "Grep", "read_file"])
async def test_kimi_with_no_sandbox_opens_a_saved_result_at_the_path_it_is_told(
    harness: Harness, tmp_path: Path, kind: str, opener: str
) -> None:
    step, shows = opening(opener, kind, kimi_read=True)
    agent = arm(harness.wrap(kimi(tmp_path, script(kind, step)), id="kimi"), TOOLS[kind])
    result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert shows in result.answer, result.answer[-500:]


@pytest.mark.parametrize("kind", ["note", "stub"])
@pytest.mark.parametrize("box", ["double", "local"])
@pytest.mark.parametrize("opener", ["Bash", "Read", "Grep", "read_file"])
async def test_a_sandboxed_kimi_opens_a_saved_result_at_the_path_it_is_told(
    harness: Harness, tmp_path: Path, kind: str, box: str, opener: str
) -> None:
    """Given a sandbox, Kimi's ``Bash`` runs in it and its ``Read`` reads it (ACP's terminal
    and file system), and its ``Grep`` searches this machine (it never asks the client): the
    path it is told is the file in each."""
    step, shows = opening(opener, kind, kimi_read=True)
    raw = {"env": {"FAKE_ACP_RAW": "1"}} if box == "double" else {}  # the double's commands
    target = kimi(tmp_path, script(kind, step), sandbox=sandbox(provider(box, tmp_path)), **raw)
    agent = arm(harness.wrap(target, id="kimiboxed"), TOOLS[kind])
    result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert shows in result.answer, result.answer[-500:]


@pytest.mark.parametrize("box", ["double", "local"])
async def test_a_sandboxed_kimi_pages_the_told_file_with_its_own_read(
    harness: Harness, tmp_path: Path, box: str
) -> None:
    """Kimi's ``Read`` in a sandbox is the harness's ACP file system (``fs/read_text_file``):
    a page of the told file at a line, ``limit`` lines of it, never the whole file."""
    step, _ = opening("Read", "stub", kimi_read=True)
    step = {**step, "args": {**step["args"], "line": 15000, "limit": 2}}
    raw = {"env": {"FAKE_ACP_RAW": "1"}} if box == "double" else {}
    target = kimi(tmp_path, script("stub", step), sandbox=sandbox(provider(box, tmp_path)), **raw)
    agent = arm(harness.wrap(target, id="kimipages"), TOOLS["stub"])
    result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer is not None
    page = [line for line in result.answer.splitlines() if line.startswith("row ")]
    assert page == ["row 15000", "row 15001"], result.answer[-500:]


# ------------------------------------------------------------------------ one told path
@pytest.mark.parametrize("kind", ["note", "stub"])
@pytest.mark.parametrize("cli", ["claude", "kimi", "kimi-boxed"])
async def test_every_path_the_model_is_told_of_a_saved_result_is_the_one_file(
    harness: Harness, tmp_path: Path, kind: str, cli: str
) -> None:
    """The note's or stub's every naming of the result (where it is saved, the query's
    ``file_path``) is one path."""
    fetched = [{"tool": FETCH[kind], "args": {}}, {"text": "{last}"}]
    if cli == "claude":
        target: Any = claude(tmp_path, fetched)
    else:
        boxed = {"sandbox": sandbox(FakeSandboxes())} if cli == "kimi-boxed" else {}
        target = kimi(tmp_path, fetched, **boxed)
    result = await arm(harness.wrap(target, id="named"), TOOLS[kind]).run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    [told] = told_paths(result.answer, kind)
    if cli != "kimi-boxed":  # a file on this machine while the run works: a copy of what the
        # run store keeps, removed as the run ends (``query.let_go``)
        run = {"agent": "named", "user": "u1", "run": result.run_id}
        assert told == str(kept_at(tmp_path / "work", TEXT[kind], **run))
        assert not Path(told).exists()  # noqa: ASYNC240


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_result_that_cannot_be_a_file_is_told_by_its_own_name(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    """Where the CLI's folder cannot hold the file (here a file is where ``.results`` would
    be), the model is told no path that does not exist: the result's own name, which
    ``read_file`` reads."""
    blocker = tmp_path / "work" / ".results"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("")
    read = {"tool": "read_file", "args": {"file_path": "{told}", "limit": 1}}
    steps = [{"tool": "stock_list", "args": {}}, {**read, "told": TOLD["note"]}, {"text": "{last}"}]
    target = claude(tmp_path, steps) if cli == "claude" else kimi(tmp_path, steps)
    result = await arm(harness.wrap(target, id="blocked"), [stock_list]).run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer.startswith("1  sku,stock\n"), result.answer
    assert f'file_path="/large_tool_results/{content_key("result", ROWS)}"' in result.answer


@pytest.mark.parametrize("cli", ["claude", "kimi-boxed"])
async def test_a_path_an_earlier_turn_was_told_is_read_in_a_later_turn_working_elsewhere(
    tmp_path: Path, cli: str
) -> None:
    """The conversation's second turn runs on another server (a harness of its own on the same
    run store) in another folder (a sandboxed Kimi's is the run's own; a Claude given another
    ``cwd``): ``read_file`` takes the path the first turn was told, a file of the first turn's
    folder, as the result's own name."""
    from trellis import Settings
    from trellis.harness.runs import LocalRuns

    def target(folder: Path, steps: list[dict[str, Any]]) -> Any:
        if cli == "claude":
            return claude(folder, steps)
        return kimi(folder, steps, sandbox=sandbox(FakeSandboxes()), env={"FAKE_ACP_RAW": "1"})

    runs = LocalRuns()
    first = [{"tool": "stock_list", "args": {}}, {"text": "{last}"}]
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as harness:
        agent = arm(harness.wrap(target(tmp_path / "1", first), id="turns"), [stock_list])
        said = await agent.run("list the stock", user="ada", thread="t1")
    assert said.status is RunStatus.SUCCESS, said.error
    [told] = told_paths(said.answer, "note")
    read = {"tool": "read_file", "args": {"file_path": told, "offset": 39, "limit": 1}}
    second = [read, {"text": "{last}"}]
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as harness:
        agent = arm(harness.wrap(target(tmp_path / "2", second), id="turns"), [stock_list])
        again = await agent.run("the last row?", user="ada", thread="t1")
    assert again.status is RunStatus.SUCCESS, again.error
    assert again.answer.startswith("40  S0038,3\n"), again.answer
    await runs.aclose()


@pytest.mark.parametrize("cli", ["claude", "kimi", "kimi-boxed"])
@pytest.mark.parametrize("reader", ["read_file", "query_result"])
async def test_the_results_own_name_is_still_read_by_the_harnesss_readers(
    harness: Harness, tmp_path: Path, cli: str, reader: str
) -> None:
    """``read_file`` and ``query_result`` still take a saved result's own name
    (``/large_tool_results/<id>``), the name a run told before its CLI was told a file."""
    own = f"/large_tool_results/{content_key('result', ROWS)}"
    args = (
        {"file_path": own, "offset": 39, "limit": 1}
        if reader == "read_file"
        else {"file_path": own, "sql": "SELECT count(*) AS n, max(sku) AS top FROM result"}
    )
    steps = [{"tool": "stock_list", "args": {}}, {"tool": reader, "args": args}, {"text": "{last}"}]
    if cli == "claude":
        target: Any = claude(tmp_path, steps)
    else:
        boxed = {"sandbox": sandbox(FakeSandboxes())} if cli == "kimi-boxed" else {}
        target = kimi(tmp_path, steps, **boxed)
    result = await arm(harness.wrap(target, id="own"), [stock_list]).run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    if reader == "read_file":
        assert result.answer.startswith("40  S0038,3\n…[1 more lines: "), result.answer
    else:
        assert result.answer == "n,top\n40,S0039", result.answer


async def test_a_sandboxed_kimi_opens_the_told_file_again_in_a_later_command(
    harness: Harness, tmp_path: Path
) -> None:
    """Each command of a sandboxed Kimi opens the run's sandbox again; a result written there
    at the path the agent is told is written once, and every later command still finds it."""
    bash = {"builtin": "Bash", "ask": True, "run": True}
    said = {**bash, "args": {"command": "echo {told}"}, "told": TOLD["note"]}  # the first
    cat = {**bash, "args": {"command": "cat {told}"}, "told": r"^(\S+)"}  # the path it said
    steps = [{"tool": "stock_list", "args": {}}, said, cat, {"text": "{last}"}]
    target = kimi(tmp_path, steps, sandbox=sandbox(FakeSandboxes()), env={"FAKE_ACP_RAW": "1"})
    result = await arm(harness.wrap(target, id="again"), [stock_list]).run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert ROWS.splitlines()[-1] in result.answer, result.answer[-500:]


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_later_turn_reads_with_its_own_read_the_path_an_earlier_turn_was_told(
    harness: Harness, tmp_path: Path, cli: str
) -> None:
    """The path a turn was told of a saved result is in the conversation the next turn
    resumes: the CLI's own ``Read`` there (Kimi's asking nothing, as its policy runs a read)
    opens it, though the turn that kept it removed its copy as it ended."""
    told = kept_at(tmp_path / "work", LONG, agent="later", user="ada", thread="t1")
    first = {"tool": "dump", "args": {}}  # its stub names ``told`` (the tests above)
    own = (
        {"builtin": "Read", "args": {"file_path": str(told)}, "ask": True, "run": True}
        if cli == "claude"
        else {"builtin": "Read", "args": {"path": str(told)}, "ask": "config", "run": True}
    )
    if cli == "claude":  # its answer ends the turn
        target: Any = claude(tmp_path, [first, {"text": "kept"}, own, {"text": "{last}"}])
    else:  # the fake agent's turn ends at a stop
        ended = {"text": "kept"}, {"stop": "end_turn"}
        target = kimi(tmp_path, [first, *ended, own, {"text": "{last}"}])
    agent = arm(harness.wrap(target, id="later"), [dump])
    done = await agent.run("dump it", user="ada", thread="t1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert not told.exists()  # the first turn's copy went as it ended
    again = await agent.run("what is in it?", user="ada", thread="t1")
    assert again.status is RunStatus.SUCCESS, again.error
    assert INSIDE["stub"] in again.answer, again.answer[-500:]
