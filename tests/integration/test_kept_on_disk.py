"""A result the harness keeps is a file the CLI's own shell opens at the path it is told
(``tools.on_disk``): Claude Code's ``Bash`` and ``Read`` and Kimi Code's, on this machine, in a
folder of the harness's own (the user's and the conversation's, ``0700``, each file ``0600``
whatever the umask), and in the run's sandbox at the result's own name when Kimi is given one;
written anew from the journal on each attempt, an earlier turn's result after a restart too.
Where the folder cannot be made, the agent is told so, with the path and the cause, and no path
that does not exist. The real SDKs drive the scripted CLIs (``tests/support/fake_claude_cli.py``,
``tests/support/fake_acp_agent.py``), whose ``"run": true`` built-ins run here."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions

from tests.support.arm import arm
from trellis import Harness, Settings, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.journal import content_key
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox import sandbox
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.tools import results

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

SUPPORT = Path(__file__).resolve().parents[1] / "support"
CLAUDE_CLI = str(SUPPORT / "fake_claude_cli.py")
ACP_AGENT = str(SUPPORT / "fake_acp_agent.py")
#: a table the harness keeps (``results.TABLE_ROWS`` rows or more), and its last row
ROWS = "sku,stock\n" + "\n".join(f"S{n:04d},{n % 7}" for n in range(40))
LAST = "S0039,4"
KEPT = f"{results.PREFIX}/{content_key('result', ROWS)}"
#: a result over ``results.MAX_CHARS``: its stub names the file
LONG = "\n".join(f"row {n}" for n in range(1, 30_001))
#: where a kept table's note and a stub name the file
TABLED = r"also saved at (\S+?)\. "
STUBBED = r"at this path: (\S+)"


@tool(side_effects="read")
def stock_list() -> str:
    """Every SKU's stock."""
    return ROWS


@tool(side_effects="read")
def dump() -> str:
    """Dump every row."""
    return LONG


def claude(tmp_path: Path, script: list[dict[str, Any]], **fields: Any) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        cli_path=CLAUDE_CLI,
        cwd=str(fields.pop("cwd", tmp_path)),
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp_path),
            "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
        },
        **fields,
    )


def kimi(tmp_path: Path, script: list[dict[str, Any]], **fields: Any) -> ACPAgent:
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(script),
        "FAKE_ACP_RECORD": str(tmp_path / "record.json"),
        "KIMI_CODE_HOME": str(tmp_path / "home"),
    }
    return ACPAgent(
        command=(sys.executable, ACP_AGENT), env=env, cwd=str(tmp_path), profile=KIMI, **fields
    )


def bash(command: str, told: str = TABLED) -> dict[str, Any]:
    return {"builtin": "Bash", "args": {"command": command}, "run": True, "told": told, "ask": True}


def read(path: str) -> str:
    return Path(path).read_text()


def mode(path: str | Path) -> int:
    return stat.S_IMODE(Path(path).stat().st_mode)


def results_folder() -> Path:
    return Path(os.environ["XDG_DATA_HOME"]) / "trellis" / "results"


def told_in(text: str, pattern: str = TABLED) -> str:
    found = re.search(pattern, text)
    assert found is not None, text[-800:]
    return found.group(1)


@pytest.fixture(params=[0o022, 0o077], ids=["umask022", "umask077"])
def umask(request: pytest.FixtureRequest) -> Iterator[int]:
    before = os.umask(request.param)
    try:
        yield request.param
    finally:
        os.umask(before)


async def test_claudes_bash_and_read_open_a_kept_table_at_the_path_it_is_told(
    harness: Harness, tmp_path: Path, umask: int
) -> None:
    script = [
        {"tool": "stock_list", "args": {}},
        bash("tail -n 1 {told}"),
        {"tool": "stock_list", "args": {}},  # the note again: the Read takes its path
        {"builtin": "Read", "args": {"file_path": "{told}"}, "run": True, "told": TABLED},
        {"text": "{last}"},
    ]
    agent = arm(harness.wrap(claude(tmp_path, script), id="kept"), [stock_list])
    result = await agent.run("the last row", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == ROWS  # its Read read the file whole
    ran = [json.loads(line) for line in (tmp_path / "builtins.jsonl").read_text().splitlines()]
    told = ran[0]["args"]["command"].removeprefix("tail -n 1 ")
    assert not told.startswith(results.PREFIX) and read(told) == ROWS
    assert Path(told).name == KEPT.rsplit("/", 1)[1]
    # the service's user's alone, whatever the umask
    assert mode(told) == 0o600
    for folder in (Path(told).parent, Path(told).parent.parent, results_folder()):
        assert mode(folder) == 0o700, folder


async def test_claudes_bash_opens_a_large_result_at_the_path_its_stub_names(
    harness: Harness, tmp_path: Path
) -> None:
    script = [{"tool": "dump", "args": {}}, bash("tail -n 1 {told}", STUBBED), {"text": "{last}"}]
    agent = arm(harness.wrap(claude(tmp_path, script), id="dumped"), [dump])
    result = await agent.run("the last row", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == "row 30000"


async def test_the_note_names_the_file_and_says_a_command_opens_it(
    harness: Harness, tmp_path: Path
) -> None:
    script = [{"tool": "stock_list", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(claude(tmp_path, script), id="noted"), [stock_list])
    said = (await agent.run("list it", user="u1")).answer
    told = told_in(said)
    assert f'query_result(file_path="{told}"' in said
    from trellis.harness.tools import on_disk

    assert on_disk.ON_THIS_MACHINE.format(path=told, tool="Bash") in said


async def test_an_earlier_turns_result_is_a_file_again_after_a_restart(tmp_path: Path) -> None:
    """The conversation's second turn runs on another server (a harness of its own on the same
    run store) after the folder was emptied: its Bash opens the file the first turn was told
    of, written again from the journal (the first turn's result, held by reference)."""
    runs = LocalRuns()
    first = [{"tool": "stock_list", "args": {}}, {"text": "{last}"}]
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as harness:
        agent = arm(harness.wrap(claude(tmp_path / "1", first), id="turns"), [stock_list])
        (tmp_path / "1").mkdir()
        said = await agent.run("list the stock", user="ada", thread="t1")
    assert said.status is RunStatus.SUCCESS, said.error
    told = told_in(said.answer)
    shutil.rmtree(results_folder())
    second = [
        {"builtin": "Bash", "args": {"command": f"tail -n 1 {told}"}, "run": True},
        {"text": "{last}"},
    ]
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as harness:
        agent = arm(harness.wrap(claude(tmp_path / "2", second), id="turns"), [stock_list])
        (tmp_path / "2").mkdir()
        again = await agent.run("the last row?", user="ada", thread="t1")
    assert again.status is RunStatus.SUCCESS, again.error
    assert again.answer == LAST
    await runs.aclose()


async def test_another_user_or_conversation_has_a_folder_of_its_own(
    harness: Harness, tmp_path: Path
) -> None:
    script = [{"tool": "stock_list", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(claude(tmp_path, script), id="own"), [stock_list])
    told = {
        (user, thread): told_in((await agent.run("list", user=user, thread=thread)).answer)
        for user, thread in (("ada", "t1"), ("ada", "t2"), ("bob", "t1"))
    }
    assert len({Path(p).parent for p in told.values()}) == 3
    assert len({Path(p).parent.parent for p in told.values()}) == 2  # ada's, bob's


async def test_where_the_folder_cannot_be_made_the_agent_is_told_why_and_no_path(
    harness: Harness, tmp_path: Path
) -> None:
    blocker = results_folder()  # a file where the folder would be: whatever user runs it
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("")
    script = [{"tool": "stock_list", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(claude(tmp_path, script), id="blocked"), [stock_list])
    said = (await agent.run("list it", user="u1")).answer
    assert told_in(said) == KEPT  # the result's own name: read_file and query_result read it
    assert "It is not a file your Bash can open: " in said
    assert f"({blocker}/" not in said and f"{blocker}/u_" in said and "Not a directory" in said
    assert "also the file" not in said


async def test_kimis_bash_opens_a_kept_table_at_the_path_it_is_told(
    harness: Harness, tmp_path: Path
) -> None:
    script = [{"tool": "stock_list", "args": {}}, bash("tail -n 1 {told}"), {"text": "{last}"}]
    agent = arm(harness.wrap(kimi(tmp_path, script), id="kimi-kept"), [stock_list])
    result = await agent.run("the last row", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == LAST


async def test_a_sandboxed_kimis_command_and_read_open_a_kept_table_at_its_name(
    harness: Harness, tmp_path: Path
) -> None:
    """Given a sandbox (here the local folders'), Kimi's command and its ``Read`` run there,
    which holds the result at the name it is told: ``/large_tool_results/<id>``."""
    script = [
        {"tool": "stock_list", "args": {}},
        bash("tail -n 1 {told}"),
        {"tool": "stock_list", "args": {}},
        {"builtin": "Read", "args": {"path": "{told}"}, "told": TABLED},
        {"text": "{last}"},
    ]
    boxes = LocalFolders(tmp_path / "boxes")
    target = kimi(tmp_path, script, sandbox=sandbox(boxes))
    agent = arm(harness.wrap(target, id="kimi-boxed"), [stock_list])
    result = await agent.run("the last row", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == ROWS
    record = json.loads((tmp_path / "record.json").read_text())
    ran = [t for t in record["terminal"] if "exit" in t]
    assert ran[0]["exit"] == 0 and ran[0]["output"].strip() == LAST
