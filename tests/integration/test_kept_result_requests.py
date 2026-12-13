"""What a model is sent after a tool returned a result the harness kept (``tools.results``:
over ``MAX_CHARS``), adapter by adapter — a LangChain arm with the harness's shell, one with
code off, the OpenAI Agents SDK with its own ``ShellTool``, Claude Code and Kimi Code (their
scripted CLIs): ``read_file`` and ``query_result`` offered, ``save_as`` only where the run has no
shell (``tools.export.runs_code``), the kept result's note once, naming no tool the run is not
offered, and — with a shell where the harness places the file — where the file is, for which
tool."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Final

import pytest
from agents import Agent as OpenAIAgent
from claude_agent_sdk import ClaudeAgentOptions

from tests.integration.test_large_data import KEPT, inventory
from tests.support.arm import arm
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, ReAct, sandbox
from trellis.contracts import RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.tools import results

SUPPORT: Final = Path(__file__).resolve().parents[1] / "support"
#: what the note says first of the kept rows (``results.QUERY``), once a request
TABLE: Final = "Its rows are the table inventory"
#: the tools a note may name, by name
NAMED: Final = ("read_file", "query_result", "sandbox_exec", "execute", "shell", "Bash", "Shell")


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> FakeSandboxes:
    """The sandbox the harness gives an agent by itself, on a fake provider."""
    provider = FakeSandboxes()
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(provider))
    return provider


def named(note: str) -> set[str]:
    """The tools ``note`` names."""
    return {name for name in NAMED if re.search(rf"\b{name}\b", note)}


def checked(note: str, offered: set[str], whole: str, shell: str | None) -> None:
    """The note on the kept result: said once in the request, naming only tools offered, and
    with a shell where the harness keeps the file too, that it is a file there, for it."""
    assert {"read_file", "query_result"} <= offered, offered
    assert whole.count(TABLE) == 1, whole[:2_000]
    assert named(note) <= offered, (named(note), offered)
    code = results.CODE.format(path=KEPT, tool=shell) if shell is not None else None
    if code is not None:
        assert whole.count(code) == 1, note[:2_000]
    else:
        assert "in your sandbox" not in note, note[:2_000]


@pytest.mark.parametrize("code", [True, False], ids=["shell", "code-off"])
async def test_a_langchain_arm_after_a_kept_result(
    harness: Harness, boxes: FakeSandboxes, code: bool
) -> None:
    model = ScriptedChat([("inventory", {}), "done"])
    agent = arm(harness.wrap(ReAct("s", model), id=f"kept-{code}"), [inventory])
    done = await agent.run("go", user="u", without=[] if code else ["code"])
    assert done.status is RunStatus.SUCCESS, done.error
    request = model.requests[1]
    tools = {t["function"]["name"]: t["function"] for t in request["tools"]}
    saves = "save_as" in tools["query_result"]["parameters"]["properties"]
    assert saves is not code  # a shell writes the user's files: one way, not two
    note = str(request["messages"][-1]["content"])
    checked(note, set(tools), json.dumps(request["messages"]), "execute" if code else None)


async def test_the_openai_sdks_own_shell_after_a_kept_result(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    model = ScriptedModel([("inventory", {}), "done"])
    agent = arm(harness.wrap(OpenAIAgent(name="a", model=model), id="kept-openai"), [inventory])
    assert (await agent.run("go", user="u")).status is RunStatus.SUCCESS
    offered = set(model.tools[1])
    assert "shell" in offered and "sandbox_exec" not in offered
    [note] = [str(o) for o in model.outputs()]
    checked(note, offered, f"{model.system[1]}\n{note}", "shell")


@pytest.mark.host_execution
async def test_claude_code_after_a_kept_result(harness: Harness, tmp_path: Path) -> None:
    """Claude Code's ``Bash`` finds the file at the path the note names, in its folder
    (``tools.query.told_path``): no sandbox note, and the tools the note names offered."""
    work = tmp_path / "work"
    work.mkdir()
    script = [{"tool": "inventory", "args": {}}, {"text": "read: {last}"}]
    target = ClaudeAgentOptions(
        cli_path=str(SUPPORT / "fake_claude_cli.py"),
        cwd=str(work),
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        },
    )
    done = await arm(harness.wrap(target, id="kept-claude"), [inventory]).run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    note = str(done.answer)
    started = json.loads((tmp_path / "cli.json").read_text())
    offered = {*started["tools"], "Bash"}
    checked(note, offered, note, None)
    assert f"at this path: {work}/.results/" in note, note[:500]


@pytest.mark.host_execution
async def test_kimi_code_after_a_kept_result(harness: Harness, tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = [{"tool": "inventory", "args": {}}, {"text": "read: {last}"}]
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(script),
        "FAKE_ACP_RECORD": str(tmp_path / "record.json"),
        "KIMI_CODE_HOME": str(tmp_path / "home"),
    }
    target = ACPAgent(
        command=(sys.executable, str(SUPPORT / "fake_acp_agent.py")),
        env=env,
        cwd=str(work),
        profile=KIMI,
    )
    done = await arm(harness.wrap(target, id="kept-kimi"), [inventory]).run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    note = str(done.answer)
    checked(note, {"read_file", "query_result", "Shell"}, note, None)
    assert f"{work}/.results/" in note, note[:500]
