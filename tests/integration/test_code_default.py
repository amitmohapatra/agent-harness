"""A shell by default: an agent the harness wraps gets one with nothing to write
(``sandbox.code_for``), as Claude Code and Kimi Code have their own — ``ReAct`` as Deep Agents'
``execute`` on its backend (``CodeBackend``), every other agent as ``sandbox_exec`` — in a
working folder of the run's own on this machine, with no isolation (``LocalFolders``); none
``without=["code"]``, under ``deny``, or for an agent that brings its own. The folder is made
at the run's first command, never before."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from agents import Agent, CodeInterpreterTool
from langchain_core.messages import ToolMessage

from tests.support.chat_model import ScriptedChatModel
from tests.support.openai_model import Items, ScriptedModel
from tests.support.sandbox import FakeSandboxes, PausingSandboxes
from trellis import Harness, ReAct, Runtime, Settings, middleware, sandbox
from trellis.contracts import RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters.acp import kimi
from trellis.harness.adapters.base import TOOLS_ATTRIBUTE
from trellis.harness.adapters.langgraph import graph_tools
from trellis.harness.middleware import confined, scratch
from trellis.harness.sandbox import CODE, EXEC, NOT_GIVEN, SandboxSource
from trellis.harness.sandbox import backend as backend_module
from trellis.harness.sandbox.backend import NO_CODE, CodeBackend
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.tools.base import REMOTE_TIMEOUT_SECONDS

#: What the shell the harness gives by itself says, at the default timeout.
SAID = CODE.format(timeout=REMOTE_TIMEOUT_SECONDS)


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> FakeSandboxes:
    """The sandbox the harness gives an agent by itself, on a fake provider."""
    provider = FakeSandboxes()
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(provider))
    return provider


@pytest.fixture
def folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LocalFolders:
    """The harness's own default, its runs' folders under the test's."""
    provider = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(provider))
    return provider


def deny() -> Harness:
    return Harness(config=Settings(host_execution="deny"), memory=False)


def graph(model: Any, **given: Any) -> Any:
    """``create_agent`` with the harness's middleware: it takes the run's tools per call."""
    from langchain.agents import create_agent

    return create_agent(model, tools=[], middleware=middleware(), **given)


def offered(model: ScriptedChatModel, call: int = 0) -> dict[str, str]:
    """The tools a model call was offered, each with its description."""
    return model.described[call]


def results(model: ScriptedChatModel) -> list[str]:
    return [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]


# --------------------------------------------------------------------------- the default
def test_the_default_is_a_working_folder_on_this_machine_made_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No Docker daemon is asked and no isolation layer is needed: the harness's own shell runs
    where Claude Code's and Kimi Code's do."""
    monkeypatch.setattr(sandbox_module, "_DEFAULT", {})  # made again, here

    def asked() -> bool:
        raise AssertionError("the default asks no Docker daemon")

    monkeypatch.setattr(sandbox_module, "docker_answers", asked)
    found = sandbox_module.default_sandbox()
    assert isinstance(found, SandboxSource) and isinstance(found.provider, LocalFolders)
    assert sandbox_module.default_sandbox() is found  # one per process
    assert isinstance(sandbox_module.default_files(), CodeBackend)


def test_with_no_default_react_keeps_its_files_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", None)  # the suite's: none
    assert sandbox_module.default_files().__class__.__name__ == "JournalBackend"


async def test_react_runs_a_real_command_in_the_runs_own_folder(
    harness: Harness, folders: LocalFolders
) -> None:
    command = "pwd; echo 6,7 > outputs/pair.csv; python3 -c 'print(6 * 7)'"
    model = ScriptedChatModel(turns=[("execute", {"command": command}), "42"])
    agent = harness.wrap(ReAct("You analyse data.", model), id="analyst")
    assert not folders.root.exists()  # nothing made at wrap
    done = await agent.run("multiply", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    [result] = results(model)
    assert "42" in result and str(folders.root) in result  # ran here, in the run's folder
    assert "Exit code" not in result and "cannot create" not in result
    assert "for the user: pair.csv" in result  # told what the user gets of what it wrote
    assert not list(folders.root.glob("trellis-*"))  # removed with its run


async def test_reacts_command_is_run_by_deep_agents_own_local_shell(
    harness: Harness, folders: LocalFolders, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ReAct``'s shell is the library's own from end to end: Deep Agents' ``execute`` tool,
    run by Deep Agents' ``LocalShellBackend`` in the folder the harness made for the run —
    with the service's environment, as Claude Code's shell has it —, a kept result named
    where it is, and audited as every command is."""
    from deepagents.backends import LocalShellBackend

    ran: list[tuple[str, str, bool]] = []
    own = LocalShellBackend.execute

    def execute(self: Any, command: str, *, timeout: int | None = None) -> Any:
        ran.append((str(self.cwd), command, "PATH" in self._env))
        return own(self, command, timeout=timeout)

    monkeypatch.setattr(LocalShellBackend, "execute", execute)
    command = "echo $((6 * 7)); ls /large_tool_results"
    model = ScriptedChatModel(turns=[("execute", {"command": command}), "42"])
    agent = harness.wrap(ReAct("You analyse data.", model), id="analyst")
    audits: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "trellis.harness.sandbox.base.telemetry.command",
        lambda record, where=None: audits.append(dict(record)),
    )
    done = await agent.run("multiply", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    [(cwd, sent, inherited)] = ran
    assert cwd.startswith(str(folders.root)) and inherited
    assert sent == command.replace("/large_tool_results", f"{cwd}/.results")
    assert any("42" in r for r in results(model))
    assert [(a["command"], a["exit_code"]) for a in audits] == [(command, 0)]


async def test_on_windows_reacts_command_runs_in_the_folders_sh(
    harness: Harness, folders: LocalFolders, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deep Agents' ``LocalShellBackend`` runs ``cmd.exe`` on Windows, where the model is told
    ``sh -c`` and its paths are named for ``sh``: there the command runs in the folder's ``sh``
    (Windows simulated: ``LIBRARY_SHELL`` off) — a kept result named where it is, told what the
    user gets of what it wrote, audited as every command is."""
    from deepagents.backends import LocalShellBackend

    def cmd_exe(self: Any, command: str, *, timeout: int | None = None) -> Any:
        raise AssertionError("cmd.exe: not the shell the model was told")

    monkeypatch.setattr(LocalShellBackend, "execute", cmd_exe)
    monkeypatch.setattr(backend_module, "LIBRARY_SHELL", False)
    audits: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "trellis.harness.sandbox.base.telemetry.command",
        lambda record, where=None: audits.append(dict(record)),
    )
    command = "echo $((6 * 7)); echo 6,7 > outputs/pair.csv; ls /large_tool_results"
    model = ScriptedChatModel(turns=[("execute", {"command": command}), "42"])
    done = await harness.wrap(ReAct("You analyse data.", model), id="analyst").run(
        "multiply", user="ada"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    assert offered(model)["execute"] == SAID
    [result] = results(model)
    assert "42" in result and "for the user: pair.csv" in result
    assert "No such file" not in result and "Exit code" not in result
    assert [(a["command"], a["exit_code"]) for a in audits] == [(command, 0)]


async def test_a_middleware_graph_runs_a_real_command_in_the_runs_own_folder(
    harness: Harness, folders: LocalFolders
) -> None:
    model = ScriptedChatModel(turns=[(EXEC, {"command": "echo $((6 * 7))"}), "42"])
    done = await harness.wrap(graph(model), id="graph").run("multiply", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert offered(model)[EXEC] == SAID and any("42" in r for r in results(model))


# --------------------------------------------------------------------------- each family
async def test_react_runs_code_in_its_backend_made_at_the_first_command(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    model = ScriptedChatModel(turns=[("execute", {"command": "echo hi"}), "it printed hi"])
    agent = harness.wrap(ReAct("You analyse data.", model), id="analyst")
    assert agent.code is not None and agent.codes == "default" and agent._code_tools == []
    assert boxes.calls == [] and boxes.probes == []  # nothing made at wrap
    done = await agent.run("say hi in the shell", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert offered(model)["execute"] == SAID
    assert EXEC not in offered(model)  # one code tool: Deep Agents' own
    assert any("hi" in r for r in results(model))
    [made] = boxes.made()
    assert ("delete", made) in boxes.calls and boxes.probes == []


async def test_a_run_that_never_runs_code_makes_no_sandbox(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    model = ScriptedChatModel(turns=["hello"])
    done = await harness.wrap(ReAct("s", model), id="idle").run("hi", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "execute" in offered(model)
    assert boxes.calls == [] and boxes.probes == [] and boxes.commands == []


async def test_react_on_deep_agents_runs_code_in_its_backend_too(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    helper = {"name": "helper", "description": "Looks things up.", "system_prompt": "Help."}
    model = ScriptedChatModel(turns=[("execute", {"command": "echo deep"}), "done"])
    done = await harness.wrap(ReAct("s", model, subagents=[helper]), id="deep").run(
        "go", user="ada"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    assert offered(model)["execute"] == SAID
    assert any("deep" in r for r in results(model)) and boxes.made()


async def test_a_middleware_graph_is_offered_sandbox_exec(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    model = ScriptedChatModel(turns=[(EXEC, {"command": "echo graph"}), "done"])
    agent = harness.wrap(graph(model), id="graph")
    assert agent.codes == "none" and agent.code is not None
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert offered(model)[EXEC] == SAID
    assert any("graph" in r for r in results(model)) and boxes.made()


async def test_a_deep_agent_of_your_own_runs_its_own_execute(
    harness: Harness, folders: LocalFolders
) -> None:
    """A graph ``create_deep_agent`` built with a backend that runs no command (its default: the
    state's files) lists Deep Agents' ``execute`` all the same: the harness turns that one on
    — the library's own tool, on the library's own composite backend (its files where they
    were, ``execute`` in the run's folder) — in place of a tool of its own. With the
    harness's middleware or without it."""
    from deepagents import create_deep_agent

    for name, given in (("with", middleware()), ("alone", [])):
        command = "echo $((6 * 7)) > outputs/n.txt; cat outputs/n.txt"
        turns: list[Any] = [
            ("write_file", {"file_path": "/notes.txt", "content": "tides"}),
            ("execute", {"command": command}),
            ("read_file", {"file_path": "/notes.txt"}),
            "done",
        ]
        model = ScriptedChatModel(turns=turns)
        built = create_deep_agent(model=model, tools=[], middleware=given)
        agent = harness.wrap(built, id=f"deep-{name}")
        assert agent.codes == "default" and agent._code_tools == []
        done = await agent.run("go", user="ada")
        assert done.status is RunStatus.SUCCESS, done.error
        assert "execute" in offered(model) and EXEC not in offered(model, 1)
        said = results(model)
        assert any("42" in r for r in said)  # the command ran, in the run's folder
        assert any("tides" in r for r in said)  # its files are where they were: the state
        assert not list(folders.root.glob("*/notes.txt"))  # never on this machine's disk


def one_path_one_file(root: Path) -> list[Any]:
    """A script whose file tools write where the harness says the working folder is — by its
    whole path, by ``/outputs`` and by a relative ``outputs/`` — and whose commands then run
    what was written; and a write in another run's folder."""
    home = f"{root}/trellis-fixed"
    return [
        ("write_file", {"file_path": f"{home}/outputs/a.py", "content": "print(6 * 7)"}),
        ("execute", {"command": f"python3 {home}/outputs/a.py"}),
        ("write_file", {"file_path": "/outputs/b.py", "content": "print(6 * 8)"}),
        ("execute", {"command": "python3 outputs/b.py"}),
        ("write_file", {"file_path": "outputs/c.py", "content": "print(6 * 9)"}),
        ("execute", {"command": "python3 outputs/c.py"}),
        ("read_file", {"file_path": f"{home}/outputs/a.py"}),
        ("write_file", {"file_path": f"{root}/trellis-other/x.txt", "content": "no"}),
        "done",
    ]


@pytest.mark.parametrize("built", ["deep", "react"])
async def test_one_path_names_one_file_for_every_tool_of_a_run(
    harness: Harness, folders: LocalFolders, monkeypatch: pytest.MonkeyPatch, built: str
) -> None:
    """Deep Agents' file tools and its ``execute`` on the harness's working folder: a path in
    that folder names the same file for both — the file a ``write_file`` wrote there is the one
    the next command runs (it went to the graph's state, and the command found nothing). A path
    in another run's folder is refused, saying where to write; nothing is stored elsewhere."""
    from deepagents import create_deep_agent

    monkeypatch.setattr(sandbox_module, "name_of", lambda run: "trellis-fixed")
    model = ScriptedChatModel(turns=one_path_one_file(folders.root))
    graph = (
        create_deep_agent(model=model, tools=[])
        if built == "deep"
        else ReAct("s", model, backend=sandbox_module.default_files())
    )
    agent = harness.wrap(graph, id=f"one-path-{built}")
    # a write in the folder is a governed call of the run, announced (its sandbox's), never
    # asked; one in the state stays the graph's scratch
    writes = [t for t in graph_tools(graph) if t.name == "write_file"]
    assert writes and all(confined(t) for t in writes)
    assert all(scratch(t, {"args": {"file_path": "/notes.txt"}}) for t in writes)
    assert not any(scratch(t, {"args": {"file_path": "/outputs/a.py"}}) for t in writes)
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    said = [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert any("42" in r for r in said) and any("48" in r for r in said)
    assert any("54" in r for r in said) and any("print(6 * 7)" in r for r in said)
    assert any(f"{folders.root}/trellis-fixed/" in r and "working folder" in r for r in said)
    assert not (folders.root / "trellis-other").exists()


async def test_every_file_tool_works_in_the_working_folder_by_its_paths(
    harness: Harness, folders: LocalFolders, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of Deep Agents' file tools on a path of the working folder works there: nothing is
    listed before the folder is made, nor from the root of every run's folder; a listing of
    another run's folder is refused, saying where to work."""
    from deepagents import create_deep_agent

    monkeypatch.setattr(sandbox_module, "name_of", lambda run: "trellis-fixed")
    root = folders.root
    turns: list[Any] = [
        ("ls", {"path": str(root)}),
        ("glob", {"pattern": "*.py", "path": "/outputs"}),
        ("grep", {"pattern": "x", "path": "/outputs"}),
        ("write_file", {"file_path": "/outputs/a.py", "content": "x = 1"}),
        ("edit_file", {"file_path": "/outputs/a.py", "old_string": "1", "new_string": "2"}),
        ("ls", {"path": "/outputs"}),
        ("glob", {"pattern": "*.py", "path": "/outputs"}),
        ("grep", {"pattern": "x = 2", "path": "/outputs"}),
        ("ls", {"path": str(root)}),
        ("ls", {"path": f"{root}/trellis-other"}),
        ("delete", {"file_path": "/outputs/a.py"}),
        ("read_file", {"file_path": "/outputs/a.py"}),
        "done",
    ]
    model = ScriptedChatModel(turns=turns)
    agent = harness.wrap(create_deep_agent(model=model, tools=[]), id="every-tool")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    said = [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert said[0] in ("[]", "No files found") or "a.py" not in said[0]
    assert "a.py" not in said[1] and "x" not in said[2]
    assert "/outputs/a.py" in said[5] and "/outputs/a.py" in said[6]
    assert "/outputs/a.py" in said[7] and "trellis-fixed" not in said[8]  # edited, found
    assert "write in" in said[9] and "trellis-other" in said[9]
    assert not (root / "trellis-fixed" / "outputs" / "a.py").exists()
    assert "'/outputs/a.py'" in said[11] and "not_found" in said[11]  # named as asked


async def test_the_working_folders_paths_need_the_runs_code(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """In a run without code, a file tool on the working folder's path answers why; on a
    sandbox other than a folder of this machine, the path is the sandbox's own."""
    model = ScriptedChatModel(
        turns=[("write_file", {"file_path": "/outputs/a.txt", "content": "x"}), "done"]
    )
    agent = harness.wrap(ReAct("s", model, backend=sandbox_module.default_files()), id="none")
    done = await agent.run("go", user="ada", without=["code"])
    assert done.status is RunStatus.SUCCESS, done.error
    assert any(NO_CODE in r for r in results(model))
    model = ScriptedChatModel(
        turns=[("write_file", {"file_path": "/outputs/a.txt", "content": "x"}), "done"]
    )
    agent = harness.wrap(ReAct("s", model, backend=sandbox_module.default_files()), id="boxed")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert boxes.made() and not any("Error" in r for r in results(model))


@pytest.mark.parametrize(
    "kind", ["graph", "react", "deep agent", "graph with sandbox()", "react on sandbox()"]
)
async def test_a_harness_tool_is_named_only_where_offered_and_the_rule_said_once(
    harness: Harness, boxes: FakeSandboxes, kind: str
) -> None:
    """What a run is told names a harness sandbox tool only where it is offered (a framework's
    own shell or file tools are described in their own words), names ``query_result`` only
    once it is offered, and says the one rule of the user's files (``sandbox.GIVEN``) once:
    after the run's instructions, in no tool's description."""
    from deepagents import create_deep_agent

    model = ScriptedChatModel(turns=["hi"])
    if kind == "graph":
        target: Any = graph(model)
    elif kind == "react":
        target = ReAct("s", model)
    elif kind == "deep agent":
        target = create_deep_agent(model=model, tools=[])
    elif kind == "graph with sandbox()":
        target = graph(model)
        setattr(target, TOOLS_ATTRIBUTE, [sandbox(FakeSandboxes()).tools()])
    else:
        target = ReAct("s", model, backend=sandbox(FakeSandboxes()))
    done = await harness.wrap(target, id=f"told-{kind}".replace(" ", "-")).run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    told = offered(model)
    for name in (EXEC, "sandbox_read", "sandbox_write", "query_result"):
        assert name in told or not any(name in d for d in told.values()), (name, kind)
    assert not any(sandbox_module.GIVEN in d for d in told.values()), told
    system = str(model.seen[0][0].content)
    assert system.count(sandbox_module.GIVEN) == 1, system


async def test_the_working_folder_lasts_one_turn_and_says_so(
    harness: Harness, folders: LocalFolders
) -> None:
    """A framework agent's working folder is its run's: deleted as the run ends, and the
    conversation's next turn works in another. A run whose shell the harness gives or turns on
    is told so in the one rule (``sandbox.DELIVERED``), once, after its instructions — never in
    the shell's description, which a fitted window cuts to its first sentence — so nothing
    outside ``outputs/`` is counted on."""
    pwd = ("execute", {"command": "pwd"})
    model = ScriptedChatModel(turns=[pwd, "one", pwd, "two"])
    agent = harness.wrap(ReAct("s", model), id="one-turn")
    for asked in ("first", "second"):
        done = await agent.run(asked, user="ada", thread="t1")
        assert done.status is RunStatus.SUCCESS, done.error
    folders_seen = [
        line
        for seen in model.seen
        for m in seen
        if isinstance(m, ToolMessage)
        for line in str(m.content).splitlines()
        if line.startswith(str(folders.root))
    ]
    assert len(set(folders_seen)) == 2  # one folder a turn
    assert not list(folders.root.glob("trellis-*"))  # each gone with its turn
    assert sandbox_module.LASTS in sandbox_module.DELIVERED
    system = str(model.seen[0][0].content)
    assert system.count(sandbox_module.DELIVERED) == 1, system
    assert sandbox_module.LASTS not in offered(model)["execute"]


async def test_a_deep_agent_of_your_own_is_told_where_the_users_files_go(
    harness: Harness, folders: LocalFolders
) -> None:
    """The library's ``execute`` keeps its own description, and the run is told the one thing
    only the harness knows — which files the user is given (``sandbox.DELIVERED``) — once,
    after its instructions, never in a description of the graph's or its helpers'. Told
    nothing, a model wrote the chart it was asked for in ``/tmp`` and answered that it could
    not hand it over (``bf1-mixed-05`` on Deep Agents)."""
    from deepagents import create_deep_agent
    from deepagents.middleware.filesystem import EXECUTE_TOOL_DESCRIPTION

    from trellis.harness.adapters.langgraph import graph_tools

    model = ScriptedChatModel(turns=["hi"])
    helper: Any = {"name": "scout", "description": "Looks up.", "system_prompt": "Look it up."}
    built = create_deep_agent(model=model, tools=[], subagents=[helper])
    agent = harness.wrap(built, id="deep-told")
    harness.wrap(built, id="deep-told-again")  # wrapped again: said once all the same
    await agent.run("go", user="ada")
    said = offered(model)["execute"]
    assert said.startswith(EXECUTE_TOOL_DESCRIPTION[:60])  # the library's own words, kept
    system = str(model.seen[0][0].content)
    assert system.count(sandbox_module.DELIVERED) == 1, system
    shells = [t for t in graph_tools(built) if getattr(t, "name", None) == "execute"]
    assert len(shells) > 1  # the helpers' too
    assert not any(sandbox_module.GIVEN in t.description for t in shells)
    assert sandbox_module.GIVEN not in sandbox_module.CODE  # nor ReAct's shell's


@pytest.mark.parametrize("bound", [True, False], ids=["its-shell", "no-shell"])
async def test_a_graph_built_by_hand_is_told_where_the_users_files_go(
    harness: Harness, folders: LocalFolders, tmp_path: Path, bound: bool
) -> None:
    """A graph built by hand binding the harness's shell (``h.harness_tools()``) has no
    instructions the harness adds to: it is told which files the user is given
    (``sandbox.DELIVERED``) once, in the run's note before the question — as every other arm
    is after its instructions. Told nothing, a model wrote the report it was asked for in
    ``/tmp`` and gave the user that path. A graph that binds no shell is told nothing of one."""
    from tests.support.adapters import _graph
    from tests.support.arm import arm

    seen: list[Any] = []
    unbound = [] if bound else ["code"]
    target, tools = await _graph(harness, [], tmp_path, [], seen=seen, unbound=unbound)
    agent = arm(harness.wrap(target, id=f"graph-told-{bound}"), tools)
    done = await agent.run("give me the sales report as an HTML file", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    said = "\n".join(str(m.content) for m in seen[0].seen[0])
    assert said.count(sandbox_module.DELIVERED) == (1 if bound else 0), said


@pytest.mark.parametrize("bound", [True, False])
async def test_a_graph_built_by_hand_binding_the_schedule_tools_is_told_the_users_day(
    harness: Harness, folders: LocalFolders, tmp_path: Path, bound: bool
) -> None:
    """A graph built by hand binding the harness's schedule tools has no instructions the
    harness adds to: it is told the day and hour in the user's zone, and the schedules' rules
    (``schedules.dated``), once, in the run's note — as every other arm is. Told nothing, a
    model ran ``date`` in a UTC shell and set a Kolkata user's one-off a day early. A graph
    that binds no schedule tool is told none of it."""
    from tests.integration.test_schedules import in_app
    from tests.support.adapters import _graph
    from tests.support.arm import arm
    from trellis.harness.schedules import FACTS

    seen: list[Any] = []
    unbound = [] if bound else ["runs"]
    target, tools = await _graph(harness, [], tmp_path, [], seen=seen, unbound=unbound)
    agent = arm(harness.wrap(target, id=f"graph-dated-{bound}"), tools)
    done = await in_app(agent, "remind me tomorrow at 9 to call the bank")
    assert done.status is RunStatus.SUCCESS, done.error
    said = "\n".join(str(m.content) for m in seen[0].seen[0])
    assert said.count("(Asia/Kolkata, the user's zone)") == (1 if bound else 0), said
    assert len(re.findall(r"\d\d:00-\d\d:59 \(Asia/Kolkata", said)) == (1 if bound else 0), said
    assert said.count(FACTS) == (1 if bound else 0), said
    assert said.count(sandbox_module.DELIVERED) == 1, said  # the folder line, as before


async def test_a_deep_agents_sub_agents_run_its_own_execute_too(
    harness: Harness, folders: LocalFolders
) -> None:
    from deepagents import create_deep_agent
    from deepagents.middleware.filesystem import supports_execution

    from trellis.harness.adapters.langgraph import _execute_backend, graph_tools

    model = ScriptedChatModel(turns=["hi"])
    helper: Any = {"name": "scout", "description": "Looks up.", "system_prompt": "Look it up."}
    built = create_deep_agent(model=model, tools=[], subagents=[helper])
    harness.wrap(built, id="deep-helpers")
    backends = [b for t in graph_tools(built) if (b := _execute_backend(t)) is not None]
    assert len(backends) > 1 and all(supports_execution(b) for b in backends)


async def test_a_deep_agents_own_routes_stay_as_they_were(
    harness: Harness, folders: LocalFolders, tmp_path: Path
) -> None:
    from deepagents import create_deep_agent
    from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend

    disk = FilesystemBackend(root_dir=tmp_path / "kept", virtual_mode=True)
    own = CompositeBackend(default=StateBackend(), routes={"/kept/": disk}, artifacts_root="/a/")
    model = ScriptedChatModel(turns=["hi"])
    built = create_deep_agent(model=model, tools=[], backend=own)
    agent = harness.wrap(built, id="deep-routes")
    from trellis.harness.adapters.langgraph import _execute_backend, graph_tools

    given = [b for t in graph_tools(built) if (b := _execute_backend(t)) is not None]
    assert agent.codes == "default" and given  # the graph's, and its helper's
    for now in given:
        assert isinstance(now.default, CodeBackend)
        assert now.routes["/kept/"] is disk and now.routes["/"] is own.default
        assert now.artifacts_root == "/a/"


async def test_a_deep_agent_with_permissions_over_its_files_is_given_no_shell(
    harness: Harness, folders: LocalFolders, tmp_path: Path
) -> None:
    """Deep Agents refuses a backend that runs commands beside permissions not scoped to a
    route (a shell reads past them): the harness adds none there either — neither the
    library's ``execute`` nor a tool of its own."""
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend
    from deepagents.middleware.permissions import FilesystemPermission

    rule = FilesystemPermission(operations=["write"], paths=["/reference/**"], mode="deny")
    disk = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    model = ScriptedChatModel(turns=["hi"])
    built = create_deep_agent(
        model=model, tools=[], backend=disk, permissions=[rule], middleware=middleware()
    )
    agent = harness.wrap(built, id="deep-rules")
    assert agent.code is None and agent._code_tools == []
    assert (await agent.run("go", user="ada")).status is RunStatus.SUCCESS
    assert "execute" not in offered(model) and EXEC not in offered(model)


async def test_deny_and_without_code_leave_a_deep_agents_backend_alone() -> None:
    from deepagents import create_deep_agent
    from deepagents.middleware.filesystem import supports_execution

    from trellis.harness.adapters.langgraph import _execute_backend, graph_tools

    def backends(built: Any) -> list[Any]:
        return [b for t in graph_tools(built) if (b := _execute_backend(t)) is not None]

    built = create_deep_agent(model=ScriptedChatModel(turns=["hi"]), tools=[])
    deny().wrap(built, id="denied")
    assert not any(supports_execution(b) for b in backends(built))
    Harness(config=Settings(), memory=False).wrap(built, id="without", without=["code"])
    assert not any(supports_execution(b) for b in backends(built))


async def test_a_graph_built_by_hand_binds_it_with_the_harness_tools(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    from langchain.agents import create_agent

    bound = await harness.harness_tools()
    assert EXEC in {t.name for t in bound}
    model = ScriptedChatModel(turns=[(EXEC, {"command": "echo hand"}), "done"])
    agent = harness.wrap(create_agent(model, tools=bound), id="by-hand")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert any("hand" in r for r in results(model)) and boxes.made()
    assert ("delete", boxes.made()[0]) in boxes.calls  # its run's end finds it


@pytest.mark.parametrize("first", [EXEC, "execute"])
async def test_a_deep_agent_with_a_sandbox_of_its_own_runs_no_command_on_this_machine(
    harness: Harness, folders: LocalFolders, first: str
) -> None:
    """The wiring the docs give a Deep Agent with a sandbox of its own —
    ``create_deep_agent(model, tools=await h.harness_tools(), **sandbox().deep_agent())`` —
    lists the harness's ``sandbox_exec`` beside Deep Agents' ``execute``. The agent brings its
    shell, so the harness gave it none (``Agent.code``): ``sandbox_exec`` refuses, saying so,
    in whichever order the model calls the two, and no command runs on this machine."""
    from deepagents import create_deep_agent

    own = FakeSandboxes()
    other = "execute" if first == EXEC else EXEC
    turns = [(first, {"command": f"echo {first}"}), (other, {"command": f"echo {other}"}), "done"]
    model = ScriptedChatModel(turns=turns)
    built = create_deep_agent(
        model=model, tools=await harness.harness_tools(), **sandbox(own).deep_agent()
    )
    agent = harness.wrap(built, id="boxed")
    assert agent.code is None
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert [c for c in own.commands if c.startswith("echo")] == ["echo execute"]
    assert not folders.root.exists()  # no folder of the run's on this machine
    assert any(NOT_GIVEN in r for r in results(model))
    assert EXEC not in offered(model) and "execute" in offered(model)  # one shell listed


async def test_a_deep_agent_given_the_harness_tools_runs_its_own_execute_alone(
    harness: Harness, folders: LocalFolders
) -> None:
    """A Deep Agent of your own whose backend runs no command, given ``h.harness_tools()`` (its
    skills tools, say): its shell is Deep Agents' ``execute``, which the harness turns on in
    the run's folder. ``sandbox_exec``, bound beside it, is not its shell: the model is not
    offered it, and a call of it is refused; ``execute`` runs."""
    from deepagents import create_deep_agent

    turns: list[Any] = [
        (EXEC, {"command": "echo bound"}),
        ("execute", {"command": "echo $((6 * 7))"}),
        "done",
    ]
    model = ScriptedChatModel(turns=turns)
    built = create_deep_agent(
        model=model, tools=await harness.harness_tools(), middleware=middleware()
    )
    agent = harness.wrap(built, id="deep-bound")
    assert agent.codes == "default" and agent._code_tools == []
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "execute" in offered(model) and EXEC not in offered(model)
    said = results(model)
    assert any(NOT_GIVEN in r for r in said) and not any("bound" in r for r in said)
    assert any("42" in r for r in said)


async def test_a_deep_agent_with_permissions_runs_no_command_with_the_harness_tools(
    harness: Harness, folders: LocalFolders, tmp_path: Path
) -> None:
    """Deep Agents gives no shell beside file permissions not scoped to a route (a shell reads
    past them), and neither does the harness: its ``sandbox_exec``, bound by hand
    (``h.harness_tools()``), refuses there too."""
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend
    from deepagents.middleware.permissions import FilesystemPermission

    rule = FilesystemPermission(operations=["read"], paths=["/secret/**"], mode="deny")
    disk = FilesystemBackend(root_dir=tmp_path / "disk", virtual_mode=True)
    model = ScriptedChatModel(turns=[(EXEC, {"command": "echo read past"}), "done"])
    built = create_deep_agent(
        model=model, tools=await harness.harness_tools(), backend=disk, permissions=[rule]
    )
    agent = harness.wrap(built, id="deep-rules")
    assert agent.code is None
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert not folders.root.exists()
    [said] = results(model)
    assert NOT_GIVEN in said and "read past" not in said


class NoHostedTools(ScriptedModel):
    """A model whose API takes function tools only, as the SDK's chat completions model does
    (it refuses a hosted tool before it asks) and as an OpenAI model without the shell tool
    does (its request is answered 400)."""

    def __init__(self, turns: list[Any], refusal: Exception) -> None:
        super().__init__(turns)
        self.refusal = refusal
        self.refused = 0

    def _refuse(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        tools = kwargs.get("tools", args[3] if len(args) > 3 else ())
        if any(type(t).__name__ == "ShellTool" for t in tools):
            self.refused += 1
            raise self.refusal

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse(args, kwargs)
        return await super().get_response(*args, **kwargs)

    async def stream_response(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        self._refuse(args, kwargs)
        async for event in super().stream_response(*args, **kwargs):
            yield event


def _refusals() -> list[Exception]:
    import httpx
    from agents.exceptions import UserError
    from openai import BadRequestError

    request = httpx.Request("POST", "https://api.openai.test/v1/responses")
    answered: Any = httpx.Response(400, request=request, json={"error": {"message": "no shell"}})
    refused = BadRequestError("Tool 'shell' is not supported.", response=answered, body={})
    return [UserError("Hosted tools are not supported with the ChatCompletions API."), refused]


async def test_an_openai_agent_runs_the_sdks_own_shell(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """An OpenAI agent with no shell of its own, on a model that takes the SDK's hosted tools,
    is given the SDK's own ``ShellTool`` — the library's tool, in the run's working folder —
    in place of the harness's ``sandbox_exec``: governed and recorded as one it brings, its
    run told where its files go once, after its instructions."""
    from tests.integration.test_openai_agents_features import shell_call, shell_said
    from trellis.harness.sandbox import DELIVERED

    turns = [Items(shell_call("echo openai")), Items(shell_call("echo again", "call_2")), "done"]
    model = ScriptedModel(turns)
    agent = harness.wrap(Agent(name="analyst", model=model), id="openai-shell")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "shell" in model.tools[0] and EXEC not in model.tools[0]
    assert boxes.commands[-2:] == ["echo openai", "echo again"] and len(boxes.made()) == 1
    said = shell_said(model)
    assert len(said) == 2 and not any(DELIVERED in s for s in said)
    assert str(model.system[0]).count(DELIVERED) == 1  # where its files go: said once


async def test_an_agent_handed_off_to_runs_the_same_shell(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """The agent a run hands off to answers in the first one's place, so it is offered the
    harness's own tools as the first one is: the SDK's ``ShellTool`` too, in the run's one
    working folder. The team's agents are not changed."""
    from tests.integration.test_openai_agents_features import shell_call

    model = ScriptedModel([("transfer_to_billing", {}), Items(shell_call("echo billing")), "done"])
    billing = Agent(name="billing", model=model)
    desk = Agent(name="desk", model=model, handoffs=[billing])
    done = await harness.wrap(desk, id="openai-handoff-shell").run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "shell" in model.tools[0] and "shell" in model.tools[1]
    assert boxes.commands[-1:] == ["echo billing"] and len(boxes.made()) == 1
    assert billing.tools == [] and desk.tools == []


async def test_an_agent_handed_off_to_with_no_shell_is_told_nothing_of_commands(
    harness: Harness,
) -> None:
    """A run whose agent brings a sandbox of the app's (``sandbox().tools()``) hands off to an
    agent offered no tool that runs commands (the harness's own tools only): the first is told
    where its commands start and which files the user is given (``sandbox.DELIVERED``), once,
    after its instructions; the one handed off to is told nothing of commands or a working
    folder it has no tool for."""
    from tests.support.arm import arm
    from trellis.harness.sandbox import DELIVERED, WORKS_IN

    model = ScriptedModel([("transfer_to_writer", {}), "done"])
    writer = Agent(name="writer", model=model)
    desk = Agent(name="desk", model=model, handoffs=[writer])
    agent = arm(harness.wrap(desk, id="openai-handoff-unboxed"), [sandbox(FakeSandboxes()).tools()])
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert EXEC in model.tools[0] and EXEC not in model.tools[1], model.tools
    assert str(model.system[0]).count(DELIVERED) == 1, model.system[0]
    assert WORKS_IN not in str(model.system[1]), model.system[1]


async def test_an_agent_handed_off_to_with_the_runs_shell_is_told_of_its_folder(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """The agent a run hands off to is offered the harness's shell as the first one is (the
    SDK's ``ShellTool``): each is told where its files go, once, after its instructions."""
    from trellis.harness.sandbox import DELIVERED

    model = ScriptedModel([("transfer_to_billing", {}), "done"])
    billing = Agent(name="billing", model=model)
    desk = Agent(name="desk", model=model, handoffs=[billing])
    done = await harness.wrap(desk, id="openai-handoff-told").run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "shell" in model.tools[0] and "shell" in model.tools[1]
    assert [str(s).count(DELIVERED) for s in model.system[:2]] == [1, 1], model.system


@pytest.mark.parametrize("refusal", _refusals(), ids=["sdk", "api"])
async def test_an_openai_agent_whose_model_refuses_the_shell_gets_sandbox_exec(
    harness: Harness, boxes: FakeSandboxes, refusal: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that takes no hosted shell (the SDK refuses it for a chat completions model; an
    OpenAI model without the tool answers 400) refuses the run's first request: nothing has
    run, so the harness asks again with ``sandbox_exec`` in the shell's place, says so, and
    remembers it for that model — its next run asks once."""
    from trellis.harness.adapters import openai_agents

    monkeypatch.setattr(openai_agents, "_SHELL_REFUSED", set())
    model = NoHostedTools([(EXEC, {"command": "echo openai"}), "done"] * 2, refusal)
    agent = harness.wrap(Agent(name="analyst", model=model), id="openai-fallback")
    events = [e async for e in agent.stream("go", user="ada")]
    assert events[-1].outcome is not None and events[-1].outcome.value == "success", events[-1]
    warned = [e.data["message"] for e in events if e.data.get("code") == "openai_shell"]
    assert len(warned) == 1 and EXEC in warned[0]
    assert model.refused == 1 and EXEC in model.tools[0] and "shell" not in model.tools[0]
    assert boxes.commands[-1] == "echo openai"
    again = await agent.run("go", user="ada")  # remembered: the shell is not offered again
    assert again.status is RunStatus.SUCCESS and model.refused == 1


async def test_a_run_that_is_not_streamed_falls_back_the_same_way(
    harness: Harness, boxes: FakeSandboxes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``agent.run`` as ``agent.stream``: refused once, asked again with ``sandbox_exec``, and
    the model remembered by its name — a model named as a string, or the SDK's default, is
    remembered by that name."""
    from trellis.harness.adapters import openai_agents

    monkeypatch.setattr(openai_agents, "_SHELL_REFUSED", set())
    model = NoHostedTools([(EXEC, {"command": "echo openai"}), "done"], _refusals()[0])
    agent = harness.wrap(Agent(name="analyst", model=model), id="openai-fallback-run")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert model.refused == 1 and boxes.commands[-1] == "echo openai"
    assert {"NoHostedTools:"} == openai_agents._SHELL_REFUSED
    assert openai_agents._shell_key(Agent(name="a", model="gpt-x"), {}) == "gpt-x"
    assert openai_agents._shell_key(Agent(name="a"), {}) == "default"


async def test_an_error_that_is_not_the_shells_is_the_runs(
    harness: Harness, boxes: FakeSandboxes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a refusal the shell's absence cures is one: a model that fails the same way
    without it fails the run with its own error, and is not remembered as refusing the shell."""
    from agents.exceptions import UserError

    from trellis.harness.adapters import openai_agents

    class Broken(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            raise UserError("the model is misconfigured")

    monkeypatch.setattr(openai_agents, "_SHELL_REFUSED", set())
    agent = harness.wrap(Agent(name="analyst", model=Broken([])), id="openai-broken")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.ERROR and done.error is not None
    assert "misconfigured" in done.error.message and set() == openai_agents._SHELL_REFUSED


def test_a_chat_completions_model_is_given_sandbox_exec_without_asking(harness: Harness) -> None:
    """The SDK refuses its hosted tools for its chat completions model — every model that is
    not OpenAI's own: there the shell is ``sandbox_exec`` from the first request."""
    from agents import OpenAIChatCompletionsModel
    from openai import AsyncOpenAI

    from trellis.harness.adapters.openai_agents import keeps_thread

    chat = OpenAIChatCompletionsModel("m", AsyncOpenAI(api_key="k", base_url="http://m.test/v1"))
    assert not keeps_thread(harness.model_gateway, Agent(name="a", model=chat), {})


async def test_a_function_calls_it_by_name(harness: Harness, boxes: FakeSandboxes) -> None:
    async def work(input: str, agent: Runtime) -> str:
        ran = await agent.tools.call(EXEC, command="echo fn")
        return str(ran["stdout"])

    done = await harness.wrap(work, id="fn").run("go", user="ada")
    assert done.answer == "fn", done.error
    assert boxes.made()


def test_claude_code_and_kimi_keep_their_own_shells(
    harness: Harness, boxes: FakeSandboxes, tmp_path: Path
) -> None:
    from claude_agent_sdk import ClaudeAgentOptions

    claude = harness.wrap(ClaudeAgentOptions(cwd=str(tmp_path)), id="claude")
    kimi_agent = harness.wrap(kimi(sandbox=sandbox(FakeSandboxes())), id="kimi")
    assert (claude.code, claude.codes) == (None, "own")
    assert (kimi_agent.code, kimi_agent.codes) == (None, "own")


# --------------------------------------------------------------------------- opting out
async def test_a_backend_given_wins(harness: Harness, boxes: FakeSandboxes) -> None:
    theirs = FakeSandboxes()
    model = ScriptedChatModel(turns=[("execute", {"command": "echo theirs"}), "done"])
    agent = harness.wrap(ReAct("s", model, backend=sandbox(theirs)), id="theirs")
    assert agent.code is None and agent.codes == "own"
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert theirs.made() and boxes.calls == []


async def test_a_sandbox_among_its_tools_wins(harness: Harness, boxes: FakeSandboxes) -> None:
    theirs = FakeSandboxes()
    model = ScriptedChatModel(turns=[(EXEC, {"command": "echo theirs"}), "done"])
    built = graph(model)
    setattr(built, TOOLS_ATTRIBUTE, [sandbox(theirs).tools()])
    agent = harness.wrap(built, id="declared")
    assert agent.code is None
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert theirs.made() and boxes.calls == []


async def test_a_sandbox_a_function_adds_wins(harness: Harness, boxes: FakeSandboxes) -> None:
    theirs = FakeSandboxes()

    async def work(input: str, agent: Runtime) -> str:
        await agent.tools.use(sandbox(theirs).tools())
        return str((await agent.tools.call(EXEC, command="echo theirs"))["stdout"])

    done = await harness.wrap(work, id="adds").run("go", user="ada")
    assert done.answer == "theirs", done.error
    assert theirs.made() and boxes.calls == []


async def test_a_sandbox_a_function_adds_after_the_default_ran_runs_nothing_there(
    harness: Harness, folders: LocalFolders
) -> None:
    """A run works in one sandbox: once the harness's own ran a command, a sandbox the function
    adds after refuses its calls — it does not run them in the run's folder on this machine."""
    theirs = FakeSandboxes()

    async def work(input: str, agent: Runtime) -> str:
        await agent.tools.call(EXEC, command="echo here")  # the harness's own, on this machine
        await agent.tools.use(sandbox(theirs).tools())
        return str(await agent.tools.call(EXEC, command="echo theirs"))

    done = await harness.wrap(work, id="adds-late").run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "is a local sandbox, and its tools make fake sandboxes" in str(done.answer)
    assert "theirs" not in str(done.answer).replace("echo theirs", "")
    assert theirs.calls == [] and theirs.commands == []
    assert not list(folders.root.glob("trellis-*"))  # its end deletes its folder all the same


async def test_a_pause_leaves_the_runs_sandbox_to_the_provider_that_made_it(
    harness: Harness, folders: LocalFolders
) -> None:
    """A run that pauses after its function added a sandbox of its own, its commands having run
    in the harness's: the sandbox the run worked in is not snapshotted or paused through the
    added one's provider, which did not make it."""
    theirs = PausingSandboxes()

    async def work(input: str, agent: Runtime) -> str:
        await agent.tools.call(EXEC, command="echo here")
        await agent.tools.use(sandbox(theirs).tools())
        return str(await agent.ask("Go on?"))

    agent = harness.wrap(work, id="adds-then-asks")
    paused = await agent.run("go", user="ada")
    assert paused.interrupt is not None, paused.error
    assert theirs.calls == []
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="y", reviewer="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert theirs.calls == [] and not list(folders.root.glob("trellis-*"))


def test_an_openai_agent_with_its_own_code_gets_none(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    hosted = CodeInterpreterTool(
        tool_config={"type": "code_interpreter", "container": {"type": "auto"}}
    )
    agent = harness.wrap(Agent(name="a", model=ScriptedModel(["x"]), tools=[hosted]), id="ci")
    assert (agent.code, agent.codes) == (None, "own")


async def test_without_code_offers_none(harness: Harness, boxes: FakeSandboxes) -> None:
    model = ScriptedChatModel(turns=["no code"])
    agent = harness.wrap(ReAct("s", model), id="off", without=["code"])
    assert agent.code is None
    assert (await agent.run("hi", user="ada")).status is RunStatus.SUCCESS
    assert "execute" not in offered(model)
    plain = ScriptedChatModel(turns=["no code"])
    other = harness.wrap(graph(plain), id="off-graph", without=["code"])
    assert other.code is None and other._code_tools == []
    assert (await other.run("hi", user="ada")).status is RunStatus.SUCCESS
    assert EXEC not in offered(plain)


async def test_a_run_without_code_is_offered_none(harness: Harness, boxes: FakeSandboxes) -> None:
    model = ScriptedChatModel(turns=["no code", "no code"])
    agent = harness.wrap(ReAct("s", model), id="run-off")
    assert (await agent.run("hi", user="ada", without=["code"])).status is RunStatus.SUCCESS
    assert "execute" not in offered(model)
    plain = ScriptedChatModel(turns=["no code"])
    other = harness.wrap(graph(plain), id="run-off-graph")
    assert (await other.run("hi", user="ada", without=["code"])).status is RunStatus.SUCCESS
    assert EXEC not in offered(plain)


async def test_deny_adds_nothing(boxes: FakeSandboxes) -> None:
    h = deny()
    model = ScriptedChatModel(turns=["no code"])
    react = h.wrap(ReAct("s", model), id="react")
    plain = h.wrap(graph(ScriptedChatModel(turns=["x"])), id="graph")
    assert (react.code, plain.code, plain._code_tools) == (None, None, [])
    assert (await react.run("hi", user="ada")).status is RunStatus.SUCCESS
    assert "execute" not in offered(model)
    assert EXEC not in {t.name for t in await h.harness_tools()}
    assert boxes.calls == []


async def test_a_command_in_a_run_without_code_is_refused() -> None:
    assert (await CodeBackend().aexecute("echo hi")).output == NO_CODE  # outside a run too


# --------------------------------------------------------------------------- scratch, not asked
async def test_files_written_in_the_runs_own_sandbox_need_no_approval(harness: Harness) -> None:
    """``ReAct(backend=sandbox())``: Deep Agents' ``write_file`` (and ``edit_file``,
    ``delete``) on the run's own sandbox are its scratch work — governed and recorded, never a
    person's approval — and its next step reads the file back (an unattended run paused on
    every note it wrote). The sandbox is the run's: a later run starts another."""
    provider = FakeSandboxes()
    model = ScriptedChatModel(
        turns=[
            ("write_file", {"file_path": "/notes/x.md", "content": "stock: 14"}),
            ("execute", {"command": "cat /notes/x.md"}),  # the fake runs no Python: its reads
            "it says 14",
        ]
    )
    agent = harness.wrap(ReAct("s", model, backend=sandbox(provider)), id="notes")
    done = await agent.run("note the stock, then read it", user="ada")
    assert done.status is RunStatus.SUCCESS, (done.status, done.error)
    assert any("stock: 14" in r for r in results(model)), results(model)


@pytest.mark.parametrize("family", ["function", "graph", "openai"])
async def test_sandbox_exec_and_write_need_no_approval(harness: Harness, family: str) -> None:
    box = sandbox(FakeSandboxes())
    calls: list[tuple[str, dict[str, Any]]] = [
        ("sandbox_write", {"path": "a.txt", "content": "x"}),
        (EXEC, {"command": "echo ran"}),
    ]
    if family == "function":

        async def work(input: str, agent: Runtime) -> str:
            await agent.tools.use(box.tools())
            for name, args in calls:
                await agent.tools.call(name, **args)
            return "done"

        target: Any = work
    elif family == "graph":
        target = graph(ScriptedChatModel(turns=[*calls, "done"]))
        setattr(target, TOOLS_ATTRIBUTE, [box.tools()])
    else:
        target = Agent(name="a", model=ScriptedModel([*calls, "done"]))
        setattr(target, TOOLS_ATTRIBUTE, [box.tools()])
    done = await harness.wrap(target, id=f"exec-{family}").run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, (done.status, done.error)


async def test_a_real_write_still_asks(harness: Harness) -> None:
    from trellis import tool

    @tool(side_effects="write")
    async def send(to: str) -> str:
        """Send the report."""
        return "sent"

    model = ScriptedChatModel(turns=[("send", {"to": "cfo"}), "sent"])
    done = await harness.wrap(
        ReAct("s", model, tools=[send], backend=sandbox(FakeSandboxes())), id="w"
    ).run("send it", user="ada")
    assert done.status is RunStatus.PAUSED


# --------------------------------------------------------------------------- what brings its own
def test_what_runs_code_in_an_agent_is_read_from_it(harness: Harness, boxes: FakeSandboxes) -> None:
    """``Adapter.code``: a Deep Agent on a backend that runs commands, LangChain's shell, an
    OpenAI run config's sandbox (an object or a dict) — each its own; ReAct's ``CodeBackend``
    the default's; a graph with neither none."""
    from deepagents import create_deep_agent
    from langchain.agents import create_agent
    from langchain.agents.middleware import ShellToolMiddleware

    model = ScriptedChatModel(turns=["x"])
    own_box = create_deep_agent(model=model, tools=[], **sandbox(FakeSandboxes()).deep_agent())
    shell = create_agent(model, tools=[], middleware=[ShellToolMiddleware()])
    adapter = harness.wrap(graph(model), id="plain").adapter
    assert adapter.code(own_box, {}) == "own"
    assert adapter.code(shell, {}) == "own"
    assert adapter.code(ReAct("s", model), {}) == "default"
    assert adapter.code(graph(model), {}) == "none"
    openai = harness.wrap(Agent(name="a", model=ScriptedModel(["x"])), id="oa")
    assert openai.codes == "none" and openai.code is not None
    given = {"run_config": {"sandbox": object()}}
    assert openai.adapter.code(openai.target, given) == "own"
    assert openai.adapter.code(openai.target, {"run_config": None}) == "none"


async def test_codes_backend_refuses_synchronously_and_names_itself() -> None:
    from trellis.contracts import ConfigurationError

    backend = CodeBackend()
    assert backend.id == "trellis-code"
    with pytest.raises(ConfigurationError, match="asynchronously"):
        backend.execute("echo hi")


async def test_a_tool_of_the_runs_own_stays_beside_the_default(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """``agent.tools.use``: a tool of the same name stays as it was, but the default's code
    tool gives way to a sandbox the run adds."""
    from trellis import tool

    @tool(side_effects="read")
    async def lookup(q: str) -> str:
        """Look it up."""
        return "first"

    @tool(name="lookup", side_effects="read")
    async def other(q: str) -> str:
        """Look it up again."""
        return "second"

    async def work(input: str, agent: Runtime) -> str:
        await agent.tools.use(lookup)
        await agent.tools.use(other)
        return str(await agent.tools.call("lookup", q="x"))

    assert (await harness.wrap(work, id="kept").run("go", user="ada")).answer == "first"


@pytest.mark.parametrize("family", ["react", "graph"])
async def test_the_shell_says_the_timeout_its_sandbox_has(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """The shell the harness gives an agent by itself says when a command is stopped: its
    sandbox's own ``call_timeout``, not the default's — ``ReAct``'s ``execute`` and a graph's
    ``sandbox_exec`` alike."""
    monkeypatch.setitem(
        sandbox_module._DEFAULT, "default", sandbox(FakeSandboxes(), call_timeout=30)
    )
    model = ScriptedChatModel(turns=["hi"])
    target = ReAct("s", model) if family == "react" else graph(model)
    done = await harness.wrap(target, id=f"timed-{family}").run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    said = offered(model)["execute" if family == "react" else EXEC]
    assert said == CODE.format(timeout=30) and "stopped after 30 s" in said


async def test_a_symlink_out_of_the_working_folder_reaches_what_its_shell_reaches(
    harness: Harness, folders: LocalFolders, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The working folder's route keeps a path to the run's folder by its name (``..``, an
    absolute path, another run's folder are refused), not by where a symlink in it leads: a
    file tool reads through a link the run's command made exactly what that command reads
    through it. That folder's shell is the run's own, with no isolation layer
    (``default_sandbox``), so the link gives the file tools no reach the shell has not; a
    sandbox on another provider (an isolation layer, Docker) reads every path inside its own
    box, the route checking nothing of it."""
    from deepagents import create_deep_agent

    monkeypatch.setattr(sandbox_module, "name_of", lambda run: "trellis-fixed")
    outside = tmp_path / "outside.txt"
    outside.write_text("beyond the folder")
    turns: list[Any] = [
        ("execute", {"command": f"ln -s {outside} outputs/link.txt && cat outputs/link.txt"}),
        ("read_file", {"file_path": "/outputs/link.txt"}),
        "done",
    ]
    model = ScriptedChatModel(turns=turns)
    agent = harness.wrap(create_deep_agent(model=model, tools=[]), id="linked")
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    said = [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert "beyond the folder" in said[0] and "beyond the folder" in said[1], said


async def test_an_openai_agent_with_the_sdks_own_shell_is_told_a_kept_result_is_a_file_there(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """The SDK's ``ShellTool`` the harness gives runs in the run's sandbox, which holds every
    kept result (``SandboxSource.with_results``): the result's note says the file is there for
    that shell, as it says it for ``sandbox_exec``."""
    from tests.integration.test_large_data import KEPT, inventory
    from tests.support.arm import arm
    from trellis.harness.tools import results

    model = ScriptedModel([("inventory", {}), "done"])
    agent = arm(harness.wrap(Agent(name="analyst", model=model), id="openai-kept"), [inventory])
    done = await agent.run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "shell" in model.tools[0]
    [stub] = model.outputs()
    assert results.CODE.format(path=KEPT, tool="shell") in str(stub), str(stub)[:1_000]
