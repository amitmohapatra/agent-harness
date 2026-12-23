"""A skill's scripts and references where its agent's commands run: the skills a run's model read
(``load_skill``; Deep Agents' ``read_file`` of one's file) or a command names are in the
harness's sandbox at ``/skills/<name>/``, each file where the skill has it
(``SandboxSource.with_skills``), and ``load_skill`` names that folder where the run's commands
run there (``sandbox.holds_skills``) — so a skill's script runs by the path its model was told
and reads the files beside it, in every framework whose shell is the harness's: ``ReAct``'s
own, ``ReAct(backend=sandbox())``, a Deep Agent's on ``deep_agent(sandbox())`` or the shell the
harness turns on for it, a LangGraph graph's and an OpenAI agent's ``sandbox_exec``. Kimi Code
runs one from its own skills folder (``RunHome.skills``), written into a sandbox that does not
see it (``Sandboxed._skills_named``).

Each model takes the skill's folder from what it was sent (``{skill}`` in a call is filled with
it): the folder is never written into the script. The script totals a data file beside it, so
its answer cannot come from any text the model saw."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.middleware.filesystem import _route_host_path_prompt
from langchain_core.messages import ToolMessage

from tests.support.arm import declaring
from tests.support.chat_model import ScriptedChatModel
from tests.support.kimi import PlannedEndpoint, detached, kimi_target, needs_kimi, text_of
from tests.support.openai_model import ScriptedModel
from tests.support.sandbox import FakeSandboxes
from tests.support.skill_files import (
    FORMAT,
    LOGO,
    LOGO_SAID,
    RUN,
    RUN_LOGO,
    SKILL,
    TOTAL,
    ToldChatModel,
    skill_folder,
    told,
)
from tests.support.skills import SkillStore
from trellis import Harness, ReAct, Settings, deep_agent, middleware, sandbox, tool
from trellis import skills as sk
from trellis.contracts import RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness.sandbox import holds_skills, read_skill
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.skills import IN_SANDBOX, MAX_FILE, combine

pytestmark = pytest.mark.host_execution


def results(model: ScriptedChatModel) -> list[str]:
    """What each call of the run's last model call answered, in order."""
    return [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]


@pytest.fixture
def folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LocalFolders:
    """The harness's own default shell, its runs' folders under the test's."""
    provider = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(provider))
    return provider


def harness(tmp: Path) -> Harness:
    return Harness(config=Settings(files_url=(tmp / "files").as_uri()), memory=False)


# --------------------------------------------------------------------------- LangGraph
LOADED = [
    ("load_skill", {"name": "report"}),
    ("load_skill", {"name": "report", "path": "references/format.md"}),
]


@pytest.mark.parametrize("given", ["its own", "sandbox()"])
async def test_react_runs_a_skills_script_where_load_skill_says_it_is(
    given: str, folders: LocalFolders, tmp_path: Path
) -> None:
    """``ReAct``'s ``execute`` on its own shell, and on ``backend=sandbox()``: ``load_skill``
    names the folder the skill is in for a command, and its script runs there."""
    model = ToldChatModel(turns=[*LOADED, ("execute", {"command": RUN}), "done"])
    box: dict[str, Any] = {"backend": sandbox(LocalFolders(tmp_path / "box"))}
    backend = box if given == "sandbox()" else {}
    async with harness(tmp_path) as h:
        agent = h.wrap(
            ReAct("Work.", model, skills=sk.directory(skill_folder(tmp_path)), **backend),
            id="react",
        )
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    loaded, reference, ran = results(model)
    assert IN_SANDBOX.format(folder="/skills/report") in loaded
    assert FORMAT in reference
    assert TOTAL in ran, ran


@pytest.mark.parametrize("given", ["sandbox()", "the harness's shell"])
async def test_a_deep_agent_runs_a_skills_script_by_the_path_its_listing_gives(
    given: str, folders: LocalFolders, tmp_path: Path
) -> None:
    """Deep Agents' own skills mechanism lists ``/skills/report/SKILL.md`` and tells the model
    to run a skill's script by its absolute path: the script runs there, on
    ``deep_agent(sandbox())`` and on the shell the harness turns on for a graph whose backend
    runs none."""
    from deepagents import create_deep_agent

    model = ToldChatModel(
        turns=[
            ("read_file", {"file_path": f"{SKILL}/SKILL.md"}),
            ("read_file", {"file_path": f"{SKILL}/references/format.md"}),
            ("execute", {"command": RUN}),
            "done",
        ]
    )
    box = sandbox(LocalFolders(tmp_path / "box")) if given == "sandbox()" else None
    async with harness(tmp_path) as h:
        built = deep_agent(box, skills=sk.directory(skill_folder(tmp_path)))
        agent = h.wrap(create_deep_agent(model=model, **built), id="deep")
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    instructions, reference, ran = results(model)
    assert "Run scripts/total.py" in instructions and FORMAT in reference
    assert TOTAL in ran, ran


async def test_a_deep_agents_command_naming_a_skill_finds_it_unread(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """A command naming a skill's folder finds the skill there though the model never read a
    file of it: the folder its listing gave is enough."""
    from deepagents import create_deep_agent

    model = ToldChatModel(turns=[("execute", {"command": RUN}), "done"])
    async with harness(tmp_path) as h:
        box = sandbox(LocalFolders(tmp_path / "b"))
        built = deep_agent(box, skills=sk.directory(skill_folder(tmp_path)))
        agent = h.wrap(create_deep_agent(model=model, **built), id="deep-unread")
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    [ran] = results(model)
    assert TOTAL in ran, ran


@pytest.mark.parametrize("built", ["harness_tools", "middleware"])
async def test_a_graphs_sandbox_exec_runs_a_skills_script(
    built: str, folders: LocalFolders, tmp_path: Path
) -> None:
    """A LangGraph graph with no shell of its own — ``create_agent`` bound
    ``h.harness_tools()`` and the skill tools (``skills.tools``), or with the harness's
    middleware (``middleware(skills=)``) — gets ``sandbox_exec``: a loaded skill's script runs
    there, by the folder ``load_skill`` named."""
    from langchain.agents import create_agent

    model = ToldChatModel(turns=[*LOADED, ("sandbox_exec", {"command": RUN}), "done"])
    src = sk.directory(skill_folder(tmp_path))
    async with harness(tmp_path) as h:
        if built == "harness_tools":
            graph = create_agent(model, tools=[*await h.harness_tools(), *sk.tools(src)])
        else:
            graph = create_agent(model, tools=[], middleware=middleware(skills=src))
        agent = h.wrap(graph, id=f"graph-{built}")
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    loaded, reference, ran = results(model)
    assert IN_SANDBOX.format(folder="/skills/report") in loaded and FORMAT in reference
    assert TOTAL in ran, ran


# --------------------------------------------------------------------------- OpenAI Agents
@pytest.mark.parametrize("first", [None, "tone", "report"])
async def test_an_openai_specialists_command_finds_the_skill_it_carries(
    folders: LocalFolders, tmp_path: Path, first: str | None
) -> None:
    """A team where each agent carries skills of its own: a specialist's skill is at its folder
    for its command, though the first agent carries none, or others. Where both carry one of that name
    the folder would hold either: the command is refused, saying so."""
    from agents import Agent

    from tests.integration.test_openai_agents_features import shell_call, shell_said
    from tests.support.openai_model import Items

    other = SkillStore("other")
    other.put(first or "", "Be brief.", description="How we write.")
    model = ScriptedModel(
        [
            ("transfer_to_sales", {}),
            ("load_skill", {"name": "report"}),
            Items(shell_call(RUN.replace(SKILL, "/skills/report"))),
            "done",
        ]
    )
    theirs = sk.function_tools(sk.directory(skill_folder(tmp_path)))
    sales = Agent(name="sales", model=model, tools=theirs)
    given = sk.function_tools(other) if first else []
    desk = Agent(name="desk", model=model, tools=given, handoffs=[sales])
    async with harness(tmp_path) as h:
        done = await h.wrap(desk, id=f"team-{first}").run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    ran = shell_said(model)[-1]
    assert ("different skills named report" in ran) if first == "report" else (TOTAL in ran), ran


async def test_an_openai_agents_sandbox_exec_runs_a_skills_script(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """An OpenAI agent with no shell of its own gets the SDK's own ``ShellTool`` on the
    harness's working folder (``sandbox_exec`` where its model refuses that) and the skill
    tools: a loaded skill's script runs there, by the folder ``load_skill`` named."""
    from agents import Agent

    from tests.integration.test_openai_agents_features import shell_call, shell_said
    from tests.support.openai_model import Items

    folder = "/skills/report"
    model = ScriptedModel(
        [
            ("load_skill", {"name": "report"}),
            ("load_skill", {"name": "report", "path": "references/format.md"}),
            Items(shell_call(RUN.replace(SKILL, folder))),
            "done",
        ]
    )
    async with harness(tmp_path) as h:
        given = sk.function_tools(sk.directory(skill_folder(tmp_path)))
        target = Agent(name="plain", instructions="Work.", model=model, tools=given)
        agent = h.wrap(target, id="openai")
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    loaded, reference = (str(o) for o in model.outputs()[:2])
    assert IN_SANDBOX.format(folder=folder) in loaded and FORMAT in reference
    ran = shell_said(model)[-1]
    assert TOTAL in ran, ran


async def test_an_openai_sandbox_agent_runs_a_skills_script_where_its_load_skill_put_it(
    tmp_path: Path,
) -> None:
    """The SDK's own ``Skills`` capability: its ``load_skill`` copies the whole skill into its
    sandbox (``skills_openai``) at the path it answers with, and the script runs there."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    folder = re.compile(r"'path': '([^']*report)'")

    class Told(ScriptedModel):
        def _next(self, input: Any, system: str | None) -> list[Any]:
            found = folder.findall(str(input))
            turn = self.turns[0] if self.turns else None
            args = turn[1] if isinstance(turn, tuple) else None
            if found and isinstance(turn, tuple) and isinstance(args, dict):
                made = {k: v.replace(SKILL, found[-1]) for k, v in args.items()}
                self.turns[0] = (turn[0], made)
            return super()._next(input, system)

    model = Told(
        [
            ("load_skill", {"skill_name": "report"}),
            ("exec_command", {"cmd": f"cat {SKILL}/references/format.md; {RUN}"}),
            "done",
        ]
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    skills = sk.openai(sk.directory(skill_folder(tmp_path)))
    target = SandboxAgent(
        name="box", instructions="Work.", model=model, capabilities=[Shell(), skills]
    )
    # the SDK's own tools say nothing of what they do: the deployment's catalog does
    given = Harness(config=Settings(host_execution="allow"), memory=False)
    async with declaring(given, load_skill="read", exec_command="read") as h:
        agent = h.wrap(target, id="oa-box", framework_options={"run_config": config})
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    loaded, ran = (str(o) for o in model.outputs())
    assert "'status': 'loaded'" in loaded
    assert FORMAT in ran and TOTAL in ran, ran


async def test_an_openai_sandbox_agents_load_skill_says_where_its_skills_paths_are_in_its_own(
    tmp_path: Path,
) -> None:
    """H39: where the run's commands run in the SDK's own sandbox (its ``Shell``, no shell of
    the harness's), ``load_skill`` answers the SDK's folder (``.agents/report``) and says that
    the skill's ``/skills/report/`` paths (the harness's folder, which a skill's text names)
    are there."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    model = ScriptedModel([("load_skill", {"skill_name": "report"}), "done"])
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    skills = sk.openai(sk.directory(skill_folder(tmp_path)))
    target = SandboxAgent(
        name="box", instructions="Work.", model=model, capabilities=[Shell(), skills]
    )
    given = Harness(config=Settings(host_execution="allow"), memory=False)
    async with declaring(given, load_skill="read") as h:
        agent = h.wrap(target, id="oa-own", framework_options={"run_config": config})
        done = await agent.run("show the format", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    loaded = str(model.outputs()[0])
    assert "'path': '.agents/report'" in loaded, loaded
    true = (
        "The files of this skill are at .agents/report/ in your workspace: run its scripts there."
    )
    assert true in loaded, loaded
    named = any("/skills/report/" in p.read_text() for p in (tmp_path / "skills").rglob("*.md"))
    assert ("Where its text says /skills/report/, it means .agents/report/." in loaded) is named


@pytest.mark.parametrize("mode", ["sandbox", "remote"])
async def test_an_openai_sandbox_agents_load_skill_names_where_the_harnesss_shell_has_it(
    mode: str, tmp_path: Path
) -> None:
    """H39: a ``SandboxAgent`` whose run's commands run in the harness's sandbox
    (``sandbox_exec``: a local one, a provider's as a remote one is): its ``load_skill``
    (``skills_openai``) answers the folder that shell has the skill at (``/skills/report``),
    not the SDK's own workspace's (``.agents/report``), which that shell never sees; the
    skill's file is there for a command."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    from tests.support.arm import arm

    answered = re.compile(r"'path': '([^']*report)'")

    class Told(ScriptedModel):
        def _next(self, input: Any, system: str | None) -> list[Any]:
            found = answered.findall(str(input))
            turn = self.turns[0] if self.turns else None
            args = turn[1] if isinstance(turn, tuple) else None
            if found and isinstance(turn, tuple) and isinstance(args, dict):
                made = {k: v.replace(SKILL, found[-1]) for k, v in args.items()}
                self.turns[0] = (turn[0], made)
            return super()._next(input, system)

    model = Told(
        [
            ("load_skill", {"skill_name": "report"}),
            ("sandbox_exec", {"command": f"cat {SKILL}/references/format.md"}),
            "done",
        ]
    )
    remote = FakeSandboxes()
    box = sandbox(LocalFolders(tmp_path / "box")) if mode == "sandbox" else sandbox(remote)
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    skills = sk.openai(sk.directory(skill_folder(tmp_path)))
    target = SandboxAgent(
        name="box", instructions="Work.", model=model, capabilities=[Shell(), skills]
    )
    given = Harness(config=Settings(host_execution="allow"), memory=False)
    async with declaring(given, load_skill="read") as h:
        agent = arm(
            h.wrap(target, id="oa-box", framework_options={"run_config": config}), [box.tools()]
        )
        done = await agent.run("show the format", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    loaded = str(model.outputs()[0])
    assert answered.findall(loaded) == ["/skills/report"], loaded
    if mode == "sandbox":
        assert FORMAT in str(model.outputs()[1]), model.outputs()
    else:
        assert any(k.endswith("/report/references/format.md") for k in remote.contents), (
            remote.contents
        )


# --------------------------------------------------------------------------- what is written
async def test_only_the_skills_read_or_named_are_written_and_none_of_another_name(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """The sandbox holds the skills the model read, not every skill of the run (a run may have
    hundreds): ``other``, never loaded, is not there; a folder of a name the run has no skill
    of is left as the command finds it."""
    model = ToldChatModel(
        turns=[
            ("load_skill", {"name": "report"}),
            ("execute", {"command": "ls /skills; ls /skills/nope 2>&1 || true"}),
            "done",
        ]
    )
    async with harness(tmp_path) as h:
        agent = h.wrap(
            ReAct("Work.", model, skills=sk.directory(skill_folder(tmp_path))), id="react-ls"
        )
        done = await agent.run("look", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    _, listed = results(model)
    assert "report" in listed and "other" not in listed
    assert "No such file" in listed


async def test_a_file_too_long_to_read_is_whole_where_a_script_reads_it(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """A model reads at most ``MAX_FILE`` characters of a skill's file; its script reads all
    of it: a data file over that is written whole, so the script counts every row."""
    rows = "".join(f"r{i:07},1\n" for i in range(MAX_FILE // 10 + 5000))
    assert len(rows) > MAX_FILE
    model = ToldChatModel(
        turns=[("load_skill", {"name": "report"}), ("execute", {"command": RUN}), "done"]
    )
    async with harness(tmp_path) as h:
        skills = sk.directory(skill_folder(tmp_path, rows=rows))
        done = await h.wrap(ReAct("Work.", model, skills=skills), id="react-long").run(
            "go", user="u1"
        )
    assert done.status is RunStatus.SUCCESS, done.error
    count = rows.count("\n")
    assert f"SCRIPT-TOTAL {count * 7 + 3} {count}" in results(model)[-1]


async def test_a_skill_its_source_no_longer_serves_is_not_written_and_the_run_goes_on(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """The skill's source goes down after the model read the skill: nothing of it is written,
    the command says what it finds, and the run goes on."""

    class Failing(SkillStore):
        """A store whose files, too, cannot be read while it is down."""

        async def read_file(self, name: str, version: str, path: str, scope: Any) -> str:
            if self.down:
                raise ConnectionError("the store is down")
            return await super().read_file(name, version, path, scope)

    store = Failing()
    store.put("report", "Run scripts/total.py.", files={"scripts/total.py": "print('x')\n"})

    @tool(side_effects="read")
    def outage() -> str:
        """Take the skill store down."""
        store.down = True
        return "down"

    model = ToldChatModel(
        turns=[
            ("load_skill", {"name": "report"}),
            ("outage", {}),
            ("execute", {"command": RUN}),
            "done",
        ]
    )
    async with harness(tmp_path) as h:
        agent = h.wrap(
            ReAct("Work.", model, tools=[outage], skills=combine(store)), id="react-down"
        )
        done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "No such file" in results(model)[-1] or "can't open" in results(model)[-1]


async def test_a_paused_run_resumed_runs_the_skill_it_read_before(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """The model reads the skill, the run waits on a person, and the resumed attempt runs the
    script: the sandbox, kept across attempts, holds it."""

    @tool(side_effects="irreversible")
    def publish() -> str:
        """Publish the report."""
        return "published"

    model = ToldChatModel(turns=[*LOADED, ("publish", {}), ("execute", {"command": RUN}), "done"])
    async with harness(tmp_path) as h:
        skills = sk.directory(skill_folder(tmp_path))
        agent = h.wrap(ReAct("Work.", model, tools=[publish], skills=skills), id="react-paused")
        paused = await agent.run("total and publish", user="u1")
        assert paused.interrupt is not None, paused.error
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert TOTAL in results(model)[-1]


async def test_load_skill_names_no_folder_where_the_run_has_no_shell_or_the_skill_no_file(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """``load_skill`` names the sandbox's folder only where a command would find it there: not
    in a run without code, and not for a skill with no file."""
    store = SkillStore()
    store.put("bare", "Just these words.")
    model = ToldChatModel(turns=[*LOADED, ("load_skill", {"name": "bare"}), "done"])
    async with harness(tmp_path) as h:
        skills = combine(sk.directory(skill_folder(tmp_path)), store)
        agent = h.wrap(ReAct("Work.", model, skills=skills), id="react-off", without=["code"])
        done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    loaded, _, bare = results(model)
    assert "/skills/report" not in loaded and "Files (load_skill" in loaded
    assert "/skills/" not in bare
    assert not holds_skills(None)
    read_skill(None, "report")  # outside a run: nothing to note


# --------------------------------------------------------------------------- what a Deep Agent is told
#: Deep Agents' own heading, in the instructions of a graph whose ``execute`` is active, of the
#: routes it says its shell cannot reach (``filesystem._route_host_path_prompt``), one
#: ``- `<prefix>``` line each after it; and the title of the section it is in.
UNREACHABLE = "Virtual mounts without a host path mapping (not accessible from the shell):"
SHELL_PATHS = "## Shell paths vs. virtual paths"
#: What ``execute`` says where its shell has the run's skills at ``/skills/<name>/``.
FOR_COMMANDS = (
    "For a command, a skill's files are in /skills/<name>/: run its scripts by that path."
)


def first_told(model: ScriptedChatModel) -> tuple[str, str]:
    """The instructions the run's first model call was sent, and ``execute``'s description."""
    from langchain_core.messages import SystemMessage

    system = next(m for m in model.seen[0] if isinstance(m, SystemMessage))
    return system.text, model.described[0]["execute"]


def unreachable(text: str) -> list[str] | None:
    """The routes ``text`` lists under :data:`UNREACHABLE`; ``None`` where it has no such list."""
    lines = text.split("\n")
    if UNREACHABLE not in lines:
        return None
    after = lines[lines.index(UNREACHABLE) + 1 :]
    end = next((n for n, line in enumerate(after) if not line.startswith("- `")), len(after))
    return [line.removeprefix("- `").removesuffix("`") for line in after[:end]]


@pytest.mark.parametrize(
    "given", ["the harness's shell", "the harness's shell and middleware()", "sandbox()"]
)
async def test_a_deep_agent_whose_shell_has_its_skills_is_told_they_are_there(
    given: str, folders: LocalFolders, tmp_path: Path
) -> None:
    """Deep Agents tells the model of a graph whose shell is not its own ``LocalShellBackend``
    that every route is out of the shell's reach. The run's skills are not: the harness writes
    a skill at ``/skills/<name>/`` where its commands run before one runs. So the first model
    call is sent Deep Agents' section without ``/skills/`` among those routes — the graph's
    state (``/``), which is out of reach, still listed: the framework's section is there, read
    as this test reads it — and ``execute`` says where a skill's files are for a command: on
    the shell the harness turns on (with no middleware of the harness's, or with it) and on
    ``deep_agent(sandbox())``, whose only route is the skills' (the list goes with it)."""
    from deepagents import create_deep_agent

    model = ScriptedChatModel(turns=["done"])
    src = sk.directory(skill_folder(tmp_path))
    box = sandbox(LocalFolders(tmp_path / "box")) if given == "sandbox()" else None
    stack = middleware() if "middleware()" in given else []
    async with harness(tmp_path) as h:
        graph = create_deep_agent(model=model, middleware=stack, **deep_agent(box, skills=src))
        done = await h.wrap(graph, id="deep-told").run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    text, execute = first_told(model)
    assert SHELL_PATHS in text
    assert unreachable(text) == (None if box is not None else ["/"])
    assert execute.count(FOR_COMMANDS) == 1


@pytest.mark.parametrize("given", ["no skills route", "a shell of its own"])
async def test_a_deep_agent_is_told_of_its_shell_as_deep_agents_tells_it_elsewhere(
    given: str, folders: LocalFolders, tmp_path: Path
) -> None:
    """Where the harness puts no skill in the shell, what Deep Agents says of it is left as it
    is: a graph with no skills route is told its state (``/``) is out of the shell's reach, and
    one whose shell is its own ``LocalShellBackend`` that its skills route is (the harness
    writes nothing there) — and ``execute`` says nothing of skills."""
    from deepagents import create_deep_agent
    from deepagents.backends import LocalShellBackend

    model = ScriptedChatModel(turns=["done"])
    if given == "no skills route":
        built: dict[str, Any] = {}
    else:
        shell = LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True)
        built = deep_agent(shell, skills=sk.directory(skill_folder(tmp_path)))
    async with harness(tmp_path) as h:
        graph = create_deep_agent(model=model, **built)
        done = await h.wrap(graph, id="deep-as-is").run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    text, execute = first_told(model)
    assert unreachable(text) == (["/"] if given == "no skills route" else ["/skills/"])
    assert "/skills/<name>/" not in execute


@pytest.mark.parametrize("backend", ["none", "deep"])
async def test_a_graph_offered_no_execute_is_not_told_of_the_shells_paths(
    backend: str, folders: LocalFolders, tmp_path: Path
) -> None:
    """Deep Agents adds its section on shell paths where its ``execute`` is given; a run whose
    commands are off is never offered ``execute`` (the harness takes it out after Deep Agents
    said its section), so the section, which names ``execute``, goes with it."""
    from trellis.harness.sandbox import default_files

    model = ScriptedChatModel(turns=["done"])
    given = default_files() if backend == "deep" else None
    async with harness(tmp_path) as h:
        graph = ReAct("Work.", model, backend=given)
        done = await h.wrap(graph, id="no-code", without={"code"}).run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "execute" not in model.requests[0]["tools"]
    text = "\n".join(m.text for m in model.seen[0][:1])
    assert SHELL_PATHS not in text and "Work." in text


def test_the_shells_paths_section_goes_whole_and_its_block_with_it() -> None:
    """The section taken out whole, the blank line before it too, whatever is said after it
    kept; given as a block of its own, the block goes (a provider refuses an empty one); a
    request that offers ``execute`` keeps it."""
    from langchain_core.messages import SystemMessage

    from trellis.harness.middleware import _shell_unsaid

    section = _route_host_path_prompt(CompositeBackend(StateBackend(), {"/": StateBackend()}))
    text = f"Work.\n\n{section}\n\nMore."
    bare = skills_request(SystemMessage(content=text))
    bare = bare.override(tools=[t for t in bare.tools if getattr(t, "name", "") != "execute"])
    said = _shell_unsaid(bare).system_message
    assert said is not None and said.text == "Work.\n\nMore."
    blocks: Any = [{"type": "text", "text": "Work."}, {"type": "text", "text": f"\n\n{section}"}]
    given = bare.override(system_message=SystemMessage(content=blocks))
    kept = _shell_unsaid(given).system_message
    assert kept is not None and kept.content == [blocks[0]]
    offered = skills_request(SystemMessage(content=text))
    assert _shell_unsaid(offered) is offered


def skills_request(system: Any) -> Any:
    """A model request of a Deep Agents graph on the harness's shell with the run's skills
    routed (as :func:`~trellis.deep_agent` and ``give_shell`` build it), instructed ``system``."""
    from deepagents.backends import CompositeBackend, StateBackend
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from langchain.agents.middleware import ModelRequest

    from trellis.harness.sandbox.backend import CodeBackend
    from trellis.harness.skills import SKILLS_ROOT, SkillsBackend

    routes = {SKILLS_ROOT: SkillsBackend(), "/": StateBackend()}
    files = FilesystemMiddleware(backend=CompositeBackend(CodeBackend(), routes))
    tools = [{"type": "web_search"}, *files.tools]
    return ModelRequest(
        model=ScriptedChatModel(turns=[]), messages=[], system_message=system, tools=tools
    )


def test_a_block_that_was_only_deep_agents_section_on_shell_paths_goes_with_it() -> None:
    """Deep Agents adds its section on shell paths as a block of its own after the
    instructions. Where every route it lists is the shell's own working folder the whole
    section goes, and so does its block: a provider refuses a text block left empty
    (Anthropic: "system: text content blocks must be non-empty")."""
    from trellis.harness.middleware import _reachable

    section = f"\n\n{SHELL_PATHS}\n\nPaths differ.\n\n{UNREACHABLE}\n- `/work/`"
    work, after = {"type": "text", "text": "Work."}, {"type": "text", "text": "\n\nMore."}
    assert _reachable([work, {"type": "text", "text": section}, after], {"- `/work/`"}, False) == [
        work,
        after,
    ]


def test_what_a_deep_agent_on_the_harnesss_shell_is_told_of_its_skills_is_said_once() -> None:
    """The request's instructions as a text or as content blocks (only text blocks read, the
    others kept), or none: the skills route's line taken out of Deep Agents' list (the list at
    the end of the text too), ``execute`` told once though the request is read again (a graph
    given ``ModelHooks`` alone runs through ``_narrow`` as well); outside a run, as it is."""
    from langchain_core.messages import SystemMessage

    from trellis.harness.middleware import _skills_in_shell

    run: Any = object()  # in a run: only whether there is one is read
    listed = f"Work.\n\n{SHELL_PATHS}\n\n{UNREACHABLE}\n- `/skills/`\n- `/`"
    given = skills_request(SystemMessage(content=listed))
    assert _skills_in_shell(given, None) is given
    once = _skills_in_shell(given, run)
    twice: Any = _skills_in_shell(once, run)
    assert twice.system_message.text == f"Work.\n\n{SHELL_PATHS}\n\n{UNREACHABLE}\n- `/`"
    [execute] = [t for t in twice.tools if getattr(t, "name", None) == "execute"]
    assert execute.description.count(FOR_COMMANDS) == 1 and twice.tools[0] == {"type": "web_search"}
    blocks: Any = [{"type": "text", "text": "Work."}, {"type": "image", "url": "u"}]
    kept: Any = _skills_in_shell(skills_request(SystemMessage(content=blocks)), run)
    assert kept.system_message.content == blocks
    bare = _skills_in_shell(skills_request(None), run)
    assert bare.system_message is None and any(
        FOR_COMMANDS in getattr(t, "description", "") for t in bare.tools
    )
    # the skills route the only one listed: its heading goes too, with the blank line before
    # it where there is one — never a line of text, and nothing said twice
    for text, left in (
        (f"Work.\n\n{UNREACHABLE}\n- `/skills/`\nAfter.", "Work.\nAfter."),
        (f"{UNREACHABLE}\n- `/skills/`\nAfter.", "After."),
        (f"Work.\n{UNREACHABLE}\n- `/skills/`\nAfter.", "Work.\nAfter."),
    ):
        sent: Any = _skills_in_shell(skills_request(SystemMessage(content=text)), run)
        assert sent.system_message.text == left, text


def test_a_request_with_no_deep_agents_shell_is_told_nothing_of_skills() -> None:
    """A model request with no Deep Agents ``execute`` among its tools is sent as it is."""
    from langchain.agents.middleware import ModelRequest

    from trellis.harness.middleware import _skills_in_shell

    run: Any = object()
    given = ModelRequest(model=ScriptedChatModel(turns=[]), messages=[], tools=[])
    assert _skills_in_shell(given, run) is given


# --------------------------------------------------------------------------- Kimi Code
def since_skill(body: dict[str, Any]) -> str:
    """What Kimi's model read once its ``Skill`` tool ran: the tool's answer and the skill
    Kimi puts after it (``<skill-loaded ... dir="<its folder>">`` with its ``SKILL.md``)."""
    messages = body["messages"]
    at = next(i for i, m in enumerate(messages) if m.get("role") == "tool")
    return "\n".join(text_of(m.get("content")) for m in messages[at:])


def _skill_then_script(body: dict[str, Any]) -> Any:
    """Kimi's model: load the skill with its ``Skill`` tool, then run its script by the folder
    Kimi gave with it, then answer with what it printed."""
    tools = [m for m in body["messages"] if m.get("role") == "tool"]
    if not tools:
        return ("Skill", {"skill": "report"})
    if len(tools) == 1:
        folder = told(since_skill(body))
        assert folder != SKILL, since_skill(body)
        return (
            "Bash",
            {"command": f"cat {folder}/references/format.md; {RUN.replace(SKILL, folder)}"},
        )
    return f"said: {text_of(tools[-1].get('content'))}"


@needs_kimi
async def test_kimi_runs_a_skills_script_by_the_folder_its_skill_tool_gives(
    tmp_path: Path,
) -> None:
    """Kimi Code reads the run's skills from its own skills folder (``RunHome.skills``) with its
    ``Skill`` tool, which names the folder: its ``Bash`` runs the script there."""
    async with PlannedEndpoint(turns=_skill_then_script).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path, skills=sk.directory(skill_folder(tmp_path)))
        async with Harness(config=Settings(host_execution="allow"), memory=False) as h:
            agent = h.wrap(target, id="kimi-script")
            done = await agent.run("total the sales", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert FORMAT in str(done.answer) and TOTAL in str(done.answer), done.answer


def _skill_then_read(body: dict[str, Any]) -> Any:
    """Kimi's model: load the skill with its ``Skill`` tool, then ``Read`` its reference by the
    folder Kimi gave with it, then answer with what it read."""
    tools = [m for m in body["messages"] if m.get("role") == "tool"]
    if not tools:
        return ("Skill", {"skill": "report"})
    if len(tools) == 1:
        return ("Read", {"path": f"{told(since_skill(body))}/references/format.md"})
    return f"said: {text_of(tools[-1].get('content'))}"


@needs_kimi
async def test_kimis_read_of_its_skills_reference_runs(tmp_path: Path) -> None:
    """Kimi's ``Read`` of a file of the run's skill, in Kimi's own skills folder, by the folder
    its ``Skill`` tool gave: it reads it."""
    async with PlannedEndpoint(turns=_skill_then_read).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path, skills=sk.directory(skill_folder(tmp_path)))
        async with Harness(config=Settings(host_execution="allow"), memory=False) as h:
            done = await h.wrap(target, id="kimi-reads-skill").run("format it", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert FORMAT in str(done.answer), done.answer


@needs_kimi
async def test_a_sandboxed_kimis_command_naming_a_skill_has_it_in_the_sandbox(
    tmp_path: Path,
) -> None:
    """A sandboxed Kimi's commands run in the run's sandbox, which does not see the skills
    folder on this machine (a container): the skill a command names is written there first,
    at the path the command names it by — once, and only that skill."""
    sandboxes = FakeSandboxes()

    def turns(body: dict[str, Any]) -> Any:
        tools = [m for m in body["messages"] if m.get("role") == "tool"]
        if len(tools) == 1:  # the script alone: the fake sandbox runs no Python
            return ("Bash", {"command": RUN.replace(SKILL, told(since_skill(body)))})
        return _skill_then_script(body)

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        skills = sk.directory(skill_folder(tmp_path))
        target = kimi_target(endpoint, tmp_path, sandbox=sandbox(sandboxes), skills=skills)
        async with Harness(config=Settings(host_execution="allow"), memory=False) as h:
            agent = h.wrap(target, id="kimi-boxed-skill")
            done = await agent.run("total the sales", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    ran = [c for c in sandboxes.commands if "scripts/total.py" in c]
    assert ran, sandboxes.commands
    folder = told(ran[0])
    assert folder != SKILL, ran
    written = sandboxes.written
    assert {f"{folder}/{p}" for p in ("SKILL.md", "scripts/total.py", "data/sales.csv")} <= written
    assert not any("/skills/other/" in p for p in written)


@needs_kimi
async def test_a_kimi_whose_sandbox_sees_this_machine_runs_a_skill_where_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sandbox that sees this machine's folders (``LocalFolders``) finds the skill a Kimi
    command names where it is: nothing is written for it, and a name in the skills folder that
    is no skill there is passed over."""
    from trellis.harness.sandbox.local import Folder

    written: list[str] = []
    real_write = Folder.write

    async def spied(self: Folder, path: str, data: bytes) -> None:
        written.append(path)
        await real_write(self, path, data)

    monkeypatch.setattr(Folder, "write", spied)

    def turns(body: dict[str, Any]) -> Any:
        tools = [m for m in body["messages"] if m.get("role") == "tool"]
        if len(tools) == 1:
            folder = told(since_skill(body))
            missing = f"{folder.rsplit('/', 1)[0]}/nosuch"
            return ("Bash", {"command": f"{RUN.replace(SKILL, folder)}; ls {missing} || true"})
        return _skill_then_script(body)

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        skills = sk.directory(skill_folder(tmp_path))
        box = sandbox(LocalFolders(tmp_path / "box"))
        target = kimi_target(endpoint, tmp_path, sandbox=box, skills=skills)
        async with Harness(config=Settings(host_execution="allow"), memory=False) as h:
            done = await h.wrap(target, id="kimi-seen-skill").run("total the sales", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert TOTAL in str(done.answer), done.answer
    assert not any("/skills/" in p for p in written), written


# --------------------------------------------------------------------------- binary, runnable
async def test_reacts_shell_has_a_skills_binary_file_byte_for_byte_and_runs_its_script_by_path(
    folders: LocalFolders, tmp_path: Path
) -> None:
    """A skill's binary file (an image, a model, a font) is written as its bytes, not read as
    text; a script with a ``#!`` line may run by its path alone, as the skill's own folder
    lets it."""
    model = ToldChatModel(
        turns=[("load_skill", {"name": "report"}), ("execute", {"command": RUN_LOGO}), "done"]
    )
    async with harness(tmp_path) as h:
        skills = sk.directory(skill_folder(tmp_path, assets=True))
        done = await h.wrap(ReAct("Work.", model, skills=skills), id="react-logo").run(
            "go", user="u1"
        )
    assert done.status is RunStatus.SUCCESS, done.error
    assert LOGO_SAID in results(model)[-1], results(model)[-1]


async def test_an_openai_sandbox_agents_load_skill_writes_its_binary_file_and_runnable_script(
    tmp_path: Path,
) -> None:
    """The OpenAI sandbox agent's ``load_skill`` (``skills_openai``) copies the skill's binary
    file as its bytes and its ``#!`` script so it may run by its path."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    folder = re.compile(r"'path': '([^']*report)'")

    class Told(ScriptedModel):
        def _next(self, input: Any, system: str | None) -> list[Any]:
            found = folder.findall(str(input))
            turn = self.turns[0] if self.turns else None
            if found and isinstance(turn, tuple) and isinstance(turn[1], dict):
                self.turns[0] = (turn[0], {"cmd": turn[1]["cmd"].replace(SKILL, found[-1])})
            return super()._next(input, system)

    model = Told(
        [("load_skill", {"skill_name": "report"}), ("exec_command", {"cmd": RUN_LOGO}), "done"]
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    skills = sk.openai(sk.directory(skill_folder(tmp_path, assets=True)))
    target = SandboxAgent(
        name="box", instructions="Work.", model=model, capabilities=[Shell(), skills]
    )
    given = Harness(config=Settings(host_execution="allow"), memory=False)
    async with declaring(given, load_skill="read", exec_command="read") as h:
        agent = h.wrap(target, id="oa-logo", framework_options={"run_config": config})
        done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    _, ran = (str(o) for o in model.outputs())
    assert LOGO_SAID in ran, ran


@needs_kimi
async def test_kimis_skills_folder_has_a_skills_binary_file_and_runs_its_script_by_path(
    tmp_path: Path,
) -> None:
    """Kimi Code's own skills folder (``RunHome.skills``) holds the skill's binary file as its
    bytes and its ``#!`` script runnable: its ``Bash`` runs the script by its path."""

    def turns(body: dict[str, Any]) -> Any:
        tools = [m for m in body["messages"] if m.get("role") == "tool"]
        if not tools:
            return ("Skill", {"skill": "report"})
        if len(tools) == 1:
            return ("Bash", {"command": RUN_LOGO.replace(SKILL, told(since_skill(body)))})
        return f"said: {text_of(tools[-1].get('content'))}"

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        skills = sk.directory(skill_folder(tmp_path, assets=True))
        target = kimi_target(endpoint, tmp_path, skills=skills)
        async with Harness(config=Settings(host_execution="allow"), memory=False) as h:
            done = await h.wrap(target, id="kimi-logo").run("go", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert LOGO_SAID in str(done.answer), done.answer


@needs_kimi
async def test_a_sandboxed_kimis_skill_is_copied_as_its_bytes_and_its_script_made_runnable(
    tmp_path: Path,
) -> None:
    """A sandboxed Kimi's sandbox does not see its skills folder: the skill a command names is
    copied there as its bytes, and its ``#!`` script made runnable there too."""
    sandboxes = FakeSandboxes()

    def turns(body: dict[str, Any]) -> Any:
        tools = [m for m in body["messages"] if m.get("role") == "tool"]
        if not tools:
            return ("Skill", {"skill": "report"})
        if len(tools) == 1:
            return ("Bash", {"command": RUN_LOGO.replace(SKILL, told(since_skill(body)))})
        return "done"

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        skills = sk.directory(skill_folder(tmp_path, assets=True))
        target = kimi_target(endpoint, tmp_path, sandbox=sandbox(sandboxes), skills=skills)
        async with Harness(config=Settings(host_execution="allow"), memory=False) as h:
            done = await h.wrap(target, id="kimi-boxed-logo").run("go", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    made = [c for c in sandboxes.commands if c.startswith("chmod +x")]
    [ran] = [c for c in sandboxes.commands if "scripts/logo.py" in c and c not in made]
    folder = told(ran)
    assert folder != SKILL, ran
    assert sandboxes.contents[f"{folder}/assets/logo.bin"] == LOGO
    assert made == [f"chmod +x {folder}/scripts/logo.py"], sandboxes.commands
    assert sandboxes.commands.index(made[0]) < sandboxes.commands.index(ran)


async def test_a_sandboxes_skill_is_written_as_its_bytes_and_its_script_made_runnable(
    tmp_path: Path,
) -> None:
    """The harness's sandbox (``SandboxSource.with_skills``), here a provider's: the skill's
    binary file written as its bytes, its ``#!`` script made runnable, before the command."""
    sandboxes = FakeSandboxes()
    model = ToldChatModel(
        turns=[("load_skill", {"name": "report"}), ("execute", {"command": RUN_LOGO}), "done"]
    )
    async with harness(tmp_path) as h:
        skills = sk.directory(skill_folder(tmp_path, assets=True))
        agent = h.wrap(
            ReAct("Work.", model, backend=sandbox(sandboxes), skills=skills), id="react-box-logo"
        )
        done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert sandboxes.contents["/skills/report/assets/logo.bin"] == LOGO
    made = [c for c in sandboxes.commands if c.startswith("chmod +x")]
    assert made == ["chmod +x /skills/report/scripts/logo.py"], sandboxes.commands
    ran = next(c for c in sandboxes.commands if "scripts/logo.py" in c and c not in made)
    assert sandboxes.commands.index(made[0]) < sandboxes.commands.index(ran)
