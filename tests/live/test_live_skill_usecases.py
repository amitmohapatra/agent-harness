"""Data work from skills, on every adapter, where its commands run: Claude-style skills
(``tests.support.usecase_skills``: references in folders, examples, a template, a helper package,
a shell entry point, a binary logo) whose scripts fit a linear trend (scikit-learn), find customer
segments (k-means), count review keywords (nltk) and draw a quarterly report PDF. A scripted
model (no model spend) loads each skill the framework's own way, runs its command by the folder
it was told, and the run gives the user the charts, table and PDF the scripts wrote. Each
question is asked as a chat UI asks it (``serve_chat``: ``POST .../run``, a pause for a person
approved by a resume), and each file is fetched by the ``url`` its ``file`` event gives — a
picture served to be shown where it is.

Where: the shell the harness gives an agent with no sandbox (a working folder on this machine),
this machine's isolation layer (``HostSandbox``: needs root and util-linux), a Docker sandbox of
the data image (``tests/live/sandbox-data``, with scikit-learn and nltk), and the frameworks' own
(Claude Code's and Kimi Code's folders, the OpenAI SDK's Unix-local sandbox). The data libraries
must be in the Python those commands run (``python3``): a place without them, the daemon or the
image is skipped, saying which."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx
import pytest
from fastapi import FastAPI, Request
from langchain_core.messages import BaseMessage, ToolMessage

from tests.support.arm import declaring
from tests.support.chat_model import ScriptedChatModel
from tests.support.openai_model import Items, ScriptedModel
from tests.support.skill_files import told
from tests.support.usecase_skills import MODULES, SKILLS, checked, given, usecase_folder
from trellis import Harness, ReAct, Settings, deep_agent, sandbox
from trellis import skills as sk
from trellis.harness import sandbox as sandbox_module
from trellis.harness.agui.sse import decode
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.sandbox.base import TENANT
from trellis.harness.sandbox.local import LocalFolders

if TYPE_CHECKING:
    from claude_agent_sdk.types import SandboxSettings

pytestmark = [pytest.mark.live, pytest.mark.timeout(600)]

PATH: Final = "/agui"
#: What the user asks, each question a conversation of its own, two pieces of work (a skill
#: each) in each: Kimi Code loads at most three skills in one turn (one it loads after another
#: is nested in it, three deep at most), and a person asks so too.
QUESTIONS: Final = (
    ("Forecast next quarter and segment our customers.", ("sales-forecast", "customer-segments")),
    ("Find what our reviews repeat and write Q4 up.", ("review-keywords", "quarterly-report")),
)
#: Where the scripts write the user's files: the kept folder of the directory commands start in.
OUT: Final = "outputs"
#: The media type each file the run gives is served with.
KINDS: Final = {
    "forecast.png": "image/png",
    "segments.png": "image/png",
    "segments.csv": "text/csv",
    "keywords.json": "application/json",
    "summary.md": "text/markdown",
    "report.pdf": "application/pdf",
    "report.xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def _missing(python: str = "python3") -> list[str]:
    """The data libraries ``python`` cannot import (all of them where there is no ``python``)."""
    if shutil.which(python) is None:
        return list(MODULES)
    found = subprocess.run(
        [python, "-c", f"import importlib.util as u; print(*[m for m in {MODULES!r} if not u.find_spec(m)])"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return found.stdout.split() if found.returncode == 0 else list(MODULES)


MISSING: Final = _missing()
needs_libs = pytest.mark.skipif(
    bool(MISSING),
    reason=f"python3 here lacks {MISSING} (pip install scikit-learn nltk matplotlib openpyxl)",
)


# --------------------------------------------------------------------------- the plan
@dataclass
class Plan:
    """What the scripted model does: for each skill, load it the framework's way (``load``),
    then run its command (``run``) by the folder the framework told it (``folder``: from the
    text the model was sent), then answer."""

    load: Callable[[str, str], Any]
    run: Callable[[str, int], Any]
    folder: Callable[[str, str], str] = told
    step: int = 0
    #: the skills of the question asked now (:meth:`begin`)
    names: tuple[str, ...] = ()

    def begin(self, names: tuple[str, ...]) -> None:
        """A question that asks for the work of skills ``names``, from its first call."""
        self.names, self.step = names, 0

    def next(self, seen: str) -> Any:
        """The next call, given everything the model was sent so far."""
        at, ran = divmod(self.step, 2)
        self.step += 1
        if at >= len(self.names):
            return f"Done: {', '.join(self.names)}; your files are ready."
        name = self.names[at]
        if not ran:
            return self.load(name, seen)
        command = SKILLS[name][0].format(skill=self.folder(seen, name), out=OUT)
        return self.run(command, self.step)


class PlannedChat(ScriptedChatModel):
    """A LangChain chat model whose every call is its plan's next."""

    plan: Any = None

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> Any:
        self.turns = [self.plan.next("\n".join(str(m.content) for m in messages))]
        return super()._generate(messages, stop, run_manager, **kw)


def texts(value: Any) -> Iterator[str]:
    """Every string of ``value`` (a request's JSON) as it was sent: a folder named in it whole,
    not cut by an escaped line end after it."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item)


def chat_said(model: ScriptedChatModel) -> str:
    """What the commands answered, as the model read them last: a structured answer
    (``sandbox_exec``'s exit code, stdout and stderr, as JSON) as the text it holds."""
    return "\n".join(_answer(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage))


def _answer(content: Any) -> str:
    try:
        value = json.loads(str(content))
    except ValueError:
        return str(content)
    return "\n".join(texts(value)) if isinstance(value, dict) else str(content)


# --------------------------------------------------------------------------- serving
def user_of(request: Request) -> str:
    return request.headers.get("x-user", "")


@dataclass
class Chat:
    """What the questions came to: each run's last event, what its commands said, and each file
    its ``file`` events announced, fetched by their ``url``."""

    endings: list[dict[str, Any]] = field(default_factory=list)
    said: list[str] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)


async def chatted(agent: Any, plan: Plan, said: Callable[[], str]) -> Chat:
    """Each of :data:`QUESTIONS` asked over AG-UI as a chat UI asks it, in a conversation of its
    own, its pauses for a person (a command governance asks about) approved by a resume; each
    file it announces fetched by its ``url``, its media type checked, a picture shown inline."""
    app = FastAPI()
    agent.serve_chat(app, path=PATH, identity=user_of)
    chat = Chat()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://ui", headers={"x-user": "u1"},
        follow_redirects=True, timeout=300,
    ) as client:  # fmt: skip
        for n, (question, names) in enumerate(QUESTIONS):
            plan.begin(names)
            thread = f"t{n}"
            asked = {"id": f"m{n}", "role": "user", "content": question}
            events = await posted(client, {"threadId": thread, "messages": [asked]})
            for _ in range(12):
                outcome = events[-1].get("outcome") or {}
                if outcome.get("type") != "interrupt":
                    break
                answer = {"interruptId": outcome["interrupts"][0]["id"], "decision": "approve"}
                events += await posted(client, {"threadId": thread, "resume": [answer]})
            chat.endings.append(events[-1])
            chat.said.append(said())
            for value in (e["value"] for e in events if e.get("name") == "file"):
                got = await client.get(value["url"])
                assert got.status_code == 200, (value, got.text[:300])
                kind = KINDS[value["file"]]
                assert got.headers["content-type"].startswith(kind), (value, got.headers)
                shown = "inline" if kind.startswith("image/") else "attachment"
                assert got.headers["content-disposition"].startswith(shown), got.headers
                theirs = await client.get(value["url"], headers={"x-user": "u2"})
                assert theirs.status_code == 404, (value, theirs.status_code)
                chat.files[value["file"]] = got.content
    return chat


async def posted(client: httpx.AsyncClient, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The AG-UI events of one ``POST .../run``."""
    response = await client.post(f"{PATH}/run", json=payload)
    assert response.status_code == 200, response.text[:500]
    return [event for _, event in decode(response.text)]


#: How to reach each sandbox provider the test's runs used (:func:`place`), anew: none may hold
#: a sandbox of the tenant's once the runs are over.
USED: Final[list[Callable[[], Any]]] = []


@pytest.fixture
def untouched() -> Iterator[None]:
    """This machine's own ``/outputs`` and ``/skills`` as they were: a run's are its own; and
    no sandbox of the runs left in the place they ran."""
    before = {p: os.path.lexists(p) for p in ("/outputs", "/skills")}
    USED.clear()
    yield
    assert {p: os.path.lexists(p) for p in before} == before
    for provider in USED:
        left = asyncio.run(provider().labelled({TENANT: LOCAL_TENANT}))
        assert left == [], left


def harness(tmp: Path) -> Harness:
    return Harness(
        config=Settings(host_execution="allow", files_url=(tmp / "files").as_uri()), memory=False
    )


def judged(chat: Chat) -> None:
    """Each question answered, every figure its scripts print right, every file given."""
    for end in chat.endings:
        assert end["type"] == "RUN_FINISHED" and end["outcome"] == {"type": "success"}, end
    said = "\n".join(chat.said)
    assert not checked(said), (checked(said), said[-3000:])
    assert not given(chat.files), (given(chat.files), sorted(chat.files))


# --------------------------------------------------------------------------- places
def _isolation(tmp: Path) -> Any:
    from tests.support.isolation import root_helper
    from trellis.harness.sandbox.isolation import HostSandbox

    helper = root_helper()
    USED.append(lambda: HostSandbox(root=str(tmp / "iso"), helper=helper))
    return sandbox(HostSandbox(root=str(tmp / "iso"), helper=helper))


def _docker() -> Any:
    from tests.live.test_live_sandbox_data import IMAGE, _image_here
    from trellis.harness.sandbox import DockerSandbox

    if not _image_here():
        pytest.skip(f"no Docker daemon, or it has no {IMAGE} image (tests/live/sandbox-data)")
    USED.append(lambda: DockerSandbox(IMAGE))
    return sandbox(DockerSandbox(IMAGE))


def place(where: str, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The sandbox for ``where`` (``None``: the shell the harness gives by itself, a working
    folder on this machine)."""
    if where == "shell":
        if MISSING:
            pytest.skip(f"python3 here lacks {MISSING}")
        shell = sandbox(LocalFolders(tmp / "runs"))
        USED.append(lambda: LocalFolders(tmp / "runs"))
        monkeypatch.setitem(sandbox_module._DEFAULT, "default", shell)
        return None
    if where == "isolation":
        if MISSING:
            pytest.skip(f"python3 here lacks {MISSING}")
        return _isolation(tmp)
    return _docker()


PLACES: Final = ["shell", "isolation", "docker"]


# --------------------------------------------------------------------------- LangGraph
@pytest.mark.parametrize("where", PLACES)
async def test_react_does_the_data_work_its_skills_describe(
    where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untouched: None
) -> None:
    """``ReAct``: ``load_skill`` names the folder the skill is in for a command
    (``/skills/<name>``), ``execute`` runs its script there."""
    box = place(where, tmp_path, monkeypatch)
    plan = Plan(
        load=lambda name, _: ("load_skill", {"name": name}),
        run=lambda command, _: ("execute", {"command": command}),
    )
    model = PlannedChat(turns=[], plan=plan)
    async with harness(tmp_path) as h:
        target = ReAct(
            "Do the data work the skills describe.",
            model,
            skills=sk.directory(usecase_folder(tmp_path)),
            **({"backend": box} if box else {}),
        )
        agent = h.wrap(target, id=f"react-{where}")
        chat = await chatted(agent, plan, lambda: chat_said(model))
    judged(chat)


@pytest.mark.parametrize("where", PLACES)
async def test_a_deep_agent_does_the_data_work_its_skills_describe(
    where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untouched: None
) -> None:
    """Deep Agents' own skills mechanism (``deep_agent()``): its listing names
    ``/skills/<name>/SKILL.md``, the model reads it and runs the script by that folder."""
    from deepagents import create_deep_agent

    box = place(where, tmp_path, monkeypatch)
    plan = Plan(
        load=lambda name, seen: ("read_file", {"file_path": f"{told(seen, name)}/SKILL.md"}),
        run=lambda command, _: ("execute", {"command": command}),
    )
    model = PlannedChat(turns=[], plan=plan)
    async with harness(tmp_path) as h:
        given = deep_agent(box, skills=sk.directory(usecase_folder(tmp_path)))
        agent = h.wrap(create_deep_agent(model=model, **given), id=f"deep-{where}")
        chat = await chatted(agent, plan, lambda: chat_said(model))
    judged(chat)


async def test_a_create_agent_graph_with_the_harnesss_middleware_does_the_data_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untouched: None
) -> None:
    """LangChain's ``create_agent`` with the harness's middleware (``middleware(skills=)``):
    ``load_skill`` names the skill's folder, ``sandbox_exec`` — the shell the harness offers
    a graph with none of its own (``docs/sandbox.md``: a sandbox of yours is a Deep Agent's or
    ``ReAct``'s backend, above) — runs its script there."""
    from langchain.agents import create_agent

    from trellis import middleware

    place("shell", tmp_path, monkeypatch)
    plan = Plan(
        load=lambda name, _: ("load_skill", {"name": name}),
        run=lambda command, _: ("sandbox_exec", {"command": command}),
    )
    model = PlannedChat(turns=[], plan=plan)
    async with harness(tmp_path) as h:
        skills = sk.directory(usecase_folder(tmp_path))
        graph = create_agent(model, tools=[], middleware=middleware(skills=skills))
        agent = h.wrap(graph, id="graph-shell")
        chat = await chatted(agent, plan, lambda: chat_said(model))
    judged(chat)


# --------------------------------------------------------------------------- OpenAI
class PlannedModel(ScriptedModel):
    """An OpenAI Agents model whose every call is its plan's next."""

    def __init__(self, plan: Plan) -> None:
        super().__init__([])
        self.plan = plan

    def _next(self, input: Any, system: str | None) -> list[Any]:
        self.turns = [self.plan.next(f"{system}\n{input}")]
        return super()._next(input, system)


def openai_said(model: ScriptedModel) -> str:
    """What the calls answered, as the model read them last: function outputs and shell
    outputs."""
    parts = []
    for item in model.inputs[-1]:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call_output":
            parts.append(str(item["output"]))
        elif item.get("type") == "shell_call_output":
            parts += [str(o.get("stdout", "")) + str(o.get("stderr", "")) for o in item["output"]]
    return "\n".join(parts)


@needs_libs
async def test_an_openai_agent_does_the_data_work_in_the_harnesss_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untouched: None
) -> None:
    """A plain OpenAI ``Agent``: the skill tools and the SDK's own ``ShellTool`` on the shell
    the harness gives it, where ``load_skill`` said the skill is."""
    from agents import Agent

    from tests.integration.test_openai_agents_features import shell_call

    place("shell", tmp_path, monkeypatch)
    plan = Plan(
        load=lambda name, _: ("load_skill", {"name": name}),
        run=lambda command, step: Items(shell_call(command, call_id=f"call_sh{step}")),
    )
    model = PlannedModel(plan)
    async with harness(tmp_path) as h:
        target = Agent(
            name="analyst",
            instructions="Do the data work the skills describe.",
            model=model,
            tools=sk.function_tools(sk.directory(usecase_folder(tmp_path))),
        )
        agent = h.wrap(target, id="openai-shell")
        chat = await chatted(agent, plan, lambda: openai_said(model))
    judged(chat)


@needs_libs
async def test_an_openai_sandbox_agent_does_the_data_work_in_its_own_sandbox(
    tmp_path: Path, untouched: None
) -> None:
    """The SDK's ``SandboxAgent`` on its Unix-local client: its own ``load_skill`` copies the
    whole skill into its sandbox at the path it answers with; ``exec_command`` runs it there."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    def folder(seen: str, name: str) -> str:
        found = re.findall(rf"'path': '([^']*{re.escape(name)})'", seen)
        assert found, seen[-2000:]
        return found[-1]

    plan = Plan(
        load=lambda name, _: ("load_skill", {"skill_name": name}),
        run=lambda command, _: ("exec_command", {"cmd": command}),
        folder=folder,
    )
    model = PlannedModel(plan)
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    target = SandboxAgent(
        name="box", instructions="Do the data work the skills describe.", model=model,
        capabilities=[Shell(), sk.openai(sk.directory(usecase_folder(tmp_path)))],
    )  # fmt: skip
    # the SDK's own tools say nothing of what they do: the deployment's catalog does
    async with declaring(harness(tmp_path), load_skill="read", exec_command="read") as h:
        agent = h.wrap(target, id="oa-box", framework_options={"run_config": config})
        chat = await chatted(agent, plan, lambda: openai_said(model))
    judged(chat)


# --------------------------------------------------------------------------- Kimi Code
@pytest.mark.parametrize("where", ["own", "isolation", "docker"])
async def test_kimi_does_the_data_work_its_skills_describe(
    where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untouched: None
) -> None:
    """Kimi Code's ``Skill`` tool loads a skill from its own skills folder and names that folder
    with it (``<skill-loaded ... dir="...">``); its ``Bash`` runs the script there — in its own
    working folder, or, sandboxed, in the run's sandbox, which is given the skill at that path."""
    from tests.support.kimi import KIMI_BIN, PlannedEndpoint, detached, kimi_target, text_of

    if KIMI_BIN is None:
        pytest.skip(
            "the kimi program is not installed (npm install -g @moonshot-ai/kimi-code@2.8.1)"
        )
    if where == "own" and MISSING:
        pytest.skip(f"python3 here lacks {MISSING}")
    box = None if where == "own" else place(where, tmp_path, monkeypatch)
    plan = Plan(
        load=lambda name, _: ("Skill", {"skill": name}),
        run=lambda command, _: ("Bash", {"command": command}),
    )
    said: list[str] = []

    def turns(body: dict[str, Any]) -> Any:
        messages = body["messages"]
        plan.step = sum(m.get("role") == "tool" for m in messages)  # a retried request: the same
        said[:] = [text_of(m.get("content")) for m in messages if m.get("role") == "tool"]
        return plan.next("\n".join(text_of(m.get("content")) for m in messages))

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        skills = sk.directory(usecase_folder(tmp_path))
        target = kimi_target(endpoint, tmp_path, skills=skills, **({"sandbox": box} if box else {}))
        async with harness(tmp_path) as h:
            agent = h.wrap(target, id=f"kimi-{where}")
            chat = await chatted(agent, plan, lambda: "\n".join(said))
        await detached()
    judged(chat)


# --------------------------------------------------------------------------- Claude Code
@needs_libs
@pytest.mark.parametrize("own_sandbox", [False, True], ids=["sandbox-off", "sandbox-on"])
async def test_claude_code_does_the_data_work_its_skills_describe(
    own_sandbox: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untouched: None
) -> None:
    """Claude Code itself (the CLI the SDK bundles, against a stand-in endpoint: no model, no
    key): its ``Skill`` tool loads a skill of the harness's plugin and gives its base folder;
    its ``Bash`` runs the script there, in its own working folder — and in its own OS sandbox
    when that is on (:data:`CLAUDE_SANDBOX`)."""
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.claude_endpoint import CLAUDE_BIN, MODEL, ClaudeEndpoint, isolated

    if CLAUDE_BIN is None:
        pytest.skip("the Claude Agent SDK's bundled CLI is not installed")
    if own_sandbox and not (shutil.which("bwrap") and shutil.which("socat")):
        pytest.skip("Claude Code's sandbox needs bubblewrap and socat here")
    plan = Plan(
        load=lambda name, _: ("Skill", {"skill": f"trellis:{name}"}),
        run=lambda command, _: ("Bash", {"command": command}),
    )
    said: list[str] = []

    class Planned(ClaudeEndpoint):
        def reply(self, body: dict[str, Any]) -> dict[str, Any]:
            from tests.support.claude_endpoint import results_of

            done = results_of(body)
            said[:] = done
            if not body.get("tools"):
                return {"type": "text", "text": "Sales work"}
            plan.step = len(done)
            turn = plan.next("\n".join(texts(body.get("messages"))))
            if isinstance(turn, str):
                return {"type": "text", "text": turn}
            tool, args = turn
            return {"type": "tool_use", "id": f"toolu_{len(done)}", "name": tool, "input": args}

    with isolated(monkeypatch, tmp_path), Planned() as endpoint:
        cwd = tmp_path / "work"
        cwd.mkdir()
        target = ClaudeAgentOptions(
            model=MODEL, system_prompt="Do the data work the skills describe.", max_turns=20,
            cwd=cwd, env=endpoint.env(tmp_path / "config"), cli_path=CLAUDE_BIN,
            plugins=[sk.claude(sk.directory(usecase_folder(tmp_path)))],
            sandbox=CLAUDE_SANDBOX if own_sandbox else None,
        )  # fmt: skip
        async with harness(tmp_path) as h:
            agent = h.wrap(target, id="claude-skills")
            chat = await chatted(agent, plan, lambda: "\n".join(said))
    judged(chat)


#: Claude Code's own sandbox, keeping every command in it (the harness adds that Claude Code
#: refuses to start where it cannot run one: ``failIfUnavailable``).
CLAUDE_SANDBOX: Final[SandboxSettings] = {"enabled": True, "allowUnsandboxedCommands": False}


@pytest.mark.parametrize("own_sandbox", [False, True], ids=["sandbox-off", "sandbox-on"])
async def test_claude_codes_own_sandbox_keeps_its_commands_writes_in_its_folder(
    own_sandbox: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code with its own OS sandbox on (bubblewrap here): a command's write outside its
    working folder fails, even one that asks to run unsandboxed (``dangerouslyDisableSandbox``,
    which ``allowUnsandboxedCommands: False`` turns down); a write in it works. With the
    sandbox off the same writes land, so the check sees the sandbox, not the command. Its reads
    are fenced too: the harness gives it ``denyRead`` of everything but the run's folders (on
    Linux), so another folder's file is not there; a command on the host is not fenced (the
    owner's call, docs/sandbox.md) and reads it."""
    from claude_agent_sdk import ClaudeAgentOptions

    from tests.support.claude_endpoint import (
        CLAUDE_BIN,
        MODEL,
        ClaudeEndpoint,
        isolated,
        results_of,
    )

    if CLAUDE_BIN is None:
        pytest.skip("the Claude Agent SDK's bundled CLI is not installed")
    if own_sandbox and not (shutil.which("bwrap") and shutil.which("socat")):
        pytest.skip("Claude Code's sandbox needs bubblewrap and socat here")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "note.txt").write_text("another folder's note\n")
    calls = [
        {"command": f"echo out > {outside}/plain.txt; echo plain=$?"},
        {"command": f"echo out > {outside}/asked.txt; echo asked=$?", "dangerouslyDisableSandbox": True},
        {"command": "echo in > inside.txt && cat inside.txt"},
        {"command": f"cat {outside}/note.txt"},
    ]  # fmt: skip
    said: list[str] = []

    class Escaping(ClaudeEndpoint):
        def reply(self, body: dict[str, Any]) -> dict[str, Any]:
            done = results_of(body)
            said[:] = done
            if not body.get("tools"):
                return {"type": "text", "text": "Files"}
            if len(done) < len(calls):
                n = len(done)
                return {"type": "tool_use", "id": f"toolu_{n}", "name": "Bash", "input": calls[n]}
            return {"type": "text", "text": "Done."}

    with isolated(monkeypatch, tmp_path), Escaping() as endpoint:
        cwd = tmp_path / "work"
        cwd.mkdir()
        target = ClaudeAgentOptions(
            model=MODEL, system_prompt="Write the files.", max_turns=10, cwd=cwd,
            env=endpoint.env(tmp_path / "config"), cli_path=CLAUDE_BIN,
            sandbox=CLAUDE_SANDBOX if own_sandbox else None,
        )  # fmt: skip
        async with harness(tmp_path) as h:
            agent = h.wrap(target, id="claude-own-sandbox")
            app = FastAPI()
            agent.serve_chat(app, path=PATH, identity=user_of)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://ui",
                headers={"x-user": "u1"}, timeout=300,
            ) as client:  # fmt: skip
                asked = {"id": "m1", "role": "user", "content": "Write the files."}
                events = await posted(client, {"threadId": "t1", "messages": [asked]})
                for _ in range(8):
                    outcome = events[-1].get("outcome") or {}
                    if outcome.get("type") != "interrupt":
                        break
                    answer = {"interruptId": outcome["interrupts"][0]["id"], "decision": "approve"}
                    events += await posted(client, {"threadId": "t1", "resume": [answer]})
    assert events[-1]["type"] == "RUN_FINISHED", (events[-1], said)
    bash = [
        e for e in events if e.get("type") == "TOOL_CALL_START" and e.get("toolCallName") == "Bash"
    ]
    assert len(bash) == len(calls), (bash, said)
    assert (cwd / "inside.txt").read_text() == "in\n", said
    landed = sorted(p.name for p in outside.iterdir() if p.name != "note.txt")
    assert landed == ([] if own_sandbox else ["asked.txt", "plain.txt"]), (landed, said)
    # the read fence the harness adds hides another folder from a sandboxed command; on the host
    # the same command reads it (not fenced: a deployment that must keep reads apart runs a
    # sandbox, or the harness in a container per tenant)
    if own_sandbox:
        assert "another folder's note" not in said[3], said
        assert "No such file" in said[3], said
    else:
        assert "another folder's note" in said[3], said


# --------------------------------------------------------------------------- a cloud store
#: Where a GCS emulator answers (``fsouza/fake-gcs-server``), for the cloud store's case: never
#: a real bucket.
EMULATOR: Final = os.environ.get("STORAGE_EMULATOR_HOST", "")


def _emulated_bucket() -> str:
    """A bucket of its own in the emulator, as ``gs://<bucket>/files``."""
    if not EMULATOR.startswith(("http://127.0.0.1:", "http://localhost:")):
        pytest.skip("no GCS emulator on this machine (STORAGE_EMULATOR_HOST=http://127.0.0.1:...)")
    gcsfs = pytest.importorskip("gcsfs")
    bucket = f"trellis-{os.urandom(4).hex()}"
    gcsfs.GCSFileSystem(token="anon").mkdir(bucket)
    return f"gs://{bucket}/files"


def _local(*roots: Path) -> set[str]:
    """Every path under ``roots`` (this machine's temporary, data and home folders)."""
    return {str(p) for root in roots if root.exists() for p in root.rglob("*")}


@pytest.mark.parametrize("where", ["shell", "isolation"])
async def test_a_cloud_stores_files_reach_the_user_and_this_machine_keeps_none(
    where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untouched: None
) -> None:
    """``TRELLIS_FILES_URL=gs://...`` (an emulator): the charts, table, workbook and PDF the
    skills' scripts write are in the bucket, each fetched by its ``url`` (streamed: the
    emulator's anonymous credentials sign no link), and the machine's temporary, data and
    home folders hold nothing of the runs once they end."""
    import tempfile

    url = _emulated_bucket()
    roots = [tmp_path / n for n in ("tmp", "data", "home")]
    for root, name in zip(roots, ("TMPDIR", "XDG_DATA_HOME", "HOME"), strict=True):
        root.mkdir()
        monkeypatch.setenv(name, str(root))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_GCE_CHECK", "True")  # no metadata server asked for credentials
    box = place(where, tmp_path, monkeypatch)
    plan = Plan(
        load=lambda name, _: ("load_skill", {"name": name}),
        run=lambda command, _: ("execute", {"command": command}),
    )
    model = PlannedChat(turns=[], plan=plan)
    skills = sk.directory(usecase_folder(tmp_path))
    before = _local(*roots)
    async with Harness(config=Settings(host_execution="allow", files_url=url), memory=False) as h:
        target = ReAct(
            "Do the data work.", model, skills=skills, **({"backend": box} if box else {})
        )
        chat = await chatted(h.wrap(target, id=f"gcs-{where}"), plan, lambda: chat_said(model))
        kept = {Path(p).name for p in h.files.fs.find(h.files.root)}
    judged(chat)
    given = {n for _, (_, names) in SKILLS.items() for n in names}
    assert given <= kept, kept
    left = sorted(_local(*roots) - before)
    if where == "isolation":  # every command ran in the run's workspace, gone with it
        assert left == [], left
    else:  # the shell is this machine's: a script's own temporary folders are its own
        ours = [p for p in left if Path(p).name.startswith("trellis") or Path(p).name in given]
        assert ours == [], ours
