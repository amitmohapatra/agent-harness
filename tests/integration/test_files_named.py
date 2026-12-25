"""A file the run wrote outside ``outputs/`` that its answer names reaches its user by itself,
on every arm: when it is in the folder the run works in — the run's folder on this machine, a
CLI's conversation's, a ``cwd`` of yours, a sandbox (the shared Docker container, a remote
service's, the OpenAI Agents SDK's own) — it is kept, announced and served as a file of
``outputs/`` is, whichever tool of the framework's own wrote it. One the answer does not name is
scratch: nothing is given, nothing said. One outside that folder, a link, one another run wrote
in a folder they share, is never given: the run's end names it in a warning
(``sandbox.LEFT_OUT``). So is, with why, one past the size kept or whose name is taken."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, cast

import httpx
import pytest
from agents import Agent as OpenAIAgent
from claude_agent_sdk import ClaudeAgentOptions
from fastapi import FastAPI, Request

from tests.integration.test_openai_agents_features import shell_call
from tests.support import planned
from tests.support.adapters import ARMS, BUILDERS, CLI, MORE_ARMS, options_of
from tests.support.arm import arm, declaring
from tests.support.isolation import fresh_root, root_helper
from tests.support.local_engine import LocalEngine
from tests.support.openai_model import Items, ScriptedModel
from tests.support.planned import FINAL, Call, PlannedChat
from tests.support.remote_sandbox import PausingRemoteSandboxes, RemoteSandboxes
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, ReAct, Settings, ask_user, sandbox
from trellis.contracts import RunEvent, RunEventType, RunStatus, ToolError
from trellis.harness import admission
from trellis.harness import sandbox as boxes
from trellis.harness.agui.sse import decode
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.sandbox.shared import SharedDockerSandbox
from trellis.runs import LeaseLostError

EVERY: Final = [*BUILDERS, *MORE_ARMS]
#: The tool each arm's own shell is (the harness's, for a framework with none): with the name of
#: its one argument.
SHELL: Final = {
    "function": ("sandbox_exec", "command"),
    "react": ("execute", "command"),
    "langgraph": ("sandbox_exec", "command"),
    "middleware": ("sandbox_exec", "command"),
    "graph": ("sandbox_exec", "command"),
    "deepagents": ("execute", "command"),
    "openai_agents": ("sandbox_exec", "command"),
    "claude_agent_sdk": ("Bash", "command"),
    "kimi": ("Bash", "command"),
    "react-deep": ("execute", "command"),
    "openai-sandbox": ("exec_command", "cmd"),
}
#: a command that writes a report beside ``outputs/`` and says where
WRITE: Final = "mkdir -p reports && printf '<p>q3</p>' > reports/q3.html && echo reports/q3.html"


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalFolders:
    """The runs' folders on this machine (a CLI's conversation's folder among them)."""
    made = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(boxes._DEFAULT, "default", sandbox(made))
    return made


#: what the planned models of the test answer once their plan is done (:func:`answers`)
SAYS: Final[list[str]] = []


@pytest.fixture(autouse=True)
def _says(monkeypatch: pytest.MonkeyPatch) -> None:
    """A LangChain model is copied as its tools are bound: what it answers is read here."""
    turn = planned.planned
    SAYS.clear()

    def said(plan: Any, results: Any, final: str, **offered: Any) -> Any:
        step = turn(plan, results, SAYS[-1] if SAYS else final, **offered)
        if isinstance(step, str) or not results:
            return step
        here = re.search(r"/\S*?trellis-run_\w+", results[0])  # ``{here}``: the run's folder
        if here is None:
            return step
        return step[0], {
            k: v.replace("{here}", here[0]) if isinstance(v, str) else v for k, v in step[1].items()
        }

    monkeypatch.setattr(planned, "planned", said)


def answers(models: list[Any], final: str) -> None:
    """Each planned model answers ``final`` once its plan is done."""
    SAYS.append(final)
    for model in models:  # Kimi Code's endpoint
        model.__dict__["final"] = final


def claude(tmp_path: Path, script: list[dict[str, Any]], **fields: Any) -> ClaudeAgentOptions:
    env = {
        "FAKE_CLAUDE_SCRIPT": json.dumps(script),
        "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
        "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
    }
    return ClaudeAgentOptions(cli_path=CLI, env=env, **fields)


async def ran(
    h: Harness, name: str, tmp_path: Path, commands: list[str], final: str = FINAL
) -> Any:
    """Arm ``name`` running ``commands`` in turn with its own shell, then answering ``final``
    (``{last}``: what its last command said)."""
    if name == "claude_agent_sdk":
        steps = [{"builtin": "Bash", "args": {"command": c}, "run": True} for c in commands]
        return h.wrap(claude(tmp_path, [*steps, {"text": final}]), id="named")
    if name == "openai_agents":  # the SDK's own ``ShellTool``, given for the harness's
        turns = [Items(shell_call(c, f"call_{n}")) for n, c in enumerate(commands)]
        model = ScriptedModel([*turns, final.replace("{last}", "reports/q3.html")])
        return h.wrap(OpenAIAgent(name="worker", model=model), id="named")
    tool, argument = SHELL[name]
    plan: list[Call] = [(tool, {argument: c}) for c in commands]
    seen: list[Any] = []
    extra: dict[str, Any] = {"harness_tools": True} if name == "graph" else {}
    target, tools = await ARMS[name](h, [], tmp_path, plan, seen=seen, **extra)
    if final != FINAL:
        answers(seen, final)
    if name == "kimi":  # its conversation's own folder, as a server's is
        target = dataclasses.replace(target, cwd=None)
    if name == "function":  # it has no shell but one it is given
        tools = [sandbox(LocalFolders(tmp_path / "given")).tools()]
    return arm(h.wrap(target, id="named", framework_options=options_of(target)), tools)


def named(events: list[dict[str, Any]], what: str) -> list[dict[str, Any]]:
    return [e["value"] for e in events if e.get("name") == what]


def left(events: list[RunEvent]) -> list[str]:
    """What the run's end warned of its files (the ``sandbox`` warnings)."""
    return [str(e.data["message"]) for e in events if e.data.get("code") == "sandbox"]


def files(events: list[RunEvent]) -> list[str]:
    return [
        str(e.data["file"])
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("name") == "file"
    ]


def succeeded(events: list[RunEvent]) -> None:
    last = events[-1]
    assert last.outcome is not None and last.outcome.value == "success", last


@pytest.mark.parametrize("framework", EVERY)
async def test_a_file_the_answer_names_is_downloaded_on_every_arm(
    tmp_path: Path, framework: str
) -> None:
    """Written by the arm's own shell beside ``outputs/``, named in the answer: its user
    downloads it over AG-UI under its path's name, another user does not; nothing warns."""
    config = Settings(files_url=(tmp_path / "store").as_uri(), host_execution="allow")
    async with Harness(config=config) as h:
        app = FastAPI()

        def who(request: Request) -> str:
            return request.headers.get("x-user", "")

        (await ran(h, framework, tmp_path, [WRITE])).serve_chat(app, identity=who)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
        ) as client:
            asked = {"id": "m1", "role": "user", "content": "The report, please"}
            said = await client.post("/agui/run", json={"threadId": "t1", "messages": [asked]})
            events = [e for _, e in decode(said.text)]
            assert events[-1].get("outcome") == {"type": "success"}, events[-1]
            given = [f["file"] for f in named(events, "file")]
            assert given == ["reports-q3.html"], named(events, "warning")
            url = named(events, "file")[0]["url"]
            got = await client.get(url)
            other = await client.get(url, headers={"x-user": "u2"})
    assert got.status_code == 200 and got.text == "<p>q3</p>"
    assert other.status_code == 404
    assert [w for w in named(events, "warning") if w["code"] == "sandbox"] == []


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", EVERY)
async def test_a_file_the_answer_does_not_name_is_scratch_on_every_arm(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    agent = await ran(harness, framework, tmp_path, [WRITE, "echo hi"], "All computed.")
    events = [e async for e in agent.stream("compute", user="u")]
    succeeded(events)
    assert files(events) == [] and left(events) == []


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", EVERY)
async def test_a_link_out_of_the_folder_is_never_given_on_any_arm(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """A link in the folder to a file outside it, named by the answer: what it leads to is not
    the run's, and is given to nobody; the run's end names it."""
    secret = tmp_path / "secret.txt"
    secret.write_text("the host's own")
    made = f"ln -s {secret} report.txt"
    agent = await ran(harness, framework, tmp_path, [made], "Saved report.txt.")
    events = [e async for e in agent.stream("the report", user="u")]
    succeeded(events)
    assert files(events) == []
    assert [w for w in left(events) if "report.txt" in w], left(events)


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", ["react", "claude_agent_sdk", "kimi", "openai-sandbox"])
async def test_a_file_that_cannot_be_given_is_said_with_why(
    harness: Harness, framework: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The box, a CLI's folder and the SDK's sandbox alike: one past the size kept, one whose
    name an ``outputs/`` file has (another text), and one with an unsafe name are left, each
    with why; a copy of an ``outputs/`` file is given once, and nothing said."""
    monkeypatch.setattr(boxes, "OUTPUT_MAX_BYTES", 8)
    made = (
        "mkdir -p outputs copies && printf one > outputs/a.csv && printf two > a.csv && "
        "printf same > outputs/b.csv && printf same > copies/b.csv && "
        "printf 123456789 > big.csv && printf x > 'q 3.csv'"
    )
    final = "Saved a.csv, copies/b.csv, big.csv and q 3.csv."
    agent = await ran(harness, framework, tmp_path, [made], final)
    events = [e async for e in agent.stream("the files", user="u")]
    succeeded(events)
    assert sorted(files(events)) == ["a.csv", "b.csv"]
    said = sorted(w for w in left(events) if "was not kept" in w)
    assert len(said) == 3, left(events)
    assert said[0] == "the output a.csv was not kept: its name a.csv is another output's"
    assert said[1] == "the output big.csv was not kept: 9 bytes, past the 8 kept"
    assert said[2].startswith("the output q 3.csv was not kept: 'q 3.csv' is not a file name")
    [folder] = {where for where, _, _ in await harness.files.files("")}
    assert await harness.files.read(folder, "a.csv") == b"one"


@pytest.mark.host_execution
async def test_a_named_folder_gives_its_first_files_and_counts_the_rest(
    harness: Harness, tmp_path: Path
) -> None:
    """The answer names a folder: the files directly in it, at most 20 (one named by itself
    first), the rest said — a folder of dependencies is not poured on the user."""
    made = "mkdir -p parts && for n in $(seq 10 34); do echo $n > parts/p$n.csv; done"
    agent = await ran(harness, "react", tmp_path, [made], "All in parts, p34.csv the last.")
    events = [e async for e in agent.stream("the parts", user="u")]
    succeeded(events)
    assert len(files(events)) == boxes.BESIDE_NAMED and files(events)[0] == "parts-p34.csv"
    [said] = left(events)
    assert said.startswith("Written outside outputs/") and said.count("parts/p") == 5, said


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", ["claude_agent_sdk", "kimi"])
async def test_in_a_folder_of_yours_only_what_the_runs_own_calls_name_is_given(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """Runs may share a ``cwd`` you give: what changed there as the run worked may be another
    run's (another user's). One this run's calls name is given; one they do not, and one that
    was there before, are not — the first said in a warning."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "old.csv").write_text("before")
    # a file another run writes meanwhile: no call of this run names it
    other = "$(printf 'ot%s' her.csv)"
    commands = [f"printf mine > inventory.csv; printf theirs > {other}"]
    final = "Saved inventory.csv; other.csv and old.csv are there too."
    agent = await ran(harness, framework, tmp_path, commands, final)
    agent = harness.wrap(dataclasses.replace(agent.target, cwd=str(work)), id="yours")
    events = [e async for e in agent.stream("the inventory", user="u")]
    succeeded(events)
    assert (work / "other.csv").read_text() == "theirs"
    assert files(events) == ["inventory.csv"]
    assert left(events) == [boxes.LEFT_OUT.format(files="other.csv")]
    assert (work / "inventory.csv").exists()  # a copy: the user's folder is as the run left it


@pytest.fixture
def service(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    """A sandbox provider: a remote service, or the shared Docker container (its real commands,
    run by the engine's double)."""
    if request.param == "remote":
        yield RemoteSandboxes(tmp_path / "service")
        return
    helper = root_helper()
    root = fresh_root(helper)
    with LocalEngine(helper).running():
        yield SharedDockerSandbox(root=next(root))
    next(root, None)


@pytest.mark.host_execution
@pytest.mark.parametrize("service", ["remote", "docker-shared"], indirect=True)
@pytest.mark.parametrize("framework", EVERY)
async def test_a_file_in_the_runs_sandbox_is_given_whichever_sandbox_it_is(
    harness: Harness,
    framework: str,
    tmp_path: Path,
    service: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The harness's sandbox tools on every arm, the sandbox someone else's: what its spec put
    there and the run left as it was is not the run's; what the run changed of it is."""
    monkeypatch.setitem(boxes._DEFAULT, "default", None)  # no shell but the sandbox's
    spec = boxes.SandboxSpec(files={"seed.csv": "seeded", "plan.md": "v1"})
    write = f"{WRITE} && printf v2 > plan.md"
    plan: list[Call] = [("sandbox_exec", {"command": write})]
    box = sandbox(service, spec=spec)
    if framework == "claude_agent_sdk":
        script = [
            {"tool": "sandbox_exec", "args": {"command": write}},
            {"text": "See reports/q3.html, plan.md and seed.csv."},
        ]
        target, tools = claude(tmp_path, script), [box.tools()]
    else:
        seen: list[Any] = []
        target, tools = await ARMS[framework](harness, [box.tools()], tmp_path, plan, seen=seen)
        answers(seen, "See reports/q3.html, plan.md and seed.csv.")
        if framework == "function":  # answers with FINAL and its last result
            plan[0][1]["command"] += " && echo plan.md seed.csv"
    agent = arm(harness.wrap(target, id="boxed", framework_options=options_of(target)), tools)
    events = [e async for e in agent.stream("the report", user="u")]
    succeeded(events)
    assert sorted(files(events)) == ["plan.md", "reports-q3.html"], left(events)
    assert left(events) == []


@pytest.mark.host_execution
async def test_a_sandboxed_kimis_own_files_are_given(harness: Harness, tmp_path: Path) -> None:
    """Kimi Code in a sandbox: what its own ``Bash`` leaves in the working folder there."""
    from tests.support.kimi import PlannedEndpoint, kimi_target, needs_kimi

    if needs_kimi.args[0]:
        pytest.skip(needs_kimi.kwargs["reason"])
    box = sandbox(RemoteSandboxes(tmp_path / "service"))
    async with PlannedEndpoint([("Bash", {"command": WRITE})]).serving() as endpoint:
        endpoint.final = "The report is reports/q3.html."
        target = kimi_target(endpoint, tmp_path, sandbox=box)
        agent = harness.wrap(target, id="kimi-boxed")
        events = [e async for e in agent.stream("the report", user="u")]
    succeeded(events)
    assert files(events) == ["reports-q3.html"] and left(events) == []


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", [*(a for a in BUILDERS if a != "function"), "react-deep"])
async def test_a_file_written_before_a_pause_is_given_when_the_resumed_run_names_it(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """The arm's own shell writes the report, the run pauses at a question, and the attempt that
    ends it, which wrote nothing, names the report: it is the run's all the same. One written
    outside the folder before the pause is said."""
    outside = tmp_path / "elsewhere.html"
    write = f"{WRITE}; echo x > {outside}"
    ask = {"question": "Go on?", "options": ["yes", "no"]}
    # Claude Code and Kimi Code ask with their own question tool, the declared one its leave
    choices = [{"label": o, "description": ""} for o in ask["options"]]
    own = {"questions": [{"question": ask["question"], "header": "Go", "options": choices}]}
    final = f"The report is reports/q3.html, a copy at {outside}."
    if framework == "claude_agent_sdk":
        script = [
            {"builtin": "Bash", "args": {"command": write}, "run": True},
            {"builtin": "AskUserQuestion", "args": own},
            {"text": final},
        ]
        target, tools = claude(tmp_path, script), [ask_user()]
    else:
        tool, argument = SHELL[framework]
        asks: Call = ("AskUserQuestion", own) if framework == "kimi" else ("ask_user", ask)
        plan: list[Call] = [(tool, {argument: write}), asks]
        seen: list[Any] = []
        extra: dict[str, Any] = {"harness_tools": True} if framework == "graph" else {}
        sources: list[Any] = [ask_user()]
        if framework == "openai_agents":
            sources.append(sandbox(LocalFolders(tmp_path / "given")).tools())
        target, tools = await ARMS[framework](harness, sources, tmp_path, plan, seen=seen, **extra)
        answers(seen, final)
        if framework == "kimi":
            target = dataclasses.replace(target, cwd=None)
    agent = arm(harness.wrap(target, id="pausing", framework_options=options_of(target)), tools)
    first = await agent.run("the report", user="u", thread="t")
    assert first.status is RunStatus.PAUSED and first.interrupt is not None, first
    done = await agent.resume(first.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    assert done.status is RunStatus.SUCCESS, done.error
    kept = [name for _, name, _ in await harness.files.files("")]
    assert kept == ["reports-q3.html"], kept


@pytest.mark.host_execution
async def test_a_paused_sandbox_agents_file_is_given_when_the_resumed_run_names_it(
    tmp_path: Path,
) -> None:
    """The OpenAI ``SandboxAgent`` paused for an approval: the SDK makes its sandbox again from
    its snapshot, and what the run wrote there before the pause is still its own; nothing is
    given while it waits."""
    plan: list[Call] = [("exec_command", {"cmd": WRITE}), ("exec_command", {"cmd": "echo hi"})]
    seen: list[Any] = []
    config = Settings(files_url=f"memory://sdk-paused-{id(tmp_path)}", host_execution="allow")
    async with declaring(Harness(config=config), exec_command="irreversible") as h:
        target, _ = await ARMS["openai-sandbox"](h, [], tmp_path, plan, seen=seen)
        answers(seen, "The report is reports/q3.html.")
        agent = h.wrap(target, id="sdk-paused", framework_options=options_of(target))
        done, pauses = await agent.run("the report", user="u", thread="t"), 0
        while done.interrupt is not None:
            assert await h.files.files("") == []
            pauses += 1
            done = await agent.resume(done.interrupt.interrupt_id, "approve", reviewer="u")
        assert done.status is RunStatus.SUCCESS and pauses == 2, done
        assert [name for _, name, _ in await h.files.files("")] == ["reports-q3.html"]


@pytest.mark.host_execution
async def test_a_paused_runs_remote_sandbox_gives_the_file_once_resumed(
    harness: Harness, tmp_path: Path
) -> None:
    """The sandbox is snapshotted, paused and attached again: what it held before the run's
    first command is still not the run's, what the run wrote before the pause is."""
    service = PausingRemoteSandboxes(tmp_path / "service")
    box = sandbox(service, spec=boxes.SandboxSpec(files={"seed.csv": "seeded"}))
    plan: list[Call] = [
        ("sandbox_exec", {"command": WRITE}),
        ("ask_user", {"question": "Go on?", "options": ["yes", "no"]}),
        ("sandbox_exec", {"command": "echo hi"}),
    ]
    seen: list[Any] = []
    target, tools = await ARMS["react"](
        harness, [box.tools(), ask_user()], tmp_path, plan, seen=seen
    )
    answers(seen, "reports/q3.html, from seed.csv.")
    agent = arm(harness.wrap(target, id="remote-pausing"), tools)
    first = await agent.run("the report", user="u", thread="t")
    assert first.interrupt is not None, first
    done = await agent.resume(first.interrupt.interrupt_id, "answer", answer="yes", reviewer="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert [name for _, name, _ in await harness.files.files("")] == ["reports-q3.html"]


@pytest.mark.host_execution
async def test_a_failed_run_gives_nothing_it_wrote(harness: Harness, tmp_path: Path) -> None:
    async def fails(input: str, agent: Any) -> str:
        await agent.tools.call("sandbox_exec", command=WRITE)
        raise RuntimeError("reports/q3.html is not ready")

    box = sandbox(FakeSandboxes())
    events = [
        e async for e in arm(harness.wrap(fails, id="fails"), [box.tools()]).stream("go", user="u")
    ]
    assert events[-1].outcome is not None and events[-1].outcome.value == "error"
    assert files(events) == []


@pytest.mark.host_execution
async def test_a_file_lost_with_its_sandbox_is_said(harness: Harness, tmp_path: Path) -> None:
    """The sandbox goes before the run's end reads it: the run ends as it would, and says both
    that its files were not read and which of them the answer names."""
    service = RemoteSandboxes(tmp_path / "service")

    async def loses(input: str, agent: Any) -> str:
        await agent.tools.call("sandbox_exec", command=WRITE)
        service.lose(service.alive()[0])
        return "The report is reports/q3.html."

    agent = arm(harness.wrap(loses, id="loses"), [sandbox(service).tools()])
    events = [e async for e in agent.stream("go", user="u")]
    succeeded(events)
    unread, said = left(events)
    assert unread.startswith("the run's sandbox was not read for its files")
    assert files(events) == [] and said == boxes.LEFT_OUT.format(files="reports/q3.html")


#: How a file tool may name ``reports/data.csv``: from the root as Deep Agents' file tools name
#: every file, from the folder the run works in, and by its whole path on the machine.
FORMS: Final = {
    "virtual": "/reports/data.csv",
    "relative": "reports/data.csv",
    "real": "{here}/reports/data.csv",
}
#: Each arm's own file tool, with the names of its arguments (none for ``openai_agents``: a
#: sandbox's ``sandbox_write``, as a graph with no file tool has).
WRITER: Final = {
    "react": ("write_file", "file_path"),
    "react-deep": ("write_file", "file_path"),
    "deepagents": ("write_file", "file_path"),
    "langgraph": ("sandbox_write", "path"),
    "middleware": ("sandbox_write", "path"),
    "graph": ("sandbox_write", "path"),
    "openai_agents": ("sandbox_write", "path"),
    "claude_agent_sdk": ("Write", "file_path"),
    "kimi": ("Write", "path"),
}


@pytest.mark.host_execution
@pytest.mark.parametrize(
    ("framework", "form"),
    [
        (framework, form)
        for framework, (tool, _) in WRITER.items()
        for form in FORMS
        if form != "virtual" or tool == "write_file"  # elsewhere the machine's own root
    ],
)
async def test_a_file_tools_file_is_given_however_its_path_is_written(
    harness: Harness, framework: str, form: str, tmp_path: Path
) -> None:
    """One file, each way the arm's own file tool may name it — Deep Agents keeps the first two
    in the graph's state, the third in the run's folder —: the answer names it, its user gets it
    under one name."""
    from tests.integration.test_react_long_tasks import STEPS

    tool, argument = WRITER[framework]
    final = "The figures are in reports/data.csv."
    work = tmp_path / "work"
    work.mkdir()
    path = FORMS[form].replace("{here}", str(work)) if tool == "Write" else FORMS[form]
    call = {argument: path, "content": "a,b\n1,2\n"}
    if framework == "claude_agent_sdk":
        script = [{"builtin": "Write", "args": call, "run": True}, {"text": final}]
        target, tools = claude(tmp_path, script, cwd=str(work)), []
    elif framework == "kimi":
        seen: list[Any] = []
        target, tools = await ARMS["kimi"](harness, [], tmp_path, [(tool, call)], seen=seen)
        answers(seen, final)
        target = dataclasses.replace(target, cwd=str(work))
    else:
        seen = []
        boxed = tool == "sandbox_write"
        shell, named_ = ("sandbox_exec", "command") if boxed else SHELL[framework]
        plan: list[Call] = [(shell, {named_: "pwd"}), (tool, call)]
        sources: list[Any] = [sandbox(LocalFolders(tmp_path / "given")).tools()] if boxed else []
        if boxed:
            boxes._DEFAULT["default"] = None  # no shell but the sandbox's
        target, tools = await ARMS[framework](harness, sources, tmp_path, plan, seen=seen)
        answers(seen, final)
    agent = arm(harness.wrap(target, id="forms"), tools)
    # a long task: ``ReAct`` offers its file tools
    events = [e async for e in agent.stream(STEPS + "save the figures", user="u")]
    succeeded(events)
    assert files(events) == ["reports-data.csv"], left(events)
    [(folder, _, _)] = await harness.files.files("")
    assert await harness.files.read(folder, "reports-data.csv") == b"a,b\n1,2\n"
    assert left(events) == []


async def test_a_file_on_a_disk_of_yours_is_said_not_to_be_the_users(
    harness: Harness, tmp_path: Path
) -> None:
    """Deep Agents' files on a backend of yours (``FilesystemBackend``), which every run shares:
    one the answer names is given to nobody, and said."""
    from deepagents.backends import FilesystemBackend

    from tests.integration.test_react_long_tasks import STEPS

    model = PlannedChat([("write_file", {"file_path": "/plan.md", "content": "x"})])
    answers([model], "The plan is in plan.md.")
    disk = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    declaring(harness, write_file="read")
    agent = harness.wrap(ReAct("s", model, backend=disk), id="disk")
    events = [e async for e in agent.stream(STEPS + "plan it", user="u")]
    succeeded(events)
    assert (tmp_path / "plan.md").exists() and files(events) == []
    assert left(events) == [boxes.LEFT_OUT.format(files="/plan.md")]


def _together(tmp_path: Path, work: Path, name: str, other: str) -> ClaudeAgentOptions:
    """Claude Code working in ``work``: writes ``outputs/<name>.csv``, then ends once the
    ``other`` run in that folder has written its own too (``<other>.ready``)."""
    command = (
        f"echo {name} > outputs/{name}.csv && touch {tmp_path}/{name}.ready && "
        f"for n in $(seq 600); do [ -f {tmp_path}/{other}.ready ] && break; sleep 0.05; done"
    )
    own = tmp_path / name
    own.mkdir()
    script = [{"builtin": "Bash", "args": {"command": command}, "run": True}, {"text": "Done."}]
    return claude(own, script, cwd=str(work))


def _shared(tmp_path: Path) -> Path:
    """A folder two runs share, a file neither's calls name in its ``outputs/`` already."""
    work = tmp_path / "work"
    (work / "outputs").mkdir(parents=True)
    (work / "outputs" / "part.csv").write_text("x")
    return work


def _slowly(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    """The file store takes a moment: runs that end together keep their files at once."""
    put = harness.files.put

    async def slow(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.3)
        return await put(*args, **kwargs)

    monkeypatch.setattr(harness.files, "put", slow)


@pytest.mark.host_execution
async def test_two_runs_ending_together_in_one_folder_each_give_their_own_files_once(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs share a ``cwd`` and end at once: each file in ``outputs/`` reaches one user —
    the one whose run's calls name it; one neither names, the first to end — and both runs end."""
    work = _shared(tmp_path)
    _slowly(harness, monkeypatch)

    async def one(name: str, other: str) -> list[RunEvent]:
        agent = harness.wrap(_together(tmp_path, work, name, other), id=f"shares-{name}")
        return [e async for e in agent.stream("write", user=name)]

    ada, bob = await asyncio.wait_for(asyncio.gather(one("ada", "bob"), one("bob", "ada")), 60)
    for events in (ada, bob):
        succeeded(events)
        assert left(events) == []
    assert "ada.csv" in files(ada) and "bob.csv" in files(bob)
    assert sorted([*files(ada), *files(bob)]) == ["ada.csv", "bob.csv", "part.csv"]
    assert list((work / "outputs").rglob("*")) == []  # each taken, nothing left behind


@pytest.mark.host_execution
@pytest.mark.parametrize("at_once", [2, 1], ids=["together", "in-turn"])
async def test_two_sub_agents_in_one_folder_give_each_file_once(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at_once: int
) -> None:
    """Two sub-agents of one run in one folder, at work at once or — as a busy machine has them
    (``admission``) — one after the other: their user gets each file once, on the run they
    watch, and the run ends."""
    monkeypatch.setattr(admission, "ADMISSION", admission.Admission(start=at_once, floor=at_once))
    if at_once == 1:  # neither waits for the other: the first ends before the second starts
        for name in ("ada", "bob"):
            (tmp_path / f"{name}.ready").touch()
    work = _shared(tmp_path)
    _slowly(harness, monkeypatch)
    makers = [
        harness.wrap(_together(tmp_path, work, name, other), id=name, description="Writes.")
        for name, other in (("ada", "bob"), ("bob", "ada"))
    ]

    async def asks(input: str, agent: Any) -> str:
        calls = [agent.tools.call(name, message="write") for name in ("ada", "bob")]
        return " ".join(str(said) for said in await asyncio.gather(*calls))

    parent = arm(harness.wrap(asks, id="parent"), makers)
    events = await asyncio.wait_for(_events(parent), 60)
    succeeded(events)
    assert sorted(files(events)) == ["ada.csv", "bob.csv", "part.csv"], left(events)


async def _events(agent: Any) -> list[RunEvent]:
    return [e async for e in agent.stream("write", user="u")]


@pytest.mark.host_execution
async def test_a_file_the_store_refuses_goes_back_where_it_was(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store is down as the run ends: the run fails, and its files are in ``outputs/`` as
    it left them, for the attempt made again; one written there since is not overwritten."""
    work = _shared(tmp_path)
    (tmp_path / "bob.ready").touch()

    async def down(*args: Any, **kwargs: Any) -> Any:
        (work / "outputs" / "part.csv").write_text("newer")
        raise ConnectionError("the store is down")

    monkeypatch.setattr(harness.files, "put", down)
    agent = harness.wrap(_together(tmp_path, work, "ada", "bob"), id="refused")
    done = await agent.run("write", user="u")
    assert done.error is not None and done.error.code == "OUTPUTS_NOT_KEPT"
    assert (work / "outputs" / "ada.csv").read_text() == "ada\n"
    assert (work / "outputs" / "part.csv").read_text() == "newer"
    assert sorted(p.name for p in (work / "outputs").rglob("*")) == ["ada.csv", "part.csv"]


@pytest.mark.host_execution
async def test_an_error_reading_a_runs_files_never_leaves_it_unfinished(
    harness: Harness, tmp_path: Path
) -> None:
    """The sandbox's service is unreachable as the run ends, an error of its own kind: the run
    ends ``ERROR``, saying so."""
    service = RemoteSandboxes(tmp_path / "service")

    async def cut_off(input: str, agent: Any) -> str:
        await agent.tools.call("sandbox_exec", command=WRITE)
        service.down = True
        return "The report is reports/q3.html."

    agent = arm(harness.wrap(cut_off, id="cut-off"), [sandbox(service).tools()])
    done = await agent.run("go", user="u")
    assert done.status is RunStatus.ERROR and done.error is not None
    assert "unreachable" in done.error.message


def test_a_file_that_cannot_be_taken_is_said_and_one_gone_is_passed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each step meets a file another run took since it was listed: passed over, never an error;
    one this process may not move is left, said."""

    class Run:
        warned: Final[list[str]] = []
        events = SimpleNamespace(warning=lambda _code, said: Run.warned.append(said))
        seen = SimpleNamespace(observed=[], begun={})
        replay = SimpleNamespace(journal=SimpleNamespace(trajectory=[], seen=seen))

    here, run = tmp_path / "outputs", cast("Any", Run())
    here.mkdir()
    (here / "held.csv").write_text("x")
    gone = here / "gone.csv"
    listed = boxes._outputs_of(here)
    monkeypatch.setattr(boxes, "_outputs_of", lambda _: [("gone.csv", gone, 1)])
    boxes._taken(run, here, here / ".run")
    assert Run.warned == []

    def refused(self: Path, target: Path) -> Path:
        raise PermissionError("not yours")

    monkeypatch.setattr(boxes, "_outputs_of", lambda _: listed)
    monkeypatch.setattr(Path, "rename", refused)
    boxes._taken(run, here, here / ".run")
    assert Run.warned == ["the output held.csv was not kept: not yours"]
    assert (here / "held.csv").exists()
    with pytest.raises(ToolError, match="no longer there"):
        boxes._written(gone)
    monkeypatch.setattr(Path, "is_file", lambda _: True)  # there as it is asked, then gone
    assert boxes._sized(gone) == []


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", ["claude_agent_sdk", "kimi"])
async def test_a_file_a_run_is_still_writing_is_left_to_it(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """A run ends while another's call is still at work in their folder, its file already there:
    the file is that run's, given as it ends — not the first to end's."""
    work = tmp_path / "work"
    work.mkdir()
    command = (
        f"mkdir -p outputs && echo ada > outputs/ada.csv && touch {tmp_path}/written && "
        f"for n in $(seq 400); do [ -f {tmp_path}/first ] && break; sleep 0.05; done"
    )
    slow = await ran(harness, framework, tmp_path, [command], "Done.")
    slow = harness.wrap(dataclasses.replace(slow.target, cwd=str(work)), id="slow")
    quick = harness.wrap(claude(tmp_path, [{"text": "hi"}], cwd=str(work)), id="quick")
    at_work = asyncio.create_task(_events(slow))
    while not (tmp_path / "written").exists():  # noqa: ASYNC110 - the CLI's own shell writes it
        await asyncio.sleep(0.02)
    first = await _events(quick)
    succeeded(first)
    assert files(first) == [] and (work / "outputs" / "ada.csv").exists()
    (tmp_path / "first").touch()
    events = await asyncio.wait_for(at_work, 60)
    succeeded(events)
    assert files(events) == ["ada.csv"]


async def test_a_lease_lost_as_its_files_are_kept_is_no_failure_of_the_run(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another worker has the run by then: nothing is recorded of it here, not a failure either."""

    async def lost(*_: Any) -> None:
        raise LeaseLostError("another worker has it", code="LEASE_LOST", status=409)

    async def answers_it(input: str, agent: Any) -> str:
        return "done"

    monkeypatch.setattr(boxes, "delivered", lost)
    with pytest.raises(LeaseLostError):
        await harness.wrap(answers_it, id="lost").run("go", user="u")
