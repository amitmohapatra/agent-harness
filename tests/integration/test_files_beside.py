"""A file a run writes for its user is never lost without a word, on every arm. A file in a
folder inside ``outputs/`` is the user's: kept, announced and served under its path's name
(``reports/data.csv`` as ``reports-data.csv``). A file written anywhere else is not given to
the user: the model is told so after the call where its framework has a channel for it (the
harness's shells' results, Claude Code's ``PostToolUse`` context, the OpenAI ``SandboxAgent``'s
shell result), and the run's end says it in a warning — on the stream and in the run's log —
naming each such file its answer names (one a reply tells the user of), never a scratch
file the answer does not name, nor one the user was given."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.adapters import ARMS, BUILDERS, CLI, MORE_ARMS, options_of
from tests.support.arm import arm
from tests.support.planned import Call
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, Settings, sandbox
from trellis.contracts import RunEvent, RunEventType
from trellis.harness import sandbox as boxes
from trellis.harness.sandbox.local import LocalFolders

#: what the run's end says of files written beside ``outputs/`` (the start of its message)
LEFT: Final = boxes.LEFT_OUT.split("{")[0]


def warnings(events: list[RunEvent]) -> list[str]:
    return [
        str(e.data.get("message"))
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("name") == "warning"
    ]


def files(events: list[RunEvent]) -> list[str]:
    return [
        str(e.data["file"])
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("name") == "file"
    ]


def succeeded(events: list[RunEvent]) -> None:
    last = events[-1]
    assert last.outcome is not None and last.outcome.value == "success", last


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalFolders:
    """The runs' folders on this machine (a CLI's conversation's folder among them)."""
    made = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(boxes._DEFAULT, "default", sandbox(made))
    return made


#: Each plan, in a sandbox of the harness's, and whether the run's end warns: a file the answer
#: names left beside ``outputs/``; one the user is given; a scratch file the answer does not
#: name; nothing written at all.
CASES: Final[dict[str, tuple[list[Call], bool]]] = {
    "beside-named": ([("sandbox_exec", {"command": "touch report.html"})], True),
    "given": ([("sandbox_write", {"path": "outputs/report.html", "content": "<p/>"})], False),
    "scratch": (
        [("sandbox_exec", {"command": "touch build.py"}), ("sandbox_exec", {"command": "echo hi"})],
        False,
    ),
    "nothing": ([("sandbox_exec", {"command": "echo hi"})], False),
    "moved": (  # written beside, then written where the user gets it: given
        [
            ("sandbox_write", {"path": "report.html", "content": "<p/>"}),
            ("sandbox_write", {"path": "outputs/report.html", "content": "<p/>"}),
        ],
        False,
    ),
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_the_runs_end_names_a_file_its_answer_names_that_the_user_was_not_given(
    harness: Harness, framework: str, case: str, tmp_path: Path
) -> None:
    """Every arm, the harness's sandbox: a file the answer names left beside ``outputs/`` is
    named in a warning as the run ends, and given to nobody; a run that gave its file, left
    only a scratch file its answer does not name, or wrote nothing, warns of nothing."""
    plan, warns = CASES[case]
    provider = FakeSandboxes()
    target, tools = await ARMS[framework](harness, [sandbox(provider).tools()], tmp_path, plan)
    agent = arm(
        harness.wrap(target, id=f"beside-{framework}", framework_options=options_of(target)),
        tools,
    )
    events = [e async for e in agent.stream("make the report", user="u")]
    succeeded(events)
    left = [w for w in warnings(events) if w.startswith(LEFT)]
    if warns:
        assert left == [boxes.LEFT_OUT.format(files="report.html")], warnings(events)
        assert files(events) == []
    else:
        assert left == [], left
    if case in ("given", "moved"):
        assert files(events) == ["report.html"]


#: a path below ``outputs/`` each of whose parts is a file name, joined longer than one is
LONG: Final = f"{'a' * 70}/{'b' * 60}.csv"


async def test_a_file_in_a_folder_inside_outputs_is_given_under_its_paths_name(
    harness: Harness, tmp_path: Path
) -> None:
    """``outputs/reports/data.csv`` is the user's as ``reports-data.csv``; a name with a part
    that is not one safe path part, one whose joined name is too long or is another's, and a
    file past the size kept are left, each said in a warning; nothing is given from beside the
    folder."""
    provider = FakeSandboxes()
    plan: list[Call] = [
        ("sandbox_write", {"path": "outputs/reports/data.csv", "content": "a\n"}),
        ("sandbox_write", {"path": "outputs/bad name/x.csv", "content": "b\n"}),
        ("sandbox_write", {"path": "outputs/a/big.bin", "content": "c" * 20}),
        ("sandbox_write", {"path": "outputs/q-1.csv", "content": "d\n"}),
        ("sandbox_write", {"path": "outputs/q/1.csv", "content": "e\n"}),
        ("sandbox_write", {"path": f"outputs/{LONG}", "content": "f\n"}),
        ("sandbox_write", {"path": "reports/summary.html", "content": "<p/>"}),
    ]
    target, tools = await ARMS["react"](harness, [sandbox(provider).tools()], tmp_path, plan)
    agent = arm(harness.wrap(target, id="nested"), tools)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(boxes, "OUTPUT_MAX_BYTES", 10)
        events = [e async for e in agent.stream("make the report", user="u")]
    succeeded(events)
    assert files(events) == ["reports-data.csv", "q-1.csv"]
    said = warnings(events)
    assert any("q/1.csv was not kept: its name q-1.csv is another output's" in w for w in said)
    joined = LONG.replace("/", "-")  # each part a name, the whole longer than one is kept
    assert any(f"{LONG} was not kept: {joined!r} is not a file name" in w for w in said), said
    assert any("bad name/x.csv was not kept" in w for w in said), said
    assert any("a/big.bin was not kept" in w for w in said), said
    [run] = {e.run_id for e in events}
    folder = (await harness.files.files(""))[0][0]
    assert await harness.files.read(folder, "reports-data.csv") == b"a\n"
    assert run


def test_a_path_below_outputs_is_named_by_its_parts_only_when_each_is_a_file_name() -> None:
    from trellis.contracts import ToolError

    assert boxes.given_name("q3.csv") == "q3.csv"
    assert boxes.given_name("reports/2026/q3.csv") == "reports-2026-q3.csv"
    for bad in ("../x.csv", "a/../x.csv", "a b/x.csv", ".hidden/x.csv", "a/.x", "con/x.csv"):
        with pytest.raises(ToolError):
            boxes.given_name(bad)


@pytest.mark.host_execution
async def test_claude_is_told_after_its_own_call_of_a_file_it_left_beside_outputs(
    harness: Harness, tmp_path: Path, folders: LocalFolders
) -> None:
    """Claude Code's own ``Bash`` copies a kept result beside ``outputs/``, its ``Write``
    writes a file in a folder of its own: after each call Claude is told once, in its
    ``PostToolUse`` context (its tools and words as they are), that the file is not the
    user's; the answer names both, so the run's end names both. A file in ``outputs/reports/``
    is the user's."""
    script = [
        {"builtin": "Bash", "args": {"command": "printf 'a,b\\n' > inventory.csv"}, "run": True},
        {"builtin": "Write", "args": {"file_path": "reports/summary.html", "content": "<p/>"}},
        {"builtin": "Write", "args": {"file_path": "reports/summary.html", "content": "<b/>"}},
        {"builtin": "Write", "args": {"file_path": "outputs/reports/s.html", "content": "<p/>"}},
        {"builtin": "Bash", "args": {"command": "echo 1 >> inventory.csv"}, "run": True},
        {
            "builtin": "Bash",
            "args": {"command": "mkdir -p outputs/reports && echo 1 > outputs/reports/q.csv"},
            "run": True,
        },
        {"text": "I saved inventory.csv and reports/summary.html in the working folder."},
    ]
    record = tmp_path / "cli.json"
    target = _claude(tmp_path, script, record)
    agent = harness.wrap(target, id="claude-beside")
    events = [e async for e in agent.stream("save the inventory", user="u1")]
    succeeded(events)
    added = [json.loads(line) for line in (tmp_path / "cli.json.added").read_text().splitlines()]
    assert len(added) == 2, added
    assert added[0].endswith("so not given to the user: inventory.csv."), added
    assert added[1].endswith("so not given to the user: reports/summary.html."), added
    assert files(events) == ["reports-q.csv"]
    left = [w for w in warnings(events) if w.startswith(LEFT)]
    assert left == [boxes.LEFT_OUT.format(files="inventory.csv, reports/summary.html")], left


@pytest.mark.host_execution
async def test_claude_that_writes_only_in_outputs_is_told_nothing_more(
    harness: Harness, tmp_path: Path, folders: LocalFolders
) -> None:
    """A run that writes only the user's file: no context added after any call, no warning."""
    script = [
        {"builtin": "Bash", "args": {"command": "mkdir -p outputs && echo 1 > outputs/q.csv"}},
        {"text": "saved q.csv"},
    ]
    script[0]["run"] = True
    record = tmp_path / "cli.json"
    agent = harness.wrap(_claude(tmp_path, script, record), id="claude-given")
    events = [e async for e in agent.stream("save it", user="u1")]
    succeeded(events)
    assert not (tmp_path / "cli.json.added").exists()
    assert files(events) == ["q.csv"]
    assert [w for w in warnings(events) if w.startswith(LEFT)] == []


def _claude(tmp_path: Path, script: list[dict[str, Any]], record: Path) -> Any:
    from claude_agent_sdk import ClaudeAgentOptions

    return ClaudeAgentOptions(
        cli_path=CLI,
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(record),
            "FAKE_CLAUDE_SESSIONS": str(tmp_path),
            "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
        },
    )


async def test_kimi_has_no_channel_after_its_call_so_the_runs_end_names_the_files(
    tmp_path: Path, folders: LocalFolders
) -> None:
    """Kimi Code's calls pass no seam the harness can answer after: what it left beside
    ``outputs/`` in its conversation's folder is named as the run ends (the answer names it),
    its requests carry no word of it; what it left in ``outputs/reports/`` is the user's."""
    from tests.support.kimi import PlannedEndpoint, kimi_target, needs_kimi

    if needs_kimi.args[0]:
        pytest.skip(needs_kimi.kwargs["reason"])
    made = "mkdir -p reports outputs/reports && echo a > reports/data.csv && echo b > outputs/reports/q.csv"
    config = Settings(host_execution="allow", files_url=f"memory://kimi-beside-{id(tmp_path)}")
    async with PlannedEndpoint().serving() as endpoint, Harness(config=config) as h:
        endpoint.plan = [("Bash", {"command": made})]
        endpoint.final = "Both are in reports/data.csv."
        target = dataclasses.replace(kimi_target(endpoint, tmp_path), cwd=None)
        agent = h.wrap(target, id="kimi-beside")
        events = [e async for e in agent.stream("make the reports", user="u1")]
        succeeded(events)
        assert files(events) == ["reports-q.csv"]
        left = [w for w in warnings(events) if w.startswith(LEFT)]
        assert left == [boxes.LEFT_OUT.format(files="reports/data.csv")], warnings(events)
        assert "so not given to the user" not in endpoint.said()


@pytest.mark.host_execution
async def test_the_sdk_sandbox_shell_is_told_and_its_outputs_folders_are_given(
    harness: Harness, tmp_path: Path
) -> None:
    """The OpenAI ``SandboxAgent``'s own shell: a file in ``outputs/reports/`` is the user's;
    one written outside its workspace by a path the command names is told with the
    command's result, once, and named as the run ends."""
    report = tmp_path / "elsewhere" / "report.html"
    report.parent.mkdir()
    plan: list[Call] = [
        ("exec_command", {"cmd": "mkdir -p outputs/reports && echo a > outputs/reports/d.csv"}),
        ("exec_command", {"cmd": f"echo '<p/>' > {report}"}),
    ]
    seen: list[Any] = []
    target, tools = await ARMS["openai-sandbox"](harness, [], tmp_path, plan, seen=seen)
    target.model.final = f"Saved to {report}."
    agent = arm(harness.wrap(target, id="sdk-beside", framework_options=options_of(target)), tools)
    events = [e async for e in agent.stream("make the report", user="u")]
    succeeded(events)
    assert files(events) == ["reports-d.csv"]
    said = seen[0].said()
    assert said.count(f"so not given to the user: {report}.") == 1, said
    left = [w for w in warnings(events) if w.startswith(LEFT)]
    assert left == [boxes.LEFT_OUT.format(files=str(report))], warnings(events)


class _Run:
    """What the harness's readings of a folder use of a run: its framework's folder, its
    options, its journal and its warnings."""

    def __init__(self, folder: Path | None = None, options: dict[str, Any] | None = None) -> None:
        from types import SimpleNamespace

        self.framework_options = options or {}
        self.warned: list[str] = []
        self.events = SimpleNamespace(warning=lambda _code, message: self.warned.append(message))
        adapter = SimpleNamespace(workdir=lambda _target, _options: folder)
        self.agent = SimpleNamespace(adapter=adapter, target=None)
        self.replay = SimpleNamespace(journal=SimpleNamespace(written={}, files=[]))


def test_a_file_tool_write_is_said_once_by_its_path_in_the_folder_or_its_whole_path(
    tmp_path: Path,
) -> None:
    """A file tool's write beside ``outputs/``: by its path in the folder, or its whole path
    outside it, once; one in ``outputs/`` (at any depth) or directly in the folder (a bare
    name: kept as a copy) is not; with no folder, or no file, nothing."""
    run: Any = _Run(tmp_path)
    assert boxes.written_beside(run, tmp_path.parent / "x" / "r.html") == [
        str(tmp_path.parent / "x" / "r.html")
    ]
    assert boxes.written_beside(run, tmp_path / "a" / "b.csv") == ["a/b.csv"]
    assert boxes.written_beside(run, tmp_path / "a" / "b.csv") == []
    assert boxes.written_beside(run, tmp_path / "outputs" / "a" / "b.csv") == []
    assert boxes.written_beside(run, tmp_path / "b.csv") == []
    assert boxes.written_beside(run, None) == []
    nowhere: Any = _Run(None)
    assert boxes.written_beside(nowhere, tmp_path / "a.csv") == []
    assert boxes.folder_said(nowhere) is None


def test_a_folders_listing_stops_at_its_most_and_passes_a_file_gone_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("a.csv", "b.csv", "outputs/c.csv", ".hid/d.csv", "e/f.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    assert sorted(boxes._listed(tmp_path)) == ["a.csv", "b.csv", "e/f.csv"]
    monkeypatch.setattr(boxes, "LISTED_MOST", 2)
    assert sorted(boxes._listed(tmp_path)) == ["a.csv", "b.csv"]
    monkeypatch.setattr(boxes.os, "walk", lambda _folder: iter([(str(tmp_path), [], ["gone"])]))
    assert boxes._listed(tmp_path) == {}


def test_an_outputs_folder_that_is_none_holds_nothing(tmp_path: Path) -> None:
    assert boxes._outputs_of(tmp_path / "outputs") == []
    (tmp_path / "outputs" / ".hid").mkdir(parents=True)
    (tmp_path / "outputs" / ".hid" / "x.csv").write_text("x")
    (tmp_path / "outputs" / "y.csv").write_text("y")
    assert [name for name, _ in boxes._outputs_of(tmp_path / "outputs")] == ["y.csv"]


async def test_the_sdk_sandboxs_outputs_are_listed_at_any_depth_and_a_failed_look_is_said() -> None:
    """The SDK sandbox's ``outputs/``: a file in a folder inside it by its path there; a hidden
    folder left out; a folder that cannot be listed said in a warning, the rest kept."""
    from types import SimpleNamespace

    from agents.sandbox.files import EntryKind

    from trellis.harness.adapters.openai_agents import _outputs_in

    def entry(path: str, kind: EntryKind = EntryKind.FILE) -> Any:
        return SimpleNamespace(path=path, kind=kind, size=1)

    folder = EntryKind.DIRECTORY
    tree = {
        "outputs": [entry("a.csv"), entry("reports", folder), entry(".hid", folder)],
        "outputs/reports": [entry("d.csv"), entry("broken", folder)],
    }

    class Session:
        async def ls(self, path: str) -> list[Any]:
            if path not in tree:
                raise RuntimeError("no such folder")
            return tree[path]

    run: Any = _Run()
    found = await _outputs_in(Session(), run, now=False)
    assert [f.name for f in found] == ["a.csv", "reports/d.csv"]
    assert run.warned == ["the sandbox's outputs/reports/broken/ was not read: no such folder"]


async def test_the_sdk_sandbox_is_read_in_its_runs_working_directory() -> None:
    from types import SimpleNamespace

    from trellis.harness.adapters.openai_agents import _Box

    ran: list[str] = []

    class Session:
        async def exec(self, command: str, *, timeout: float | None = None) -> Any:  # noqa: ASYNC109
            ran.append(command)
            return SimpleNamespace(stdout=b"here\n")

    found = await _Box(Session(), "work dir").exec("pwd")
    assert ran == ["cd 'work dir' && pwd"] and found.stdout == "here\n"


@pytest.mark.host_execution
async def test_an_sdk_sandbox_that_cannot_be_read_around_a_command_is_said(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A look at the SDK's sandbox before or after a command that fails is said in a warning;
    the command's result is as it was, and the run goes on."""
    from trellis.harness.adapters import openai_agents

    class Failing:
        async def seen(self, *_: Any) -> None:
            raise RuntimeError("gone")

        async def outputs_said(self, *_: Any) -> str | None:
            raise RuntimeError("gone")

    monkeypatch.setattr(openai_agents, "_look", Failing)
    plan: list[Call] = [("exec_command", {"cmd": "echo hi"})]
    target, tools = await ARMS["openai-sandbox"](harness, [], tmp_path, plan)
    agent = arm(harness.wrap(target, id="sdk-unread", framework_options=options_of(target)), tools)
    events = [e async for e in agent.stream("say hi", user="u")]
    succeeded(events)
    said = warnings(events)
    assert "the sandbox was not read before its command: gone" in said, said
    assert "the sandbox was not read after its command: gone" in said, said


async def test_kimis_own_write_beside_outputs_in_a_folder_of_yours_is_named_as_the_run_ends(
    tmp_path: Path,
) -> None:
    """Kimi Code given a ``cwd`` of yours (not its conversation's folder: nothing is listed
    there) writes ``reports/data.csv`` with its own ``Write``; the answer names it: the run's
    end names it as not given to the user."""
    from tests.support.kimi import PlannedEndpoint, kimi_target, needs_kimi

    if needs_kimi.args[0]:
        pytest.skip(needs_kimi.kwargs["reason"])
    config = Settings(host_execution="allow", files_url=f"memory://kimi-write-{id(tmp_path)}")
    async with PlannedEndpoint().serving() as endpoint, Harness(config=config) as h:
        endpoint.plan = [("Write", {"path": "reports/data.csv", "content": "a,b\n"})]
        endpoint.final = "Saved reports/data.csv."
        agent = h.wrap(kimi_target(endpoint, tmp_path), id="kimi-write-beside")
        events = [e async for e in agent.stream("make the report", user="u1")]
        succeeded(events)
        assert (tmp_path / "kimi-work" / "reports" / "data.csv").exists()
        assert files(events) == []
        left = [w for w in warnings(events) if w.startswith(LEFT)]
        assert left == [boxes.LEFT_OUT.format(files="reports/data.csv")], warnings(events)


async def test_the_runs_end_warning_reaches_the_chat_before_the_run_finishes(
    tmp_path: Path,
) -> None:
    """Over AG-UI (``serve_chat``) the warning is a ``CUSTOM`` event named ``warning``, its
    value the ``sandbox`` code and the message, before ``RUN_FINISHED``: what a chat shows as
    written but not delivered."""
    import httpx
    from fastapi import FastAPI

    from trellis.harness.agui.sse import decode

    plan: list[Call] = [("sandbox_exec", {"command": "touch report.html"})]
    async with Harness(config=Settings(files_url=tmp_path.as_uri())) as h:
        target, tools = await ARMS["react"](h, [sandbox(FakeSandboxes()).tools()], tmp_path, plan)
        app = FastAPI()
        arm(h.wrap(target, id="beside-chat"), tools).serve_chat(app, identity=lambda _: "u")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui"
        ) as client:
            response = await client.post(
                "/agui/run",
                json={"threadId": "t", "messages": [{"id": "m", "role": "user", "content": "go"}]},
            )
    events = [e for _, e in decode(response.text)]
    said = [e["value"] for e in events if e.get("name") == "warning"]
    assert {"code": "sandbox", "message": boxes.LEFT_OUT.format(files="report.html")} in said
    ended = [i for i, e in enumerate(events) if e["type"] == "RUN_FINISHED"]
    warned = [i for i, e in enumerate(events) if e.get("name") == "warning"]
    assert ended and warned and max(warned) < ended[0]


async def test_kimis_own_command_beside_outputs_in_a_folder_of_yours_is_named_as_the_run_ends(
    tmp_path: Path,
) -> None:
    """Kimi Code given a ``cwd`` of yours (the benchmark's, whose ``AGENTS.md`` is there)
    copies a file beside ``outputs/`` with its own ``Bash`` and names it in its answer: the
    folder as the turn began is what the run's end compares, so the file is named."""
    from tests.support.kimi import PlannedEndpoint, kimi_target, needs_kimi

    if needs_kimi.args[0]:
        pytest.skip(needs_kimi.kwargs["reason"])
    config = Settings(host_execution="allow", files_url=f"memory://kimi-cp-{id(tmp_path)}")
    async with PlannedEndpoint().serving() as endpoint, Harness(config=config) as h:
        target = kimi_target(endpoint, tmp_path)
        (tmp_path / "kimi-work" / "old.csv").write_text("kept from before\n")
        endpoint.plan = [("Bash", {"command": "printf 'a,b\\n' > inventory.csv"})]
        endpoint.final = "I saved the full inventory as inventory.csv; old.csv is as it was."
        agent = h.wrap(target, id="kimi-cp-beside")
        events = [e async for e in agent.stream("give me the inventory", user="u1")]
        succeeded(events)
        left = [w for w in warnings(events) if w.startswith(LEFT)]
        assert left == [boxes.LEFT_OUT.format(files="inventory.csv")], warnings(events)


@pytest.mark.host_execution
async def test_a_report_a_script_writes_on_the_desktop_is_told_and_named_as_the_run_ends(
    harness: Harness, tmp_path: Path, folders: LocalFolders
) -> None:
    """``ReAct`` on Deep Agents' files, the shell on this machine (the benchmark's W3): one
    command writes a script and runs it, the script writing the report on the "desktop" by a
    path the command's text names. The command is told the report is not the user's, and the
    answer that names it is warned of as the run ends."""
    desktop = tmp_path / "home" / "Desktop"
    desktop.mkdir(parents=True)
    report = desktop / "report.html"
    script = f"open('{report}', 'w').write('<p>sales</p>')"
    command = f"cat > /dev/null <<'EOF'\nnote\nEOF\npython3 -c \"{script}\""
    plan: list[Call] = [("execute", {"command": command})]
    seen: list[Any] = []
    target, tools = await ARMS["react-deep"](harness, [], tmp_path, plan, seen=seen)
    agent = arm(harness.wrap(target, id="desktop"), tools)
    events = [e async for e in agent.stream("put the report on my desktop", user="u")]
    succeeded(events)
    assert report.exists() and files(events) == []
    left = [w for w in warnings(events) if w.startswith(LEFT)]
    assert left == [boxes.LEFT_OUT.format(files=str(report))], warnings(events)


@pytest.mark.host_execution
async def test_claude_in_a_folder_of_yours_is_told_of_a_copy_it_left_beside_outputs(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code given a ``cwd`` of yours (the benchmark's W6) copies a file into it with its
    own ``Bash`` and says it saved it: told after the call, and named as the run ends."""
    from claude_agent_sdk import ClaudeAgentOptions

    work = tmp_path / "claude-cwd"
    work.mkdir()
    (work / "notes.md").write_text("there before\n")
    script = [
        {"builtin": "Bash", "args": {"command": "printf 'a,b\\n' > inventory.csv"}, "run": True},
        {"text": "I saved the full inventory as inventory.csv in the working folder."},
    ]
    target = dataclasses.replace(_claude(tmp_path, script, tmp_path / "cli.json"), cwd=str(work))
    assert isinstance(target, ClaudeAgentOptions)
    events = [e async for e in harness.wrap(target, id="claude-cwd").stream("go", user="u1")]
    succeeded(events)
    added = (tmp_path / "cli.json.added").read_text()
    assert "so not given to the user: inventory.csv." in added and "notes.md" not in added
    left = [w for w in warnings(events) if w.startswith(LEFT)]
    assert left == [boxes.LEFT_OUT.format(files="inventory.csv")], warnings(events)
