"""``sandbox()`` as a Deep Agents backend — ``ReAct(backend=sandbox())``,
``create_deep_agent(**sandbox().deep_agent())`` — a command, a file written, a file read, in the
run's sandbox (made at its first call, deleted at its end), bounded by ``call_timeout`` and the
run's time left; Deep Agents' ``execute`` governed and recorded; the synchronous operations and
a call outside a run refused."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from deepagents.backends.protocol import ExecuteResponse
from langchain_core.messages import ToolMessage

from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.sandbox import FakeSandboxes, PausingSandboxes
from trellis import Harness, ReAct, Runtime, Settings, sandbox, tool
from trellis.contracts import ConfigurationError, RunEventType, RunStatus, ToolError
from trellis.harness.sandbox import DELIVERS, GIVEN, STARTS, SandboxSource, SandboxSpec
from trellis.harness.sandbox.backend import ASYNC_ONLY, SandboxBackend, _error_of
from trellis.harness.sandbox.local import LocalFolders


def backend_of(*args: Any, **kwargs: Any) -> SandboxBackend:
    """``sandbox(...)`` as ``create_deep_agent`` takes it."""
    [(name, backend)] = sandbox(*args, **kwargs).deep_agent().items()
    assert name == "backend" and isinstance(backend, SandboxBackend)
    return backend


async def test_a_command_and_files_work_in_the_runs_sandbox_deleted_at_its_end(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    backend = backend_of(provider, call_timeout=30)
    seen: dict[str, Any] = {}

    async def work(input: str, agent: Runtime) -> str:
        seen["id"] = backend.id
        ran = await backend.aexecute("echo hi")
        wrote = await backend.aupload_files([("notes.txt", b"kept"), ("ok.txt", b"x")])
        read = await backend.adownload_files(["notes.txt", "missing.txt"])
        seen["ran"], seen["wrote"], seen["read"] = ran, wrote, read
        assert backend.source in agent.added  # its end finds it
        return "done"

    result = await harness.wrap(work, id="boxed").run("go", user="u")
    assert result.answer == "done", result.error
    assert seen["id"].startswith("trellis-")
    assert seen["ran"].output == "hi" and seen["ran"].exit_code == 0
    assert [w.error for w in seen["wrote"]] == [None, None]
    found, missing = seen["read"]
    assert found.content == b"kept" and found.error is None
    assert missing.content is None and missing.error == "file_not_found"
    assert provider.made() and ("delete", provider.made()[0]) in provider.calls


async def test_a_write_that_fails_is_said_per_file(harness: Harness) -> None:
    backend = backend_of(FakeSandboxes())

    async def work(input: str, agent: Runtime) -> str:
        box = await backend.source.opened(agent)

        async def refuse(path: str, data: bytes) -> None:
            raise ToolError(f"permission denied: {path}", source="tools")

        box.write = refuse  # type: ignore[method-assign]
        agent.sandbox = box
        [said] = await backend.aupload_files([("/etc/x", b"x")])
        return str(said.error)

    assert (await harness.wrap(work, id="refused").run("go", user="u")).answer == (
        "permission_denied"
    )


@pytest.mark.parametrize(
    ("said", "named"),
    [
        ("there is no file a in the sandbox", "file_not_found"),
        ("could not find it", "file_not_found"),
        ("no such path", "file_not_found"),
        ("a is a directory", "is_directory"),
        ("access denied", "permission_denied"),
        ("bad name", "invalid_path"),
    ],
)
def test_a_sandbox_error_is_named_as_deep_agents_does(said: str, named: str) -> None:
    assert _error_of(ToolError(said, source="tools")) == named


async def test_the_command_is_bounded_by_the_least_of_its_limits(harness: Harness) -> None:
    provider = FakeSandboxes()
    backend = backend_of(provider, call_timeout=0.05)

    async def work(input: str, agent: Runtime) -> str:
        try:
            await backend.aexecute("sleep 5", timeout=600)
        except TimeoutError:
            return "killed"
        return "ran"

    assert (await harness.wrap(work, id="slow").run("go", user="u")).answer == "killed"
    assert provider.killed == ["sleep 5"]


async def test_outside_a_run_and_synchronously_it_refuses() -> None:
    backend = backend_of(FakeSandboxes())
    assert backend.id == "trellis-sandbox"
    with pytest.raises(ConfigurationError, match="inside a harness run"):
        await backend.aexecute("echo hi")
    for call in (
        lambda: backend.execute("echo hi"),
        lambda: backend.upload_files([]),
        lambda: backend.download_files([]),
    ):
        with pytest.raises(ConfigurationError, match=re.escape(ASYNC_ONLY)):
            call()
    with pytest.raises(ConfigurationError, match="call_timeout"):
        SandboxBackend(backend.source, call_timeout=0)
    assert isinstance(backend.source, SandboxSource)
    assert backend.call_timeout == backend.source.call_timeout == 120


async def test_a_deep_agent_of_your_own_works_in_the_runs_sandbox(harness: Harness) -> None:
    from deepagents import create_deep_agent

    provider = FakeSandboxes()
    model = ScriptedChatModel(turns=[("execute", {"command": "echo 42"}), "42"])
    graph = create_deep_agent(model=model, **sandbox(provider, call_timeout=9).deep_agent())
    result = await harness.wrap(graph, id="own").run("what is 6*7?", user="u")
    assert result.answer == "42", result.error
    assert provider.commands == ["echo 42"]
    assert ("delete", provider.made()[0]) in provider.calls  # the run's end deleted it


async def test_react_runs_its_commands_in_the_sandbox_governed_and_recorded(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    model = ScriptedChatModel(turns=[("execute", {"command": "echo 42"}), "42"])
    agent = harness.wrap(ReAct("s", model, backend=sandbox(provider)), id="coder")
    events = [e async for e in agent.stream("what is 6*7?", user="u")]
    finished = [e for e in events if e.type is RunEventType.RUN_FINISHED][-1]
    assert finished.data.get("result") == "42"
    called = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert [c["tool"] for c in called] == ["execute"]  # through the bridge: governed, recorded
    assert "42" in str(called[0]["output"])
    assert "execute" in set(model.requests[0]["tools"])  # the agent's from the start
    # which files are the user's: said once, after the instructions (``sandbox.worked_in``)
    assert GIVEN not in model.described[0]["execute"]
    assert str(model.seen[0][0].content).count(GIVEN) == 1
    assert model.described[0]["execute"].endswith(
        "Its environment: Python 3.12.7; installed: numpy 2.1.0, openpyxl 3.1.5. It has no "
        "network: nothing else can be installed."
    )
    assert provider.commands == ["echo 42"]
    assert ("delete", provider.made()[0]) in provider.calls  # the run's end deleted it
    result = await agent.run("again", user="u")
    assert result.status is RunStatus.ERROR  # the script ran out: a fresh run, a fresh box


async def test_reacts_sandbox_is_paused_with_its_run_and_attached_by_the_resume(
    harness: Harness,
) -> None:
    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text.

        Args:
            text: What.
        """
        return f"published {text}"

    provider = PausingSandboxes()
    model = ScriptedChatModel(
        turns=[
            ("execute", {"command": "echo drafted"}),
            ("publish", {"text": "the draft"}),
            ("execute", {"command": "echo again"}),
            "published",
        ]
    )
    graph = ReAct("s", model, backend=sandbox(provider))
    agent = arm(harness.wrap(graph, id="publisher"), [publish])
    paused = await agent.run("draft and publish", user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    made = provider.made()[0]
    assert ("snapshot", made) in provider.calls and ("pause", made) in provider.calls
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert done.answer == "published", done.error
    assert ("attach", made) in provider.calls  # the same sandbox, not a new one
    assert provider.commands == ["echo drafted", "echo again"]
    assert provider.made() == [made] and ("delete", made) in provider.calls


async def test_a_result_the_run_keeps_is_a_file_in_its_sandbox_for_code(harness: Harness) -> None:
    """``ReAct(backend=sandbox())``: a result the harness keeps (one cut to fit the window)
    is written into the sandbox at the path the model was given, once per attempt, before a
    command runs there — code reads every row of it."""
    from trellis.harness.tools import results

    provider = FakeSandboxes()
    backend = backend_of(provider)
    seen: list[str] = []

    async def work(input: str, agent: Runtime) -> str:
        path = results.keep("sku,stock\nSKU-1,4")
        assert path is not None
        seen.append((await backend.aexecute(f"cat {path}")).output)
        seen.append((await backend.aexecute(f"cat {path}")).output)  # written once: still there
        return "done"

    assert (await harness.wrap(work, id="kept-in-box").run("go", user="u")).answer == "done"
    assert seen == ["sku,stock\nSKU-1,4"] * 2


async def test_execute_keeps_its_own_description_when_the_card_cannot_be_read(
    harness: Harness,
) -> None:
    provider = FakeSandboxes()
    made = provider.create

    async def no_probe(ref: Any, spec: Any) -> Any:
        if "trellis.probe" in ref.labels:
            raise ToolError("the image is gone", source="tools")
        return await made(ref, spec)

    provider.create = no_probe  # type: ignore[method-assign]
    model = ScriptedChatModel(turns=[("execute", {"command": "echo 42"}), "42"])
    agent = harness.wrap(ReAct("s", model, backend=sandbox(provider)), id="coder")
    assert (await agent.run("6*7?", user="u")).answer == "42"
    assert "Its environment" not in model.described[0]["execute"]
    assert model.described[0]["execute"].endswith(f"{DELIVERS} {STARTS}")  # no card after


async def test_executes_output_ends_with_what_the_sandbox_knows_about_why(
    harness: Harness,
) -> None:
    backend = backend_of(FakeSandboxes(), spec=SandboxSpec(memory=64))
    seen: dict[str, Any] = {}

    async def work(input: str, agent: Runtime) -> str:
        seen["oom"] = await backend.aexecute("exits 137 ")
        seen["ok"] = await backend.aexecute("echo hi")
        return "done"

    assert (await harness.wrap(work, id="hinted").run("go", user="u")).answer == "done"
    assert seen["oom"].exit_code == 137
    assert seen["oom"].output.startswith(
        "Killed (exit 137): the command went past the sandbox's memory limit (64 MiB)"
    )
    assert seen["ok"].output == "hi"


async def test_a_command_naming_outputs_is_told_what_the_user_gets(harness: Harness) -> None:
    """Only a file written directly in ``outputs/`` of the working directory (``/outputs`` from
    the root) is the user's. A command that names an ``outputs`` folder is told at once, with
    its result, what that folder holds and where it is: a model that copied its file to another
    ``outputs`` (a chat app's ``/mnt/outputs/``) keeps nothing, and is told so before it answers
    that the file was saved (the priced pilot's bf2-mixed-04). A command that names none, and
    leaves no file beside the folder, is told nothing."""
    provider = FakeSandboxes()
    model = ScriptedChatModel(
        turns=[
            ("execute", {"command": "cp /large_tool_results/abc /mnt/outputs/report.csv"}),
            ("execute", {"command": "echo 42"}),
            "saved",
        ]
    )
    agent = harness.wrap(ReAct("s", model, backend=sandbox(provider)), id="saver")
    assert (await agent.run("save the report", user="u")).answer == "saved"
    missed, plain = [str(m.content) for m in model.seen[-1] if m.type == "tool"]
    assert (
        "No file is in /workspace/outputs/ yet: only a file written directly there is given "
        "to the user." in missed
    ), missed
    assert "outputs" not in plain  # told only for the one naming it

    async def work(input: str, runtime: Runtime) -> Any:
        await runtime.tools.use(sandbox(provider).tools())
        first = await runtime.tools.call("sandbox_exec", command="cp a /mnt/outputs/a.csv")
        await runtime.tools.call("sandbox_write", path="outputs/report.csv", content="n\n1\n")
        return [first, await runtime.tools.call("sandbox_exec", command="cat outputs/report.csv")]

    done = await harness.wrap(work, id="saver-tools").run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    first, then = done.answer
    assert first["outputs"].startswith("No file is in /workspace/outputs/ yet"), first
    assert then["outputs"] == "In /workspace/outputs/ for the user: report.csv (4 bytes).", then


@pytest.mark.usefixtures(
    "writes_unasked"
)  # not about the write's approval (it asks: test_approval_rule)
async def test_a_file_written_outside_the_kept_folder_is_known_at_once_not_to_be_the_users(
    harness: Harness,
) -> None:
    """A file for the user written with ``write_file`` to an ``outputs`` that is not the kept
    folder (a chat app's ``/mnt/outputs``), or left by a command beside the kept folder (a
    chart saved in the working directory), is said with that call's result, with the kept
    folder's whole path — once per file; a file the sandbox started with, or one the model
    was told of when it wrote it by its path, is not one a command left."""
    provider = FakeSandboxes()
    model = ScriptedChatModel(
        turns=[
            ("write_file", {"file_path": "/mnt/outputs/chart.svg", "content": "<svg/>"}),
            ("write_file", {"file_path": "/workspace/plot.py", "content": "pass"}),
            ("execute", {"command": "touch chart.png"}),
            ("execute", {"command": "echo 42"}),
            ("write_file", {"file_path": "/workspace/outputs/chart.svg", "content": "<svg/>"}),
            "saved",
        ]
    )
    made = sandbox(provider, spec=SandboxSpec(files={"given.csv": "n\n1\n"}))
    agent = harness.wrap(ReAct("s", model, backend=made), id="charter")
    assert (await agent.run("chart it", user="u")).answer == "saved"
    root, own, beside, plain, kept = [str(m.content) for m in model.seen[-1] if m.type == "tool"]
    assert own.endswith(  # whichever path: outside the kept folder is not the user's
        "Not in /workspace/outputs/, so not given to the user: /workspace/plot.py."
    ), own
    assert root.endswith(
        "Not in /workspace/outputs/, so not given to the user: /mnt/outputs/chart.svg."
    ), root
    assert "Not in /workspace/outputs/, so not given to the user: chart.png." in beside, beside
    assert "outputs" not in plain, plain  # said once, and never of the file it started with
    assert kept.endswith("In /workspace/outputs/ for the user: chart.svg (6 bytes)."), kept

    async def work(input: str, runtime: Runtime) -> Any:
        await runtime.tools.use(sandbox(provider).tools())
        wrote = await runtime.tools.call("sandbox_write", path="/mnt/outputs/a.svg", content="x")
        ran = await runtime.tools.call("sandbox_exec", command="touch b.png")
        return [wrote, ran, await runtime.tools.call("sandbox_exec", command="echo 1")]

    done = await harness.wrap(work, id="charter-tools").run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    wrote, ran, then = done.answer
    assert wrote.endswith(
        "Not in /workspace/outputs/, so not given to the user: /mnt/outputs/a.svg."
    ), wrote
    assert ran["outputs"] == "Not in /workspace/outputs/, so not given to the user: b.png.", ran
    assert "outputs" not in then, then


#: Every tool that can write a file in the run's sandbox, and the call that writes ``path``.
WRITERS = {
    "write_file": lambda path: ("write_file", {"file_path": path, "content": "x"}),
    "execute": lambda path: ("execute", {"command": f"touch {path}"}),
    "sandbox_write": lambda path: ("sandbox_write", {"path": path, "content": "x"}),
    "sandbox_exec": lambda path: ("sandbox_exec", {"command": f"touch {path}"}),
}
#: Where a file is written, and whether the user is given it: only directly in the kept folder.
PLACES = {
    "/workspace/outputs/chart.svg": True,
    "/outputs/chart.svg": True,  # the same, named from the root (as Deep Agents names a file)
    "/mnt/outputs/chart.svg": False,  # another outputs: a chat app's
    "/workspace/chart.svg": False,  # beside the kept folder
}


@pytest.mark.usefixtures(
    "writes_unasked"
)  # not about the write's approval (it asks: test_approval_rule)
@pytest.mark.parametrize("path", list(PLACES))
@pytest.mark.parametrize("writer", list(WRITERS))
async def test_whichever_tool_wrote_a_file_the_model_knows_whether_the_user_has_it(
    harness: Harness, writer: str, path: str
) -> None:
    """Every tool that writes a file in the sandbox (Deep Agents' ``write_file`` and
    ``execute`` on ``ReAct(backend=sandbox())``; ``sandbox_write`` and ``sandbox_exec`` of
    ``sandbox().tools()``), to a path inside the kept folder (by either name) and to two
    outside it: its result
    says at once whether the user is given the file, with the kept folder's whole path."""
    provider, call = FakeSandboxes(), WRITERS[writer](path)
    if writer in ("write_file", "execute"):
        model = ScriptedChatModel(turns=[call, "done"])
        agent = harness.wrap(ReAct("s", model, backend=sandbox(provider)), id="writer")
        assert (await agent.run("write it", user="u")).answer == "done"
        said = str(model.seen[-1][-1].content)
    else:

        async def work(input: str, runtime: Runtime) -> Any:
            await runtime.tools.use(sandbox(provider).tools())
            return await runtime.tools.call(call[0], **call[1])

        done = await harness.wrap(work, id="writer-tools").run("go", user="u")
        assert done.status is RunStatus.SUCCESS, done.error
        said = str(done.answer)
    given = "In /workspace/outputs/ for the user: chart.svg" in said
    not_given = (
        "Not in /workspace/outputs/, so not given to the user" in said
        or "No file is in /workspace/outputs/ yet" in said
    )
    assert (given, not_given) == (PLACES[path], not PLACES[path]), said


@pytest.mark.usefixtures(
    "writes_unasked"
)  # not about the write's approval (it asks: test_approval_rule)
@pytest.mark.parametrize("store", ["file", "memory"])
async def test_a_file_written_at_the_root_outputs_is_kept_for_the_user_in_any_store(
    tmp_path: Path, store: str
) -> None:
    """A model on Deep Agents names every file from the root, and a kept result is at
    ``/large_tool_results``: it writes the user's file at ``/outputs`` — with ``write_file``,
    with a command (the live chart case: three adapters' charts left there, never given). That
    is the working directory's ``outputs/``, so each is kept for the user when the run
    succeeds, and told so; in whichever store the files are kept (this disk's, or a cloud
    store: ``memory://`` stands in for one)."""
    url = (tmp_path / "files").as_uri() if store == "file" else f"memory://root-out-{id(tmp_path)}"
    harness = Harness(config=Settings(files_url=url))
    model = ScriptedChatModel(
        turns=[
            ("write_file", {"file_path": "/outputs/chart.svg", "content": "<svg/>"}),
            ("execute", {"command": "touch /outputs/chart.png"}),
            "saved",
        ]
    )
    agent = harness.wrap(ReAct("s", model, backend=sandbox(FakeSandboxes())), id="root-out")
    events = [e async for e in agent.stream("chart it", user="u")]
    wrote, ran = [str(m.content) for m in model.seen[-1] if m.type == "tool"]
    assert wrote.endswith("In /workspace/outputs/ for the user: chart.svg (6 bytes)."), wrote
    assert "In /workspace/outputs/ for the user: chart.svg (6 bytes), chart.png (0 bytes)." in ran
    announced = [e.data["file"] for e in events if e.data.get("name") == "file"]
    assert sorted(announced) == ["chart.png", "chart.svg"], events
    files = harness.files
    stored = {p.rsplit("/", 1)[-1]: files.fs.size(p) for p in files.fs.find(files.root)}
    assert (stored["chart.svg"], stored["chart.png"]) == (6, 0), stored
    await harness.aclose()


@pytest.mark.usefixtures(
    "writes_unasked"
)  # not about the write's approval (it asks: test_approval_rule)
async def test_a_write_that_failed_is_told_its_error_and_nothing_of_the_users_files(
    harness: Harness,
) -> None:
    """A ``write_file`` that wrote nothing (a path the backend refuses) left no file to speak
    of: the model is told the error, as it is, and nothing about the kept folder."""
    model = ScriptedChatModel(
        turns=[("write_file", {"file_path": "/workspace/../outputs/x.svg", "content": "x"}), "no"]
    )
    agent = harness.wrap(ReAct("s", model, backend=sandbox(FakeSandboxes())), id="refused-write")
    assert (await agent.run("write it", user="u")).answer == "no"
    told = model.seen[-1][-1]
    assert isinstance(told, ToolMessage) and told.status == "error", told
    assert "given to the user" not in told.text


def cleared(path: str) -> bool:
    """Whether the machine holds a file at ``path`` — removed if so."""
    left = Path(path).exists()
    if left:
        Path(path).unlink()
    return left


@pytest.mark.usefixtures(
    "writes_unasked"
)  # not about the write's approval (it asks: test_approval_rule)
async def test_every_file_tool_finds_a_file_at_the_root_outputs_in_a_local_folder(
    tmp_path: Path,
) -> None:
    """On this machine with no isolation (``sandbox.local``) ``/outputs`` is not a path of its
    own: Deep Agents' file tools that run as commands (``ls``, ``read_file``, ``glob``,
    ``grep``, ``edit_file``) carry their path inside the command, encoded, so each is given the
    run's folder's ``outputs/`` as ``write_file`` and ``execute`` are — the same file, and never
    the machine's own ``/outputs`` (another run's)."""
    name = f"trellis-{id(tmp_path)}.txt"
    at = f"/outputs/{name}"
    model = ScriptedChatModel(
        turns=[
            ("write_file", {"file_path": at, "content": "alpha\n"}),
            ("read_file", {"file_path": at}),
            ("edit_file", {"file_path": at, "old_string": "alpha", "new_string": "beta"}),
            ("ls", {"path": "/outputs"}),
            ("glob", {"pattern": "*.txt", "path": "/outputs"}),
            ("grep", {"pattern": "beta", "path": "/outputs", "output_mode": "content"}),
            ("execute", {"command": f"cat {at}"}),
            ("read_file", {"file_path": "/outputs/missing.txt"}),
            "done",
        ]
    )
    harness = Harness()
    boxes = LocalFolders(tmp_path / "runs")
    agent = harness.wrap(ReAct("s", model, backend=sandbox(boxes)), id="local-out")
    try:
        result = await agent.run("go", user="u")
    finally:
        left = cleared(at)
        await harness.aclose()
    assert result.answer == "done", result.error
    told = [str(m.content) for m in model.seen[-1] if m.type == "tool"]
    _, read, edited, listed, globbed, grepped, ran, missing = told
    found = [re.sub(r"In \S+/ for the user: .*", "", t) for t in told]  # the kept folder's, told
    assert not [t for t in found if str(tmp_path) in t], told  # named as the model named them
    assert "alpha" in read, read
    assert "Successfully replaced 1" in edited, edited
    assert at in listed and at in globbed, (listed, globbed)
    assert at in grepped and "beta" in grepped, grepped
    assert ran.startswith("beta"), ran
    assert missing == "Error: File '/outputs/missing.txt': file_not_found", missing
    assert not left  # the machine's own /outputs never written


@pytest.mark.usefixtures(
    "writes_unasked"
)  # not about the write's approval (it asks: test_approval_rule)
async def test_delete_removes_a_file_of_the_runs_sandbox_and_says_when_none_is_there(
    tmp_path: Path,
) -> None:
    """Deep Agents' ``delete`` runs its synchronous operation in a thread, which this backend
    refuses: the model was told every delete failed. It is Deep Agents' own two commands,
    awaited, on the same file the other tools see, named as the model named it."""
    at = f"/outputs/trellis-{id(tmp_path)}.txt"
    model = ScriptedChatModel(
        turns=[
            ("write_file", {"file_path": at, "content": "x"}),
            ("delete", {"file_path": at}),
            ("delete", {"file_path": at}),
            ("edit_file", {"file_path": at, "old_string": "x", "new_string": "y"}),
            ("ls", {"path": "/outputs"}),
            "done",
        ]
    )
    harness = Harness()
    agent = harness.wrap(
        ReAct("s", model, backend=sandbox(LocalFolders(tmp_path / "runs"))), id="local-delete"
    )
    result = await agent.run("go", user="u")
    await harness.aclose()
    assert result.answer == "done", result.error
    _, deleted, again, edited, listed = [str(m.content) for m in model.seen[-1] if m.type == "tool"]
    assert deleted == f"Deleted {at}", deleted
    assert again == f"Error: '{at}' not found", again
    assert at in edited and str(tmp_path) not in edited, edited
    assert listed == "No files found", listed  # Deep Agents' words for an empty folder


async def test_a_delete_the_sandbox_refuses_says_why_as_the_model_named_the_file() -> None:
    class Refusing(SandboxBackend):
        async def _placed(self, path: str) -> str:
            return f"/run{path}"

        async def aexecute(
            self,
            command: str,
            *,
            timeout: int | None = None,  # noqa: ASYNC109 - the backend's own signature
        ) -> ExecuteResponse:
            if command.startswith("test "):
                return ExecuteResponse(output="", exit_code=0)
            return ExecuteResponse(output=f"rm: cannot remove '{command[7:]}': busy", exit_code=1)

    said = await Refusing(object()).adelete("/outputs/a")
    assert said.error == "Error deleting file '/outputs/a': rm: cannot remove '/outputs/a': busy"
    assert said.path is None


async def test_a_search_with_no_path_is_deep_agents_own(harness: Harness) -> None:
    backend = backend_of(FakeSandboxes())

    async def work(input: str, agent: Runtime) -> str:
        globbed, grepped = await backend.aglob("*.txt"), await backend.agrep("x")
        return f"{globbed.error} {globbed.matches} {grepped.error} {grepped.matches}"

    result = await harness.wrap(work, id="searched").run("go", user="u")
    assert result.answer == "None [] None []", result.error
