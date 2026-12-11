"""The store-life claims on every arm: the adapters' table (``tests.support.adapters.BUILDERS``:
the function target, ReAct, LangChain's ``create_agent`` alone and with the middleware, a graph
built by hand, Deep Agents, the OpenAI Agents SDK, Claude Code on the scripted CLI, Kimi Code)
and two more rows the benchmark runs: ReAct with Deep Agents' files (``react-deep``) and the
OpenAI Agents SDK's ``SandboxAgent``. The file store is local disk (``file://``) or a GCS
stand-in (fsspec's ``memory://``: the repository has no fake GCS server); the run store is
:class:`~tests.support.shared_runs.FileRuns`, which a new instance reads as a restart would.

Each run writes ``outputs/report.txt`` with ``sandbox_exec`` in the runs' folders on this
machine (``LocalFolders``) and reads a large result (a CLI keeps it as a file in its folder).
Proven per arm: the output reaches the store and then nothing of the run stays on this
machine (its folder, a CLI's ``.results/`` copy); a store that does not answer fails the run
typed and holds nothing; a cancelled run leaves no folder and keeps why; after a restart the
run's record and what it did are read from the run store alone."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.adapters import BUILDERS, Built
from tests.support.arm import arm
from tests.support.planned import Call, PlannedChat, PlannedModel
from tests.support.shared_runs import FileRuns
from trellis import Harness, ReAct, Settings, sandbox, tool
from trellis.contracts import RunStatus
from trellis.harness import trail
from trellis.harness.files import scope
from trellis.harness.identity import conversation_key
from trellis.harness.sandbox import default_files
from trellis.harness.sandbox.local import LABELS, LocalFolders
from trellis.harness.tools import base as tool_base


async def _react_deep(h: Harness, tools: list[Any], tmp: Path, plan: list[Call], **_: Any) -> Built:
    """ReAct with Deep Agents' files (the benchmark's ``react-deep``)."""
    return ReAct(system_prompt="You work.", model=PlannedChat(plan), backend=default_files()), tools


async def _sandbox_agent(
    h: Harness, tools: list[Any], tmp: Path, plan: list[Call], **_: Any
) -> Built:
    """The OpenAI Agents SDK's ``SandboxAgent``, its shell the SDK's own local sandbox."""
    from agents.sandbox import SandboxAgent
    from agents.sandbox.capabilities import Shell

    model = PlannedModel(plan)
    return SandboxAgent(
        name="box", instructions="You work.", model=model, capabilities=[Shell()]
    ), tools


ARMS: Final = {**BUILDERS, "react-deep": _react_deep, "openai-sandbox-agent": _sandbox_agent}
#: What the run writes for its user, and the large result it reads.
WRITE: Final = "mkdir -p outputs && printf 'n\\n1\\n' > outputs/report.txt"
ROWS: Final = "sku,stock\n" + "".join(f"S{i:04d},{i}\n" for i in range(6_000))


@tool(side_effects="read")
def stock() -> str:
    """The stock list."""
    return ROWS


def _options(name: str) -> dict[str, Any]:
    if name != "openai-sandbox-agent":
        return {}
    from agents import RunConfig
    from agents.sandbox import SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    return {"run_config": RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))}


async def _agent(h: Harness, name: str, tmp: Path, plan: list[Call], more: list[Any]) -> Any:
    folders = sandbox(LocalFolders(tmp / "runs"))
    target, tools = await ARMS[name](h, [stock, *more, folders.tools()], tmp, plan)
    return arm(h.wrap(target, id=f"life-{name}", framework_options=_options(name)), tools)


def _left_here(tmp: Path) -> list[str]:
    """What of the runs stays on this machine: a run's folder, a kept result's file."""
    runs = tmp / "runs"
    folders = [p.name for p in runs.iterdir() if p.name != LABELS] if runs.is_dir() else []
    labels = [p.name for p in (runs / LABELS).rglob("*.json")] if runs.is_dir() else []
    copies = [str(p) for p in tmp.rglob(".results/*") if p.is_file()]
    return sorted([*folders, *labels, *copies])


@pytest.mark.parametrize("store", ["file", "memory", "down"])
@pytest.mark.parametrize("name", sorted(ARMS))
async def test_an_arms_output_is_kept_then_nothing_of_its_run_stays_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, store: str
) -> None:
    """The output reaches the store (local disk, or the GCS stand-in), then nothing of the run
    stays on this machine — nothing is kept twice; a store that does not answer fails the run
    with ``OUTPUTS_NOT_KEPT`` after its bounded retries, and still nothing is held."""
    monkeypatch.setattr(tool_base, "backoff", lambda attempt, error: 0.0)
    url = f"file://{tmp_path / 'files'}" if store == "file" else f"memory://life-{id(tmp_path)}"
    async with Harness(config=Settings(files_url=url, host_execution="allow")) as h:
        if store == "down":

            async def refused(*args: Any, **more: Any) -> Any:
                raise OSError("the bucket did not answer")

            monkeypatch.setattr(h.files, "put", refused)
        plan = [("stock", {}), ("sandbox_exec", {"command": WRITE})]
        agent = await _agent(h, name, tmp_path, plan, [])
        done = await agent.run("save the report", user="ada", thread="t1")
        if store == "down":
            assert done.status is RunStatus.ERROR and done.error is not None, done
            assert done.error.code == "OUTPUTS_NOT_KEPT", done.error
        else:
            assert done.status is RunStatus.SUCCESS, done.error
            chat = conversation_key("default", "ada", "t1")
            folder = scope("default", "ada", chat, done.run_id)
            assert await h.files.read(folder, "report.txt") == b"n\n1\n"
    assert _left_here(tmp_path) == []


@pytest.mark.parametrize("name", sorted(ARMS))
async def test_an_arms_cancelled_run_leaves_nothing_here_and_keeps_why(
    tmp_path: Path, name: str
) -> None:
    """A run cancelled while it works (its caller went away) leaves no folder on this machine,
    and keeps, past a restart, that it was cancelled."""
    started = asyncio.Event()

    @tool(side_effects="read")
    async def hold() -> str:
        """Wait."""
        started.set()
        await asyncio.sleep(30)
        return "held"

    runs = FileRuns(tmp_path / "store")
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as h:
        plan = [("sandbox_exec", {"command": "echo hi > work.txt"}), ("hold", {})]
        agent = await _agent(h, name, tmp_path, plan, [hold])
        stream, run_id = agent.stream("work", user="ada", thread="t1"), ""
        async for event in stream:
            run_id = event.run_id
            break
        await asyncio.wait_for(started.wait(), 60)
        await stream.aclose()
        async with asyncio.timeout(30):
            while run_id in agent.running:  # noqa: ASYNC110 - the attempt's task is its own
                await asyncio.sleep(0.02)
    restarted = FileRuns(tmp_path / "store")
    record = await restarted.get(run_id, tenant="default")
    assert record is not None and record.status is RunStatus.CANCELLED
    kept = await trail.read(restarted.artifacts, record)
    assert kept is not None and kept["stopped"]["status"] == "CANCELLED", kept
    assert _left_here(tmp_path) == []


@pytest.mark.parametrize("name", sorted(ARMS))
async def test_an_arms_run_is_explained_from_the_run_store_alone_after_a_restart(
    tmp_path: Path, name: str
) -> None:
    """After a restart, the run store alone says what the run was asked, how it ended, and
    what it did: the tool it called, in order, and what it spent."""
    runs = FileRuns(tmp_path / "store")
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as h:
        agent = await _agent(h, name, tmp_path, [("stock", {})], [])
        done = await agent.run("how much stock?", user="ada", thread="t1")
        assert done.status is RunStatus.SUCCESS, done.error
    restarted = FileRuns(tmp_path / "store")
    record = await restarted.get(done.run_id, tenant="default")
    assert record is not None and record.status is RunStatus.SUCCESS
    assert "how much stock?" in str(record.input) and record.output is not None
    kept = await trail.read(restarted.artifacts, record)
    assert kept is not None, record
    assert [s["tool"] for s in kept["steps"]][:1] == ["stock"], kept["steps"]
    assert kept["stopped"]["status"] == "SUCCESS" and "tokens" in kept["spent"]
