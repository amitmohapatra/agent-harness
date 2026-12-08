"""Data work in a real Docker sandbox, of a data image (``tests/live/sandbox-data``: Python 3.12
with pandas, openpyxl, matplotlib and statsmodels; ``SANDBOX_DATA_IMAGE`` names it, else
``trellis-sandbox-data``): a 50k-row result the run keeps is a file in its sandbox, which code
reads whole — through ``ReAct(backend=sandbox())`` and through ``sandbox().tools()`` on other
adapters — and writes an Excel workbook and a PNG chart from; a module the image lacks is said,
and cannot be installed without a network; two users' runs at once work in sandboxes of their
own. With memory off (the runs the harness's own): a run paused for a person leaves its
container paused and named in its journal, and another worker goes on in it; a run a schedule
fires works in a container of its own, and its file is its user's. Skipped without the daemon
or the image."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.journals import journal_of
from trellis import Harness, ReAct, Runtime, Settings, sandbox, tool
from trellis.contracts import RunEvent, RunEventType, RunStatus
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox import DockerSandbox
from trellis.harness.sandbox.base import RUN, TENANT
from trellis.harness.sandbox.docker import API_VERSION, SNAPSHOT, docker_host

IMAGE: Final = os.environ.get("SANDBOX_DATA_IMAGE") or "trellis-sandbox-data"
PROVIDER: Final = DockerSandbox(IMAGE)
ROWS: Final = 50_000
REGIONS: Final = ("north", "south", "east", "west")


def _daemon() -> httpx.Client:
    """A client of the daemon ``DOCKER_HOST`` names, at the API version the provider speaks."""
    host = docker_host()
    socket = host.removeprefix("unix://") if host.startswith("unix://") else None
    base = "http://docker" if socket else f"http://{host.split('://', 1)[-1]}"
    transport = httpx.HTTPTransport(uds=socket)
    return httpx.Client(transport=transport, base_url=f"{base}/{API_VERSION}", timeout=10)


def _image_here() -> bool:
    """Whether the daemon ``DOCKER_HOST`` names answers and has the data image."""
    try:
        with _daemon() as client:
            return client.get(f"/images/{IMAGE}/json", timeout=3).is_success
    except httpx.HTTPError:
        return False


def _asked(path: str, **params: str) -> Any:
    """What the daemon answers ``GET path`` (its JSON)."""
    with _daemon() as client:
        got = client.get(path, params=params)
        got.raise_for_status()
        return got.json()


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not _image_here(), reason=f"needs a Docker daemon with {IMAGE}"),
]


def sales() -> str:
    out = io.StringIO()
    rows = csv.writer(out)
    rows.writerow(["order_id", "region", "units", "price"])
    rows.writerows([n, REGIONS[n % 4], n % 7 + 1, 1 + (n % 13) * 0.5] for n in range(ROWS))
    return out.getvalue()


def revenue() -> dict[str, float]:
    """The truth, computed here: each region's units times price, over every row."""
    totals = dict.fromkeys(REGIONS, 0.0)
    for n in range(ROWS):
        totals[REGIONS[n % 4]] += (n % 7 + 1) * (1 + (n % 13) * 0.5)
    return {region: round(total, 2) for region, total in totals.items()}


@tool(side_effects="read")
def sales_rows() -> str:
    """Every order of the quarter, as CSV (order_id, region, units, price)."""
    return sales()


#: Reads the result the run keeps (the one file the run's sandbox has of it), writes a workbook
#: and a chart, and reads them back: openpyxl opens the workbook, the chart has PNG's signature.
ANALYSE: Final = r"""
import glob, json, os
import matplotlib.pyplot as plt, openpyxl, pandas as pd
[path] = glob.glob("/large_tool_results/*")
df = pd.read_csv(path)
by = (df.units * df.price).groupby(df.region).sum().round(2)
os.makedirs("out", exist_ok=True)
by.rename("revenue").to_frame().to_excel("out/report.xlsx")
by.plot.bar().figure.savefig("out/chart.png")
print(json.dumps({
    "rows": len(df),
    "revenue": by.to_dict(),
    "sheets": openpyxl.load_workbook("out/report.xlsx").sheetnames,
    "png": open("out/chart.png", "rb").read(8) == b"\x89PNG\r\n\x1a\n",
}))
"""


def results(events: list[RunEvent]) -> list[tuple[str, Any]]:
    return [
        (e.data["tool"], e.data["output"])
        for e in events
        if e.type is RunEventType.TOOL_CALL_RESULT
    ]


#: The tenant the test's runs are of (``default`` with no memory service; else the one the
#: service says ``TRELLIS_API_KEY`` is), and the sandboxes of it there before the test began —
#: another session's, left by a run that crashed (the daemon is shared): not the test's runs',
#: so not what it checks.
TESTED: dict[str, str] = {}
EARLIER: set[str] = set()


@pytest.fixture(autouse=True)
async def earlier(harness: Harness) -> None:
    TESTED["tenant"] = await harness._tenant()
    EARLIER.clear()
    EARLIER.update(ref.id for ref in await PROVIDER.labelled({TENANT: TESTED["tenant"]}))


async def left() -> list[str]:
    """The sandboxes of the tested tenant still there, but those there before the test began."""
    found = await PROVIDER.labelled({TENANT: TESTED["tenant"]})
    return [r.id for r in found if r.id not in EARLIER]


async def test_react_runs_code_over_a_kept_50k_row_result_and_writes_a_workbook_and_a_chart(
    harness: Harness,
) -> None:
    model = ScriptedChatModel(
        turns=[
            ("sales_rows", {}),
            ("execute", {"command": f"python - <<'EOF'\n{ANALYSE}\nEOF"}),
            "done",
        ]
    )
    graph = ReAct("You analyse sales.", model, tools=[sales_rows], backend=sandbox(PROVIDER))
    agent = harness.wrap(graph, id="analyst")
    events = [e async for e in agent.stream("revenue by region, in Excel and a chart", user="u")]
    finished = events[-1]
    assert finished.outcome is not None and finished.outcome.value == "success", finished
    read = str(model.seen[1][-1].content)  # what the model read of the 50k rows
    assert "/large_tool_results/" in read and len(read) < 20_000
    [_, (_, ran)] = results(events)
    report = json.loads(str(ran)[str(ran).index("{") : str(ran).rindex("}") + 1])
    assert report == {"rows": ROWS, "revenue": revenue(), "sheets": ["Sheet1"], "png": True}
    assert await left() == []  # deleted with the run, its files with it


@pytest.mark.parametrize("framework", ["middleware", "openai_agents"])
async def test_an_adapter_with_the_sandbox_tools_runs_code_over_the_kept_result(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    plan = [
        ("sales_rows", {}),
        ("sandbox_write", {"path": "analyse.py", "content": ANALYSE}),
        ("sandbox_exec", {"command": "python analyse.py"}),
    ]
    box = sandbox(PROVIDER)
    target, tools = await BUILDERS[framework](harness, [sales_rows, box.tools()], tmp_path, plan)
    agent = arm(harness.wrap(target, id=f"analyst-{framework}"), tools)
    events = [e async for e in agent.stream("revenue by region", user="u")]
    [*_, (tool_name, ran)] = results(events)
    ran = ran if isinstance(ran, dict) else json.loads(ran)
    assert tool_name == "sandbox_exec" and ran["exit_code"] == 0, ran
    report = json.loads(ran["stdout"])
    assert report == {"rows": ROWS, "revenue": revenue(), "sheets": ["Sheet1"], "png": True}
    assert await left() == []


async def test_a_module_the_image_lacks_is_said_and_not_installed_without_a_network(
    harness: Harness,
) -> None:
    async def work(input: str, agent: Runtime) -> Any:
        missing = await agent.tools.call("sandbox_exec", command="python -c 'import duckdb'")
        pip = await agent.tools.call(
            "sandbox_exec", command="timeout 60 pip install --no-cache-dir duckdb 2>&1"
        )
        return [missing, pip["stdout"]]

    agent = arm(harness.wrap(work, id="modules"), [sandbox(PROVIDER).tools()])
    result = await agent.run("go", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    missing, pip = result.answer
    assert missing["exit_code"] == 1
    assert "No module named 'duckdb'" in missing["stderr"]
    assert "No matching distribution found for duckdb" in pip  # no network: no index


async def test_two_users_runs_at_once_work_in_sandboxes_of_their_own(harness: Harness) -> None:
    both = asyncio.Barrier(2)

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_write", path="secret.txt", content=f"secret of {input}")
        await asyncio.wait_for(both.wait(), 60)  # both sandboxes there at once
        seen = await agent.tools.call("sandbox_exec", command="cat /workspace/*.txt")
        return [seen["stdout"], await left()]

    agent = arm(harness.wrap(work, id="pair"), [sandbox(PROVIDER).tools()])
    ada, bob = await asyncio.gather(agent.run("ada", user="ada"), agent.run("bob", user="bob"))
    assert ada.answer[0] == "secret of ada" and bob.answer[0] == "secret of bob"
    assert sorted(ada.answer[1]) == sorted(bob.answer[1])  # two sandboxes, one per run
    assert sorted(ada.answer[1]) == sorted(f"trellis-{r.run_id}" for r in (ada, bob))
    assert await left() == []


# --------------------------------------------------------------------------- memory off
def _user(request: Request) -> str:
    return request.headers.get("x-user", "")


async def _served(agent: Any, run_id: str, files: dict[str, bytes]) -> None:
    """Each of ``files`` the run kept, asked for as the chat UI asks: its user (``ada``) is
    given it, another user (``bob``) is not (``404``)."""
    app = FastAPI()
    agent.serve_chat(app, path="/agui", identity=_user)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ui") as client:
        for name, data in files.items():
            url = f"/agui/runs/{run_id}/files/{name}"
            mine = await client.get(url, headers={"x-user": "ada"})
            assert mine.status_code == 200 and mine.content == data, (name, mine.status_code)
            theirs = await client.get(url, headers={"x-user": "bob"})
            assert theirs.status_code == 404, (name, theirs.text)


async def test_memory_off_a_paused_runs_container_waits_and_another_worker_goes_on_in_it(
    tmp_path: Path,
) -> None:
    """Memory off, so the runs are the harness's own (``LocalRuns``: its journal's segments in a
    folder of this machine). A run writes in its container and pauses for a person: its journal
    names the container and the snapshot taken of it, and the container waits paused. A second
    harness on the same store (another worker of this process) resumes the run: the same
    container, with what the first attempt wrote, goes on; the files both attempts left in
    ``outputs/`` are the user's, served to them alone; neither the container nor its snapshot
    is left."""
    config = Settings(files_url=(tmp_path / "files").as_uri())
    runs = LocalRuns(payload_root=tmp_path / "runs")
    first = "mkdir -p outputs && echo one > outputs/before.txt && echo kept > state.txt"
    then = "cat state.txt && echo two > outputs/after.txt"

    async def work(input: str, agent: Runtime) -> Any:
        await agent.tools.call("sandbox_exec", command=first)
        await agent.ask("Go on?")
        return await agent.tools.call("sandbox_exec", command=then)

    try:
        async with Harness(config=config, memory=False, runs=runs) as h:
            agent = arm(h.wrap(work, id="pauser"), [sandbox(PROVIDER).tools()])
            waiting = await agent.run("Work, then ask me.", user="ada", thread="t")
        assert waiting.status is RunStatus.PAUSED and waiting.interrupt is not None, waiting
        name = f"trellis-{waiting.run_id}"
        ref = (await journal_of(runs, await runs.get(waiting.run_id, tenant=LOCAL_TENANT))).sandbox
        assert ref is not None and (ref["provider"], ref["id"]) == ("docker", name), ref
        assert ref["snapshot"] and ref["labels"][TENANT] == LOCAL_TENANT, ref
        assert any(p.is_file() for p in (tmp_path / "runs").rglob("*"))  # the journal, kept here
        assert _asked(f"/containers/{name}/json")["State"]["Paused"] is True
        snapshots = {"filters": json.dumps({"label": [f"{SNAPSHOT}={name}"]})}
        assert len(_asked("/images/json", **snapshots)) == 1
        async with Harness(config=config, memory=False, runs=runs) as h:  # another worker
            agent = arm(h.wrap(work, id="pauser"), [sandbox(PROVIDER).tools()])
            interrupt = waiting.interrupt.interrupt_id
            done = await agent.resume(interrupt, "answer", answer="yes", reviewer="ada")
            assert done.status is RunStatus.SUCCESS, done.error
            assert done.answer["stdout"] == "kept\n", done.answer
            await _served(agent, done.run_id, {"before.txt": b"one\n", "after.txt": b"two\n"})
    finally:
        await runs.aclose()
    assert await PROVIDER.labelled({RUN: waiting.run_id}) == []
    assert _asked("/images/json", **snapshots) == []


async def test_memory_off_a_fired_run_works_in_a_container_of_its_own_and_its_file_is_its_users(
    tmp_path: Path,
) -> None:
    """Memory off: a schedule the user set in chat fires (into the harness's own run store, which
    a worker of this process claims); the fired run works in a container of its own, and the
    file it leaves in ``outputs/`` is kept for the user the schedule acts for, served to them
    alone; no container is left."""
    config = Settings(files_url=(tmp_path / "files").as_uri())
    chats: list[str] = []
    working: list[list[str]] = []
    export = "mkdir -p outputs && printf 'sku,qty\\nA-1,3\\n' > outputs/stock.csv"

    async def desk(input: str, agent: Runtime) -> Any:
        chats.append(input)
        if len(chats) == 1:
            await agent.tools.call("schedule_task", task="export the stock", when="0 9 * * *")
            return "I will export it every day at 9:00."
        ran = await agent.tools.call("sandbox_exec", command=f"{export} && cat outputs/stock.csv")
        working.append([ref.id for ref in await PROVIDER.labelled({RUN: agent.run_id})])
        return ran

    async with Harness(config=config, memory=False) as h:
        agent = arm(h.wrap(desk, id="desk"), [sandbox(PROVIDER).tools()])
        said = await agent.run("Export the stock every morning.", user="ada", thread="chat")
        assert said.status is RunStatus.SUCCESS, said.error
        runs = h.runs
        assert isinstance(runs, LocalRuns)
        [schedule] = runs._schedules.values()
        fired = await runs.schedules.fire(schedule.schedule_id)
        assert await h.worker([agent]).run_once() is True
        record = await runs.get(fired.run_id)
        assert record is not None and record.status is RunStatus.SUCCESS, record
        assert (record.on_behalf_of, record.thread_id) == ("ada", "chat"), record
        await _served(agent, fired.run_id, {"stock.csv": b"sku,qty\nA-1,3\n"})
    assert working == [[f"trellis-{fired.run_id}"]]
    assert await PROVIDER.labelled({RUN: fired.run_id}) == []
