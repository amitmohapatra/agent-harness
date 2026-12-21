"""What a user asks for and downloads, end to end over AG-UI, from a ``ReAct`` run: a result of
250,000 rows (five times the break-and-fix world's 50,000) kept, queried exactly over every row
and saved as an Excel workbook the user downloads; a chart the run's code draws in its sandbox,
kept from ``outputs/`` and downloaded as an image; and a picture a command draws in the shell
the harness gives by itself (no sandbox: a folder on this machine), which the page shows where
it is, from the link its ``file`` event gives."""

from __future__ import annotations

import io
from collections import defaultdict
from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI, Request
from openpyxl import load_workbook

from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm
from tests.support.images import png
from tests.support.models import ScriptedChat
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, ReAct, Settings, current, sandbox, tool
from trellis.harness import sandbox as sandbox_module
from trellis.harness.agui.sse import decode
from trellis.harness.journal import content_key
from trellis.harness.sandbox.local import LocalFolders

PATH = "/agui"
#: 250,000 sales lines: a day, a region, units and revenue (about 7 MB of CSV)
REGIONS: Final = ("north", "south", "east", "west")
LINES: Final = [
    (
        f"2026-{1 + n % 9:02d}-{1 + n % 28:02d}",
        REGIONS[n % 4],
        1 + n % 7,
        f"{(n * 7919) % 10_000 / 100:.2f}",
    )
    for n in range(250_000)
]
CSV: Final = "day,region,units,revenue\n" + "\n".join(",".join(map(str, x)) for x in LINES)
KEPT: Final = f"/large_tool_results/{content_key('result', CSV)}"
BY_REGION: Final = (
    "SELECT region, sum(units) AS units, sum(revenue) AS revenue, count(*) AS lines "
    "FROM result GROUP BY region ORDER BY region"
)
#: A chart as the run's code draws it (an SVG: text, as the sandbox's write takes it)
CHART: Final = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="60">'
    '<rect x="0" y="10" width="100" height="10"/><rect x="0" y="30" width="60" height="10"/></svg>'
)


@tool(side_effects="read")
def sales_lines() -> str:
    """Every sales line of 2026 as CSV (day,region,units,revenue)."""
    return CSV


def truth() -> list[tuple[str, int, Decimal, int]]:
    """Each region's units, revenue (exact, as written) and lines, by region."""
    units: dict[str, int] = defaultdict(int)
    revenue: dict[str, Decimal] = defaultdict(Decimal)
    lines: dict[str, int] = defaultdict(int)
    for _, region, n, money in LINES:
        units[region] += n
        revenue[region] += Decimal(money)
        lines[region] += 1
    return [(r, units[r], revenue[r], lines[r]) for r in sorted(REGIONS)]


def user_of(request: Request) -> str:
    return request.headers.get("x-user", "")


@pytest.fixture
async def served(tmp_path: Path) -> AsyncIterator[tuple[Harness, FastAPI, httpx.AsyncClient]]:
    harness = Harness(config=Settings(files_url=tmp_path.as_uri()))
    app = FastAPI()  # each test serves its agent on it
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
    ) as client:
        yield harness, app, client
    await harness.aclose()


async def asked(client: httpx.AsyncClient, question: str) -> tuple[str, list[dict[str, Any]]]:
    response = await client.post(
        f"{PATH}/run",
        json={"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": question}]},
    )
    events = [e for _, e in decode(response.text)]
    return events[-1]["runId"], events


def announced(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["value"] for e in events if e.get("name") == "file"]


async def test_a_250000_row_result_is_queried_exactly_and_downloaded_as_excel(
    served: tuple[Harness, FastAPI, httpx.AsyncClient],
) -> None:
    harness, app, client = served
    model = ScriptedChat(
        [
            ("sales_lines", {}),
            (
                "query_result",
                {"file_path": KEPT, "sql": BY_REGION, "save_as": "xlsx", "file_name": "by-region"},
            ),
            "Saved by-region.xlsx.",
        ]
    )
    agent = arm(harness.wrap(ReAct("s", model), id="big"), [sales_lines])
    agent.serve_chat(app, identity=user_of)
    run_id, events = await asked(client, "Units and revenue by region, as Excel")
    assert events[-1]["type"] == "RUN_FINISHED" and events[-1]["outcome"] == {"type": "success"}, (
        events[-1]
    )
    stub = str(model.requests[1]["messages"][-1]["content"])
    assert f"saved in the filesystem at this path: {KEPT}" in stub and len(stub) < 25_000
    shown = str(model.requests[2]["messages"][-1]["content"])
    expected = truth()
    head = shown.split("Its first rows:\n", 1)[1].splitlines()
    assert head[0] == "region,units,revenue,lines"
    rows = [line.split(",") for line in head[1:]]
    assert [(r, int(u), Decimal(v), int(n)) for r, u, v, n in rows] == expected, shown
    [file] = announced(events)
    assert file["file"] == "by-region.xlsx" and file["source"] == "query_result", file
    assert file["url"] == f"{PATH}/runs/{run_id}/files/by-region.xlsx", file
    got = await client.get(file["url"])
    assert got.status_code == 200, got.text[:300]
    book = load_workbook(io.BytesIO(got.content), read_only=True)
    rows = [tuple(r) for r in book.worksheets[0].iter_rows(values_only=True)]
    assert rows[0] == ("region", "units", "revenue", "lines")
    assert [(r, u, Decimal(str(v)), n) for r, u, v, n in rows[1:]] == expected


async def test_a_chart_the_runs_code_draws_is_downloaded_as_an_image(
    served: tuple[Harness, FastAPI, httpx.AsyncClient],
) -> None:
    harness, app, client = served
    provider = FakeSandboxes()
    model = ScriptedChat(
        [("sandbox_write", {"path": "outputs/units.svg", "content": CHART}), "Here is the chart."]
    )
    agent = arm(harness.wrap(ReAct("s", model), id="chart"), [sandbox(provider).tools()])
    agent.serve_chat(app, identity=user_of)
    run_id, events = await asked(client, "Chart units by region")
    assert events[-1]["outcome"] == {"type": "success"}, events[-1]
    [file] = announced(events)
    assert file == {
        "file": "units.svg",
        "size": len(CHART),
        "content_type": "image/svg+xml",
        "source": "sandbox_exec",
        "url": f"{PATH}/runs/{run_id}/files/units.svg",
    }
    got = await client.get(file["url"])
    assert got.status_code == 200 and got.text == CHART
    assert got.headers["content-type"].startswith("image/svg+xml")
    # an svg runs scripts: saved, never opened as a page of the chat's origin
    assert got.headers["content-disposition"] == 'attachment; filename="units.svg"'
    assert got.headers["x-content-type-options"] == "nosniff"
    other = await client.get(f"{PATH}/runs/{run_id}/files/units.svg", headers={"x-user": "u2"})
    assert other.status_code == 404  # the run's own user's only


@pytest.mark.parametrize(
    ("name", "at"), [("units.png", "units.png"), ("q3@v=2.png", "q3%40v%3D2.png")]
)
async def test_a_picture_a_command_draws_without_a_sandbox_is_shown_from_its_files_link(
    served: tuple[Harness, FastAPI, httpx.AsyncClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    at: str,
) -> None:
    """No sandbox: ``ReAct``'s shell is the folder the harness makes for the run on this
    machine. What the command writes to ``outputs/`` is kept and announced with the link it is
    fetched at (a name's ``@`` and ``=`` escaped in it), and a PNG is given to be shown where it is."""
    folders = LocalFolders(tmp_path / "runs")
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(folders))
    harness, app, client = served
    picture = png(rgb=(20, 120, 220))
    draw = f"open('outputs/{name}', 'wb').write(bytes.fromhex('{picture.hex()}'))"
    model = ScriptedChat([("execute", {"command": f'python3 -c "{draw}"'}), "Here it is."])
    agent = harness.wrap(ReAct("s", model), id="drawn")
    agent.serve_chat(app, identity=user_of)
    run_id, events = await asked(client, "Draw units by region")
    assert events[-1]["outcome"] == {"type": "success"}, events[-1]
    [file] = announced(events)
    assert file == {
        "file": name,
        "size": len(picture),
        "content_type": "image/png",
        "source": "execute",
        "url": f"{PATH}/runs/{run_id}/files/{at}",
    }
    got = await client.get(file["url"])
    assert got.status_code == 200 and got.content == picture
    assert got.headers["content-type"] == "image/png"
    assert got.headers["content-disposition"] == f'inline; filename="{name}"'
    assert got.headers["x-content-type-options"] == "nosniff"
    other = await client.get(file["url"], headers={"x-user": "u2"})
    assert other.status_code == 404


#: what a sub-agent writes in its ``outputs/``: one version a call
VERSIONS: Final = ("sku,qty\nA-1,3\n", "sku,qty\nA-1,4\n")


def _maker(harness: Harness, where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A sub-agent that writes ``outputs/stock.csv`` (each call the next of :data:`VERSIONS`):
    in a sandbox of its own run's, or in the folder the harness gives its run (no sandbox)."""
    if where == "shell":
        folders = LocalFolders(tmp_path / "runs")
        monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(folders))
        script: list[Any] = []
        for text in VERSIONS:
            data = text.encode().hex()
            write = f"open('outputs/stock.csv', 'wb').write(bytes.fromhex('{data}'))"
            script += [("execute", {"command": f'python3 -c "{write}"'}), "Written."]
        return harness.wrap(ReAct("m", ScriptedChat(script)), id="maker", description="Writes.")
    script = []
    for text in VERSIONS:
        script += [("sandbox_write", {"path": "outputs/stock.csv", "content": text}), "Written."]
    maker = harness.wrap(ReAct("m", ScriptedChat(script)), id="maker", description="Writes.")
    return arm(maker, [sandbox(FakeSandboxes()).tools()])


@pytest.mark.parametrize(("where", "source"), [("sandbox", "sandbox_exec"), ("shell", "execute")])
async def test_a_file_a_sub_agent_writes_is_given_on_the_chat_its_user_watches(
    served: tuple[Harness, FastAPI, httpx.AsyncClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    where: str,
    source: str,
) -> None:
    """A sub-agent's run works in a sandbox (or a folder) of its own; what it writes in
    ``outputs/`` is for the user of the run they watch: kept with that run, announced on its
    stream with that run's link, and served by the agent the chat is with — only to its user."""
    harness, app, client = served
    maker = _maker(harness, where, tmp_path, monkeypatch)
    model = ScriptedChat([("maker", {"message": "Write the stock file"}), "It is ready."])
    planner = harness.wrap(ReAct("p", model, subagents=[maker]), id="planner")
    planner.serve_chat(app, identity=user_of)
    run_id, events = await asked(client, "Stock file, please")
    assert events[-1]["outcome"] == {"type": "success"}, events[-1]
    [file] = announced(events)
    assert file == {
        "file": "stock.csv",
        "size": len(VERSIONS[0]),
        "content_type": "text/csv",
        "source": source,
        "url": f"{PATH}/runs/{run_id}/files/stock.csv",
    }
    got = await client.get(file["url"])
    assert got.status_code == 200 and got.text == VERSIONS[0]
    assert got.headers["content-disposition"] == 'attachment; filename="stock.csv"'
    other = await client.get(file["url"], headers={"x-user": "u2"})
    assert other.status_code == 404
    # its record: kept with the user's run, naming the sub-agent's run that made it
    [(folder, _, _)] = await harness.files.files("")
    record = await harness.files.record(folder, "stock.csv")
    assert record is not None and record["run"] == run_id and record["source"] == source
    assert record["by_run"] not in ("", run_id)


async def test_a_sub_agents_later_file_of_the_same_name_replaces_the_earlier(
    served: tuple[Harness, FastAPI, httpx.AsyncClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Two calls of a sub-agent, each a run of its own, write the same name: the user's run
    keeps one file by that name, the later one, each announced as it is kept."""
    harness, app, client = served
    maker = _maker(harness, "sandbox", tmp_path, monkeypatch)
    model = ScriptedChat(
        [("maker", {"message": "first"}), ("maker", {"message": "again"}), "It is ready."]
    )
    planner = harness.wrap(ReAct("p", model, subagents=[maker]), id="planner")
    planner.serve_chat(app, identity=user_of)
    run_id, events = await asked(client, "Stock file, twice")
    assert events[-1]["outcome"] == {"type": "success"}, events[-1]
    files = announced(events)
    assert [f["size"] for f in files] == [len(v) for v in VERSIONS]
    assert {f["url"] for f in files} == {f"{PATH}/runs/{run_id}/files/stock.csv"}
    got = await client.get(files[-1]["url"])
    assert got.status_code == 200 and got.text == VERSIONS[1]


@pytest.mark.parametrize(
    ("name", "kind", "shown"),
    [
        ("units.jpg", "image/jpeg", "inline"),
        ("units.gif", "image/gif", "inline"),
        ("units.webp", "image/webp", "inline"),
        ("page.html", "text/html", "attachment"),
        ("report.pdf", "application/pdf", "attachment"),
    ],
)
async def test_a_picture_is_shown_where_it_is_and_any_other_file_is_saved(
    served: tuple[Harness, FastAPI, httpx.AsyncClient], name: str, kind: str, shown: str
) -> None:
    """The browser is given a picture of the run's (PNG, JPEG, GIF, WebP) to show in the chat;
    every other file to save — a page or a PDF too, which would otherwise open as a page of the
    chat's own origin — and never to guess a type of its own."""
    harness, app, client = served
    model = ScriptedChat([("sandbox_write", {"path": f"outputs/{name}", "content": "x"}), "Done."])
    agent = arm(harness.wrap(ReAct("s", model), id="kinds"), [sandbox(FakeSandboxes()).tools()])
    agent.serve_chat(app, identity=user_of)
    _, events = await asked(client, "Make it")
    assert events[-1]["outcome"] == {"type": "success"}, events[-1]
    [file] = announced(events)
    assert file["content_type"] == kind
    got = await client.get(file["url"])
    assert got.status_code == 200 and got.text == "x"
    assert got.headers["content-type"].startswith(kind)
    assert got.headers["content-disposition"] == f'{shown}; filename="{name}"'
    assert got.headers["x-content-type-options"] == "nosniff"


#: what each arm's run keeps for its user
REPORT: Final = "sku,qty\nA-1,3\n"


@tool(side_effects="read")
async def keep_report() -> str:
    """Keep the stock report as a file for the user."""
    runtime = current()
    assert runtime is not None
    await runtime.save_file("report.csv", REPORT.encode(), source="keep_report")
    return "report.csv kept"


@pytest.mark.parametrize("where", ["kept", "sandbox", "subfolder"])
@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_file_a_run_keeps_is_downloaded_over_agui_on_every_arm(
    tmp_path: Path, framework: str, where: str
) -> None:
    """A run keeps a file for its user — a harness tool saving it (no sandbox), or written to
    ``outputs/`` in a sandbox, or in a folder inside it (named by its path's parts) — on every
    arm: its ``file`` event names it with its link, and its user downloads it there over
    AG-UI; another user does not."""
    name = "stock-report.csv" if where == "subfolder" else "report.csv"
    if where == "kept":
        sources: list[Any] = [keep_report]
        plan: list[Any] = [("keep_report", {})]
    else:
        sources = [sandbox(FakeSandboxes()).tools()]
        path = "outputs/stock/report.csv" if where == "subfolder" else "outputs/report.csv"
        plan = [("sandbox_write", {"path": path, "content": REPORT})]
    config = Settings(files_url=tmp_path.as_uri(), host_execution="allow")
    async with Harness(config=config) as harness:
        app = FastAPI()
        target, tools = await ARMS[framework](harness, sources, tmp_path, plan)
        wrapped = harness.wrap(
            target, id=f"keeps-{framework}", framework_options=options_of(target)
        )
        arm(wrapped, tools).serve_chat(app, identity=user_of)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
        ) as client:
            run_id, events = await asked(client, "Keep the stock report for me")
            assert events[-1]["outcome"] == {"type": "success"}, events[-1]
            [file] = [f for f in announced(events) if f["file"] == name]
            assert file["url"] == f"{PATH}/runs/{run_id}/files/{name}", file
            got = await client.get(file["url"])
            other = await client.get(file["url"], headers={"x-user": "u2"})
    assert got.status_code == 200 and got.text == REPORT, got.status_code
    assert other.status_code == 404
