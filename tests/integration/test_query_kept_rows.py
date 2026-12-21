"""Analytics over a run's stored results, with no skill: ``query_result`` joins, groups and
fits across several stored results in one query, and with ``keep`` keeps its WHOLE output —
however many rows, not the first ones its answer shows — as a stored result of its own (a
ref, tables, pages), which a screen binds (``{"trellis/rows": ...}``) and a later query reads.
Without ``keep`` its answer is as it was. No stand-in readers: the store's own."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI

from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, tool
from trellis.contracts import RunStatus
from trellis.harness.agui.sse import decode
from trellis.harness.files import FileStore
from trellis.harness.journal import content_key
from trellis.harness.tools import query
from trellis.harness.tools.bound import BOUND_ROWS, ROWS_KEY
from trellis.harness.tools.results import MAX_CHARS, PREFIX

STORES: Final = 1_000
#: two large nested results: orders, each with its lines; stores, each with its address
ORDERS: Final = {"orders": [
    {"id": n, "store": f"S{n % STORES:03d}", "units": n % 7,
     "lines": [{"sku": f"K{n}-{k}", "qty": k} for k in range(2)]}
    for n in range(4 * STORES)]}  # fmt: skip
SITES: Final = {"stores": [
    {"store": f"S{n:03d}", "region": "EU" if n % 2 else "US",
     "address": {"city": f"City {n}", "geo": {"lat": n / 10, "lon": -n / 10}}}
    for n in range(STORES)]}  # fmt: skip
JOINED: Final = (
    "SELECT s.region, o.store, count(*) AS orders, sum(o.units) AS units "
    "FROM list_orders o JOIN list_stores s ON o.store = s.store "
    "GROUP BY s.region, o.store ORDER BY o.store"
)
#: what the query makes: a row a store (1,000: past the 200 an answer shows)
ROWS: Final = [
    {"region": "EU" if n % 2 else "US", "store": f"S{n:03d}", "orders": 4,
     "units": sum((n + k * STORES) % 7 for k in range(4))}
    for n in range(STORES)]  # fmt: skip
DERIVED: Final = content_key("result", json.dumps(ROWS, separators=(",", ":")))


@tool(side_effects="read")
def list_orders() -> Any:
    """Every order, with its lines."""
    return ORDERS


@tool(side_effects="read")
def list_stores() -> Any:
    """Every store, with its address."""
    return SITES


def test_the_two_results_are_large_and_nested() -> None:
    assert min(len(json.dumps(ORDERS)), len(json.dumps(SITES))) > MAX_CHARS


async def test_a_kept_query_output_is_bound_by_a_ui_tool_and_paged_by_the_route(
    harness: Harness,
) -> None:
    """End to end: two tools' large nested results are stored; the model joins and groups them
    with ``query_result(keep=true)``, reading only the answer's first rows and where every row
    is kept; it calls a UI tool with a reference to that kept output; the tool runs with its
    real aggregated rows, and the route serves the page after them."""
    given: list[Any] = []

    @tool(side_effects="read")
    def render_ui(payload: dict[str, Any]) -> str:
        """Render a payload of rows."""
        given.append(payload)
        return f"rendered {len(payload['rows'])} rows"

    rows = {ROWS_KEY: {"ref": DERIVED, "table": "result", "limit": 50}}
    model = PlannedChat([
        ("list_orders", {}), ("list_stores", {}),
        ("query_result", {"sql": JOINED, "keep": True}),
        ("render_ui", {"payload": {"title": "Units by store", "rows": rows}}),
    ])  # fmt: skip
    agent = harness.wrap(
        ReAct("x", model, tools=[list_orders, list_stores, render_ui]), id="analytics"
    )
    app = FastAPI()
    agent.serve_chat(app, path="/chat", identity=lambda request: "u1")
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        events = [e for _, e in decode((await c.post("/chat/run", json=body)).text)]
        assert events[-1]["type"] == "RUN_FINISHED", events[-1]
        (payload,) = given
        assert payload["title"] == "Units by store" and payload["rows"] == ROWS[:50]
        (bound,) = [e["value"] for e in events if e.get("name") == BOUND_ROWS]
        (first,) = bound["data"].values()
        assert first["total"] == STORES and first["next"]
        page = await c.get(
            f"/chat/runs/{events[-1]['runId']}/results/{DERIVED}/tables/result",
            params={"limit": 50, "cursor": first["next"], "rows": "objects"},
        )
    assert page.status_code == 200, page.text
    assert page.json()["rows"] == ROWS[50:100]
    said = model.said()
    told = f"Every row is kept as {PREFIX}/{DERIVED} (ref {DERIVED})"
    assert told in said and "only the first 200 rows" in said
    assert ROWS[300]["store"] not in said.split(told)[0].split("query_result")[-1]


ANALYTICS: Final = [
    ({"points": [{"id": n, "x": n, "y": 2 * n + 1 if n < 6 else 10 - n} for n in range(12)]},
     {"groups": [{"id": n, "grp": "A" if n < 6 else "B"} for n in range(12)]}),
]  # fmt: skip


async def test_one_query_joins_groups_ranks_and_fits_across_stored_results(
    harness: Harness,
) -> None:
    """The engine's SQL covers analytics across several stored results in one query — a
    join, a group with sums, a window function, regression and correlation — every one
    passing the read-only check as the SELECT it is."""
    points, groups = ANALYTICS[0]

    @tool(side_effects="read")
    def get_points() -> Any:
        """Points."""
        return points

    @tool(side_effects="read")
    def get_groups() -> Any:
        """Groups."""
        return groups

    sql = (
        "SELECT g.grp, sum(p.y) AS total, rank() OVER (ORDER BY sum(p.y) DESC) AS rnk, "
        "regr_slope(p.y, p.x) AS slope, regr_intercept(p.y, p.x) AS intercept, "
        "round(corr(p.y, p.x), 6) AS r, round(regr_r2(p.y, p.x), 6) AS r2 "
        "FROM get_points p JOIN get_groups g ON p.id = g.id GROUP BY g.grp ORDER BY g.grp"
    )
    model = PlannedChat(
        [("get_points", {}), ("get_groups", {}), ("query_result", {"sql": sql})], "{last}"
    )
    agent = harness.wrap(ReAct("x", model, tools=[get_points, get_groups]), id="fit")
    done = await agent.run("fit", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer == (
        "grp,total,rnk,slope,intercept,r,r2\nA,36,1,2.0,1.0,1.0,1.0\nB,9,2,-1.0,10.0,-1.0,1.0"
    )


async def test_without_keep_the_answer_is_as_it_was_and_with_it_only_says_where(
    harness: Harness,
) -> None:
    """The same query with and without ``keep``: the answer the model reads is the same rows,
    ``keep`` adding the one line naming where every row is kept, and a later query reads them
    as the table it names."""
    again = "SELECT count(*) AS n, sum(units) AS units FROM query_result"
    model = PlannedChat([
        ("list_orders", {}), ("list_stores", {}),
        ("query_result", {"sql": JOINED}),
        ("query_result", {"sql": JOINED, "keep": True}),
        ("query_result", {"sql": again}),
    ], "{last}")  # fmt: skip
    agent = harness.wrap(ReAct("x", model, tools=[list_orders, list_stores]), id="same")
    done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    plain, kept = [r for r in _tool_results(model) if r.startswith("region,")]
    line = query.KEPT_ROWS.format(path=f"{PREFIX}/{DERIVED}", ref=DERIVED, table="query_result")
    assert kept == f"{plain}\n\n{line}"
    assert done.answer == f"n,units\n{STORES},{sum(r['units'] for r in ROWS)}"


async def test_a_query_that_keeps_no_row_keeps_its_columns(harness: Harness) -> None:
    sql = f"{JOINED.split(' GROUP BY')[0]} WHERE false GROUP BY s.region, o.store"
    again = "SELECT count(*) AS n FROM query_result"
    model = PlannedChat([
        ("list_orders", {}), ("list_stores", {}),
        ("query_result", {"sql": sql, "keep": True}), ("query_result", {"sql": again}),
    ], "{last}")  # fmt: skip
    agent = harness.wrap(ReAct("x", model, tools=[list_orders, list_stores]), id="none")
    done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "n\n0"


@pytest.mark.parametrize(
    ("orders", "said"),
    [
        (20, "Error: its rows are more than 3000000 characters: aggregate them"),
        (400, "Out of Memory Error"),  # the engine's own limit (memory_limit), its words
    ],
)
async def test_a_kept_output_past_a_limit_is_said_and_nothing_kept(
    harness: Harness, monkeypatch: Any, orders: int, said: str
) -> None:
    """The whole output is made under the engine's limits and kept only up to what a query
    loads (``query.LOAD_CHARS``): past either, the answer's first rows are read as ever, then
    the limit, and nothing is kept."""
    monkeypatch.setattr(query, "LOAD_CHARS", 3_000_000)
    sql = f"SELECT o.*, s.* FROM list_orders o, list_stores s WHERE o.id < {orders}"
    model = PlannedChat([
        ("list_orders", {}), ("list_stores", {}),
        ("query_result", {"sql": sql, "keep": True}),
    ], "{last}")  # fmt: skip
    agent = harness.wrap(ReAct("x", model, tools=[list_orders, list_stores]), id="big")
    done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer.startswith("row,id,store,units,lines,store,region,address\n")
    assert said in done.answer and "Every row is kept" not in done.answer


async def test_a_file_a_sandbox_wrote_is_kept_as_a_result_by_a_query(
    harness: Harness, tmp_path: Path
) -> None:
    """What a sandbox's code writes in its outputs folder is kept for the user as a file
    (``sandbox._saved``: ``Runtime.save_file``); a query reads that file as its table and,
    with ``keep``, keeps it as a stored result a screen binds. Here a tool saves the file
    the way the sandbox's outputs are saved."""
    from trellis.harness.runtime import current

    harness.files = FileStore((tmp_path / "files").as_uri())
    data = "store,units\n" + "\n".join(f"S{n:03d},{n}" for n in range(300))

    @tool(side_effects="read")
    async def compute() -> str:
        """Compute a table in code."""
        runtime = current()
        assert runtime is not None
        await runtime.save_file("units.csv", data.encode(), source="exec_command")
        return "wrote units.csv"

    first = harness.wrap(ReAct("x", PlannedChat([("compute", {})]), tools=[compute]), id="box")
    made = await first.run("compute", user="u1", thread="t")
    assert made.status is RunStatus.SUCCESS, made.error
    file = f"/files/{made.run_id}/units.csv"
    sql = "SELECT * FROM result ORDER BY units DESC"
    later = PlannedChat([("query_result", {"file_path": file, "sql": sql, "keep": True})], "{last}")
    harness.agents.pop("box")
    done = await harness.wrap(ReAct("x", later, tools=[compute]), id="box").run(
        "keep it", user="u1", thread="t"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    rows = [{"store": f"S{n:03d}", "units": n} for n in reversed(range(300))]
    ref = content_key("result", json.dumps(rows, separators=(",", ":")))
    assert f"Every row is kept as {PREFIX}/{ref} (ref {ref})" in done.answer


def _tool_results(model: PlannedChat) -> list[str]:
    (*_, last) = model.requests
    return [str(m["content"]) for m in last["messages"] if m.get("role") == "tool"]


#: what the sandbox's code runs: both kept results read as the files they are there, joined,
#: grouped, written as a CSV in its outputs folder
SCRIPT: Final = """
import collections, csv, json, sys
orders = json.load(open(sys.argv[1]))["orders"]
region = {s["store"]: s["region"] for s in json.load(open(sys.argv[2]))["stores"]}
count, units = collections.Counter(), collections.Counter()
for o in orders:
    count[o["store"]] += 1
    units[o["store"]] += o["units"]
with open("outputs/combined.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["region", "store", "orders", "units"])
    for store in sorted(count):
        w.writerow([region[store], store, count[store], units[store]])
"""


@pytest.mark.host_execution
@pytest.mark.usefixtures("writes_unasked")
async def test_a_data_file_sandbox_code_wrote_is_kept_bound_and_paged(
    harness: Harness, tmp_path: Path
) -> None:
    """End to end with the sandbox on this machine: code reads two kept results as files and
    writes a combined CSV; ``query_result`` reads that file where the code left it and keeps
    it (``keep``) as a stored result; a UI tool is given its rows by reference, and the route
    serves the page after them. The query engine is the harness's; the code ran in the
    sandbox."""
    from trellis import sandbox
    from trellis.harness.sandbox.local import LocalFolders
    from trellis.harness.tools.convert import text_of

    given: list[Any] = []

    @tool(side_effects="read")
    def render_ui(payload: dict[str, Any]) -> str:
        """Render a payload of rows."""
        given.append(payload)
        return f"rendered {len(payload['rows'])} rows"

    kept = [f"{PREFIX}/{content_key('result', text_of(r))}" for r in (ORDERS, SITES)]
    script = tmp_path / "combine.py"
    script.write_text(SCRIPT)
    command = f"python3 {script} {kept[0]} {kept[1]}"
    rows = {ROWS_KEY: {"ref": DERIVED, "table": "result", "limit": 50}}
    model = PlannedChat([
        ("list_orders", {}), ("list_stores", {}),
        ("execute", {"command": command}),
        ("query_result", {"file_path": "outputs/combined.csv", "sql": "SELECT * FROM result",
                          "keep": True}),
        ("render_ui", {"payload": {"rows": rows}}),
    ])  # fmt: skip
    box = sandbox(LocalFolders(tmp_path / "runs"))
    agent = harness.wrap(
        ReAct("x", model, tools=[list_orders, list_stores, render_ui], backend=box), id="boxed"
    )
    app = FastAPI()
    agent.serve_chat(app, path="/chat", identity=lambda request: "u1")
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        events = [e for _, e in decode((await c.post("/chat/run", json=body)).text)]
        assert events[-1]["type"] == "RUN_FINISHED", events[-1]
        (payload,) = given
        assert payload["rows"] == ROWS[:50]
        (bound,) = [e["value"] for e in events if e.get("name") == BOUND_ROWS]
        (first,) = bound["data"].values()
        page = await c.get(
            f"/chat/runs/{events[-1]['runId']}/results/{DERIVED}/tables/result",
            params={"limit": 50, "cursor": first["next"], "rows": "objects"},
        )
    assert page.status_code == 200, page.text
    assert page.json()["rows"] == ROWS[50:100] and first["total"] == STORES
    assert f"Every row is kept as {PREFIX}/{DERIVED}" in model.said()


@pytest.mark.host_execution
@pytest.mark.usefixtures("writes_unasked")
@pytest.mark.parametrize(
    ("file", "said"),
    [
        ("outputs/blob.bin", "outputs/blob.bin in the sandbox is no text data (CSV or JSON)"),
        ("outputs/none.csv", "File '/outputs/none.csv' not found"),
    ],
)
async def test_a_sandbox_file_that_is_no_data_or_not_there_is_said(
    harness: Harness, tmp_path: Path, file: str, said: str
) -> None:
    from trellis import sandbox
    from trellis.harness.sandbox.local import LocalFolders

    write = "python3 -c \"open('outputs/blob.bin', 'wb').write(bytes([255, 254, 0]))\""
    model = PlannedChat([
        ("execute", {"command": write}),
        ("query_result", {"file_path": file, "sql": "SELECT * FROM result", "keep": True}),
    ], "{last}")  # fmt: skip
    box = sandbox(LocalFolders(tmp_path / "runs"))
    done = await harness.wrap(ReAct("x", model, backend=box), id="nodata").run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert said in done.answer, done.answer
