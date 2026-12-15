"""The kinds of values an enterprise tool's result carries, each through the whole path to a
screen exactly (ReAct over the chat surface, a scripted model, the real readers; no stand-in):
a function tool returns rows holding every kind, past the keep limit and under it; the model
reads its stub (never the rows) and queries it; a data reference fills a UI tool's arguments;
a view binds the rows; the front end pages them (``rows=arrays`` and ``rows=objects``) and
expands the whole result — on the replica that ran it and on another sharing its run store.
"Exactly": the value the screen receives is the tool's own (the same JSON type, the same
characters), never typed, masked, re-encoded or cut.

The inventory, its statuses and the decisions it leaves: ``ui-content-kinds.md`` (the review's
verdicts)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.integration.test_show import ui_service
from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, Settings, tool
from trellis.harness.agui.sse import decode
from trellis.harness.journal import content_key
from trellis.harness.tools import query, results
from trellis.harness.tools.bound import ROWS_KEY

PATH = "/chat"
SIGNED_S3 = (
    "https://bucket.s3.amazonaws.com/a%20b/c.png?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20240101%2Fus-east-1%2Fs3%2Faws4_request"
    "&X-Amz-Signature=fe5f80f77d5fa3beca038a248ff027d0445342fe2855ddc963176630326f1024#p=1"
)
SIGNED_GCS = (
    "https://storage.googleapis.com/b/o?GoogleAccessId=sa@p.iam.gserviceaccount.com"
    "&Expires=1700000000&Signature=abc%2Bdef%3D%3D"
)
SAS = "https://acct.blob.core.windows.net/c/f.pdf?sv=2021&sig=AbCdEf%2B123%3D&se=2024-01-01"
PIXEL = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5E"
    "rkJggg=="
)

#: Every kind of cell value, by name: each a column of every row.
KINDS: dict[str, Any] = {
    # URLs of every sort, as plain cells
    "http_url": "http://example.com/a?b=1&c=2#x",
    "signed_s3": SIGNED_S3,
    "signed_gcs": SIGNED_GCS,
    "sas": SAS,
    "token_param": "https://api.example.com/f?access_token=ya29.a0AfH6SMBx&id=7",
    "gs": "gs://bucket/path/to/file.parquet",
    "s3": "s3://bucket/key with space/f.csv",
    "relative": "../img/a.png",
    "data_uri": f"data:image/png;base64,{PIXEL}",
    "mailto": "mailto:a.b+c@example.com?subject=Hi%20there",
    "tel": "tel:+1-555-0100",
    # image and file references, arrays of URLs
    "image": {"url": SIGNED_S3, "alt": 'A "quoted" alt', "width": 640, "height": 480},
    "file": {"name": "Q3 report (final).pdf", "url": SAS, "mime": "application/pdf",
             "size": 1048576},
    "images": [SIGNED_S3, SIGNED_GCS, "https://x/y.png"],
    "thumbnail": PIXEL * 14,  # about 1 KB of base64
    # rich text
    "html": '<b>bold</b> <a href="https://x?a=1&amp;b=2">x</a><script>alert(1)</script>',
    "markdown": "# T\n\n- a\n- **b** [l](https://x)\n\n```py\nx=1\n```",
    "multiline": "line1\nline2\r\nline3\ttab",
    "lone_cr": "a\rb",
    "invisible": "a\u200bb\u200fc\u202eevil\u2066",
    "emoji": "\U0001f469\u200d\U0001f469\u200d\U0001f467 \U0001f1ee\U0001f1f3 \u00e9 e\u0301",
    "control": "nul\u0000bel\u0007esc\u001b",
    # numbers
    "id_past_2_53": 9007199254740993,
    "id_past_64_bits": 123456789012345678901234567890,
    "negative_past_64_bits": -9223372036854775809,
    "decimal": 12.5,
    "scientific": 1.5e-10,
    "scientific_big": 6.02e23,
    "float_repr": 0.1 + 0.2,
    "negative_zero": -0.0,
    "decimal_text": "12.50",
    "leading_zero": "007",
    "plus": "+15",
    "percent": "12.5%",
    "thousands": "1,234,567.89",
    "currency_eu": "€1.234,56",
    "currency_in": "₹ 1,23,456.00",
    # dates and times: never reinterpreted
    "iso_offset": "2024-03-10T02:30:00+05:30",
    "iso_micros": "2024-03-10T02:30:00.123456Z",
    "date_only": "2024-02-29",
    "leap_second": "23:59:60",
    "epoch_seconds": 1700000000,
    "epoch_millis": 1700000000123,
    "duration": "P1DT2H",
    # booleans, nulls, empties, nested values
    "true": True,
    "true_text": "true",
    "null": None,
    "empty": "",
    "null_text": "null",
    "nested": {"a": {"b": [1, {"c": None}]}},
    "geojson": {"type": "Feature", "properties": {},
                "geometry": {"type": "Point", "coordinates": [77.5946, 12.9716]}},
    "arrays": [[1, 2], [3, [4]]],
}  # fmt: skip


def rows_of(count: int) -> list[dict[str, Any]]:
    """``count`` rows, each every kind and its own id."""
    return [{"id": n, **KINDS} for n in range(count)]


@dataclass
class Screen:
    """What one chat run put on the screen, and how the front end reads the rest."""

    text: str
    ref: str
    run_id: str
    said: str
    events: list[dict[str, Any]]
    shown: list[Any] = field(default_factory=list)
    clients: list[httpx.AsyncClient] = field(default_factory=list)

    @property
    def view(self) -> dict[str, Any]:
        (view,) = [e["content"] for e in self.events if e.get("activityType") == "trellis.view"]
        return view

    def results(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == "TOOL_CALL_RESULT"]

    async def get(self, route: str, client: int = 0, **params: str) -> Any:
        got = await self.clients[client].get(f"{PATH}/runs/{self.run_id}{route}", params=params)
        assert got.status_code == 200, (route, got.text[:500])
        return got.json()


@pytest.fixture
async def screen() -> AsyncIterator[Any]:
    """``await screen(text, table)``: one chat run whose tool returns ``text`` — then the data
    reference, the view and ``query_result`` over ``table`` — served by this replica and
    another sharing its run store (``Screen.clients``)."""
    harnesses: list[Harness] = []
    clients: list[httpx.AsyncClient] = []

    async def run(text: str, table: str = "result", limit: int = 3) -> Screen:
        ref = content_key("result", text)
        shown: list[Any] = []

        @tool(side_effects="read")
        def get_records() -> str:
            """The records the user asked for."""
            return text

        @tool(side_effects="read")
        def render_ui(payload: Any) -> str:
            """Render a payload on the user's screen."""
            shown.append(payload)
            return "rendered"

        reference = {ROWS_KEY: {"ref": ref, "table": table, "limit": limit}}
        plan = [
            ("get_records", {}),
            ("query_result", {"file_path": f"{results.PREFIX}/{ref}",
                              "sql": "SELECT count(*) AS n FROM get_records"}),
            ("render_ui", {"payload": {"rows": reference}}),
            ("show", {"intent": "records", "results": [ref]}),
        ]  # fmt: skip
        model = PlannedChat(plan)
        first, replica = Harness(config=Settings()), Harness(config=Settings())
        replica.runs = first.runs  # two processes, one run store
        harnesses.extend([first, replica])
        bind = {"ref": ref, "table": table, "limit": limit, "rows": "objects"}
        view = {"view_id": "records", "component": "Board", "bind": {"rows": bind}}
        first.ui = ui_service([{"name": "Board", "props_schema": {"type": "object"}}], view, [])
        apps = [FastAPI(), FastAPI()]

        def user_of(request: Request) -> str:
            return "u1"

        for harness, app, planned in zip(
            (first, replica), apps, (model, PlannedChat([])), strict=True
        ):
            react = ReAct("You show records.", planned, tools=[get_records, render_ui])
            harness.wrap(react, id="records").serve_chat(app, path=PATH, identity=user_of)
        made = [
            httpx.AsyncClient(transport=httpx.ASGITransport(app=a), base_url="http://a")
            for a in apps
        ]
        clients.extend(made)
        body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
        events = [e for _, e in decode((await made[0].post(f"{PATH}/run", json=body)).text)]
        assert events[-1]["type"] == "RUN_FINISHED", events[-1]
        assert events[-1]["outcome"]["type"] == "success", events[-1]
        return Screen(text, ref, events[-1]["runId"], model.said(), events, shown, made)

    yield run
    for client in clients:
        await client.aclose()
    for harness in harnesses:
        await harness.aclose()


def differing(got: list[dict[str, Any]], want: list[dict[str, Any]]) -> dict[str, Any]:
    """The columns whose values ``got`` does not hold exactly as ``want`` (``-0.0`` told from
    ``0.0``, ``1`` from ``1.0`` and ``True``: as JSON text)."""
    columns = {c for row in want for c in row} | {c for row in got for c in row}
    return {
        c: [r.get(c) for r in got]
        for c in sorted(columns)
        if [json.dumps(r.get(c)) for r in got] != [json.dumps(r.get(c)) for r in want]
    }


async def assert_exact(screen: Screen, table: str, rows: list[dict[str, Any]]) -> None:
    """Every place the screen reads the rows holds them exactly: the filled arguments, the
    view, both row shapes of a page, the whole result — on both replicas."""
    first = rows[:3]
    assert differing(screen.shown[0]["rows"], first) == {}
    assert differing(screen.view["data"]["rows"]["rows"], first) == {}
    route = f"/results/{screen.ref}"
    for client in (0, 1):
        objects = await screen.get(f"{route}/tables/{table}", client, limit="3", rows="objects")
        assert differing(objects["rows"], first) == {}
        arrays = await screen.get(f"{route}/tables/{table}", client, limit="3")
        as_objects = [dict(zip(arrays["columns"], r, strict=True)) for r in arrays["rows"]]
        assert differing(as_objects, first) == {}
        assert await whole(screen, client) == screen.text


async def whole(screen: Screen, client: int = 0) -> str:
    """The whole result, as the front end expands it a part at a time."""
    parts: list[str] = []
    offset: int | None = 0
    while offset is not None:
        part = await screen.get(f"/results/{screen.ref}", client, offset=str(offset))
        parts.append(part["text"])
        offset = part["next"]
    return "".join(parts)


# --------------------------------------------------------------------------- every kind
@pytest.mark.parametrize("count", [8, 600], ids=["under_the_keep_limit", "kept"])
async def test_every_kind_of_value_reaches_the_screen_exactly(screen: Any, count: int) -> None:
    rows = rows_of(count)
    text = json.dumps(rows)
    assert (len(text) > results.MAX_CHARS) is (count > 8)
    seen = await screen(text)
    await assert_exact(seen, "result", rows)
    told = [str(r["content"]) for r in seen.results()]
    assert told[1] == f"n\n{count}"  # query_result over every row
    if count > 8:  # kept: the model read a stub, never row 300
        assert json.dumps(rows[300])[1:-1] not in seen.said


@pytest.mark.xfail(
    strict=True,
    reason="F-E: a result past query.STREAM_CHARS (64 MiB) is streamed, and its pages serve "
    "values as typed, not as the JSON held them: true as 'true', a nested value as its JSON "
    "text, '' as null, '+15' as 15, an integer past 64 bits as text",
)
async def test_a_streamed_result_reaches_the_screen_exactly(
    screen: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The streamed reader's limit lowered (``query.STREAM_CHARS``): every kind as before."""
    monkeypatch.setattr(query, "STREAM_CHARS", 50_000)
    rows = rows_of(601)
    await assert_exact(await screen(json.dumps(rows)), "result", rows)


async def test_a_column_of_thousands_of_urls_pages_every_row_exactly(screen: Any) -> None:
    rows = [{"id": n, "url": f"https://x.example/{n}?a=1&b=%20#f", "code": f"{n:05d}"}
            for n in range(3000)]  # fmt: skip
    seen = await screen(json.dumps(rows))
    await assert_exact(seen, "result", rows)
    route = f"/results/{seen.ref}/tables/result"
    served: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        asked = {"limit": "200", "rows": "objects", **({"cursor": cursor} if cursor else {})}
        page = await seen.get(route, 1, **asked)
        served += page["rows"]
        cursor = page["next"]
        if cursor is None:
            break
    assert served == rows


# --------------------------------------------------------------------------- shapes of rows
SHAPES: dict[str, list[dict[str, Any]]] = {
    "keys_differing_by_case_or_space": [
        {"Name": n, "name": -n, "name ": "s", " name": "t"} for n in range(3000)
    ],
    "rows_with_500_optional_keys": [
        {"id": n, **{f"k{k}": k for k in range(n % 500, n % 500 + 3)}} for n in range(3000)
    ],
    "duplicate_rows": [{"a": 1, "b": "x"}] * 3000,
}


@pytest.mark.parametrize("name", list(SHAPES))
async def test_rows_of_each_shape_reach_the_screen_exactly(screen: Any, name: str) -> None:
    rows = SHAPES[name]
    seen = await screen(json.dumps(rows))
    page = await seen.get(f"/results/{seen.ref}/tables/result", 1, limit="3", rows="objects")
    columns = page["columns"]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    assert len(columns) == len(keys)  # every key its own column
    named = [dict(zip(keys, (r.get(k) for k in keys), strict=True)) for r in rows[:3]]
    served = [dict(zip(keys, row.values(), strict=True)) for row in page["rows"]]
    assert served == named
    assert len(seen.shown[0]["rows"]) == 3


async def test_a_heterogeneous_array_is_served_whole_as_one_line(screen: Any) -> None:
    """Objects mixed with scalars are no rows (the shapes' rule): the result is one ``line``,
    the tool's text exactly (past the cell bound, by reference)."""
    items = [{"a": 1}, 2, "x", None, [1], {"a": 3, "b": "y"}] * 3000
    seen = await screen(json.dumps({"items": items}), limit=1)
    page = await seen.get(f"/results/{seen.ref}/tables/result", 1, rows="objects")
    (line,) = [r["line"][query.CELL]["id"] for r in page["rows"]]
    assert await whole(dataclasses.replace(seen, ref=line), 1) == seen.text
    assert await whole(seen, 1) == seen.text


# --------------------------------------------------------------------------- very long cells
@pytest.mark.parametrize("chars", [query.CELL_CHARS + 1, 1_000_000, 5_000_000])
async def test_a_cell_past_the_cell_bound_is_a_reference_the_screen_expands_exactly(
    screen: Any, chars: int
) -> None:
    """A text (a base64 file, a document) longer than ``query.CELL_CHARS`` is served on a page,
    a filled view and filled arguments alike as a reference to it — its size and its start —
    which the screen expands through the expand route a part at a time, exactly; the cells
    beside it, and a cell at the bound, as they are. Nothing is refused for its size."""
    big = [("QUJD" * (chars // 4 + 1))[: chars + n] for n in range(3)]
    rows = [{"id": n, "blob": big[n], "at_bound": "a" * query.CELL_CHARS, "url": SIGNED_S3}
            for n in range(3)]  # fmt: skip
    seen = await screen(json.dumps(rows))
    served = {
        "shown": seen.shown[0]["rows"],
        "view": seen.view["data"]["rows"]["rows"],
        "page": (await seen.get(f"/results/{seen.ref}/tables/result", 1, rows="objects"))["rows"],
    }
    for where, got in served.items():
        assert [{k: v for k, v in r.items() if k != "blob"} for r in got] == [
            {k: v for k, v in r.items() if k != "blob"} for r in rows
        ], where
        for n, row in enumerate(got):
            cell = row["blob"][query.CELL]
            assert cell["chars"] == len(big[n]) and big[n].startswith(cell["prefix"]), where
            expanded = await whole(dataclasses.replace(seen, ref=cell["id"]), 1)
            assert expanded == big[n], where
    route = f"{PATH}/runs/{seen.run_id}/results/nope~result~0~blob"
    assert (await seen.clients[1].get(route)).status_code == 404
