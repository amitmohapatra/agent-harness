"""The chat surface's stored-result routes over the harness's own readers (no stand-in): a page
or an outline is read off the event loop, a bad request is a 4xx naming what is wrong, and a
cut ``TOOL_CALL_RESULT`` names the call whose whole result ``GET {path}/runs/{run_id}/results/
{id}`` serves, a part at a time."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.harness.agui.sse import decode
from trellis.harness.events import PREVIEW_CHARS
from trellis.harness.journal import Journal
from trellis.harness.tools import query, results, shown

PATH = "/chat"
#: A result of 300 tables (22 KB): its outline loads each in DuckDB (the review's ``p12``).
WIDE = json.dumps({f"t{i}": [{"a": i}] for i in range(300)})
ORDERS = json.dumps([{"id": n, "region": "EU" if n % 2 else "US"} for n in range(50)])
#: A result between the stream's preview and the keep limit: the model reads it whole.
REPORT = [{"line": n, "text": "z" * 60} for n in range(500)]


async def echo(input: Any, agent: Runtime) -> str:
    return f"echo {input}"


@tool(side_effects="read")
def report() -> list[dict[str, Any]]:
    """The month's report."""
    return REPORT


def _served(harness: Harness, agent: Any) -> httpx.AsyncClient:
    app = FastAPI()

    def user_of(request: Request) -> str:
        return request.headers.get("x-user", "")

    agent.serve_chat(app, path=PATH, identity=user_of)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agui", headers={"x-user": "u1"}
    )


async def _ran(http: httpx.AsyncClient) -> tuple[str, list[dict[str, Any]]]:
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
    events = [e for _, e in decode((await http.post(f"{PATH}/run", json=body)).text)]
    return str(events[-1]["runId"]), events


@pytest.fixture
async def stored(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[httpx.AsyncClient, str]]:
    """A run whose stored results are ``wide`` and ``orders``, read by the real readers."""
    harness = Harness(config=Settings())
    async with _served(harness, harness.wrap(echo, id="chat")) as http:
        run_id, _ = await _ran(http)
        texts = {"wide": WIDE, "orders": ORDERS}

        async def held(harness: Any, tenant: str, run: str, ref: str) -> str | None:
            return texts.get(ref) if run == run_id else None

        monkeypatch.setattr(results, "stored", held)
        yield http, run_id
    await harness.aclose()


async def test_the_loop_goes_on_while_an_outline_and_a_page_are_read(
    stored: tuple[httpx.AsyncClient, str],
) -> None:
    http, run_id = stored
    gaps: list[float] = []

    async def ticker() -> None:
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    ticking = asyncio.create_task(ticker())
    route = f"{PATH}/runs/{run_id}/results/wide/tables"
    began = time.monotonic()
    listed, page = await asyncio.gather(http.get(route), http.get(f"{route}/t7"))
    took = time.monotonic() - began
    ticking.cancel()
    assert listed.status_code == 200 and page.status_code == 200
    assert page.json()["rows"] == [[7]]
    assert max(gaps) < max(0.5, took / 4)  # the loop was never held for the read


async def test_a_read_past_the_readers_slots_is_refused_to_try_again(
    stored: tuple[httpx.AsyncClient, str],
) -> None:
    http, run_id = stored
    taken = [query._RUNNING.acquire(blocking=False) for _ in range(query.CONCURRENT)]
    try:
        busy = await http.get(f"{PATH}/runs/{run_id}/results/orders/tables/result")
    finally:
        for _ in filter(None, taken):
            query._RUNNING.release()
    assert busy.status_code == 429 and busy.headers["retry-after"] == "1"
    assert busy.json()["retryable"] is True and "ask again" in busy.json()["detail"]


@pytest.mark.parametrize(
    ("params", "status", "said"),
    [
        ({"where": "id:like:1"}, 422, "like"),
        ({"where": "id"}, 422, "column:op:value"),
        ({"columns": "id,colour"}, 422, "colour"),
        ({"sort": "-colour"}, 422, "colour"),
        ({"limit": "ten"}, 422, "limit=ten"),
        ({"limit": "-5"}, 422, "limit=-5"),
        ({"rows": "tuples"}, 422, "rows is arrays or objects"),
        ({"cursor": "garbage"}, 422, "cursor"),
        ({"cursor": "1.5"}, 422, "cursor"),
    ],
)
async def test_a_bad_page_of_a_real_result_is_refused_naming_what_is_wrong(
    stored: tuple[httpx.AsyncClient, str], params: dict[str, str], status: int, said: str
) -> None:
    http, run_id = stored
    refused = await http.get(f"{PATH}/runs/{run_id}/results/orders/tables/result", params=params)
    assert refused.status_code == status and said in refused.json()["detail"]


async def test_a_value_the_reader_cannot_take_is_a_400_and_an_engine_failure_a_503(
    stored: tuple[httpx.AsyncClient, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    http, run_id = stored
    route = f"{PATH}/runs/{run_id}/results/orders/tables/result"

    def overflow(*args: Any, **kwargs: Any) -> Any:
        raise OverflowError("cursor out of range")

    monkeypatch.setattr(query, "page_of", overflow)
    refused = await http.get(route, params={"cursor": "9" * 30})
    assert refused.status_code == 400 and "cursor out of range" in refused.json()["detail"]

    def failed(*args: Any, **kwargs: Any) -> Any:
        raise query.ENGINE.duckdb.OutOfMemoryException("Out of Memory Error")

    monkeypatch.setattr(query, "page_of", failed)
    unread = await http.get(route)
    assert unread.status_code == 503 and "Out of Memory" in unread.json()["detail"]


async def test_another_users_or_an_unknown_run_or_result_is_not_found(
    stored: tuple[httpx.AsyncClient, str],
) -> None:
    http, run_id = stored
    route = f"{PATH}/runs/{run_id}/results"
    assert (await http.get(f"{route}/orders", headers={"x-user": "u2"})).status_code == 404
    assert (await http.get(f"{PATH}/runs/run_nope/results/orders")).status_code == 404
    assert (await http.get(f"{route}/nothing")).status_code == 404
    assert (await http.get(f"{route}/wide/tables/t999")).status_code == 404


async def test_a_stored_result_is_served_whole_a_part_at_a_time(
    stored: tuple[httpx.AsyncClient, str],
) -> None:
    http, run_id = stored
    route = f"{PATH}/runs/{run_id}/results/orders"
    first = (await http.get(route, params={"limit": "100"})).json()
    assert first == {
        "id": "orders",
        "offset": 0,
        "total": len(ORDERS),
        "text": ORDERS[:100],
        "next": 100,
    }
    rest = (await http.get(route, params={"offset": "100"})).json()
    assert first["text"] + rest["text"] == ORDERS and rest["next"] is None
    refused = await http.get(route, params={"offset": "-1"})
    assert refused.status_code == 400 and "offset=-1" in refused.json()["detail"]


async def test_a_cut_results_event_names_its_call_and_the_route_serves_it_whole() -> None:
    harness = Harness(config=Settings())
    model = PlannedChat([("report", {})])
    agent = harness.wrap(ReAct("You report.", model, tools=[report]), id="reporter")
    async with _served(harness, agent) as http:
        run_id, events = await _ran(http)
        (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
        beside = result["metadata"]["trellis"]
        assert beside["truncated"] is True and beside["result"] == result["toolCallId"]
        assert len(result["content"]) <= PREVIEW_CHARS
        route = f"{PATH}/runs/{run_id}/results/{beside['result']}"
        whole = (await http.get(route)).json()
        assert json.loads(whole["text"]) == REPORT and whole["next"] is None
        assert (await http.get(route, headers={"x-user": "u2"})).status_code == 404
    await harness.aclose()


async def test_a_working_runs_cut_result_is_read_whole_as_the_run_holds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def none_stored(*args: Any) -> None:
        return None

    monkeypatch.setattr(results, "stored", none_stored)
    journal = Journal()
    journal.seen.shown["call_1"] = REPORT
    runtime = SimpleNamespace(tenant="t", replay=SimpleNamespace(journal=journal))
    harness = SimpleNamespace(agents={"a": SimpleNamespace(running={"run_1": runtime})})
    record = SimpleNamespace(tenant_id="t", run_id="run_1", checkpoint=None)
    whole = await shown.whole(harness, record, "call_1")  # type: ignore[arg-type]
    assert whole is not None and json.loads(whole) == REPORT


#: A result past the keep limit (80,000 characters): kept by reference, the model reads a stub.
LEDGER = [{"line": n, "text": "q" * 80} for n in range(1200)]


@tool(side_effects="read")
def ledger() -> list[dict[str, Any]]:
    """The whole ledger."""
    return LEDGER


async def test_a_cut_result_kept_by_reference_is_served_from_the_store_past_the_records_budget() -> (
    None
):
    harness = Harness(config=Settings(history_chars=1000))  # the run's record keeps no result
    model = PlannedChat([("ledger", {})])
    agent = harness.wrap(ReAct("You read ledgers.", model, tools=[ledger]), id="books")
    async with _served(harness, agent) as http:
        run_id, events = await _ran(http)
        (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
        call = result["metadata"]["trellis"]["result"]
        route = f"{PATH}/runs/{run_id}/results/{call}"
        first = (await http.get(route, params={"limit": "1000"})).json()
        assert first["total"] > 80_000 and first["next"] == 1000
        rest = (await http.get(route, params={"offset": "1000"})).json()
        assert json.loads(first["text"] + rest["text"]) == LEDGER
        # read on a worker the run never worked on, from its saved journal: as a paused run is
        record = await harness.runs.get(run_id, tenant=await harness._tenant())
        elsewhere = SimpleNamespace(agents={}, runs=harness.runs)
        whole = await shown.whole(elsewhere, record, call)  # type: ignore[arg-type]
        assert whole is not None and json.loads(whole) == LEDGER
    await harness.aclose()


@tool(side_effects="read")
def note() -> str:
    """The quarter's note."""
    return "the quarter went well " * 200  # past the preview, read whole: no table


async def test_a_kept_results_tables_and_pages_are_read_by_the_call_its_event_names() -> None:
    harness = Harness(config=Settings())
    model = PlannedChat([("ledger", {}), ("note", {})])
    agent = harness.wrap(ReAct("You read ledgers.", model, tools=[ledger, note]), id="books")
    async with _served(harness, agent) as http:
        run_id, events = await _ran(http)
        kept, read = [
            e["metadata"]["trellis"]["result"] for e in events if e["type"] == "TOOL_CALL_RESULT"
        ]
        route = f"{PATH}/runs/{run_id}/results"
        (table,) = (await http.get(f"{route}/{kept}/tables")).json()["tables"]
        assert table["rows"] == len(LEDGER)
        page = await http.get(f"{route}/{kept}/tables/{table['name']}", params={"limit": "2"})
        assert page.json()["rows"] == [[0, "q" * 80], [1, "q" * 80]]
        # read whole by the model, no table: nothing kept to page, the 404 says it has no
        # tables (not that it is gone), and the whole-result route serves it
        refused = await http.get(f"{route}/{read}/tables")
        said = refused.json()["detail"]
        assert refused.status_code == 404 and read in said and "has no tables" in said, said
        assert "no result" not in said and (await http.get(f"{route}/{read}")).status_code == 200
        assert "has no tables" in (await http.get(f"{route}/{read}/tables/result")).text
    await harness.aclose()


async def test_a_page_is_served_of_any_table_not_only_those_the_outline_fits(
    stored: tuple[httpx.AsyncClient, str],
) -> None:
    http, run_id = stored
    route = f"{PATH}/runs/{run_id}/results/wide/tables"
    listed = (await http.get(route)).json()["tables"]
    assert "t299" not in {t["name"] for t in listed}  # past the outline's budget
    page = await http.get(f"{route}/t299")
    assert page.status_code == 200 and page.json()["rows"] == [[299]]


async def test_a_run_with_no_saved_journal_keeps_nothing_to_serve() -> None:
    """A run's record that names no checkpoint (it saved none yet) and that works nowhere here:
    there is no journal to find a result in."""
    harness = Harness(config=Settings())
    async with _served(harness, harness.wrap(echo, id="chat")) as http:
        run_id, _ = await _ran(http)
        record = await harness.runs.get(run_id, tenant=await harness._tenant())
        assert record is not None
        unsaved = record.model_copy(update={"checkpoint": None})
        assert await shown.kept(harness, unsaved, "call_0") is None
    await harness.aclose()


async def test_a_tables_listing_names_each_table_as_the_model_was_told_it_too() -> None:
    """Each table beside its outline name gives the SQL name the model's stub used (``sql``),
    so a screen can name a table either way."""
    harness = Harness(config=Settings())
    model = PlannedChat([("ledger", {})])
    agent = harness.wrap(ReAct("You read ledgers.", model, tools=[ledger]), id="books")
    async with _served(harness, agent) as http:
        run_id, events = await _ran(http)
        (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
        call = result["metadata"]["trellis"]["result"]
        (table,) = (await http.get(f"{PATH}/runs/{run_id}/results/{call}/tables")).json()["tables"]
        assert (table["name"], table["sql"]) == ("result", "ledger")
    await harness.aclose()


async def test_a_table_is_paged_by_the_name_a_binding_takes_its_sql_name_too() -> None:
    """H21: a binding takes a table by the SQL name the model was told (``ledger``) as by its
    outline's (``result``); the page route takes it the same way, through the same names."""
    harness = Harness(config=Settings())
    model = PlannedChat([("ledger", {})])
    agent = harness.wrap(ReAct("You read ledgers.", model, tools=[ledger]), id="books")
    async with _served(harness, agent) as http:
        run_id, events = await _ran(http)
        (result,) = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
        route = f"{PATH}/runs/{run_id}/results/{result['metadata']['trellis']['result']}/tables"
        by_sql = await http.get(f"{route}/ledger", params={"limit": "2"})
        by_outline = await http.get(f"{route}/result", params={"limit": "2"})
        assert by_sql.status_code == 200, by_sql.text
        assert by_sql.json()["rows"] == by_outline.json()["rows"]
        refused = await http.get(f"{route}/nope")
        assert refused.status_code == 404 and "ledger" in refused.json()["detail"]
    await harness.aclose()


@tool(side_effects="read")
def ledger_page(page: int) -> list[dict[str, Any]]:
    """One page of the ledger, its rows marked with the page number."""
    return [{**row, "page": page} for row in LEDGER]


async def test_a_second_result_of_one_tool_is_paged_by_the_numbered_name_it_was_told() -> None:
    """H21: an ended run's second ``ledger_page`` result was told as ``ledger_page_2``, as
    ``query.tables`` numbers it; the page route takes that name, not the first result's."""
    harness = Harness(config=Settings())
    model = PlannedChat([("ledger_page", {"page": 1}), ("ledger_page", {"page": 2})])
    agent = harness.wrap(ReAct("You read ledgers.", model, tools=[ledger_page]), id="books")
    async with _served(harness, agent) as http:
        run_id, events = await _ran(http)
        first, second = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
        refs = [e["metadata"]["trellis"]["result"] for e in (first, second)]
        route = f"{PATH}/runs/{run_id}/results/{{}}/tables/{{}}"
        assert (await http.get(route.format(refs[1], "ledger_page_2"))).status_code == 200
        assert (await http.get(route.format(refs[0], "ledger_page"))).status_code == 200
        assert (await http.get(route.format(refs[1], "ledger_page"))).status_code == 404
    await harness.aclose()


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("elsewhere", [False, True])
async def test_a_cut_result_is_served_by_its_call_after_the_run_paused_and_resumed(
    deep: bool, elsewhere: bool
) -> None:
    """H22: a large result cut on the stream, then the run waits on a question and is resumed
    (here, or by a second Harness sharing the run store): its whole text is served by the call
    that returned it — on Deep Agents' files too, where the framework kept it, not the harness
    (``Journal.keep_cut``). A cut result kept for this route alone is still no page of the
    tables route (``test_a_kept_results_tables_and_pages_are_read_by_the_call_its_event_names``)."""
    from trellis.harness.sandbox import default_files

    def made(h: Harness) -> Any:
        model = PlannedChat([("ledger", {}), ("ask_user", {"question": "Which pool?"})])
        extra = {"backend": default_files()} if deep else {}
        return h.wrap(ReAct("You read ledgers.", model, tools=[ledger], **extra), id="books")

    first = Harness(config=Settings())
    async with _served(first, made(first)) as http:
        _, events = await _ran(http)
    (asked,) = events[-1]["outcome"]["interrupts"]
    second = Harness(config=Settings(), runs=first.runs) if elsewhere else first
    async with _served(second, made(second) if elsewhere else first.agents["books"]) as http:
        body = {"threadId": "t1", "messages": [],
                "resume": [{"interruptId": asked["id"], "payload": "WA1"}]}  # fmt: skip
        events += [e for _, e in decode((await http.post(f"{PATH}/run", json=body)).text)]
        assert events[-1]["outcome"]["type"] == "success", events[-1]
        run_id = events[-1]["runId"]
        cut = next(e for e in events if e["type"] == "TOOL_CALL_RESULT")  # the ledger's
        call = cut["metadata"]["trellis"]["result"]
        whole = await http.get(f"{PATH}/runs/{run_id}/results/{call}")
    assert whole.status_code == 200, whole.text
    assert json.loads(whole.json()["text"]) == LEDGER
    for h in {first, second}:
        await h.aclose()


async def test_a_cut_whole_not_stored_yet_is_served_as_the_run_holds_it() -> None:
    """While the run works here, a cut result's whole kept for the results route is not stored
    yet (``Journal.keep_cut``: as the run saves): the route serves it as the run holds it."""
    journal = Journal()
    journal.cut_refs["call_1"] = "abc"
    journal.keep_cut(f"{results.PREFIX}/abc", "the whole")
    journal.seen.shown["call_1"] = "the whole"
    record = SimpleNamespace(tenant_id="t", run_id="r")
    assert (
        await shown._unstored(cast(Any, None), cast(Any, record), journal, "call_1") == "the whole"
    )


#: A presigned link (S3's shape): its access key id is a credential the record masks.
SIGNED = (
    "https://bucket.s3.amazonaws.com/report.csv?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20261216%2Fus-east-1%2Fs3%2Faws4_request"
    "&X-Amz-Expires=300&X-Amz-Signature=" + "a1" * 32
)
#: A small result, no table (read whole by the model, kept nowhere, cut on the stream): its
#: link, then a note long enough for the stream's preview to cut it.
LINKED = {"link": SIGNED, "note": "w" * 3_000}


@pytest.mark.parametrize("when", ["working", "ended", "elsewhere"])
async def test_the_whole_of_a_cut_result_keeps_its_signed_link_as_the_tool_returned_it(
    when: str,
) -> None:
    """D-1: the expand route serves a cut result's whole as the tool returned it — a signed
    link's credential intact, so the link works — while the run works, after it, and on
    another Harness: not the record's masked copy (``trail.py``), which stays masked."""
    held, holding = asyncio.Event(), asyncio.Event()

    @tool(side_effects="read")
    def linked() -> dict[str, Any]:
        """The report's link and its rows."""
        return LINKED

    @tool(side_effects="read")
    async def wait() -> str:
        """Wait a moment."""
        holding.set()
        await held.wait()
        return "waited"

    plan = [("linked", {}), *([("wait", {})] if when == "working" else [])]
    whole: httpx.Response | None = None
    first = Harness(config=Settings())
    agent = first.wrap(ReAct("You fetch.", PlannedChat(plan), tools=[linked, wait]), id="books")
    async with _served(first, agent) as http:
        running = asyncio.create_task(_ran(http))
        if when == "working":
            await asyncio.wait_for(holding.wait(), 30)
            (run_id,) = [s.run_id async for s in first.runs.iterate(agent_id="books")]
            call = "call_1"
            whole = await http.get(f"{PATH}/runs/{run_id}/results/{call}")
            held.set()
        run_id, events = await running
        cut = next(e for e in events if e["type"] == "TOOL_CALL_RESULT")
        assert cut["metadata"]["trellis"].get("truncated"), cut
        call = cut["metadata"]["trellis"]["result"]
        if when == "ended":
            whole = await http.get(f"{PATH}/runs/{run_id}/results/{call}")
    if when == "elsewhere":
        second = Harness(config=Settings(), runs=first.runs)
        async with _served(second, second.wrap(echo, id="books")) as http:
            whole = await http.get(f"{PATH}/runs/{run_id}/results/{call}")
        await second.aclose()
    await first.aclose()
    assert whole is not None and whole.status_code == 200, whole
    assert json.loads(whole.json()["text"])["link"] == SIGNED
