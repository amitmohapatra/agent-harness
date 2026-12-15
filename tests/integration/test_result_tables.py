"""A run's stored results paged over the chat surface: ``GET {path}/runs/{run_id}/results/{ref}
/tables`` and ``.../tables/{table}``, for the run's own user only (the stored-result readers
stood in for: ``tests/support/shown.py``)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.shown import Stored
from trellis import Harness, Runtime, Settings
from trellis.harness.agui.sse import decode
from trellis.harness.tools.query import ROWS

PATH = "/chat"
ORDERS = [{"id": n, "region": "EU" if n % 2 else "US", "total": n * 10} for n in range(300)]


async def echo(input: Any, agent: Runtime) -> str:
    return f"echo {input}"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    harness = Harness(config=Settings())
    app = FastAPI()

    def user_of(request: Request) -> str:
        return request.headers.get("x-user", "")

    harness.wrap(echo, id="chat").serve_chat(app, path=PATH, identity=user_of)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        yield http
    await harness.aclose()


@pytest.fixture
async def run_id(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch) -> str:
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "hi"}]}
    response = await client.post(f"{PATH}/run", json=body)
    ran = str(decode(response.text)[-1][1]["runId"])
    Stored(ran, {"r1": {"orders": ORDERS}}).install(monkeypatch)
    return ran


async def test_the_runs_user_lists_and_pages_its_tables(
    client: httpx.AsyncClient, run_id: str
) -> None:
    listed = await client.get(f"{PATH}/runs/{run_id}/results/r1/tables")
    assert listed.status_code == 200
    (table,) = listed.json()["tables"]
    assert (table["name"], table["rows"]) == ("orders", 300)
    asked = {
        "columns": "id,total",
        "where": ["region:eq:EU", "total:ge:100"],
        "sort": "-total",
        "limit": "3",
    }
    page = await client.get(f"{PATH}/runs/{run_id}/results/r1/tables/orders", params=asked)
    assert page.status_code == 200, page.text
    first = page.json()
    assert first["columns"] == ["id", "total"]
    assert first["rows"] == [[299, 2990], [297, 2970], [295, 2950]]
    assert first["total"] == 145 and first["next"]
    again = await client.get(
        f"{PATH}/runs/{run_id}/results/r1/tables/orders",
        params={**asked, "cursor": first["next"]},
    )
    assert again.json()["rows"] == [[293, 2930], [291, 2910], [289, 2890]]


async def test_search_group_and_sum_reach_the_reader(
    client: httpx.AsyncClient, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def page_of(text: Any, table: str, **asked: Any) -> dict[str, Any]:
        seen.update(asked)
        return {"columns": [], "rows": [], "total": 0, "next": None}

    from trellis.harness.tools import query

    monkeypatch.setattr(query, "page_of", page_of, raising=False)
    params = {"search": "EU", "group": "region", "sum": "total"}
    answered = await client.get(f"{PATH}/runs/{run_id}/results/r1/tables/orders", params=params)
    assert answered.status_code == 200
    assert (seen["search"], seen["group"], seen["sums"]) == ("EU", ["region"], ["total"])
    assert (seen["columns"], seen["where"], seen["sort"], seen["cursor"]) == (None, [], [], None)


async def test_a_page_is_capped(client: httpx.AsyncClient, run_id: str) -> None:
    page = await client.get(
        f"{PATH}/runs/{run_id}/results/r1/tables/orders", params={"limit": "100000"}
    )
    assert len(page.json()["rows"]) == ROWS


async def test_another_user_or_an_unknown_result_or_table_is_not_found(
    client: httpx.AsyncClient, run_id: str
) -> None:
    route = f"{PATH}/runs/{run_id}/results/r1/tables"
    assert (await client.get(route, headers={"x-user": "u2"})).status_code == 404
    assert (await client.get(f"{route}/orders", headers={"x-user": "u2"})).status_code == 404
    assert (await client.get(f"{PATH}/runs/{run_id}/results/r9/tables")).status_code == 404
    assert (await client.get(f"{PATH}/runs/run_nope/results/r1/tables")).status_code == 404
    unknown = await client.get(f"{route}/customers")
    assert unknown.status_code == 404 and "customers" in unknown.text


@pytest.mark.parametrize(
    ("params", "said"),
    [
        ({"where": "total:like:1"}, "like"),
        ({"where": "total"}, "column:op:value"),
        ({"columns": "id,colour"}, "colour"),
        ({"sort": "-colour"}, "colour"),
    ],
)
async def test_a_bad_page_is_refused_naming_what_is_wrong(
    client: httpx.AsyncClient, run_id: str, params: dict[str, str], said: str
) -> None:
    refused = await client.get(f"{PATH}/runs/{run_id}/results/r1/tables/orders", params=params)
    assert refused.status_code == 422 and said in refused.text


async def test_rows_may_come_as_objects(client: httpx.AsyncClient, run_id: str) -> None:
    route = f"{PATH}/runs/{run_id}/results/r1/tables/orders"
    page = await client.get(route, params={"columns": "id,total", "limit": "2", "rows": "objects"})
    assert page.json()["rows"] == [{"id": 0, "total": 0}, {"id": 1, "total": 10}]
    refused = await client.get(route, params={"rows": "tuples"})
    assert refused.status_code == 422 and "rows is arrays or objects" in refused.text
