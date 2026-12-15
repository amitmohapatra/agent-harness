"""Corner cases of a stored result as a screen reads it, through the chat surface's routes over
the harness's own readers (no stand-in): every value shape a tool returns is a table the
routes list and page (or one ``line`` table, never a 500); names that look like the harness's
own columns, SQL or path tricks stay names; a forged cursor, an injected filter or a value
the engine cannot read is a 4xx or a 503 naming it; and a data value that looks like a marker
(``{{ }}``, ``trellis/rows``, ``trellis/view``) comes back as the data it is.

Cases are the review's inventory (``R-``, ``G-``, ``S-`` ids); a case the harness does not meet
yet is a strict xfail naming its finding."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from trellis import Harness, Runtime, Settings
from trellis.harness.agui.sse import decode
from trellis.harness.tools import query, results

PATH = "/chat"


def _deep(depth: int) -> str:
    text = '{"v":1}'
    for _ in range(depth):
        text = '{"a":' + text + "}"
    return text


#: name -> (the tool's text, the tables the routes list: (name, rows, columns), the first
#: table's first page). Each was probed against the review's expectation (``R-`` id).
SHAPES: dict[str, tuple[str, list[tuple[str, int, list[str]]], list[list[Any]]]] = {
    # R-01..R-07, R-11: what holds no table is one ``line`` table, never a crash
    "null": ("null", [("result", 1, ["line"])], [["null"]]),
    "empty_string": ("", [("result", 0, ["line"])], []),
    "empty_object": ("{}", [("result", 1, ["line"])], [["{}"]]),
    "empty_array": ("[]", [("result", 1, ["line"])], [["[]"]]),
    "scalar": ("42", [("result", 1, ["line"])], [[42]]),
    "scalar_string": ('"hi"', [("result", 1, ["line"])], [['"hi"']]),
    "json_in_a_string": (json.dumps(json.dumps([{"a": 1}])), [("result", 1, ["line"])],
                         [[json.dumps(json.dumps([{"a": 1}]))]]),
    "top_level_scalars": ("[1,2,3]", [("result", 1, ["line"])], [["[1,2,3]"]]),
    "arrays_of_empty_arrays": ("[[],[]]", [("result", 1, ["line"])], [["[[],[]]"]]),
    "arrays_of_arrays_of_arrays": ("[[[1,2],[3]],[[4]]]", [("result", 1, ["line"])],
                                   [["[[[1,2],[3]],[[4]]]"]]),
    "non_json_text": ("hello world\nline two", [("result", 2, ["line"])],
                      [["hello world"], ["line two"]]),
    # R-06: NDJSON, ragged keys -> the union of columns
    "ndjson": ('{"a":1}\n{"a":2,"b":3}\n', [("result", 2, ["a", "b"])], [[1, None], [2, 3]]),
    # R-12: arrays of arrays with a header row, and without one
    "arrays_with_header": (json.dumps([["name", "qty"], ["a", 1], ["b", 2]]),
                           [("result", 2, ["name", "qty"])], [["a", 1], ["b", 2]]),
    "arrays_all_text": (json.dumps([["name", "qty"], ["a", "1"]]), [("result", 2, ["c1", "c2"])],
                        [["name", "qty"], ["a", "1"]]),
    # R-13: ragged rows of objects, padded with null
    "ragged_rows": (json.dumps([{"a": 1}, {"b": 2}, {"a": 3, "c": [1, 2]}]),
                    [("result", 3, ["a", "b", "c"])], [[1, None, None], [None, 2, None]]),
    # R-15: a number past 64 bits keeps its digits
    "huge_number": (json.dumps([{"a": 123456789012345678901234567890}, {"a": 1}]),
                    [("result", 2, ["a"])], [[123456789012345678901234567890], [1]]),
    # R-16: duplicate keys, the last one wins
    "duplicate_keys": ('[{"a":1,"a":2},{"a":3}]', [("result", 2, ["a"])], [[2], [3]]),
    # R-22: mixed types in one column, each served as the tool gave it, nothing lost
    "mixed_types": (json.dumps([{"a": 1}, {"a": "x"}, {"a": None}, {"a": {"n": 1}}]),
                    [("result", 4, ["a"])], [[1], ["x"]]),
    # R-24, R-25: dates and base64 stay text
    "dates": (json.dumps([{"d": "2024-01-02", "t": "2024-01-02T03:04:05Z"}]),
              [("result", 1, ["d", "t"])], [["2024-01-02", "2024-01-02T03:04:05Z"]]),
    "base64": (json.dumps([{"blob": "QUJD" * 1000}]), [("result", 1, ["blob"])],
               [["QUJD" * 1000]]),
    # R-17: keys with dots, slashes, quotes, empty, a SQL keyword, unicode, harness names
    "awkward_keys": (json.dumps([{"a.b": 1, "c/d": 2, 'e"f': 3, "g'h": 4, "": 5, "select": 6,
                                  "ü": 7, "rowid": 9, "parent": 10, "key": 11}]),
                     [("result", 1, ["a_b", "c_d", "e_f", "g_h", "c5", "select", "ü", "rowid",
                                     "parent", "key"])],
                     [[1, 2, 3, 4, 5, 6, 7, 9, 10, 11]]),
    # R-20: a child whose own field is named ``parent`` keeps the harness's ``parent``
    "child_field_parent": (json.dumps([{"parent": 1, "key": "k", "items": [{"parent": "x",
                                                                           "v": 1}]}]),
                           [("result", 1, ["parent", "key", "items"]),
                            ("items", 1, ["parent", "parent_2", "v"])],
                           [[1, "k", [{"parent": "x", "v": 1}]]]),
    # R-28, R-29, R-30: id-keyed maps of one, a few and many entries are one ``map`` table
    "map_of_one": (json.dumps({"878285": {"a": 1, "b": 2}}),
                   [("result", 1, ["key", "a", "b"])], [["878285", 1, 2]]),
    "map_of_few": (json.dumps({"1": {"a": 1}, "2": {"a": 2}}), [("result", 2, ["key", "a"])],
                   [["1", 1], ["2", 2]]),
    "map_of_many": (json.dumps({f"SKU-{n}": ({"a": n} if n % 2 else {"b": n}) for n in
                                range(300)}),
                    [("result", 300, ["key", "b", "a"])], [["SKU-0", 0, None],
                                                           ["SKU-1", None, 1]]),
    # R-31: column-wise data of equal lengths is rows; unequal falls back to one line
    "columnwise": (json.dumps({"a": [1, 2, 3], "b": ["x", "y", "z"]}),
                   [("result", 3, ["a", "b"])], [[1, "x"], [2, "y"]]),
    "columnwise_unequal": (json.dumps({"a": [1, 2, 3], "b": ["x", "y"]}),
                           [("result", 1, ["line"])], [[json.dumps({"a": [1, 2, 3],
                                                                    "b": ["x", "y"]})]]),
    # R-34, R-35, R-36: names that clash are each a table of its own
    "dotted_names_clash": (json.dumps({"a.b": {"c": [{"x": 1}]}, "a": {"b": {"c": [{"y": 2}]}},
                                       "z": [{"q": 1}]}),
                           [("z", 1, ["q"]), ("a.b.c", 1, ["x"]), ("a.b.c_2", 1, ["y"])],
                           [[1]]),
    "a_key_named_result": (json.dumps({"result": [{"x": 1}], "other": {"result": [{"y": 1}]}}),
                           [("result", 1, ["x"]), ("other.result", 1, ["y"])], [[1]]),
    "child_named_like_a_top_table": (
        json.dumps({"orders": [{"id": 1, "lines": [{"x": 1}]}], "lines": [{"y": 2}]}),
        [("orders", 1, ["id", "lines"]), ("lines", 1, ["y"]),
         ("orders.lines", 1, ["parent", "x"])],
        [[1, [{"x": 1}]]],
    ),
    # R-27: deep nesting finds the deepest table
    "deep_900": (_deep(900), [("a", 1, ["v"])], [[1]]),
    # R-37, R-38: a child null in some rows, a child mixing objects and scalars
    "child_null_in_some_rows": (json.dumps([{"id": 1, "c": [{"v": 1}]}, {"id": 2, "c": None}]),
                                [("result", 2, ["id", "c"]), ("c", 1, ["parent", "v"])],
                                [[1, [{"v": 1}]], [2, None]]),
    # many tables and many columns: every one listed by name
    "many_tables": (json.dumps({f"t{n}": [{"v": n}] for n in range(40)}),
                    [(f"t{n}", 1, ["v"]) for n in range(40)], [[0]]),
    "many_columns": (json.dumps([{f"c{n}": n for n in range(200)}] * 2),
                     [("result", 2, [f"c{n}" for n in range(200)])],
                     [list(range(200)), list(range(200))]),
}  # fmt: skip


@pytest.fixture
async def stored(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[dict[str, Any]]:
    """A run of user ``u1`` whose stored results are ``texts`` (filled by the test), read by
    the real readers; ``http`` asks as ``u1``."""
    harness = Harness(config=Settings())
    texts: dict[str, str] = {}

    async def echo(input: Any, agent: Runtime) -> str:
        return f"echo {input}"

    app = FastAPI()

    def user_of(request: Request) -> str:
        return request.headers.get("x-user", "")

    harness.wrap(echo, id="chat").serve_chat(app, path=PATH, identity=user_of)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://agui", headers={"x-user": "u1"}
    ) as http:
        body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": "go"}]}
        events = [e for _, e in decode((await http.post(f"{PATH}/run", json=body)).text)]
        run_id = str(events[-1]["runId"])

        async def held(harness: Any, tenant: str, run: str, ref: str) -> str | None:
            return texts.get(ref) if run == run_id else None

        monkeypatch.setattr(results, "stored", held)
        yield {"http": http, "run": run_id, "texts": texts}
    await harness.aclose()


def _route(s: dict[str, Any], ref: str = "r", table: str | None = None) -> str:
    base = f"{PATH}/runs/{s['run']}/results/{ref}/tables"
    return base if table is None else f"{base}/{table}"


# --------------------------------------------------------------------------- shape
@pytest.mark.parametrize("name", list(SHAPES))
async def test_every_shape_is_listed_and_paged_through_the_route(
    stored: dict[str, Any], name: str
) -> None:
    text, tables, first = SHAPES[name]
    stored["texts"]["r"] = text
    http = stored["http"]
    listed = await http.get(_route(stored))
    assert listed.status_code == 200, listed.text
    got = [
        (t["name"], t["rows"], [c["name"] for c in t["columns"]]) for t in listed.json()["tables"]
    ]
    assert got and got == tables[: len(got)]  # past the outline's budget, still pageable
    for table, rows, _ in tables:
        page = await http.get(_route(stored, table=table), params={"limit": "2"})
        assert page.status_code == 200, (table, page.text)
        assert page.json()["total"] == rows
    page = (await http.get(_route(stored, table=tables[0][0]), params={"limit": "2"})).json()
    assert page["rows"] == first


async def test_a_users_rowid_column_pages_every_row_once_in_order(stored: dict[str, Any]) -> None:
    """R-21: the page order is the table's, not a column a tool happened to call ``rowid``."""
    stored["texts"]["r"] = json.dumps([{"rowid": None if n % 3 else 1, "v": n} for n in range(60)])
    seen: list[int] = []
    cursor: str | None = None
    while True:
        params = {"limit": "7", **({"cursor": cursor} if cursor else {})}
        page = (await stored["http"].get(_route(stored, table="result"), params=params)).json()
        seen += [row[1] for row in page["rows"]]
        cursor = page["next"]
        if cursor is None:
            break
    assert seen == list(range(60))


async def test_a_nan_is_not_read_as_a_missing_value(stored: dict[str, Any]) -> None:
    stored["texts"]["r"] = '[{"a": NaN, "b": Infinity}, {"a": 1, "b": -Infinity}]'
    page = (await stored["http"].get(_route(stored, table="result"))).json()
    assert page["rows"][0][0] is not None, page


async def test_a_result_nested_2000_deep_is_a_table_or_refused_by_name(
    stored: dict[str, Any],
) -> None:
    stored["texts"]["r"] = _deep(2000)
    listed = await stored["http"].get(_route(stored))
    assert listed.status_code in (200, 422, 503), listed.status_code
    (table,) = listed.json()["tables"]
    page = await stored["http"].get(_route(stored, table=table["name"]))
    assert page.json()["rows"] == [[1]], page.text


async def test_a_cell_nested_past_what_is_walked_is_served_as_typed(
    stored: dict[str, Any],
) -> None:
    """A cell nested 1,200 deep in a result short enough to serve its cells as returned
    (``query._cells``): too deep to walk, it is served as the query typed it — its JSON text —
    and the rest of its row as returned."""
    stored["texts"]["r"] = '[{"id": 1, "deep": ' + _deep(1200) + "}]"
    (table,) = (await stored["http"].get(_route(stored))).json()["tables"]
    page = await stored["http"].get(_route(stored, table=table["name"]))
    assert page.status_code == 200, page.text
    ((ident, deep),) = page.json()["rows"]
    assert ident == 1 and isinstance(deep, str) and deep.startswith('{"a":{"a":'), deep[:20]


async def test_a_value_the_engine_cannot_read_is_a_503_naming_it(stored: dict[str, Any]) -> None:
    """R-26: a lone surrogate (``\\ud800``) that DuckDB's JSON reader rejects: that one result
    is refused, named; the run's other results are read."""
    stored["texts"]["bad"] = '[{"a": "\\ud800"}, {"a": "b"}]'
    stored["texts"]["good"] = json.dumps([{"n": 1}])
    refused = await stored["http"].get(_route(stored, "bad"))
    assert refused.status_code == 503 and "could not be read" in refused.json()["detail"]
    assert (await stored["http"].get(_route(stored, "good", "result"))).json()["rows"] == [[1]]


async def test_served_rows_keep_the_tools_json_types(stored: dict[str, Any]) -> None:
    rows = [
        {"style": "994200", "why": {"min": 1}, "on": True},
        {"style": "7", "why": {}, "on": False},
    ]
    stored["texts"]["r"] = json.dumps(rows)
    page = await stored["http"].get(_route(stored, table="result"), params={"rows": "objects"})
    assert page.json()["rows"] == rows


# --------------------------------------------------------------------------- size
@pytest.mark.parametrize(("limit", "served"), [(199, 199), (200, 200), (201, 200)])
async def test_a_page_holds_at_most_200_rows(
    stored: dict[str, Any], limit: int, served: int
) -> None:
    stored["texts"]["r"] = json.dumps([{"n": n} for n in range(450)])
    page = await stored["http"].get(_route(stored, table="result"), params={"limit": str(limit)})
    assert len(page.json()["rows"]) == served and page.json()["next"] is not None


# --------------------------------------------------------------------------- security
INJECTED = [
    "x' OR '1'='1",
    "1; DROP TABLE result; --",
    "') UNION SELECT * FROM duckdb_tables() --",
    "%",
    "_",
    "{{ref}}",
]


@pytest.mark.parametrize("value", INJECTED)
async def test_an_injected_filter_or_search_value_is_a_value(
    stored: dict[str, Any], value: str
) -> None:
    """G-05, G-06: a value is a parameter, compared as itself — it matches only itself."""
    stored["texts"]["r"] = json.dumps([{"name": value, "n": 1}, {"name": "plain", "n": 2}])
    route = _route(stored, table="result")
    by_where = (await stored["http"].get(route, params={"where": f"name:eq:{value}"})).json()
    by_search = (await stored["http"].get(route, params={"search": value})).json()
    assert by_where["rows"] == [[value, 1]] and by_search["rows"] == [[value, 1]]


@pytest.mark.parametrize(
    "params",
    [
        {"where": "n) OR (1=1:eq:1"},
        {"sort": "n; DROP TABLE result"},
        {"columns": "n,(SELECT 1)"},
        {"group": "n OR 1"},
        {"where": "n:like:%"},
    ],
)
async def test_an_injected_name_or_operator_is_refused(
    stored: dict[str, Any], params: dict[str, str]
) -> None:
    stored["texts"]["r"] = json.dumps([{"n": 1}])
    refused = await stored["http"].get(_route(stored, table="result"), params=params)
    assert refused.status_code == 422, refused.text


@pytest.mark.parametrize(
    "table", ["..%2F..%2Fetc%2Fpasswd", "t0", "result; DROP", "duckdb_tables()"]
)
async def test_a_table_that_is_none_of_the_results_is_not_found(
    stored: dict[str, Any], table: str
) -> None:
    """G-09, S-04: a path, an internal or engine name is no table of the result."""
    stored["texts"]["r"] = json.dumps([{"n": 1}])
    assert (await stored["http"].get(_route(stored, table=table))).status_code == 404


@pytest.mark.parametrize(
    "cursor",
    [
        "garbage",
        "eyJvIjogMS41fQ",
        "eyJvIjogLTF9",
        "eyJvIjogMTAwMDAwMDAwMDAwMDAwMDAwMDAwMDAwMDAwMDB9",
    ],
    ids=["garbage", "float", "negative", "ten_to_the_30"],
)
async def test_a_forged_cursor_is_a_422_never_a_500(stored: dict[str, Any], cursor: str) -> None:
    """G-04: a cursor no page gave."""
    stored["texts"]["r"] = json.dumps([{"n": n} for n in range(5)])
    refused = await stored["http"].get(_route(stored, table="result"), params={"cursor": cursor})
    assert refused.status_code == 422, refused.text


async def test_another_pages_cursor_is_refused(stored: dict[str, Any]) -> None:
    stored["texts"]["r"] = json.dumps([{"n": n} for n in range(5)])
    route = _route(stored, table="result")
    first = (await stored["http"].get(route, params={"limit": "2"})).json()
    other = await stored["http"].get(
        route, params={"limit": "2", "sort": "-n", "cursor": first["next"]}
    )
    assert other.status_code == 422 and "another page's cursor" in other.json()["detail"]


async def test_another_user_or_a_forged_ref_is_not_found(stored: dict[str, Any]) -> None:
    """S-01, S-02: the run's user only, and only a ref the run stored."""
    stored["texts"]["r"] = json.dumps([{"n": 1}])
    http = stored["http"]
    assert (await http.get(_route(stored), headers={"x-user": "u2"})).status_code == 404
    assert (await http.get(_route(stored, table="result"), headers={"x-user": ""})).status_code in (
        401,
        403,
        404,
    )
    for ref in ("nope", "r%2F..%2Fr", "R"):
        assert (await http.get(_route(stored, ref))).status_code == 404, ref


#: Data values that look like the harness's markers: a template's ``{{ }}``, a data reference
#: and a view. Inside a stored result they are data.
MARKERS = [
    "{{row.key}}",
    "{{ref}}",
    json.dumps({"trellis/rows": {"ref": "r", "table": "result"}}),
    json.dumps({"trellis/view": {"component": "x"}}),
]


@pytest.mark.parametrize("value", MARKERS)
async def test_a_data_value_that_looks_like_a_marker_is_served_as_the_data_it_is(
    stored: dict[str, Any], value: str
) -> None:
    stored["texts"]["r"] = json.dumps([{"note": value, "n": 1}])
    page = (
        await stored["http"].get(_route(stored, table="result"), params={"rows": "objects"})
    ).json()
    assert page["rows"] == [{"note": value, "n": 1}]


# --------------------------------------------------------------------------- findings (low)
async def test_a_sum_without_a_group_is_refused(stored: dict[str, Any]) -> None:
    stored["texts"]["r"] = json.dumps([{"n": 1}, {"n": 2}])
    refused = await stored["http"].get(_route(stored, table="result"), params={"sum": "n"})
    assert refused.status_code == 422, refused.json()


async def test_a_non_number_compared_with_a_number_column_is_refused(
    stored: dict[str, Any],
) -> None:
    stored["texts"]["r"] = json.dumps([{"n": 1}, {"n": 2}])
    refused = await stored["http"].get(_route(stored, table="result"), params={"where": "n:gt:abc"})
    assert refused.status_code == 422, refused.json()


def test_the_page_cap_is_query_results() -> None:
    """The route's cap and ``query_result``'s are one number."""
    assert query.ROWS == 200
