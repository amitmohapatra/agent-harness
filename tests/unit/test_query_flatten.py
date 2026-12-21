"""Every table a nested JSON result holds (``tools.query.json_parts``), flattened by DuckDB
from the result's structure: arrays of objects at any depth, maps keyed by id, arrays inside
rows (child tables), arrays of arrays, column-wise data and an object of values — each
queryable by its name, the dotted path where two names clash."""

from __future__ import annotations

import json
import random
import time
import tracemalloc
from collections.abc import Iterator
from typing import Any

import pytest

from tests.unit.test_query import ask, journal  # noqa: F401 - the fixture
from trellis.harness.tools import query

pytestmark = pytest.mark.usefixtures("journal")


def named(text: str) -> dict[str, list[str]]:
    """The tables a result is, by their names, and their columns."""
    found = query.json_parts(text)
    assert found is not None
    return {p.name: p.columns() for p in found}


def test_a_map_keyed_by_id_is_rows_with_its_key() -> None:
    text = json.dumps(
        {"stores": {"878285": {"city": "Pune", "n": 3}, "9": {"city": "Goa", "n": 4}}}
    )
    assert named(text) == {"stores": ["key", "city", "n"]}
    assert ask(text, "SELECT key, n FROM result ORDER BY n") == "key,n\n878285,3\n9,4"


def test_arrays_inside_rows_are_child_tables_with_their_parent() -> None:
    text = json.dumps(
        {"orders": [{"id": "A", "items": [{"q": 2}, {"q": 3}]}, {"id": "B", "items": [{"q": 5}]}]}
    )
    assert named(text) == {"orders": ["row", "id", "items"], "items": ["parent", "q"]}
    sql = "SELECT parent, sum(q) q FROM result_items GROUP BY parent ORDER BY parent"
    assert ask(text, sql) == "parent,q\n1,5\n2,5"


def test_a_child_joins_its_parent_on_the_row_the_parent_shows() -> None:
    """A table with child tables shows the ``row`` its children's ``parent`` names: a join on
    it pairs each item with its order, at any depth (a line's row is its own in its table, so
    a part names one line), and the note says what ``parent`` is."""
    orders = [
        {"id": f"ORD-{n}", "lines": [{"sku": f"S{n}{m}", "parts": [{"q": n}]} for m in range(2)]}
        for n in range(1, 4)
    ]
    text = json.dumps(orders)
    found = named(text)
    assert found["result"] == ["row", "id", "lines"]
    assert found["lines"] == ["parent", "row", "sku", "parts"] and found["parts"] == ["parent", "q"]
    sql = (
        "SELECT o.id, count(*) n, sum(p.q) q FROM result o JOIN result_lines l ON l.parent = o.row "
        "JOIN result_parts p ON p.parent = l.row GROUP BY o.id ORDER BY o.id"
    )
    assert ask(text, sql) == "id,n,q\nORD-1,2,2\nORD-2,2,4\nORD-3,2,6"
    said = query.also(text, "result")
    assert (
        "result_lines (columns: parent, row, sku, parts); its parent column is the row column of result;"
        in said
    )
    assert "its parent column is the row column of result_lines." in said


def test_a_child_of_a_map_names_its_key() -> None:
    text = json.dumps({"s": {"1": {"lines": [{"v": 1}, {"v": 2}]}, "2": {"lines": [{"v": 4}]}}})
    assert named(text)["lines"] == ["parent", "v"]
    assert ask(text, "SELECT parent, sum(v) v FROM result_lines GROUP BY 1 ORDER BY 1") == (
        "parent,v\n1,3\n2,4"
    )


@pytest.mark.parametrize(
    ("rows", "columns", "first"),
    [
        ([["sku", "q"], ["a", 1], ["b", 2]], ["sku", "q"], "a,1"),
        ([[1, 2.5], [3, 4.5]], ["c1", "c2"], "1,2.5"),
    ],
    ids=["header", "positional"],
)
def test_arrays_of_arrays_are_rows(rows: list[Any], columns: list[str], first: str) -> None:
    text = json.dumps({"grid": rows})
    assert named(text) == {"grid": columns}
    assert ask(text, "SELECT * FROM result LIMIT 1") == f"{','.join(columns)}\n{first}"


def test_column_wise_data_is_a_row_an_index() -> None:
    text = json.dumps({"series": {"week": [1, 2, 3], "sales": ["10.50", "2.25", "1.00"]}})
    assert named(text) == {"series": ["week", "sales"]}
    assert ask(text, "SELECT count(*) n, sum(sales) s FROM result") == "n,s\n3,13.75"


def test_an_object_of_values_is_one_row() -> None:
    text = json.dumps({"kpis": {"sell_through": 0.42, "stores": 12}, "x": {"rows": [{"a": 1}]}})
    assert named(text) == {"rows": ["a"], "kpis": ["sell_through", "stores"]}
    assert ask(text, "SELECT stores FROM result_kpis") == "stores\n12"


def test_two_arrays_of_one_name_at_different_paths_are_both_tables() -> None:
    text = json.dumps({"a": {"rows": [{"v": 1}]}, "b": {"rows": [{"v": 2}, {"v": 3}]}})
    assert list(named(text)) == ["a.rows", "rows"]  # the second's name, as it always was
    sql = "SELECT (SELECT sum(v) FROM result) a, (SELECT sum(v) FROM result_rows) b"
    assert ask(text, sql) == "a,b\n1,5"


def test_values_keep_their_types() -> None:
    """Codes with a leading zero and ids past 64 bits stay text; money is exact; unicode
    is kept."""
    text = json.dumps(
        {
            "m": {
                "1": {"code": "007", "id": 2**70, "amt": "12.50", "city": "Zürich"},
                "2": {"code": "010", "id": 2**70 + 1, "amt": "1.25", "city": "東京"},
            }
        },
        ensure_ascii=False,
    )
    sql = "SELECT any_value(typeof(code)) c, any_value(typeof(id)) i, sum(amt) a, string_agg(city, '|') t FROM result"
    assert ask(text, sql) == "c,i,a,t\nVARCHAR,VARCHAR,13.75,Zürich|東京"


# --------------------------------------------------------------------------- at size
def big(target: int, seed: int = 7) -> str:
    """A nested JSON result of about ``target`` characters: 8+ levels deep, every shape a
    table (rows with child rows and grandchildren, a map keyed by id, arrays of arrays,
    column-wise data, an object of values, two arrays of one name), mixed values (money and
    percentages as text, codes with leading zeros, ids past 64 bits, unicode)."""
    rng = random.Random(seed)

    def chunks() -> Iterator[str]:
        yield '{"data": {"l2": {"l3": {"l4": {"l5": {"l6": {"l7": {"kpis": '
        yield json.dumps({"total": "1,234.50", "share": "12.5%", "n": 3})
        yield ', "grid": [["sku", "q"], ["a", 1], ["b", 2]]'
        yield ', "series": ' + json.dumps(
            {"w": list(range(50)), "v": [str(i / 4) for i in range(50)]}
        )
        yield ', "a": {"rows": [{"v": 1}]}, "b": {"rows": [{"v": 2}]}'
        yield ', "stores": {'
        yield ", ".join(
            f'"{878000 + n}": '
            + json.dumps({"city": rng.choice(["Pune", "Zürich", "東京"]), "n": n})
            for n in range(200)
        )
        yield '}, "plan": ['
        size, first = 0, True
        while size < target:
            row = {
                "id": 2**70 + rng.randrange(10**6),
                "code": f"{rng.randrange(1000):05d}",
                "amt": f"{rng.randrange(10**5) / 100:.2f}",
                "pct": f"{rng.randrange(100)}%",
                "ok": rng.random() < 0.5,
                "name": rng.choice(["ä", "名", "x"]) * 3,
                "sizes": [
                    {"size": s, "q": rng.randrange(9), "stores": [{"s": rng.randrange(99)}]}
                    for s in ("S", "M", "L")
                ],
            }
            line = ("" if first else ", ") + json.dumps(row, ensure_ascii=False)
            first = False
            size += len(line)
            yield line
        yield "]}}}}}}}}"

    return "".join(chunks())


def test_a_ten_megabyte_nested_result_is_every_table_it_holds() -> None:
    text = big(10 * 2**20)
    tracemalloc.start()
    began = time.monotonic()
    said = ask(text, "SELECT count(*) n, sum(amt) a FROM result")
    took = time.monotonic() - began
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"\n10 MB flatten+type: {took:.2f} s, Python peak {peak / 2**20:.0f} MB")  # measured
    assert took < query.LOAD_SECONDS
    assert said.startswith("n,a\n")
    tables = named(text)
    path = "data.l2.l3.l4.l5.l6.l7"
    assert set(tables) == {
        "plan",
        "kpis",
        "grid",
        "series",
        f"{path}.a.rows",
        f"{path}.b.rows",
        "sizes",
        f"{path}.stores",
        f"{path}.plan.sizes.stores",
    }, tables
    for name in tables:
        if name == "plan":
            continue
        table = query.part("result", name)
        assert ask(text, f"SELECT count(*) > 0 n FROM {table}") == "n\ntrue", name


def test_parts_whose_views_would_share_a_name_are_each_queried() -> None:
    """``a_rows`` and ``a.rows`` are both the view ``result_a_rows``: the first keeps it,
    the second is its table's name only — never a query that fails on them all."""
    held = {
        "x": [{"v": 0}],
        "a_rows": [{"v": 1}],
        "a": {"rows": [{"v": 2}]},
        "b": {"rows": [{"v": 3}]},
    }
    assert ask(json.dumps(held), "SELECT sum(v) v FROM result_a_rows") == "v\n1"


def test_a_deeper_table_of_a_name_leaves_the_shallow_ones_name_as_it_was() -> None:
    """The tables a result had before deeper ones were read keep their names: a deeper
    table of the same last key is named by its path."""
    text = json.dumps(
        {"data": {"rows": [{"v": 1}], "refunds": [{"v": 2}], "x": {"refunds": [{"v": 4}]}}}
    )
    assert list(named(text)) == ["rows", "refunds", "data.x.refunds"]
    sql = "SELECT (SELECT v FROM result_refunds) a, (SELECT v FROM result_data_x_refunds) b"
    assert ask(text, sql) == "a,b\n2,4"


def test_rows_under_a_shallower_config_array_are_a_table_too() -> None:
    """An allocation-shaped result: its config's columns are the shallowest array (its
    ``result``, as before); the rows deeper are a table of their own."""
    rows = [{"store": f"{n:04d}", "qty": n} for n in range(30)]
    text = json.dumps(
        {
            "data": {
                "table_config": {"columns": [{"field": "store"}, {"field": "qty"}]},
                "table_data": {"data": {"row_data": rows}},
            }
        }
    )
    assert ask(text, "SELECT count(*) n FROM result") == "n\n2"
    assert ask(text, "SELECT count(*) n, sum(qty) q FROM result_row_data") == "n,q\n30,435"


@pytest.mark.parametrize(
    ("held", "rows"),
    [
        ({"m": {"7": {"a": 1}, "8": {"a": 2}}}, [["7", 1], ["8", 2]]),
        ({"g": [["a", "b"], [1], [2, 3]]}, [[1, None], [2, 3]]),
        ({"c": {"a": [1, 2], "b": ["x", "y"]}, "tags": ["t"]}, [[1, "x"], [2, "y"]]),
        ({"o": {"a": 1, "b": "x"}}, [[1, "x"]]),
    ],
    ids=["map", "arrays", "columns", "object"],
)
def test_a_tables_rows_are_read_as_its_shape_says(held: dict[str, Any], rows: list[Any]) -> None:
    assert query.rows_of(json.dumps(held))[1] == rows


def test_json_that_holds_no_table_is_none() -> None:
    assert query.json_parts(json.dumps({"a": [1, 2], "b": [[{"x": 1}]]})) is None


@pytest.mark.parametrize("text", ["", "null", "{}", "[]", "[1]"])
def test_an_empty_result_holds_no_table_as_before(text: str) -> None:
    assert query.json_parts(text) is None
    assert query.parts_of(text) == [(None, ["line"])]
