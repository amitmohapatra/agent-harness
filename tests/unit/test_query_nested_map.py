"""The owner's example result (``tests/support/allocation.py``): each plan's allocation rows,
one object deeper than the plans' id-keyed map (``plans.<id>.allocation.rows``), are a table of
their own — every plan's rows, each with its plan's key — whatever the number of plans."""

from __future__ import annotations

import json

import pytest

from tests.support.allocation import PLANS, build
from trellis.harness.tools import query


@pytest.mark.parametrize("plans", [5, 2])
def test_rows_one_object_deeper_than_a_maps_entries_are_one_table(plans: int) -> None:
    result = build(2, 2)
    held = result["data"]["iris"]["plans"]
    for pid in list(held)[plans:]:
        del held[pid]
    text = json.dumps(result)
    assert "rows" in query.table_names(text)
    page = query.page_of(text, "rows", limit=200)
    assert page["total"] == plans * 2 * 2 * 3 * 2
    assert page["columns"][:3] == ["parent", "style", "colour"]
    assert {row[0] for row in page["rows"]} == {p for p, _, _ in PLANS[:plans]}


def test_one_plans_rows_are_a_table_too() -> None:
    """One plan is no map (an object of one entry): its rows are a table as any array of
    objects in an object is, every one of them."""
    result = build(2, 2)
    held = result["data"]["iris"]["plans"]
    for pid in list(held)[1:]:
        del held[pid]
    assert query.page_of(json.dumps(result), "rows")["total"] == 2 * 2 * 3 * 2


def test_the_owners_tables_are_all_named() -> None:
    names = query.table_names(json.dumps(build(2, 2)))
    assert {"plans", "rows"} <= set(names), names


@pytest.mark.parametrize("table", ["rows", "result"])
def test_a_page_serves_each_value_as_the_tool_returned_it(table: str) -> None:
    """A numeric-looking string stays a string (leading zeros too), a nested object is JSON,
    not its text; a filter and a sort still read the typed column."""
    if table == "rows":
        text = json.dumps(build(2, 2))
        first = build(2, 2)["data"]["iris"]["plans"]["base"]["allocation"]["rows"][0]
    else:
        rows = [{"code": "007", "style": "994200", "n": 3, "why": {"a": 1}, "tags": ["x"]}]
        text = json.dumps(rows + [{**rows[0], "n": 1, "code": "010"}] * 5)
        first = rows[0]
    page = query.page_of(text, table, limit=1)
    served = dict(zip(page["columns"], page["rows"][0], strict=True))
    for key, value in first.items():
        assert served[key] == value and type(served[key]) is type(value), (key, served[key])
    if table == "result":
        assert query.page_of(text, table, where=[("n", "gt", "2")])["total"] == 1
        assert query.page_of(text, table, sort=[("n", False)], limit=1)["rows"][0][2] == 1


def test_a_grandchild_page_names_its_parents_place() -> None:
    """``orders`` > ``lines`` > ``parts``: a part's ``parent`` is its line's own ``row`` (its
    order's row, a dot and its place among the order's lines), one line's of the table."""
    orders = [
        {"id": n, "lines": [{"sku": f"S{n}{m}", "parts": [{"p": f"0{m}"}]} for m in range(2)]}
        for n in range(6)
    ]
    text = json.dumps(orders)
    page = query.page_of(text, "parts", limit=4)
    assert page["rows"] == [["1.1", "00"], ["1.2", "01"], ["2.1", "00"], ["2.2", "01"]], page
