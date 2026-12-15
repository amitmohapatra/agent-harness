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
    result = build()
    held = result["data"]["iris"]["plans"]
    for pid in list(held)[plans:]:
        del held[pid]
    text = json.dumps(result)
    assert "rows" in query.table_names(text)
    page = query.page_of(text, "rows", limit=200)
    assert page["total"] == plans * 2 * 2 * 2 * 3
    assert page["columns"][:3] == ["parent", "style", "colour"]
    assert {row[0] for row in page["rows"]} == {p for p, _, _ in PLANS[:plans]}


def test_one_plans_rows_are_a_table_too() -> None:
    """One plan is no map (an object of one entry): its rows are a table as any array of
    objects in an object is, every one of them."""
    result = build()
    held = result["data"]["iris"]["plans"]
    for pid in list(held)[1:]:
        del held[pid]
    assert query.page_of(json.dumps(result), "rows")["total"] == 2 * 2 * 2 * 3


def test_the_owners_tables_are_all_named() -> None:
    names = query.table_names(json.dumps(build()))
    assert {"plans", "rows", "settings", "changes"} <= set(names), names
