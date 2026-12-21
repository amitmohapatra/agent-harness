"""A stored result's outline for the model (``tools.query.outline_of``) and its tables' pages
for a screen (``tools.query.page_of``): sorted, filtered, searched, grouped, drilled down by
a parent key, capped and paged by a stable cursor; anything unknown a ``views.BadPage``."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from tests.unit.test_query import journal  # noqa: F401 - the fixture
from tests.unit.test_query_flatten import big
from trellis.harness import runtime as runtime_module
from trellis.harness import views
from trellis.harness.chats import tokens
from trellis.harness.tools import query, results

SMALL = json.dumps(
    {
        "kpis": {"sell_through": "0.42", "stores": 12},
        "plan": [
            {"style": "S1", "amt": "10.50", "lines": [{"q": 1}, {"q": 2}]},
            {"style": "S2", "amt": "2.25", "lines": [{"q": 5}]},
        ],
    }
)


def test_a_small_results_outline_is_every_table_with_typed_columns_and_samples() -> None:
    outline = query.outline_of("r1", SMALL)
    assert outline["ref"] == "r1" and outline["bytes"] == len(SMALL)
    assert not outline["truncated"]
    plan, kpis, lines = outline["tables"]
    assert plan == {
        "name": "plan",
        "path": "plan",
        "rows": 2,
        "columns": [  # its own row first: the one its child table's parent names
            {"name": "row", "type": "integer"},
            {"name": "style", "type": "text"},
            {"name": "amt", "type": "decimal"},
            {"name": "lines", "type": "text"},
        ],
        "sample": [[1, "S1", 10.5, '[{"q":1},{"q":2}]'], [2, "S2", 2.25, '[{"q":5}]']],
        "parent": None,
        "key": None,
    }
    assert kpis["columns"] == [
        {"name": "sell_through", "type": "decimal"},
        {"name": "stores", "type": "integer"},
    ]
    assert (lines["name"], lines["parent"], lines["key"], lines["rows"]) == (
        "lines",
        "plan",
        "parent",
        3,
    )


def test_csv_is_its_table_and_what_is_no_table_is_refused() -> None:
    outline = query.outline_of("r2", "a,b\n1,x\n2,y\n")
    assert [(t["name"], t["rows"]) for t in outline["tables"]] == [("result", 2)]
    with pytest.raises(views.BadPage, match="PDF"):
        query.outline_of("r3", "%PDF-1.7\n" + "x" * 100)


def test_a_ten_megabyte_results_outline_fits_its_budget() -> None:
    text = big(10 * 2**20)
    began = time.monotonic()
    outline = query.outline_of("big", text)
    took = time.monotonic() - began
    size = tokens(json.dumps(outline, ensure_ascii=False))
    print(f"\n10 MB outline: {took:.2f} s, {size} tokens")  # measured
    assert size <= query.OUTLINE_TOKENS
    assert len(outline["tables"]) == 9 or outline["truncated"]
    tight = query.outline_of("big", text, budget_tokens=300)
    assert tight["truncated"] and tokens(json.dumps(tight, ensure_ascii=False)) <= 300


ROWS = [
    {"style": f"S{s}", "colour": f"C{c}", "size": z, "store": f"{t:04d}", "qty": s + c + t}
    for s in range(7)
    for c in range(4)
    for z in ("S", "M", "L")
    for t in range(20)
]
TREE = json.dumps({"rows": ROWS})


def test_a_hierarchy_drills_down_a_level_at_a_time_with_its_sums() -> None:
    assert len(ROWS) == 1680
    top = query.page_of(TREE, "rows", group=["style"], sums=["qty"], sort=[("style", False)])
    assert top["columns"] == ["style", "qty"] and top["total"] == 7
    assert top["rows"][0] == ["S0", sum(r["qty"] for r in ROWS if r["style"] == "S0")]
    colours = query.page_of(
        TREE, "rows", where=[("style", "eq", "S1")], group=["colour"], sums=["qty"]
    )
    assert colours["total"] == 4
    assert colours["rows"][2] == [
        "C2",
        sum(r["qty"] for r in ROWS if r["style"] == "S1" and r["colour"] == "C2"),
    ]
    stores = query.page_of(
        TREE,
        "rows",
        where=[("style", "eq", "S1"), ("colour", "eq", "C2"), ("size", "eq", "M")],
        sort=[("qty", True)],
        limit=5,
    )
    assert stores["total"] == 20 and [r[3] for r in stores["rows"]] == [
        "0019",
        "0018",
        "0017",
        "0016",
        "0015",
    ]


def test_pages_filter_search_cap_and_follow_a_stable_cursor() -> None:
    first = query.page_of(TREE, "rows", columns=["store", "qty"], where=[("qty", "ge", "20")])
    assert first["total"] == sum(r["qty"] >= 20 for r in ROWS)
    assert len(first["rows"]) == 50 and first["next"] is not None
    again = query.page_of(TREE, "rows", columns=["store", "qty"], where=[("qty", "ge", "20")])
    assert again == first
    second = query.page_of(
        TREE, "rows", columns=["store", "qty"], where=[("qty", "ge", "20")], cursor=first["next"]
    )
    assert second["rows"][0] != first["rows"][0]
    assert query.page_of(TREE, "rows", limit=10**6)["rows"].__len__() == query.ROWS
    found = query.page_of(TREE, "rows", search="0007", where=[("style", "contains", "s6")])
    assert found["total"] == 12
    last = query.page_of(TREE, "rows", where=[("style", "ne", "S0")], limit=1, cursor=None)
    assert last["total"] == 1440


@pytest.mark.parametrize(
    ("asked", "said"),
    [
        ({"table": "nope"}, "no table 'nope'"),
        ({"columns": ["nope"]}, "no column 'nope' in rows"),
        ({"where": [("qty", "like", "1")]}, "no operator 'like'"),
        ({"group": ["style"], "sums": ["store"]}, "'store' of rows is text"),
        ({"cursor": "garbage"}, "no page has the cursor"),
    ],
)
def test_what_a_page_cannot_be_is_named(asked: dict[str, object], said: str) -> None:
    table = str(asked.pop("table", "rows"))
    with pytest.raises(views.BadPage, match=said):
        query.page_of(TREE, table, **asked)  # type: ignore[arg-type]


def test_a_page_of_a_ten_megabyte_result() -> None:
    text = big(10 * 2**20)
    query.outline_of("big", text)  # typed once
    began = time.monotonic()
    page = query.page_of(text, "plan", sort=[("amt", True)], limit=50)
    took = time.monotonic() - began
    grouped = query.page_of(text, "sizes", group=["size"], sums=["q"])
    print(f"\n10 MB first page: {took:.2f} s, {grouped['total']} groups")  # measured
    assert len(page["rows"]) == 50 and grouped["total"] == 3


@pytest.mark.usefixtures("journal")
def test_a_kept_result_is_read_back_by_its_content_name() -> None:
    run = runtime_module._current.get()
    path = results.keep(TREE)
    assert path is not None
    ref = results.ref_of(path)
    assert ref.isalnum() and results.ref_of(results.keep(TREE) or "") == ref  # kept once
    assert asyncio.run(results.kept_by(run, ref)) == TREE
    assert asyncio.run(results.kept_by(run, "0" * len(ref))) is None


def test_a_workbooks_sheets_are_its_tables() -> None:
    sheets = {"Plan": (["a"], [["1"], ["2"]]), "Notes": (["n"], [["x"]])}
    outline = query.outline_of("wb", sheets)
    assert [(t["name"], t["rows"]) for t in outline["tables"]] == [("result", 2), ("Notes", 1)]
    assert query.page_of(sheets, "Notes")["rows"] == [["x"]]


def test_a_nested_cell_past_the_cell_bound_is_a_reference_to_its_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page given the result's ref serves a nested value past ``CELL_CHARS`` as a reference
    to its JSON, which ``cell_of`` expands; a row no page has is a ``BadPage``."""
    monkeypatch.setattr(query, "CELL_CHARS", 20)
    nested = {"geometry": {"coordinates": list(range(10))}}
    text = json.dumps([{"id": n, "shape": nested, "small": [n]} for n in range(6)])
    page = query.page_of(text, "result", limit=1, ref="r")
    (row,) = page["rows"]
    cell = row[1][query.CELL]
    assert row[0] == 0 and row[2] == [0] and cell["json"] is True
    assert cell["id"] == "r~result~0~shape" and cell["chars"] == len(json.dumps(nested))
    assert json.loads(query.cell_of(text, "result~0~shape")) == nested
    assert query.cell_of(text, "result~3~id") == "3"
    with pytest.raises(views.BadPage, match="no row 9 in result"):
        query.cell_of(text, "result~9~shape")
