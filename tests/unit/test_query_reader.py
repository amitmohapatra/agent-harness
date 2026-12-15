"""A JSON result's tables read by its structure (``tools.query.json_parts``) whatever its
size: streamed past ``STREAM_CHARS`` (``tools.jsonread``) into the same tables a result read
whole is, in memory its rows never take; a result that cannot be read fails only the queries
that name it; and each of a result's tables has its own name and its own pages."""

from __future__ import annotations

import asyncio
import json
import re
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_query import ask, journal  # noqa: F401 - the fixture
from tests.unit.test_query_flatten import big
from trellis.harness import runtime as runtime_module
from trellis.harness import views
from trellis.harness.tools import jsonread, query, results

pytestmark = pytest.mark.usefixtures("journal")

#: Results of every shape a table is (``JsonPart``), ids past 64 bits, unicode and JSON Lines.
TEXTS = {
    "rows": json.dumps([{"id": 2**70 + n, "amt": f"{n}.50", "c": "007"} for n in range(5)]),
    "nested": json.dumps(
        {
            "kpis": {"n": 3, "share": "12.5%"},
            "grid": [["sku", "q"], ["a", 1], ["b", 2]],
            "series": {"w": [1, 2, 3], "v": ["1.5", "2", "x"]},
            "stores": {
                "878000": {"city": "Zürich", "lines": [{"q": 1}], "geo": {"x": 1}},
                "9": {"city": "東京", "lines": [], "geo": {"x": 2}},
            },
            "plan": [
                {"id": 1, "sizes": [{"s": "S", "st": [{"n": 1}], "o": {"a": [1]}}, {"s": "M"}]},
                {"id": 2, "sizes": [3, {"s": "L"}], "tags": ["a"], "m": [[1, [2]], [{"x": 1}]]},
            ],
        },
        ensure_ascii=False,
    ),
    "lines": "\n".join(json.dumps({"id": n, "tags": [{"t": n}]}) for n in range(4)) + "\n\n",
}


def every_table(text: str) -> dict[str, str]:
    """Each table ``text`` holds, every row of it, as a query answers."""
    tables = query.json_parts(text)
    assert tables is not None
    return {
        p.name: ask(text, f"SELECT * FROM {query.part('result', p.name) if n else 'result'}")
        for n, p in enumerate(tables)
    }


@pytest.mark.parametrize("kind", list(TEXTS))
def test_a_streamed_result_is_the_tables_it_is_read_whole(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = TEXTS[kind]
    whole = every_table(text)
    streamed(monkeypatch)
    assert query.json_parts(text)[0].backend is not None  # type: ignore[index]
    assert every_table(text) == whole


def streamed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every result streamed from here, nothing known of one read before."""
    monkeypatch.setattr(query, "STREAM_CHARS", 0)
    monkeypatch.setattr(query, "TYPED", query.Typed())
    monkeypatch.setattr(query, "_SHAPES", query.LRU(16))
    monkeypatch.setattr(query, "_HELD", query.LRU())


def test_a_streamed_results_memory_is_its_shape_not_its_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Read whole, a result's values take many times its text; streamed, its structure and
    its rows' lines take a chunk of it (``jsonread.CHUNK_CHARS``) and a batch of rows
    (``BATCH_LINES``) at a time."""
    text = re.sub(r'"id": \d+', '"id": 7', big(4 * 2**20))  # ijson's C parser reads it
    streamed(monkeypatch)
    monkeypatch.setattr(query, "BATCH_LINES", 50)
    monkeypatch.setattr(jsonread, "CHUNK_CHARS", 2**16)
    tracemalloc.start()
    tables = query.json_parts(text)
    files = query.json_lines(str(tmp_path / "t"), text, tables or [])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(files) == 7 and peak < len(text) / 2, peak  # read whole: 8 times the text


def test_whole_numbers_past_64_bits_are_streamed_by_the_exact_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = json.dumps({"rows": [{"id": 2**70}, {"id": 1}]})
    scanned = jsonread.scanned(text)
    assert scanned is not None and scanned[2] is jsonread.EXACT
    assert jsonread.scanned(json.dumps({"rows": [{"id": 1}]}))[2] is jsonread.FAST  # type: ignore[index]
    streamed(monkeypatch)
    assert ask(text, "SELECT max(id) m FROM result") == f"m\n{2**70}"


@pytest.mark.parametrize(
    "text",
    ["[1] x", '{"a": [1', "{} {", "\ufeff[]", "nope", '"just text"', '{"a": 1}\n{"a": ['],
)
def test_what_streams_as_no_json_is_no_table(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    streamed(monkeypatch)
    assert query.json_parts(text) is None


def test_a_key_with_a_dot_that_reads_back_otherwise_is_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ijson's paths join keys with dots: ``a.b`` and ``a`` → ``b`` are one path; rows read
    back that its structure did not count are an error, never a table of mixed rows."""
    text = json.dumps({"a.b": [{"v": 1}], "a": {"b": [{"v": 2}]}})
    streamed(monkeypatch)
    said = ask(text, "SELECT count(*) FROM result")
    assert (
        said.startswith("Error: the query failed: the saved result") and "a key with a dot" in said
    )


@pytest.mark.parametrize("end", ["", "\n"])
def test_text_lines_are_split_as_splitlines_splits_them(end: str) -> None:
    text = "a\r\nb\u2028c\n\nd" + end
    assert [line for line in jsonread.text_lines(text, size=2) if line] == ["a", "b", "c", "d"]


# --------------------------------------------------------------------------- faults
def test_an_array_of_empty_arrays_is_no_table() -> None:
    assert query.json_parts(json.dumps({"a": [[], []]})) is None
    text = json.dumps({"rows": [{"v": 1}], "empty": [[], []]})
    assert ask(text, "SELECT sum(v) v FROM result") == "v\n1"


def test_a_map_of_one_id_is_a_map_with_its_key() -> None:
    text = json.dumps({"878285": {"a": 1, "b": "x"}})
    [found] = query.json_parts(text) or []
    assert (found.kind, found.columns()) == ("map", ["key", "a", "b"])


def test_a_ragged_map_of_many_entries_is_one_table() -> None:
    """Values of different keys, ids that are no numbers: past ``MAP_ENTRIES`` entries an
    object of objects is a map (one table, every key a column), never a table an entry."""
    held = {f"SKU-{n}": ({"a": n} if n % 2 else {"b": n, "c": "x"}) for n in range(500)}
    found = query.json_parts(json.dumps(held)) or []
    assert [(p.kind, p.columns()) for p in found] == [("map", ["key", "b", "c", "a"])]
    few = {f"SKU-{n}": {"a": n} if n else {"b": n} for n in range(query.MAP_ENTRIES - 1)}
    assert len(query.json_parts(json.dumps(few)) or []) == query.MAP_ENTRIES - 1  # as before


def test_one_twenty_megabyte_string_is_a_cell() -> None:
    text = json.dumps({"doc": {"name": "a.pdf", "data": "x" * 20_000_000}})
    assert ask(text, "SELECT name, length(data) n FROM result") == "name,n\na.pdf,20000000"


def test_a_result_that_cannot_be_read_fails_only_the_queries_that_name_it() -> None:
    bad = results.keep('{"rows": [{"v": "\\ud800"}, {"v": "a"}]}', tool="bad")
    good = results.keep(json.dumps([{"n": n} for n in range(5)]), tool="good")
    assert bad is not None and good is not None

    def asked(path: str, sql: str) -> str:
        return asyncio.run(query.query({"file_path": path, "sql": sql}))

    name = query.tables(runtime_module._current.get())[bad]
    assert asked(good, "SELECT count(*) n FROM result") == "n\n5"
    said = asked(good, f"SELECT count(*) n FROM {name}")
    assert said.startswith(f"Error: the query failed: the saved result {name} could not be read")


def test_tables_whose_dotted_paths_clash_have_names_of_their_own() -> None:
    text = json.dumps({"a.b": {"c": [{"v": 1}]}, "a": {"b": {"c": [{"v": 2}]}}, "x": [{"y": 1}]})
    names = [p.name for p in query.json_parts(text) or []]
    assert len(set(names)) == len(names), names
    assert [query.page_of(text, n)["rows"] for n in names[1:]] == [[[1]], [[2]]]


def test_every_table_is_named_whether_or_not_the_outline_has_room() -> None:
    text = json.dumps({f"t{n}": [{"v": n}] for n in range(30)})
    outline = query.outline_of("r", text, budget_tokens=200)
    assert outline["truncated"] and len(outline["tables"]) < 30
    names = query.table_names(text)
    assert len(names) == 30 and query.page_of(text, names[-1])["rows"] == [[29]]


@pytest.mark.parametrize("offset", [2**63, 10**30])
def test_a_cursor_past_any_table_is_a_bad_page(offset: int) -> None:
    text = json.dumps({"rows": [{"v": 1}]})
    cursor = query._cursor(offset, query._asked("rows", None, (), None, (), (), ()))
    with pytest.raises(views.BadPage):
        query.page_of(text, "rows", cursor=cursor)


def test_a_cursor_pages_only_the_query_it_came_from() -> None:
    text = json.dumps({"rows": [{"v": n} for n in range(10)]})
    first = query.page_of(text, "rows", sort=[("v", True)], limit=3)
    assert first["next"] is not None
    assert query.page_of(text, "rows", sort=[("v", True)], cursor=first["next"])["rows"][0] == [6]
    with pytest.raises(views.BadPage, match="another page's cursor"):
        query.page_of(text, "rows", sort=[("v", False)], cursor=first["next"])


def test_a_larger_results_outline_may_take_longer_in_proportion() -> None:
    assert query._load_seconds("x") == query.LOAD_SECONDS
    assert query._load_seconds("x" * (2 * query.LOAD_CHARS)) == 2 * query.LOAD_SECONDS


def test_a_load_past_its_time_stops_while_it_writes_the_rows(tmp_path: Any) -> None:
    text = json.dumps({"rows": [{"v": n} for n in range(5)]})
    with pytest.raises(TimeoutError, match="too long"):
        query.json_lines(str(tmp_path / "t"), text, query.json_parts(text) or [], until=0.0)


def test_kept_rows_are_let_go_with_their_text_or_once_typed(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text's untyped rows (``Untyped``) are removed once each of its tables is typed, or
    when the text is forgotten; a table typed by two loads at once is kept once; a file is
    copied where it cannot be linked."""
    typed = query.Typed(most=1)
    rows = tmp_path / "rows.json"
    rows.write_text("[]")
    untyped = query.Untyped({("a",): (str(rows), 2)})
    typed.put(b"k", [(None, untyped)])
    [kept] = typed.get(b"k") or []
    file = tmp_path / "t.parquet"
    file.write_bytes(b"pq")
    typed.typed(b"k", 0, file)
    typed.typed(b"k", 0, file)  # typed already: the second is let go
    typed.typed(b"gone", 0, file)  # forgotten meanwhile
    assert not any(Path(f).exists() for f, _ in kept[1].files.values())  # type: ignore[union-attr]
    typed.put(b"j", [(None, untyped)])
    typed.put(b"i", [(None, b"x")])  # past the bound: "k" and "j" go, their files too
    assert typed.get(b"j") is None and typed.size == 1
    monkeypatch.setattr(query.os, "link", lambda *a: (_ for _ in ()).throw(OSError("EXDEV")))
    assert query._link(file, str(tmp_path / "copy")).read_bytes() == b"pq"
