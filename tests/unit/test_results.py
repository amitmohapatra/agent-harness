"""Large tool results where the framework has no cut of its own (``tools.results``): kept in
the run's journal, previewed as Deep Agents previews them, read back in pages."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from trellis.harness import runtime as runtime_module
from trellis.harness.journal import Journal, content_key
from trellis.harness.tools import query, results
from trellis.harness.tools.results import MAX_CHARS, PAGE_CHARS, kept, read, read_file, readable


@pytest.fixture
def journal() -> Iterator[Journal]:
    """A run in progress: what ``tools.results`` reads of it is its journal."""
    journal = Journal()
    # Deep Agents' execute, where it is offered, on the run's own sandbox (``ReAct``'s)
    agent = SimpleNamespace(codes="default")
    run = SimpleNamespace(
        replay=SimpleNamespace(journal=journal), toolbox={}, native={}, agent=agent
    )
    token = runtime_module._current.set(run)  # type: ignore[arg-type]
    yield journal
    runtime_module._current.reset(token)


def kept_path(stub: str) -> str:
    return stub.split("at this path: ", 1)[1].split("\n", 1)[0]


def test_a_result_within_the_limit_is_read_as_it_is(journal: Journal) -> None:
    assert readable({"rows": [1, 2]}) == '{"rows": [1, 2]}'
    assert readable("x" * MAX_CHARS) == "x" * MAX_CHARS
    assert journal.results == {} and not kept()


def test_a_result_past_a_shorter_cut_is_kept_counted_as_a_javascript_agent_counts(
    journal: Journal,
) -> None:
    """A framework that keeps a result shorter than :data:`MAX_CHARS` itself (Kimi's
    ``Profile.results``) has the harness keep it first, at that length (``most``), counted as
    the agent counts it: in UTF-16 code units, an emoji two."""
    assert readable("x" * 1_000, most=1_000) == "x" * 1_000
    assert results.fits("😀" * 500, 1_000) and not results.fits("😀" * 501, 1_000)
    assert results.EVICTED in readable("😀" * 600, most=1_000)  # 600 characters, 1,200 units
    assert results.EVICTED in readable("x" * 1_001, most=1_000)
    assert len(journal.results) == 2


def test_a_table_its_note_takes_past_a_shorter_cut_is_kept_as_a_longer_result_is(
    journal: Journal,
) -> None:
    """What the model is handed is held to the cut, the table's note after its rows too: a
    table just under Kimi's cut, its note taking it over, would be Kimi's to keep."""
    rows = "sku,units\n" + "\n".join(f"s{n},{n % 7}" for n in range(3_000))
    told = readable(rows, most=len(rows))
    assert results.EVICTED in told and len(told) <= len(rows)
    whole = readable(rows, most=10 * len(rows))
    assert whole.startswith(rows) and len(whole) > len(rows)  # its note, within the cut


def test_outside_a_run_nothing_is_cut_or_kept() -> None:
    assert readable("x" * (MAX_CHARS + 1)) == "x" * (MAX_CHARS + 1)
    assert not kept()
    # a path no run of the conversation held: never kept here, and no tool to call again
    for path in ("/large_tool_results/abc", "/elsewhere", "/stock-report-1.csv"):
        said = read_file(path)
        assert said == query.NOT_KEPT.format(path=path)
        assert said.startswith(f"Error: File '{path}' not found: ") and "again" not in said


def test_a_large_result_is_kept_and_previewed_by_its_head_and_tail(journal: Journal) -> None:
    text = "\n".join(f"line {n:03} " + "y" * 991 for n in range(1, 201))  # 1,000 each: whole
    stub = readable(text)
    path = kept_path(stub)
    assert path.startswith("/large_tool_results/") and journal.results == {path: text}
    assert kept() and len(stub) < 25_000
    assert "the read_file tool" in stub and "showing the head and tail" in stub
    assert "... [190 lines truncated] ..." in stub and "longer than" not in stub
    assert "\n1  line 001 " in stub and "\n200  line 200 " in stub and "line 006 " not in stub
    assert readable(text) == stub  # the same result, the same path: kept once


def test_a_one_line_result_is_previewed_and_paged_by_parts(journal: Journal) -> None:
    text = "".join(f"{n:04d}" for n in range(25_000))  # 100,000 characters on one line
    stub = readable(text)
    path = kept_path(stub)
    assert len(stub) < 25_000 and "this preview shows only their first 1000" in stub
    first = read_file(path)
    assert len(first) <= PAGE_CHARS + 200 and first.startswith(" 1  00000001")
    assert f'more lines: read_file(file_path="{path}", offset=3)]' in first
    pages, offset = [], 0
    while True:
        page = read_file(path, offset=offset, limit=4)
        pages.append(page)
        if "more lines" not in page:
            break
        offset = int(page.rsplit("offset=", 1)[1].rstrip("])"))
    rows = [row.split("  ", 1)[1] for page in pages for row in page.splitlines() if "  " in row]
    assert "".join(rows) == text  # every part read, in order


def test_read_file_pages_by_lines_from_an_offset(journal: Journal) -> None:
    text = "\n".join(f"row {n}" for n in range(1, 30_001))
    path = kept_path(readable(text))
    page = read_file(path.lstrip("/"), offset=10, limit=3)  # a path without its slash too
    assert page.splitlines() == [
        "11  row 11",
        "12  row 12",
        "13  row 13",
        f'…[29987 more lines: read_file(file_path="{path}", offset=13)]',
    ]
    assert read_file(path, offset=29_999) == "30000  row 30000"
    whole = read_file(path).splitlines()  # 100 lines unless it says
    assert len(whole) == 101 and whole[-1].endswith("offset=100)]")
    lines = kept_path(readable("a" * 5_000 + "\n" + "b" * 5_001 + "\n" + "c\n" * 40_000))
    parts = read_file(lines, limit=3).splitlines()
    assert parts[0] == "1  " + "a" * 5_000  # a line of 5,000 characters reads as one
    assert parts[1] == "2  " + "b" * 5_000 and parts[2] == "3  b"  # a longer one, in parts
    assert read_file(path, offset=-5, limit=0).splitlines()[0] == "1  row 1"
    assert read_file(path, offset=30_000) == (
        "Error: Line offset 30000 exceeds file length (30000 lines)"
    )


def test_a_page_holds_at_most_20_000_characters() -> None:
    from trellis.harness.tools.results import page

    def lines_on_page(fourth: int) -> int:
        text = "\n".join(["a" * 5_000] * 3 + ["b" * fourth, "c"])
        return len([row for row in page(text, "/p", limit=9).splitlines() if "  " in row])

    assert lines_on_page(4_985) == 4  # 3 x (1 + 2 + 5,000 + 1) + 1 + 2 + 4,985: 20,000 whole
    assert lines_on_page(4_986) == 3  # one character more: the line goes to the next page


def test_read_checks_the_arguments_the_model_wrote(journal: Journal) -> None:
    path = kept_path(readable("z\n" * MAX_CHARS))
    assert read({"file_path": path, "limit": 1}).startswith("1  z\n…[")
    assert read({"offset": 1}).startswith(f"{results.READ_FILE} was not run: missing required")
    assert "unknown" in read({"file_path": path, "page": 2})


@pytest.fixture
def run(journal: Journal) -> SimpleNamespace:
    """The run in progress the ``journal`` fixture set (its tools: ``toolbox``, ``native``)."""
    return runtime_module._current.get()  # type: ignore[return-value]


def test_a_kept_text_is_named_by_its_content_and_read_on_from_where_a_cut_starts(
    journal: Journal,
) -> None:
    text = "\n".join(f"row {n}" for n in range(1, 101))
    path = results.keep(text)
    assert path == f"/large_tool_results/{content_key('result', text)}"
    assert journal.results == {path: text} and results.keep(text) == path  # kept once
    two = len("row 1\nrow 2\n")
    assert results.line_at(text, 0) == 0
    assert results.line_at(text, two) == 2  # on a line's end: the next line
    assert results.line_at(text, two + 2) == 2  # within a line: that line, again
    assert path is not None and read_file(path, offset=2, limit=1).startswith("3  row 3")


def test_a_table_of_5_rows_read_whole_is_kept_and_one_of_4_is_not(journal: Journal) -> None:
    """docs/tools.md: a table of 5 rows or more that is read whole is kept as well - the
    shortest such table too."""
    five = "k,v\na,1\nb,2\nc,3\nd,4\ne,5"  # the fewest characters 5 rows take
    assert results.tabled(five) != five and len(journal.results) == 1
    four = "k,v\na,1\nb,2\nc,3\nd,4"
    assert results.tabled(four) == four and len(journal.results) == 1


def test_outside_a_run_nothing_is_kept_and_no_code_runs() -> None:
    assert results.keep("x") is None and results.coding_tool() is None


async def test_outside_a_run_a_readers_answer_is_recorded_nowhere() -> None:
    """A reader answered outside a run (no stream, trajectory or memory to record it on)."""
    [_, _, _, answer] = results.READERS[0]
    assert await answer({"file_path": "/elsewhere"}) == query.NOT_KEPT.format(path="/elsewhere")


async def test_outside_a_run_a_readers_call_is_its_answer_recorded_nowhere() -> None:
    """A reader's call outside a run is what it answered — an outcome's output, for one not
    answered — and nothing records it."""
    from trellis.contracts import ToolOutcome, ToolStatus

    assert await results.recorded("read_result", {"path": "p"}, "rows") == "rows"
    refused = ToolOutcome(tool="read_result", status=ToolStatus.ERROR, output="not kept here")
    assert await results.recorded("read_result", {"path": "p"}, refused) == "not kept here"


@pytest.mark.parametrize(
    ("toolbox", "native", "said"),
    [({"sandbox_exec": 1}, {}, "sandbox_exec"), ({}, {"execute": 1}, "execute"), ({}, {}, None)],
)
def test_a_run_with_a_sandbox_is_told_the_kept_result_is_a_file_there_to_run_code_over(
    run: SimpleNamespace, toolbox: dict[str, Any], native: dict[str, Any], said: str | None
) -> None:
    run.toolbox, run.native = toolbox, native
    stub = readable("y\n" * MAX_CHARS)
    path = kept_path(stub)
    code = results.CODE.format(path=path, tool=said)
    assert (code in stub) is (said is not None)
    if said is not None:  # said before the preview, which a small model reads past
        assert stub.index(code) < stub.index("Here is a preview")


def test_execute_on_a_sandbox_of_the_agents_own_is_not_told_the_kept_file(
    run: SimpleNamespace,
) -> None:
    """The harness writes a kept result into the run's sandboxes only: Deep Agents' ``execute``
    on a backend of the agent's own finds no such file there."""
    run.native = {"execute": 1}
    run.agent = SimpleNamespace(
        codes="own", target=None, adapter=SimpleNamespace(boxed=lambda t: False)
    )
    assert results.coding_tool() is None
    run.agent.adapter = SimpleNamespace(boxed=lambda t: True)  # the run's sandbox: sandbox()
    assert results.coding_tool() == "execute"


def test_with_a_sandbox_the_query_comes_first_and_code_reads_the_kept_file(
    run: SimpleNamespace,
) -> None:
    """One owner of a count, a sum, a filter, a ranking or a group over kept rows:
    ``query_result`` (exact decimals). The code note gave the same job to the sandbox, so a
    model with one computed in its own Python (105 SKUs under a 40% margin where every query
    said 104), and a table read whole said nothing of its file there, so 1,528 values were
    typed into a command. Code is for what a query cannot do, reading the kept file."""
    run.toolbox, run.native = {}, {"execute": 1}
    stub = readable("y\n" * MAX_CHARS)
    code = results.CODE.format(path=kept_path(stub), tool="execute")
    said = stub.index(results.QUERY.split("{", 1)[0])
    assert said < stub.index(code)  # the query first
    asked = [w for w in ("count", "sum", "filter", "rank", "group") if w in results.QUERY]
    assert asked and not [w for w in asked if w in results.CODE]  # not the code's job too
    # a table read whole, kept as well: its file is in the sandbox too, and the note says so
    table = "sku,units\n" + "\n".join(f"S{n},{n}" for n in range(results.TABLE_ROWS))
    whole = results.tabled(table, tool="sales")
    path = whole.split("also saved at ")[1].split(". ")[0]
    assert whole.endswith(results.CODE.format(path=path, tool="execute")), whole[-400:]
    run.native = {}
    assert results.CODE.split("{", 1)[0] not in results.tabled(table + "\nS9,9", tool="sales")


@pytest.mark.parametrize("seed", range(40))
def test_a_mark_is_shortened_as_a_mark_never_before_the_table_it_names(seed: int) -> None:
    """A mark of any length given any room: what is left starts as the mark did, still names
    the path and — where the mark names one — the table, says how much was left out, and is
    never longer than the mark."""
    import random

    rng = random.Random(seed)
    path = f"{results.PREFIX}/{rng.randrange(10**12):012d}"
    columns = ", ".join(f"c{n}" for n in range(rng.choice([1, 3, 40, 900])))
    said = results.QUERY.format(
        table="sales_3", columns=columns, path=path, private=results.PRIVATE
    )
    head = f'[result cleared: read_file(file_path="{path}") reads it again]'
    tail = "\n".join(f"{n}  preview line" for n in range(rng.choice([0, 5, 200])))
    mark = rng.choice([f"{head} {said}", f"{head}\n\n{said}\n\n{tail}", f"{head}\n{tail}", head])
    room = rng.choice([0, 50, 200, 700, len(mark) // 2, len(mark), len(mark) * 2])
    less = results.shortened(mark, room)
    assert len(less) <= len(mark) and path in less
    assert ("the table sales_3 " in less) == ("the table sales_3 " in mark)
    if less != mark:
        kept, _, left = less.partition(" …[")
        assert mark.startswith(kept) and len(kept) >= min(room, len(mark))
        assert (
            left
            == f"{len(mark) - len(kept)} more characters of this note left out to fit the window]"
        )
