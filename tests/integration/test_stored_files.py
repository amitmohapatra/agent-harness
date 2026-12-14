"""The files kept for the user read back in a later run (``tools.stored``): a run of a chat with
files is told of them as it starts — each with what made it and when its sources were fetched,
from the file's record — ``read_file`` reads one (Excel as CSV rows, with how it was made) and
``/files`` lists every chat's; only ever the run's own user's, and a deleted file is said to be
gone."""

from __future__ import annotations

import io
import itertools
import os
import re
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest
from openpyxl import Workbook

from tests.support.arm import arm
from tests.support.models import ScriptedChat
from trellis import Harness, ReAct, tool
from trellis.contracts import RunStatus
from trellis.harness import pipeline, snapshots
from trellis.harness import runtime as runtime_module
from trellis.harness.files import FileStore, written
from trellis.harness.frontend import Frontend
from trellis.harness.journal import Journal, content_key
from trellis.harness.tools import query, results, stored

#: The SKUs on the first day, and the stock on the second (three of them changed)
DAY1: Final = {f"SKU-{n:03d}": (n * 7) % 40 for n in range(1, 61)}
DAY2: Final = {**DAY1, "SKU-005": 99, "SKU-017": 0, "SKU-042": 3}
FIRST: Final = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
SECOND: Final = datetime(2026, 10, 2, 9, 30, tzinfo=UTC)
LOW: Final = "SELECT sku, stock FROM result WHERE stock < 10 ORDER BY sku"
today: dict[str, int] = dict(DAY1)
#: what a run of a chat with files is told first
NOTED: Final = stored.NOTE
NOTED_SOME: Final = stored.NOTE.split(" (it is now")[0]
#: an id for each agent a test wraps
IDS: Final = (f"stock-{n}" for n in itertools.count())


def csv_of(stock: dict[str, int]) -> str:
    return "sku,stock\n" + "\n".join(f"{s},{u}" for s, u in stock.items())


@tool(side_effects="read")
def inventory() -> str:
    """Every SKU with its units in stock, as CSV."""
    return csv_of(today)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[datetime]:
    """The time ``snapshots.now`` says: the first of the list."""
    times = [FIRST]
    monkeypatch.setattr(snapshots, "now", lambda: times[0])
    return times


@pytest.fixture
def root(harness: Harness, tmp_path: Path) -> Path:
    found = tmp_path / "files"
    harness.files = FileStore(found.as_uri())
    return found


def deleted(root: Path, name: str) -> None:
    next(root.rglob(name)).unlink()


def text(content: Any) -> str:
    """A message's content as text: a question's parts joined (the memory context is sent as
    the question's first part, audit K1)."""
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content)
    return str(content)


def told(model: ScriptedChat, n: int = 0) -> str:
    """Everything request ``n`` holds, as text."""
    return "\n".join(text(m.get("content")) for m in model.requests[n]["messages"])


def last(model: ScriptedChat, n: int) -> str:
    return text(model.requests[n]["messages"][-1]["content"])


def offered(model: ScriptedChat, n: int) -> list[str]:
    return [t["function"]["name"] for t in model.requests[n].get("tools", [])]


async def first_run(harness: Harness, *, thread: str = "t", user: str = "u") -> str:
    """Run 1: the day's inventory, the low-stock rows saved as Excel. The file's path."""
    today.clear()
    today.update(DAY1)
    kept = f"/large_tool_results/{content_key('result', csv_of(DAY1))}"
    save = {"file_path": kept, "sql": LOW, "save_as": "xlsx", "file_name": "low"}
    model = ScriptedChat([("inventory", {}), ("query_result", save), "saved"])
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id=next(IDS)), [inventory])
    result = await agent.run("save the low stock as Excel", user=user, thread=thread)
    assert result.status is RunStatus.SUCCESS, result.error
    assert last(model, 2).startswith("Saved low.xlsx for the user"), last(model, 2)
    return f"/files/{result.run_id}/low.xlsx"


async def later_run(
    harness: Harness, turns: list[Any], *, thread: str = "t", user: str = "u"
) -> ScriptedChat:
    model = ScriptedChat(turns)
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id=next(IDS)), [inventory])
    result = await agent.run("what changed?", user=user, thread=thread)
    assert result.status is RunStatus.SUCCESS, result.error
    return model


async def test_a_later_run_is_told_of_its_chats_files_and_reads_how_one_was_made(
    harness: Harness, root: Path, clock: list[datetime]
) -> None:
    path = await first_run(harness)
    clock[0] = SECOND
    model = await later_run(harness, [("read_file", {"file_path": path}), "read"])
    said = told(model)
    line = (
        f"- {path} (",
        "bytes; saved Thu 2026-10-01 09:00:00 UTC by query_result from inventory fetched "
        "Thu 2026-10-01 09:00:00 UTC)",
    )
    assert NOTED.format(now="Fri 2026-10-02 09:30:00 UTC") in said, said[-1_500:]
    assert line[0] in said and line[1] in said, said[-1_500:]
    assert {"read_file", "query_result"} <= set(offered(model, 0))  # from the first call
    page = last(model, 1)
    run = path.split("/")[2]
    assert page.startswith(
        f"{path} was saved Thu 2026-10-01 09:00:00 UTC in run {run} by query_result with the query "
        f"{LOW}, over result = inventory fetched Thu 2026-10-01 09:00:00 UTC. The run's tool calls: "
        "inventory() ok.\n\n"
    ), page[:600]
    rows = sorted((s, u) for s, u in DAY1.items() if u < 10)
    assert "1  sku,stock\n" in page and f"  {rows[-1][0]},{rows[-1][1]}" in page, page


async def test_another_users_files_are_neither_told_nor_read(
    harness: Harness, root: Path, clock: list[datetime]
) -> None:
    path = await first_run(harness, user="u")
    model = await later_run(harness, [("read_file", {"file_path": path}), "no"], user="v")
    assert NOTED_SOME not in told(model) and stored.ELSEWHERE not in told(model)
    assert last(model, 1) == stored.MISSING.format(path=path)  # v's own scope holds none
    model = await later_run(harness, [("read_file", {"file_path": "/files"}), "no"], user="v")
    assert last(model, 1) == "No files are kept for the user."


async def test_a_deleted_file_is_said_to_be_gone(
    harness: Harness, root: Path, clock: list[datetime]
) -> None:
    path = await first_run(harness)
    deleted(root, "low.xlsx")
    model = await later_run(harness, [("read_file", {"file_path": path}), "gone"])
    made = "saved Thu 2026-10-01 09:00:00 UTC by query_result from inventory fetched Thu 2026-10-01 09:00:00 UTC"
    assert f"- {path}: deleted, no longer kept ({made})" in told(model), told(model)
    assert last(model, 1) == stored.GONE.format(path=path, made=made)


async def test_another_chats_files_are_listed_on_asking(
    harness: Harness, root: Path, clock: list[datetime]
) -> None:
    path = await first_run(harness, thread="monday")
    model = await later_run(harness, [("read_file", {"file_path": "/files"}), "listed"])
    assert stored.ELSEWHERE in told(model) and NOTED_SOME not in told(model)
    # the paths it is told are the harness's to read: the tools that read and query them named
    # (a CLI's own shell and Read cannot open them), in the note and in the listing
    assert "query_result(file_path=..., sql=...)" in told(model), told(model)
    listing = last(model, 1)
    assert listing.endswith(stored.READS), listing
    run = path.split("/")[2]
    assert listing.startswith("The user's files, newest first:\n- /files/conv_"), listing
    assert f"/{run}/low.xlsx (" in listing, listing
    other = listing.split()[6]  # /files/<chat>/<run>/low.xlsx
    model = await later_run(harness, [("read_file", {"file_path": other, "limit": 2}), "r"])
    assert "  sku,stock\n" in last(model, 1), last(model, 1)


async def test_a_store_that_cannot_list_is_a_warning(
    harness: Harness, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(folder: str) -> list[str]:
        raise OSError("the bucket is gone")

    monkeypatch.setattr(harness.files, "folders", broken)
    model = ScriptedChat(["hi"])
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id="w"), [inventory])
    events = [e async for e in agent.stream("x", user="u")]
    warned = [e.data for e in events if e.data and e.data.get("name") == "warning"]
    assert [w["message"] for w in warned if w["code"] == "files"] == [
        "the files kept for the user: the bucket is gone"
    ], warned
    assert "read_file" not in offered(model, 0)


# --------------------------------------------------------------------------- reading
class Run:
    """A run, as ``tools.stored`` reads it."""

    def __init__(self, store: FileStore, **more: Any) -> None:
        self.tenant, self.user, self.conversation, self.run_id = "t", "u", "c_1", "r1"
        self.parent: Any = None
        self.started_at: datetime | None = None
        self.replay = SimpleNamespace(journal=Journal())
        self.agent = SimpleNamespace(
            harness=SimpleNamespace(files=store),
            adapter=SimpleNamespace(name="langgraph", fixed_tools=False),
        )
        self.events = SimpleNamespace(warning=lambda *a: None)
        self.toolbox: dict[str, Any] = {}
        self.native: dict[str, Any] = {}
        self.frontend: Any = None
        self.__dict__.update(more)


@pytest.fixture
def run(tmp_path: Path) -> Iterator[Run]:
    given = Run(FileStore((tmp_path / "s").as_uri()))
    token = runtime_module._current.set(given)  # type: ignore[arg-type]
    yield given
    runtime_module._current.reset(token)


def sheet(*rows: tuple[Any, ...]) -> bytes:
    book = Workbook()
    for row in rows:
        book.active.append(row)  # type: ignore[union-attr]
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


async def test_an_excel_file_reads_as_csv_rows(run: Run) -> None:
    data = sheet(("when", None), (datetime(2026, 1, 2, 3, 4), 5), (None, None), ("x", 6))
    await run.agent.harness.files.put("t/u/c_1/r0", "a.xlsx", data, source="query_result")
    said = await results.aread({"file_path": "/files/r0/a.xlsx"})
    assert said == (
        "/files/r0/a.xlsx: how it was made is not recorded.\n\n"
        "1  when,c2\n2  2026-01-02T03:04:00,5\n3  x,6"
    ), said
    assert await results.aread({"file_path": "/files/r0/a.xlsx", "offset": 2}) == "3  x,6"


def workbook() -> bytes:
    """A report as people make one: a title over its header, a region merged down its rows,
    and a second sheet."""
    book = Workbook()
    sales = book.active
    assert sales is not None
    sales.title = "Sales"
    for row in (["Q3 sales report"], [], ["Region", "Rep", "Units"], ["North", "Ann", 3]):
        sales.append(row)
    sales.append([None, "Bob", 4])
    sales.append(["South", "Cy", 5])
    sales.merge_cells("A4:A5")
    costs = book.create_sheet("Costs 2026")
    costs.append(["region", "cost"])
    costs.append(["North", 1.25])
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


async def test_every_sheet_of_a_workbook_is_a_table_under_its_header(run: Run) -> None:
    """Each sheet is a table (the first ``result``, each other ``result_<sheet>``), read under
    its header row — the title above it left out — and a merged cell is its value in every row
    it spans."""
    await run.agent.harness.files.put("t/u/c_1/r0", "q3.xlsx", workbook(), source="sandbox_exec")
    sql = (
        "SELECT s.Region, sum(Units) u, sum(Units) - max(c.cost) net FROM result s "
        "JOIN result_Costs_2026 c ON c.region = s.Region GROUP BY 1"
    )
    said = await query.query({"file_path": "/files/r0/q3.xlsx", "sql": sql})
    assert said.endswith("\nRegion,u,net\nNorth,7,5.75"), said
    assert "its sheet Costs 2026 is result_Costs_2026" in said, said
    texts = stored._sheets(sheet(("a", "b"), ("x", "y")))  # text alone: its first row heads it
    assert texts == {"Sheet": (["a", "b"], [["x", "y"]])}
    wrong = await query.query({"file_path": "/files/r0/q3.xlsx", "sql": "SELECT nope FROM result"})
    assert "result_file (Region, Rep, Units)" in wrong, wrong
    await run.agent.harness.files.put("t/u/c_1/r0", "c.csv", b"k,v\nx,2\n", source="sandbox_exec")
    said = await query.query({"file_path": "/files/r0/c.csv", "sql": "SELECT v FROM result"})
    assert said.startswith("result is /files/r0/c.csv (saved") and said.endswith("\nv\n2"), said
    read = await results.aread({"file_path": "/files/r0/q3.xlsx"})
    assert "1  Region,Rep,Units\n2  North,Ann,3\n3  North,Bob,4\n4  South,Cy,5" in read, read
    assert read.endswith(
        "6  Sheet Costs 2026 (the table result_Costs_2026):\n7  region,cost\n8  North,1.25"
    ), read


def test_a_cell_merged_in_the_last_row_or_column_is_its_value_in_every_cell_it_spans() -> None:
    book = Workbook()
    rows = book.active
    assert rows is not None
    for row in (("k", "v", "w"), ("x", 1, 2), ("y", None, None), ("z", 5, None)):
        rows.append(row)
    rows.merge_cells("C2:C3")  # in the last column
    rows.merge_cells("B4:C4")  # in the last row
    out = io.BytesIO()
    book.save(out)
    table = (["k", "v", "w"], [["x", 1, 2], ["y", None, 2], ["z", 5, 5]])
    assert stored._sheets(out.getvalue()) == {"Sheet": table}


def spread(data: bytes, dimension: str, rows: int = 0, merged: str = "") -> bytes:
    """An Excel file whose first sheet says ``dimension`` (each row read that wide), with
    rows up to ``rows`` of one cell each and ``merged`` (a range) merged: kilobytes that say
    millions of cells."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as given, zipfile.ZipFile(out, "w") as made:
        for item in given.infolist():
            xml = given.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                more = "".join(
                    f'<row r="{n}"><c r="A{n}"><v>1</v></c></row>' for n in range(3, rows)
                )
                merges = f'<mergeCells><mergeCell ref="{merged}"/></mergeCells>' if merged else ""
                said = f'<dimension ref="{dimension}"/>'.encode()
                xml = re.sub(rb'<dimension ref="[^"]*" ?/>', said, xml)
                xml = xml.replace(b"</sheetData>", f"{more}</sheetData>{merges}".encode())
            made.writestr(item, xml)
    return out.getvalue()


async def test_a_sheet_that_spreads_past_the_cells_read_is_no_table(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workbook of a few kilobytes can say millions of cells — its dimension each row is
    read as wide as, a merged range each cell of it is spread over — which would fill the
    harness's memory, every user's: past :data:`stored.MAX_CELLS` it is no table, said."""
    monkeypatch.setattr(stored, "MAX_CELLS", 1000)
    files = run.agent.harness.files
    plain = sheet(("k", "v"), ("x", 1))
    await files.put("t/u/c_1/r0", "wide.xlsx", spread(plain, "A1:XFD100", 100), source="x")
    said = await stored.read("/files/r0/wide.xlsx")
    assert said == (
        "Error: /files/r0/wide.xlsx is no table: ValueError: the sheet Sheet holds more than "
        "1000 cells"
    ), said
    merged = spread(plain, "A1:B100", 100, merged="A3:XFD100")
    await files.put("t/u/c_1/r0", "merged.xlsx", merged, source="x")
    said = await stored.read("/files/r0/merged.xlsx")
    assert said.endswith("ValueError: the sheet Sheet holds more than 1000 cells"), said
    await files.put("t/u/c_1/r0", "fits.xlsx", spread(plain, "A1:B100", 100), source="x")
    assert (await stored.read("/files/r0/fits.xlsx")).endswith("99  1,"), said


async def test_a_csv_file_reads_as_it_is_after_how_it_was_made(run: Run) -> None:
    files = run.agent.harness.files
    await files.put("t/u/c_1/r0", "d.csv", b"a,b\n1,2\n", source="sandbox_exec")
    await files.keep_record("t/u/c_1/r0", "d.csv", {"run": "r0", "source": "sandbox_exec"})
    said = await stored.read("/files/r0/d.csv")
    assert said == (
        "/files/r0/d.csv was saved an unknown time in run r0 by sandbox_exec. The run's tool "
        "calls: none.\n\n1  a,b\n2  1,2"
    ), said
    await files.put("t/u/c_1/r0", "e.xlsx", b"not a zip", source="sandbox_exec")
    said = await stored.read("/files/r0/e.xlsx")
    assert said.startswith("Error: /files/r0/e.xlsx is no table: BadZipFile"), said


async def test_a_kept_csv_of_one_text_column_is_read_under_its_header(run: Run) -> None:
    """``query_result(save_as="csv")`` of one text column writes ``line`` over its values; read
    back, that header is the column's name, not a row: counting the rows counts the values
    (it was one more: the text was taken for lines, its header among them)."""
    data = b"line\nrow 000007 sku-007\nrow 000104 sku-007\n"
    await run.agent.harness.files.put("t/u/c_1/r0", "q.csv", data, source="query_result")
    said = await query.query(
        {"file_path": "/files/r0/q.csv", "sql": "SELECT count(*) AS n FROM result"}
    )
    assert said.endswith("\nn\n2"), said
    said = await query.query(
        {"file_path": "/files/r0/q.csv", "sql": "SELECT min(line) AS f FROM result"}
    )
    assert said.endswith("\nf\nrow 000007 sku-007"), said
    said = await stored.read("/files/r0/q.csv")  # read, it is the file as kept
    assert said.endswith("\n1  line\n2  row 000007 sku-007\n3  row 000104 sku-007"), said
    # the same lines kept as text are lines, every one of them
    await run.agent.harness.files.put("t/u/c_1/r0", "q.txt", data, source="query_result")
    said = await query.query(
        {"file_path": "/files/r0/q.txt", "sql": "SELECT count(*) AS n FROM result"}
    )
    assert said.endswith("\nn\n3"), said


async def test_a_file_that_is_no_table_or_too_large_says_so(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = run.agent.harness.files
    await files.put("t/u/c_1/r0", "b.csv", b"\xff\xfe", source="sandbox_exec")
    said = await stored.read("/files/r0/b.csv")
    assert said.startswith("Error: /files/r0/b.csv is no table: UnicodeDecodeError"), said
    monkeypatch.setattr(stored, "MAX_BYTES", 2)  # exactly its size: read
    assert "UnicodeDecodeError" in await stored.read("/files/r0/b.csv")
    monkeypatch.setattr(stored, "MAX_BYTES", 1)
    said = await stored.read("/files/r0/b.csv")
    assert said == "Error: /files/r0/b.csv is 2 bytes, more than 1 read here", said


async def test_a_file_gone_between_its_size_and_its_bytes_is_missing(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = run.agent.harness.files
    await files.put("t/u/c_1/r0", "c.csv", b"a\n1", source="x")

    async def none(folder: str, name: str) -> None:
        return None

    monkeypatch.setattr(files, "read", none)
    assert await stored.read("/files/r0/c.csv") == stored.MISSING.format(path="/files/r0/c.csv")


@pytest.mark.parametrize(
    "path",
    ["/files/a", "/files/a/b/c/d.csv", "/files/../r0/c.csv", "/files/r0/.c.csv.json"],
)
async def test_a_path_that_names_no_kept_file_is_refused(run: Run, path: str) -> None:
    said = await stored.read(path)
    assert said.startswith(f"Error: {path} is no kept file's path"), said


async def test_outside_a_run_nothing_is_read() -> None:
    assert await stored.read("/files/r0/a.csv") == "Error: File '/files/r0/a.csv' not found"
    assert await stored.table("/files/r0/a.csv") == "Error: File '/files/r0/a.csv' not found"
    assert results.kept() is False


async def test_bad_arguments_for_a_kept_file_are_read_files_own_refusal(run: Run) -> None:
    said = await results.aread({"file_path": "/files/r0/a.csv", "offset": "x"})
    assert said.startswith("read_file was not run: offset must be of type integer"), said


async def test_the_note_names_the_newest_and_counts_the_rest(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = run.agent.harness.files
    monkeypatch.setattr(stored, "NOTED", 2)
    for n in range(3):
        await files.put("t/u/c_1/r0", f"f{n}.csv", b"a\n1", source="sandbox_exec")
        await files.keep_record(
            "t/u/c_1/r0", f"f{n}.csv", {"saved_at": f"2026-10-0{n + 1}T00:00:00+00:00"}
        )
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None
    assert said.splitlines()[1:] == [
        "- /files/r0/f2.csv (3 bytes; saved Sat 2026-10-03 00:00:00 UTC by an unknown tool)",
        "- /files/r0/f1.csv (3 bytes; saved Fri 2026-10-02 00:00:00 UTC by an unknown tool)",
        '- and 1 more (in this chat: 3 kept): read_file(file_path="/files")',
    ], said
    assert stored.looks(run)  # type: ignore[arg-type]
    run.parent = object()
    assert not stored.looks(run)  # type: ignore[arg-type]  # its parent was told


async def test_the_notes_now_is_the_runs_start_the_day_line_names(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One "now" reaches a request: the files note says the instant the run started, as the day
    line its instructions carry does (``snapshots.today``), not the minute the note was built."""
    started = datetime(2026, 11, 28, 23, 59, tzinfo=UTC)
    run.started_at = started
    monkeypatch.setattr(snapshots, "now", lambda: started + timedelta(minutes=3))  # next day
    await run.agent.harness.files.put("t/u/c_1/r0", "f.csv", b"a\n1", source="sandbox_exec")
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None and "(it is now Sat 2026-11-28 23:59:00 UTC)" in said, said


async def test_the_note_says_its_times_in_the_users_zone(run: Run) -> None:
    """The note's "now" and its files' times are in the user's zone, named, as the day line,
    the history lines and ``list_runs`` say theirs (``snapshots.said_at``): in r5 a Kolkata
    user's request said Mon 2026-12-14 in Kolkata beside a note at 03:10 UTC."""
    run.frontend = SimpleNamespace(timezone="Asia/Kolkata")  # type: ignore[attr-defined]
    run.started_at = datetime(2026, 12, 14, 3, 10, tzinfo=UTC)
    files = run.agent.harness.files
    await files.put("t/u/c_1/r0", "f.csv", b"a\n1", source="sandbox_exec")
    await files.keep_record("t/u/c_1/r0", "f.csv", {"saved_at": "2026-12-14T03:10:00+00:00"})
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None and "UTC" not in said, said
    assert "(it is now Mon 2026-12-14 08:40:00 Asia/Kolkata)" in said, said
    assert "saved Mon 2026-12-14 08:40:00 Asia/Kolkata by an unknown tool" in said, said


async def test_a_kolkata_users_request_says_every_time_in_their_zone(
    harness: Harness, root: Path, clock: list[datetime]
) -> None:
    """A whole request of a later run of a Kolkata user's chat: the day line, the files note
    and how a file was made (``read_file``) all say Asia/Kolkata, none UTC."""
    path = await first_run(harness)
    clock[0] = SECOND
    model = ScriptedChat([("read_file", {"file_path": path}), "read"])
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id=next(IDS)), [inventory])
    app = Frontend(timezone="Asia/Kolkata")
    record = await agent._opened("what changed?", user="u", thread="t", tenant=None, app=app)
    assert (await pipeline.attempt(agent, record, "what changed?")).answer == "read"
    said = told(model, 1)
    assert "It is now Fri 2026-10-02, 15:00-15:59 (Asia/Kolkata, the user's zone)." in said, said
    assert NOTED.format(now="Fri 2026-10-02 15:00:00 Asia/Kolkata") in said, said[-1_500:]
    assert f"{path} was saved Thu 2026-10-01 14:30:00 Asia/Kolkata in run" in said, said[-800:]
    assert "UTC" not in said, said


async def test_the_note_names_the_20_newest_with_no_count_when_there_are_20(run: Run) -> None:
    files = run.agent.harness.files
    for n in range(20):
        await files.put("t/u/c_1/r0", f"f{n:02d}.csv", b"a\n1", source="sandbox_exec")
    twenty = await stored.note(run)  # type: ignore[arg-type]
    await files.put("t/u/c_1/r0", "f20.csv", b"a\n1", source="sandbox_exec")
    assert twenty is not None and len(twenty.splitlines()[1:]) == 20  # all named, no count
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None
    assert said.splitlines()[-1] == (
        '- and 1 more (in this chat: 21 kept): read_file(file_path="/files")'
    )
    assert len(said.splitlines()[1:]) == 21  # the 20 newest, then the count


async def saved(files: FileStore, folder: str, name: str, at: datetime) -> None:
    """A file kept at ``at``: its record says so, and so does the store (the time it lists the
    file and its record as written)."""
    await files.put(folder, name, b"a\n1", source="sandbox_exec")
    await files.keep_record(folder, name, {"saved_at": at.isoformat()})
    for kept in (Path(files.root, folder, name), Path(files.root, folder, f".{name}.json")):
        os.utime(kept, (at.timestamp(), at.timestamp()))


async def test_a_chat_of_250_files_is_told_it_has_250(run: Run) -> None:
    """Asked how many files are in this chat, the note's count is every file of the chat, not
    of the first :data:`stored.LISTED` read."""
    files = run.agent.harness.files
    for n in range(250):
        await files.put("t/u/c_1/r0", f"f{n:03d}.csv", b"a\n1", source="sandbox_exec")
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None
    assert said.splitlines()[-1] == (
        '- and 230 more (in this chat: 250 kept): read_file(file_path="/files")'
    ), said[-300:]
    assert len(said.splitlines()[1:]) == 21


async def test_a_cut_listing_says_how_many_there_are_and_that_it_is_cut(run: Run) -> None:
    """``read_file("/files")`` of 105 files: 100 lines, and it says there are 105 — another
    user's and another tenant's not among them."""
    files = run.agent.harness.files
    for n in range(105):
        await files.put(f"t/u/c_{n % 3}/r{n}", f"f{n:03d}.csv", b"a\n1", source="sandbox_exec")
    await files.put("t/v/c_1/r0", "theirs.csv", b"a\n1", source="sandbox_exec")
    await files.put("t2/u/c_1/r0", "other-tenant.csv", b"a\n1", source="sandbox_exec")
    said = await stored.read("/files")
    lines = said.splitlines()
    head = "The user's files, newest first: 105 kept; the newest 100 listed."
    assert lines[0] == head, lines[0]
    assert len(lines[1:-1]) == 100 and "theirs" not in said and "other-tenant" not in said
    assert lines[-1] == stored.READS  # how to read and query them, after them


async def test_the_newest_are_listed_whatever_their_chat_or_run_is_named(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What is listed and counted is the newest by when it was kept: a run's id (random) or a
    chat's (a digest) does not say which, so the oldest file of a run or a chat whose name
    sorts last is not taken for one of the newest."""
    monkeypatch.setattr(stored, "LISTED", 3)
    monkeypatch.setattr(stored, "NOTED", 3)
    files = run.agent.harness.files
    await saved(files, "t/u/zz/r9", "elsewhere-old.csv", FIRST)
    await saved(files, "t/u/c_1/rz", "old.csv", FIRST + timedelta(hours=1))
    for n in range(1, 4):
        await saved(files, "t/u/c_1/ra", f"new{n}.csv", SECOND + timedelta(hours=n))
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None
    assert [line.split(" (")[0] for line in said.splitlines()[1:4]] == [
        "- /files/ra/new3.csv",
        "- /files/ra/new2.csv",
        "- /files/ra/new1.csv",
    ], said
    assert said.splitlines()[4:] == [
        '- and 1 more (in this chat: 4 kept): read_file(file_path="/files")'
    ], said
    listing = (await stored.read("/files")).splitlines()
    assert listing[0] == "The user's files, newest first: 5 kept; the newest 3 listed.", listing
    assert [line.split(" (")[0] for line in listing[1:-1]] == [
        "- /files/ra/new3.csv",
        "- /files/ra/new2.csv",
        "- /files/ra/new1.csv",
    ], listing
    assert listing[-1] == stored.READS  # how to read and query each


async def test_a_deleted_file_is_listed_but_not_counted_as_kept(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat of 25 kept files and 3 deleted (their records left): "how many files do I have"
    is answered from the note's last line and the cut listing's head alone — 25 kept, 3
    deleted — each deleted one still listed as gone."""
    monkeypatch.setattr(stored, "LISTED", 10)
    files = run.agent.harness.files
    for n in range(28):
        await saved(files, f"t/u/c_1/r{n:02d}", "f.csv", FIRST + timedelta(minutes=n))
    for n in (3, 20, 27):  # the newest and two others
        await files.remove(f"t/u/c_1/r{n:02d}", "f.csv")
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None
    lines = said.splitlines()
    assert lines[-1] == (
        '- and 8 more (in this chat: 25 kept, 3 deleted): read_file(file_path="/files")'
    ), said
    assert lines[1] == (
        "- /files/r27/f.csv: deleted, no longer kept (saved Thu 2026-10-01 09:27:00 UTC by an unknown "
        "tool)"
    ), said
    listing = (await stored.read("/files")).splitlines()
    assert listing[0] == (
        "The user's files, newest first: 25 kept, 3 deleted; the newest 10 listed."
    ), listing[0]
    assert sum("deleted, no longer kept" in line for line in listing) == 2  # r27, r20


@pytest.mark.parametrize(
    ("info", "seconds"),
    [
        ({"mtime": 1_790_000_000.5, "created": 1.0}, 1_790_000_000.5),  # local disk
        ({"LastModified": datetime(2026, 10, 1, 9, 0, tzinfo=UTC)}, FIRST.timestamp()),  # S3
        ({"last_modified": datetime(2026, 10, 1, 9, 0, tzinfo=UTC)}, FIRST.timestamp()),  # Azure
        ({"updated": "2026-10-01T09:00:00.000Z"}, FIRST.timestamp()),  # GCS
        ({"updated": "not a time", "created": 7}, 7.0),  # text that is no time: the next key
        ({"size": 3}, 0.0),  # no time at all
    ],
)
def test_when_a_file_was_written_is_read_from_each_stores_listing(
    info: dict[str, Any], seconds: float
) -> None:
    assert written(info) == seconds


async def test_a_name_kept_again_is_one_file_and_a_deleted_one_is_counted_as_deleted(
    run: Run,
) -> None:
    """The same name kept twice in one run is one file, as new as its last keeping; in two
    runs, two files; a deleted file whose record is left is counted, its line saying it is
    gone."""
    files = run.agent.harness.files
    await saved(files, "t/u/c_1/r0", "a.csv", FIRST)
    await saved(files, "t/u/c_1/r1", "a.csv", FIRST + timedelta(hours=1))
    await saved(files, "t/u/c_1/r0", "gone.csv", FIRST + timedelta(hours=2))
    await saved(files, "t/u/c_1/r0", "a.csv", SECOND)  # again, in the same run
    await files.remove("t/u/c_1/r0", "gone.csv")  # its record is left
    said = await stored.note(run)  # type: ignore[arg-type]
    assert said is not None
    assert [line.split(" (")[0] for line in said.splitlines()[1:]] == [
        "- /files/r0/a.csv",
        "- /files/r0/gone.csv: deleted, no longer kept",
        "- /files/r1/a.csv",
    ], said


async def test_a_file_kept_by_a_run_that_then_failed_is_told_of_later(
    harness: Harness, root: Path, clock: list[datetime]
) -> None:
    today.clear()
    today.update(DAY1)
    kept = f"/large_tool_results/{content_key('result', csv_of(DAY1))}"
    save = {"file_path": kept, "sql": LOW, "save_as": "csv", "file_name": "low"}
    model = ScriptedChat([("inventory", {}), ("query_result", save)])  # then no reply: it fails
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id=next(IDS)), [inventory])
    failed = await agent.run("save the low stock", user="u", thread="t")
    assert failed.status is not RunStatus.SUCCESS
    model = await later_run(harness, ["seen"])
    assert f"- /files/{failed.run_id}/low.csv (" in told(model), told(model)[-800:]


async def test_a_run_in_a_chat_of_many_files_reads_the_records_of_those_it_names_alone(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The note counts from the store's one listing and reads the records of the
    :data:`stored.NOTED` files it names, not of every file; the listing, of the
    :data:`stored.LISTED` it shows."""
    files = run.agent.harness.files
    for n in range(250):
        await files.put("t/u/c_1/r0", f"f{n:03d}.csv", b"a\n1", source="sandbox_exec")
    reads: list[str] = []
    record = files.record

    async def counted(folder: str, name: str) -> dict[str, Any] | None:
        reads.append(name)
        return await record(folder, name)

    monkeypatch.setattr(files, "record", counted)
    assert await stored.note(run) is not None  # type: ignore[arg-type]
    assert len(reads) == stored.NOTED, len(reads)
    reads.clear()
    await stored.read("/files")
    assert len(reads) == stored.LISTED, len(reads)


async def test_how_a_file_was_made_says_what_is_known(run: Run) -> None:
    record = {
        "run": "r0",
        "saved_at": "not a time",
        "source": "sandbox_exec",
        "calls": [{"tool": "fetch", "args": {"q": "x" * 400}, "status": "ok"}],
    }
    said = stored.how("/files/r0/a.csv", record)
    assert said.startswith(
        "/files/r0/a.csv was saved an unknown time in run r0 by sandbox_exec. The run's tool "
        "calls: fetch(q='xxx"
    ), said
    assert said.endswith("x…) ok."), said
    assert stored.how("/p", {"run": "r", "source": "s"}).endswith("The run's tool calls: none.")


async def test_a_run_told_of_files_is_offered_the_readers(run: Run) -> None:
    run.files_note = "files"  # type: ignore[attr-defined]
    assert results.kept() is True
    stored.told(run, None)  # type: ignore[arg-type]
