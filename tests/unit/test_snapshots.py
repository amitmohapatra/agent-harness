"""``trellis.harness.snapshots``: when a tool result was fetched is said once, in the run's
record of its call; replayed past its tool's declared age, the result says it is out of date."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from trellis.contracts import ToolSpec
from trellis.harness import snapshots
from trellis.harness.history import Called, Said, Speaker

T0 = datetime(2026, 10, 30, 9, 0, 0, tzinfo=UTC)
REAL_NOW = snapshots.now


def turn(result: str = "40", call: str = "c1", fetched: str | None = "2026-10-30T09:00:00Z"):
    facts = None if fetched is None else {"status": "ok", snapshots.FETCHED: fetched}
    return [
        Said(Speaker.USER, "stock?"),
        Said(Speaker.ASSISTANT, "", (Called(call, "get_stock", {"sku": "a"}),)),
        Said(Speaker.TOOL, result, tool_call_id=call, facts=facts),
        Said(Speaker.ASSISTANT, "40 units."),
    ]


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> list[datetime]:
    now = [T0]
    monkeypatch.setattr(snapshots, "now", lambda: now[0])
    return now


def test_a_replayed_result_past_its_tools_max_age_is_out_of_date(clock: list[datetime]) -> None:
    history = turn()
    ages = {"get_stock": 60.0}
    clock[0] = T0 + timedelta(seconds=30)
    assert snapshots.out_of_date(history, ages.get) == (history, [])  # within its age
    clock[0] = T0 + timedelta(hours=1)
    marked, stale = snapshots.out_of_date(history, ages.get)
    assert stale == ["get_stock"]
    assert marked[2].content == snapshots.STALE.format(tool="get_stock") + "\n40"
    assert "2026-10-30" not in marked[2].content  # the fetch time is the run record's to say
    assert snapshots.out_of_date(history, {}.get) == (history, [])  # no age declared
    assert snapshots.note(stale) is not None and "get_stock" in str(snapshots.note(stale))
    assert snapshots.note([]) is None


def test_a_result_with_no_recorded_or_an_unreadable_fetch_time_is_left_as_it_is() -> None:
    plain = turn(fetched=None)
    assert snapshots.out_of_date(plain, {"get_stock": 0.0}.get) == (plain, [])
    odd = turn(fetched="2026-13-45T09:00:00Z")
    assert snapshots.out_of_date(odd, {"get_stock": 0.0}.get) == (odd, [])
    orphan = [Said(Speaker.TOOL, "7", tool_call_id="zz", facts={"fetched": "2020-01-01T00:00:00Z"})]
    assert snapshots.out_of_date(orphan, {"get_stock": 0.0}.get) == (orphan, [])
    _, stale = snapshots.out_of_date(turn() + turn(call="c2"), {"get_stock": 0.0}.get)
    assert stale == []  # fetched just now: not older than 0 seconds


@pytest.mark.parametrize("status", ["error", "timeout"])
def test_a_failed_call_has_no_value_to_be_out_of_date(clock: list[datetime], status: str) -> None:
    """A call that failed returned no value: its replayed result ("Error: ...") was told
    "[out of date: call get_stock again for the current value]" all the same, and its tool
    counted as one whose earlier values are out of date. Only a call that returned a value is
    marked."""
    failed = turn(result="Error: the warehouse is down")
    failed[2] = Said(
        Speaker.TOOL,
        failed[2].content,
        tool_call_id="c1",
        facts={"status": status, snapshots.FETCHED: "2026-10-30T09:00:00Z"},
    )
    clock[0] = T0 + timedelta(hours=1)
    assert snapshots.out_of_date(failed, {"get_stock": 0.0}.get) == (failed, [])
    marked, stale = snapshots.out_of_date(failed + turn(call="c2"), {"get_stock": 0.0}.get)
    assert stale == ["get_stock"]  # the call that returned 40 still is
    assert marked[2].content == "Error: the warehouse is down"
    assert marked[6].content == snapshots.STALE.format(tool="get_stock") + "\n40"


def test_a_tools_declared_age_is_read_from_the_run() -> None:
    live = ToolSpec(name="get_stock", description="d", input_schema={"type": "object"})
    bound = ToolSpec(name="bound", description="d", input_schema={"type": "object"})
    runtime = SimpleNamespace(
        toolbox={"get_stock": SimpleNamespace(spec=live)}, native={}, bound={"bound": bound}
    )
    assert snapshots.declared_max_age(runtime, "get_stock") == 0.0
    assert snapshots.declared_max_age(runtime, "bound") == 0.0  # a tool its requests bind
    assert snapshots.declared_max_age(runtime, "other") is None


def test_a_write_tools_result_is_never_out_of_date_unless_it_says_so(
    clock: list[datetime],
) -> None:
    """An export's result ("stock-report-1.csv, 5 rows") was replayed as "[out of date: call
    export_stock_report again for the current value]", and the run's context and record said
    the same: the next turn's model exported again to "check for current counts", and the run
    waited for approval of a write nobody asked for. A write's result is the record of what it
    did, not a value that changes: never marked, unless the tool declares an age itself."""
    export = ToolSpec(name="export", side_effects="write", input_schema={"type": "object"})
    wipe = ToolSpec(name="wipe", side_effects="irreversible", input_schema={"type": "object"})
    live = ToolSpec.model_validate(
        {"name": "send", "side_effects": "write", "input_schema": {"type": "object"}, "max_age": 0}
    )
    runtime = SimpleNamespace(
        toolbox={s.name: SimpleNamespace(spec=s) for s in (export, wipe, live)},
        native={},
        bound={},
    )
    assert snapshots.declared_max_age(runtime, "export") is None
    assert snapshots.declared_max_age(runtime, "wipe") is None
    assert snapshots.declared_max_age(runtime, "send") == 0.0  # it says its result changes
    history = [
        m
        if m.role is not Speaker.ASSISTANT or not m.tool_calls
        else Said(Speaker.ASSISTANT, "", (Called("c1", "export", {"sku": "a"}),))
        for m in turn()
    ]
    clock[0] = T0 + timedelta(hours=1)
    ages = lambda name: snapshots.declared_max_age(runtime, name)  # noqa: E731
    assert snapshots.out_of_date(history, ages) == (history, [])


def test_the_time_is_utc() -> None:
    assert REAL_NOW().tzinfo is UTC


def test_the_note_says_what_is_known_and_to_call_the_tool_for_a_current_value() -> None:
    """The context's line said "call get_stock, find_sku again for the current values; never
    answer from the earlier ones". On a turn that needs none of them ("Put that in a PDF for
    finance"), ReAct re-fetched every input and answered "I can't produce a PDF, but here is
    the content", with no reason (break-and-fix bf3-mixed-01: 6 of 10 Haiku runs). It says
    what the harness knows — the values were current when fetched and may have changed — and
    how a current value is got; never that they are out of date, nor "never answer with an
    earlier one": told so, a model asked only which tools it had called said its right answer
    of the turn before was wrong (Haiku, 4 of 4). Without the call, "which has more right now"
    was answered from the earlier counts (real Haiku, the four freshness cases)."""
    said = str(snapshots.note(["get_stock", "find_sku"]))
    assert said == (
        "The values get_stock, find_sku returned in earlier turns were current when fetched "
        "and may have changed since: for a current value, call the tool again."
    )
    assert "out of date" not in said and "never answer" not in said
    assert said.endswith("for a current value, call the tool again.")


def test_the_note_says_a_kept_result_is_shown_again_with_no_new_call() -> None:
    """T2b: where an earlier result of a tool the note names is kept (the run can name it), the
    note says too that showing, narrowing or redrawing it needs no new call — a model told only
    "call the tool again" fetched the same rows again to redraw them. Where none is kept, the
    note is as before: the sentence would point at nothing."""
    said = str(snapshots.note(["get_stock", "find_sku"], kept=["find_sku"]))
    assert said == (
        "The values get_stock, find_sku returned in earlier turns were current when fetched "
        "and may have changed since: for a current value, call the tool again. To show, narrow "
        "or redraw what was already fetched, no new call is needed: name its kept result in a "
        "data reference or a query."
    )
    assert snapshots.note(["get_stock"], kept=["find_sku"]) == snapshots.note(["get_stock"])


def test_notes_said_together_are_one_naming_each_tool_once() -> None:
    """T2b: a request is sent one note — the tools of each note said in it, in the order met,
    each once (a thread its framework keeps noted by the middleware, the steps list's noted in
    the run's context: both after the question)."""
    first = str(snapshots.note(["get_stock", "set_compare"]))
    kept = str(snapshots.note(["set_compare", "review_rows"], kept=["review_rows"]))
    one = snapshots.with_note(f"Which has more?\n\n{first}", kept)
    assert one == "Which has more?\n\n" + str(
        snapshots.note(["get_stock", "set_compare", "review_rows"], kept=["review_rows"])
    )
    assert snapshots.with_note("Which has more?", first) == f"Which has more?\n\n{first}"


def test_the_note_is_parted_from_the_context_it_is_said_in() -> None:
    """``parted``: the context without its freshness note, and the note, whatever tools it
    names; a context with none is as it was."""
    note = str(snapshots.note(["stock_level", "open_file"]))
    context = f"## Tools\n- stock_level\n\n{note}\n\n## Asking the user\nMost turns ask nothing."
    rest, found = snapshots.parted(context)
    assert found == note
    assert rest == "## Tools\n- stock_level\n\n## Asking the user\nMost turns ask nothing."
    assert snapshots.parted(f"## Tools\n- a\n\n{note}") == ("## Tools\n- a", note)
    assert snapshots.parted("## Tools\n- a") == ("## Tools\n- a", None)


def test_the_tools_a_replay_marked_are_read_back_from_their_marks() -> None:
    mark = snapshots.STALE.format(tool="get_stock")
    history = [
        Said(Speaker.TOOL, f"{mark}\n40", tool_call_id="a"),
        Said(Speaker.TOOL, "40", tool_call_id="b"),  # within its age: not marked
        Said(Speaker.USER, f"{mark} quoted"),  # a person's words are no mark
        Said(Speaker.TOOL, f"{mark}\n41", tool_call_id="c"),
    ]
    assert snapshots.marked(history) == ["get_stock"]


def test_a_result_said_is_aged_past_its_tools_max_age_and_never_for_a_static_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
    monkeypatch.setattr(snapshots, "now", lambda: at)
    ages = {"quote": 0.0, "price": 600.0, "lane_name": None}
    results = [
        ("quote", at - timedelta(seconds=1)),
        ("price", at - timedelta(minutes=5)),  # within its age
        ("lane_name", at - timedelta(days=9)),  # its values do not age
        ("quote", at - timedelta(hours=1)),
    ]
    assert snapshots.aged(results, ages.get) == ["quote"]
    assert snapshots.aged([("price", at - timedelta(hours=1))], ages.get) == ["price"]
