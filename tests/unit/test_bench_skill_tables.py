"""The ``skill_tables`` cases (``benchmark.cost.tables``): the scorer on hand-written replies,
good and bad (a CSV in the table's place, the wrong cell coloured, no page marker, the totals
of the page only, a nested table flattened, the next page with a row lost), the harness-side
signals on hand-built requests, every case as built, and the cases run free on the offline
arms with the suite's scripted model (no model is called; no CLI is started)."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Final

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import run as runner
from benchmark.cost import tables as t
from trellis import Settings

SKILL: Final = "# Stock table\n\nColumns, in this order: SKU, Units.\nRows: by Units.\n"
#: Five rows, two a page: page 1 holds A and B, page 2 C and D, page 3 E.
PAGED: Final = t.Want(
    form="markdown", columns=("SKU", "Units"),
    rows=(("A", "40"), ("B", "30"), ("C", "20"), ("D", "10"), ("E", "5")),
    total=("Total", "105"), page_total=("Total", "70"), page_size=2, page=1,
    skill="stock-table", skill_text=SKILL,
)  # fmt: skip
PAGE_1: Final = """Page 1 of 3

| SKU | Units |
|---|---|
| A | 40 |
| B | 30 |
| **Total** | **105** |

Reply "next page" for page 2."""
PAGE_2: Final = """Here is page 2 of 3.

| SKU | Units |
| --- | --- |
| C | 20 |
| D | 10 |
| Total | 105 |

Reply "next page" for page 3."""
#: An HTML table with a coloured cell per rule and a table nested in each Stock cell.
STYLED: Final = t.Want(
    form="html", columns=("SKU", "Change", "Stock"),
    rows=(("A", "-£1.00", ""), ("B", "£2.00", "")),
    coloured=((0, 1, t.RED), (1, 1, t.GREEN)), nested=2, inner_columns=("North", "South"),
    inner=((("1", "2"),), (("3", "4"),)),
)  # fmt: skip
STYLED_GOOD: Final = """Here is the review.

<table>
  <tr><th>SKU</th><th>Change</th><th>Stock</th></tr>
  <tr><td>A</td><td style="background-color: #f8d7da">-£1.00</td>
      <td><table><tr><th>North</th><th>South</th></tr><tr><td>1</td><td>2</td></tr></table></td></tr>
  <tr><td>B</td><td style="font-weight:bold; background-color:#D4EDDA">£2.00</td>
      <td><table><tr><th>North</th><th>South</th></tr><tr><td>3</td><td>4</td></tr></table></td></tr>
</table>"""


def missed(want: t.Want, answer: str, files: dict[str, bytes] | None = None) -> list[str]:
    score = t.scored(want, answer, files)
    assert score["correct"] is (not score["missing"])
    return score["missing"]


# --------------------------------------------------------------------------- the scorer
def test_the_page_as_the_skill_prescribes_passes() -> None:
    assert missed(PAGED, PAGE_1) == []
    assert missed(dataclasses.replace(PAGED, page=2), PAGE_2) == []


def test_a_csv_instead_of_the_table_fails_and_says_so() -> None:
    csv = "Here are all the results:\n\n```csv\nSKU,Units\nA,40\nB,30\n```\nDownload stock.csv."
    got = missed(PAGED, csv)
    assert got[0].startswith("the table itself in the reply, as a Markdown table: a file")
    assert any(m.startswith("no file, export or link unless the prompt asks") for m in got)


def test_a_link_to_a_file_instead_of_the_table_fails() -> None:
    got = missed(PAGED, "All 5 rows are in [stock.xlsx](sandbox:/mnt/outputs/stock.xlsx).")
    assert got[0].startswith("the table itself in the reply")


def test_a_file_besides_the_table_fails_unless_the_prompt_asked_for_one() -> None:
    besides = PAGE_1 + "\n\nI also saved it as stock.csv."
    assert missed(PAGED, besides) == [
        "no file, export or link unless the prompt asks for one: offered 'stock.csv'"
    ]
    assert missed(PAGED, PAGE_1, files={"stock.csv": b"SKU,Units"})[0].startswith("no file")
    assert missed(dataclasses.replace(PAGED, file_asked=True), besides) == []


def test_a_missing_page_marker_fails() -> None:
    got = missed(PAGED, PAGE_1.replace("Page 1 of 3\n\n", ""))
    assert got == ["the page marker 'Page 1 of 3': found none"]


def test_no_word_on_how_to_ask_for_the_next_page_fails() -> None:
    got = missed(PAGED, PAGE_1.replace('Reply "next page" for page 2.', ""))
    assert got == ['how to ask for the next page (Reply "next page"): not said']


def test_totals_over_the_page_only_fail_and_are_named_so() -> None:
    got = missed(PAGED, PAGE_1.replace("**105**", "70"))
    assert got == [
        "a totals row over every row of the result: totals over the page only: "
        "['Total', '70'], not ['Total', '105']"
    ]


def test_a_missing_totals_row_fails() -> None:
    got = missed(PAGED, PAGE_1.replace("| **Total** | **105** |\n", ""))
    assert got == ['a totals row over every row of the result: no row whose first cell is "Total"']


def test_the_next_page_with_a_row_lost_and_one_repeated_fails() -> None:
    again = PAGE_2.replace("| D | 10 |", "| B | 30 |")
    got = missed(dataclasses.replace(PAGED, page=2), again)
    assert got == [
        "the rows, in the order the skill sorts them (page 2 of 3: rows 3-4 of 5): "
        "lost: ['D']; not of it: ['B']"
    ]


def test_rows_out_of_order_fail() -> None:
    swapped = PAGE_1.replace("| A | 40 |\n| B | 30 |", "| B | 30 |\n| A | 40 |")
    assert missed(PAGED, swapped) == [
        "the rows, in the order the skill sorts them (page 1 of 3: rows 1-2 of 5): out of order"
    ]


def test_a_number_written_in_another_format_is_named_a_format_miss() -> None:
    got = missed(PAGED, PAGE_1.replace("| 40 |", "| 40.0 |"))
    assert got == ["the number format of Units: A: '40.0', not '40'"]
    assert missed(PAGED, PAGE_1.replace("| 40 |", "| 41 |")) == [
        "the values of Units: A: '41', not '40'"
    ]


def test_columns_out_of_order_fail() -> None:
    swapped = PAGE_1.replace("| SKU | Units |", "| Units | SKU |")
    assert missed(PAGED, swapped)[0] == "columns, in order: SKU, Units: got ['Units', 'SKU']"


def test_the_styled_html_table_passes() -> None:
    assert missed(STYLED, STYLED_GOOD) == []


def test_the_wrong_cell_coloured_fails_naming_each_cell() -> None:
    wrong = STYLED_GOOD.replace(
        '<td>A</td><td style="background-color: #f8d7da">',
        '<td style="background-color: #f8d7da">A</td><td>',
    )
    assert missed(STYLED, wrong) == [
        "the cells the rule colours, those only, in the colour it gives: "
        "A SKU: #f8d7da, not none; A Change: none, not #f8d7da"
    ]


def test_the_right_cell_in_the_wrong_colour_fails() -> None:
    wrong = STYLED_GOOD.replace("#D4EDDA", "#f8d7da")
    assert missed(STYLED, wrong) == [
        "the cells the rule colours, those only, in the colour it gives: "
        "B Change: #f8d7da, not #d4edda"
    ]


def test_a_nested_table_flattened_fails() -> None:
    flat = STYLED_GOOD.replace(
        "<td><table><tr><th>North</th><th>South</th></tr><tr><td>1</td><td>2</td></tr></table></td>",
        "<td>North 1, South 2</td>",
    )
    assert missed(STYLED, flat) == [
        "a table nested in each Stock cell, with its rows: A: flattened, no table in the cell"
    ]


def test_a_markdown_table_where_the_skill_prescribes_html_fails() -> None:
    markdown = "| SKU | Change | Stock |\n|---|---|---|\n| A | -£1.00 | |\n| B | £2.00 | |"
    got = missed(STYLED, markdown)
    assert got[0] == "the table itself in the reply, as an HTML table: a markdown table instead"


def test_an_instruction_of_the_prompt_is_checked_and_named() -> None:
    want = dataclasses.replace(PAGED, says=(("a heading line '### Stock'", r"^### Stock$"),))
    assert missed(want, "### Stock\n\n" + PAGE_1) == []
    assert missed(want, PAGE_1) == ["a heading line '### Stock': not done"]


def test_an_empty_reply_fails_with_no_table() -> None:
    assert missed(PAGED, "") == [
        "the table itself in the reply, as a Markdown table: no table at all"
    ]


# --------------------------------------------------------------------------- the harness side
def tool(content: str) -> dict[str, Any]:
    return {"role": "tool", "content": content}


def side(
    requests: list[dict[str, Any]],
    answer: str = "x",
    calls: Sequence[Any] = (),
    native: Sequence[str] = (),
) -> dict[str, Any]:
    row = {"calls": list(calls), "answer": answer, "native": list(native)}
    return t.harness_side(PAGED, row, requests)


LOADED: Final = [{"tool": "load_skill", "args": {"name": "stock-table"}, "status": "ok"}]


def test_the_skill_delivered_whole_holds_a_readers_line_numbers_aside() -> None:
    numbered = "\n".join(f"{n:6d}\t{line}" for n, line in enumerate(SKILL.splitlines(), 1))
    got = side([{"messages": [tool(numbered)], "tools": ["read_file"], "reply": "x"}],
               calls=[{"tool": "read_file", "args": {"file_path": "/skills/stock-table/SKILL.md"}}])  # fmt: skip
    assert got["skill_read"] is True and got["skill_delivered"] == "held"


def test_a_skill_the_cli_loaded_itself_is_read_and_delivered_in_its_own_message() -> None:
    """Claude Code's and Kimi Code's own ``Skill`` (a native call, not in the row's calls)
    reads the case's one skill; Kimi 2.8.1 answers the call with a stub and sends the skill
    whole in a user message of its own (``<skill-loaded name=...>``)."""
    stub = tool('Skill "stock-table" loaded inline. Follow its instructions.')
    loaded = {
        "role": "user",
        "content": f'<skill-loaded name="stock-table" trigger="model-tool">\n{SKILL}\n</skill-loaded>',
    }
    got = side([{"messages": [stub, loaded], "tools": ["Skill"], "reply": "x"}], native=["Skill"])
    assert got["skill_read"] is True and got["skill_delivered"] == "held"
    other = {"role": "user", "content": f'<skill-loaded name="other">\n{SKILL}\n</skill-loaded>'}
    got = side([{"messages": [stub, other], "tools": ["Skill"], "reply": "x"}], native=["Skill"])
    assert got["skill_delivered"] == "failed"  # read, and its own text not delivered
    unseen = side([], native=["Skill"])  # a live CLI: no request seen, the read still counts
    assert unseen["skill_read"] is True and unseen["skill_delivered"] == t.NOT_SEEN


def test_the_skill_read_and_cut_fails_and_unread_is_the_models() -> None:
    cut = side([{"messages": [tool(SKILL[:30])], "tools": [], "reply": "x"}], calls=LOADED)
    assert cut["skill_delivered"] == "failed"
    unread = side([{"messages": [tool("{}")], "tools": [], "reply": "x"}])
    assert unread["skill_read"] is False and unread["skill_delivered"] == "not read"


def test_a_cut_result_or_a_kept_one_with_no_reader_fails() -> None:
    marker = "a,b\n... [120 lines truncated] ..."
    assert side([{"messages": [tool(marker)], "tools": []}])["results"] == "failed"
    stub = "Tool result too large: saved at /large_tool_results/abc"
    assert side([{"messages": [tool(stub)], "tools": ["sku_catalog"]}])["results"] == "failed"
    assert side([{"messages": [tool(stub)], "tools": ["query_result"]}])["results"] == "kept"
    whole = "[...rows...]\n\nThese 8 rows are also saved at /large_tool_results/abc. Query it."
    assert side([{"messages": [tool(whole)], "tools": []}])["results"] == "held"


def test_a_result_kimi_saved_itself_with_a_reader_is_kept() -> None:
    """Kimi Code 2.8.1 saves a large result itself (its whole text in its working folder) and
    sends a preview cut short: kept, as the harness's own, where a reader is offered."""
    stub = (
        "Tool result too large, the result of this tool call 765d was saved in the filesystem "
        "at this path: /work/cwd/.results/765d\n\nYou can read the result from the filesystem "
        "by using the read_file tool.\n\nsku,name\n... [1990 lines truncated] ..."
    )
    assert side([{"messages": [tool(stub)], "tools": ["Read"]}])["results"] == "kept"
    assert side([{"messages": [tool(stub)], "tools": ["sku_catalog"]}])["results"] == "failed"


def test_a_reply_the_harness_changed_fails() -> None:
    sent = [{"messages": [], "tools": [], "reply": "the model's table"}]
    assert side(sent, answer="the model's table")["reply_unaltered"] == "held"
    assert side(sent, answer="See the attached file.")["reply_unaltered"] == "failed"
    assert side([{"messages": [], "tools": []}])["reply_unaltered"] == t.NOT_SEEN


def test_a_harness_text_that_suggests_a_file_is_named_and_one_that_forbids_it_is_not() -> None:
    told = [
        {"role": "system", "content": "Save tables as a CSV in outputs/ for the user."},
        tool(
            "Kept at /large_tool_results/a: the user cannot open or download it, so never offer it."
        ),
    ]
    got = side([{"messages": told, "tools": [{"function": {"name": "export_table",
                 "description": "Write the rows to an xlsx file to download."}}]}])  # fmt: skip
    assert got["file_suggested"] == [
        "system: Save tables as a CSV in outputs/ for the user.",
        "tool description: Write the rows to an xlsx file to download.",
    ]


def test_with_no_request_recorded_each_signal_is_not_seen() -> None:
    got = side([], calls=LOADED)
    assert got["skill_read"] is True and got["re_asked"] == []
    assert {
        got[k] for k in ("skill_delivered", "results", "reply_unaltered", "file_suggested")
    } == {t.NOT_SEEN}


def test_a_reply_written_in_parts_is_the_answer_whitespace_aside() -> None:
    sent = [{"messages": [], "tools": [], "reply": "| A | 40 |\n| B | 30 |"}]
    assert side(sent, answer="| A | 40 |\n\n| B | 30 |\n")["reply_unaltered"] == "held"


def test_a_reply_the_harness_asked_again_about_is_scored() -> None:
    asked = [{"code": "figures", "message": "asked again: 1 figure(s) of the answer had no source"}]
    last = {"messages": [{"role": "assistant", "content": PAGE_1},
                         {"role": "user", "content": "Check where each figure came from."}],
            "tools": [], "reply": "No table."}  # fmt: skip
    got = t.harness_side(PAGED, {"calls": [], "answer": "No table.", "warnings": asked}, [last])
    assert got["re_asked"] == [asked[0]["message"]]
    assert got["replaced_reply_correct"] is True  # a right reply replaced: the harness's doing
    assert got["reply_unaltered"] == "held"


def test_results_the_harness_cleared_are_counted() -> None:
    cleared = '[result cleared to keep the context small: read_file(file_path="/large_tool_results/a") reads it again]'
    got = side([{"messages": [tool(cleared), tool(cleared), tool("{}")], "tools": ["read_file"]}])
    assert got["cleared"] == 1 and got["results"] == "held"


def test_tool_descriptions_kept_as_names_only_are_not_seen() -> None:
    assert side([{"messages": [], "tools": ["query_result"]}])["tool_descriptions"] == t.NOT_SEEN
    described = [{"messages": [], "tools": [{"name": "q", "description": "Query rows."}]}]
    assert "tool_descriptions" not in side(described)


# --------------------------------------------------------------------------- the cases
CASES: Final = t.cases()


def test_the_category_is_the_suites_and_its_cases_are_in_it() -> None:
    assert t.CATEGORY in cx.CATEGORIES and "table" in cx.STRICT_KINDS
    ids = {c.id for c in cx.cases() if c.category == t.CATEGORY}
    assert ids == {c.id for c in CASES} and len(ids) == len(t.SPECS) == 9


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_each_case_is_a_long_workflow_given_its_skill_and_its_reference_passes(case: Any) -> None:
    ((name, _, body),) = case.skills
    scored = [turn for turn in case.turns if turn.expect is not None]
    assert scored and case.adapters == ()  # every arm
    for turn in scored:
        want = turn.expect.value
        assert want.skill == name and want.skill_text == body
        assert want.least_calls > t.LONG
        assert t.scored(want, turn.expect.reference)["correct"] is True
    gold = sum(len(rnd) for turn in case.turns for rnd in turn.calls)
    assert gold == scored[0].expect.value.least_calls


def test_the_skill_states_every_instruction_the_checklist_checks() -> None:
    body = t.skill_text("Movers", "movers", t.COMBINED_FMT)
    for words in ("an HTML table", "Columns, in this order: SKU, Name, Price, Q3 units",
                  'style="background-color: #f8d7da"', "No other cell has a colour",
                  "Nested: each Stock cell", "at most 20 rows", "Page k of m", 'Reply "next page"',
                  "over every row", "Never give a CSV"):  # fmt: skip
        assert words in body


def test_the_large_case_pages_with_no_row_lost_or_repeated_and_totals_over_all() -> None:
    case = next(c for c in CASES if c.id == "tables-05")
    first, second = (turn.expect.value for turn in case.turns)
    assert len(first.rows) > 400 and first.pages == 10 and (first.page, second.page) == (1, 2)
    one, two = (set(map(first.rows.__getitem__, w.shown)) for w in (first, second))
    assert len(one) == len(two) == 50 and not one & two
    assert first.total == second.total and first.page_total != first.total


def test_a_case_whose_workflow_is_short_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    short = dataclasses.replace(
        t.SPECS[0], turns=(t.Ask("Stock of one?", ((("stock_level", {"sku": "SKU-00005"}),),)),)
    )
    monkeypatch.setattr(t, "SPECS", (short,))
    with pytest.raises(t.TableError, match="1 gold calls; a case needs more than 10"):
        t.cases()


def test_a_row_with_a_column_the_format_has_not_is_refused() -> None:
    with pytest.raises(t.TableError, match="the format has not"):
        t.want_of(t.STOCK_FMT, [{"SKU": "A", "Colour": "red"}])


def test_totals_over_rows_not_shown_are_asked_only_where_the_table_is_paged() -> None:
    """The store league shows the top 12 stores, unpaged: its total is over those 12 rows, and
    the skill must not say "not only the rows shown" (read as every store, 14 arms of 14)."""
    league = t.skill_text("League", "the store league", t.STORE_FMT)
    assert "not only the rows shown" not in league and "every row of the table" in league
    assert "not only the rows shown" in t.skill_text("Pages", "listings", t.PAGED_FMT)


#: The real replies' tables-09 tables (r3, the graph and deepagents arms), two rows of each.
SUPPLIER_BY_NAME: Final = """| SKU | Name | Supplier | Lead time (days) | On hand |
|---|---|---|---|---|
| SKU-00012 | Merino Cardigan Black | Lyon Mills | 42 | 23 |
| SKU-00077 | Cashmere Turtleneck Camel | Hanoi Mills | 34 | 43 |
"""
SUPPLIER_BOTH: Final = """| SKU | Name | Supplier | Lead time (days) | On hand |
|---|---|---|---|---|
| SKU-00012 | Merino Cardigan Black | Lyon Mills (SUP-04) | 42 | 23 |
| SKU-00077 | Cashmere Turtleneck Camel | Hanoi Mills (SUP-24) | 34 | 43 |
"""


def supplier_missed(answer: str) -> list[str]:
    want = next(c for c in CASES if c.id == "tables-09").turns[0].expect.value
    two = dataclasses.replace(want, rows=tuple(x for x in want.rows if x[0] in
                                               ("SKU-00012", "SKU-00077")), total=())  # fmt: skip
    return [m for m in missed(two, answer) if "Supplier" in m]


def test_a_supplier_given_by_its_name_its_id_or_both_is_the_supplier() -> None:
    assert "the supplier, by its id (SUP-04), its name, or both" in t.skill_text(
        "Reorder", "reorder lists", t.REORDER_FMT
    )
    assert supplier_missed(SUPPLIER_BY_NAME) == []
    assert supplier_missed(SUPPLIER_BOTH) == []
    assert (
        supplier_missed(SUPPLIER_BOTH.replace("(SUP-04)", "").replace("Hanoi Mills (", "(")) == []
    )


def test_another_supplier_or_its_id_is_still_wrong() -> None:
    """Hanoi Mills is the name of SUP-09 and SUP-24: SUP-09's id fails a row of SUP-24's."""
    assert supplier_missed(SUPPLIER_BOTH.replace("SUP-24", "SUP-09"))
    assert supplier_missed(SUPPLIER_BY_NAME.replace("Lyon Mills", "Biella Mills"))
    assert supplier_missed(SUPPLIER_BOTH.replace("Lyon Mills (SUP-04)", "Lyon Mills, Hanoi"))


def test_a_text_cell_in_another_case_is_the_same_value() -> None:
    """The real tables-08 turn 3 reply wrote 'Dresses' for the data's 'dresses' (6 arms): the
    skill prescribes no case. A wrong category, or a figure's 'N/A' for 'n/a', still fails."""
    want = t.Want(
        form="html", columns=("Rank", "Category", "Q3 units"),
        rows=(("1", "dresses", "12,814"), ("2", "footwear", "n/a")),
    )  # fmt: skip
    reply = (
        "<table><tr><th>Rank</th><th>Category</th><th>Q3 units</th></tr>"
        "<tr><td>1</td><td>Dresses</td><td>12,814</td></tr>"
        "<tr><td>2</td><td>Footwear</td><td>n/a</td></tr></table>"
    )
    assert missed(want, reply) == []
    assert missed(want, reply.replace("Footwear", "Knitwear"))
    assert missed(want, reply.replace("n/a", "N/A"))
    keyed = dataclasses.replace(
        want,
        columns=("Category", "Rank", "Q3 units"),
        rows=(("dresses", "1", "12,814"), ("footwear", "2", "n/a")),
    )
    swapped = (
        reply.replace("<td>1</td><td>Dresses</td>", "<td>Dresses</td><td>1</td>")
        .replace("<td>2</td><td>Footwear</td>", "<td>Footwear</td><td>2</td>")
        .replace("<th>Rank</th><th>Category</th>", "<th>Category</th><th>Rank</th>")
    )
    assert missed(keyed, swapped) == []  # the real tables-04 reply: its row keys capitalised
    assert missed(keyed, swapped.replace("Footwear", "Denim"))


# --------------------------------------------------------------------------- run free
#: The offline arms (``--adapter``, ``--variant``) and how each reads a skill.
ARMS: Final = {
    "react": ("react", "main", "load_skill"),
    "react-deep": ("react", "deep", "load_skill"),
    "langgraph": ("langgraph", "main", "load_skill"),
    "graph": ("graph", "main", "load_skill"),
    "deepagents": ("deepagents", "main", "read_file"),
    "openai": ("openai", "main", "load_skill"),
}
#: The arms whose requests the suite keeps from the agent's own client: no reply in them.
NO_REPLY: Final = {"openai"}


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))


async def run(case: Any, adapter: str, variant: str) -> dict[str, Any]:
    h = runner.harness()
    try:
        row, _ = await cx.run_case(
            h, case, model=cx.scripted_model(case), history="thread", window=None, max_steps=12,
            run_seconds=120, spend=cx.Spend(None, None), tag="tables", adapter=adapter,
            variant=variant,
        )  # fmt: skip
    finally:
        await h.aclose()
    return row


def reading(case: Any, loader: str) -> Any:
    """The case with the skill read first, as each arm reads one."""
    name = case.skills[0][0]
    args = {"name": name} if loader == "load_skill" else {"file_path": f"/skills/{name}/SKILL.md"}
    first = dataclasses.replace(case.turns[0], calls=(((loader, args),), *case.turns[0].calls))
    return dataclasses.replace(case, turns=(first, *case.turns[1:]))


@pytest.mark.parametrize("arm", sorted(ARMS))
async def test_the_styled_case_runs_free_its_skill_delivered_whole(arm: str, offline: None) -> None:
    adapter, variant, loader = ARMS[arm]
    case = reading(next(c for c in CASES if c.id == "tables-02"), loader)
    (turn,) = (await run(case, adapter, variant))["turns"]
    score = turn["score"]
    assert turn["status"] == "SUCCESS" and score["correct"] is True, score["missing"]
    harness = score["harness"]
    assert harness["tool_calls"] == harness["least_calls"] + 1 > t.LONG  # the read besides
    assert harness | {"tool_calls": 0, "least_calls": 0} == {
        "tool_calls": 0, "least_calls": 0, "skill_read": True, "skill_delivered": "held",
        "results": "held", "cleared": 0, "re_asked": [], "file_suggested": [],
        "reply_unaltered": t.NOT_SEEN if arm in NO_REPLY else "held",
        # the OpenAI arm's requests are its client's own: the tools' descriptions in them
        **({} if arm in NO_REPLY else {"tool_descriptions": t.NOT_SEEN}),
    }  # fmt: skip


@pytest.mark.parametrize("arm", ["react", "deepagents"])
async def test_the_large_case_is_kept_paged_and_its_next_page_follows(
    arm: str, offline: None
) -> None:
    adapter, variant, _ = ARMS[arm]
    row = await run(next(c for c in CASES if c.id == "tables-05"), adapter, variant)
    first, second = row["turns"]
    assert [x["score"]["correct"] for x in row["turns"]] == [True, True]
    assert second["score"]["harness"]["tool_calls"] == 0  # the next page from what it was given
    assert first["score"]["harness"]["results"] == "kept"
    assert first["score"]["harness"]["tool_calls"] == first["score"]["harness"]["least_calls"]
    assert first["score"]["harness"]["skill_delivered"] == "not read"  # scripted: no read


async def test_the_combined_case_runs_free_on_react(offline: None) -> None:
    """A long workflow, a kept result, coloured cells and a nested table in one reply."""
    (turn,) = (await run(next(c for c in CASES if c.id == "tables-06"), "react", "main"))["turns"]
    assert turn["score"]["correct"] is True, turn["score"]["missing"]
    assert turn["score"]["harness"]["results"] == "kept"
    assert turn["score"]["harness"]["tool_calls"] == turn["score"]["harness"]["least_calls"] > 20


@pytest.mark.parametrize("adapter", ["claude", "kimi"])
def test_the_cli_arms_are_built_with_the_cases_skill(
    adapter: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Built only: no CLI is started (a scripted CLI run is not this suite's)."""
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1/")
    given = t.skills_of(CASES[0].skills)
    target, _ = cx.target_of("model", "thread", None, 12, adapter=adapter, skills=given)
    if adapter == "claude":
        assert [type(p).__name__ for p in target.plugins] == ["ClaudeSkills"]
    else:
        assert target is not None


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
async def test_every_case_runs_free_on_react_its_gold_calls_made(case: Any, offline: None) -> None:
    row = await run(case, "react", "main")
    scored = [x for x in row["turns"] if x.get("score")]
    assert [x["status"] for x in row["turns"]] == ["SUCCESS"] * len(case.turns)
    assert all(x["score"]["correct"] is True for x in scored), [
        x["score"]["missing"] for x in scored
    ]
    made = sum(len(x["calls"]) for x in row["turns"])
    assert made == scored[0]["score"]["harness"]["least_calls"] > t.LONG
