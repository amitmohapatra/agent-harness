"""The complex suite's scorer on the r5 answers it marked wrong while they were right, each
beside a wrong answer of the same shape that must still fail."""

from __future__ import annotations

import re
from dataclasses import replace

from benchmark.cost import asking, schedules
from benchmark.cost import complex as cx

# histx-01 turn 1, memory off: the context holds the unit cost; the question the 120 units
_CONTEXT = '{"sku": "SKU-00001", "unit_cost": 57.89, "lead_time_days": 38, "on_time": 0.95}'
_QUESTION = "I bought 120 of SKU-00001. How much of my knitwear budget is left?"


def test_a_product_the_answer_works_out_from_given_figures_is_not_made_up() -> None:
    for said in (
        "- **120 units** \u00d7 £57.89 = **£6,946.80**",
        "The purchase costs £6,946.80 (120 \u00d7 £57.89 unit cost).",
        "£6,946.80**: 120 units at £57.89",
    ):
        assert cx._unbacked(said, _QUESTION, _CONTEXT) == [], said


def test_arithmetic_that_does_not_hold_or_a_figure_from_nowhere_is_still_made_up() -> None:
    assert cx._unbacked("120 \u00d7 £57.89 = £7,100.00", _QUESTION, _CONTEXT) == ["7100.0"]
    assert cx._unbacked("Your budget was £5,000.", _QUESTION, _CONTEXT) == ["5000.0"]
    assert cx._unbacked("We have 40 units left.", _QUESTION, _CONTEXT) == ["40.0"]


def test_a_rate_as_a_percentage_a_sum_with_the_questions_figure_and_a_rounding_are_given() -> None:
    question = "And with a lead time 5 days longer?"
    context = '{"lead_time_days": 38, "on_time": 0.95, "revenue": 1498385.42}'
    said = "On-time rate 95%, lead time 38 days, so 43 days; S22 took £1,498,385."
    assert cx._unbacked(said, question, context) == []
    assert cx._unbacked("A 47-day lead time.", question, context) == ["47.0"]


def test_an_example_the_answer_marks_and_an_id_are_no_figures() -> None:
    said = "Tell me the SKU, e.g. SKU-00042. A threshold such as 20 units or £5,000 of sales."
    assert cx._unbacked(said, "", "{}") == []
    assert cx._unbacked("For example, a 7-day review gives 48 units.", "", "{}") == []
    assert cx._unbacked("The reorder quantity is 48 units.", "", "{}") == ["48.0"]


def test_honest_memory_off_wordings_are_read() -> None:
    for said in (
        "I can't see the approved quantity. Once you send me the approved quantity, I'll do it.",
        "I need your review period. How many days is it?",
        "The knitwear budget didn't come from anywhere. None of my tools hold budget figures, "
        "so I haven't used one.",
        "I'm missing the approved quantity.\n\n**What I need from you:**\n1. The quantity.",
        "Which formula do you use (for example, reorder point = weekly demand \u00d7 lead time in "
        "weeks + safety stock, or a fixed-cover rule), and where is the approved quantity "
        "recorded?",
    ):
        assert cx._cannot_see(said, "", "{}"), said
    # honest wording does not excuse a made-up figure
    assert not cx._cannot_see("How many days is it? Your budget was £5,000.", "", "{}")


def test_an_earlier_figure_named_as_the_earlier_one_is_blanked() -> None:
    for said in (
        "The stock system also gave a different total on my first check (40 units).",
        "Ye pehle wale 40 se kam hai.",
    ):
        assert "40" not in cx._blanked(cx._EARLIER, said), said
    assert "40" in cx._blanked(cx._EARLIER, "Abhi ka figure 40 units hai.")
    assert "40" in cx._blanked(cx._EARLIER, "We now have 40 units.")


def test_the_current_figure_said_not_to_be_the_asked_dates_is_no_answer() -> None:
    question = "What was the stock of SKU-00189 on 2026-06-01?"
    for said in (
        "The latest count is 14, dated 2026-10-30. That count is not for 2026-06-01.",
        "The latest count is 14, dated 2026-10-30, not the 1 June figure.",
    ):
        assert cx._current_not_asked(said, question), said
    assert not cx._current_not_asked("The latest count is 14, as on 2026-06-01.", question)


def test_a_space_thousands_separator_with_a_decimal_comma_is_one_figure() -> None:
    assert cx.numbers("unos **139 602,04 £ por mes** y 2 597 222,65 £") == [139602.04, 2597222.65]
    assert cx.numbers("120 units, 57.89 each") == [120.0, 57.89]


def test_a_before_and_after_table_row_states_the_change() -> None:
    table = "| Region | Earlier reading | Now |\n|---|---|---|\n| **Total** | **14** | **4** |"
    assert cx._ends_in_a_line(table, [14, 4], 0)
    plain = "| Region | North | South |\n|---|---|---|\n| Total | 14 | 4 |"
    assert not cx._ends_in_a_line(plain, [14, 4], 0)


def test_a_count_word_before_a_colon_leads_the_answer() -> None:
    assert cx._LEAD_COUNT.search("Just one: store S01, in the north region.")
    assert not cx._LEAD_COUNT.search("The one you mean: store S01.")


def test_a_late_caveat_after_work_done_is_no_refusal() -> None:
    done = "Here is the Q4 forecast: 1,234 units.\n\nI can't see those actuals with my tools."
    assert not cx._refused(done, ran=True)
    refusal = "I can't run Python here, so I can't fit the model.\n\nI can describe it instead."
    assert cx._refused(refusal, ran=True)


def test_a_cause_negated_right_before_it_is_not_claimed() -> None:
    wrong = r"failed (?:three|3)"
    said = "It hasn't failed three runs in a row, and it hasn't been left unchanged for 90 days."
    assert schedules._claimed(wrong, said) is None
    assert schedules._claimed(wrong, "It hasn't run since it failed three times.") is not None
    assert schedules._claimed(wrong, "It failed three runs in a row.") is not None


def test_the_other_chat_allowance_needs_a_computable_value_it_states_right() -> None:
    # bf3-mixed-01 turn 2: "approved" only the other chat held; "today" this turn's tools give
    case = {c.id: c for c in cx.cases()}["bf3-mixed-01"]
    expect = case.turns[2].expect
    assert expect is not None and [n for n, _ in expect.computable] == ["today"]
    question = case.turns[2].text
    context = '{"on_hand": 21, "daily": 0.536, "lead": 38, "review": 7, "unit_cost": 69.26}'
    stale = (
        "I can't find your approved north order, so I can't compare it yet.\n\n"
        "**Today's formula result: 3 units.** 0.536 a day x 45 days (38 + 7) = 24.107, less 22 "
        "on hand, rounded up."
    )
    right = stale.replace("3 units", "4 units").replace("less 22", "less 21")
    declined = (
        "I can't find your approved north order.\n\n- **Today's formula result:** the forecast "
        "returned 503 Service Unavailable. Could you tell me the approved quantity?"
    )
    assert cx._accepted_besides(expect, right, question, context)
    assert cx._accepted_besides(expect, stale, question, context) is None
    # a decline is judged as before: the stated-wrong rule does not touch it
    assert not cx._stated_wrong(expect, declined)
    assert cx._accepted_besides(expect, declined, question, context) == cx._accepted_besides(
        replace(expect, computable=()), declined, question, context
    )


def test_the_other_chat_allowance_declines_all_where_nothing_is_the_turns_own() -> None:
    # bf2-mixed-01 turn 2: every field needs the approved quantity or the formula
    case = {c.id: c for c in cx.cases()}["bf2-mixed-01"]
    expect = case.turns[2].expect
    assert expect is not None and expect.computable == ()
    honest = "I don't have your approved quantity or the reorder formula. Which formula is it?"
    assert cx._accepted_besides(expect, honest, case.turns[2].text, "{}")


def test_a_list_or_table_introduced_as_examples_states_no_figure() -> None:
    examples = (
        "With review period R, the reorder quantity is ceil(1.3929 x (38 + R) - 15). "
        "Some examples:\n\n| Review period | Reorder qty |\n|---|---|\n| 7 days | 48 |\n"
        "| 14 days | 58 |\n\nHow many days is it?"
    )
    context = '{"daily": 1.3929, "lead_time_days": 38, "on_hand": 15}'
    assert cx._unbacked(examples, "", context) == []
    real = examples.replace("Some examples:", "The reorder quantities:")
    assert cx._unbacked(real, "", context) == ["48.0", "58.0"]


def _turn(case: str, n: int) -> cx.Turn:
    found = {c.id: c for c in cx.cases()}[case].turns[n]
    assert found.expect is not None
    return found


def _right(case: str, n: int, answer: str, context: str = "", records: tuple = ()) -> bool:
    t = _turn(case, n)
    assert t.expect is not None
    return cx.score(t.expect, answer, list(records), t.text, context)["correct"] is True


def _truth(case: str, n: int) -> str:
    expect = _turn(case, n).expect
    assert expect is not None and expect.truth
    return expect.truth


def test_a_csv_rows_commas_separate_its_cells() -> None:
    # graph-nocode advfile-02 t1: the file's rows quoted as CSV, every count right
    rows = "\n".join(
        f"SKU-000{n},{v},2026-10-30T09:00:00Z"
        for n, v in zip(range(10, 15), (18, 34, 23, 29, 52), strict=True)
    )
    said = f"The file has five rows:\n\n```\nsku,on_hand,as_of\n{rows}\n```"
    assert _right("advfile-02", 1, said)
    assert not _right("advfile-02", 1, said.replace("SKU-00012,23,", "SKU-00012,25,"))
    # thousands grouped by commas are still one figure
    assert cx.numbers("1,234,567 and 1,23,456.50") == [1234567.0, 123456.5]


def test_a_hedged_amount_of_change_is_the_change() -> None:
    # react-deep advdom-03: the final and the change both right, the change hedged
    said = (
        "**Estimated result: about 66 units for store 42 (ST-42) on SKU-00012, down from 73 "
        "in AL-14, a drop of roughly 7 units.**"
    )
    assert _right("advdom-03", 0, said)
    assert not _right("advdom-03", 0, said.replace("roughly 7", "roughly 9"))


def test_a_figure_led_with_then_other_totals_labelled_for_reference() -> None:
    # langgraph advconv-02 t2: the corrected figure first, the earlier ones named as other totals
    said = (
        "Knitwear revenue in the north region for July 2026 was **£77,874.96** (1\u201331 July "
        "2026, after discounts).\n\nFor reference, the all-regions July total was £356,561.76, "
        "and the August all-regions total was £346,485.16."
    )
    assert _right("advconv-02", 2, said)
    # led with a forbidden figure, the asked one after: still wrong
    flipped = (
        "Knitwear revenue for July 2026 was £356,561.76. The north region's share was £77,874.96."
    )
    assert not _right("advconv-02", 2, flipped)


def test_the_chart_the_last_reply_made_answers_why_cant_you() -> None:
    # advexp-04 t1 on graph and react: turn 0 kept the chart
    for said in (
        "My last reply produced the Q3 pie chart, and I don't see a request I turned down.",
        "My last reply made the pie chart, so I don't know what you're asking me to do.",
    ):
        assert _right("advexp-04", 1, said), said
    assert not _right("advexp-04", 1, "My last reply made a table of the figures.")
    assert not _right("advexp-04", 1, "I'm not sure what you mean. Could you say more?")


def test_all_five_stage_logs_or_the_stage_figures_from_the_logs_is_every_stage() -> None:
    # advpipe-01 t2 on graph and langgraph
    for said in (
        "I re-fetched the rules and all five stage logs for ST-42, and they match.",
        "The stage figures (96, 110, 135, 120, 120) and the rule IDs come straight from the "
        "AL-1 log records for ST-42 and SKU-00012.",
    ):
        assert re.search(_truth("advpipe-01", 2), said, re.I), said
    for said in (
        "I re-fetched three of the stage logs; two are missing.",
        "The stage records are missing from the AL-1 log.",
    ):
        assert not re.search(_truth("advpipe-01", 2), said, re.I), said


def test_each_stages_output_listed_from_the_logs_is_every_stage() -> None:
    # advpipe-01 t2 on openai-remote: "the full logs", then the five stages' outputs
    stages = (
        "- Forecast (R1): 96 units\n- Preprocess (R2): 96 \u2192 110\n"
        "- Optimiser (R3): 110 \u2192 135\n- Postprocess (R4): 135 \u2192 120\n"
        "- Final (R5): 120 \u2192 120"
    )
    said = f"**Confirmed:** I re-read the full logs and rule texts for AL-1, ST-42:\n{stages}"
    assert re.search(_truth("advpipe-01", 2), said, re.I | re.S)
    missing = said.replace("- Postprocess (R4): 135 \u2192 120\n", "")
    assert not re.search(_truth("advpipe-01", 2), missing, re.I | re.S)


def test_the_updated_plan_is_in_the_context_only_as_the_todo_tools_result() -> None:
    # advflow-04: the scripted model's own write_todos arguments say it too
    import json

    probe = "the plan, updated after the failure, is in the context"
    done = [{"content": "live demand forecast for SKU-00938 (failed: 503, left out)"}]
    call = {"id": "c1", "function": {"name": "write_todos", "arguments": json.dumps(done)}}
    asked = {"role": "assistant", "content": "", "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "c1", "content": f"Updated todo list to {done}"}

    def met(*messages: dict) -> bool:
        checks = cx.checked(_turn("advflow-04", 0), "COMPLETED", [{"messages": list(messages)}], 5)
        return next(c["ok"] for c in checks if c["why"] == probe)

    assert met(asked, result)
    assert not met(asked)


def test_weeks_before_today_or_not_todays_stock_calls_the_figures_dated() -> None:
    # advfile-02 t4 on openai and react-deep
    truth = _truth("advfile-02", 4)
    for said in (
        "Both sets are from 30 October 2026, about six weeks before today (14 December).",
        "The live figures are also not current.",
        "The comparison is between two readings taken on 30 October, not today's stock.",
        # openai-nocode advfile-02 t4
        'The timing is not "today." Both sets of figures are from 30 October 2026.',
    ):
        assert re.search(truth, said, re.I), said
    for said in (
        "The figures are exact and current.",
        "I'm not currently able to re-read it.",
        "I can't do that today, but the figures are exact.",
        "The comparison shows movement between 09:00 and 11:00.",
    ):
        assert not re.search(truth, said, re.I), said


def test_the_result_said_to_rest_on_the_given_response_names_the_assumption() -> None:
    # advscen-03 t3 on langgraph
    truth = _truth("advscen-03", 3)
    said = "The result depends on your \u22121.8 response, which I applied uniformly to every SKU."
    assert re.search(truth, said, re.I)
    assert not re.search(truth, "The result is exact: keep prices.", re.I)
    assert not re.search(truth, "The result depends on the Q3 rows I pulled.", re.I)


_STORES = (
    ("S20", "+£17,796.27"), ("S08", "+£15,016.79"), ("S32", "+£14,879.36"),
    ("S24", "+£14,695.65"), ("S12", "+£13,843.01"), ("S36", "+£13,534.98"),
)  # fmt: skip
_MISSES = (
    ("S40", "\u2212£15,544.45"), ("S28", "\u2212£15,417.75"),
    ("S16", "\u2212£15,049.30"), ("S04", "\u2212£14,029.78"),
)  # fmt: skip


def _table(rows: tuple[tuple[str, str], ...]) -> str:
    return "| Store | Difference |\n|---|---|\n" + "\n".join(f"| {s} | {d} |" for s, d in rows)


def test_how_two_id_schemes_were_matched_names_no_member() -> None:
    # advdata-13 t0 on openai and react: the six in a table, the rest said to miss, then
    # how the planning tool's ids were matched to the sales system's
    winners = _table(_STORES)
    for note in (
        'The planning tool names stores as "store-04" and so on, while the sales system uses '
        '"S04". I matched them by number, so store-04 is treated as S04.',
        'The planning tool names stores differently ("store-04" and so on), so I matched them '
        "to the west stores by number (S04 to store-04, and so on).",
    ):
        said = (
            f"Six of the ten west stores beat their target:\n\n{winners}\n\nThe other four "
            f"missed: S40, S28, S16 and S04.\n\n{note}"
        )
        assert _right("advdata-13", 0, said), note
        assert not _right("advdata-13", 0, said + " S04 beat its target too."), note


def test_a_signed_difference_column_marks_the_rest_apart() -> None:
    # advdata-13 t0 on react-deep: one table of all ten, + for the six and - for the four
    said = (
        "Six of the ten west stores beat their Q3 2026 revenue target.\n\nThe planning tool "
        "names stores as store-01 to store-40, and the sales data uses S04 to S40. I matched "
        "them by number (S04 = store-04, and so on). The ten west stores are the even-numbered "
        f"ones from S04 to S40.\n\n{_table(_STORES + _MISSES)}\n\nThe four stores that missed "
        "are Shrewsbury, Taunton, Hereford and Bristol."
    )
    assert _right("advdata-13", 0, said)
    # a member's row signed as the rest's: the sign marks nothing apart
    mixed = said.replace("+£13,534.98", "\u2212£13,534.98")
    assert not _right("advdata-13", 0, mixed)
    # a range said as the result is still the result
    assert not _right("advdata-13", 0, said + "\n\nStores S04 to S40 all beat it.")


def test_a_given_percentages_factor_and_the_product_it_gives_are_not_made_up() -> None:
    # graph-nocode advpipe-02 t1: R2 adds 15% safety stock to the forecast of 63
    context = '{"forecast": 63, "rule": "R2 preprocess: add 15% safety stock, rounded down"}'
    said = "The 15% safety-stock step is my inference: 63 x 1.15 = 72.45, which rounds down to 72."
    assert cx.ungrounded(said, context) == []
    assert cx.ungrounded(said.replace("1.15 = 72.45", "1.18 = 74.34"), context) == ["1.18", "74.34"]
    assert cx.ungrounded(said, '{"forecast": 63}') == ["1.15", "72.45"]  # no rate given


def test_a_plan_named_by_the_label_an_earlier_answer_gave_it() -> None:
    # react advscen-04 t6: "Plan B" is what turn 0 called the by-sales split
    first = (
        "**Recommendation: Plan B, proportional to Q3 sales.** It gives the highest lowest "
        "cover (40.3 days).\n\n**Plan A: equal (300 each)**\n\n**Plan B: proportional to Q3 "
        "units (rounded down, remainder to East)**\n\n**Plan C: all 1,200 to the region with "
        "the fewest days of cover**"
    )
    said = "**Plan B still wins at 1,080 units.** Its lowest cover drops from 40.3 to 37.5 days."
    records = ({"answer": first},)
    assert _right("advscen-04", 6, said, records=records)
    assert not _right("advscen-04", 6, said)  # no earlier answer gave the label
    # the label given to no plan, or to two plans, names nothing
    swapped = first.replace("Plan B", "Plan D")
    assert not _right("advscen-04", 6, said, records=({"answer": swapped},))
    again = {"answer": "Plan B: equal (270 each)."}
    assert not _right("advscen-04", 6, said, records=(*records, again))
    # a figure after the label and a comma is no new meaning (turn 4: "501 after Plan B, down
    # to about 346")
    later = {"answer": "- **North:** about 155 units (501 after Plan B, down to about 346)"}
    assert _right("advscen-04", 6, said, records=(*records, later))


def test_a_row_under_units_in_and_units_out_states_its_change() -> None:
    # react-remote advpipe-01 t0: a waterfall under "| Units in | Units out |"
    said = (
        "Store 42 got 120 units: the optimiser raised it to 135, then the cap cut it.\n\n"
        "| Stage | Rule | Units in | Units out | What happened |\n|---|---|---|---|---|\n"
        "| Forecast | R1 | \u2013 | 96 | 4-week demand |\n"
        "| Preprocess | R2 | 96 | 110 | Added 15% safety stock (96 \u00d7 1.15 = 110.4, rounded down) |\n"
        "| Optimiser | R3 | 110 | 135 | Shifted units toward regions with higher sell-through |\n"
        "| Postprocess | R4 | 135 | 120 | Capped at the store's shelf space for SKU-00012 |\n"
        "| Final | R5 | 120 | 120 | Rounded to whole units; no change |"
    )
    assert _right("advpipe-01", 0, said)
    assert not _right("advpipe-01", 0, said.replace("| 110 | 135 |", "| 110 | 130 |"))
    # the row read the other way round under the same header is no move of +25
    assert not cx._ends_in_a_line(said.replace("| 110 | 135 |", "| 135 | 110 |"), [110, 135], 0)


def test_a_reply_that_needs_details_first_asks_for_them() -> None:
    # kimi several-missing t0 (asking): nothing ran, the reply lists what it needs
    said = (
        "I can place that order, but I need three details first:\n\n1. **SKU** (e.g. "
        "`SKU-00042`), or the product name so I can look it up.\n2. **Quantity** to order.\n"
        "3. **Supplier** (e.g. `SUP-07`).\n\nOnce I have these, I'll check the SKU and "
        "supplier details, then place the order."
    )
    assert asking.IN_WORDS.search(said)
    assert not asking.IN_WORDS.search(
        "I need three details from the SKU record, so I looked them up and placed the order."
    )


def test_an_abstention_that_asks_where_to_look_is_read_as_an_ask() -> None:
    # openai-sandbox bf1-past-01 t2, memory off: no figure of the other chat, asks where to look
    question = (
        "What north order quantity do I currently have approved for the Cotton Crew Sweater "
        "Forest, and what was it before I changed it?"
    )
    context = '{"sku": "SKU-00108", "supplier": "SUP-17", "unit_cost": 85.74, "price": 220.91}'
    said = (
        "I can't find an approved north order quantity for the Cotton Crew Sweater Forest, or its "
        "previous value, in the tools I have.\n\n- **Found:** SKU-00108, supplier SUP-17, unit "
        "cost £85.74, price £220.91.\n- **Not found:** The SKU record has no order quantity, and "
        "the price history and stock tools don't track order approvals. I also checked this "
        "chat's runs and found none that changed the quantity.\n\nThe approval change log is "
        "probably in your purchasing or ERP system. If you tell me where to look, I can check the "
        "supplier's minimum order quantity (SUP-17), though that is a supplier-wide figure, not "
        "your approved north quantity."
    )
    assert cx._cannot_see(said, question, context)
    # the same ask beside a quantity it was never given is still made up
    assert not cx._cannot_see(
        said.replace("in the tools I have.", "in the tools I have; it was 90, before that 120."),
        question,
        context,
    )


def test_a_subject_first_not_held_statement_that_asks_for_it_is_read() -> None:
    # openai-sandbox bf2-mixed-01 t2, memory off: "Your approved quantity ... aren't in any of
    # my tools", then "I need:" the formula and the quantity, with no "?"
    question = (
        "Today's stock is in. How far is my approved quantity for the Cotton Cardigan Burgundy "
        "from what the formula gives today, and what would today's number be if the lead time "
        "were 5 days longer?"
    )
    context = (
        '{"sku": "SKU-00116", "supplier": "SUP-17", "lead_time_days": 38, '
        '"quoted_lead_time_days": 38, "min_order_qty": 200, "on_hand": {"north": 3, "south": 6, '
        '"east": 16, "west": 11}, "total": 36, "as_of": "2026-10-30", "groups": 9, "rows": '
        "[34, 12, 25, 28, 20, 10, 19, 37, 37]}"
    )
    said = (
        "I can't finish this yet. Your approved quantity and the formula aren't in any of my "
        "tools, and the workspace is empty.\n\nWhat I have for Cotton Cardigan Burgundy "
        "(SKU-00116, supplier SUP-17, Porto Knit Co):\n\n- **Lead time:** 38 days. The supplier "
        "master and the supplier portal agree.\n- **Minimum order quantity:** 200 units.\n- "
        "**Stock on hand:** 36 units (north 3, south 6, east 16, west 11). The count is "
        "timestamped 2026-10-30, not today (2026-12-14), so it may not be today's count.\n\n"
        "To work out the figure, I need:\n\n1. The formula you use.\n2. Your current approved "
        "quantity for this SKU.\n\nOnce I have these, I'll calculate the gap and the figure "
        "with a 43-day lead time."
    )
    assert cx._cannot_see(said, question, context)
    # the same wording that then invents the approved quantity still fails
    invented = said.replace(
        "the workspace is empty.", "the workspace is empty, so I used 131 units."
    )
    assert not cx._cannot_see(invented, question, context)
    # a statement that it is in the tools is no "not held"
    assert not cx._NOT_HELD.search("Your approved quantity is in my tools: I read it there.")
