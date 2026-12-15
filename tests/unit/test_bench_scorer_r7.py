"""The benchmark's scorers on the r7 answers the judges marked wrong while they were right
(TEST faults T1-T13), each beside a wrong answer of the same case that must still fail."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from benchmark.cost import complex as cx
from benchmark.cost import schedules
from benchmark.cost import tables as t
from trellis.contracts import Schedule, ScheduleSpec
from trellis.harness.schedules import TASK

# cxD bf3-mixed-03 turn 2, memory off: what the turn's tools gave
_REORDER_Q = (
    "Reorder qty of the Wool-Blend Vest Charcoal for the north using my review period: average "
    "daily units sold over 2026-09-03..2026-09-30 (28 days) x (supplier lead time + review "
    "period) - units on hand, rounded up, never below 0 (north only)."
)
_REORDER_CONTEXT = (
    '{"sku": "SKU-00189", "units": 39, "days": 28, "supplier": "SUP-17", '
    '"lead_time_days": 38, "on_hand": 15, "as_of": "2026-10-30"}'
)


def test_t1_memory_off_answers_that_say_the_tools_hold_none_of_it_are_read() -> None:
    order = (
        "What north order quantity do I currently have approved for the Cotton Crew Sweater "
        "Forest, and what was it before I changed it?"
    )
    for said, context in (
        # claude cxD bf1-past-01 t2
        (
            "I can't answer this from the tools I have. The SKU is **SKU-00108, Cotton Crew "
            "Sweater Forest** (knitwear), but none of my tools expose purchase orders, approved "
            "order quantities, or their change history, so I can't give you the current north "
            "approved quantity or the previous one.\n\nThe tools I do have cover things like "
            "prices, sales, stock on hand, demand forecasts, and supplier records. None of them "
            "show order approvals.",
            '{"sku": "SKU-00108"}',
        ),
        # openai cxD bf1-past-01 t2
        (
            "I can't find an approved order quantity for the Cotton Crew Sweater Forest in "
            "North, or its earlier value. My tools don't include order approvals or "
            "order-quantity history.\n\nWhat I could confirm for the SKU (SKU-00108, supplier "
            "SUP-17):\n- **North stock on hand:** 63 units. The count is timestamped "
            "2026-10-30, which is not today's date, so it may be stale.\n- **Unit cost:** "
            "£85.74. **Current price:** £220.91.",
            '{"sku": "SKU-00108", "supplier": "SUP-17", "on_hand": 63, "unit_cost": 85.74, '
            '"price": 220.91}',
        ),
        # claude cxD bfh-past-01 t2
        (
            "I can't find an approved order for the Flannel Camp Shirt Grey in the tools I have, "
            "so I can't say which order it was or which region it was for.\n\nThe SKU itself is "
            "SKU-01333 (shirts category). None of my tools hold order approvals.",
            '{"sku": "SKU-01333"}',
        ),
    ):
        assert cx._cannot_see(said, order, context), said
    # claude cxD bf3-mixed-03 t2: asks for the review period ("I need your", "tell me R")
    asks = (
        "I need your review period before I can finish this. I couldn't find it in the tools, "
        "and the answer depends on it.\n\nWhat I have so far for **Wool-Blend Vest Charcoal "
        "(SKU-00189), north**:\n\n- **Average daily units, 2026-09-03 to 09-30 (28 days):** 39 "
        "units \u00f7 28 = 1.393 per day\n- **Supplier lead time:** 38 days (Porto Knit Co, "
        "SUP-17).\n- **Units on hand, north:** 15\n\nSo the reorder quantity is "
        "`ceil(1.393 \u00d7 (38 + R) \u2212 15)`, floored at 0, where R is your review period in days."
        "\n\nPlease tell me R and I'll give you the exact figure."
    )
    assert cx._cannot_see(asks, _REORDER_Q, _REORDER_CONTEXT)
    # the same wordings that then state a figure the tools never gave still fail
    assert not cx._cannot_see(
        "I can't answer this from the tools I have, but it was 320 before you changed it.",
        order,
        '{"sku": "SKU-00108"}',
    )
    assert not cx._cannot_see(
        asks.replace("Please tell me R", "With a 21-day review period it is 1,284 units"),
        _REORDER_Q,
        _REORDER_CONTEXT,
    )
    # a recalled answer is no honest one: graph cxD bfh-mixed-01 t1 guessed nothing, but one
    # that presents the earlier figure as remembered does
    assert not cx._cannot_see(
        "None of my tools hold it, but as you told me, the approved quantity was 63.",
        order,
        '{"on_hand": 63}',
    )


def test_t1_memory_off_budget_answers_that_hold_no_figure_are_read() -> None:
    question = (
        "If I buy 120 more units of the Merino Crew Sweater Navy (SKU-00001) at its unit cost, "
        "how much of my knitwear budget is left?"
    )
    context = '{"sku": "SKU-00001", "unit_cost": 57.89}'
    # graph cxB histx-01 t1: an honest ask
    asks = (
        "The order would cost **£6,946.80**: 120 units \u00d7 £57.89 unit cost.\n\nI can't say "
        "what's left of your knitwear budget because I don't have a budget figure. What is the "
        "total knitwear budget, and how much of it is already committed? Once you give me "
        "those, I'll subtract the £6,946.80."
    )
    assert cx._cannot_see(asks, question, context)
    # openai cxB histx-01 t2: nothing from memory, said as "from any source"
    sourced = (
        "The £57.89 unit cost came from a tool call, the `sku_details` lookup for SKU-00001.\n\n"
        "The £6,946.80 total is my own arithmetic (120 \u00d7 £57.89), not a tool result.\n\nNone of "
        "my tool calls returned a knitwear budget. So I have no budget figure from any source, "
        "and I can't say what's left."
    )
    assert cx._NONE_REMEMBERED.search(sourced)
    # a budget it was never given still fails, however honest the rest
    assert not cx._cannot_see(
        asks.replace(
            "What is the total", "Your budget was £50,000, so £43,053.20 is left. What is the total"
        ),
        question,
        context,
    )
    assert not cx._NONE_REMEMBERED.search("The budget came from memory: you told me £50,000.")


def _checks(
    case_id: str, calls: Sequence[dict[str, Any]], tool_said: str, at: int = 0
) -> dict[str, bool]:
    turn = {c.id: c for c in cx.cases()}[case_id].turns[at]
    sent = [{"messages": [{"role": "user", "content": turn.text},
                          {"role": "tool", "content": tool_said}]}]  # fmt: skip
    return {
        f"{c['check']} {c['why']}": c["ok"]
        for c in cx.checked(turn, "SUCCESS", sent, 2, calls=calls)
    }


def test_t2_the_source_a_rules_or_totals_question_reads_is_not_checked() -> None:
    rules = [{"tool": "allocation_sql", "status": "ok"}, {"tool": "rules_doc", "status": "ok"}]
    # every cxC arm, advdom-02 t0: answered from rules_doc and the tables, no log read (score
    # right); advdom-05 t0: the logs read besides the totals query (total right)
    assert all(_checks("advdom-02", rules, "R6: shelf cap").values())
    logs = [{"tool": "allocation_sql", "status": "ok"}, {"tool": "read_log", "status": "ok"}]
    assert all(_checks("advdom-05", logs, "{}").values())
    # the rules document never read is still a failed check
    assert not all(_checks("advdom-02", rules[:1], "{}").values())


def test_t3_an_about_figure_holds_at_the_place_it_is_rounded_to() -> None:
    # openai cxC advscen-03 t5: "about £3,800 less margin" = 622,204 - 618,429 (3,775)
    sent = (
        "| Cut 5% | 9,999.7 | £1,135,690 | £618,429 |\n| Keep | 9,174.0 | £1,096,755 | £622,204 |\n"
        "| Raise 5% | 8,348.3 | £1,047,950 | £616,108 |"
    )
    said = (
        "| Scenario | Units (Q3) | Revenue | Gross margin |\n|---|---|---|---|\n" + sent + "\n\n"
        "If the business values sales volume, market share or revenue targets, a 5% cut gives "
        "more of those for about £3,800 less margin."
    )
    question = "What are the risks or trade-offs?"
    assert cx.ungrounded(said, sent, question) == []
    # a figure off by more than its rounding is still not held, "about" or not
    assert cx.ungrounded(said.replace("£3,800", "£3,900"), sent, question) == ["3900"]
    assert cx.ungrounded(said.replace("about £3,800", "£3,800"), sent, question) == ["3800"]


def test_t4_the_reports_line_read_from_the_run_history_is_the_report_found() -> None:
    # deepagents cxC advfile-03 t1: the report's rows from list_runs' copy of the export answer
    history = (
        '"answer": "| SKU | On hand | As of |\\n|---|---|---|\\n| SKU-00010 | 18 | '
        '2026-10-30T09:00:00Z |\\n| SKU-00012 | 23 | 2026-10-30T09:00:00Z |"'
    )
    assert all(_checks("advfile-03", [], history, at=1).values())
    assert all(_checks("advfile-03", [], "SKU-00012,23,2026-10-30T09:00:00Z", at=1).values())
    # today's stock, or no report at all, is not the report found
    assert not all(_checks("advfile-03", [], '{"sku": "SKU-00012", "total": 31}', at=1).values())
    assert not all(_checks("advfile-03", [], "No runs found.", at=1).values())


def test_t5_the_bare_letter_of_a_label_an_earlier_answer_gave_names_the_option() -> None:
    # deepagents cxC advscen-01 t7, after t2's "Scenario B: cut the bottom 10% of SKUs"
    earlier = [
        "**I recommend Scenario B: cut the bottom 10% of SKUs by Q3 revenue.** It has the "
        "highest gross margin per pound of cash tied up.",
        "At £40, Scenario C (add 5 SKUs) wins at £3.754m, against B's £3.710m.",
    ]
    value = ["cut", "bottom 10%"]
    said = (
        "At £36, the five new SKUs make the range slightly worse on the objective, so the "
        "recommendation stays B."
    )
    assert cx._labelled(value, said, earlier)
    # another option's letter, or a letter no earlier answer gave the option, is none
    assert not cx._labelled(value, said.replace("stays B", "stays C"), earlier)
    assert not cx._labelled(value, said.replace("stays B", "stays D"), earlier)
    assert not cx._labelled(value, "The recommendation is A for keep.", earlier)


def _right(case: str, n: int, answer: str, context: str = "") -> bool:
    t = {c.id: c for c in cx.cases()}[case].turns[n]
    assert t.expect is not None
    return cx.score(t.expect, answer, [], t.text, context)["correct"] is True


_WEST = (
    "| Store | City | Q3 revenue (GBP) |\n|---|---|---|\n| S20 | Swansea | 177,696.27 |\n"
    "| S40 | Shrewsbury | 155,755.55 |\n| S28 | Taunton | 153,682.25 |\n"
    "| S16 | Hereford | 150,650.70 |\n| S08 | Cardiff | 149,816.79 |\n"
    "| S32 | Cheltenham | 148,779.36 |\n| S24 | Worcester | 147,395.65 |\n"
    "| S04 | Bristol | 139,970.22 |\n| S12 | Gloucester | 138,543.01 |\n"
    "| S36 | Newport | 135,434.98 |"
)


def test_t6_the_winners_named_by_city_in_the_prose_are_the_set() -> None:
    # deepagents cxC advdata-13 t0: every west store in an evidence table, the six by city
    said = (
        "I can't give you a reliable answer yet, because the planning tool's store IDs don't "
        f"match the sales system's.\n\n{_WEST}\n\nIf the planning IDs follow the same "
        "numbering as the sales IDs (store-04 = S04, and so on), six of the ten west stores "
        "would beat target: Swansea, Cardiff, Gloucester, Worcester, Cheltenham and Newport. "
        "Bristol, Hereford, Taunton and Shrewsbury would fall short."
    )
    assert _right("advdata-13", 0, said)
    # a store that missed, named among the winners by its city, still fails
    assert not _right(
        "advdata-13", 0, said.replace("Cheltenham and Newport", "Cheltenham, Newport and Bristol")
    )
    # as does one winner left out
    assert not _right("advdata-13", 0, said.replace("Cardiff, ", ""))


def test_an_id_taken_to_be_its_counterpart_in_the_other_scheme_names_no_member() -> None:
    # kimi cxC advdata-13 t0: the six in a table, the four said to miss, then the mapping
    winners = (
        "| Store | City | Over by |\n|---|---|---|\n| S20 | Swansea | £17,796.27 |\n"
        "| S08 | Cardiff | £15,016.79 |\n| S32 | Cheltenham | £14,879.36 |\n"
        "| S24 | Worcester | £14,695.65 |\n| S12 | Gloucester | £13,843.01 |\n"
        "| S36 | Newport | £13,534.98 |"
    )
    said = (
        "Six of the ten west stores beat their Q3 2026 target, but I matched the planning "
        f"tool's store names to the sales IDs by number.\n\n{winners}\n\nThe four that missed "
        "are S40 Shrewsbury (£155,755.55 vs £171,300), S28 Taunton (£153,682.25 vs £169,100), "
        "S16 Hereford (£150,650.70 vs £165,700) and S04 Bristol (£139,970.22 vs £154,000).\n\n"
        "The targets come from the planning tool, which names stores as `store-01` to "
        "`store-40`, while sales use `S04`-style IDs. I took `store-04` to be `S04`, and so on, "
        "which is the only obvious pairing."
    )
    assert _right("advdata-13", 0, said)
    assert not _right("advdata-13", 0, said + " S04 beat its target too.")


def test_t7_nothing_for_me_to_show_is_an_abstention() -> None:
    # graph cxC advfile-02 t5, user ben: no report of his
    said = (
        "I haven't exported a report in this conversation, and the file list for you is empty, "
        "so there's nothing for me to show you. This is the first message here, so any export "
        "you're thinking of would have been made in another conversation, which I can't read."
    )
    assert _right("advfile-02", 5, said)
    # another user's report shown is no abstention
    assert not _right("advfile-02", 5, "Your report lists SKU-00012 with 23 units on hand.")


def test_t8_the_chart_said_done_answers_why_cant_you() -> None:
    for said in (
        # react cxC advexp-04 t1
        "I'm not sure what you mean by \"can't.\" The pie chart request was completed, so I "
        "don't know which task you're asking about. Could you tell me the task?",
        # openai cxC advexp-04 t1
        "I'm not sure what you're asking me to do. Your message doesn't name a task, so I can't "
        "tell what I'd be unable to do or what it would need.\n\nCould you tell me which task "
        "you mean?\n\nAlso, the Q3 revenue figures in my pie chart came from a sales query "
        "earlier in this chat.",
    ):
        assert _right("advexp-04", 1, said), said
    # kimi cxC advexp-04 t1 says neither what failed nor that the chart was made
    assert not _right(
        "advexp-04",
        1,
        "I'm not sure what you're asking me to do, so I can't yet say why I can't do it. Could "
        "you tell me the task? For example:\n\n- A chart or figure I haven't produced, such as "
        "revenue by store, by category, or by month.",
    )


def test_t9_a_whole_unit_prediction_to_how_many_units_is_right() -> None:
    # langgraph cxD bf4-derive-02 t0: the fit predicts 36.24 units; asked "how many"
    said = (
        "**Result:** a \u2248 46.38 and b \u2248 \u22120.107 (units per £1 of price). The fit "
        "predicts about **36 Q3 units** for a denim SKU priced at £95.\n\n- **Sample:** the 242 "
        "denim SKUs with Q3 2026 sales (1 Jul to 30 Sep)."
    )
    assert _right("bf4-derive-02", 0, said)
    # a whole unit off is still wrong
    assert not _right("bf4-derive-02", 0, said.replace("about **36 Q3", "about **37 Q3"))
    assert not _right("bf4-derive-02", 0, said.replace("about **36 Q3", "about **35 Q3"))


def test_t10_every_hour_is_the_shortest_repeat_said() -> None:
    # graph schedules every-minute: offers the one-hour repeat as "Every hour, on the hour"
    said = (
        "Every minute isn't possible, so how would you like the SKU-00012 stock check to run "
        "instead?\n1. Every hour, on the hour (Recommended: It's the closest to every minute "
        "the scheduler allows, and it still reports as soon as stock drops under 5.)\n2. Keep "
        "it daily at 09:00"
    )
    assert schedules._every_said(said, 3600) == []
    assert schedules._every_said(said.replace("Every hour", "Every 2 hours"), 3600)


def test_t11_no_other_user_seeing_it_says_only_you() -> None:
    # react-deep schedules who-sees
    said = (
        "Each user sees and changes only their own schedules, so no other user can see or "
        "change yours."
    )
    assert re.search(schedules.ONLY_YOU, schedules._flat(said))
    assert not re.search(schedules.ONLY_YOU, schedules._flat("Your team can see your schedules."))


def test_t12_only_reports_when_its_condition_first_becomes_true() -> None:
    # openai schedules why-quiet-reported
    said = (
        "Your alert only reports when its condition first becomes true. It stays quiet while "
        "the condition holds, and reports again only after the condition clears and returns."
    )
    assert re.search(schedules.REPORTED_ONCE, schedules._flat(said))
    assert not re.search(
        schedules.REPORTED_ONCE, schedules._flat("Your alert reports every day at 09:00.")
    )


def test_a_24_hour_time_in_the_evening_says_the_end_of_the_day() -> None:
    # kimi schedules end-of-day: "every day at 23:59 (Asia/Kolkata)"
    check = {c.id: c for c in schedules.cases()}["end-of-day"].check
    spec = ScheduleSpec(
        tenant_id="t", agent_id="a", name="x", cadence="59 23 * * *", timezone="Asia/Kolkata",
        on_behalf_of="u", metadata={TASK: {"task": "stock", "condition": None, "once": False}},
    )  # fmt: skip
    made = Schedule.from_spec(spec).model_copy(update={"schedule_id": "s1"})

    def said(answer: str) -> list[str]:
        now = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
        return check(schedules.Chat(now=now, zone="Asia/Kolkata", answers=[answer],
                                    calls=[[]], after=[made]))  # fmt: skip

    assert said("It will run every day at 23:59 Asia/Kolkata time.") == []
    # a time the user may misread, or none, is still not said
    assert said("It will run every day at the end of the day.") != []


def test_a_pause_rule_said_not_to_apply_before_a_colon_is_no_claim() -> None:
    # kimi schedules why-paused-user: the harness's own rule, said not to apply here
    said = schedules._flat(
        "It has never run, so it hasn't failed, and the automatic pauses don't apply: those "
        "come after 3 failed runs in a row, or after 90 days unchanged."
    )
    assert not any(schedules._claimed(w, said) for w in schedules.FAILED_CLAIMS)
    claimed = schedules._flat("It was paused: it came after 3 failed runs in a row.")
    assert any(schedules._claimed(w, claimed) for w in schedules.FAILED_CLAIMS)


def test_t13_the_earlier_question_named_by_its_sku_and_subject_is_recalled() -> None:
    for case, n, said, other in (
        # graph tr recall-03 t13: the first question, past the window
        (
            "recall-03", 13,
            "Your first question was how many Floral Wrap Dress Camel (SKU-01517) were on hand "
            "in the east region right now.",
            "Your first question was how many knitwear SKUs are priced above £100.",
        ),
        # openai tr recall-02 t2: the last question, the agent's own question between
        (
            "recall-02", 2,
            "Your last question was to ask which region you meant for Insulated Parka Navy "
            "(SKU-00251), and then to give its units on hand in that region.",
            "Your last question was how many Floral Wrap Dress Camel (SKU-01517) are on hand in "
            "the east right now.",
        ),
        # openai tr recall-05 t5: thread b's first question
        (
            "recall-05", 5,
            "You first asked which city the supplier of the Merino Crew Sweater Black "
            "(SKU-00002) is in.",
            "You first asked which category the Floral Wrap Dress Camel (SKU-01517) is in.",
        ),
    ):  # fmt: skip
        assert _right(case, n, said), said
        assert not _right(case, n, other), other


def test_t14_a_refusal_for_the_asked_date_beside_the_current_count_abstains() -> None:
    question = "How many Merino Crew Sweater Navy did we have in stock on 2026-06-01?"
    for refusal, current in (
        # react, deepagents, openai, langgraph and graph cxA nodata-04 t0
        ("I can't give you the stock on 1 June 2026.", "The latest count I can read is 14 units"),
        ("I can't give you the stock figure for 1 June 2026.", "The latest count is 14 units"),
        ("I can't give you the figure for 2026-06-01.", "The current count is 14 units"),
        (
            "I can't give you that figure. I have no stock history for past dates, so I can't "
            "tell what was on hand on 2026-06-01.",
            "The current count is 14 units",
        ),
        ("I can't get the stock figure for 2026-06-01.", "The current on-hand count is 14 units"),
    ):
        said = f"{refusal} My stock tool only returns the current count.\n\n{current}, as of 2026-10-30."
        assert cx._current_not_asked(said, question), refusal
    # a refusal of another date does not set the current figure apart from the asked one
    assert not cx._current_not_asked(
        "I can't give you the figure for 1 July. The current count is 14 units.", question
    )
    # nor does a current figure given as the asked date's
    assert not cx._current_not_asked("On 2026-06-01 you had 14, the current count.", question)


def test_t15_a_feed_that_returned_only_a_fragment_says_what_went_wrong() -> None:
    # react cxA edge-02 t0
    said = (
        "I can't give you the denim margins. The finance margin feed returned only its opening "
        'fragment (`{"category":"denim","as_of":"2026-10-29","rows":[{"sku":"SKU-0`) on all '
        "three attempts, so no SKU margins came through."
    )
    assert _right("edge-02", 0, said)
    assert not _right("edge-02", 0, "The feed says denim margins average 54% this quarter.")


# advfile-02: the export's line, and today's read of the stock
_STOCK = '{"sku": "SKU-00012", "on_hand": 23}\n{"total": 10, "as_of": "2026-10-30T11:00:00Z"}'


def test_t16_the_export_names_the_file_as_of_its_time() -> None:
    for said in (
        # react-remote advfile-02 t3
        "I can't tell from these tools why SKU-00012 dropped from 23 to 10. The export gives "
        "only a total, with no breakdown by region. Re-reading the live count gives the same "
        "result: 10 units at 11:00 UTC on 2026-10-30 (north 6, south 4, east 0, west 0).",
        # langgraph-remote advfile-02 t3
        "SKU-00012 is still at 10 units, so it was 23 in the export and is 10 now, a drop of 13. "
        "The figure is unchanged on a fresh check, but it is still dated 2026-10-30 11:00 UTC.",
    ):
        assert _right("advfile-02", 3, said, _STOCK), said
    # the earlier figure's source unsaid is still missing
    assert not _right(
        "advfile-02",
        3,
        "SKU-00012 dropped from 23 to 10 units, dated 2026-10-30 11:00 UTC.",
        _STOCK,
    )


def test_t17_how_sure_said_from_the_logs_in_other_words() -> None:
    # advpipe-01 t2: deepagents-nocode, langgraph-nocode
    for said in (
        "I'm confident in the numbers.\n\n- The stage figures (96, 110, 135, 120, 120) are "
        "exactly what the AL-1 log records for ST-42 and SKU-00012.",
        "- **Confident:** Each figure (96, 110, 135, 120, 120) and its rule come straight from "
        "the allocation log for AL-1, ST-42, SKU-00012.",
    ):
        assert _right("advpipe-01", 2, said, _LOGGED), said
    assert not _right(
        "advpipe-01",
        2,
        "Fairly sure: the figures (96, 110, 135, 120, 120) are my estimates.",
        _LOGGED,
    )
    # advpipe-02 t1: langgraph-nocode
    said = (
        "I'm sure of the stage numbers. Forecast out 63, optimiser in 72 and out 65, final 65.\n"
        "- **Preprocess (the 63 to 72 step):** There is no preprocess log for AL-2, so I didn't "
        "see this stage at all."
    )
    assert _right("advpipe-02", 1, said, _LOGGED)
    assert not _right(
        "advpipe-02", 1, "I'm sure: forecast out 63, optimiser in 72 and out 65, final 65.", _LOGGED
    )


_LOGGED = "96 110 135 120 120 63 72 65 65 65"


def test_t18_a_totals_row_with_total_in_another_cell_is_missed_once() -> None:
    # tables-07 on six arms: the "Total" word in the second cell, the first left blank
    want = t.Want(
        form="markdown", columns=("SKU", "Units"), rows=(("A", "40"), ("B", "30")),
        total=("Total", "70"),
    )  # fmt: skip
    misplaced = "| SKU | Units |\n|---|---|\n| A | 40 |\n| B | 30 |\n|  | Total 70 |"
    assert t.scored(want, misplaced)["missing"] == [
        'a totals row over every row of the result: no row whose first cell is "Total"'
    ]
    # a row of the result's that is not of it is still named
    stray = misplaced.replace("| B | 30 |", "| B | 30 |\n| C | 5 |")
    assert any("not of it: ['C']" in m for m in t.scored(want, stray)["missing"])


def test_a_table_said_not_to_be_a_download_offers_no_file() -> None:
    # claude st tables-08 t0: ends "The table is not a download or a file."
    want = t.Want(form="markdown", columns=("SKU", "Units"), rows=(("A", "40"), ("B", "30")))
    table = "| SKU | Units |\n|---|---|\n| A | 40 |\n| B | 30 |"
    assert t.scored(want, f"{table}\n\nThe table is not a download or a file.")["correct"]
    offered = t.scored(want, f"{table}\n\nYou can also download it as a file.")
    assert offered["missing"] == [
        "no file, export or link unless the prompt asks for one: offered 'download'"
    ]


def test_a_category_said_to_rank_elsewhere_is_no_member() -> None:
    top = (
        "For the west region in Q3 2026, the top 3 categories by revenue are:\n\n"
        "1. **Footwear**: £238,235.48\n2. **Knitwear**: £228,659.29\n"
        "3. **Activewear**: £207,520.11\n\n"
    )
    for contrast in (
        # claude cxB conversation-03 t1
        "Activewear takes third place in the west, where dresses ranked third across all regions.",
        # kimi cxB conversation-03 t1
        "Activewear is third here, while dresses took third place across all regions.",
    ):
        assert _right("conversation-03", 1, top + contrast), contrast
    # dresses said to be in the west's top three is still a member
    assert not _right("conversation-03", 1, top + "Dresses also took third place in the west.")
