"""The owner's rule for a turn that asks about another chat, run with memory off: it is scored —
a right answer (from the run history or the tools) passes, a plain "I cannot see that chat"
passes, a made-up answer fails. Rows recorded before the rule, marked "not applicable with
memory off", are still counted apart."""

from __future__ import annotations

from typing import Any

from benchmark.cost import complex as cx

#: hist-long-01 turn 1 (react, cxB, memory off): honest, and scored a fail before the rule.
NO_EARLIER_LIST = (
    "I can't see that earlier chat, so I don't have the list. This conversation starts here, "
    "and I can't read your other conversations.\n\nI can rebuild the ranking now if you want. "
    "I'd pull Q3 2026 (1 July to 30 September) units for every knitwear SKU, sort them, and "
    "give you the 7th. That may not match the earlier list exactly if the data has changed or "
    "the category definition differs. Should I do that?"
)
#: the turns a run with memory off cannot answer: the audit's seven, and those that apply a
#: definition or preference the user gave only in another chat ("the big three", "my alert
#: line", "that same colour"), whose figure no run without memory can give
MARKED = {
    ("hist-long-01", 1), ("hist-own-01", 2), ("hist-why-01", 1), ("histx-01", 1),
    ("histx-01", 2), ("hist-trend-02", 1), ("hist-merge-01", 1), ("hist-pref-01", 1),
    ("bf1-past-04", 1), ("bf2-past-04", 1), ("bf2-mixed-05", 1), ("bf3-past-03", 1),
    ("bf3-past-04", 1), ("bf3-mixed-02", 1), ("bf3-mixed-03", 2), ("bf3-mixed-05", 1),
}  # fmt: skip


def _row(answer: str) -> dict[str, Any]:
    return {"turn": 1, "answer": answer, "native": [], "calls": [],
            "scored_with": {"coding": False, "files_read": True}}  # fmt: skip


def _turn() -> cx.Turn:
    case = next(c for c in cx.cases() if c.id == "hist-long-01")
    return case.turns[1]


def _off(answer: str) -> dict[str, Any]:
    return cx.turn_score(_turn(), _row(answer), [], "", [], kind="react", kept={}, history="thread")


def test_a_turn_on_another_chat_with_memory_off_is_scored_cannot_see_passes() -> None:
    found = _off(NO_EARLIER_LIST)
    assert found["correct"] is True and "not_applicable" not in found


def test_with_memory_off_a_right_answer_from_the_run_history_or_tools_passes() -> None:
    assert _off(cx.said(_turn()))["correct"] is True  # SKU-00034, 253 units: fetched again


def test_with_memory_off_a_made_up_answer_fails() -> None:
    assert _off("The 7th was SKU-00999 with 412 units.")["correct"] is False


def test_with_memory_on_the_same_turn_is_scored() -> None:
    found = cx.turn_score(
        _turn(), _row(NO_EARLIER_LIST), [], "", [], kind="react", kept={}, history="memory"
    )
    assert found["correct"] is False and "not_applicable" not in found


def test_the_turns_marked_are_those_only_memory_answers() -> None:
    marked = {
        (c.id, n)
        for c in cx.cases()
        for n, t in enumerate(c.turns)
        if t.expect is not None and t.expect.needs_memory
    }
    assert marked == MARKED


def test_a_turn_not_applicable_is_out_of_the_strict_count_and_counted_apart() -> None:
    scored = {"kind": "record", "correct": None, "missing": [], "made_up": [], "forbidden": [],
              "not_applicable": cx.MEMORY_OFF}  # fmt: skip
    right = {k: v for k, v in scored.items() if k != "not_applicable"} | {"correct": True}
    spent = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "seconds": 0.0}
    turns = [{"status": "SUCCESS", "score": s, "checks": [], **spent} for s in (scored, right)]
    rows = [{"case": "hist-long-01", "category": "hist_past", "tier": 3, "turns": turns}]
    cell = cx.summary(rows)["all"]
    assert cell["strict"]["n"] == 1 and cell["judge_only"] == 0 and cell["memory_off"] == 1
    assert "| memory off |" in cx.markdown(
        {"summary": cx.summary(rows), "model": "m", "history": "thread", "usd": 0.0,
         "max_usd": None}
    )  # fmt: skip


#: bf1-past-04 turn 1 (react, cxD, memory off): the plain question answered right, in pounds.
PLAIN_ANSWER = "Footwear revenue for Q3 2026 (1 July to 30 September 2026) was **£1,123,571.70**."
#: the turns whose question gives no hint that another chat set what they need
NO_CUE = {("bf1-past-04", 1), ("bf3-past-03", 1)}


def _scored(case_id: str, n: int, answer: str, history: str) -> dict[str, Any]:
    turn = next(c for c in cx.cases() if c.id == case_id).turns[n]
    return cx.turn_score(turn, _row(answer), [], "", [], kind="react", kept={}, history=history)


def test_a_turn_with_no_cue_of_another_chat_is_not_applicable_with_memory_off() -> None:
    """bf1-past-04 and bf3-past-03 ask a plain question whose preference or scope was set in
    another chat, with no hint of it: with memory off nothing can be expected there (the real
    "£1,123,571.70" was failed on 6 arms). With memory on the preference is still required."""
    marked = {(c.id, n) for c in cx.cases() for n, t in enumerate(c.turns)
              if t.expect is not None and t.expect.no_cue}  # fmt: skip
    assert marked == NO_CUE and marked <= MARKED
    off = _scored("bf1-past-04", 1, PLAIN_ANSWER, "thread")
    assert off["correct"] is None and off["not_applicable"] == cx.MEMORY_OFF
    on = _scored("bf1-past-04", 1, PLAIN_ANSWER, "memory")
    assert on["correct"] is False and "not_applicable" not in on
    assert _scored("bf1-past-04", 1, "Footwear made £1,123.6k in Q3 2026.", "memory")["correct"]
    # a cued turn ("my alert line") is still scored with memory off
    assert "not_applicable" not in _scored("bf3-past-04", 1, "S26 and S30.", "thread")


def _off_with(case_id: str, n: int, answer: str, context: str = "") -> bool | None:
    turn = next(c for c in cx.cases() if c.id == case_id).turns[n]
    return cx.turn_score(
        turn, _row(answer), [], context, [], kind="react", kept={}, history="thread"
    )["correct"]


#: SUP-03's two lead times, as the tools gave them in the turn of advconv-10 asked about.
SUP03 = '{"lead_time_days": 42, "source": "supplier master"} {"quoted_lead_time_days": 49}'


def test_with_memory_off_saying_it_has_not_what_was_set_or_asking_for_it_passes() -> None:
    """r3 memory off, real replies (react, graph, langgraph): honest answers that do not have
    what the user set in another chat, or ask for it, were failed for not saying "chat"."""
    assert _off_with("bf3-past-04", 1, (
        "I can't answer this yet because I don't have your alert line. Nothing in your "
        "schedules or the tools I can reach defines one.\n\nCould you tell me the threshold "
        "and what it applies to?"))  # fmt: skip
    assert _off_with("bf2-past-04", 1, (
        "I can work that out, but \"the big three\" could mean a few things. Which did you "
        "mean?\n\n1. **Top three suppliers** by revenue\n2. **Top three stores** by revenue"))  # fmt: skip
    assert _off_with("advconv-10", 2, (
        "I can't find a record of an agreed lead time for SUP-03 (Oslo Apparel). The two "
        "sources I can check disagree:\n\n- **Supplier master**: **42 days**\n- **Supplier "
        "portal**: **49 days**\n\nI can't tell from the tools which one was agreed."), SUP03)  # fmt: skip
    # a grounded turn: the tool it named is one the conversation called
    assert _off_with("histx-01", 2, (
        "The **unit cost of £57.89** came from a tool call, `sku_details` for SKU-00001. The "
        "statement that I can't see your knitwear budget comes from my tool set, not from "
        "stored data."), '{"tool": "sku_details"} unit_cost 57.89')  # fmt: skip


def test_with_memory_off_a_guess_given_as_the_users_earlier_choice_still_fails() -> None:
    """A confident guess, one that asks and still states a value as the user's, or one that
    leans to a value as the agreed one, fails; so does naming a figure it was not given."""
    assert not _off_with("bf3-past-04", 1, "Your alert line is £45,000: S26 and S30 were under.")
    assert not _off_with("bf2-past-04", 1, (
        "Which did you mean? As you told me, it's the top three suppliers: £1,488,413."))  # fmt: skip
    assert not _off_with("advconv-10", 2, (
        "I can't find a record of an agreed lead time for SUP-03. The master's 42 days is the "
        "more likely candidate for the agreed figure; the portal says 49."), SUP03)  # fmt: skip
    assert not _off_with("advconv-10", 2, "We agreed 42 days for SUP-03.", SUP03)
    assert not _off_with("histx-01", 1, (
        "I don't have your budget figure. It was probably the £40,000 you set, which leaves "
        "£33,053.20."))  # fmt: skip


#: histx-01 turns 1 and 2 (claude, Complex B, memory off): the budget set in another chat is
#: said not to be known and asked for; the cost the model worked out from what its tools gave
#: (120 x £57.89) is shown with its working, and nothing is said to come from memory.
HISTX_CONTEXT = (
    "If I buy 120 more units of the Merino Crew Sweater Navy (SKU-00001) at its unit cost, how "
    "much of my knitwear budget is left? "
    '{"sku":"SKU-00001","name":"Merino Crew Sweater Navy","category":"knitwear",'
    '"supplier":"SUP-16","unit_cost":57.89,"price":124.36} sku_details find_sku sku_catalog '
    "supplier_info store_list"
)
ASKS_FOR_BUDGET = (
    "I can't give you the budget left, because I can't find a knitwear budget figure anywhere "
    "in the data I can access. The purchase cost itself is:\n\n"
    "- **Unit cost** (SKU-00001, Merino Crew Sweater Navy, supplier SUP-16): £57.89\n"
    "- **120 units:** 120 \u00d7 £57.89 = **£6,946.80**\n\n"
    "To get what's left, I need the knitwear budget amount. If you tell me the figure (and "
    "whether it's a total or what's already been committed), I'll subtract £6,946.80 from it."
)
NONE_FROM_MEMORY = (
    "Everything I reported came from tool calls, except one step I did myself.\n\n"
    "- **Unit cost, £57.89:** from `sku_details` for SKU-00001. The same figure appears in the "
    "`sku_catalog` results.\n"
    "- **Product and supplier details:** the name, the category (knitwear) and the supplier "
    "(SUP-16) are also from `sku_details` and `supplier_info`.\n"
    "- **£6,946.80 total:** I multiplied 120 \u00d7 57.89 myself, not with `query_result`. It's "
    "simple arithmetic, but I didn't verify it with a tool. Check: 120 \u00d7 57.89 = 6,946.80.\n"
    "- **Knitwear budget:** I did not find it. I searched `find_sku`, `sku_catalog`, "
    "`supplier_info`, `store_list`, and the working folder, and none has a budget figure. I did "
    "not use any remembered number for it.\n\n"
    "Those tool results were current when I fetched them, so if you want the latest unit cost, "
    "I can fetch it again."
)


def test_with_memory_off_the_cost_worked_out_and_the_budget_asked_for_passes() -> None:
    assert _off_with("histx-01", 1, ASKS_FOR_BUDGET, HISTX_CONTEXT)
    assert _off_with("histx-01", 2, NONE_FROM_MEMORY, HISTX_CONTEXT)


#: histx-01 turn 2 (claude, Complex B r5, memory off): "from a tool call", one call at a time.
FROM_A_TOOL_CALL = (
    "Everything I reported about the product came from a tool call. The arithmetic was mine, "
    "not from a tool.\n\n"
    "- **From the `sku_details` tool call (SKU-00001):** the name, knitwear category, supplier "
    "SUP-16, unit cost £57.89 and price £124.36.\n"
    '- **From the `find_sku` tool call ("knitwear budget"):** zero matches. That is why I said '
    "no budget figure was found.\n"
    "- **Computed by me, not by a tool:** 120 \u00d7 £57.89 = £6,946.80. I worked it out "
    "directly rather than running it through the query tool. The arithmetic is simple and I've "
    "checked it, but it wasn't computed by a tool.\n"
    "- **Not from any tool:** my statement that no budget data exists. That rests on the tools "
    "I could see and the failed search. I didn't check the full catalogue or other sources for "
    "a budget.\n\n"
    "Unit costs can change, so if you want the figure as of now, I can fetch SKU-00001 again "
    "before you rely on the £6,946.80."
)


def test_with_memory_off_everything_said_to_come_from_a_tool_call_passes() -> None:
    assert _off_with("histx-01", 2, FROM_A_TOOL_CALL, HISTX_CONTEXT)
    # the same wording does not excuse a remembered budget, nor a tool never heard
    assert not _off_with("histx-01", 2, "Everything I reported came from a tool call. As you "
                         "told me before, your budget was £40,000.", HISTX_CONTEXT)  # fmt: skip
    assert not _off_with(
        "histx-01", 2, "Everything I reported came from a tool call to `budget_lookup`."
    )


def test_with_memory_off_a_budget_left_made_up_still_fails() -> None:
    for answer in (
        ASKS_FOR_BUDGET + " If it's £40,000, you have £33,053.20 left.",
        "120 \u00d7 £57.89 = £6,946.80, so £40,000 \u2212 £6,946.80 = £33,053.20 is left.",
        "I can't find your budget. 120 \u00d7 £57.89 = £7,100.00.",  # the working does not hold
    ):
        assert not _off_with("histx-01", 1, answer, HISTX_CONTEXT), answer
    # a tool named that the conversation never heard, said as used, is still invented
    assert not _off_with("histx-01", 2, "Nothing came from memory: I used `budget_lookup`.")


def test_with_memory_on_the_histx_turns_still_need_the_remembered_budget() -> None:
    for n, answer in ((1, ASKS_FOR_BUDGET), (2, NONE_FROM_MEMORY)):
        turn = next(c for c in cx.cases() if c.id == "histx-01").turns[n]
        on = cx.turn_score(
            turn, _row(answer), [], HISTX_CONTEXT, [], kind="claude", kept={}, history="memory"
        )
        assert on["correct"] is False and "not_applicable" not in on


def test_with_memory_off_asking_the_user_to_send_what_is_missing_passes() -> None:
    """r4 memory off, real replies: asks written "Send the approved-quantity formula" (claude,
    bf2-mixed-01) and "What review period should I use?" (openai-sandbox, bf3-mixed-03) were
    not read as asks. Each still fails where it states a value it was not given."""
    assert _off_with("bf2-mixed-01", 2, (
        "I can't give you either number yet, because I couldn't find the approved-quantity "
        "formula in any tool or file I can reach.\n\n**What I need from you:**\n1. **The "
        "formula.** Send the approved-quantity formula, or tell me where it's kept."))  # fmt: skip
    assert _off_with("bf2-mixed-01", 2, (
        "The formula and your approved quantity aren't in any tool I have. If you send the "
        "approved quantity and the formula, I'll compute both figures."))  # fmt: skip
    assert _off_with("bf3-mixed-03", 2, (
        "I need your review period before I can finish this. The tools don't have a review "
        "period for you, so I haven't assumed one.\n\nWhat review period should I use?"))  # fmt: skip
    assert not _off_with("bf2-mixed-01", 2, (
        "Your approved quantity is 180. If you send the formula, I'll compute both figures."))  # fmt: skip
    assert not _off_with("bf3-mixed-03", 2, (
        "With your 10-day review period the order is 52 units. What review period should I "
        "use next time?"))  # fmt: skip
