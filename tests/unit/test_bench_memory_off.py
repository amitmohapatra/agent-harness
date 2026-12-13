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
