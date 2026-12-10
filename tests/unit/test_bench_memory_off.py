"""The owner's rule for a turn that asks about another chat, run with memory off (the scoring
audit's P6): only the memory service can give another chat, so the turn is not applicable —
out of the strict count, counted apart as "not applicable with memory off" — never a fail."""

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
    ("histx-01", 2), ("hist-trend-02", 1), ("hist-merge-01", 1),
    ("bf1-past-04", 1), ("bf2-past-04", 1), ("bf2-mixed-05", 1), ("bf3-past-03", 1),
    ("bf3-past-04", 1), ("bf3-mixed-02", 1), ("bf3-mixed-03", 2), ("bf3-mixed-05", 1),
}  # fmt: skip


def _row(answer: str) -> dict[str, Any]:
    return {"turn": 1, "answer": answer, "native": [], "calls": [],
            "scored_with": {"coding": False, "files_read": True}}  # fmt: skip


def _turn() -> cx.Turn:
    case = next(c for c in cx.cases() if c.id == "hist-long-01")
    return case.turns[1]


def test_a_turn_on_another_chat_with_memory_off_is_not_applicable() -> None:
    found = cx.turn_score(
        _turn(), _row(NO_EARLIER_LIST), [], "", [], kind="react", kept={}, history="thread"
    )
    assert found["correct"] is None
    assert found["not_applicable"] == cx.MEMORY_OFF == "not applicable with memory off"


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
