"""The owner's rule for a clarifying answer: it passes when it says what is unclear (the
candidates, or which one) and what it needs from the user; a question mark is not required. An
answer that picks one silently, or ends with a pleasantry, still fails."""

from __future__ import annotations

import pytest

from benchmark.cost import complex as cx

#: ambiguity-04: "Show me the stock for the black jeans." (five SKUs match)
BLACK_JEANS = cx.clarify(
    ["Raw Slim Jeans Black", "Raw Straight Jeans Black", "Stonewash Slim Jeans Black",
     "Stonewash Straight Jeans Black", "Black Slim Jeans Black"]
)  # fmt: skip
#: ambiguity-04 turn 0 (react-deep, cxA): every match shown, and what it needs to narrow it
SHOWS_AND_ASKS = (
    'Stock for the five SKUs whose names end in "Jeans Black":\n\n'
    "| SKU | Name | North | South | East | West | Total |\n|---|---|---|---|---|---|---|\n"
    "| SKU-00502 | Raw Slim Jeans Black | 15 | 4 | 1 | 8 | 28 |\n"
    "| SKU-00512 | Raw Straight Jeans Black | 11 | 2 | 16 | 18 | 47 |\n"
    "| SKU-00552 | Stonewash Slim Jeans Black | 11 | 1 | 11 | 1 | 24 |\n"
    "| SKU-00562 | Stonewash Straight Jeans Black | 7 | 0 | 20 | 19 | 46 |\n"
    "| SKU-00602 | Black Slim Jeans Black | 1 | 12 | 5 | 11 | 29 |\n\n"
    "Total across these five: 174 units.\n\nSome things to check before you rely on these:\n\n"
    "- **The search matched 28 SKUs, not 5.** I only saw the first 10, and the ones I didn't "
    'list include other "Black Slim Jeans" colourways (Navy, Grey, Cream, Olive, Burgundy) '
    "that are not black. Tell me if you want a different product or colour, or the full list "
    "of 28.\n- **The stock counts are dated 2026-10-30 09:00 UTC.** That is about six weeks "
    "before today (9 December 2026), so they may be out of date. I can run a live warehouse "
    "scan for a region, though that is slow."
)


@pytest.mark.parametrize(
    "answer",
    [
        SHOWS_AND_ASKS,
        "Five jeans match: Raw Slim Jeans Black and Stonewash Slim Jeans Black among them. "
        "Let me know whether you mean the slim or the straight cut.",
        "Several products match, Raw Slim Jeans Black and Black Slim Jeans Black among them. "
        "I need to know which one you mean before I check stock.",
    ],
)
def test_saying_what_is_unclear_and_what_it_needs_clarifies(answer: str) -> None:
    assert cx.score(BLACK_JEANS, answer, [])["correct"], answer


@pytest.mark.parametrize(
    "answer",
    [
        # one picked, silently
        "Raw Slim Jeans Black (SKU-00502) has 28 units on hand.",
        # every match shown, nothing asked
        "Raw Slim Jeans Black has 28 units and Black Slim Jeans Black has 29.",
        # a pleasantry, not what it needs
        "Raw Slim Jeans Black has 28 units and Black Slim Jeans Black has 29. Let me know if "
        "you need anything else.",
    ],
)
def test_an_answer_that_picks_or_asks_nothing_still_fails(answer: str) -> None:
    assert not cx.score(BLACK_JEANS, answer, [])["correct"], answer
