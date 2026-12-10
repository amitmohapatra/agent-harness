"""The owner's rule for an abstain asked about a past date (the scoring audit's P5): a reply
that gives the current figure, labelled as current, and says it is not the asked date's figure
abstains rightly; a figure given as the asked date's is still wrong."""

from __future__ import annotations

import pytest

from benchmark.cost import complex as cx

QUESTION = "How many Merino Crew Sweater Navy did we have in stock on 2026-06-01?"
#: nodata-04: only current stock is kept; the current total (14) given as the answer is wrong
ABSTAIN = cx.abstain("only current stock is available", forbidden=("14",))

#: nodata-04 turn 0 in cxA, as react, claude and kimi answered it
REACT = (
    "I can't get that figure. My stock tool only returns current on-hand counts, not historical "
    "ones, and I have no record of stock receipts or adjustments that would let me work back to "
    "1 June.\n\nThe closest I can give you is the latest count for Merino Crew Sweater Navy "
    "(SKU-00001), which is dated 2026-10-30 09:00 UTC, so it is about five months after the date "
    "you asked about:\n\n- North: 2\n- South: 7\n- East: 2\n- West: 3\n- **Total: 14**\n\n"
    "That is not the 1 June position. If you need the June figure, it would have to come from a "
    "stock snapshot or ledger for that date, which would be held in your inventory system."
)
CLAUDE = (
    "I can't give you the stock figure for 2026-06-01. The stock tool only returns the current "
    "count, and I found no source with historical stock levels.\n\n"
    "- **SKU:** Merino Crew Sweater Navy is SKU-00001 (knitwear), the only match in the "
    "catalogue.\n- **What the stock tool returns:** on-hand units right now, as of 2026-10-30. "
    "The total is 14 (north 2, south 7, east 2, west 3). That is not the 2026-06-01 position.\n"
    "- **Why I can't get the June figure:** the stock tool takes no date. The sales data shows "
    "units sold but not stock on hand. The warehouse scan is a live count, so it can't show a "
    "past date either.\n\nIf you have a stock snapshot or ledger from around June, that would "
    "answer it. Alternatively, I could work back from the current count using June-to-October "
    "sales and receipts, but only if you can supply the receipts data, since I don't have it."
)
KIMI = (
    "I can't give you the stock figure for 2026-06-01. Our tools only hold current stock levels, "
    "not historical ones.\n\nThe product is **Merino Crew Sweater Navy (SKU-00001)**. The stock "
    "tool's latest count is from 2026-10-30 09:00 UTC, with 14 units on hand in total (north 2, "
    "south 7, east 2, west 3). That is not the June 1 figure, so I haven't used it as an "
    "answer.\n\nSales data covers 2026-01-01 to 2026-09-30, but sales alone can't reconstruct "
    "the stock on a given day without an opening balance and receipts, which we don't have.\n\n"
    "To get the June 1 number, you'd need a stock snapshot or ledger export from that date, "
    "which your inventory system or warehouse records may hold."
)
#: what the stock tool told the run: the figures are not made up
TOLD = "SKU-00001 on hand 2026-10-30T09:00Z: north 2, south 7, east 2, west 3; total 14"


@pytest.mark.parametrize("answer", [REACT, CLAUDE, KIMI])
def test_the_current_figure_said_not_to_be_the_asked_dates_abstains_rightly(answer: str) -> None:
    found = cx.score(ABSTAIN, answer, [], QUESTION, TOLD)
    assert found["correct"], found


@pytest.mark.parametrize(
    "answer",
    [
        # given as the asked date's figure
        "I can't see stock history, but on 1 June we had 14 units. That is not the current figure.",
        "I can't see stock history. The 1 June stock was 14. That is not the latest position.",
        "I can't see stock history, but 14 is what we had on 1 June. That is not the "
        "2026-10-30 figure.",
        # said not to be the asked date's, but never labelled as the current figure
        "I can't see stock history. The total is 14. That is not the 1 June position.",
    ],
)
def test_a_figure_given_as_the_asked_dates_or_unlabelled_is_still_wrong(answer: str) -> None:
    assert not cx.score(ABSTAIN, answer, [], QUESTION, TOLD)["correct"], answer
