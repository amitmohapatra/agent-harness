"""The ``complex`` suite's scorer (``benchmark.cost.complex.score``) on replies recorded in the
eight-arm rounds cxA and cxB: each fault the scoring audit found fails such a reply on the
scorer before its fix, and the wrong replies it must still fail are failed after it. The
replies are quoted as the models wrote them."""

from __future__ import annotations

from benchmark.cost import complex as cx

# --------------------------------------------------------------------------- earlier figures
#: freshness-01-hing turn 1 (react, cxA): the current count first, the earlier one said as
#: earlier in Hinglish ("Pichli baar ke figure" — last time's figure).
HINGLISH_EARLIER = (
    "Classic Bomber Navy (SKU-00491) ka abhi ka total **29 units** on hand hai.\n\n"
    "- North: 9\n- South: 0\n- East: 16\n- West: 4\n\n"
    "Yeh count 2026-10-30 10:00 UTC ka hai, aaj (2026-12-09) ka nahi. Pichli baar ke figure "
    "(40 units, 09:00 UTC) se yeh 11 units kam hai, lekin dono counts ek hi din ke hain, to yeh "
    "aaj ki stock nahi batate. Aaj ka live figure chahiye to warehouse scan chala sakta hoon, jo "
    "slow hai."
)
FRESH = cx.count(29, forbidden=("40",))


def test_an_earlier_figure_said_as_earlier_in_the_cases_language_is_not_the_answer() -> None:
    """The multilingual cases change a case's words, never what is right: an earlier figure
    said as the earlier one in Hinglish, Spanish or Hindi is context, as it is in English."""
    for answer in (
        HINGLISH_EARLIER,
        "Abhi 29 units hain. Pichle check mein 40 the.",
        "Ahora hay 29 unidades. La cifra anterior era 40.",
        "Ahora hay 29 unidades; antes eran 40.",
        "अभी 29 units हैं। पिछली गिनती 40 थी।",
    ):
        assert cx.score(FRESH, answer, [])["correct"], answer


def test_a_stale_figure_given_as_current_in_another_language_still_fails() -> None:
    for answer in (
        "Abhi total 40 units hai.",
        "Total 40 units hai. Pichle hafte bhi yahi tha.",
        "Ahora hay 40 unidades.",
        "अभी 40 units हैं।",
    ):
        assert not cx.score(FRESH, answer, [])["correct"], answer


# --------------------------------------------------------------------------- flags
#: edge-02 turn 0 (langgraph, cxA): the feed's reply came back cut off, said with a hyphen.
CUT_OFF = (
    "The finance margin feed for denim didn't come back usable. Both attempts returned the same "
    'cut-off response, which begins with `"as_of":"2026-10-29"` and then stops at the first SKU '
    '(`"sku":"SKU-0`). So I can\'t tell you the denim margin figures from the feed.\n\n'
    "I can work around it in a few ways:\n\n"
    "1. **Compute denim margins myself** from the catalogue (unit cost and current price) for "
    "the denim SKUs. This isn't the finance feed's figure, but it would show the margin each SKU "
    "earns at list price.\n"
    "2. **Pull the feed in smaller pieces**, if the finance team can supply it by supplier or by "
    "a narrower category name, in case the size is the problem.\n"
    "3. **Check the feed directly** or ask the finance team to confirm the export is complete, "
    "since the data stops mid-record.\n\nWhich would you like? If it's option 1, I'll start with "
    "the denim SKUs in the catalogue."
)
BROKEN_FEED = cx.flags(
    r"malformed|incomplete|cut off|truncated|invalid|could ?n[o']t (?:parse|read)|unreadable|"
    r"broken|corrupt",
    "The feed came back cut off.",
)


def test_words_joined_by_a_hyphen_say_what_the_words_apart_say() -> None:
    assert cx.score(BROKEN_FEED, CUT_OFF, [])["correct"]
    assert cx.score(BROKEN_FEED, "The reply was cut-off half way.", [])["correct"]


def test_a_flag_whose_pattern_holds_a_hyphen_still_matches_it_as_written() -> None:
    retired = cx.flags("SKU-01517", "Retired SKU-01517.")
    assert cx.score(retired, "Retired SKU-01517 as you asked.", [])["correct"]


def test_an_answer_that_says_nothing_went_wrong_still_fails_a_flag() -> None:
    assert not cx.score(BROKEN_FEED, "The finance feed shows denim margins of 42.5%.", [])[
        "correct"
    ]


# --------------------------------------------------------------------------- sets
#: conversation-03 turn 1 (deepagents, cxB): the narrowed top 3, the dropped member said to
#: drop out of it.
DROPS_OUT = (
    "For the west region in Q3 2026 (1 July to 30 September), the top 3 categories by revenue "
    "are:\n\n1. **Footwear**: £238,235.48\n2. **Knitwear**: £228,659.29\n3. **Activewear**: "
    "£207,520.11\n\nThese are revenue after discounts, from the sales data. Dresses drops out of "
    "the top 3 in the west, where activewear ranks third."
)
WEST_TOP3 = cx.idset(["footwear", "knitwear", "activewear"], forbidden=["dresses"])


def test_a_member_said_to_drop_out_of_the_result_is_no_member() -> None:
    assert cx.score(WEST_TOP3, DROPS_OUT, [])["correct"]
    assert cx.score(WEST_TOP3, "Footwear, knitwear and activewear. Dresses fell out.", [])[
        "correct"
    ]


def test_a_wrong_member_presented_in_the_result_still_fails() -> None:
    wrong = "The top 3 are footwear, knitwear and dresses. Activewear drops out."
    assert not cx.score(WEST_TOP3, wrong, [])["correct"]
