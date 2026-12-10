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
