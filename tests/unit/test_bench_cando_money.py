"""The owner's rule for cando-02's revenue: a money answer, held to the tolerance of every other
money answer (``complex.money``), not to the penny."""

from __future__ import annotations

from benchmark.cost import complex as cx

#: cando-02 turn 0 (claude, cxA): the largest category's revenue, rounded to the pound
ROUNDED = (
    "The largest category in Q3 2026 was **Footwear, at £1,123,572** (1 July to 30 September "
    "2026, after discounts).\n\nThe chart is saved as `outputs/q3_2026_revenue_by_category.svg`."
)


def _expect() -> cx.Expect:
    case = next(c for c in cx.cases() if c.id == "cando-02")
    expect = case.turns[0].expect
    assert expect is not None
    return expect


def test_cando_02s_revenue_is_held_to_the_money_tolerance() -> None:
    expect = _expect()
    revenue = expect.value["revenue"]
    assert revenue["tol"] == cx.money(revenue["value"]).tol
    assert cx.score(expect, ROUNDED, [])["correct"]


def test_a_revenue_past_the_money_tolerance_still_fails() -> None:
    assert not cx.score(_expect(), ROUNDED.replace("1,123,572", "1,125,000"), [])["correct"]
