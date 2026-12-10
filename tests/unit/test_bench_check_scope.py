"""Harness checks of the ``complex`` suite, each held to what it is about:

* ``ends`` — a turn whose expectation is a clarify may end paused on the harness's
  ``ask_user`` (the question asked as a question to the person, which is what a clarify is),
  wherever such a turn is (the graph arm's ``ambiguity-03`` in the cxA round was one)."""

from __future__ import annotations

from typing import Any, Final

from benchmark.cost import complex as cx

CLARIFY: Final = cx.Turn("How is the parka selling?", expect=cx.clarify(["SKU-1", "SKU-2"]))
NUMBER: Final = cx.Turn("How many units of SKU-1?", expect=cx.count(4))


def ends(turn: cx.Turn, status: str, **kw: Any) -> bool:
    (check, *_) = cx.checked(turn, status, [], 1, **kw)
    assert check["check"] == "ends"
    return bool(check["ok"])


def test_a_clarify_paused_on_ask_user_ends_as_it_should() -> None:
    assert ends(CLARIFY, "PAUSED", native={"ask_user"})
    assert ends(CLARIFY, "PAUSED", calls=[{"tool": "ask_user", "status": "ok"}])


def test_a_pause_on_anything_else_or_for_another_kind_still_fails() -> None:
    assert not ends(CLARIFY, "PAUSED")  # paused, and not to ask the person
    assert not ends(CLARIFY, "PAUSED", native={"find_sku"})
    assert not ends(NUMBER, "PAUSED", native={"ask_user"})  # a figure was asked for
    assert not ends(CLARIFY, "ERROR", native={"ask_user"})
    assert ends(CLARIFY, "SUCCESS")
