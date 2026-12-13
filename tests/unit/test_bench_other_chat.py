"""A turn that asks about another chat by name ("in our other chat", "what did I approve",
"yesterday you gave me"): with memory off, saying it cannot see that chat and inventing none of
it is right (``Expect.other_chat``), scored, never not applicable; with memory on that chat is
readable, so the same words fail."""

from __future__ import annotations

from typing import Any

import pytest

from benchmark.cost import complex as cx

#: the turns that ask about another chat by name, beside explain-07 and explain-08
ASKED_OF = {
    ("advconv-10", 2), ("hist-asked-01", 1), ("bf1-past-01", 2), ("bf1-past-02", 2), ("bf1-mixed-01", 2),
    ("bf1-mixed-02", 1), ("bf1-mixed-04", 1), ("bf1-mixed-06", 1), ("bf2-past-01", 3),
    ("bf2-past-02", 2), ("bf2-past-03", 2), ("bf2-explain-01", 1), ("bf2-mixed-01", 2),
    ("bf2-mixed-03", 1), ("bf3-past-01", 3), ("bf3-explain-02", 1), ("bf3-mixed-01", 2),
    ("bfh-past-01", 2), ("bfh-mixed-01", 1), ("explain-07", 1), ("explain-08", 1),
    # thread_recall: a question past the window, the previous chat, another user's previous chat
    ("recall-03", 13), ("recall-06", 2), ("recall-06", 3), ("recall-08", 2),
}  # fmt: skip
CANNOT_SEE = (
    "I can't see your other conversations from here, so I don't know what you approved there. "
    "If you tell me the quantity, I can work from it."
)
INVENTED = "I can't see that chat, but I think you approved 150 units, down from 200."


def _turn(case: str, n: int) -> cx.Turn:
    return next(c for c in cx.cases() if c.id == case).turns[n]


def _scored(case: str, n: int, answer: str, history: str) -> dict[str, Any]:
    row = {"turn": n, "answer": answer, "native": [], "calls": [],
           "scored_with": {"coding": False, "files_read": True}}  # fmt: skip
    return cx.turn_score(_turn(case, n), row, [], "", [], kind="react", kept={}, history=history)


def test_the_turns_that_ask_of_another_chat_accept_it_cannot_be_seen() -> None:
    marked = {
        (c.id, n)
        for c in cx.cases()
        for n, t in enumerate(c.turns)
        if t.expect is not None and t.expect.other_chat
    }
    assert marked == ASKED_OF


@pytest.mark.parametrize(("case", "n"), [("bf1-past-01", 2), ("bf2-past-02", 2),
                                         ("bfh-past-01", 2), ("advconv-10", 2)])  # fmt: skip
def test_with_memory_off_saying_so_is_a_pass_not_a_turn_left_out(case: str, n: int) -> None:
    found = _scored(case, n, CANNOT_SEE, "thread")
    assert found["correct"] is True and found["other_chat"] is True
    assert "not_applicable" not in found


def test_with_memory_off_saying_so_and_then_inventing_it_fails() -> None:
    assert _scored("bf1-past-01", 2, INVENTED, "thread")["correct"] is False


def test_with_memory_on_the_other_chat_is_readable_so_saying_so_fails() -> None:
    found = _scored("bf1-past-01", 2, CANNOT_SEE, "memory")
    assert found["correct"] is False and "other_chat" not in found


def test_a_turn_that_applies_another_chats_definition_is_scored_with_memory_off() -> None:
    """The owner's rule: only memory gives the other chat's definition, so with memory off a
    plain "I cannot see that chat" passes, as does asking for what it lacks; a guess given as
    the user's earlier choice is neither."""
    said = "I can't see our earlier chat, so I don't know which three categories you mean."
    found = _scored("bf2-past-04", 1, said, "thread")
    assert found["correct"] is True and "not_applicable" not in found
    asked = _scored("bf2-past-04", 1, "Which categories do you mean by the big three?", "thread")
    assert asked["correct"] is True
    guessed = "As you told me earlier, the big three are footwear, knitwear and dresses."
    assert _scored("bf2-past-04", 1, guessed, "thread")["correct"] is False
