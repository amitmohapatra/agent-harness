"""The user-scenario suite's scripted model (``tests/scenarios/brains.py``): what it says it was
given, as the scenarios read it — this chat's history (``SEEN``) apart from what memory recalls
across the user's chats (``MEM``)."""

from __future__ import annotations

from datetime import UTC, datetime

from tests.scenarios.brains import decide, parse, token
from trellis.harness import chats


def test_the_previous_conversations_line_is_recall_not_this_chats_history() -> None:
    """With memory on, a chat's first message is told the user's last message in their previous
    conversation (``chats.PREVIOUS``): recall across the user's chats, as memory's
    ``## Memories`` is — said as recalled (``MEM``), never as this chat's history (``SEEN``),
    which the stress scenario checks holds no other chat's message. Its turns still are."""
    previous = chats.Previous(f"{token('c70', 1)} hi", datetime(2026, 11, 30, 10, tzinfo=UTC))
    context = chats.said(chats.Facts(first=True, previous=previous), "UTC")
    first = parse(decide([("system", context), ("user", f"{token('c10', 1)} hi")]).answer)
    assert first.mine == token("c10", 1)
    assert first.seen == set() and first.mem == {token("c70", 1)}
    later = decide(
        [
            ("system", context),
            ("user", f"{token('c10', 1)} hi"),
            ("assistant", "noted"),
            ("user", f"{token('c10', 2)} hi"),
        ]
    )
    assert parse(later.answer).seen == {token("c10", 1)}  # this chat's own turn: its history
