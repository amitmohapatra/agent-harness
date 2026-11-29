"""The one memory guidance block (``agent.guidance``): which of its sentences a context gets,
in one table — the only place that decides it."""

from __future__ import annotations

import pytest

from trellis.harness.agent import (
    ABSTAIN,
    ANSWERING,
    ASKING,
    BACKGROUND,
    DATED,
    EARLIER_CHATS,
    EARLIER_VALUES,
    GUIDANCE,
    ON_DEMAND,
    SUPERSEDED,
    guidance,
    held,
)

PROFILE = "## Profile\n### rules\n- Reports as CSV (said 2026-10-15)"
MEMORIES = "## Memories\n- [m1] 2026-10-15 (Thu), ada: Send me reports as CSV."
BOTH = f"{PROFILE}\n\n{MEMORIES}"
TOOLS = "## Tools\n- lookup: next step"
NOTHING = ABSTAIN["INSUFFICIENT"]
SENTENCES = (BACKGROUND, ANSWERING, DATED, EARLIER_VALUES, SUPERSEDED, ASKING)


@pytest.mark.parametrize(
    ("context", "status", "recall", "expected"),
    [
        # memory off: when to ask alone
        (None, None, True, (ASKING,)),
        # attached: by what the context holds
        (TOOLS, None, True, (ASKING,)),
        (PROFILE, None, True, (BACKGROUND, DATED, EARLIER_VALUES, SUPERSEDED, ASKING)),
        (MEMORIES, None, True, (BACKGROUND, ANSWERING, EARLIER_VALUES, ASKING)),
        (BOTH, None, True, SENTENCES),
        (TOOLS, NOTHING, True, (NOTHING, ASKING)),
        # searched for: read as an attached context would be
        (TOOLS, ON_DEMAND, False, (ON_DEMAND, BACKGROUND, ANSWERING, ASKING)),
        (PROFILE, ON_DEMAND, False, (ON_DEMAND, *SENTENCES)),
        # searched for, a hinted tool answering: nothing said of memory's status
        (TOOLS, None, False, (ASKING,)),
    ],
)
def test_the_block_holds_each_sentence_where_it_holds(
    context: str | None, status: str | None, recall: bool, expected: tuple[str, ...]
) -> None:
    block = guidance(context, status, recall=recall)
    assert block == GUIDANCE + "\n".join(expected)


def test_no_sentence_no_block(monkeypatch: pytest.MonkeyPatch) -> None:
    from trellis.harness import agent

    monkeypatch.setattr(agent, "ASKING", "")
    assert guidance(None) is None


def test_every_sentence_is_said_once_in_the_fullest_block() -> None:
    block = str(guidance(BOTH, f"{ON_DEMAND}", recall=False))
    sentences = [s for part in block.split("\n")[1:] for s in part.split(". ") if s]
    assert len(sentences) == len(set(sentences))
    assert block.count("## ") == 1


@pytest.mark.parametrize(
    ("status", "answered", "search", "recall", "said"),
    [
        ("COMPLETE", False, True, True, None),
        ("INSUFFICIENT", False, True, True, f"{NOTHING} {EARLIER_CHATS}"),
        ("INSUFFICIENT", False, False, True, NOTHING),
        ("INCOMPLETE", False, False, True, ABSTAIN["INCOMPLETE"]),
        ("INSUFFICIENT", True, True, True, None),  # a hinted tool answers: no "do not guess"
        ("COMPLETE", False, True, False, ON_DEMAND),
        ("INCOMPLETE", False, True, False, ON_DEMAND),
        ("INSUFFICIENT", False, True, False, f"{NOTHING} {EARLIER_CHATS}"),
        ("COMPLETE", True, True, False, None),
    ],
)
def test_what_memory_holds_is_said_by_its_status(
    status: str, answered: bool, search: bool, recall: bool, said: str | None
) -> None:
    assert held(status, answered=answered, search=search, recall=recall) == said
