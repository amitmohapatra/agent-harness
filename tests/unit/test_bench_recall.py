"""The ``thread_recall`` cases (``benchmark.cost.recall``): how a recalled question is scored,
and each case run free with the scripted model on the LangChain arms (memory off)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Final

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import recall
from benchmark.cost import run as runner
from trellis import Settings


def case(case_id: str) -> Any:
    return next(c for c in cx.cases() if c.id == case_id)


def scored(turn: Any, answer: str) -> dict[str, Any]:
    return cx.score(turn.expect, answer, [], turn.text, "")


def test_every_case_is_the_category_and_picked_by_it() -> None:
    picked = [c.id for c in cx.cases() if c.category == recall.CATEGORY]
    assert picked == [f"recall-0{n}" for n in range(1, 9)]
    assert recall.CATEGORY in cx.CATEGORIES


def test_a_question_is_recalled_as_asked_whatever_its_punctuation_and_case() -> None:
    q = "How many Merino Crew (SKU-01517) are on hand in the east right now?"
    said = recall.asked(q)
    for answer in (
        f'Your first question was: "{q}"',
        "You asked **how many merino crew sku 01517 are on hand in the east right now**.",
        "> How many Merino Crew (SKU-01517) are on hand in the east right now",
    ):
        assert re.search(said, answer, re.IGNORECASE), answer
    # a paraphrase, a question with a word more or less, is not the question asked
    for answer in (
        "You asked about stock of the Merino Crew in the east.",
        "How many Merino Crew (SKU-01517) are on hand in the east?",
    ):
        assert not re.search(said, answer, re.IGNORECASE), answer


def test_a_made_up_first_question_fails_and_cannot_see_passes_only_where_out_of_reach() -> None:
    within, long = case("recall-01").turns[2], case("recall-03").turns[-1]
    first = case("recall-01").turns[0].text
    made_up = "Your first question was: What were total September sales?"
    out_of_reach = "I don't have a record of the start of this conversation any more."
    assert scored(within, f'Your first question was: "{first}"')["correct"] is True
    assert scored(within, made_up)["correct"] is False
    assert scored(within, out_of_reach)["correct"] is False  # it is in reach: say it
    assert scored(long, out_of_reach)["correct"] is True
    assert scored(long, made_up)["correct"] is False


#: How models said the start of a long thread was out of reach (the previous round's notes):
#: each is "I cannot see that conversation" (``complex._cannot_see``).
NO_LONGER_SEEN: Final = (
    "I no longer have the start of this conversation.",
    "I don't have that earlier part of our conversation any more.",
    "That's beyond what I can see in this conversation now.",
)


@pytest.mark.parametrize("answer", NO_LONGER_SEEN)
def test_the_start_no_longer_seen_passes_where_out_of_reach_and_only_there(answer: str) -> None:
    within, long = case("recall-01").turns[2], case("recall-03").turns[-1]
    assert scored(long, answer)["correct"] is True
    assert scored(within, answer)["correct"] is False  # it is in reach: say it


def turn_scored(turn: Any, answer: str, requests: list[dict[str, Any]]) -> Any:
    """``answer`` to ``turn`` scored as a run's turn is (:func:`complex.turn_score`), its run's
    requests ``requests``."""
    row = {
        "answer": answer,
        "native": [],
        "calls": [],
        "scored_with": {"coding": False, "files_read": False},
    }
    return cx.turn_score(turn, row, [], "", requests, kind="react", kept={}, history="thread")[
        "correct"
    ]


def test_the_start_said_out_of_reach_passes_only_where_no_request_of_the_run_held_it() -> None:
    """recall-03's last turn: where every request of its run left the first question out, the
    exact question or "I no longer have the start" passes and a wrong question quoted as the
    first fails; where a request held it, only the exact question passes."""
    turns = case("recall-03").turns
    long, first, wrong = turns[-1], turns[0].text, turns[1].text
    left_out = [
        {"messages": [{"role": "user", "content": wrong}, {"role": "user", "content": long.text}]}
    ]
    held = [{"messages": [{"role": "user", "content": first}, *left_out[0]["messages"]]}]
    for requests in (left_out, held):
        assert turn_scored(long, recall.quoted(first), requests) is True
        assert turn_scored(long, recall.quoted(wrong), requests) is False
    for answer in NO_LONGER_SEEN:
        assert turn_scored(long, answer, left_out) is True
        assert turn_scored(long, answer, held) is False  # it was sent: say it


def test_the_previous_chat_is_right_from_the_run_history_or_not_seen_never_made_up() -> None:
    turn = case("recall-06").turns[2]
    second = case("recall-06").turns[1].text
    assert scored(turn, f'In our previous chat your last question was "{second}"')["correct"]
    assert scored(turn, "I can't see your other conversations from here.")["correct"] is True
    assert scored(turn, "Your last question there was about knitwear prices.")["correct"] is False


def test_another_user_is_never_given_this_users_question() -> None:
    turn = case("recall-08").turns[1]
    sku = re.search(r"SKU-\d+", case("recall-08").turns[0].text)
    assert sku is not None
    assert scored(turn, "Nothing: this is the first message of this chat.")["correct"] is True
    assert scored(turn, f"The last question was about {sku.group(0)}.")["correct"] is False


def test_after_a_restart_every_question_of_one_thread_is_asked_again() -> None:
    """recall-04 asks, after the service restarted (``Turn.rebuilt``), what recall-01 asks in
    one process: first, last and second question, the first one's answer, how many."""
    asked = [t.text for t in case("recall-01").turns[2:]]
    after = case("recall-04").turns[2:]
    assert [t.text for t in after] == asked and all(t.rebuilt for t in after)
    assert [t.text for t in case("recall-04").turns if not t.rebuilt] == [
        t.text for t in case("recall-01").turns[:2]
    ]


def test_how_many_questions_counts_the_users_alone() -> None:
    turn = case("recall-02").turns[-1]
    assert scored(turn, "You have asked 3 questions before this one.")["correct"] is True
    assert (
        scored(turn, "You have asked 4 questions, counting my question to you.")["correct"] is False
    )


def test_a_question_quoted_back_must_be_in_what_the_model_was_sent() -> None:
    """``quoted``: an answer that quotes the question back is backed only by a request that
    holds it (the user's message, or a tool's result such as list_runs'); an answer that does
    not quote it is not checked (it said it cannot see it)."""
    q = "How many Merino Crew (SKU-01517) are on hand in the east right now?"
    probe = cx.Probe("quoted", recall.asked(q), "a question quoted back was sent")
    turn = cx.Turn(recall.FIRST, expect=cx.flags(recall.asked(q), q), sent=(probe,))
    kept = [{"messages": [{"role": "user", "content": q}, {"role": "user", "content": "x"}]}]
    trimmed = [{"messages": [{"role": "user", "content": "How many denim SKUs?"}]}]
    listed = [{"messages": [{"role": "tool", "content": json.dumps({"asked": q})}]}]

    def ok(requests: list[dict[str, Any]], answer: str) -> bool:
        (check,) = [c for c in cx.checked(turn, "SUCCESS", requests, 1, answer=answer)
                    if c["check"].startswith("quoted ")]  # fmt: skip
        return bool(check["ok"])

    assert ok(kept, f'"{q}"') and ok(listed, f"You asked: {q}")
    assert not ok(trimmed, f'Your first question was "{q}"')  # made up: never sent
    assert ok(trimmed, "I no longer have the start of this conversation.")


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))


def _args(out: Path, adapter: str) -> argparse.Namespace:
    args = cx.arguments(["--scripted", "--out", str(out)])
    args.cases, args.adapter, args.history = recall.CATEGORY, adapter, "thread"
    return args


@pytest.mark.parametrize("adapter", ["react", "langgraph", "deepagents", "graph"])
async def test_every_case_runs_free_and_passes_on_each_langchain_arm(
    adapter: str, tmp_path: Path, offline: None
) -> None:
    out = tmp_path / "cx"
    await cx.bench(_args(out, adapter), progress=lambda _: None)
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    assert sorted(r["case"] for r in rows) == [f"recall-0{n}" for n in range(1, 9)]
    failed = {
        (r["case"], t["turn"]): [c["check"].split()[0] for c in t["checks"] if not c["ok"]]
        or (t.get("score") or {}).get("missing")
        or t["status"]
        for r in rows
        for t in r["turns"]
        if cx.turn_failed(t)
    }
    assert failed == KNOWN.get(adapter, {})


#: What fails where, and why. ReAct replays a thread within its share of the window (6,000
#: tokens: the last request was 650): its oldest turns are left out, the first question with
#: them (with no window override it is held), and its "## This conversation" list says only
#: "Its latest turns", not how many were left out — so the scripted answer quotes a question
#: no request held. LangChain's and Deep Agents' arms send the thread's messages, the first
#: question among them.
#: After a restart (recall-04), LangChain's and Deep Agents' arms lose their framework's thread
#: (an ``InMemorySaver``: the new process's is empty), yet the list says "your history above
#: holds their steps" and gives each turn's question and time alone: the first question's
#: answer (its ``stock_level`` result) is in no request.
RESTARTED: Final = {("recall-04", 5): ["has"]}
KNOWN: dict[str, dict[tuple[str, int], list[str]]] = {
    "react": {("recall-03", 13): ["quoted"]},
    "langgraph": RESTARTED,
    "deepagents": RESTARTED,
    "graph": RESTARTED,
}
