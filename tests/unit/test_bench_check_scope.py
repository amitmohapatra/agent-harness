"""Harness checks of the ``complex`` suite, each held to what it is about:

* ``ends`` — a turn whose expectation is a clarify may end paused on the harness's
  ``ask_user`` (the question asked as a question to the person, which is what a clarify is),
  wherever such a turn is (the graph arm's ``ambiguity-03`` in the cxA round was one);
* a probe ``own`` to its turn (``carry``'s "no file tool said not found") reads only what the
  turn's run added to the context, not the history it was sent (``carry-06`` turn 2 on
  ``react-deep``: turn 1's legitimate "not found" failed it)."""

from __future__ import annotations

from typing import Any, Final

from benchmark.cost import carry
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


def tool(text: str) -> dict[str, Any]:
    return {"role": "tool", "content": text}


TURN_2: Final = "Read /notes/stock.md back: which SKU has the most units?"
#: Turn 2's request: turn 1's history (a read that said "not found", legitimately), then
#: turn 2's own message and its read.
HISTORY: Final = [
    {"role": "user", "content": "Write the stock to /notes/stock.md."},
    tool("Error: File '/notes/old.md' not found"),
    {"role": "assistant", "content": "Saved /notes/stock.md."},
    {"role": "user", "content": TURN_2},
]


def lacks(messages: list[dict[str, Any]], probe: cx.Probe) -> bool:
    turn = cx.Turn(TURN_2, sent=(probe,))
    (_, check) = cx.checked(turn, "SUCCESS", [{"messages": messages}], 1)
    return bool(check["ok"])


def test_a_probe_of_its_own_turn_ignores_the_history() -> None:
    probe = cx.Probe("lacks", carry.LOST, "the file is there", role="tool", own=True)
    assert lacks([*HISTORY, tool("SKU-01517: 40")], probe)
    assert not lacks([*HISTORY, tool("Error: File '/notes/stock.md' not found")], probe)


def test_a_probe_of_the_whole_context_still_reads_the_history() -> None:
    probe = cx.Probe("lacks", carry.LOST, "nothing was ever lost", role="tool")
    assert not lacks([*HISTORY, tool("SKU-01517: 40")], probe)


def test_carrys_probes_are_of_their_own_turn() -> None:
    probes = [p for c in carry.cases() for t in c.turns for p in t.sent if p.pattern == carry.LOST]
    assert probes and all(p.own for p in probes)
