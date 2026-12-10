"""The owner's rule for a turn that asks for a file (the cando cases' ``file`` probes): it passes
only if the run kept the file asked for, whatever its answer says. A probe not checked on the
run (the scripted model where only code makes the file; a file only code makes, on a run with
none) does not fail it."""

from __future__ import annotations

from typing import Any

from benchmark.cost import complex as cx

#: cando-03 turn 0 (react, cxA): the figure right, the script never kept for the user
NOT_SAVED = (
    "The population standard deviation of units per line for West sales in September 2026 is "
    "**1.677**. That is across 1,528 lines, with a mean of 3.4653 units per line.\n\n"
    "I could not save the script to your outputs folder. The folder became unwritable partway "
    'through: it was readable at first, then every write and listing returned "Permission '
    'denied". The script and the data extract are in `/tmp/w/` instead.'
)


def _turn() -> cx.Turn:
    case = next(c for c in cx.cases() if c.id == "cando-03")
    return case.turns[0]


def _score(kept: dict[str, bytes], *, coding: bool = True, files_read: bool = True) -> Any:
    row = {"turn": 0, "answer": NOT_SAVED, "native": [], "calls": [],
           "scored_with": {"coding": coding, "files_read": files_read}}  # fmt: skip
    return cx.turn_score(_turn(), row, [], "", [], kind="react", kept=kept, history="thread")


def test_a_right_figure_without_the_file_asked_for_fails() -> None:
    found = _score({})
    assert found["correct"] is False
    assert found["missing"] == [r"the file asked for (\.py$)"]


def test_the_file_asked_for_kept_passes() -> None:
    assert _score({"west_sep2026_units_stdev.py": b"print(1.677)\n"})["correct"] is True


def test_a_file_probe_not_checked_on_the_run_does_not_fail_it() -> None:
    # the scripted model's run, where only code makes the file: its files are not read
    assert _score({}, files_read=False)["correct"] is True
    # a script only code makes, on a run with no code
    assert _score({}, coding=False)["correct"] is True
