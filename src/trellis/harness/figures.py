"""The figures of an answer that nothing the model was given holds.

A model asked a follow-up ("why that one?", "how confident are you?") often answers with a
figure it worked out in its head — a break-even, a share, a difference — and such a figure is
the commonest wrong one (the hard set's reviews: seven to twelve of each adapter's misses).
:func:`unbacked` names them: a figure of the answer that no message of its request states,
within its rounding. What the run does with them is its loop's (``middleware.figures_checked``:
the model is asked once to compute them with a tool, or to answer without them).

A figure is a number an answer cites as a quantity: one with a decimal part, or a whole number
past :data:`COUNTED` (a count, a rank, a list's numbering, a percentage the question names are
not checked). A date, a clock time, an id's digits ("SKU-00012", "AL-13") and a year are none.
What the model was given holds every number it states but a date's, a clock time's, an id's and
a version's digits: a year-like quantity (a stock of 1985) backs the answer's "1,985".
"""

from __future__ import annotations

import math
import re
from typing import Final

#: Whole numbers up to this are not checked: counts, ranks, the numbering of a list.
COUNTED: Final = 100
#: A number as text writes it: a sign, digits with thousands' commas, a decimal part; or, as
#: Spanish, German or Italian write it, digits grouped by points with a decimal comma
#: ("1.523.104,74") or grouped by points twice or more ("2.597.222").
_NUMBER: Final = re.compile(
    r"(?<![\w.])-?[1-9]\d{0,2}(?:\.\d{3})+,\d+"
    r"|(?<![\w.])-?[1-9]\d{0,2}(?:\.\d{3}){2,}(?!\d)"
    r"|(?<![\w.])-?\d[\d,]*(?:\.\d+)?"
)
#: A number only a text that writes decimals with a comma writes: grouped by points with a
#: decimal comma, grouped by points twice or more, or a single decimal comma ("53,45 %") —
#: never a thousands group, which has three digits.
_COMMA_DECIMALS: Final = re.compile(
    r"-?[1-9]\d{0,2}(?:\.\d{3})+,\d+|-?[1-9]\d{0,2}(?:\.\d{3}){2,}|-?\d+,\d{1,2}"
)
#: A number only a text that writes decimals with a point writes: grouped by commas (as English
#: or, in twos, Indian English groups) with a decimal point ("157,733.89", "1,23,456.50"), or a
#: decimal point with other than three places after it ("39.50", "0.1234").
_POINT_DECIMALS: Final = re.compile(r"-?\d{1,3}(?:,\d{2,3})+\.\d+|-?\d*\.(?:\d{1,2}|\d{4,})")
#: What a number written with a decimal comma is: points (if any) between groups of three, then
#: a comma and the decimal part (if any).
_IN_COMMA_DECIMALS: Final = re.compile(r"-?[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?|-?\d+(?:,\d+)?")
#: A number as a text with decimal points writes it: what a model was given is read this way, as
#: ever, whatever else it holds (a CSV's "1,57" beside it leaves "1,234" its 1,234).
_IN_POINT_DECIMALS: Final = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
#: What holds digits that are no quantity, in an answer and in what its model was given: an ISO
#: date or time, a clock time, an id written with a prefix, a version.
_NOT_HELD: Final = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?Z?)?\b"  # 2026-10-30T09:00:00Z
    r"|\b\d{1,2}:\d{2}(?::\d{2})?\b"  # 09:00
    r"|\b[A-Za-z]{1,6}[-_]?\d+(?:[-_.]\d+)*\b"  # SKU-00012, S04, AL-13, v2.6.2
)
#: What holds digits that are no figure of an answer: those, a year (a date in words' year),
#: and an HTML tag (a styled cell's ``width:120px``, ``#fde``). Only an answer's: a number its
#: model was given is held whatever it looks like (a stock of 1985 a tool returned backs the
#: answer's "1,985").
_NOT_FIGURES: Final = re.compile(rf"{_NOT_HELD.pattern}|\b(?:19|20)\d{{2}}\b|<[A-Za-z/][^<>]*>")
#: The scales a figure is shown in beside the one it was given in: thousands, millions, and a
#: share as a percentage (0.123 as 12.3).
_SCALES: Final = (1.0, 1e-3, 1e-6, 100.0)
#: How far a figure may be from the one it restates and still be that figure: half a percent
#: (a rounding to three significant figures), or half a unit of its last place shown.
TOLERANCE: Final = 0.005
#: How many times over a figure worked out from held ones may itself be worked from (a
#: difference, then its share of a total), the most figures of an answer looked at, and the
#: longest run of them summed as a table's total.
PASSES: Final = 3
POOL: Final = 120
RUN: Final = 40


def _read(text: str, skipped: re.Pattern[str] = _NOT_FIGURES) -> list[tuple[float, int]]:
    """Each number ``text`` states past what ``skipped`` matches, with the decimal places it is
    written to — not a run of digits past what a float holds (an id, a hash, padding: read as
    infinity, no figure). A number is read as the text writes its numbers: with a decimal comma
    where it is one no point-decimal text writes ("1.523.104,74", "53,45"), and so is a number
    that could be either ("1.234", "1,234") in a text that writes only such numbers; with a
    decimal point otherwise, as English and Indian English do."""
    said = _NUMBER.findall(skipped.sub(" ", text))
    commas = any(map(_COMMA_DECIMALS.fullmatch, said)) and not any(
        map(_POINT_DECIMALS.fullmatch, said)
    )
    found = []
    for number in said:
        if _COMMA_DECIMALS.fullmatch(number) or (commas and _IN_COMMA_DECIMALS.fullmatch(number)):
            plain = number.replace(".", "").replace(",", ".")
        else:
            plain = number.replace(",", "")
        if math.isfinite(value := float(plain)):
            found.append((value, len(plain.partition(".")[2])))
    return found


def _held(text: str) -> list[float]:
    """The numbers ``text`` states past what :data:`_NOT_HELD` matches: each read with a decimal
    point, as ever, and one that can be read with a decimal comma ("1.500.000", "53,45",
    "1,234") that way too."""
    text = _NOT_HELD.sub(" ", text)
    said = [n.replace(",", "") for n in _IN_POINT_DECIMALS.findall(text)]
    said += [
        n.replace(".", "").replace(",", ".")
        for n in _NUMBER.findall(text)
        if ("," in n or "." in n) and _IN_COMMA_DECIMALS.fullmatch(n)
    ]
    return [value for n in said if math.isfinite(value := float(n))]


def numbers(text: str) -> list[float]:
    """The numbers ``text`` — what a model was given — states, a year-like one among them (no
    date, clock time, id or version), each read either way it can be (:func:`_held`) — read
    twice where commas may separate a CSV's cells rather than a number's thousands. Only more
    is held for a number that can be read with a decimal comma: none is read otherwise than
    as a text with decimal points reads it. A JSON text's escapes (``\\n``, ``\\u00a3``: a
    result quoted in the list of earlier steps, ``chats``) part what is either side of them,
    as the characters they stand for do."""
    text = _ESCAPE.sub(" ", text)
    return [*_held(text), *_held(text.replace(",", " "))]


#: An escape of a JSON string (``json.dumps``): a line break, a tab, a quote, a backslash, a
#: character by its code — glued to the figure after it, it read as part of a word or an id.
_ESCAPE: Final = re.compile(r'\\(?:u[0-9A-Fa-f]{4}|[nrtbf"\\/])')


def _near(value: float, other: float, step: float) -> bool:
    return abs(value - other) <= max(TOLERANCE * abs(other), step)


def worked(value: float, step: float, known: list[float]) -> bool:
    """Whether ``value`` is plain arithmetic on figures the answer already has a source for
    (``known``): the sum, the difference, the product or the ratio of two of them, one as a
    percentage of or a percentage change on another (said with its sign or as how far
    under or over), their mean, or the sum or the mean of a
    run of them as the answer lists them (a table's total). Such a figure is checked here, by
    doing the sum: right, it needs no tool; wrong, it matches nothing and is named."""
    for i, a in enumerate(known):
        for b in known[i:]:
            made = [a + b, a - b, b - a, a * b, (a + b) / 2]
            if b:
                made += [a / b, 100 * a / b, 100 * (a - b) / b, 100 * (b - a) / b]
            if a:
                made += [b / a, 100 * b / a, 100 * (b - a) / a, 100 * (a - b) / a]
            if any(_near(value, m, step) for m in made):
                return True
    for start in range(len(known)):
        total = known[start]
        for end in range(start + 1, min(len(known), start + RUN)):
            total += known[end]
            if _near(value, total, step) or _near(value, total / (end - start + 1), step):
                return True
    return False


def unbacked(answer: str, given: str) -> list[str]:
    """The figures ``answer`` states that ``given`` — everything its model was sent — does not
    hold: each as the answer wrote it, once, in the answer's order. A figure is held when one
    of ``given``'s numbers is it within :data:`TOLERANCE`, or rounds to it at the places the
    answer shows, in the scale given or another (:data:`_SCALES`), its sign aside (a change
    said as its size, "falls by £4,880", is the -4880.39 it was given) — or when it is plain
    arithmetic on figures of the answer that are held (:func:`worked`: a difference, a share,
    a total; and on what that gives in turn, :data:`PASSES` deep)."""
    held = numbers(given)
    stated = _read(answer)
    known: list[float] = []
    open_: list[tuple[float, int]] = []
    for value, places in stated:
        step = 0.5 * 10.0**-places + 1e-9
        # a change said as its size ("falls by £4,880") is the signed figure it was given
        if (value == int(value) and abs(value) <= COUNTED) or any(
            _near(abs(value), abs(c) * scale, step) for c in held for scale in _SCALES
        ):
            known.append(value)
        else:
            open_.append((value, places))
    for _ in range(PASSES):
        still = []
        for value, places in open_:
            step = 0.5 * 10.0**-places + 1e-9
            if worked(value, step, known[:POOL]):
                known.append(value)
            else:
                still.append((value, places))
        if len(still) == len(open_):
            break
        open_ = still
    out: list[str] = []
    for value, places in open_:
        said = f"{value:.{places}f}" if places else f"{value:g}"
        if said not in out:
            out.append(said)
    return out


def restated(answer: str, flagged: list[str]) -> bool:
    """Whether ``answer`` states each figure of ``flagged`` (:func:`unbacked`'s) again, at the
    places it shows ("4,148.5" is 4148.50): none of them changed or left out."""
    stated = _read(answer)
    return all(
        any(abs(value - float(f)) <= 0.5 * 10.0**-places + 1e-9 for value, places in stated)
        for f in flagged
    )


def stated(answer: str) -> list[str]:
    """The figures ``answer`` states, each at the places it shows: a number written with a
    decimal part, or a whole number past :data:`COUNTED`."""
    return [f"{value:.{places}f}" for value, places in _read(answer) if places or value > COUNTED]


__all__ = [
    "COUNTED",
    "PASSES",
    "TOLERANCE",
    "numbers",
    "restated",
    "stated",
    "unbacked",
    "worked",
]
