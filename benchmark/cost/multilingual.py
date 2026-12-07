"""The ``complex`` suite's cases asked in another language (category ``multilingual``): each is
an English case of the suite (:data:`ASKED`), its every turn asked in Hindi, Spanish or
Hinglish (Hindi in Latin letters, mixed with English), and nothing else changed: the same
gold calls, the same exact answer, the same probes. A run's table then reads each adapter on
the same question in two languages.

What is checked is what the agent did and the figures and ids it gave, never its words: the
cases are those whose answer is a figure, an id (a SKU's, a supplier's) or a set of them, which
a reply in any language states as they are; the figures as each language writes them (a
decimal comma, Indian or Spanish digit grouping, Devanagari digits: ``complex.numbers``). The
tools' arguments stay the tools' own ("north", "knitwear"): the model maps the user's words to
them ("norte", "prendas de punto"), which is the point of the case.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Final

#: The languages a case is asked in, by the suffix of its id.
LANGUAGES: Final = {"hi": "Hindi", "es": "Spanish", "hing": "Hinglish"}

#: Each case asked again (its id, the language's suffix): its turns' words, in order.
ASKED: Final[dict[tuple[str, str], tuple[str, ...]]] = {
    ("cando-01", "hi"): (
        "सितंबर 2026 में सबसे ज़्यादा revenue वाले 20 SKUs को एक Excel फ़ाइल में export करो "
        "जिसे मैं download कर सकूँ (columns: sku, revenue), और बताओ कि पहले नंबर पर कौन-सा "
        "SKU है और उसका revenue कितना था।",
    ),
    ("stats-04", "es"): (
        "Ajusta una recta por mínimos cuadrados a los ingresos mensuales (enero = 1 ... "
        "septiembre = 9). ¿Cuál es la pendiente por mes y cuál es el pronóstico de la recta "
        "para octubre (mes 10)?",
    ),
    ("multihop-05", "hing"): (
        "September 2026 mein units ke hisaab se hamara best-selling SKU lo. Saare regions "
        "milake uska kitna reorder karna chahiye? reorder qty = 2026-09-03..2026-09-30 (28 "
        "din) ki average daily units sold x (supplier lead time + 7 review days) - units on "
        "hand, upar round karo, kabhi 0 se kam nahi.",
    ),
    ("aggregate-01", "es"): (
        "¿Cuáles fueron los ingresos totales de la región norte en el tercer trimestre de "
        "2026 (julio a septiembre)?",
    ),
    ("formula-04", "hi"): (
        "सभी 25 suppliers (SUP-01 से SUP-25) में से किसका score सबसे ज़्यादा है, जहाँ score = "
        "0.6 x on-time rate + 0.4 x (1 - lead time days / 60)? उसका score भी बताओ।",
    ),
    ("conversation-02", "es"): (
        "¿Cuánto sumaron los ingresos de prendas de punto en julio de 2026?",
        "Perdona, quería decir agosto.",
    ),
    ("freshness-01", "hing"): (
        "Classic Bomber Navy ke total kitne units on hand hain?",
        "Aur ab? Mujhe abhi ka figure chahiye.",
    ),
    ("whatif-01", "hi"): (
        "अगर SKU-00938 ने Q3 2026 में उतनी ही units 10% ज़्यादा दाम पर बेची होतीं, तो हमें "
        "कितना ज़्यादा revenue मिलता?",
    ),
}


def cases(
    asked_of: Sequence[Any], asked: Mapping[tuple[str, str], tuple[str, ...]] = ASKED
) -> list[Any]:
    """The cases ``asked`` (:data:`ASKED`), each a copy of its English case in ``asked_of`` (the
    suite's cases so far) with its turns' words in the other language, its id
    ``<id>-<language>``, its category ``multilingual``, and the language among the edges it
    covers. A case asked in other than its own number of turns is refused."""
    by_id = {case.id: case for case in asked_of}
    out = []
    for (case_id, language), words in asked.items():
        case = by_id[case_id]
        if len(words) != len(case.turns):
            raise ValueError(f"{case_id}: {len(words)} turns asked, {len(case.turns)} in it")
        turns = tuple(
            dataclasses.replace(turn, text=text)
            for turn, text in zip(case.turns, words, strict=True)
        )
        out.append(
            dataclasses.replace(
                case,
                id=f"{case_id}-{language}",
                category="multilingual",
                turns=turns,
                edges=(*case.edges, f"asked in {LANGUAGES[language]}"),
            )
        )
    return out
