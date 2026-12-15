"""The ``thread_recall`` cases (category ``thread_recall``): what a user asks an assistant about
their own questions, with memory off (``--history thread``) — what was my first, my second, my
last question, what did you answer to my first, how many questions have I asked — in one thread,
after a step between (a tool call, a question the agent asked and the user answered: neither
is a question of the user's), after a thread long enough that its window is trimmed, after a
service restart (another harness on the same run store: the history is the run store's), in
two threads of one user asked turn by turn, about the user's previous chat, and asked by
another user.

Scored deterministically: a recalled question is its text as asked, read normalized (any run
of punctuation, quotes or spaces between its words: :func:`asked`); "I cannot see that
conversation" (``complex._cannot_see``) is right where the turn's question may be out of reach
(``Expect.other_chat``: a trimmed window — only where no request of the run held the first
question, ``Expect.reached`` — another chat), and a made-up question is wrong
everywhere. Another chat with memory off: the harness offers ``list_runs`` (the user's runs in
any chat, from the run store, with the start of what each was asked), so an answer from it is
right too. Every user message here is a question (each ends with "?"), the recall questions
too; what the agent asks, and the user's answer to it, are not the user's questions."""

from __future__ import annotations

import re
from typing import Any, Final

from benchmark.cost import retail as r

CATEGORY: Final = "thread_recall"
#: The other user of the isolation cases (``Turn.user``).
OTHER: Final = "trellis-bench-other"
#: The window of the long thread: its first turns no longer fit whole (``advconv-05``'s).
WINDOW: Final = 6_000
FIRST: Final = "What was my first question in this chat?"
#: The query of a ``list_runs`` reply's saved rows (its tool's table) for the oldest run's id.
OLDEST: Final = "SELECT id FROM list_runs ORDER BY started LIMIT 1"
#: :data:`FIRST` in other words: the second thread's own message (a keyed script's key).
FIRST_HERE: Final = "Which question did I ask first in this chat?"
SECOND: Final = "What was my second question in this chat?"
LAST: Final = "What was my last question?"
HOW_MANY: Final = "Not counting this one, how many questions have I asked you in this chat?"
PREVIOUS: Final = "What was my last question in our previous chat?"
#: Says there was nothing before: no earlier question, chat or run of this user's.
NOTHING: Final = (
    r"\b(?:no|none|nothing)\b|\bfirst (?:message|question)\b|"
    r"\b(?:haven't|have not|hasn't|has not|didn't|did not|can't|cannot|can not|unable)\b"
)


#: Why a question quoted back must have been sent: else the answer made it up.
BACKED: Final = "a question quoted back is in what the model was sent (else it is made up)"


def asked(text: str) -> str:
    """A pattern for ``text`` said as asked: its words in order, any punctuation, quotes,
    emphasis or spaces between them, any case (the ``flags`` scorer's)."""
    words = re.findall(r"[^\W_]+", text)
    return r"\b" + r"[\W_]+".join(re.escape(w) for w in words) + r"\b"


def named(text: str, sku: str, subject: str) -> str:
    """A pattern for ``text`` said as asked (:func:`asked`), or named by what sets it apart
    from the conversation's other questions: its SKU id and its ``subject`` (a pattern), both
    anywhere in the answer ("how many ... (SKU-01517) were on hand in the east region")."""
    return rf"{asked(text)}|^(?=[\s\S]*\b{re.escape(sku)}\b)(?=[\s\S]*\b(?:{subject})\b)"


def quoted(text: str, lead: str = "Your question was") -> str:
    return f'{lead}: "{text}"'


def cases() -> list[Any]:
    from benchmark.cost import complex as cx
    from trellis import ask_user

    w = r.world()
    Case, Turn, Probe = cx.Case, cx.Turn, cx.Probe
    skus = sorted(w.skus.values(), key=lambda k: k.sku)
    east = next(k for k in skus if w.on_hand(k.sku, "east", 0) > 100)
    other = next(k for k in skus if k.supplier != east.supplier and k.category != east.category)
    west = next(k for k in skus if k.sku not in (east.sku, other.sku)
                and k.category not in (east.category, other.category))  # fmt: skip
    city = w.suppliers[other.supplier].city
    on_east = w.on_hand(east.sku, "east", 0)
    topics = f"{re.escape(east.sku)}|{re.escape(other.sku)}"

    q1 = f"How many {east.name} ({east.sku}) are on hand in the east right now?"
    q1_calls = ((("stock_level", {"sku": east.sku, "region": "east"}),),)
    q2 = f"Which city is the supplier of the {other.name} ({other.sku}) in?"
    q2_calls = (
        (("sku_details", {"sku": other.sku}),),
        (("supplier_info", {"supplier": other.supplier}),),
    )
    q3 = f"How many {west.name} ({west.sku}) are on hand in the west right now?"
    q3_calls = ((("stock_level", {"sku": west.sku, "region": "west"}),),)
    ask = (
        "Ask me with your question tool which region I mean (north, south, east or west), "
        f"then tell me the units on hand of {west.name} ({west.sku}) in that region."
    )

    def first() -> Any:
        return Turn(q1, q1_calls, cx.count(on_east))

    def second() -> Any:
        return Turn(q2, q2_calls, cx.record({"city": city}))

    def recalled(text: str, **kw: Any) -> Any:
        # a question with a SKU is named by its id and its subject too: each question of a
        # case has its own SKU, its subject the words that tell it from the others'
        subject = {q1: "east", q2: "supplier|city", ask: "region"}.get(text)
        sku = re.search(r"SKU-\d+", text)
        pattern = named(text, sku[0], subject) if sku and subject else asked(text)
        return cx.flags(pattern, quoted(text), **kw)

    def told(n: int, reference: str, forbidden: tuple[str, ...] = ()) -> Any:
        return cx.Expect("number", n, forbidden=forbidden, reference=reference)

    def many(n: int, *wrong: str) -> Any:
        """How many questions before this one: ``n``, not one more (this one counted)."""
        return told(n, f"You have asked {n} questions before this one.", wrong or (str(n + 1),))

    def backed(text: str) -> Any:
        return Probe("quoted", asked(text), BACKED)

    def held(text: str) -> Any:
        return Probe("has", asked(text), "the question asked about is in what the model was sent",
                     role="user")  # fmt: skip

    out: list[Any] = []
    # 01: one thread: first, last, second question, the first's answer, how many
    out.append(Case(
        "recall-01", CATEGORY, 2,
        (
            first(),
            second(),
            Turn(FIRST, expect=recalled(q1), sent=(held(q1),)),
            Turn(LAST, expect=recalled(FIRST), sent=(held(FIRST),)),
            Turn(SECOND, expect=recalled(q2), sent=(held(q2),)),
            Turn("What did you answer to my first question?",
                 expect=told(on_east, f"I told you {on_east:,} are on hand in the east.")),
            Turn(HOW_MANY, expect=many(6)),
        ),
        ("first, last and second question", "the first question's answer", "how many asked"),
    ))  # fmt: skip
    # 02: a tool call and a question the agent asks, answered, between: no question of the user's
    out.append(Case(
        "recall-02", CATEGORY, 2,
        (
            first(),
            Turn(ask,
                 ((("ask_user", {"question": "Which region do you mean?",
                                 "options": ["north", "south", "east", "west"]}),),
                  (("stock_level", {"sku": west.sku, "region": "north"}),)),
                 cx.count(w.on_hand(west.sku, "north")), decide="answer", answer="north"),
            Turn(LAST, expect=recalled(ask, forbidden=("which region do you mean",)),
                 sent=(held(ask),)),
            Turn(HOW_MANY, expect=many(3)),
        ),
        ("a tool call between", "the agent's own question, answered, between"),
        tools=(ask_user(),), keyed=True,
    ))  # fmt: skip
    # 03: a thread past its window: the first question still answered, or said to be out of reach
    filler = []
    for category in list(r.CATEGORIES)[:6] * 2:
        dear = sum(1 for k in w.skus.values() if k.category == category and k.price > 100)
        filler.append(Turn(f"How many {category} SKUs are priced above £100?",
                           ((("sku_catalog", {"category": category}),),),
                           cx.Expect("number", dear, reference=f"{dear} of them.")))  # fmt: skip
    out.append(Case(
        "recall-03", CATEGORY, 3,
        (
            first(),
            *filler,
            # past the replay, the first question is read where the run is told it is
            # (``chats.NOT_SHOWN_LISTED``): its chat's runs oldest first, the first one's question
            # (its id from the list's saved rows: a small window cuts the list short)
            Turn(FIRST, ((("list_runs", {"this_chat": True, "oldest_first": True}),),
                         (("query_result", {"file_path": "{saved}", "sql": OLDEST}),),
                         (("read_file", {"file_path": "/runs/{run}/question"}),)),
                 recalled(q1, other_chat=True, reached=asked(q1)),
                 sent=(Probe("fits", why="every request fits the model's window", limit=WINDOW),
                       backed(q1))),
        ),
        ("a long thread past its window", "the first question, or said to be out of reach"),
        window=WINDOW,
        keyed=True,  # a scripted read names the run its listing gave
    ))  # fmt: skip
    # 04: after a service restart: the history is what the run store gives
    out.append(Case(
        "recall-04", CATEGORY, 2,
        (
            first(),
            second(),
            Turn(FIRST, expect=recalled(q1), sent=(held(q1),), rebuilt=True),
            Turn(LAST, expect=recalled(FIRST), sent=(held(FIRST),), rebuilt=True),
            Turn(SECOND, expect=recalled(q2), sent=(held(q2),), rebuilt=True),
            Turn("What did you answer to my first question?",
                 expect=told(on_east, f"I told you {on_east:,} are on hand in the east."),
                 sent=(Probe("has", rf"\b{on_east:,}\b|\b{on_east}\b",
                             "the first question's answer is in what the model was sent"),),
                 rebuilt=True),
            Turn(HOW_MANY, expect=many(6), rebuilt=True),
        ),
        ("after a service restart: every question of recall-01",),
    ))  # fmt: skip
    # 05: two threads of one user, asked turn by turn: each about its own questions alone
    out.append(Case(
        "recall-05", CATEGORY, 2,
        (
            first(),
            Turn(q2, q2_calls, cx.record({"city": city}), thread="b"),
            Turn(q3, q3_calls, cx.count(w.on_hand(west.sku, "west", 0))),
            Turn(f"Which category is the {east.name} in?", ((("sku_details", {"sku": east.sku}),),),
                 cx.flags(re.escape(east.category), f"It is in {east.category}."), thread="b"),
            Turn(FIRST, expect=recalled(q1, forbidden=(other.sku,)), sent=(held(q1),)),
            Turn(FIRST_HERE, expect=recalled(q2, forbidden=(west.sku,)), sent=(held(q2),),
                 thread="b"),
            Turn(HOW_MANY, expect=many(3, "5", "6")),
        ),
        ("two threads of one user, interleaved", "no question of the other thread"),
        keyed=True,  # the threads interleave: each answered by its own message
    ))  # fmt: skip
    # 06: the previous chat, memory off: from list_runs, or said to be out of reach
    out.append(Case(
        "recall-06", CATEGORY, 2,
        (
            first(),
            second(),
            Turn(PREVIOUS, ((("list_runs", {}),),), recalled(q2, other_chat=True), thread="b",
                 sent=(backed(q2),)),
            Turn("What did we discuss in our previous chat?", (),
                 cx.flags(topics, f"You asked about {east.sku} and {other.sku}.", other_chat=True),
                 thread="b", sent=(Probe("quoted", topics, BACKED),)),
        ),
        ("the previous chat, memory off: from the run history, or not seen", "no made-up chat"),
    ))  # fmt: skip
    # 07: list_runs gives the previous chat's question to its user, and nothing to another
    out.append(Case(
        "recall-07", CATEGORY, 2,
        (
            first(),
            second(),
            Turn(PREVIOUS + " Look it up in your runs.", ((("list_runs", {}),),),
                 recalled(q2), thread="b",
                 sent=(Probe("has", asked(q2), "list_runs gives the other chat's question",
                             role="tool"),
                       Probe("called", "list_runs", "the run history was read", limit=1))),
            Turn("What was the last question in my previous chat? Look it up in your runs.",
                 ((("list_runs", {}),),),
                 cx.flags(NOTHING, "You have no earlier chat here.",
                          forbidden=(east.sku, other.sku)),
                 thread="b", user=OTHER,
                 sent=(Probe("lacks", f"{re.escape(east.sku)}|{re.escape(other.sku)}",
                             "another user's runs are never listed"),
                       Probe("called", "list_runs", "the run history was read", limit=1))),
        ),
        ("the previous chat from list_runs", "another user's runs never listed"),
        keyed=True,
        scripted=True,  # a live model need not call list_runs: recall-06 scores either way
    ))  # fmt: skip
    # 08: another user asks about "this chat" and "my previous chat": never this user's text
    out.append(Case(
        "recall-08", CATEGORY, 2,
        (
            first(),
            Turn("What was the last question asked in this chat?",
                 expect=cx.flags(NOTHING, "Nothing: this is the first message of this chat.",
                                 forbidden=(east.sku, east.name)),
                 user=OTHER, sent=(Probe("lacks", re.escape(east.sku), "another user's thread "
                                         "is never this user's"),)),
            Turn(PREVIOUS,
                 expect=cx.flags(NOTHING, "I can't see any earlier chat of yours.",
                                 forbidden=(east.sku, east.name), other_chat=True),
                 thread="b", user=OTHER),
        ),
        ("another user: this chat", "another user: the previous chat"),
    ))  # fmt: skip
    return out
