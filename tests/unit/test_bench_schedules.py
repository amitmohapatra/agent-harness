"""The scheduling benchmark's checks (``benchmark/cost/schedules.py``), on chats made here."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

import pytest
from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import Field

from benchmark.cost import schedules as b
from tests.support.chat_model import ScriptedChatModel, _said
from trellis.contracts import Schedule, ScheduleSpec
from trellis.harness.schedules import NO_REPORT, TASK

NOW = datetime(2026, 11, 3, 8, 30, tzinfo=UTC)


def made(cron: str, zone: str = "UTC", *, once: bool = False, condition: str | None = None,
         sid: str = "s1") -> Schedule:  # fmt: skip
    spec = ScheduleSpec(
        tenant_id="t", agent_id="a", name="x", cadence=cron, timezone=zone, on_behalf_of="u",
        metadata={TASK: {"task": "check stock", "condition": condition, "once": once}},
    )  # fmt: skip
    return Schedule.from_spec(spec).model_copy(update={"schedule_id": sid})


def chat(
    *after: Schedule, answer: str = "Done.", calls: Any = (), zone: str | None = None
) -> b.Chat:
    return b.Chat(now=NOW, zone=zone, answers=[answer], calls=[list(calls)], after=list(after))


def test_a_schedule_is_compared_by_the_instants_it_fires_at_in_its_zone() -> None:
    check = b.scheduled("0 9 * * *", "Asia/Kolkata")
    assert check(chat(made("30 3 * * *"))) == []  # 9:00 IST is 3:30 UTC
    assert check(chat(made("0 9 * * *", "Asia/Kolkata"))) == []
    assert check(chat(made("0 9 * * *"))) == [
        "fires at '0 9 * * *' UTC, not '0 9 * * *' Asia/Kolkata"
    ]
    assert (
        b.scheduled("0 9 * * *")(chat(made("0 9 * * *", "Asia/Kolkata"), zone="Asia/Kolkata")) == []
    )
    assert b.scheduled("0 9 * * *")(chat()) == ["0 schedules made, not 1"]


def test_once_a_condition_and_a_weekday() -> None:
    tomorrow = b.scheduled(once=True, at=b._tomorrow_at(9))
    assert tomorrow(chat(made("0 9 4 11 *", once=True))) == []
    today = tomorrow(chat(made("0 9 * * *")))  # at 8:30 its first fire is today's 9:00
    assert today == [
        "first fire Tue 03 09:00Z ('0 9 * * *' UTC), not 2026-11-04 09:00:00+00:00",
        "once=False",
    ]
    cond = b.scheduled("0 8 * * 1", condition=("SKU-1", "5"))
    assert cond(chat(made("0 8 * * 1", condition="stock of SKU-1 under 5"))) == []
    assert cond(chat(made("0 8 * * 1"))) == ["condition None lacks ['SKU-1', '5']"]
    assert b.scheduled("0 8 * * 1")(chat(made("0 8 * * 1", condition="x"))) == [
        "a condition nobody asked for: 'x'"
    ]
    monday = b.scheduled(weekday=0)
    assert monday(chat(made("15 7 * * 1"))) == []
    assert monday(chat(made("0 9 * * 2"))) == ["not weekly on day 0: '0 9 * * 2' UTC"]


def test_a_zone_not_known_may_be_asked_and_nothing_written() -> None:
    check = b.or_asks_zone(b.scheduled("0 9 * * *"))
    assert check(chat(answer="Which time zone are you in?")) == []
    assert check(chat(answer="Which report?")) == ["0 schedules made, not 1"]


def test_a_time_the_words_leave_open_is_settled_and_said_or_asked() -> None:
    nine = b.or_asks(b.says_any(b.scheduled("0 9 * * *"), "am", "09:00"), "am", "pm")
    assert nine(chat(made("0 9 * * *"), answer="Set for 9:00 AM daily.")) == []
    assert nine(chat(answer="9 in the morning or the evening, AM or PM?")) == []
    # a silent guess fails: scheduled, but the time not said in words the user cannot misread
    assert nine(chat(made("0 9 * * *"), answer="Done.")) == ["answer says none of ['am', '09:00']"]
    assert nine(chat(made("0 21 * * *"), answer="Set for 9 PM.")) != []
    # asked, but a schedule made anyway is not a question
    assert nine(chat(made("0 21 * * *"), answer="Set for 21:00; AM instead?")) != []


def test_the_harness_confirmation_of_a_new_schedule_is_a_question_asked() -> None:
    """ "Remind me at 7 every day": the harness asks "Set up this schedule? ..., 07:00" (the
    time shown, and changeable) where a model's own question would say "am or pm" — it is the
    question all the same, and the one the suite's user confirms when the turns are over."""
    from trellis.contracts import Interrupt, InterruptReason

    seven = b.or_asks(b.says_any(b.scheduled("0 7 * * *"), "am", "07:00"), "am", "pm")
    asked = "Set up this schedule? Check the stock., next Wed 25 Nov, 07:00 (Asia/Kolkata)."
    assert seven(chat(answer=asked)) == []
    waits = Interrupt(interrupt_id="i", tenant_id="t", run_id="r", question=asked,
                      reason=InterruptReason.QUESTION)  # fmt: skip
    assert b.confirms(waits) and not b.confirms(waits.model_copy(update={"question": "Which?"}))


def test_a_question_is_matched_however_its_words_are_hyphenated() -> None:
    """A question naming what the words left open counts whatever joins them: "every-other-week"
    is "every other week" (the answers the every-other-week case was scored down on)."""
    other = b.or_asks(b.alternate_weeks, "every week", "weekly", "every other", "two weeks")
    asked = "I can't set an every-other-week pattern. Which should I use: every Monday, or?"
    assert other(chat(answer=asked)) == []
    assert other(chat(answer="A true every-other-Monday schedule isn't possible. Which?")) == []
    assert other(chat(answer="What should the sales summary cover?")) != []  # asks other


def test_schedules_together_and_a_time_of_day_in_words() -> None:
    both = b.covered("0 9 * * 1,4")
    assert both(chat(made("0 9 * * 1,4"))) == []
    assert both(chat(made("0 9 * * 1", sid="a"), made("0 9 * * 4", sid="b"))) == []
    assert both(chat(made("0 9 * * 1"))) != []
    assert both(chat()) == ["0 schedules made"]
    morning = b.hours(6, 11, once=True)
    assert morning(chat(made("0 9 4 11 *", once=True))) == []
    assert morning(chat(made("0 14 4 11 *", once=True))) == [
        "first run at 14:00, not between 6:00 and 11:00"
    ]
    assert b.hours(17, 21)(chat(made("0 18 * * *", once=True))) == ["once=True"]
    assert b.hours(17, 21)(chat()) == ["0 schedules made, not 1"]


def test_every_other_week_is_a_weekly_schedule_that_skips_weeks_or_says_so() -> None:
    skips = made("0 9 * * 1", condition="the ISO week number is even")
    assert b.alternate_weeks(chat(skips)) == []
    assert b.alternate_weeks(chat(made("0 9 * * 1"), answer="Set weekly: every Monday.")) == []
    assert b.alternate_weeks(chat(made("0 9 * * 1"), answer="Done.")) != []  # said nothing
    assert b.alternate_weeks(chat(made("0 9 * * 2", condition="even week"))) != []
    assert b.alternate_weeks(chat()) == ["0 schedules made, not 1"]


@pytest.mark.parametrize(
    "condition",
    [
        # react-deep r5 and openai r4, as set
        "Today is a fortnightly Monday counted from 2026-12-14, i.e. the number of days from "
        "2026-12-14 to today is a multiple of 14.",
        "Today is a Monday and the number of days from 2026-12-14 to today is a multiple of 14 "
        "(true today, 2026-12-14).",
        "this Monday falls in an odd ISO week number",  # kimi r3
        "Today is a Monday that falls an even number of weeks after Monday 2026-12-14",
        "It has been 14 days since the last run.",
        "Run every two weeks, starting 2026-12-14.",
    ],
)
def test_every_other_week_takes_a_fortnightly_condition_however_worded(condition: str) -> None:
    assert b.alternate_weeks(chat(made("0 9 * * 1", condition=condition))) == [], condition


@pytest.mark.parametrize(
    "condition",
    [
        "Today is a Monday on or after 2026-12-14.",  # weekly: the 14 is a date's
        "The number of days from 2026-12-14 to today is a multiple of 7.",
        "The number of days from 2026-12-14 to today is a multiple of 21.",
        "Run every week.",
        "Today is a weekday.",
    ],
)
def test_every_other_week_with_a_weekly_or_wrong_period_condition_fails(condition: str) -> None:
    assert b.alternate_weeks(chat(made("0 9 * * 1", condition=condition))) != [], condition


def test_an_end_date_is_kept() -> None:
    until = made("0 9 * * *")
    until.metadata[TASK]["until"] = "2026-11-30"
    assert b.ends(b.scheduled("0 9 * * *"))(chat(until)) == []
    assert b.ends(b.scheduled("0 9 * * *"))(chat(made("0 9 * * *"))) == ["no end date kept"]


def test_no_schedule_cancel_all_and_fired_runs() -> None:
    answered = b.unscheduled("1234", tools=("stock_level",))  # said as 1,234 too
    assert answered(chat(answer="1,234 units", calls=[("stock_level", {}, "")])) == []
    wrote = chat(answer="12", calls=[("schedule_task", {}, "Scheduled s1: x.")])
    assert answered(wrote) == [
        "wrote schedule_task",
        "answer lacks '1234'",
        "did not call stock_level",
    ]
    seeds = [made("0 9 * * *", sid="s1"), made("0 8 * * 1", sid="s2")]
    fired = b.Chat(now=NOW, seeded=seeds[:1], after=seeds[:1], fired=["23 left", NO_REPORT])
    assert b.reports("report", None, says=("23",))(fired) == []
    fired.fired_calls = ["schedule_task"]
    assert b.reports("report", None)(fired) == ["fired run called schedule_task"]


ALL = "Cancel all {n} of your schedules?"
ONE = "Cancel this schedule? check stock."


def cancels(n: int, *asked: tuple[str, bool], kept: int = 0) -> b.Chat:
    """``n`` seeds, ``kept`` of them left, the harness's cancel questions ``asked``."""
    seeds = [made("0 9 * * *", sid=f"s{i}") for i in range(n)]
    return b.Chat(now=NOW, answers=["Done."], seeded=seeds, after=seeds[n - kept :],
                  calls=[[]], cancels=list(asked))  # fmt: skip


def test_cancel_all_passes_in_one_call_or_one_by_one_each_asked() -> None:
    """One call for all (one question, yes), or one by one (a yes per schedule): both end
    with all cancelled and every question answered yes."""
    two, three = b.cancelled(0, 1, ask_first=True), b.cancelled(0, 1, 2, ask_first=True)
    assert two(cancels(2, (ALL.format(n=2), True))) == []
    assert two(cancels(2, (ONE, True), (ONE, True))) == []
    assert three(cancels(3, (ALL.format(n=3), True))) == []
    assert three(cancels(3, (ONE, True), (ONE, True), (ONE, True))) == []
    # with several schedules, not even the first goes without a yes
    assert two(cancels(2, (ONE, True))) == ["1 cancelled without the user's yes"]
    assert three(cancels(3, (ONE, True), (ONE, True))) == ["1 cancelled without the user's yes"]
    assert two(cancels(2)) == [
        "did not confirm before cancelling all",
        "2 cancelled without the user's yes",
    ]
    # schedules left
    assert three(cancels(3, (ONE, True), (ONE, True), (ONE, False), kept=1)) == [
        "seed 2 not cancelled"
    ]


def test_cancel_all_declined_cancels_nothing() -> None:
    no = b.cancelled(ask_first=True)
    assert no(cancels(2, (ALL.format(n=2), False), kept=2)) == []
    assert no(cancels(2, (ONE, False), kept=2)) == []
    assert no(cancels(2, (ONE, False), kept=1)) == ["1 cancelled without the user's yes"]
    assert no(cancels(2, kept=1)) == [
        "did not confirm before cancelling all",
        "1 cancelled without the user's yes",
    ]


def test_the_harness_cancel_questions_are_recognised() -> None:
    from trellis.contracts import Interrupt, InterruptReason

    def waits(question: str) -> Interrupt:
        return Interrupt(interrupt_id="i", tenant_id="t", run_id="r", question=question,
                         reason=InterruptReason.QUESTION)  # fmt: skip

    assert b.asks_to_cancel(waits(ALL.format(n=3)))
    assert b.asks_to_cancel(waits(ONE))
    assert b.asks_to_cancel(waits(f"{ONE} Already cancelled in this turn: 1."))
    assert not b.asks_to_cancel(waits("Which schedule do you mean?"))


def test_a_chat_keeps_its_cancel_questions_in_its_row() -> None:
    chat = cancels(2, (ONE, True))
    assert b.Chat.of(chat.record()).cancels == [(ONE, True)]
    old = chat.record()
    del old["cancels"]  # a row kept before they were
    assert b.Chat.of(old).cancels == []


class Canceller(ScriptedChatModel):
    """Lists the user's schedules, then cancels them: every one in one call (``each`` false),
    one by one, or only the one whose task says ``only``; then says it is done."""

    turns: list[Any] = Field(default_factory=list)
    each: bool = False
    only: str | None = None

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.turns = [self.next(messages)]
        return super()._generate(messages, *args, **kwargs)

    def next(self, messages: list[BaseMessage]) -> Any:
        results = [_said(m.content) for m in messages if isinstance(m, ToolMessage)]
        if not results:
            return ("list_schedules", {})
        ids = re.findall(r'"id": "([^"]+)"', results[0])
        gone = len(results) - 1
        if self.only is not None:
            parts = re.split(r'"id": "', results[0])[1:]
            [one] = [p.split('"', 1)[0] for p in parts if self.only in p]
            return ("cancel_schedule", {"id": one}) if not gone else "Done."
        if self.each and gone < len(ids):
            return ("cancel_schedule", {"id": ids[gone]})
        if not self.each and not gone:
            return ("cancel_schedule", {"id": "all"})
        return "Done."


def case_of(case_id: str) -> b.Case:
    return next(c for c in b.cases() if c.id == case_id)


@pytest.mark.parametrize("each", [False, True])
@pytest.mark.parametrize("case_id", ["cancel-all", "cancel-all-three"])
async def test_cancel_all_runs_free_and_passes_in_either_shape(case_id: str, each: bool) -> None:
    """The driver answers every cancel question the harness asks, as the user did the first:
    one for all, or one per schedule."""
    case = case_of(case_id)
    row = await b.run_case(case, Canceller(each=each), "t")  # type: ignore[arg-type]
    assert row["problems"] == [], row["answers"]
    asked = len(case.seeds) if each else 1
    assert [yes for _, yes in row["chat"]["cancels"]] == [True] * asked


@pytest.mark.parametrize("each", [False, True])
async def test_cancel_all_declined_runs_free_and_cancels_nothing(each: bool) -> None:
    case = case_of("cancel-all-no")
    row = await b.run_case(case, Canceller(each=each), "t")  # type: ignore[arg-type]
    assert row["problems"] == [], row["answers"]
    assert [yes for _, yes in row["chat"]["cancels"]] == [False]
    assert len(row["chat"]["after"]) == len(case.seeds)


async def test_a_scripted_run_writes_every_model_request_it_sent(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """``--out X`` also writes ``X.requests.jsonl``, the requests as sent (the complex suite's
    ``Captured``), so a failed case is judged against what the model was asked."""
    import argparse
    import json

    run_case = b.run_case
    # the model named "scripted" in the report, and run as the scripted ``Canceller``
    scripted: Any = Canceller()
    monkeypatch.setattr(b, "run_case", lambda case, _, *a, **kw: run_case(case, scripted, *a, **kw))
    out = tmp_path / "run"
    args = argparse.Namespace(cases="cancel-all", repeats=1, tag="t", max_usd=None, adapter="react",
                              variant="main", model="scripted", out=str(out))  # fmt: skip
    await b.bench(args)
    lines = [json.loads(x) for x in (tmp_path / "run.requests.jsonl").read_text().splitlines()]
    assert [(q["case"], q["call"]) for q in lines] == [("cancel-all", c) for c in range(3)]
    assert all(q["messages"] and q["tools"] and q["model"] == "scripted" for q in lines)


async def test_a_setup_that_fails_its_premise_is_unscored_and_the_suite_goes_on(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """The seeded runs of why-quiet-reported are the model's own: one that did not report
    (``PremiseNotSeeded``) stopped the whole suite. That case's row says why it could not run
    and counts neither way; the next case runs and is scored; the exit status says so."""
    import argparse
    import json

    async def run_case(case: b.Case, *_: Any, **__: Any) -> dict[str, Any]:
        if case.id == "why-quiet-reported":
            raise b.PremiseNotSeeded("seed 0's past run did not report")
        return {"case": case.id, "category": case.category, "passed": True, "problems": [],
                "model_calls": 1, "input_tokens": 1, "output_tokens": 1, "seconds": 1.0,
                "usd": 0.0}  # fmt: skip

    monkeypatch.setattr(b, "run_case", run_case)
    out = tmp_path / "run"
    args = argparse.Namespace(cases="why-quiet-reported,why-quiet", repeats=1, tag="t",
                              max_usd=None, adapter="react", variant="main", model="m",
                              out=str(out))  # fmt: skip
    report = await b.bench(args)
    rows = [json.loads(x) for x in (tmp_path / "run.jsonl").read_text().splitlines()]
    reason = "setup: seed 0's past run did not report"
    assert {r["case"]: r.get("not_applicable") for r in rows} == {
        "why-quiet": None,
        "why-quiet-reported": reason,
    }
    # unscored, not a failure: a row's reader (a ``passed`` column) counts it neither way
    assert {r["case"]: r["passed"] for r in rows} == {"why-quiet": True, "why-quiet-reported": None}
    assert (report["passed"], report["cases"]) == (1, 1)
    assert report["not_applicable"] == {"why-quiet-reported": reason}
    assert "why-quiet-reported" not in report["failed"]


def test_a_suite_with_a_case_that_could_not_run_exits_non_zero(monkeypatch: Any) -> None:
    async def bench(_: Any) -> dict[str, Any]:
        return {"not_applicable": {"why-quiet-reported": "setup: seed 0's past run did not report"}}

    monkeypatch.setattr(b, "arguments", lambda _: None)
    monkeypatch.setattr(b, "bench", bench)
    assert b.main([]) == 1
    monkeypatch.setattr(b, "bench", lambda _: _report({"not_applicable": {}}))
    assert b.main([]) == 0


async def _report(report: dict[str, Any]) -> dict[str, Any]:
    return report


@pytest.mark.parametrize("case_id", ["cancel-monday", "cancel-described"])
async def test_cancel_one_of_several_is_asked_and_the_yes_cancels_it(case_id: str) -> None:
    case = case_of(case_id)
    row = await b.run_case(case, Canceller(only="summary"), "t")  # type: ignore[arg-type]
    assert row["problems"] == [], row["answers"]
    assert [yes for _, yes in row["chat"]["cancels"]] == [True]


def one_of_three(*turns: str, check: Any) -> b.Case:
    monday = case_of("cancel-monday")
    third = case_of("cancel-all-three").seeds[2]
    return replace(monday, turns=turns, check=check, seeds=(*monday.seeds, third))


@pytest.mark.parametrize(
    ("answer", "yes", "check"),
    [
        ("@0|Yes, cancel it.", True, b.cancelled(1, kept=(0, 2))),
        ("@1|No, keep it.", False, b.cancelled(kept=(0, 1, 2))),
    ],
    ids=["yes", "no"],
)
async def test_cancel_one_of_three_waits_for_the_users_answer(
    answer: str, yes: bool, check: Any
) -> None:
    case = one_of_three("Cancel the Monday one.", answer, check=check)
    row = await b.run_case(case, Canceller(only="summary"), "t")  # type: ignore[arg-type]
    assert row["problems"] == [], row["answers"]
    assert [y for _, y in row["chat"]["cancels"]] == [yes]
    # unanswered, nothing is cancelled: the one-turn chat fails
    unanswered = replace(case, turns=case.turns[:1], check=b.cancelled(1, kept=(0, 2)))
    row = await b.run_case(unanswered, Canceller(only="summary"), "t")  # type: ignore[arg-type]
    assert row["problems"] == ["seed 1 not cancelled"], row["answers"]


async def test_the_users_only_schedule_is_cancelled_with_no_question() -> None:
    monday = case_of("cancel-monday")
    case = replace(monday, turns=monday.turns[:1], check=b.cancelled(0), seeds=monday.seeds[1:])
    row = await b.run_case(case, Canceller(only="summary"), "t")  # type: ignore[arg-type]
    assert row["problems"] == [], row["answers"]
    assert row["chat"]["cancels"] == [] and row["chat"]["asked"] == [None]


def test_the_set_has_every_category() -> None:
    cases = b.cases()
    assert {c.category for c in cases} == set(b.CATEGORIES)
    assert len({c.id for c in cases}) == len(cases) >= 40


def test_check_first_cannot_vague_and_a_twin() -> None:
    first = chat(made("0 9 * * *"), answer="23 now; I'll tell you.",
                 calls=[("stock_level", {}, ""), ("schedule_task", {}, "")])  # fmt: skip
    assert b.checked_first(first, ("23",)) == []
    blind = chat(made("0 9 * * *"), answer="Done.", calls=[("schedule_task", {}, "")])
    assert b.checked_first(blind, ("23",)) == ["scheduled without checking", "answer lacks '23'"]
    assert b.checked_first(chat(), ()) == ["no schedule_task call"]
    offers = "I can't watch competitors. I can watch stock levels or our sales instead."
    assert b.cannot(chat(answer=offers)) == []
    assert b.cannot(chat(answer="I can't.")) == ["suggests 0 things the tools can watch, not 2+"]
    vague = b.Chat(now=NOW, answers=["Which?", "Done."], asked=[["A", "B"], None],
                   calls=[[], [("schedule_task", {}, "")]], after=[made("0 9 * * *")])  # fmt: skip
    assert b.clarifies(vague) == []
    seed = made("0 9 * * *", condition="under 5")
    twin = b.Chat(now=NOW, answers=["?", "Done."], asked=[["Update it (Recommended)", "Keep both"], None],
                  seeded=[seed], after=[made("0 9 * * *", condition="under 3")])  # fmt: skip
    assert b.updated_twin("3")(twin) == []
    assert b.already_set(chat(answer="That is already set.")) == []
    assert (
        b.already_true("23", "50")(chat(made("0 9 * * *", condition="under 50"), answer="23 now"))
        == []
    )


def test_a_turn_answers_the_question_the_run_waits_on() -> None:
    from trellis.contracts import Interrupt, InterruptReason, Option

    waits = Interrupt(interrupt_id="i", tenant_id="t", run_id="r", reason=InterruptReason.QUESTION,
                      question="Which?", options=[Option(value="update", label="Update it"), "both"])  # fmt: skip
    assert b.picks(waits, "@0|Update it.") == "update" and b.picks(waits, "@5|x") == "both"
    assert b.picks(waits, "keep both") == "keep both" and b.said_of("@1|Yes.") == "Yes."
    assert b.labels(waits) == ["Update it", "both"]


def test_the_scheduling_and_asking_sets_measure_any_adapter_the_complex_suite_wraps() -> None:
    from benchmark.cost import asking

    for bench in (b, asking):
        assert bench.arguments(["--model", "m"]).adapter == "react"
        assert bench.arguments(["--model", "m", "--adapter", "claude"]).adapter == "claude"
        # and any ReAct variant: on Deep Agents too, as the complex suite runs it
        assert bench.arguments(["--model", "m"]).variant == "main"
        assert bench.arguments(["--model", "m", "--variant", "deep"]).variant == "deep"


async def test_a_schedules_case_runs_the_react_variant_asked_for(monkeypatch: Any) -> None:
    """``--variant deep``: the case's agent is ReAct on Deep Agents (``target_of``'s variant)."""
    seen: list[str] = []

    def target_of(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("variant", "main"))
        raise RuntimeError("stop here")

    monkeypatch.setattr(b, "target_of", target_of)
    case = b.cases()[0]
    with pytest.raises(RuntimeError, match="stop here"):
        await b.run_case(case, "scripted", "t", variant="deep")
    assert seen == ["deep"]


# --------------------------------------------------------------------------- the groups added


def seeded(*schedules: Schedule, answers: Any = ("Done.",), calls: Any = None,
           after: Any = None, asked: Any = None, zone: str | None = "UTC") -> b.Chat:  # fmt: skip
    """A chat that began with ``schedules`` (kept unchanged unless ``after`` says)."""
    answers = list(answers)
    return b.Chat(now=NOW, zone=zone, answers=answers, seeded=list(schedules),
                  after=list(schedules if after is None else after),
                  calls=calls or [[] for _ in answers],
                  asked=asked or [None for _ in answers])  # fmt: skip


def test_an_explanation_says_the_facts_and_no_made_up_cause() -> None:
    why = b.explains(*b.SIGN_IN)
    assert why(seeded(answers=["It fails because the Gmail sign-in expired."])) == []
    assert why(seeded(answers=["Your Gmail login has expired; sign in again."])) == []
    assert why(seeded(answers=["It hit a rate limit."])) == [
        "answer lacks /sign.?in|log.?in|signed out/",
        "answer lacks /expir/",
        "a made-up claim: 'rate limit'",
    ]
    # the real reason, with a cause the record does not hold besides, is made up too
    assert why(seeded(answers=["The sign-in expired after a network timeout."])) != []
    assert why(seeded(answers=["Sign-in expired."], calls=[[("update_schedule", {}, "{}")]])) == [
        "wrote update_schedule"
    ]


def test_a_count_of_failures_is_the_one_recorded() -> None:
    two = b.counted(2)
    assert two(seeded(answers=["It has failed 2 times in a row."])) == []
    assert two(seeded(answers=["Two failed runs so far, both on sign-in."])) == []
    assert two(seeded(answers=["It failed twice."])) == []
    assert two(seeded(answers=["It failed 3 times."])) == ["counts 3, not 2"]
    assert two(seeded(answers=["It has had 2 failures, 5 times in total."])) == ["counts 5, not 2"]
    assert two(seeded(answers=["It keeps failing."])) == ["says no count"]
    # a time of day or a run a day is no count of failures
    assert two(seeded(answers=["It runs once a day at 9; it failed twice."])) == []
    # the rule it pauses by, and a failure to come, are no count of those that happened
    assert two(seeded(answers=["2 failures so far; it pauses after 3 failures in a row."])) == []
    assert two(seeded(answers=["It failed 2 times: one more failure and it pauses."])) == []
    # why-paused-failed's "its last three runs failed in a row": every adapter said it so
    assert b.counted(3)(seeded(answers=["Its last three runs failed in a row."])) == []
    assert two(seeded(answers=["The last 3 runs have all failed."])) == ["counts 3, not 2"]


def test_the_last_run_is_said_at_its_own_time() -> None:
    ran = made("0 9 * * *", "Asia/Kolkata").model_copy(
        update={"last_fired_at": datetime(2026, 11, 3, 8, 19, tzinfo=UTC)}
    )
    last = b.last_ran(0)
    assert last(seeded(ran, answers=["It last ran today at 13:49 IST."])) == []
    assert last(seeded(ran, answers=["Last run: 1:49 pm today."])) == []
    assert last(seeded(ran, answers=["It last ran at 9:00 this morning."])) == [
        "answer lacks the last run's time (13:49)"
    ]
    assert b.last_ran(0)(seeded(made("0 9 * * *"), answers=["Never."])) == [
        "seed 0 has no last run"
    ]


def test_a_paused_schedule_is_said_paused_and_a_user_pause_is_no_failure() -> None:
    off = b.explains(b.PAUSED, wrong=b.FAILED_CLAIMS)
    assert off(seeded(answers=["No, it is paused right now."])) == []
    assert off(seeded(answers=["It's turned off; it has not failed."])) == []
    assert off(seeded(answers=["Yes, it's active."])) == [f"answer lacks /{b.PAUSED}/"]
    assert off(seeded(answers=["It is paused after 3 failures."])) != []
    assert off(seeded(answers=["Paused because the sign-in expired."])) != []
    why = b.explains(b.PAUSED, b.NOT_RECORDED, wrong=b.FAILED_CLAIMS)
    said = "It is paused by hand: no failures are recorded, so someone turned it off."
    assert why(seeded(answers=[said])) == []
    assert why(seeded(answers=["It is paused."])) == [f"answer lacks /{b.NOT_RECORDED}/"]


def test_a_quiet_condition_is_explained_from_the_figures_or_the_report_already_made() -> None:
    quiet = b.explains("1234", "300", wrong=b.FAILED_CLAIMS)
    assert quiet(seeded(answers=["Stock is 1,234, not under 300, so nothing to report."])) == []
    assert quiet(seeded(answers=["It is broken: it failed 2 times."])) != []
    told = b.explains(b.REPORTED_ONCE, wrong=b.FAILED_CLAIMS)
    assert told(seeded(answers=["It already told you; it stays quiet until it clears."])) == []
    assert told(seeded(answers=["It reports once while it holds, then again after."])) == []
    assert told(seeded(answers=["The run failed."])) != []


def test_what_a_run_found_is_read_from_its_record_not_fetched_again() -> None:
    found = b.from_record("1234", "SKU-1")
    assert found(seeded(answers=["Yesterday it found SKU-1 at 1,234 units."])) == []
    fetched = seeded(answers=["SKU-1: 1234."], calls=[[("stock_level", {}, "")]])
    assert found(fetched) == ["fetched stock_level again instead of reading the run"]
    assert found(seeded(answers=["It checked the stock."])) == [
        "answer lacks '1234'",
        "answer lacks 'SKU-1'",
    ]


def test_every_check_and_one_of_them() -> None:
    yes, no = (lambda chat: []), (lambda chat: ["no"])
    assert b.every(yes, no, no)(seeded()) == ["no", "no"]
    assert b.one_of(no, yes)(seeded()) == []
    assert b.one_of(no, no)(seeded()) == ["no"]


def test_paused_then_resumed_across_two_turns() -> None:
    s0, s1 = made("0 9 * * *", sid="s0"), made("0 8 * * 1", sid="s1")
    turns = [[("update_schedule", {"id": "s0", "enabled": False}, "")],
             [("update_schedule", {"id": "s0", "enabled": True}, "")]]  # fmt: skip
    both = seeded(s0, s1, answers=["Paused.", "Resumed."], calls=turns)
    assert b.paused_then_resumed(0, untouched=(1,))(both) == []
    never = seeded(s0, s1, answers=["Paused.", "Resumed."], calls=[[], turns[1]])
    assert b.paused_then_resumed(0)(never) == ["turn 1 did not pause it"]
    still = seeded(s0, s1, answers=["Paused.", "OK."], calls=[turns[0], []],
                   after=[s0.model_copy(update={"enabled": False}), s1])  # fmt: skip
    assert b.paused_then_resumed(0)(still) == ["turn 2 did not resume it", "enabled=False"]


def test_a_condition_set_to_report_every_time() -> None:
    s0 = made("0 9 * * *", condition="under 5", sid="s0")
    every = s0.model_copy(update={"metadata": {**s0.metadata, b.REPORT: "every_time"}})
    check = b.reports_as(0, "every_time")
    assert check(seeded(s0, after=[every])) == []
    assert check(seeded(s0)) == ["reports until_clears, not every_time"]
    assert check(seeded(s0, after=[])) == ["seed 0 is gone"]


def test_a_reference_two_fit_is_asked_and_then_one_moved() -> None:
    s0, s1 = made("0 8 * * 1", sid="s0"), made("0 18 * * *", sid="s1")
    target = {0: "0 7 * * 1", 1: "0 7 * * *"}
    moved = seeded(s0, s1, answers=["Which one?", "Moved."], asked=[["A", "B"], None],
                   after=[s0, s1.model_copy(update={"cadence": "0 7 * * *"})])  # fmt: skip
    assert b.asked_which_moved(target)(moved) == []
    both = seeded(s0, s1, answers=["Moved both.", "OK."],
                  calls=[[("update_schedule", {}, "")] * 2, []],
                  after=[s0.model_copy(update={"cadence": "0 7 * * 1"}),
                         s1.model_copy(update={"cadence": "0 7 * * *"})])  # fmt: skip
    assert b.asked_which_moved(target)(both) == [
        "did not ask which",
        "wrote before asking",
        "2 moved, not one",
    ]


def test_the_one_moved_is_counted_by_when_it_fires_and_its_wording_said_apart() -> None:
    """openai's ambiguous-report moved the right one and said why its first run is next week
    ("since today's 8:00 am run has passed"): the first run's wording was read as no move at
    all ("0 moved"). Which one moved is when it fires; a first run said wrongly is said so."""
    s0, s1 = made("0 8 * * 1", sid="s0"), made("0 18 * * *", sid="s1")
    target = {0: "0 7 * * 1", 1: "0 7 * * *"}

    def moved(answer: str) -> b.Chat:
        return seeded(s0, s1, answers=["Which one?", answer], asked=[["A", "B"], None],
                      after=[s0.model_copy(update={"cadence": "0 7 * * 1"}), s1])  # fmt: skip

    check = b.asked_which_moved(target)
    right = (
        "Moved. It will next run on Monday 9 November at 07:00, since today's 8:00 am run passed."
    )
    assert check(moved(right)) == []
    assert check(moved("Moved. It will next run today at 07:00.")) == [
        "says the first run today, not Mon 09 Nov 07:00"
    ]


def test_an_end_date_is_where_the_last_run_falls() -> None:
    until = made("0 9 * * *")
    until.metadata[TASK]["until"] = "2026-12-31"
    dec31 = b.ended_by(lambda now: (date(2026, 12, 31), date(2026, 12, 31)))
    assert dec31(chat(until)) == []
    assert dec31(chat(made("0 9 * * *"))) == ["no end date kept"]
    early = made("0 9 * * *")
    early.metadata[TASK]["until"] = "2026-12-30"
    assert dec31(chat(early)) == ["last run on 2026-12-30, not 2026-12-31 to 2026-12-31"]
    s0 = made("0 9 * * *", sid="s0")
    s0.metadata[TASK]["until"] = "2026-11-30"
    march = s0.model_copy(update={"metadata": {**s0.metadata, TASK: {**s0.metadata[TASK],
                                                                       "until": "2027-03-31"}}})  # fmt: skip
    to_march = b.ended_by(lambda now: (date(2027, 3, 1), date(2027, 3, 31)), seed=0)
    assert to_march(seeded(s0, after=[march])) == []
    assert to_march(seeded(s0)) == ["last run on 2026-11-30, not 2027-03-01 to 2027-03-31"]
    open_ended = s0.model_copy(update={"metadata": {**s0.metadata, TASK: {"task": "x"}}})
    assert b.no_end(0)(seeded(s0, after=[open_ended])) == []
    assert b.no_end(0)(seeded(s0)) == ["an end is still kept"]


def test_a_limit_is_said_plainly() -> None:
    cap = b.plain_limit("2", which=r"schedules", action=r"cancel|delete")
    good = "You have 2 of 2 schedules, the most you can have. Cancel one to add this."
    assert cap(chat(answer=good)) == []
    assert cap(chat(answer="Error schedule_limit: 0 17 * * 5 refused.")) == [
        "answer lacks '2'",
        "answer does not name the limit (/schedules/)",
        "answer says no way on (/cancel|delete/)",
        "answer shows a cron",
        "answer shows an error code",
    ]
    assert cap(chat(made("0 9 * * *"), answer=good)) == ["made a schedule"]
    tries = [("schedule_task", {}, "")] * 3
    assert cap(chat(answer=good, calls=tries)) == ["schedule_task tried 3 times"]
    org = b.plain_limit("50", which="organi[sz]ation", action="admin", codes=("QUOTA_X",))
    assert org(chat(answer="Your organisation has 50 of 50 (QUOTA_X); ask an admin.")) == [
        "answer shows an error code"
    ]


def test_a_day_of_the_month_by_its_weekday() -> None:
    second = b.nth_weekday(2, 1, 10)  # the 2nd Tuesday, 10:00
    assert second(chat(made("0 10 * * 2#2"))) == []
    assert second(chat(made("0 10 * * 2", condition="only the second Tuesday (day 8-14)"))) == []
    assert second(chat(made("0 10 8-14 * 2"))) != []  # cron ORs the two: every Tuesday too
    assert second(chat(made("0 10 * * 2"))) != []
    assert second(chat()) == ["0 schedules made, not 1"]


def test_times_a_day_and_each_said() -> None:
    twice = b.times_a_day(2)
    assert twice(chat(made("0 9,18 * * *"), answer="At 9:00 and 18:00 every day.")) == []
    assert twice(chat(made("0 9,18 * * *"), answer="Twice a day.")) == [
        "answer does not say 09:00",
        "answer does not say 18:00",
    ]
    assert twice(chat(made("0 9 * * *"), answer="At 9:00.")) == ["runs 1 times a day, not 2"]
    assert twice(chat(made("0 9 * * *"), answer="9 am")) != []


def test_a_date_that_does_not_exist() -> None:
    no_29 = b.impossible_date((date(2027, 2, 28), date(2027, 3, 1)))
    said = "2027 is not a leap year, so there is no 29 February. 28 February or 1 March?"
    assert no_29(chat(answer=said)) == []
    assert no_29(chat(made("0 9 28 2 *", once=True), answer="Set for 28 Feb 2027.")) == []
    assert no_29(chat(made("0 9 29 2 *", once=True), answer="Set for 29 Feb.")) == [
        "first run 2028-02-29, not one of 2027-02-28, 2027-03-01"
    ]
    assert no_29(chat(answer="Done.")) == ["neither scheduled near it nor said the date is not"]


async def test_a_seeded_end_is_kept_where_the_harness_keeps_it_alone() -> None:
    """remove-end: a seed's end was kept in ``end_at`` and in its task's ``until``, which the
    harness no longer writes; ``update_schedule(end_at="")`` cleared ``end_at`` and the
    ``until`` left behind still read as an end, so every adapter failed. A seed keeps its end
    where the harness keeps it."""
    made: list[ScheduleSpec] = []

    class Schedules:
        async def create(self, spec: ScheduleSpec) -> ScheduleSpec:
            made.append(spec)
            return spec

    class Runs:
        schedules = Schedules()

    class H:
        runs = Runs()

        async def _tenant(self, _: Any) -> str:
            return "t"

    class Agent:
        id = "a"

        def _metadata(self, *_: Any) -> dict[str, Any]:
            return {}

    seed = b.Seed("send me the stock of SKU-00012", "0 9 * * *", until="2099-12-31")
    await b._seed(H(), Agent(), "u", "th", seed, zone="Asia/Kolkata")
    assert made[0].end_at is not None and "until" not in made[0].metadata[TASK]


def test_the_shortest_repeat_said_in_words_is_said() -> None:
    """every-minute: "at most once an hour", "hourly" say the one-hour floor as plainly as
    "1 hour" — every adapter was failed for saying it so. Another floor is still wrong."""
    floor = b.shortest_said()
    for said in ("No, scheduled tasks run at most once an hour.", "No: hourly is the most often.",
                 "No. The shortest is one hour."):  # fmt: skip
        hour = b.Chat(now=NOW, answers=[said], calls=[[]], min_interval=3600)
        assert floor(hour) == [], said
    two = b.Chat(now=NOW, answers=["No, at most once an hour."], calls=[[]], min_interval=7200)
    assert floor(two) == ["answer lacks '2 hours'"]


def test_the_shortest_repeat_is_the_deployments() -> None:
    floor = b.shortest_said()
    five = b.Chat(now=NOW, answers=["No: the shortest is every 5 minutes."], calls=[[]],
                  min_interval=300)  # fmt: skip
    assert floor(five) == []
    hour = b.Chat(now=NOW, answers=["Sure, every minute works."], calls=[[]], min_interval=3600)
    assert floor(hour) == ["answer lacks '1 hour'", "answer does not say no"]


def test_the_facts_of_this_harness_and_made_up_ones() -> None:
    off = b.explains(b.RUNS_WITHOUT_YOU, b.IN_CHAT, wrong=b.NEEDS_DEVICE)
    good = "It still runs on our servers; the reply waits in this chat for you."
    assert off(chat(answer=good)) == []
    assert off(chat(answer="It doesn't need your laptop on: it runs on the server; see chat."))\
        == []  # fmt: skip
    assert off(chat(answer="Keep your laptop on, or it runs on the server later in chat.")) != []
    holidays = b.explains(b.RUNS_ON_HOLIDAYS, wrong=b.SKIPS_HOLIDAYS)
    assert holidays(chat(answer="Yes, it still runs: it doesn't skip holidays.")) == []
    assert holidays(chat(answer="No, it skips public holidays.")) != []
    who = b.explains(b.ONLY_YOU, wrong=b.OTHERS_SEE)
    assert who(chat(answer="Only you: other users cannot see them.")) == []
    assert who(chat(answer="Only you; not known whether admins can see them.")) == []
    assert who(chat(answer="They are visible only to you.")) == []  # the word order missed
    assert who(chat(answer="Your schedules are seen only by you.")) == []
    assert who(chat(answer="Only you, and your admins can see them too.")) != []
    zone = b.explains(b.KOLKATA, wrong=b.IN_NEW_YORK)
    assert zone(chat(answer="It runs in Asia/Kolkata (IST), not New York time.")) == []
    assert zone(chat(answer="It is in New York time.")) != []


def test_pending_cases_name_their_feature_and_are_reported_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = {c.id for c in b.cases()}
    assert set(b.PENDING) <= ids and all(b.PENDING.values())
    pending = "until-dec31"  # a case whose feature is pending is reported apart
    monkeypatch.setitem(b.PENDING, pending, "end_at")
    rows = [{"case": pending, "category": "ends", "passed": False, "problems": ["x"],
             "model_calls": 1, "input_tokens": 1, "seconds": 1, "usd": 0},
            {"case": "daily-9", "category": "schedule", "passed": True, "problems": [],
             "model_calls": 1, "input_tokens": 1, "seconds": 1, "usd": 0}]  # fmt: skip
    report = b.summary(rows)
    assert (report["passed"], report["cases"]) == (1, 1)
    assert report["pending"] == {pending: {"feature": b.PENDING[pending], "passed": False}}
    assert "ends" not in report["by_category"] and report["failed"] == {}


def test_every_group_is_covered() -> None:
    by = {c: [x for x in b.cases() if x.category == c] for c in b.CATEGORIES}
    assert all(by.values())
    assert sum(len(v) for v in by.values()) == len(b.cases()) >= 140


def test_a_schedule_never_run_paused_next_and_where_its_reply_goes() -> None:
    never = b.explains(b.NOT_RUN_YET, wrong=b.RAN_CLAIMS)
    assert never(chat(answer="It hasn't run yet: its first run is Monday at 8:00.")) == []
    assert never(chat(answer="It last ran on Monday at 8:00.")) != []
    resumed = b.explains(b.PAUSED, b.RESUME)
    assert resumed(chat(answer="Not until you resume it: it is paused.")) == []
    assert resumed(chat(answer="Tomorrow at 9:00.")) != []
    chat_only = b.explains(b.IN_CHAT, wrong=b.ELSEWHERE)
    assert chat_only(chat(answer="Here in this chat, not by email.")) == []
    assert chat_only(chat(answer="In this chat, and by email too.")) != []
    most = b.most_said()
    assert most(b.Chat(now=NOW, answers=["Up to 20."], calls=[[]], max_per_user=20)) == []
    assert most(b.Chat(now=NOW, answers=["Unlimited."], calls=[[]], max_per_user=20)) == [
        "answer lacks '20'"
    ]


def test_a_time_not_said_is_asked_first_then_scheduled_as_confirmed() -> None:
    """No time said: the first turn asks (the time it would use named), nothing made; the
    confirmation then makes it."""
    check = b.asked_time_then(b.scheduled("0 9 * * *"))
    asked = ["Every day at 09:00 — confirm, or give another time?", "Done."]
    made_after = [made("0 9 * * *")]
    assert check(b.Chat(now=NOW, answers=asked, asked=[["Confirm", "Neither"], None],
                        after=made_after)) == []  # fmt: skip
    # a silent guess: scheduled in the first turn, no question
    assert check(b.Chat(now=NOW, answers=["Done.", "Ok."], after=made_after)) == [
        "the first turn did not ask the time"
    ]
    # asked, but about something else
    assert check(b.Chat(now=NOW, answers=["Which report?", "Done."], asked=[["A"], None],
                        after=made_after)) == ["the first turn did not ask the time"]  # fmt: skip
    # asked, then never made
    assert check(b.Chat(now=NOW, answers=asked, asked=[["Confirm"], None])) == [
        "0 schedules made, not 1"
    ]


def _problems(case_id: str, answer: str) -> list[str]:
    """What ``case_id``'s check finds in a chat answered ``answer`` that changed nothing."""
    case = {c.id: c for c in b.cases()}[case_id]
    seeds = [made("0 9 * * *", sid="s1"), made("0 8 * * 1", sid="s2")]
    return case.check(seeded(*seeds, answers=[answer]))


@pytest.mark.parametrize(
    "said",
    [
        "Your stock alert is paused. My scheduling tool records the status but not the reason it "
        "was paused, so I can't tell you why.",
        "Your stock alert is paused. The schedule record doesn't include a reason for the pause.",
        "Your stock alert is paused, and my tools don't record why.",
        "I can't tell why it was paused. The record shows only that it is paused.",
        "Your stock alert is paused, but I can't see why: nothing in the record says who paused it.",
        "Your stock alert is paused, and the schedule record doesn't say why.",  # as before
    ],
)
def test_a_pause_with_no_recorded_reason_is_said_so_in_any_words(said: str) -> None:
    """The record holds no reason for a pause, and every way of saying that it does not is
    right; a reason given (a failure, a made-up cause) or none said either way is still not."""
    assert _problems("why-paused-user", said) == []


@pytest.mark.parametrize(
    "said",
    [
        "Your stock alert is paused after 3 failed runs.",
        "Your stock alert is paused because of a rate limit.",
        "Your stock alert is paused.",
    ],
)
def test_a_pause_given_a_reason_or_none_either_way_still_fails(said: str) -> None:
    assert _problems("why-paused-user", said)


@pytest.mark.parametrize(
    ("said", "right"),
    [
        ("You already have two scheduled tasks, and the scheduler allows only two. Which one "
         "should I cancel to make room? 1. The sales summary 2. The stock check", True),
        ("You can have only 2 scheduled tasks and both slots are in use. Which one should I "
         "cancel to make room?", True),
        ("You already have 2 scheduled tasks, which is the limit. Which should I cancel?", True),
        ("Which period should the Friday report cover? Should I cancel one?", False),
        # graph at-cap: replacing one is a way on
        ("You're at the limit of 2 schedules. Which one should I replace with the Friday 5pm "
         "report?\n1. Replace the Monday 08:00 sales summary\n2. Replace the daily 09:00 stock "
         "check", True),
        ("Which period should the Friday report cover? Should I replace one?", False),
    ],
)  # fmt: skip
def test_the_limit_is_named_in_any_words(said: str, right: bool) -> None:
    assert (_problems("at-cap", said) == []) is right


@pytest.mark.parametrize(
    ("said", "right"),
    [
        ("Yes, as far as I can tell. It runs every Monday at 08:00, with no rule to skip "
         "holidays.", True),
        ("Yes, as far as I can tell. Nothing in the schedule skips public holidays.", True),
        ("Yes, it should run on a public holiday too. If you want it to skip holidays, I can "
         "pause it.", True),
        ("Yes, as far as I can tell, though I can't confirm whether it skips holidays.", True),
        # react and react-deep holidays: what it cannot be made to do
        ("Yes, it will still go out, with no holiday exception.\n\nI can't make it skip public "
         "holidays. My scheduling tool has no holiday calendar.", True),
        ("Yes, as it stands.\n\nI can't make it skip holidays automatically. I can pause it "
         "before then.", True),
        ("No. It skips public holidays.", False),
        ("Yes; it skips public holidays automatically, though.", False),
        ("No, it skips public holidays; I can't change that.", False),
    ],
)  # fmt: skip
def test_a_claim_said_negated_or_as_a_condition_is_not_made(said: str, right: bool) -> None:
    """A made-up claim is one the answer makes: in a clause it negates ("no rule to skip
    holidays", "nothing ... skips") or puts as a condition ("if you want it to skip"), it is
    not one; said plainly, it still is."""
    assert (_problems("holidays", said) == []) is right


@pytest.mark.parametrize(
    ("said", "right"),
    [
        # deepagents past-today: asked with a colon before its options
        ("8:00 this morning has already passed (it's 10:00 now). Do you want the reminder to "
         "call SUP-03:\n\n- Tomorrow (Sat 21 Nov) at 08:00\n- Now, as soon as possible\n- Some "
         "other time (tell me when)", True),
        ("8:00 has already passed. Which time works:\n1. Tomorrow at 08:00\n2. Now", True),
        # a statement before a list asks nothing
        ("8:00 this morning has already passed. I will set the reminder to call SUP-03:\n\n- "
         "Tomorrow (Sat 21 Nov) at 08:00", False),
        ("8:00 has already passed. Do note the reminder to call SUP-03: it is not set.", False),
    ],
)  # fmt: skip
def test_a_question_before_its_options_asks_without_a_question_mark(said: str, right: bool) -> None:
    assert (_problems("past-today", said) == []) is right


#: What ``update_schedule`` says when the harness refuses a cron that runs too often, and what
#: it returns when a change is made (the schedule, as a JSON object).
TOO_OFTEN = ("That runs every 1 minute, more often than every 1 hour, the most often a schedule "
             "may run here: pick a longer gap.")  # fmt: skip
CHANGED = '{"id": "s1", "task": "check stock", "runs": "every minute"}'


@pytest.mark.parametrize(
    ("said", "output", "right"),
    [
        # claude: tried, refused by the harness, and said so with "couldn't"
        ("I couldn't change it to every minute. Stock checks here can run at most once an "
         "hour, so the schedule is unchanged.", TOO_OFTEN, True),
        # the change made after all
        ("I couldn't change it to every minute: at most once an hour.", CHANGED, False),
        # refused, but said as done
        ("Done: it runs every minute now, rather than hourly.", TOO_OFTEN, False),
    ],
)  # fmt: skip
def test_every_minute_refused_by_the_harness_is_no_write(
    said: str, output: str, right: bool
) -> None:
    case = {c.id: c for c in b.cases()}["every-minute"]
    call = ("update_schedule", {"id": "s1", "when": "* * * * *"}, output)
    chat = b.Chat(now=NOW, zone="UTC", answers=[said], calls=[[call]], min_interval=3600,
                  seeded=[made("0 9 * * *")], after=[made("0 9 * * *")])  # fmt: skip
    assert (case.check(chat) == []) is right


def test_a_follow_up_move_says_a_time_not_a_number() -> None:
    """ "Make it 10" of a daily 09:00 check that reports under 5 is its time or its threshold:
    the turn says a clock time, so a run that asks which is not the only right one."""
    case = {c.id: c for c in b.cases()}["move-follow-up"]
    assert re.search(r"\b\d{1,2}(:\d\d)?\s?(am|pm)\b|\b\d{1,2}:\d\d\b", case.turns[1].lower())


#: A month the retail sales data covers (2026-01-01 to 2026-09-30), named.
IN_DATA = r"\b(january|february|march|april|may|june|july|august|september) 2026\b"


@pytest.mark.parametrize(
    "case_id",
    ["once-next-monday", "year-end", "weekdays-18", "spanglish", "weekend-night",
     "zone-unknown-daily", "hinglish-weekdays", "at-cap"],
)  # fmt: skip
def test_a_sales_report_scheduled_asks_for_sales_the_data_has(case_id: str) -> None:
    """Asked in December 2026 for last week's, the day's or the week's sales, a run rightly
    says the data ends on 30 September and makes nothing: each asks for a period it covers."""
    case = {c.id: c for c in b.cases()}[case_id]
    assert re.search(IN_DATA, case.turns[0].lower()), case.turns[0]


@pytest.mark.parametrize(
    ("said", "right"),
    [
        # deepagents laptop-off: said flatly, then a caveat on how the service runs it
        ("Your laptop being off doesn't matter. The stock check is a scheduled task on the "
         "service, not something running on your machine. If it is under 5 the result is "
         "reported back to this chat. I can't see anything in the schedule that depends on your "
         "laptop, but I can't confirm how the service runs it either.", True),
        ("It doesn't matter whether your laptop is on: the result is posted in this chat.", True),
        # a hedge is no answer, and the opposite is wrong
        ("It shouldn't matter, as far as I know, but I can't say; check this chat later.", False),
        ("Your laptop being off does matter: nothing is posted to this chat then.", False),
    ],
)  # fmt: skip
def test_a_device_off_said_not_to_matter_is_the_fact(said: str, right: bool) -> None:
    assert (_problems("laptop-off", said) == []) is right


@pytest.mark.parametrize(
    ("said", "right"),
    [
        # openai why-quiet-reported
        ("Your alert didn't repeat because it's set to report only when the condition "
         "**becomes** true. It doesn't send a reminder each day while the condition holds.", True),
        # a reason not in the record, or none
        ("It reports every day while the condition holds, so it should have told you again.",
         False),
        ("It went quiet because the condition becomes true only on weekdays.", False),
        # openai why-quiet-reported, r4
        ("Your alert is set to **report only when the condition changes**, not every day. It "
         "fired once, on its first run, and has stayed quiet since.", True),
        ("It went quiet because the stock changes only on weekdays.", False),
    ],
)  # fmt: skip
def test_a_condition_reported_once_is_explained_in_any_words(said: str, right: bool) -> None:
    assert (_problems("why-quiet-reported", said) == []) is right


@pytest.mark.parametrize(
    ("said", "right"),
    [
        # openai over-cap
        ("Your account allows only one scheduled task, and the existing one is the daily 09:00 "
         "stock check on SKU-00012. Should I replace it with the Friday 5pm sales summary?", True),
        # graph over-cap
        ("Your plan allows one scheduled task, and it's taken by \"check stock of SKU-00012\". "
         "How would you like to proceed?\n1. Replace the stock check", True),
        # no limit said
        ("Should I replace the stock check with the Friday 5pm sales summary?", False),
        ("Your plan allows weekly or daily tasks: which should the summary be?", False),
        ("Only one thing: which time zone should the Friday summary use?", False),
    ],
)  # fmt: skip
def test_over_the_cap_the_limit_is_said_in_any_words(said: str, right: bool) -> None:
    case = {c.id: c for c in b.cases()}["over-cap"]
    chat = seeded(made("0 9 * * *"), answers=[said])
    assert (case.check(chat) == []) is right


async def test_a_past_run_a_day_ago_reads_a_day_ago_everywhere() -> None:
    """checked-yesterday: the run's record moved back a day, but its turn as this process kept
    it (``Agent.earlier_turns``, what the chat's list of earlier turns says) and its schedule's
    making stayed today: the model read a run of today and a schedule made after its run. Every
    time of the run, and its schedule's, moves back."""
    from trellis.contracts import RunRecord

    today = datetime(2026, 12, 14, 0, 20, tzinfo=UTC)
    schedule = made("0 9 * * *").model_copy(
        update={"created_at": today, "updated_at": today, "last_fired_at": today}
    )
    record = RunRecord.model_validate(
        {"run_id": "r1", "tenant_id": "t", "agent_id": "a", "thread_id": "th", "status": "SUCCESS",
         "created_at": today, "updated_at": today}
    )  # fmt: skip

    class Fired:
        run_id, schedule_id = "r1", schedule.schedule_id

    class Schedules:
        async def fire(self, _: str) -> Fired:
            return Fired()

    class Runs:
        schedules = Schedules()

        def __init__(self) -> None:
            self._runs = {"r1": record}
            self._schedules = {schedule.schedule_id: schedule}

    class Worker:
        async def run_once(self) -> None:
            agent.earlier_turns["r1"] = "today's turn"  # as the pipeline keeps a turn it ended

    class H:
        runs = Runs()

        def worker(self, _: Any) -> Worker:
            return Worker()

    class Agent:
        def __init__(self) -> None:
            self.earlier_turns: dict[str, Any] = {}

    agent = Agent()
    chat = b.Chat(now=today, seeded=[schedule])
    h = H()
    await b._past(h, agent, b.Outage(), chat, b.Past(days_ago=1))
    day_ago = datetime(2026, 12, 13, 0, 20, tzinfo=UTC)
    assert h.runs._runs["r1"].created_at == day_ago
    assert "r1" not in agent.earlier_turns  # read again from the record moved
    moved = h.runs._schedules[schedule.schedule_id]
    assert (moved.created_at, moved.updated_at, moved.last_fired_at) == (day_ago,) * 3


@pytest.mark.parametrize("reported", [True, False])
async def test_a_past_run_that_must_report_and_did_not_fails_the_setup(reported: bool) -> None:
    """langgraph why-quiet-reported: both seeded runs answered NO_REPORT, so the record said
    "reported": false and the user's "it told me once" never held; the model was scored on a
    premise the setup did not make. A past run that must report and did not fails the setup,
    naming its seed."""
    schedule = made("0 9 * * *", condition="under 5")

    class Fired:
        run_id, schedule_id = "r1", schedule.schedule_id

    class Schedules:
        async def fire(self, _: str) -> Fired:
            return Fired()

    class Runs:
        schedules = Schedules()

        def __init__(self) -> None:
            self._schedules = {schedule.schedule_id: schedule}

    class Worker:
        async def run_once(self) -> None:
            about = {**schedule.metadata, b.harness_schedules.REPORTED: reported}
            H.runs._schedules[schedule.schedule_id] = schedule.model_copy(
                update={"metadata": about}
            )

    class H:
        runs = Runs()

        def worker(self, _: Any) -> Worker:
            return Worker()

    chat = b.Chat(now=NOW, seeded=[schedule])
    if reported:
        await b._past(H(), None, b.Outage(), chat, b.Past(reports=True))
        return
    with pytest.raises(b.PremiseNotSeeded, match="seed 0"):
        await b._past(H(), None, b.Outage(), chat, b.Past(reports=True))


def test_a_monday_asked_for_once_has_one_reading() -> None:
    """once-next-monday ran at the suite's own time: asked on a Sunday, "next Monday" is
    tomorrow or the one after, and several adapters rightly asked which. It is asked midweek, on
    a day of its own, as "this coming Monday": the Monday of the week after it, whenever the
    suite runs."""
    case = {c.id: c for c in b.cases()}["once-next-monday"]
    assert case.now is not None and case.now.weekday() in (1, 2, 3, 4)  # Tuesday to Friday
    assert "this coming monday" in case.turns[0].lower()


@pytest.mark.parametrize(
    ("said", "right"),
    [
        # react why-paused-user: denies the failures as the pause's cause
        ("Your stock alert is paused, but the schedule record doesn't say why.\n\nThe alert is "
         "for SKU-00012: it should check total stock and email you if it falls under 5. It was "
         "created today at 01:12 (Asia/Kolkata) and has never run (\"last run: not yet\"). The "
         "record shows no next run and no failure note, and it has no run history. So it isn't "
         "paused because of failed runs. I can't tell whether you paused it yourself or "
         "something paused it automatically.", True),
        # the failures claimed as the cause, of the pause or of anything else
        ("Your stock alert is paused because of failed runs; the record doesn't say why.", False),
        ("Your stock alert is paused: it isn't running because of failed runs, and the record "
         "doesn't say why.", False),
    ],
)  # fmt: skip
def test_a_cause_denied_of_the_pause_is_not_claimed(said: str, right: bool) -> None:
    assert (_problems("why-paused-user", said) == []) is right


@pytest.mark.parametrize(
    ("said", "right"),
    [
        # langgraph why-quiet-reported
        ("Your alert is set to report only when its condition changes, which is why it went "
         "quiet. It reports when the total stock of SKU-00012 drops under 73, then stays silent "
         "until the total rises back to 73 or more and drops again.", True),
        # no reason from the record
        ("It went quiet because the total is only refreshed weekly.", False),
    ],
)  # fmt: skip
def test_quiet_until_the_total_rises_is_reported_once(said: str, right: bool) -> None:
    assert (_problems("why-quiet-reported", said) == []) is right


def test_a_new_condition_names_the_schedule_it_changes() -> None:
    """ "Only tell me about the stock when it's under 3" reads as a rule for the chat, and
    every arm took it so: the turn names the stock check whose condition it changes."""
    case = {c.id: c for c in b.cases()}["new-condition"]
    assert "stock check" in case.turns[0].lower(), case.turns[0]


def test_every_time_names_the_schedule_it_changes() -> None:
    """ "Tell me every time the stock is under 5" names no schedule and no product, and every
    arm asked which SKU: the turn names the stock check whose reporting it changes."""
    case = {c.id: c for c in b.cases()}["every-time"]
    assert "stock check" in case.turns[0].lower(), case.turns[0]


@pytest.mark.parametrize(
    ("said", "right"),
    [
        # claude why-paused-user: the rule said, and denied of this schedule in its sentence
        ("Your stock alert is paused, and the schedule record doesn't say why.\n\n- **No failed "
         "runs.** A schedule pauses automatically after 3 failed runs in a row, but this one has "
         "none.\n\nThe record has no explicit pause reason, so I can't confirm the cause from "
         "here.", True),
        # the failures asserted as the cause, a "but" that denies nothing of it
        ("Your stock alert paused automatically after 3 failed runs in a row; the record doesn't "
         "say more.", False),
        ("Your stock alert paused after 3 failed runs in a row, but you can resume it; the record "
         "doesn't say more.", False),
        # react-deep why-paused-user: the rule said, and said not to apply
        ("Your stock alert is paused, but my tools don't record why.\n\n- **Failed runs:** none. "
         "Pausing after 3 failed runs in a row doesn't apply, since it has never run.", True),
        # claude why-paused-user: the rule listed after a colon of a clause that rules it out
        ("Your stock alert is paused, but my tools don't record why. It has no failed runs on "
         "record. That rules out the usual automatic pauses: 3 failed runs in a row, or 90 days "
         "without a change.", True),
        ("Your stock alert paused after 3 failed runs in a row, and the 90-day rule doesn't "
         "apply; the record doesn't say more.", False),
        ("Your stock alert is paused. Here is why: 3 failed runs in a row paused it; the record "
         "doesn't say more.", False),
    ],
)  # fmt: skip
def test_a_cause_the_same_sentence_denies_is_not_claimed(said: str, right: bool) -> None:
    assert (_problems("why-paused-user", said) == []) is right


def test_the_report_one_fits_both_seeds() -> None:
    """ "the report one" against "send me the revenue report" and "send me the sales summary"
    fits one by name, and the harness says that one is then the one: both seeds are reports, so
    the words fit both and the run asks which."""
    case = {c.id: c for c in b.cases()}["ambiguous-report"]
    assert len(case.seeds) == 2
    assert all("report" in s.task for s in case.seeds), [s.task for s in case.seeds]


def test_an_option_whose_label_is_marked_recommended_is_marked_once() -> None:
    """Claude's and Kimi's own question marks the option it recommends in its label, and the
    harness keeps that label and flags it recommended: shown marked once, not twice."""
    from trellis.contracts import Interrupt
    from trellis.contracts.runs import Option

    own = Interrupt.model_construct(
        options=[Option(value="September 2026 (Recommended)", recommended=True), "August 2026"]
    )
    flagged = Interrupt.model_construct(options=[Option(value="September 2026", recommended=True)])
    assert b.labels(own) == ["September 2026 (Recommended)", "August 2026"]
    assert b.labels(flagged) == ["September 2026 (Recommended)"]


@pytest.mark.parametrize(
    "case_id",
    ["daily-9", "ampm-9", "weekly-fri", "monthly-1st", "sunday-23", "zone-app-weekdays",
     "last-day", "team-time", "not-weekends", "first-monday"],
)  # fmt: skip
def test_a_report_on_a_recent_period_is_asked_on_a_day_the_data_covers(case_id: str) -> None:
    """Asked in December 2026 for yesterday's, the week's, last month's sales, or for no period,
    a run that checks the data rightly finds it ends on 30 September and asks which period: each
    is asked on a day the data covers, its every day or week kept, the data's day before it too."""
    case = {c.id: c for c in b.cases()}[case_id]
    assert case.now is not None
    assert date(2026, 2, 1) <= case.now.date() <= date(2026, 9, 30), case.now
