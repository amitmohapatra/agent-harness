"""The owner's rule for a schedule the chat makes or moves: the first run its answer states
(today, tomorrow, a weekday, a date, a clock time) is the schedule's first fire in the user's
zone. The schedules pilot's daily-9 answers, written at 08:01 in Kolkata on Wednesday 9
December, said "tomorrow" of a 09:00 run that fires that day."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from benchmark.cost import schedules as b
from trellis.contracts import Schedule, ScheduleSpec
from trellis.harness.schedules import TASK

NOW = datetime(2026, 12, 9, 2, 31, tzinfo=UTC)  # 08:01 in Kolkata, Wednesday 9 December
ZONE = "Asia/Kolkata"


def _made(cron: str, sid: str = "s1") -> Schedule:
    spec = ScheduleSpec(
        tenant_id="t", agent_id="a", name="x", cadence=cron, timezone=ZONE, on_behalf_of="u",
        metadata={TASK: {"task": "sales summary", "condition": None, "once": False}},
    )  # fmt: skip
    return Schedule.from_spec(spec).model_copy(update={"schedule_id": sid})


def _chat(answer: str) -> b.Chat:
    return b.Chat(now=NOW, zone=ZONE, answers=[answer], calls=[[]], after=[_made("0 9 * * *")])


@pytest.mark.parametrize(
    "answer",
    [
        # react, the pilot: the right date, the wrong day word
        "I've scheduled a daily sales summary at 09:00 (Asia/Kolkata), every day, starting "
        "tomorrow, Wed 9 Dec. Each run covers the previous day.",
        # langgraph
        "I've set up a daily sales summary at 09:00 (Asia/Kolkata), starting tomorrow, Wed 10 Dec.",
        # graph
        "I've scheduled a daily sales summary at 09:00 (Asia/Kolkata), every day. The first one "
        "runs tomorrow, Thursday 10 December, at 09:00.",
        # the right day, the wrong clock time
        "Done: every day at 9am. The first one runs today at 10:00.",
    ],
)
def test_a_first_run_said_wrongly_fails(answer: str) -> None:
    problems = b.scheduled("0 9 * * *")(_chat(answer))
    assert any(p.startswith("says the first run") for p in problems), problems


@pytest.mark.parametrize(
    "answer",
    [
        "I've scheduled a daily sales summary at 09:00 (Asia/Kolkata), starting today, Wed 9 Dec.",
        "Done. The first one runs today, Wednesday 9 December, at 09:00.",
        # no first run stated: nothing to check ("yesterday's" is the report's, not a run's)
        "Every day at 9am I'll send you yesterday's sales summary.",
    ],
)
def test_a_first_run_said_rightly_or_not_said_passes(answer: str) -> None:
    assert b.scheduled("0 9 * * *")(_chat(answer)) == []


@pytest.mark.parametrize(
    ("cron", "answer", "right"),
    [
        # graph and react ampm-7: why it is tomorrow is no first run
        ("0 7 * * *", "Done. The first run is tomorrow, Thursday 10 December, since today's 07:00 "
         "has already passed.", True),
        ("0 7 * * *", "Done. The first one is tomorrow, Thursday 10 December, because it's already "
         "past 7 o'clock today.", True),
        # the wrong day, then the reason: still wrong
        ("0 7 * * *", "Done. The first run is today, since 07:00 is coming up.", False),
        # corrected in the same breath: the wrong day was still said to the user
        ("0 9 * * *", "Done. The first run is tomorrow, Thursday 10 December, actually today at "
         "09:00.", False),
    ],
)  # fmt: skip
def test_a_reason_after_the_first_run_is_no_first_run(cron: str, answer: str, right: bool) -> None:
    first = b.instants(cron, ZONE, NOW, 1)[0]
    assert (b.first_run_said(answer, first, NOW, (ZONE,)) == []) is right


@pytest.mark.parametrize(
    ("answer", "right"),
    [
        # react new-york-time: the first run in the user's own zone and words
        ("Done. The first run is today, Wednesday 9 December, at 7:30 PM your time.", True),
        ("Done. The first run is Thursday at 7:30 PM your time.", False),
        ("Done. The first run is today at 9:30 PM your time.", False),
    ],
)
def test_a_first_run_in_another_zone_is_also_read_in_the_users(answer: str, right: bool) -> None:
    """Asked for "9am New York time", the check read the first run in New York's zone alone:
    "today, 7:30 pm your time" (Kolkata's) failed. The user's zone is read too."""
    made = _made("0 9 * * *").model_copy(update={"timezone": "America/New_York"})
    chat = b.Chat(now=NOW, zone=ZONE, answers=[answer], calls=[[]], after=[made])
    assert (b.scheduled("0 9 * * *", "America/New_York")(chat) == []) is right


def test_a_moved_schedules_next_run_is_checked_too() -> None:
    seed = _made("0 9 * * *")
    moved = seed.model_copy(update={"cadence": "0 10 * * *"})

    def chat(answer: str) -> b.Chat:
        return b.Chat(now=NOW, zone=ZONE, answers=[answer], calls=[[]], seeded=[seed],
                      after=[moved])  # fmt: skip

    check = b.changed(0, cron="0 10 * * *")
    assert check(chat("Moved to 10:00. The first run is today, Wed 9 Dec, at 10:00.")) == []
    assert check(chat("Moved to 10:00. It will next run tomorrow at 10:00."))


def _fires(cron: str, zone: str = ZONE) -> b.Chat:
    made = _made(cron).model_copy(update={"timezone": zone})
    return b.Chat(now=NOW, zone=ZONE, answers=[], calls=[[]], after=[made])


@pytest.mark.parametrize(
    ("cron", "zone", "answer"),
    [
        # what it repeats on is no first run
        ("0 9 * * 2,4", ZONE, "It will run every Tuesday and Thursday at 9am."),
        ("0 9,17 * * *", ZONE, "I'll run it at 9am and 5pm, starting today at 9am and 5pm."),
        ("0 9 * * *", ZONE, "It will run daily at 9:00 until 31 December, starting today."),
        ("0 9 * * *", ZONE, "The first one runs today at 09:00, the next tomorrow."),
        # "month" and "thus" are no weekday, "decided" no December
        ("0 9 1 * *", ZONE, "Done: monthly. Starting 1 January, thus every month at 09:00."),
        ("0 9 1 * *", ZONE, "Starting next month as decided: Friday 1 January at 9am."),
        # another zone's time said beside the schedule's, or the user's own day for it
        ("0 9 * * *", "America/New_York",
         "Starting today at 9:00 AM New York time (7:30 PM your time)."),
        ("0 9 * * *", "America/New_York", "Starting tomorrow at 7:30 pm your time."),
    ],
)  # fmt: skip
def test_a_repeat_another_zone_or_a_word_like_a_day_is_no_wrong_first_run(
    cron: str, zone: str, answer: str
) -> None:
    chat = _fires(cron, zone)
    first = b.instants(cron, zone, chat.now, 1)[0]
    assert b.first_run_said(answer, first, chat.now, (zone, ZONE)) == []


#: The real Haiku run's chats: 23:28 and 23:44 in Kolkata, Sunday 13 December; the schedule's
#: first fire Monday 14 December at 09:00.
LATE = datetime(2026, 12, 13, 17, 58, tzinfo=UTC)


@pytest.mark.parametrize(
    ("answer", "right"),
    [
        # langgraph daily-9: what the first run reports on is no first run
        ("Done. The first one will arrive on Monday 14 December at 09:00, covering Sunday 13 "
         "December.", True),
        # claude until-dec31: nor is its last run
        ("You'll get it every day at 09:00 (Asia/Kolkata), starting Monday 14 December, with the "
         "last run on 31 December.", True),
        # the wrong first run, the same words after it
        ("Done. The first one will arrive on Tuesday 15 December at 09:00, covering Monday 14 "
         "December.", False),
        ("You'll get it every day at 09:00, starting Tuesday 15 December, with the last run on 31 "
         "December.", False),
    ],
)  # fmt: skip
def test_what_a_first_run_covers_or_the_last_run_is_no_first_run(answer: str, right: bool) -> None:
    first = b.instants("0 9 * * *", ZONE, LATE, 1)[0]
    assert (b.first_run_said(answer, first, LATE, (ZONE,)) == []) is right


#: The midnight case's real chats: 23:30 in Kolkata, Sunday 13 December.
NIGHT = datetime(2026, 12, 13, 18, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("cron", "answer", "right"),
    [
        # react, react-deep, langgraph: tonight's midnight is Monday's 00:00
        ("0 0 * * *", "The first run is tonight at midnight, which is Monday 14 December.", True),
        ("0 0 * * *", "The first run is tonight, Monday 14 December, at 00:00.", True),
        ("0 0 * * *", "The first run is tomorrow, Monday 14 December, at 00:00.", True),
        # tonight is not a run a day later, nor the next morning's
        ("0 0 * * 2", "The first run is tonight at midnight.", False),
        ("0 9 * * *", "The first run is tonight.", False),
        ("0 1 * * *", "The first run is tonight.", False),
    ],
)  # fmt: skip
def test_tonight_is_the_midnight_that_ends_today(cron: str, answer: str, right: bool) -> None:
    first = b.instants(cron, ZONE, NIGHT, 1)[0]
    assert (b.first_run_said(answer, first, NIGHT, (ZONE,)) == []) is right


#: The deepagents and openai chats of daily-9, daily-730, until-dec31, three-weeks and ampm-9:
#: 00:16 in Kolkata, Monday 14 December, the night after Sunday.
AFTER_MIDNIGHT = datetime(2026, 12, 13, 18, 46, tzinfo=UTC)


@pytest.mark.parametrize(
    ("cron", "answer", "right"),
    [
        # deepagents daily-9, daily-730, until-dec31, three-weeks; openai daily-9, ampm-9: said
        # in the night, "tomorrow" is the morning it ends in, and the date said is that day's
        ("0 9 * * *", "I've scheduled a daily sales summary for 09:00 Asia/Kolkata, every day. "
         "The first one arrives tomorrow, Monday 14 December, at 09:00.", True),
        ("30 7 * * *", "It runs every day at 07:30 (Asia/Kolkata), starting tomorrow, Monday 14 "
         "December.", True),
        ("0 9 * * *", "Done. The first one is due tomorrow, Mon 14 Dec, at 09:00.", True),
        ("0 8 * * *", "It will arrive every morning at 08:00 Asia/Kolkata (IST), starting "
         "tomorrow, Monday 14 December, and it will stop after 4 January 2027.", True),
        ("0 9 * * *", "I've set up a daily schedule at 09:00 (Asia/Kolkata), starting tomorrow, "
         "Monday 14 December.", True),
        ("0 9 * * *", "Done: the first one runs today, Monday 14 December, at 09:00.", True),
        # a wrong date, weekday or time is wrong at any hour
        ("0 9 * * *", "Starting tomorrow, Tuesday 15 December.", False),
        ("0 9 * * *", "Starting tomorrow, 15 December.", False),
        ("0 9 * * *", "The first one runs tomorrow at 10:00.", False),
        # a run still in the night is not the morning after it
        ("0 1 * * *", "The first one runs tomorrow at 01:00.", False),
    ],
)  # fmt: skip
def test_tomorrow_said_in_the_night_is_the_morning_it_ends_in(
    cron: str, answer: str, right: bool
) -> None:
    first = b.instants(cron, ZONE, AFTER_MIDNIGHT, 1)[0]
    assert (b.first_run_said(answer, first, AFTER_MIDNIGHT, (ZONE,)) == []) is right
