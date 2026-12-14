"""What binds a schedule within one turn, as the Haiku rounds showed models need: the user's
schedules are read before one more is made (a model that did not read made the same one twice),
"Keep them" binds the rest of the turn (a model cancelled each one by id after the user chose to
keep them all), and a vague ask offers only choices that can be made (one asked "Which should I
set up?" of a user at their limit, and every pick was refused)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from tests.integration.test_schedules import (
    READ,
    WATCH,
    Chat,
    asked,
    local,
    picked,
    planned,
    said,
    seeded,
)
from trellis import Harness, Settings
from trellis.contracts import RunStatus
from trellis.harness import schedules
from trellis.harness.runtime import Runtime
from trellis.harness.schedules import KEPT, KEPT_SAID, NEITHER, UNREAD, ScheduleLimits
from trellis.harness.tools.convert import text_of

OTHER = {"task": "send the revenue summary", "when": "0 18 * * 5"}


async def test_a_schedule_is_made_only_once_the_users_schedules_are_read() -> None:
    """The model judges whether one the user has does the same thing (``alike``, handoff 2.5):
    so it reads them first. Not read, nothing is made and it is told to read; read, it is."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        await said(agent, chat, "ada", ("schedule_task", WATCH))  # they have none: made
        answer = await said(agent, chat, "ada", ("schedule_task", OTHER))
        assert answer == UNREAD.format(count=1, s="")
        assert len(local(h)._schedules) == 1
        # told so, it reads and calls again in the same turn
        await said(agent, chat, "ada", ("schedule_task", OTHER), READ, ("schedule_task", OTHER))
        assert chat.said[0] == UNREAD.format(count=1, s="")
        assert chat.said[2].startswith("Scheduled"), chat.said[2]
        assert len(local(h)._schedules) == 2
        third = {"task": "list suppliers", "when": "0 7 * * 1"}
        assert await said(agent, chat, "ada", ("schedule_task", third)) == UNREAD.format(
            count=2, s="s"
        )
        # another user's schedules are not this one's to read
        assert (await said(agent, chat, "bob", ("schedule_task", OTHER))).startswith("Scheduled")


async def test_two_schedules_asked_for_in_one_message_are_both_made() -> None:
    """What this turn made it has not to read before it makes the next one."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        await said(agent, chat, "ada", ("schedule_task", WATCH), ("schedule_task", OTHER))
        assert all(s.startswith("Scheduled") for s in chat.said), chat.said
        assert len(local(h)._schedules) == 2
        more = [("schedule_task", {"task": f"t{n}", "when": f"0 {n} * * *"}) for n in (6, 7)]
        await said(agent, chat, "ada", READ, *more)
        assert all(s.startswith("Scheduled") for s in chat.said[1:]), chat.said
        assert len(local(h)._schedules) == 4


async def test_an_alike_naming_none_of_theirs_is_not_a_read() -> None:
    """``alike`` naming one of theirs is a judgment made of what was read; an id made up is
    not, and the schedules are to be read first."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        await said(agent, chat, "ada", ("schedule_task", WATCH))
        made_up = {**OTHER, "alike": "sch_made_up"}
        assert await said(agent, chat, "ada", ("schedule_task", made_up)) == UNREAD.format(
            count=1, s=""
        )
        assert len(local(h)._schedules) == 1


async def test_a_turn_that_read_and_was_asked_resumes_as_it_was() -> None:
    """Read is what the run's journal keeps of its calls: a turn that read, was asked which to
    set up, and resumed with the user's pick makes it — not told to read again."""
    choices = [{"task": "revenue yesterday", "when": "0 9 * * *"}, OTHER]
    async with Harness(config=Settings()) as h:
        await seeded(h, "desk", WATCH)
        unread = await planned(h, ("schedule_task", {"task": "watch sales", "choices": choices}))
        result = await unread.run("schedule it", user="ada")
        assert result.status is RunStatus.SUCCESS  # nothing asked of the user before it read
        assert UNREAD.format(count=1, s="") in str(result.answer)
        agent = await planned(
            h, READ, ("schedule_task", {"task": "watch sales", "choices": choices}), name="read"
        )
        await seeded(h, "read", WATCH)
        interrupt = await asked(agent)
        assert interrupt.question == "Which should I set up?"
        assert "Scheduled" in await picked(agent, interrupt, "1")
        made = [s.cadence for s in local(h)._schedules.values() if s.agent_id == "read"]
        assert sorted(made) == sorted([WATCH["when"], OTHER["when"]])


async def test_keep_them_binds_the_rest_of_the_turn_and_not_the_next() -> None:
    """The user chose to keep them all: this turn cancels none of them one by one (it is told
    why); the user's next message may."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        a, b = await seeded(h, "desk", WATCH, OTHER)
        chat.calls.extend([("cancel_schedule", {"id": "all"}), ("cancel_schedule", {"id": a})])
        paused = await agent.run("cancel them all", user="ada", thread="t1")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        assert paused.interrupt.question == "Cancel all 2 of your schedules?"
        done = await agent.resume(
            paused.interrupt.interrupt_id, "answer", answer=NEITHER, reviewer="ada"
        )
        assert done.status is RunStatus.SUCCESS, done.error
        assert chat.said == ["Nothing cancelled: the user chose to keep them all.",
                             KEPT_SAID.format(id=a)]  # fmt: skip
        assert set(local(h)._schedules) == {a, b}
        assert {s.metadata[KEPT] for s in local(h)._schedules.values()} == {paused.run_id}
        chat.calls.append(("cancel_schedule", {"id": a}))
        later = await agent.run("cancel the stock one", user="ada", thread="t1")
        assert later.interrupt is not None, later.answer  # the next turn's: asked, not refused
        assert later.interrupt.question.startswith("Cancel this schedule? "), later.interrupt
        done = await agent.resume(
            later.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
        )
        assert chat.said[-1].startswith(f"Cancelled {a}"), chat.said
        assert set(local(h)._schedules) == {b}


async def test_keep_them_twice_in_a_turn_keeps_each_one_once(monkeypatch: Any) -> None:
    """Asked again in the same turn and kept again: each schedule is marked kept once, not
    written again."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        a, b = await seeded(h, "desk", WATCH, OTHER)
        store, written = local(h).schedules, []
        update = store.update

        async def counted(schedule_id: str, changes: Any, **kwargs: Any) -> Any:
            written.append(schedule_id)
            return await update(schedule_id, changes, **kwargs)

        monkeypatch.setattr(store, "update", counted)
        chat.calls.extend([("cancel_schedule", {"id": "all"})] * 2)
        run = await agent.run("cancel them all", user="ada", thread="t1")
        for _ in range(2):
            assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.error
            assert run.interrupt.question == "Cancel all 2 of your schedules?"
            run = await agent.resume(
                run.interrupt.interrupt_id, "answer", answer=NEITHER, reviewer="ada"
            )
        assert run.status is RunStatus.SUCCESS, run.error
        assert chat.said == ["Nothing cancelled: the user chose to keep them all."] * 2
        assert sorted(written) == sorted([a, b])
        assert set(local(h)._schedules) == {a, b}


async def test_a_vague_ask_at_the_users_limit_is_refused_not_asked() -> None:
    async def plans(user: str, tenant: str) -> ScheduleLimits | None:
        return ScheduleLimits(max_per_user=1)

    choices = [{"task": "revenue yesterday", "when": "0 9 * * *"}, OTHER]
    async with Harness(config=Settings(), schedule_limits=plans) as h:
        await seeded(h, "desk", WATCH)
        agent = await planned(h, READ, ("schedule_task", {"task": "sales", "choices": choices}))
        result = await agent.run("schedule something for sales", user="ada")
        assert result.status is RunStatus.SUCCESS, result.interrupt
        assert "You have 1 of 1 schedules" in str(result.answer)
        assert len(local(h)._schedules) == 1


@pytest.mark.parametrize(
    ("choices", "offered"),
    [
        # one too often: only the other is offered
        ([{"task": "a", "when": "*/5 * * * *"}, {"task": "b", "when": "0 9 * * *"}], ["0"]),
        ([{"task": "a", "when": "0 9 * * *"}, {"task": "b", "when": "0 10 * * *"}], ["0", "1"]),
    ],
)
async def test_a_vague_ask_offers_only_choices_that_can_be_made(
    choices: list[dict[str, str]], offered: list[str]
) -> None:
    async with Harness(config=Settings(schedule_min_interval=3600)) as h:
        agent = await planned(h, ("schedule_task", {"task": "sales", "choices": choices}))
        interrupt = await asked(agent)
        assert [o.value for o in interrupt.options] == [*offered, NEITHER]
        labels = " ".join(str(o.label) for o in interrupt.options)
        assert "every day at 09:00" in labels
        assert ("*/5" not in labels) and ("every 5" not in labels)


async def test_a_vague_ask_none_of_whose_choices_can_be_made_says_why() -> None:
    choices = [{"task": "a", "when": "*/5 * * * *"}, {"task": "b", "when": "*/10 * * * *"}]
    async with Harness(config=Settings(schedule_min_interval=3600)) as h:
        agent = await planned(h, ("schedule_task", {"task": "sales", "choices": choices}))
        result = await agent.run("watch sales", user="ada")
        assert result.status is RunStatus.SUCCESS, result.interrupt
        assert "more often than every 1 hour" in str(result.answer)
        assert not local(h)._schedules


def test_the_rule_is_named_where_the_model_reads_it() -> None:
    """``list_schedules`` is named in what the model is told, so it knows what reads them."""
    assert "list_schedules" in UNREAD and "alike" in UNREAD
    assert schedules.MADE_IN != schedules.KEPT


async def test_a_listing_that_has_not_returned_is_not_a_read() -> None:
    """Read is a ``list_schedules`` call of the turn that returned its listing, not one
    started: made in the same step as ``schedule_task`` (a framework runs a step's calls at
    once), the model has seen no listing when the schedule is asked for, so nothing is made,
    however fast the store."""
    release, started = asyncio.Event(), asyncio.Event()

    async def chat(input: str, agent: Runtime) -> str:
        listing = asyncio.create_task(agent.tools.call("list_schedules"))
        await started.wait()  # the listing is under way, not returned
        made = text_of(await agent.tools.call("schedule_task", **OTHER))
        release.set()
        await listing
        return made

    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        await seeded(h, "desk", WATCH)
        store = local(h).schedules
        listed, calls = store.list, 0

        async def slow(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:  # the listing's own: held until the schedule was asked for
                started.set()
                await release.wait()
            return await listed(*args, **kwargs)

        store.list = slow  # type: ignore[method-assign]
        result = await agent.run("list them and add one", user="ada", thread="t1")
        assert result.status is RunStatus.SUCCESS, result.error
        assert str(result.answer) == UNREAD.format(count=1, s="")
        assert len(local(h)._schedules) == 1


async def test_told_to_read_the_listing_is_offered_whatever_the_window() -> None:
    """Never a dead end: a narrowing to fit the window may have held ``list_schedules`` back,
    so told to read, the model is offered it from its next call (``Runtime.fitting``, as
    ``tool_search`` offers what it finds); a run with no ``list_schedules`` is not told to read
    with it."""
    fitted: list[tuple[str, ...]] = []

    async def chat(input: str, agent: Runtime) -> str:
        if input == "no listing here":
            del agent.toolbox["list_schedules"]
        made = text_of(await agent.tools.call("schedule_task", **OTHER))
        fitted.append(agent.fitting)
        return made

    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        await seeded(h, "desk", WATCH)
        told = await agent.run("add one", user="ada", thread="t1")
        assert str(told.answer) == UNREAD.format(count=1, s="")
        assert fitted == [("list_schedules",)]
        made = await agent.run("no listing here", user="ada", thread="t1")
        assert str(made.answer).startswith("Scheduled"), made.answer
        assert len(local(h)._schedules) == 2


async def test_told_twice_in_a_turn_the_listing_is_offered_once() -> None:
    fitted: list[tuple[str, ...]] = []

    async def chat(input: str, agent: Runtime) -> str:
        told = [text_of(await agent.tools.call("schedule_task", **OTHER)) for _ in range(2)]
        fitted.append(agent.fitting)
        return "\n".join(told)

    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        await seeded(h, "desk", WATCH)
        done = await agent.run("add one", user="ada", thread="t1")
        assert str(done.answer) == "\n".join([UNREAD.format(count=1, s="")] * 2)
        assert fitted == [("list_schedules",)]


THIRD = {"task": "list suppliers", "when": "0 7 * * 1"}


@pytest.mark.parametrize("answer", ["update", NEITHER])
async def test_one_cancel_of_several_asks_first_and_a_yes_covers_it_alone(answer: str) -> None:
    """A user with more than one schedule is asked before any one goes, naming it — a
    cancelled schedule cannot be brought back, and after "cancel all my schedules" a model
    cancelling one by one would have deleted the first unasked. A yes cancels the one named
    and tells the model it covered that one alone (``SEVERAL``); a no cancels none and keeps
    every schedule left for the turn (``KEPT``)."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        a, b, c = await seeded(h, "desk", WATCH, OTHER, THIRD)
        chat.calls.append(("cancel_schedule", {"id": b}))
        run = await agent.run("cancel the revenue summary", user="ada", thread="t1")
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        question = run.interrupt.question
        assert question.startswith(f"Cancel this schedule? {OTHER['task']}"), question
        assert "Already cancelled" not in question, question
        options = [o for o in run.interrupt.options or [] if not isinstance(o, str)]
        assert [o.value for o in options] == ["update", NEITHER]
        assert set(local(h)._schedules) == {a, b, c}  # nothing before the answer
        done = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer=answer, reviewer="ada"
        )
        assert done.status is RunStatus.SUCCESS, done.error
        if answer == NEITHER:
            assert set(local(h)._schedules) == {a, b, c}
            assert local(h)._schedules[b].metadata[KEPT] == run.run_id
        else:
            assert set(local(h)._schedules) == {a, c}
            assert chat.said[0] == f"Cancelled {b}: {OTHER['task']}. {schedules.SEVERAL}"


async def test_cancelling_one_by_one_asks_about_each_and_deletes_none_before_its_yes() -> None:
    """A turn cancelling the user's three schedules one id at a time asks about each, naming it
    and how many went already, and deletes none before its own yes — the last too, once the
    others went (the user had more than one): told nothing of cancelling more after it."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        ids = await seeded(h, "desk", WATCH, OTHER, THIRD)
        order = list(reversed(ids))
        chat.calls.extend(("cancel_schedule", {"id": i}) for i in order)
        run = await agent.run("cancel them all", user="ada", thread="t1")
        asked = []
        while run.status is RunStatus.PAUSED and run.interrupt is not None:
            question = run.interrupt.question
            asked.append(question)
            left = set(ids) - set(order[: len(asked) - 1])
            assert set(local(h)._schedules) == left, question  # none before its own yes
            run = await agent.resume(
                run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
            )
        assert run.status is RunStatus.SUCCESS, run.error
        assert [q.split("? ")[0] for q in asked] == ["Cancel this schedule"] * 3
        assert asked[1].endswith(". Already cancelled in this turn: 1.")
        assert asked[2].endswith(". Already cancelled in this turn: 2.")
        assert not local(h)._schedules
        assert schedules.SEVERAL in chat.said[1] and schedules.SEVERAL not in chat.said[2]


async def test_the_users_only_schedule_is_cancelled_at_once() -> None:
    """A cancel asks nothing where the schedule is the user's only one: it is what they asked
    for, and there is no rest to keep."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        [a] = await seeded(h, "desk", WATCH)
        chat.calls.append(("cancel_schedule", {"id": a}))
        done = await agent.run("cancel it", user="ada", thread="t1")
        assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
        assert chat.said[0] == f"Cancelled {a}: {WATCH['task']}."
        assert not local(h)._schedules


async def test_cancel_all_after_one_says_so_and_words_cancel_nothing() -> None:
    """Cancel all, after one cancelled in the turn, is the same question saying so; answered in
    the user's own words, nothing is cancelled and the model reads the reply."""
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        a, b, c = await seeded(h, "desk", WATCH, OTHER, THIRD)
        chat.calls.extend([("cancel_schedule", {"id": c}), ("cancel_schedule", {"id": "all"})])
        run = await agent.run("cancel them all", user="ada", thread="t1")
        assert run.interrupt is not None
        run = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
        )
        assert run.interrupt is not None
        assert run.interrupt.question == (
            "Cancel all 2 of your schedules? Already cancelled in this turn: 1."
        )
        run = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="only the stock one", reviewer="ada"
        )
        assert run.status is RunStatus.SUCCESS, run.error
        assert "the user's reply to this question" in chat.said[1]
        assert set(local(h)._schedules) == {a, b}


async def test_two_cancels_made_at_once_ask_about_each() -> None:
    """Cancels a framework makes at once in one step: each is asked about, one at a time, and
    neither made beside the other before it is on the run's record."""

    async def chat(input: str, agent: Runtime) -> str:
        said = await asyncio.gather(
            *(agent.tools.call("cancel_schedule", id=i) for i in ids), return_exceptions=True
        )
        return "; ".join(text_of(s) for s in said if not isinstance(s, BaseException))

    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        ids = await seeded(h, "desk", WATCH, OTHER)
        run = await agent.run("cancel both", user="ada", thread="t1")
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        assert run.interrupt.question.startswith("Cancel this schedule? ")
        assert len(local(h)._schedules) == 2
        run = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
        )
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        assert run.interrupt.question.endswith(". Already cancelled in this turn: 1.")
        assert len(local(h)._schedules) == 1


async def test_two_questions_in_one_step_are_asked_one_after_the_other() -> None:
    """Three cancels made at once: each asks, one at a time (the run pauses on one question;
    resumed, the next is asked), each naming its own."""

    async def chat(input: str, agent: Runtime) -> str:
        said = await asyncio.gather(
            *(agent.tools.call("cancel_schedule", id=i) for i in ids), return_exceptions=True
        )
        return "; ".join(text_of(s) for s in said if not isinstance(s, BaseException))

    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        ids = await seeded(h, "desk", WATCH, OTHER, THIRD)
        run = await agent.run("cancel all three", user="ada", thread="t1")
        named = []
        while run.status is RunStatus.PAUSED and run.interrupt is not None:
            named.append(run.interrupt.question.split("? ")[1].split(",")[0])
            run = await agent.resume(
                run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
            )
        assert run.status is RunStatus.SUCCESS, run.error
        assert named == [WATCH["task"], OTHER["task"], THIRD["task"]]
        assert not local(h)._schedules


async def test_a_sub_agents_cancel_after_its_parents_asks() -> None:
    """The question is decided by what the user's turn does, across its whole run tree: the
    parent run's cancel of one schedule asks, and its sub-agent's cancel of the last one left,
    in the same turn, asks too, counting the parent's — a run counting only its own would
    have taken the last for the user's only one and cancelled it unasked. Answered, the record
    the turn's run keeps holds both."""
    from tests.support.planned import PlannedChat
    from trellis import ReAct

    async def margins(input: str, agent: Runtime) -> str:
        return text_of(await agent.tools.call("cancel_schedule", id=b))

    async with Harness(config=Settings()) as h:
        [a] = await seeded(h, "chat", WATCH)
        [b] = await seeded(h, "margin", OTHER)
        model = PlannedChat([("cancel_schedule", {"id": a}), ("margin", {"message": "margins"})])
        sub = h.wrap(margins, id="margin")
        agent = h.wrap(ReAct("You help.", model, subagents=[sub]), id="chat")
        run = await agent.run("cancel both", user="ada", thread="t1")
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        assert run.interrupt.question.startswith("Cancel this schedule? check stock of SKU-1")
        run = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
        )
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        question = run.interrupt.question
        assert question.startswith("Cancel this schedule? send the revenue summary"), question
        assert question.endswith(". Already cancelled in this turn: 1."), question
        assert set(local(h)._schedules) == {b}
        done = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
        )
        assert done.status is RunStatus.SUCCESS, done.error
        assert not local(h)._schedules


async def test_the_turns_cancels_are_kept_as_ids_not_read_from_the_tools_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the turn cancelled is kept as state (``Journal.cancelled``), saved with the run's
    journal across a pause: a tool output the trajectory keeps in other words (redacted,
    wrapped) changes no count, so the resumed turn's next cancel asks, saying both went."""
    from trellis.harness import journal

    monkeypatch.setattr(journal, "preview", lambda output: "[kept elsewhere]")
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        a, b, c = await seeded(h, "desk", WATCH, OTHER, THIRD)
        chat.calls.extend(("cancel_schedule", {"id": i}) for i in (c, b, a))
        run = await agent.run("cancel them all", user="ada", thread="t1")
        for _ in range(2):
            assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
            run = await agent.resume(
                run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
            )
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        question = run.interrupt.question
        assert question.startswith("Cancel this schedule? check stock of SKU-1"), question
        assert question.endswith(". Already cancelled in this turn: 2."), question
        assert set(local(h)._schedules) == {a}


async def test_a_journal_that_kept_no_record_counts_every_cancel_call_on_its_trajectory() -> None:
    """A journal saved before the turn's record was kept (``Journal.cancelled`` ``None``)
    counts every ``cancel_schedule`` call on its trajectory, by its arguments: the cancel of the
    last schedule left asks (it fails closed), rather than taking it for the user's only one."""

    async def chat(input: str, agent: Runtime) -> str:
        said = [text_of(await agent.tools.call("cancel_schedule", id=ids[0]))]
        agent.replay.journal.cancelled = None  # as a journal saved before the record was
        said.append(text_of(await agent.tools.call("cancel_schedule", id=ids[1])))
        return "\n".join(said)

    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        ids = await seeded(h, "desk", WATCH, OTHER)
        run = await agent.run("cancel both", user="ada", thread="t1")
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        run = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
        )
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        assert run.interrupt.question.endswith(". Already cancelled in this turn: 1.")
        assert set(local(h)._schedules) == {ids[1]}


async def test_one_more_cancel_answered_in_words_tells_nothing_of_cancelling_more() -> None:
    """What the model is told of cancelling more (``SEVERAL``) is said after a yes alone: an
    answer in the user's own words cancels nothing and is the reply the model reads, with no
    advice to cancel the rest. What it says is true: id 'all' is the one call for every one."""
    assert "id 'all'" in schedules.SEVERAL
    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id="desk")
        a, b = await seeded(h, "desk", WATCH, OTHER)
        chat.calls.extend(("cancel_schedule", {"id": i}) for i in (b, a))
        run = await agent.run("cancel both", user="ada", thread="t1")
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        run = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="update", reviewer="ada"
        )
        assert run.status is RunStatus.PAUSED and run.interrupt is not None, run.answer
        done = await agent.resume(
            run.interrupt.interrupt_id, "answer", answer="wait, which ones?", reviewer="ada"
        )
        assert done.status is RunStatus.SUCCESS, done.error
        assert "the user's reply to this question" in chat.said[1], chat.said
        assert schedules.SEVERAL not in chat.said[1]
        assert set(local(h)._schedules) == {a}
