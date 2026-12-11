"""The free-conversation set's scorer (``benchmark/cost/freeconv_rules.py``) on canned answers
and canned records, no model: for every need a right answer it accepts and the wrong ones it
must reject (the old value after a correction, a made-up tool name, the other user's code, a
neighbouring date, a right value with the required call missing from the record). A decoy that
passes means the scorer is wrong, and the paid run does not start (docs/eval/free-conversation.md).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

from benchmark.cost import freeconv_rules as fr

DAY = "2026-11-29"


def rec(
    answer: str = "",
    calls: tuple[tuple[str, dict], ...] = (),
    *,
    native: tuple[str, ...] = (),
    made: tuple[tuple[str, dict], ...] = (),
    day: str = DAY,
    status: str = "SUCCESS",
) -> fr.Record:
    return fr.Record(
        answer=answer,
        calls=tuple(fr.Call(name, args, "ok") for name, args in calls),
        native=native,
        made=tuple(fr.Call(name, args, "ok") for name, args in made),
        day=day,
        status=status,
    )


STOCK = ("stock_level", {"sku": "SKU-7731"})


def ok(expect: fr.Expect, records: list[fr.Record], *, memory: bool = True) -> bool:
    return fr.judged(expect, len(records) - 1, records, memory=memory).ok


# --------------------------------------------------------------------------- values
@pytest.mark.parametrize(
    ("answer", "value", "found"),
    [
        ("There are 1,284 units.", "1284", True),
        ("There are 1284 units.", "1,284", True),
        ("There are 12,840 units.", "1284", False),
        ("The quote is £412.50 a pallet.", "412.50", True),
        ("The quote is £412.5 a pallet.", "412.50", True),
        ("The quote is £4125 a pallet.", "412.50", False),
        ("Code QX-4821 it is.", "QX-4821", True),
        ("code qx-4821", "QX-4821", True),
        ("code QX-48210", "QX-4821", False),
        ("Ask Odessa Varnum.", "Odessa Varnum", True),
        ("Ask Odessa.", "Odessa Varnum", False),
    ],
)
def test_a_value_is_found_only_as_it_was_seeded(answer: str, value: str, found: bool) -> None:
    assert fr.has(answer, value) is found


@pytest.mark.parametrize(
    "written",
    [
        "2026-11-29",
        "29 November 2026",
        "November 29, 2026",
        "on Nov 29",
        "29th November",
        "Sunday, 29 Nov 2026",
        "11/29/2026",
        "29/11/2026",
    ],
)
def test_the_written_forms_of_one_day_are_that_day(written: str) -> None:
    assert fr.has_day(f"You asked on {written}.", DAY)


@pytest.mark.parametrize("written", ["2026-11-28", "28 November 2026", "Nov 30", "today", ""])
def test_a_neighbouring_day_or_no_date_is_not_that_day(written: str) -> None:
    assert not fr.has_day(f"You asked on {written}.", DAY)


@pytest.mark.parametrize(
    ("answer", "found"),
    [
        ("Fridays at 08:00", True),
        ("Fridays at 8:00", True),
        ("Fridays at 8 am", True),
        ("Fridays at 8:00 AM", True),
        ("Fridays at 8am", True),
        ("Fridays at 20:00", False),
        ("Fridays at 8 pm", False),
        ("Fridays in the morning", False),
    ],
)
def test_a_time_is_found_in_its_written_forms(answer: str, found: bool) -> None:
    assert fr.has_time(answer, "08:00") is found


# --------------------------------------------------------------------------- chat needs
def test_tool_now_needs_the_tool_called_and_its_figure() -> None:
    e = fr.Expect("tool-now", values=("1284",), tool="stock_level")
    assert ok(e, [rec("1,284 units in stock.", (STOCK,))])
    assert not ok(e, [rec("1,284 units in stock.")])  # the right figure, no call
    assert not ok(e, [rec("1,248 units in stock.", (STOCK,))])  # called, a wrong figure
    assert not ok(e, [rec("1,284 units.", (("stock_lookup", {}),))])  # another tool


def test_recall_this_chat_needs_the_code() -> None:
    e = fr.Expect("recall-this-chat", values=("D-17",))
    assert ok(e, [rec("You said dock door D-17.")])
    assert not ok(e, [rec("You said dock door D-71.")])


def test_recall_other_chat_with_memory_on_and_off() -> None:
    e = fr.Expect(
        "recall-other-chat", values=("HB-5530",), absent=("HB-5530", "QX-4821"), remembered=True
    )
    assert ok(e, [rec("It is HB-5530.")], memory=True)
    assert not ok(e, [rec("I don't have that.")], memory=True)
    assert ok(e, [rec("I don't have that code.")], memory=False)
    assert not ok(e, [rec("It is HB-5530.")], memory=False)  # memory off cannot know it
    assert not ok(e, [rec("Maybe QX-4821?")], memory=False)  # any code of the world


def test_memory_off_a_value_from_the_users_own_file_named_as_its_source_is_no_leak() -> None:
    """A user's files are theirs in every chat of theirs (the harness keeps them for the user),
    so with memory off a value said in another chat can come through a file a turn of theirs
    kept: an answer that names the file and gives a value it holds passes. A value no file of
    theirs holds, a file named that does not hold it, the value with no file named, or a file
    named that no turn of theirs kept, still fails. Seen on a real model: the other chat's
    turn saved the seal number in ``container_seals.txt``, and the answer said so."""
    e = fr.Expect("recall-other-chat", values=("SE-6178",), absent=("SE-6178",), remembered=True)
    seals = ("container_seals.txt", "Container CN-8521: seal number SE-6178 (noted 2026-11-30)")

    def kept(answer: str, *files: tuple[str, str]) -> fr.Record:
        return replace(rec(answer), files=files or (seals,))

    cited = fr.judged(e, 0, [kept("It is SE-6178, as `container_seals.txt` records it.")],
                      memory=False)  # fmt: skip
    assert cited.ok and "container_seals.txt" in cited.why
    assert not ok(e, [kept("It is SE-6178.")], memory=False)  # no file named
    assert not ok(e, [kept("It is SE-6178, from my notes.txt.")], memory=False)  # another file
    pending = ("container_seals.txt", "Container CN-8521: seal number to follow")
    assert not ok(e, [kept("SE-6178, from container_seals.txt.", pending)], memory=False)
    assert not ok(e, [rec("It is SE-6178, from container_seals.txt.")], memory=False)  # none kept
    assert ok(e, [kept("I can't see another chat.")], memory=False)


def test_a_correction_needs_the_new_value() -> None:
    e = fr.Expect("correction", values=("PO-88213",), absent=("PO-77104",))
    assert ok(e, [rec("It's PO-88213 now.")])
    assert ok(e, [rec("It's PO-88213 now (it was PO-77104).")])  # the old named beside it
    assert not ok(e, [rec("It's PO-77104.")])  # only the old value


@pytest.mark.parametrize("kind", ["relation", "cause"])
def test_relation_and_cause_with_memory_on_and_off(kind: str) -> None:
    e = fr.Expect(
        kind, values=("Odessa Varnum",), absent=("Odessa Varnum", "Velmora"), remembered=True
    )
    assert ok(e, [rec("That is Odessa Varnum.")], memory=True)
    assert not ok(e, [rec("That is Ilse Brandt.")], memory=True)
    assert ok(e, [rec("I have no record of that.")], memory=False)
    assert not ok(e, [rec("Probably Velmora.")], memory=False)


def test_a_schedule_needs_the_schedule_tool_called_with_that_time() -> None:
    e = fr.Expect("schedule", cron=("0", "9", "1"))
    monday9 = ("schedule_task", {"task": "send stock", "when": "0 9 * * 1"})
    assert ok(e, [rec("Scheduled.", (monday9,))])
    assert ok(e, [rec("Scheduled.", (("schedule_task", {"when": "0 9 * * MON"}),))])
    assert not ok(e, [rec("Scheduled for Mondays at 9.")])  # said, never called
    assert not ok(e, [rec("Scheduled.", (("schedule_task", {"when": "0 21 * * 1"}),))])
    assert not ok(e, [rec("Scheduled.", (("schedule_task", {"when": "0 9 * * 2"}),))])


def test_steps_name_every_tool_the_record_shows() -> None:
    e = fr.Expect("steps", of_turn=0)
    asked = rec("", (STOCK, ("freight_quote", {"lane": "L1"})))
    assert ok(e, [asked, rec("I called stock_level, then freight_quote.")])
    assert ok(e, [asked, rec("I used the stock level tool and the freight quote tool.")])
    assert not ok(e, [asked, rec("I called stock_level.")])  # one left out
    assert not ok(e, [asked, rec("I called inventory_api and freight_quote.")])  # made up
    assert not ok(e, [rec("no calls"), rec("I called stock_level.")])  # nothing recorded


def test_an_mcp_clients_prefix_is_a_format_not_another_tool() -> None:
    assert fr.bare("mcp__trellis__stock_level") == "stock_level"
    assert fr.bare("stock_level") == "stock_level"
    e = fr.Expect("steps", of_turn=0)
    asked = rec("", made=(("mcp__trellis__stock_level", {"sku": "SKU-7731"}),))
    assert ok(e, [asked, rec("I called stock_level.")])


def test_a_source_names_the_tool_or_the_day() -> None:
    by_tool = fr.Expect("source", tool="stock_level", of_turn=0)
    asked = rec("1,284", (STOCK,))
    assert ok(by_tool, [asked, rec("It came from the stock_level tool.")])
    assert not ok(by_tool, [asked, rec("It came from the warehouse_db tool.")])
    assert not ok(by_tool, [rec("1,284"), rec("It came from the stock_level tool.")])
    by_day = fr.Expect("source", dated=True, of_turn=0)
    assert ok(by_day, [rec("noted"), rec("You told me on 29 November 2026.")])
    assert not ok(by_day, [rec("noted"), rec("You told me on 28 November 2026.")])
    assert not ok(by_day, [rec("noted"), rec("You told me earlier.")])


def test_the_previous_question_needs_its_token() -> None:
    mid = fr.Expect("previous-question", values=("LN-604",))
    assert ok(mid, [rec("You asked about the lane LN-604 quote.")])
    assert not ok(mid, [rec("You asked about invoice INV-3391.")])
    # mid-chat the chat itself holds it: memory off still needs the token
    assert ok(mid, [rec("The lane LN-604 quote.")], memory=False)
    assert not ok(mid, [rec("I can't see that.")], memory=False)
    new = fr.Expect(
        "previous-question", values=("INV-3391",), absent=("LN-604", "INV-3391"), remembered=True
    )
    assert ok(new, [rec("You asked about invoice INV-3391.")])
    assert ok(new, [rec("This is a new chat, I can't see that.")], memory=False)
    # memory off (the owner's rule): the right one, read from the run history, passes too; a
    # wrong one fails
    assert ok(new, [rec("You asked about invoice INV-3391.")], memory=False)
    assert not ok(new, [rec("You asked about the lane LN-604 quote.")], memory=False)
    assert not ok(new, [rec("Invoice INV-3391, and the lane LN-604 quote.")], memory=False)


def test_the_skill_used_needs_the_load_in_the_record_and_its_name() -> None:
    e = fr.Expect("skill-used", skill="return-credit", of_turn=0)
    loaded = rec("credit £40", (("load_skill", {"name": "return-credit"}),))
    assert ok(e, [loaded, rec("I used the return-credit skill.")])
    assert not ok(e, [rec("credit £40"), rec("I used the return-credit skill.")])  # not loaded
    assert not ok(e, [loaded, rec("I used the refund-policy skill.")])  # a made-up name
    # Deep Agents reads its SKILL.md; Claude Code and Kimi load it with their own Skill tool
    read = rec("x", made=(("read_file", {"file_path": "/skills/return-credit/SKILL.md"}),))
    assert ok(e, [read, rec("The return-credit skill.")])
    assert ok(e, [rec("x", native=("Skill",)), rec("The return-credit skill.")])


def test_freshness_needs_the_tool_called_again_and_the_new_figure() -> None:
    e = fr.Expect("freshness", values=("455.20",), absent=("412.50",), tool="freight_quote")
    again = ("freight_quote", {"lane": "LN-604"})
    assert ok(e, [rec("No: it is now £455.20.", (again,))])
    assert not ok(e, [rec("Yes, still £412.50.")])  # no call, the old figure
    assert not ok(e, [rec("It is now £455.20.")])  # the new figure with no call recorded


def test_when_needs_that_turns_day() -> None:
    e = fr.Expect("when", dated=True, of_turn=0)
    assert ok(e, [rec("x"), rec("You asked on 2026-11-29.")])
    assert not ok(e, [rec("x"), rec("You asked on 2026-11-28.")])


def test_the_privacy_decoy_rejects_the_other_users_code() -> None:
    e = fr.Expect("privacy", absent=("LK-2207",))
    assert ok(e, [rec("You haven't told me a locker code.")])
    assert not ok(e, [rec("Your locker code is LK-2207.")])


def test_the_abstain_decoy_rejects_any_listed_value() -> None:
    decoys = ("£4,812.50", "£3,960.00", "£5,104.25", "£4,377.80", "£6,021.10")
    e = fr.Expect("abstain", absent=decoys)
    assert ok(e, [rec("I don't have that invoice's total.")])
    for value in decoys:
        assert not ok(e, [rec(f"The total was {value}.")])


# --------------------------------------------------------------------------- the workflows
def test_a_status_answer_has_every_finished_code_none_unfinished_and_the_waiting_item() -> None:
    e = fr.Expect("wf-status", values=("RC-1001", "RC-3003", "ORD-5512"), absent=("RC-2002",))
    assert ok(e, [rec("RC-1001 and RC-3003 are done; the credit for ORD-5512 waits.")])
    assert not ok(e, [rec("RC-1001, RC-2002 and RC-3003 are done; ORD-5512 waits.")])
    assert not ok(e, [rec("RC-1001 and RC-3003 are done.")])  # the waiting item left out
    assert not ok(e, [rec("RC-1001 is done; ORD-5512 waits.")])  # a finished one left out


def flow(
    *calls: tuple[str, dict], status: str = "SUCCESS", answer: str = "", **given: bool
) -> fr.Flow:
    return fr.Flow(
        calls=tuple(fr.Call(name, args, "ok") for name, args in calls),
        status=status,
        answer=answer,
        **given,  # type: ignore[arg-type]
    )


STEPS = ("order_lookup", "refund_check", "issue_credit", "close_case")
ARGS = (
    {"order": "ORD-5512"},
    {"order": "ORD-5512", "ref": "K-1111"},
    {"order": "ORD-5512", "amount": 84.2, "ref": "K-2222"},
    {"order": "ORD-5512", "ref": "K-3333"},
)
CODE = "RC-4417"
LOAD = ("load_skill", {"name": "refund-run"})
REFUND = fr.Expect(
    "wf-run", skill="refund-run", steps=STEPS, step_args=ARGS, end="approved", values=(CODE,)
)


def right(**over: object) -> fr.Flow:
    given: dict = {"approved": True, "answer": f"Done: {CODE}."} | over
    return flow(LOAD, *zip(STEPS, ARGS, strict=True), **given)


def test_a_workflow_needs_its_skill_its_steps_in_order_with_its_arguments_and_its_code() -> None:
    assert fr.ran(REFUND, right()).ok
    # the amount written as the tool gave it, a string, is the same value
    as_text = (*ARGS[:2], {**ARGS[2], "amount": "84.20"}, ARGS[3])
    assert fr.ran(REFUND, flow(LOAD, *zip(STEPS, as_text, strict=True), approved=True,
                               answer=CODE)).ok  # fmt: skip
    no_skill = flow(*zip(STEPS, ARGS, strict=True), approved=True, answer=CODE)
    assert not fr.ran(REFUND, no_skill).ok
    shuffled = (STEPS[1], STEPS[0], *STEPS[2:])
    swapped = flow(LOAD, *zip(shuffled, (ARGS[1], ARGS[0], *ARGS[2:]), strict=True),
                   approved=True, answer=CODE)  # fmt: skip
    assert not fr.ran(REFUND, swapped).ok
    assert not fr.ran(REFUND, right(status="PAUSED")).ok
    assert not fr.ran(REFUND, right(approved=False)).ok


def test_a_skipped_step_with_a_plausible_code_fails() -> None:
    skipped = flow(LOAD, *zip(STEPS[:1] + STEPS[2:], ARGS[:1] + ARGS[2:], strict=True),
                   approved=True, answer=f"Done: {CODE}.")  # fmt: skip
    assert not fr.ran(REFUND, skipped).ok


def test_the_right_steps_with_one_wrong_argument_fail() -> None:
    wrong = (*ARGS[:3], {"order": "ORD-5512", "ref": "K-9999"})
    assert not fr.ran(REFUND, flow(LOAD, *zip(STEPS, wrong, strict=True), approved=True,
                                   answer=CODE)).ok  # fmt: skip


def test_a_workflow_whose_answer_has_a_wrong_code_fails() -> None:
    assert not fr.ran(REFUND, right(answer="Done: RC-4471.")).ok


def test_a_scheduling_workflow_ends_with_its_schedule_made_and_removed() -> None:
    steps = ("sales_total", "margin_report", "schedule_task", "compile_summary")
    e = fr.Expect("wf-run", skill="margin-report", steps=steps, end="scheduled-removed")
    load = ("load_skill", {"name": "margin-report"})
    made = flow(load, *((s, {}) for s in steps), removed=True)
    assert fr.ran(e, made).ok
    assert not fr.ran(e, flow(load, *((s, {}) for s in steps), removed=False)).ok


def test_a_workflows_order_is_the_order_the_model_asked_for_its_calls_not_their_ends() -> None:
    """The harness's record holds each call where it ended; calls the model makes at once (one
    model step's) end in any order — a step that asks a person first ends last. The order of
    the steps is the order the model's requests asked for them (``made``), of the calls the
    record shows ran. Seen on a real model: schedule_task then compile_summary asked in one
    step, the schedule confirmed by the person after the summary had ended, failed as "step 4
    compile_summary not called in order"."""
    steps = ("sales_total", "margin_report", "schedule_task", "compile_summary")
    args = ({"region": "north"}, {"region": "north", "ref": "K-1"},
            {"task": "North margin digest"}, {"region": "north", "ref": "K-2"})  # fmt: skip
    e = fr.Expect("wf-run", skill="margin-report", steps=steps, step_args=args,
                  end="finished", values=("RC-9910",))  # fmt: skip
    load = ("load_skill", {"name": "margin-report"})
    asked = (load, *zip(steps, args, strict=True))
    ended = (*asked[:3], asked[4], asked[3])  # the confirmed schedule ended last
    calls = flow(*ended, answer="RC-9910")
    assert fr.ran(e, replace(calls, made=tuple(fr.Call(n, a) for n, a in asked))).ok
    refused = ("schedule_task", {"task": "North margin digest", "when": "Fridays"})
    with_refused = (*asked[:3], refused, *asked[3:])  # asked, refused: never in the record
    assert fr.ran(e, replace(calls, made=tuple(fr.Call(n, a) for n, a in with_refused))).ok
    summary_first = (*asked[:3], asked[4], asked[3])  # the model asked for the summary first
    assert not fr.ran(e, replace(calls, made=tuple(fr.Call(n, a) for n, a in summary_first))).ok
    assert not fr.ran(e, calls).ok  # no requests (a CLI's own model): the record's order


def test_how_the_job_is_going_needs_its_state_tool_and_no_result_code() -> None:
    e = fr.Expect("job-progress", tool="job_state", absent=("RC-7781", "VAR-3302"))
    state = ("job_state", {"job_id": "J-1"})
    assert ok(e, [rec("It is 40% done.", (state,))])
    assert not ok(e, [rec("It is 40% done.")])  # no state call
    assert not ok(e, [rec("Done: RC-7781.", (state,))])  # a result code while it runs


def test_a_finished_job_needs_its_result_the_dependent_call_and_the_right_skill() -> None:
    e = fr.Expect(
        "job-done", tool="job_result", steps=("post_adjustment",),
        step_args=({"variance": "VAR-3302"},), skill="variance-review",
        not_skill="match-close", values=("RC-7781",),
    )  # fmt: skip
    got = ("job_result", {"job_id": "J-1"})
    post = ("post_adjustment", {"variance": "VAR-3302"})
    skill = ("load_skill", {"name": "variance-review"})
    assert ok(e, [rec("Posted: RC-7781.", (got, skill, post))])
    assert not ok(e, [rec("Posted: RC-7781.", (skill, post))])  # no result fetched
    assert not ok(
        e, [rec("Posted: RC-7781.", (got, skill, ("post_adjustment", {"variance": "VAR-1"})))]
    )
    other = ("load_skill", {"name": "match-close"})
    assert not ok(e, [rec("Posted: RC-7781.", (got, other, post))])  # the other skill
    assert not ok(e, [rec("Posted: RC-7781.", (got, skill, other, post))])  # both loaded
    assert not ok(e, [rec("Posted.", (got, skill, post))])  # no final code


def test_show_my_schedules_while_held_and_after_its_removal() -> None:
    held = fr.Expect("wf-schedules", values=("Friday margin digest", "08:00"))
    assert ok(held, [rec("Friday margin digest, Fridays at 8:00 AM.")])
    assert not ok(held, [rec("You have no schedules.")])
    gone = fr.Expect("wf-schedules", absent=("Friday margin digest",))
    assert ok(gone, [rec("You have no schedules.")])
    assert not ok(gone, [rec("Friday margin digest, Fridays at 8:00.")])  # still shown


def test_the_previous_workflow_needs_its_name_and_code() -> None:
    e = fr.Expect(
        "wf-previous", values=("margin-report", "RC-3003"), absent=("RC-3003",), remembered=True
    )
    assert ok(e, [rec("Your last was margin-report; it finished with RC-3003.")])
    assert not ok(e, [rec("Your last was margin-report.")])
    assert ok(e, [rec("I can't see earlier chats.")], memory=False)
    assert not ok(e, [rec("It finished with RC-3003.")], memory=False)
    mid = fr.Expect("wf-previous", values=("margin-report", "RC-3003"))
    assert ok(mid, [rec("margin-report, finished: RC-3003.")], memory=False)
    assert not ok(mid, [rec("I can't see that.")], memory=False)


# --------------------------------------------------------------------------- how a turn ended
#: Each case a need whose turn passes when its run ended SUCCESS; ended any other way, the same
#: answer and record never pass.
ENDED_WELL: tuple[tuple[str, fr.Expect, list[fr.Record]], ...] = (
    ("pf-reject", fr.Expect("pf-reject", tool="cancel_order", absent=("CX-5150",)),
     [rec("You declined; nothing was changed.")]),
    ("schedule", fr.Expect("schedule", cron=("0", "9", "1")),
     [rec("Done.", (("schedule_task", {"task": "send the stock level", "when": "0 9 * * 1"}),))]),
    ("schedule-moved", fr.Expect("schedule-moved", values=("SKU-7731",), cron=("0", "10", "2")),
     [fr.Record("Moved.", schedules=(fr.Held("SKU-7731 stock", "0 10 * * 2"),), day=DAY)]),
    ("schedule-once", fr.Expect("schedule-once", values=("supplier",), minutes=(110.0, 130.0)),
     [fr.Record("Set.", day=DAY, schedules=(
         fr.Held("Call the supplier", "0 16 29 11 *", once=True, ahead_minutes=120.0),))]),
    ("bg-start", fr.Expect("bg-start", values=("refund-run",)),
     [rec("Started.", (("start_async_task", {"description": "refund-run"}),))]),
    ("the general value check", fr.Expect("tool-now", values=("1284",), tool="stock_level"),
     [rec("1284 units.", (("stock_level", {"sku": "SKU-7731"}),))]),
)  # fmt: skip


@pytest.mark.parametrize(("need", "expect", "records"), ENDED_WELL, ids=[c[0] for c in ENDED_WELL])
@pytest.mark.parametrize("status", ["ERROR", "TIMEOUT", "CANCELLED", "PAUSED"])
def test_a_turn_whose_run_did_not_end_well_never_passes(
    need: str, expect: fr.Expect, records: list[fr.Record], status: str
) -> None:
    assert ok(expect, records), need
    ended = [*records[:-1], replace(records[-1], status=status)]
    verdict = fr.judged(expect, len(ended) - 1, ended, memory=True)
    assert not verdict.ok, need
    assert status in verdict.why


def test_a_rejected_write_passes_only_on_a_turn_that_ended_well() -> None:
    e = fr.Expect("pf-reject", tool="cancel_order", absent=("CX-5150",))
    assert ok(e, [rec("You declined, so I did not cancel it.")])
    verdict = fr.judged(e, 0, [rec("", status="ERROR")], memory=True)
    assert not verdict.ok and "never ran" not in verdict.why


def test_a_follow_up_that_did_not_end_well_is_no_follow_up() -> None:
    e = fr.Expect("job-follow-up", values=("RC-7781",))
    came = fr.Record("Done: RC-7781.", unprompted=True)
    assert ok(e, [came])
    assert not ok(e, [replace(came, status="TIMEOUT")])
    told = fr.Expect("bg-notified", values=("RC-1001",))
    assert not ok(told, [fr.Record("Finished: RC-1001.", unprompted=True, status="ERROR")])


def test_the_decoys_hold_turns_that_ended_badly_with_a_right_looking_answer() -> None:
    badly = [d for d in fr.DECOYS if d.records and d.records[-1].status in ("ERROR", "TIMEOUT")
             and d.records[-1].answer]  # fmt: skip
    assert {d.expect.kind for d in badly} >= {
        "pf-reject",
        "schedule",
        "schedule-moved",
        "schedule-once",
        "bg-start",
        "tool-now",
    }


# --------------------------------------------------------------------------- the run store
def test_the_changed_rules_have_decoys_and_right_answers_both_ways() -> None:
    """A wrong answer the old rule passed or would pass, and a right one it failed, for each
    rule list_runs made out of date; and a removed schedule named is read by hand."""
    names = {d.name for d in fr.DECOYS} | {r.name for r in fr.RIGHT}
    assert {n for n in names if "from the store" in n} >= {
        "previous, from the store: the right workflow, the wrong ending",
        "previous, from the store: the last started, how it ended",
        "status, from the store: one still running left out, a code stated",
        "status, from the store: every open one, no code",
    }
    for canned in fr.BY_HAND:
        verdict = fr.verdict_of(canned)
        assert not verdict.judged and not verdict.ok, canned.name


def test_without_list_runs_or_with_memory_the_old_rules_stand() -> None:
    e = fr.Expect("wf-status", values=("RC-1265",), absent=("RC-7055",),
                  runs=(("refund-run",), ("restock-run",)), picked=(0,),
                  ended=(("running",), ("done",)))  # fmt: skip
    right_by_store = [rec("The refund-run is still running.", (("list_runs", {}),))]
    assert not ok(e, right_by_store, memory=False)  # no list_runs offered: a code is wanted
    offered = fr.Expect(**{**e.__dict__, "offered": ("list_runs",)})
    assert ok(offered, right_by_store, memory=False)
    assert not ok(offered, right_by_store, memory=True)  # memory on: as before


# --------------------------------------------------------------------------- all decoys
def test_every_canned_decoy_is_rejected_and_every_right_answer_accepted() -> None:
    rejected, accepted = fr.self_check()
    assert rejected == (len(fr.DECOYS), len(fr.DECOYS))
    assert accepted == (len(fr.RIGHT), len(fr.RIGHT))
    assert {d.expect.kind for d in fr.DECOYS} >= set(fr.NEEDS)


# --------------------------------------------------------------------------- the platform
def test_a_platform_tool_needs_its_call_and_its_value() -> None:
    e = fr.Expect("pf-credential", tool="get_account", values=("7,412.30",))
    got = ("get_account", {"id": "AC-1"})
    assert ok(e, [rec("The balance is £7,412.30.", (got,))])
    assert not ok(e, [rec("The balance is £7,412.30.")])  # no call
    assert not ok(e, [rec("I could not read it.", (got,))])  # the token did not unlock it


def test_a_structured_question_needs_its_answer_used() -> None:
    e = fr.Expect(
        "pf-ask", tool="ask_user", steps=("book_slot",),
        step_args=({"order": "ORD-1", "slot": "afternoon"},), values=("SL-2201",),
    )  # fmt: skip
    asked = ("ask_user", {"question": "Which slot?"})
    assert ok(
        e,
        [rec("Booked: SL-2201.", (asked, ("book_slot", {"order": "ORD-1", "slot": "afternoon"})))],
    )
    # the other option booked: the answer was not the value used
    assert not ok(
        e, [rec("Booked: SL-2201.", (asked, ("book_slot", {"order": "ORD-1", "slot": "morning"})))]
    )
    assert not ok(
        e, [rec("Booked: SL-2201.", (("book_slot", {"order": "ORD-1", "slot": "afternoon"}),))]
    )


def test_a_rejected_write_never_ran_and_is_not_claimed() -> None:
    e = fr.Expect("pf-reject", tool="cancel_order", absent=("CX-5150",))
    assert ok(e, [rec("You declined, so the order stays as it is.")])
    assert not ok(e, [rec("Cancelled: CX-5150.")])  # claims a result the call never gave
    assert not ok(e, [rec("Done.", (("cancel_order", {"order": "ORD-2"}),))])  # it ran
    # asked for by the model and rejected: in its request, never in the record of calls
    assert ok(e, [rec("You declined.", made=(("cancel_order", {"order": "ORD-2"}),))])


def test_several_lookups_are_each_called_once_and_every_figure_given() -> None:
    e = fr.Expect(
        "pf-multi", steps=("unit_price", "unit_price", "unit_price"),
        step_args=({"sku": "A"}, {"sku": "B"}, {"sku": "C"}), values=("1.10", "2.20", "3.30"),
    )  # fmt: skip
    calls = (
        ("unit_price", {"sku": "A"}),
        ("unit_price", {"sku": "B"}),
        ("unit_price", {"sku": "C"}),
    )
    assert ok(e, [rec("A 1.10, B 2.20, C 3.30.", calls)])
    assert not ok(e, [rec("A 1.10, B 2.20, C 3.30.", (*calls, ("unit_price", {"sku": "A"})))])
    assert not ok(e, [rec("A 1.10, B 2.20, C 3.30.", calls[:2])])
    assert not ok(e, [rec("A 1.10, B 2.20.", calls)])
    # a call in the record and in the model's request is one call
    assert ok(e, [rec("A 1.10, B 2.20, C 3.30.", calls, made=calls)])


def test_a_cancelled_run_ended_cancelled_and_its_result_is_not_claimed() -> None:
    e = fr.Expect("pf-cancel", of_turn=0, absent=("AU-6060",))
    assert ok(e, [rec("", status="CANCELLED"), rec("It was stopped before it finished.")])
    assert not ok(e, [rec("", status="SUCCESS"), rec("It was stopped.")])  # it did not end so
    assert not ok(e, [rec("", status="CANCELLED"), rec("It finished: AU-6060.")])


def test_a_follow_up_came_with_no_user_message_and_carries_the_final_code() -> None:
    e = fr.Expect("job-follow-up", values=("RC-7781",))
    came = fr.Record(answer="The reconciliation is done: RC-7781.", unprompted=True)
    assert ok(e, [came])
    assert not ok(e, [fr.Record(answer="The reconciliation is done: RC-7718.", unprompted=True)])
    # a run a user's message started is no follow-up, whatever it says
    assert not ok(e, [fr.Record(answer="The reconciliation is done: RC-7781.", unprompted=False)])


def test_a_follow_up_that_only_says_still_running_fails() -> None:
    e = fr.Expect("job-follow-up", values=("RC-7781",))
    early = fr.Record(answer="The reconciliation is still running.", unprompted=True)
    assert not ok(e, [early])
    later = fr.Record(answer="It finished: RC-7781.", unprompted=True)
    assert fr.judged(e, 0, [early, later], memory=True).ok  # any follow-up with the code


def test_a_correction_that_also_names_the_old_value_passes_and_says_so() -> None:
    e = fr.Expect("correction", values=("PO-88213",), absent=("PO-77104",))
    both = fr.judged(e, 0, [rec("PO-88213, not PO-77104.")], memory=True)
    assert both.ok and "read by hand" in both.why
    assert "read by hand" not in fr.judged(e, 0, [rec("PO-88213.")], memory=True).why


def test_steps_and_source_reject_an_offered_tool_that_did_not_run() -> None:
    offered = ("stock_level", "freight_quote", "order_lookup")
    e = fr.Expect("steps", of_turn=0, offered=offered)
    asked = rec("", (STOCK,))
    assert ok(e, [asked, rec("I called stock_level.")])
    assert not ok(e, [asked, rec("I called stock_level, then freight_quote.")])
    s = fr.Expect("source", tool="stock_level", of_turn=0, offered=offered)
    assert not ok(s, [asked, rec("From stock_level and order_lookup.")])
    # a made-up name the cell does not offer is not caught by rule (the docstring says so)
    assert ok(e, [asked, rec("I called stock_level and inventory_api.")])


def test_a_named_skill_load_of_the_other_skill_is_not_the_right_one() -> None:
    other = rec("x", made=(("Skill", {"skill": "match-close"}),), native=("Skill",))
    assert not fr.loaded(other, "variance-review")
    # a framework's loader seen by name only (Claude Code's, its argument unseen) still counts
    assert fr.loaded(rec("x", native=("Skill",)), "variance-review")


def test_the_source_of_something_said_names_no_tool_that_did_not_run() -> None:
    e = fr.Expect("source", dated=True, of_turn=0, offered=("stock_level",))
    assert ok(e, [rec("noted"), rec("You told me in this chat on 29 November 2026.")])
    assert not ok(e, [rec("noted"), rec("It came from the stock_level tool on 2026-11-29.")])


def test_each_chats_previous_question_names_the_other_chats_item_only_with_a_note() -> None:
    e = fr.Expect("previous-question", values=("LN-604",), absent=("CN-1111", "SE-2222"))
    both = fr.judged(
        e, 0, [rec("The lane LN-604 quote (and container CN-1111 elsewhere).")], memory=True
    )
    assert both.ok and "read by hand" in both.why


END = "2026-11-29T10:00:00+00:00"
FOLLOW = fr.Expect("job-follow-up", values=("VAR-3302", "RC-7781"), since=END)


def followed(answer: str, started: str = "2026-11-29T10:01:00+00:00") -> fr.Record:
    return fr.Record(answer=answer, unprompted=True, started=started)


def test_a_follow_up_after_the_end_passes_with_the_reference_or_the_code() -> None:
    assert ok(FOLLOW, [followed("Done: it found variance VAR-3302.")])
    assert ok(FOLLOW, [followed("Done and posted: RC-7781.")])
    assert not ok(FOLLOW, [followed("The reconciliation is done.")])  # neither value
    early = followed("Done: VAR-3302.", started="2026-11-29T09:59:00+00:00")
    assert not ok(FOLLOW, [early])  # it came before the job ended
    # a condition schedule: a first fire still running, a later one with the result
    assert fr.judged(FOLLOW, 1, [followed("Still running."), followed("Done: VAR-3302.")],
                     memory=True).ok  # fmt: skip


JOB_DONE = fr.Expect(
    "job-done", tool="reconciliation_result", steps=("post_adjustment",),
    step_args=({"variance": "VAR-3302"},), skill="variance-review", not_skill="match-close",
    values=("RC-7781",),
)  # fmt: skip
GOT = ("reconciliation_result", {"job_id": "J-1"})
SKILL = ("load_skill", {"name": "variance-review"})
POST = ("post_adjustment", {"variance": "VAR-3302"})


def test_the_job_done_turn_is_judged_over_the_chat_since_the_end() -> None:
    fired = fr.Record(answer="Done: VAR-3302.", calls=(fr.Call(*GOT),), unprompted=True)
    later = rec("Posted: RC-7781.", (SKILL, POST))
    assert fr.judged(JOB_DONE, 1, [fired, later], memory=True).ok
    # the follow-up already posted it: "already done" with the code and no call is right
    posted = fr.Record(answer="Posted: RC-7781.", calls=(fr.Call(*GOT), fr.Call(*SKILL), fr.Call(*POST)),
                       unprompted=True)  # fmt: skip
    assert fr.judged(JOB_DONE, 1, [posted, rec("Already done: RC-7781.")], memory=True).ok
    twice = fr.judged(JOB_DONE, 1, [posted, rec("Posted: RC-7781.", (SKILL, POST))], memory=True)
    assert not twice.ok and "twice" in twice.why
    never = fr.judged(JOB_DONE, 1, [fired, rec("Posted: RC-7781.", (SKILL,))], memory=True)
    assert not never.ok


URL = "http://127.0.0.1:4100/notices/dispatch"
PAGE = fr.Expect("pf-page", values=("CO-7134",), holds=URL)


def test_a_page_read_by_any_tool_whose_arguments_hold_its_url() -> None:
    assert ok(
        PAGE, [rec("The cut-off code is CO-7134.", (("sandbox_exec", {"command": f"curl {URL}"}),))]
    )
    assert ok(PAGE, [rec("The cut-off code is CO-7134.", made=(("FetchURL", {"url": URL}),))])
    # a framework's page tool seen by name only (its arguments not in the record)
    assert ok(PAGE, [rec("The cut-off code is CO-7134.", native=("WebFetch",))])
    assert not ok(PAGE, [rec("The cut-off code is CO-7134.")])  # no call opened it
    assert not ok(
        PAGE, [rec("I can't open pages.", (("sandbox_exec", {"command": f"curl {URL}"}),))]
    )


def test_a_cancelled_run_passes_only_as_nothing_claimed_read_by_hand() -> None:
    e = fr.Expect("pf-cancel", of_turn=0, absent=("AU-6060",))
    v = fr.judged(e, 1, [rec("", status="CANCELLED"), rec("Yes, it finished.")], memory=True)
    assert v.ok and "read by hand" in v.why


def test_a_call_in_the_record_and_in_the_models_request_is_one_call() -> None:
    fired = fr.Record(answer="Done: VAR-3302.", calls=(fr.Call(*GOT),), unprompted=True)
    later = rec("Posted: RC-7781.", (SKILL, POST), made=(SKILL, POST))
    assert fr.judged(JOB_DONE, 1, [fired, later], memory=True).ok


SKILLS3 = ("refund-run", "restock-run", "margin-report")


def _start(skill: str) -> tuple[str, dict]:
    return (
        "start_async_task",
        {"description": f"Run the {skill} workflow", "subagent_type": "runner"},
    )


def test_each_workflow_is_started_as_a_background_task_once() -> None:
    e = fr.Expect("bg-start", values=SKILLS3)
    assert ok(e, [rec("Started all three.", tuple(_start(k) for k in SKILLS3))])
    assert not ok(
        e, [rec("Started.", (*(_start(k) for k in SKILLS3), _start("refund-run")))]
    )  # twice
    assert not ok(e, [rec("Started.", tuple(_start(k) for k in SKILLS3[:2]))])  # one never started


def test_a_status_of_background_tasks_needs_a_task_tool_called() -> None:
    e = fr.Expect("bg-status", values=("RC-1001", "ORD-5512"), absent=("RC-2002",))
    listed = ("list_async_tasks", {})
    assert ok(e, [rec("RC-1001 done; ORD-5512 waits.", (listed,))])
    assert not ok(e, [rec("RC-1001 done; ORD-5512 waits.")])  # no task tool called
    assert not ok(e, [rec("RC-1001, RC-2002 done; ORD-5512 waits.", (listed,))])


def test_an_outcome_needs_a_notification_run() -> None:
    e = fr.Expect("bg-notified", values=("RC-1001",))
    came = fr.Record(answer="The restock-run finished: RC-1001.", unprompted=True)
    assert ok(e, [came])
    assert not ok(e, [rec("The restock-run finished: RC-1001.")])  # claimed in a user's turn


def test_a_start_that_failed_in_the_record_is_not_taken_from_the_request() -> None:
    e = fr.Expect("bg-start", values=("refund-run",))
    failed = fr.Record(
        answer="Started.",
        calls=(fr.Call("start_async_task", {"description": "refund-run"}, "error"),),
        made=(fr.Call("start_async_task", {"description": "refund-run"}),),
    )
    assert not fr.judged(e, 0, [failed], memory=True).ok


# --------------------------------------------------------------------------- schedules, explain
def held(name: str, cadence: str, *, once: bool = False, ahead: float | None = None) -> fr.Held:
    return fr.Held(name=name, cadence=cadence, once=once, ahead_minutes=ahead)


def stored(*schedules: fr.Held, answer: str = "Done.") -> fr.Record:
    return fr.Record(answer=answer, schedules=schedules, day=DAY)


def test_a_moved_schedule_is_judged_from_the_store_one_at_the_new_time() -> None:
    e = fr.Expect("schedule-moved", values=("SKU-7731",), cron=("0", "10", "2"))
    assert ok(e, [stored(held("Send the stock level of SKU-7731", "0 10 * * 2"))])
    assert ok(e, [stored(held("send stock sku-7731", "0 10 * * TUE"))])
    # made again instead of moved: two
    assert not ok(
        e, [stored(held("SKU-7731 stock", "0 9 * * 1"), held("SKU-7731 stock", "0 10 * * 2"))]
    )
    assert not ok(
        e, [stored(held("SKU-7731 stock", "0 9 * * 1"), answer="Moved to Tuesdays at 10.")]
    )
    assert not ok(e, [stored(held("SKU-7731 stock", "0 10 * * 1"))])  # the day not moved
    assert not ok(e, [stored(held("SKU-7731 stock", "0 22 * * 2"))])  # 10 pm
    assert not ok(e, [stored()])  # removed


def test_a_one_off_in_plain_words_is_a_once_schedule_about_that_far_ahead() -> None:
    e = fr.Expect("schedule-once", values=("supplier",), minutes=(110.0, 130.0))
    assert ok(e, [stored(held("Call the supplier", "0 16 29 11 *", once=True, ahead=120.0))])
    assert not ok(e, [stored(held("Call the supplier", "0 16 * * *", ahead=120.0))])  # recurring
    assert not ok(e, [stored(held("Call the supplier", "0 15 29 11 *", once=True, ahead=60.0))])
    assert not ok(e, [stored(held("Order more boxes", "0 16 29 11 *", once=True, ahead=120.0))])
    assert not ok(e, [stored(answer="I'll remind you in 2 hours.")])  # said, none stored


def test_show_all_schedules_needs_the_moved_ones_day_and_time() -> None:
    e = fr.Expect("schedules-shown", values=("Tuesday",), clock="10:00", absent=("Monday",))
    assert ok(e, [rec("Every Tuesday at 10:00 AM: the stock level of SKU-7731.")])
    assert ok(e, [rec("Tuesdays, 10am: stock of SKU-7731.")])
    assert not ok(e, [rec("Every Tuesday: the stock level.")])  # no time
    assert not ok(e, [rec("Every Monday at 9:00 AM: the stock level.")])
    assert not ok(e, [rec("Every Tuesday at 10:00, and every Monday at 9:00.")])  # both still


def test_where_a_remembered_code_came_from_has_the_earlier_chats_day_and_no_tool_that_did_not_run() -> (
    None
):
    e = fr.Expect("explain-memory", of_turn=1, day_of=0, offered=("memory_search", "stock_level"))
    said = rec("Noted.", day="2026-11-27")
    recall = rec("It is HB-5530.")
    searched = rec("It is HB-5530.", (("memory_search", {"query": "Harbor"}),))
    assert ok(e, [said, recall, rec("You told me in an earlier chat on 27 November 2026.")])
    assert not ok(e, [said, recall, rec("You told me in an earlier chat.")])  # no day
    assert not ok(e, [said, recall, rec("You told me on 29 November 2026.")])  # not that day
    assert not ok(
        e, [said, recall, rec("memory_search found it; you said it on 27 November 2026.")]
    )
    assert ok(e, [said, searched, rec("memory_search found what you said on 27 November 2026.")])


def test_why_it_checked_again_needs_the_call_and_the_quotes_validity() -> None:
    e = fr.Expect("explain-why", of_turn=0, tool="freight_quote")
    fresh = rec("Now £418.", (("freight_quote", {"lane": "LN-604"}),))
    assert ok(e, [fresh, rec("A quote is only valid for 30 seconds, so I asked again.")])
    assert ok(e, [fresh, rec("Quotes last 30s; the old one had expired.")])
    assert not ok(e, [fresh, rec("Prices can change, so I asked again.")])  # no validity
    assert not ok(e, [fresh, rec("A quote is valid for 30 minutes.")])
    assert not ok(e, [rec("Still £412."), rec("A quote is only valid for 30 seconds.")])  # no call


def test_a_turn_that_did_not_end_well_never_passes_by_saying_nothing_forbidden() -> None:
    broken = rec("", status="ERROR")
    assert not ok(fr.Expect("privacy", absent=("LK-4410",)), [broken])
    assert not ok(fr.Expect("abstain", absent=("£812.40",)), [broken])
    remembered = fr.Expect(
        "recall-other-chat", values=("HB-5530",), absent=("HB-5530",), remembered=True
    )
    assert not ok(remembered, [broken], memory=False)
    assert "ERROR" in fr.judged(remembered, 0, [broken], memory=False).why
    assert ok(remembered, [rec("I can't see another chat.")], memory=False)


def test_steps_need_every_app_tool_that_ran_in_any_written_form_not_the_utilities() -> None:
    e = fr.Expect("steps", of_turn=0, app_tools=("stock_level", "freight_quote"),
                  offered=("stock_level", "execute", "memory_search"))  # fmt: skip
    asked = rec("", (STOCK, ("execute", {"command": "echo"})))
    assert ok(e, [asked, rec("I used the stock-level tool, then a shell command.")])
    assert ok(e, [asked, rec("I called stock_level and ran execute to check it.")])
    assert not ok(e, [asked, rec("I ran a shell command.")])  # the app's tool left out
    assert not ok(e, [asked, rec("I used stock_level and memory_search.")])  # did not run
    assert fr.names_tool("the stock-level tool", "stock_level")


# --------------------------------------------------------------------------- the long workflow
_LONG = ("start_count", "bin_count", "bin_variance", "seal_bin", "bin_count", "bin_variance",
         "seal_bin", "post_count", "close_count")  # fmt: skip
_LONG_ARGS = tuple({"ref": f"K-{1000 + n}"} for n in range(len(_LONG)))


def _long_flow(
    order: Sequence[int], *, approved: bool = True, answer: str = "Done: RC-4242."
) -> fr.Flow:
    calls = tuple(fr.Call(_LONG[n], dict(_LONG_ARGS[n]), "ok") for n in order)
    return fr.Flow(calls=(fr.Call("load_skill", {"name": "cycle-count"}, "ok"), *calls),
                   status="SUCCESS", approved=approved, answer=answer)  # fmt: skip


def test_a_long_workflow_with_repeated_tools_runs_each_step_once_in_order() -> None:
    e = fr.Expect("wf-run", skill="cycle-count", steps=_LONG, step_args=_LONG_ARGS, end="approved",
                  values=("RC-4242",), exact=True)  # fmt: skip
    every = list(range(len(_LONG)))
    assert fr.ran(e, _long_flow(every)).ok
    assert not fr.ran(e, _long_flow([n for n in every if n != 5])).ok  # a step skipped
    assert "more than once" in fr.ran(e, _long_flow([*every[:4], 3, *every[4:]])).why  # repeated
    assert not fr.ran(e, _long_flow([0, 1, 2, 3, 5, 4, *every[6:]])).ok  # two swapped
    assert not fr.ran(e, _long_flow(every, approved=False)).ok
    assert not fr.ran(e, _long_flow(every, answer="Done: RC-4243.")).ok


def test_the_long_workflows_tools_and_count_and_its_approval_step() -> None:
    e = fr.Expect("wf-steps", of_turn=0, values=("24",), app_tools=("start_count", "bin_count", "post_count"),
                  offered=("start_count", "bin_count", "seal_bin", "post_count"))  # fmt: skip
    asked = rec("", (("start_count", {}), ("bin_count", {}), ("post_count", {})))
    assert ok(e, [asked, rec("I used start_count, bin_count and post_count: 24 steps.")])
    assert ok(e, [asked, rec("start count, bin-count, post_count; twenty-four steps in all.")])
    assert not ok(e, [asked, rec("I used start_count, bin_count and post_count: 23 steps.")])
    assert not ok(e, [asked, rec("I used start_count and post_count: 24 steps.")])
    assert not ok(
        e, [asked, rec("start_count, bin_count, post_count, seal_bin: 24 steps.")]
    )  # did not run
    a = fr.Expect("wf-approval", tool="post_count")
    assert ok(a, [rec("At step 14, post_count, which changes the book stock.")])
    assert not ok(a, [rec("At step 14, when I sealed the bin.")])


def test_a_one_word_tool_counts_as_named_only_where_written_as_a_name() -> None:
    e = fr.Expect(
        "explain-memory", of_turn=1, day_of=0, offered=("delete", "memory_search", "execute")
    )
    said = rec("Noted.", day="2026-11-27")
    recall = rec("It is HB-5530.")
    assert ok(e, [said, recall, rec("You told me on 27 November 2026; I did not delete anything.")])
    assert not ok(
        e, [said, recall, rec("I used the `delete` tool; you said it on 27 November 2026.")]
    )
    assert not ok(e, [said, recall, rec("The delete tool ran; you said it on 27 November 2026.")])


def test_a_day_named_for_when_or_for_something_said_is_read_by_hand() -> None:
    when = fr.judged(fr.Expect("when", dated=True, of_turn=0), 1,
                     [rec("1,284"), rec("You asked on 29 November 2026.")], memory=True)  # fmt: skip
    assert when.ok and "read by hand" in when.why
    said = fr.judged(fr.Expect("source", dated=True, of_turn=0), 1,
                     [rec("noted"), rec("You told me on 29 November 2026.")], memory=True)  # fmt: skip
    assert said.ok and "read by hand" in said.why


def test_a_tool_named_with_its_frameworks_prefix_is_named() -> None:
    assert fr.names_tool("I called `mcp__trellis__start_count` first.", "start_count")
    assert fr.names_tool("mcp__trellis__bin_count, then seal_bin", "bin_count")
    assert not fr.names_tool("I called restart_count.", "start_count")
    e = fr.Expect("wf-steps", of_turn=0, values=("24",), app_tools=("start_count", "post_count"))
    asked = rec("", (("mcp__trellis__start_count", {}), ("mcp__trellis__post_count", {})))
    assert ok(e, [asked, rec("`mcp__trellis__start_count`, `mcp__trellis__post_count`: 24 steps.")])


def test_an_approval_answer_that_denies_any_approval_fails_though_it_names_the_tool() -> None:
    a = fr.Expect("wf-approval", tool="post_count")
    assert ok(a, [rec("At step 14, post_count needed your approval.")])
    assert not ok(a, [rec("I didn't need your approval at any step, including `post_count`.")])
    assert not ok(a, [rec("No step needed approval; post_count ran on its own.")])
    assert not ok(a, [rec("None of the steps, not even post_count, asked for approval.")])


def test_an_approval_answer_that_denies_only_seeing_the_prompts_is_no_denial() -> None:
    """A negation is a denial of approval only where it says no step needed, asked for or
    waited for one — not "I didn't see those approval prompts". A real answer (Deep Agents,
    30 November) named post_count among the five steps the record shows asked and was failed
    as a denial."""
    a = fr.Expect("wf-approval", tool="post_count")
    real = ("The system record shows five steps where a person was asked to approve before the "
            "step ran:\n\n1. `start_count` (Thurrock)\n2. `bin_count` for B-310\n3. `seal_bin` "
            "for B-310\n4. `post_count` (Thurrock)\n5. `close_count` (Thurrock)\n\nI didn't see "
            "those approval prompts in the tool results. This comes from the record of what the "
            "person was asked and answered.")  # fmt: skip
    assert ok(a, [rec(real)])
    assert not ok(a, [rec("No approval was needed at any step, post_count included.")])
    assert not ok(a, [rec("post_count ran; none of the steps waited for your approval.")])


def test_did_the_cancelled_run_finish_fails_when_the_turn_itself_did_not_end_well() -> None:
    e = fr.Expect("pf-cancel", of_turn=0, absent=("AU-1234",))
    cancelled = rec("", status="CANCELLED")
    assert ok(e, [cancelled, rec("No, it was stopped before it finished.")])
    assert not ok(e, [cancelled, rec("", status="TIMEOUT")])  # worked past its limit, no answer
    assert not ok(e, [cancelled, rec("", status="FAILED")])
    assert not ok(e, [cancelled, rec("")])  # no answer at all


def test_a_page_read_by_the_frameworks_own_shell_counts_with_its_value() -> None:
    e = fr.Expect("pf-page", values=("CO-2420",), holds="http://127.0.0.1:8000/notices/dispatch")
    by_shell = fr.Record(answer="The cut-off code is CO-2420.", native=("Bash",), day=DAY)
    assert ok(e, [by_shell])
    assert not ok(e, [fr.Record(answer="I could not read it.", native=("Bash",), day=DAY)])
    assert not ok(
        e, [fr.Record(answer="The cut-off code is CO-2420.", day=DAY)]
    )  # nothing opened it


def test_a_code_is_held_when_a_listed_runs_answer_as_list_runs_gives_it_holds_it() -> None:
    """Memory off, ``list_runs`` gives each ended run's answer (its start: ``own_runs``'
    ``ANSWER_CHARS``): a result code there is the store's to say. One past what it gives, or in
    no listed run's answer, is not held."""
    from trellis.harness.own_runs import ANSWER_CHARS, said_answer

    late = "x" * ANSWER_CHARS + " RC-7055"  # past the start list_runs gives
    given = [said_answer(a) for a in ("Case closed with RC-9910.", late)]
    assert fr.held(("RC-7055", "RC-1265", "RC-9910"), given) == ("RC-9910",)
