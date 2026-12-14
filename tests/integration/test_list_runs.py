"""``list_runs``: the user's runs of this agent in any of their chats, in any state, and how each
stands — queued, running, waiting and on what, done (or cut short at a limit), failed and why,
out of time, cancelled; when an ended one ended and how long it worked — read from the run
store, memory on or off, offered where the schedule tools are (off with them:
``without=["runs"]``), a governed read. Everything said is the run store's (memory is
off): a run's facts, the start of its answer, its steps, spend and approvals. Never another
user's, agent's, tenant's or a child's run."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.arm import arm
from tests.support.own_runs import (
    ANSWERED,
    APPROVAL,
    DONE,
    WAITING,
    WORKING,
    started,
    three,
)
from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.contracts import (
    AgentError,
    ErrorCategory,
    InterruptDecision,
    InterruptResolution,
    RunEventType,
    RunRecord,
    RunStart,
    RunStatus,
    ToolStatus,
)
from trellis.harness import admission, background, own_runs
from trellis.harness.automatic import JournalBackend
from trellis.harness.conversation import BACKGROUND
from trellis.harness.own_runs import LIST_RUNS, NO_RUNS, RUNS_TOOLS, runs_tools
from trellis.harness.runs import LocalRuns
from trellis.harness.tools import past_runs
from trellis.harness.tools.convert import text_of
from trellis.runs import RunSummary

USER = "ada"
AGENT = "desk"
NEW_CHAT = "chat-new"
#: What a run may say, and nothing else.
SHOWN = {
    "id",
    "read_at",
    "started",
    "chat",
    "status",
    "asked",
    "waiting_for",
    "ended",
    "worked",
    "error",
    "steps",
    "last_step",
    "last_active",
    "why",
    "schedule",
    "background_task",
    "this_chat",
    "warnings",
    "sub_agents",
    "answer",
    "steps_taken",
    "spent",
    "approvals",
}


class Lister:
    """A function target: in chat it calls ``list_runs`` with ``args`` and answers its result;
    it keeps the tools it was offered and the run's trajectory after the call."""

    def __init__(self, **args: Any) -> None:
        self.args = args
        self.toolboxes: list[set[str]] = []
        self.trajectory: list[Any] = []

    async def __call__(self, input: str, agent: Runtime) -> str:
        self.toolboxes.append(set(agent.toolbox))
        if LIST_RUNS not in agent.toolbox:
            return "no list_runs"
        said = text_of(await agent.tools.call(LIST_RUNS, **self.args))
        self.trajectory = list(agent.replay.journal.trajectory)
        return said


async def listed(h: Harness, target: Any, *, agent_id: str = AGENT, **run: Any) -> str:
    """What a run of ``agent_id`` (wrapped once, around ``target``) answers in a new chat."""
    agent = h.agents.get(agent_id) or h.wrap(target, id=agent_id)
    result = await agent.run("What is running right now?", user=USER, thread=NEW_CHAT, **run)
    assert result.status is RunStatus.SUCCESS, result.error
    return str(result.answer)


async def tenant(h: Harness) -> str:
    return await h._tenant()


async def test_a_run_of_the_chat_it_is_asked_in_is_marked_this_chat() -> None:
    """A run's ``chat`` is an id the model cannot place: a run of the chat ``list_runs`` is
    asked in is marked (``this_chat``), so "my previous workflow" is not taken for this chat's
    own earlier turn (F-68: Haiku named one, 30 November). A run of another chat is not."""
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        earlier = await started(h.runs, asked="earlier, in this chat", thread=NEW_CHAT, **scope)
        await h.runs.finish(earlier.run_id, RunStatus.SUCCESS, tenant=here)
        other = await started(h.runs, asked="the stock report", thread="chat-report", **scope)
        shown = json.loads(await listed(h, Lister()))
    by_id = {r["id"]: r for r in shown["runs"]}
    assert by_id[earlier.run_id].get("this_chat") is True, by_id
    assert "this_chat" not in by_id[other.run_id], by_id


async def test_a_new_chat_lists_the_users_runs_in_other_chats_with_their_facts_and_answers() -> (
    None
):
    async with Harness(config=Settings()) as h:
        made = await three(h.runs, tenant=await tenant(h), agent_id=AGENT, user=USER)
        answer = await listed(h, Lister())
    runs = json.loads(answer)["runs"]
    by_chat = {r["chat"]: r for r in runs}
    assert set(by_chat) == {WORKING[1], WAITING[1], DONE[1]}, runs
    assert all(set(r) <= SHOWN for r in runs), runs
    done = by_chat[DONE[1]]
    assert done | {"started": None, "ended": None} == {
        "id": made["done"].run_id,
        "started": None,
        "ended": None,
        "chat": DONE[1],
        "status": "done",
        "asked": DONE[0],
        "worked": "0 s",
        "answer": ANSWERED,  # memory is off: what it answered is the store's to say
        # where all it produced is read (``tools.past_runs``): an ended run's alone
        "read_at": past_runs.addresses(made["done"].run_id),
    }
    assert "read_at" not in by_chat[WORKING[1]] and "read_at" not in by_chat[WAITING[1]]
    assert done["ended"].endswith(" UTC"), done
    assert by_chat[WAITING[1]]["waiting_for"] == f"your approval of refund: {APPROVAL}"
    assert by_chat[WORKING[1]]["status"] == "running" and "ended" not in by_chat[WORKING[1]]
    assert [r["chat"] for r in runs] == [DONE[1], WAITING[1], WORKING[1]], "newest first"


async def test_the_reply_counts_the_open_runs_and_an_open_one_says_when_it_was_last_active() -> (
    None
):
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        made = await three(h.runs, tenant=here, agent_id=AGENT, user=USER)
        await started(
            h.runs, tenant=here, agent_id=AGENT, user=USER, asked="Second job", thread="chat-2"
        )
        said = json.loads(await listed(h, Lister()))
    assert said["open"] == "2 running, 1 waiting", said
    by_id = {r["id"]: r for r in said["runs"]}
    working, done = by_id[made["working"].run_id], by_id[made["done"].run_id]
    assert working["last_active"].endswith(" UTC") and "last_active" not in done, said


async def test_with_none_open_the_count_says_so() -> None:
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        run = await started(
            h.runs, tenant=here, agent_id=AGENT, user=USER, asked=DONE[0], thread=DONE[1]
        )
        await h.runs.finish(run.run_id, RunStatus.SUCCESS, tenant=here)
        said = json.loads(await listed(h, Lister()))
    assert said["open"] == own_runs.NONE_OPEN == "nothing running or waiting", said


async def asked_in(h: Harness, monkeypatch: pytest.MonkeyPatch, thread: str = NEW_CHAT) -> Any:
    """A stand-in run of ``AGENT`` for ``USER`` in ``thread`` that ``list_runs`` reads as the
    asking run, on ``h``'s store."""
    runtime = SimpleNamespace(
        agent=SimpleNamespace(
            harness=h, id=AGENT, background_agents=[], adapter=SimpleNamespace(fixed_tools=False)
        ),
        tenant=await tenant(h),
        user=USER,
        run_id="asking",
        thread=thread,
        frontend=None,
        scheduled=None,
    )
    monkeypatch.setattr(own_runs, "current", lambda: runtime)
    return runtime


async def test_an_ended_run_says_its_answer_steps_spend_and_approvals_from_the_store_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory is off: "did my refund go through, what did it say, what did it cost, who
    approved it?" is answered from the run store alone — the start of the run's answer, what
    it was asked, its steps in order and how each ended, its tokens and cost (its log's
    ``RUN_FINISHED``) and each approval: its decision, who and when (the store's answered
    interrupts). The log is read once, bounded, for an ended run only."""
    from tests.support.chat_model import KeyedChatModel
    from tests.support.runlog import LoggedRuns

    @tool(side_effects="irreversible")
    def refund(order: str) -> str:
        """Refund an order."""
        return f"refunded {order}"

    asked = "Please refund order 1001 for the customer who sent it back."
    answer = "Refunded 1001: case closed with RC-7055."
    model = KeyedChatModel(turns=[("refund", {"order": "1001"}), answer], spends=(1000, 50))
    runs = LoggedRuns()
    read: list[str] = []
    streamed = runs.stream_events

    async def counted(run_id: str, **kw: Any) -> AsyncIterator[Any]:
        read.append(run_id)
        async for entry in streamed(run_id, **kw):
            yield entry

    async with Harness(config=Settings(), runs=runs) as h:
        agent = arm(h.wrap(ReAct("You refund.", model), id=AGENT), [refund])
        paused = await agent.run(asked, user=USER, thread="chat-refund")
        assert paused.interrupt is not None, paused.error
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS, done.error
        monkeypatch.setattr(runs, "stream_events", counted)
        await asked_in(h, monkeypatch)
        said = await own_runs._list_runs({})
    [shown] = said["runs"]
    assert set(shown) <= SHOWN, shown
    assert (shown["asked"], shown["answer"]) == (asked, answer), shown
    assert shown["steps_taken"] == ["refund: ok"], shown
    # two model calls of 1,000 tokens in and 50 out, the first not made again on the resume
    assert shown["spent"] == {"tokens": 2_100, "cost_usd": 0.0}, shown
    [approval] = shown["approvals"]
    assert approval | {"at": None} == {"tool": "refund", "decision": "approved", "by": USER,
                                       "at": None}, approval  # fmt: skip
    assert approval["at"].endswith(" UTC") and approval["at"].count(":") == 2, approval
    assert read == [done.run_id], read  # its log, read once


async def test_a_long_runs_log_is_read_only_as_far_as_its_bound_and_says_what_was_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run of many steps: its log is read once, never past ``EVENTS_READ`` events, and what
    that leaves out is said, not guessed — the steps past the read end with ``LOG_CUT`` and no
    spend is said (its ``RUN_FINISHED`` was not read); read whole, at most ``STEPS_SAID``
    steps are said, then ``LOG_CUT``."""
    from tests.support.chat_model import KeyedChatModel
    from tests.support.runlog import LoggedRuns

    @tool(side_effects="read")
    def stock(sku: str) -> str:
        """Units of a SKU in stock."""
        return f"{sku}: 3"

    calls = [("stock", {"sku": f"SKU-{n}"}) for n in range(3)]
    model = KeyedChatModel(turns=[*calls, "Three SKUs read."], spends=(10, 1))
    runs = LoggedRuns()
    taken: list[int] = []
    streamed = runs.stream_events

    async def counted(run_id: str, **kw: Any) -> AsyncIterator[Any]:
        async for entry in streamed(run_id, **kw):
            taken.append(entry.position)
            yield entry

    async with Harness(config=Settings(), runs=runs) as h:
        agent = arm(h.wrap(ReAct("You read stock.", model), id=AGENT), [stock])
        done = await agent.run("Read three SKUs", user=USER, thread="chat-stock")
        assert done.status is RunStatus.SUCCESS, done.error
        assert len(runs.logs[done.run_id]) > 8, "a log longer than the bound below"
        monkeypatch.setattr(runs, "stream_events", counted)
        await asked_in(h, monkeypatch)
        monkeypatch.setattr(own_runs, "EVENTS_READ", 8)
        [cut] = (await own_runs._list_runs({}))["runs"]
        assert taken == list(range(1, 9)), taken  # once, from the start, 8 events
        monkeypatch.setattr(own_runs, "EVENTS_READ", 500)
        monkeypatch.setattr(own_runs, "STEPS_SAID", 2)
        [whole] = (await own_runs._list_runs({}))["runs"]
    assert cut["steps_taken"][-1] == own_runs.LOG_CUT and "spent" not in cut, cut
    assert whole["steps_taken"] == ["stock: ok", "stock: ok", own_runs.LOG_CUT], whole
    assert whole["spent"]["tokens"] == 4 * 11, whole  # four model calls of 10 in and 1 out


async def test_the_runs_a_schedule_fired_are_listed_by_that_schedule_newest_first() -> None:
    """ "Show the last 5 times my report ran": ``list_runs(schedule=)`` lists only the runs that
    schedule fired (their metadata names it), newest started first, each saying its schedule,
    from the runs themselves (no history copied into the schedule). Another user's schedule,
    or one that does not exist, is said not to be theirs, and nothing of it is read."""
    from trellis.contracts import ScheduleSpec
    from trellis.harness.own_runs import SCHEDULE_ID, SCHEDULE_NAME

    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}

        async def schedule(name: str, hour: int, user: str = USER) -> str:
            spec = ScheduleSpec(tenant_id=here, agent_id=AGENT, name=name, cadence=f"0 {hour} * * 1",
                                on_behalf_of=user, metadata={"thread_id": "chat-sales"})  # fmt: skip
            return (await h.runs.schedules.create(spec)).schedule_id

        sales, stock = await schedule("sales", 8), await schedule("stock", 9)
        bobs = await schedule("bob's", 10, user="bob")
        for n, sid in enumerate([sales, stock, sales, sales]):
            fired = {SCHEDULE_ID: sid, SCHEDULE_NAME: "sales" if sid == sales else "stock"}
            run = await started(h.runs, asked=f"fire {n}", thread="chat-sales", metadata=fired,
                                **scope)  # fmt: skip
            await h.runs.finish(run.run_id, RunStatus.SUCCESS, output=f"report {n}", tenant=here)
        await started(h.runs, asked="by hand", thread="chat-sales", **scope)
        lister = Lister(schedule=sales)
        said = json.loads(await listed(h, lister))
        lister.args = {"schedule": bobs}
        refused = await listed(h, lister)
    assert [(r["asked"], r["answer"]) for r in said["runs"]] == [
        ("fire 3", "report 3"),
        ("fire 2", "report 2"),
        ("fire 0", "report 0"),
    ], said
    assert {r["schedule"] for r in said["runs"]} == {f"sales ({sales})"}, said
    assert refused == own_runs.NO_SCHEDULE.format(id=bobs), refused


async def test_a_run_says_its_schedule_and_why_it_was_cancelled_when_recorded() -> None:
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        made = await three(h.runs, tenant=here, agent_id=AGENT, user=USER)
        fired = await h.runs.start(
            RunStart(
                tenant_id=here,
                agent_id=AGENT,
                on_behalf_of=USER,
                thread_id="chat-stock",
                input="Scheduled task: check stock",
                metadata={"schedule_id": "sch_1", "schedule_name": "weekly stock check"},
            )
        )
        waiting = made["waiting"]
        assert waiting.awaiting is not None
        await h.runs.resume(
            InterruptResolution(
                interrupt_id=waiting.awaiting.interrupt_id,
                run_id=waiting.run_id,
                decision=InterruptDecision.APPROVE,
                reviewer=USER,
            ),
            tenant=here,
        )
        asks = await started(
            h.runs, tenant=here, agent_id=AGENT, user=USER, asked="Ask me", thread="chat-ask"
        )
        await h.runs.pause(
            waiting.awaiting.model_copy(update={"run_id": asks.run_id, "interrupt_id": "int_x"})
        )
        await h.runs.resume(
            InterruptResolution(
                interrupt_id="int_x",
                run_id=asks.run_id,
                decision=InterruptDecision.CANCEL,
                reviewer=USER,
                comment="not today",
            ),
            tenant=here,
        )
        plain = await started(
            h.runs, tenant=here, agent_id=AGENT, user=USER, asked="Plain", thread="chat-plain"
        )
        await h.runs.cancel(plain.run_id, reason="interrupted by a newer message", tenant=here)
        approved = await started(
            h.runs, tenant=here, agent_id=AGENT, user=USER, asked="Approved", thread="chat-ok"
        )
        await h.runs.pause(
            waiting.awaiting.model_copy(update={"run_id": approved.run_id, "interrupt_id": "int_y"})
        )
        await h.runs.resume(
            InterruptResolution(
                interrupt_id="int_y",
                run_id=approved.run_id,
                decision=InterruptDecision.APPROVE,
                reviewer=USER,
            ),
            tenant=here,
        )
        await h.runs.cancel(approved.run_id, tenant=here)  # later, not at its question
        resumed = await h.runs.get(waiting.run_id, tenant=here)
        said = json.loads(await listed(h, Lister()))
    by_id = {r["id"]: r for r in said["runs"]}
    assert by_id[fired.run_id]["schedule"] == "weekly stock check (sch_1)", by_id
    assert "schedule" not in by_id[waiting.run_id], by_id
    # its record counts the resume after the approval as an attempt, as it would a restart:
    # not told apart, so not said ("its first attempt failed" was answered of it)
    assert resumed is not None and resumed.attempt == 2, resumed
    assert all("attempt" not in r for r in said["runs"]), said
    assert by_id[asks.run_id]["why"] == "ada cancelled it when asked: not today", by_id
    # a reason the record does not hold (the store's own, beside it) is not said
    for other in (plain, approved):
        assert by_id[other.run_id]["status"] == "cancelled" and "why" not in by_id[other.run_id]


async def test_each_way_a_run_ended_is_said_in_plain_words_with_why_it_failed() -> None:
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        ended = {
            "Cut short": (RunStatus.PARTIAL, None),
            "Export it": (RunStatus.ERROR, "the export broke"),
            "Slow one": (RunStatus.TIMEOUT, "past its 60 s"),
        }
        for asked, (status, why) in ended.items():
            run = await started(h.runs, asked=asked, thread=f"chat-{asked}", **scope)
            error = AgentError(category=ErrorCategory.TOOL, code="X", message=why) if why else None
            await h.runs.finish(
                run.run_id, status, output="secret output", error=error, tenant=here
            )
        stop = await started(h.runs, asked="Stop me", thread="chat-stop", **scope)
        await h.runs.cancel(stop.run_id, reason="no longer needed", tenant=here)
        answer = await listed(h, Lister())
    shown = {r["asked"]: r for r in json.loads(answer)["runs"]}
    # each ended run's answer, as its record keeps it (memory off: the store's to say)
    assert {shown[a].get("answer") for a in ("Cut short", "Export it", "Slow one")} == {
        "secret output"
    }, shown
    assert "answer" not in shown["Stop me"], shown  # it ended with no output
    assert shown["Cut short"]["status"] == "done, cut short at a limit"
    assert (shown["Export it"]["status"], shown["Export it"]["error"]) == (
        "failed",
        "the export broke",
    )
    assert (shown["Slow one"]["status"], shown["Slow one"]["error"]) == (
        "ran out of time",
        "past its 60 s",
    )
    assert shown["Stop me"]["status"] == "cancelled" and "error" not in shown["Stop me"]


async def test_react_with_a_deep_agents_capability_lists_them_too() -> None:
    async with Harness(config=Settings()) as h:
        await three(h.runs, tenant=await tenant(h), agent_id=AGENT, user=USER)
        graph = ReAct(
            system_prompt="s", model=PlannedChat([(LIST_RUNS, {})]), backend=JournalBackend()
        )
        answer = await listed(h, graph)
    for asked, chat in (WORKING, WAITING, DONE):
        assert asked in answer and chat in answer, answer
    assert APPROVAL in answer and '"done"' in answer, answer
    assert ANSWERED in answer, answer  # the done run's answer, from the store


async def test_another_users_another_agents_another_tenants_and_a_childs_runs_are_never_listed() -> (
    None
):
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        others = (
            {"tenant": here, "agent_id": AGENT, "user": "bob", "asked": "bob's own"},
            {"tenant": here, "agent_id": "other-agent", "user": USER, "asked": "another agent's"},
            {"tenant": "elsewhere", "agent_id": AGENT, "user": USER, "asked": "another tenant's"},
        )
        for n, other in enumerate(others):
            run = await started(h.runs, thread=f"chat-{n}", **other)
            await h.runs.finish(run.run_id, RunStatus.SUCCESS, tenant=other["tenant"])
        parent = await started(
            h.runs, tenant=here, agent_id=AGENT, user=USER, asked="the parent", thread="chat-p"
        )
        await started(
            h.runs,
            tenant=here,
            agent_id=AGENT,
            user=USER,
            asked="a child's",
            thread="chat-c",
            parent_run_id=parent.run_id,
        )
        answer = await listed(h, Lister())
    shown = json.loads(answer)["runs"]
    assert [r["asked"] for r in shown] == ["the parent"], shown


async def test_with_none_it_says_so_and_never_lists_the_asking_run() -> None:
    lister = Lister()
    async with Harness(config=Settings()) as h:
        assert await listed(h, lister) == NO_RUNS == "You have no runs here."
        lister.args = {"status": "cancelled"}
        assert await listed(h, lister) == "You have no cancelled runs."


async def test_a_skill_no_run_recorded_says_so_not_that_the_user_has_no_runs() -> None:
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        done = await started(h.runs, asked="The weekly figures", thread="chat-w", **scope)
        await h.runs.finish(done.run_id, RunStatus.SUCCESS, tenant=here)
        said = await listed(h, Lister(skill="weekly figures", status="done"))
    assert said == (
        "No done run of yours recorded using the skill weekly figures: called without skill, "
        "list_runs lists your runs."
    )


async def test_a_status_narrows_the_list() -> None:
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        await three(h.runs, **scope)
        failed = await started(h.runs, asked="Export it", thread="chat-x", **scope)
        error = AgentError(category=ErrorCategory.TOOL, code="BOOM", message="the export broke")
        await h.runs.finish(failed.run_id, RunStatus.ERROR, error=error, tenant=here)
        stopped = await started(h.runs, asked="Stop me", thread="chat-y", **scope)
        await h.runs.cancel(stopped.run_id, reason="no longer needed", tenant=here)
        lister, said = Lister(), {}
        for name in ("running", "waiting", "done", "failed", "cancelled"):
            lister.args = {"status": name}
            said[name] = json.loads(await listed(h, lister))
        lister.args = {"status": "stuck"}
        refused = await listed(h, lister)
    chats = {name: [r["chat"] for r in got["runs"]] for name, got in said.items()}
    assert chats["running"] == [WORKING[1]], chats
    assert chats["waiting"] == [WAITING[1]], chats
    # done: this call's earlier asking runs too, ended well
    assert DONE[1] in chats["done"] and set(chats["done"]) <= {DONE[1], NEW_CHAT}, chats
    assert chats["failed"] == ["chat-x"] and chats["cancelled"] == ["chat-y"], chats
    assert refused == "status is one of running, waiting, done, failed, cancelled, not 'stuck'."


async def test_the_page_is_the_newest_started_said_so_even_when_older_runs_ended_later() -> None:
    """Asked "which workflow did I run last?": the margin report started last but ended before ten
    runs started earlier. The page is the newest started, says that order, and the runs it
    leaves out are older — with no status and with one. The model cannot shorten the page."""
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        earlier = [
            await started(h.runs, asked=f"Workflow {n}", thread=f"chat-{n}", **scope)
            for n in range(own_runs.PAGE)
        ]
        margin = await started(h.runs, asked="Margin report", thread="chat-margin", **scope)
        await h.runs.finish(margin.run_id, RunStatus.PARTIAL, tenant=here)
        for run in earlier:
            await h.runs.finish(run.run_id, RunStatus.SUCCESS, tenant=here)
        lister = Lister()
        everything = json.loads(await listed(h, lister))
        lister.args = {"status": "done"}
        done = json.loads(await listed(h, lister))
    newest = ["Margin report", *(f"Workflow {n}" for n in reversed(range(own_runs.PAGE)))]
    assert [r["asked"] for r in everything["runs"]] == newest[: own_runs.PAGE], everything
    # the first call's own run, ended well, started after them all
    assert [r["asked"] for r in done["runs"]] == [
        "What is running right now?",
        *newest[: own_runs.PAGE - 1],
    ], done
    for said, what in ((everything, "ended"), (done, "done")):
        assert (said["order"], said["more"]) == (own_runs.ORDER, own_runs.MORE.format(what=what))
    schema = own_runs.SPEC.input_schema
    assert schema is not None and set(schema["properties"]) == {
        "status",
        "schedule",
        "since",
        "until",
        "this_chat",
        "skill",
        "page",
        "oldest_first",
    }


async def test_a_run_still_running_is_on_the_page_beside_the_newest_ended_in_start_order() -> None:
    """Asked "what is running right now?" with no status: a run started long ago and still at
    work is on the page though twelve newer runs ended; the newest ended fill the rest, and the
    page is in start order, the old run last. ``more`` says only older ended runs are left
    out."""
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        await started(h.runs, asked="Old import", thread="chat-old", **scope)
        for n in range(12):
            run = await started(h.runs, asked=f"Quick {n}", thread=f"chat-{n}", **scope)
            await h.runs.finish(run.run_id, RunStatus.SUCCESS, tenant=here)
        said = json.loads(await listed(h, Lister()))
    asked = [r["asked"] for r in said["runs"]]
    assert asked == [*(f"Quick {n}" for n in range(11, 2, -1)), "Old import"], said
    assert said["runs"][-1]["status"] == "running" and said["open"] == "1 running", said
    assert said["more"] == own_runs.MORE.format(what="ended"), said


async def test_more_open_runs_than_a_page_are_the_newest_started_and_said_not_all() -> None:
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        for n in range(own_runs.PAGE + 2):
            await started(h.runs, asked=f"Stuck {n}", thread=f"chat-{n}", **scope)
        said = json.loads(await listed(h, Lister()))
    asked = [r["asked"] for r in said["runs"]]
    assert asked == [f"Stuck {n}" for n in range(own_runs.PAGE + 1, 1, -1)], said
    assert said["open"] == f"{own_runs.PAGE + 2} running", said
    assert said["more"] == own_runs.MORE_OPEN.format(page=own_runs.PAGE), said


async def test_open_runs_that_just_fill_the_page_say_ended_ones_are_not_listed() -> None:
    """Exactly a page of open runs, and one run that ended: the page is the open ones, no ended
    run is read, and ``more`` says so — a page of open runs alone must not read as "nothing of
    yours has ended"."""
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        report = await started(h.runs, asked="Margin report", thread="chat-margin", **scope)
        await h.runs.finish(report.run_id, RunStatus.SUCCESS, tenant=here)
        for n in range(own_runs.PAGE):
            await started(h.runs, asked=f"Stuck {n}", thread=f"chat-{n}", **scope)
        said = json.loads(await listed(h, Lister()))
    asked = [r["asked"] for r in said["runs"]]
    assert asked == [f"Stuck {n}" for n in range(own_runs.PAGE - 1, -1, -1)], said
    assert said["open"] == f"{own_runs.PAGE} running", said
    assert said["more"] == own_runs.MORE_OPEN.format(page=own_runs.PAGE), said


async def test_a_queued_run_says_it_is_queued() -> None:
    async with Harness(config=Settings()) as h:
        agent = h.wrap(Lister(), id=AGENT)
        queued = await agent.start("Count the stock later", user=USER, thread="chat-q")
        result = await agent.run("What is running?", user=USER, thread=NEW_CHAT)
    shown = json.loads(str(result.answer))["runs"]
    assert [(r["chat"], r["status"]) for r in shown] == [("chat-q", "queued")], shown
    assert queued.id == shown[0]["id"]


async def test_a_question_waiting_is_said_as_the_users_answer() -> None:
    async with Harness(config=Settings()) as h:

        async def target(input: str, runtime: Runtime) -> str:
            if input.startswith("Which"):
                return str(await runtime.ask("Which warehouse, north or south?"))
            return text_of(await runtime.tools.call(LIST_RUNS))

        agent = h.wrap(target, id=AGENT)
        paused = await agent.run("Which warehouse?", user=USER, thread="chat-w")
        assert paused.status is RunStatus.PAUSED
        result = await agent.run("What waits on me?", user=USER, thread=NEW_CHAT)
    [shown] = json.loads(str(result.answer))["runs"]
    assert shown["waiting_for"] == "your answer: Which warehouse, north or south?", shown


async def test_a_run_at_work_here_says_its_steps_so_far() -> None:
    @tool(side_effects="read")
    def stock(sku: str) -> int:
        """Units of a SKU.

        Args:
            sku: The SKU.
        """
        return 7

    async with Harness(config=Settings()) as h:
        busy, idle, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def target(input: str, runtime: Runtime) -> str:
            if input.startswith("Rebuild"):
                await runtime.tools.call("stock", sku="A-1")
                busy.set()
            elif input.startswith("Wait"):
                idle.set()  # at work, no step yet
            else:
                return text_of(await runtime.tools.call(LIST_RUNS))
            await release.wait()
            return "ended"

        agent = arm(h.wrap(target, id=AGENT), [stock])
        working = [
            asyncio.create_task(agent.run(WORKING[0], user=USER, thread=WORKING[1])),
            asyncio.create_task(agent.run("Wait for the feed", user=USER, thread="chat-feed")),
        ]
        await busy.wait()
        await idle.wait()
        result = await agent.run("How far along is it?", user=USER, thread=NEW_CHAT)
        release.set()
        assert all(r.status is RunStatus.SUCCESS for r in await asyncio.gather(*working))
    shown = {r["chat"]: r for r in json.loads(str(result.answer))["runs"]}
    rebuilding, waiting = shown[WORKING[1]], shown["chat-feed"]
    assert (rebuilding["status"], rebuilding["steps"], rebuilding["last_step"]) == (
        "running",
        1,
        "stock",
    ), rebuilding
    assert waiting["steps"] == 0 and "last_step" not in waiting, waiting


async def test_a_run_whose_sub_agent_is_at_work_says_the_sub_agents_steps_and_warnings() -> None:
    """A run at work here whose sub-agent works inside its call says, beside its own steps, the
    sub-agent's run at work inside it: its agent, its steps so far, its last step and what it
    warned of (a stall: the same call a third time in a row) — never what it was asked nor what
    it found (F-61: such a run said only its own one step)."""

    @tool(side_effects="read")
    def stock(sku: str) -> int:
        """Units of a SKU.

        Args:
            sku: The SKU.
        """
        return 7

    brief, found = "BRIEF-ON-STOCK", "FOUND-SEVEN-UNITS"
    async with Harness(config=Settings()) as h:
        busy, release = asyncio.Event(), asyncio.Event()

        async def researcher(input: str, runtime: Runtime) -> str:
            for _ in range(3):  # the third is the same call a third time in a row: a stall
                await runtime.tools.call("stock", sku="A-1")
            busy.set()
            await release.wait()
            return found

        research = arm(h.wrap(researcher, id="research"), [stock])

        async def target(input: str, runtime: Runtime) -> str:
            if input.startswith("Rebuild"):
                await runtime.tools.call("stock", sku="B-2")
                return text_of(await runtime.tools.call("research", message=brief))
            return text_of(await runtime.tools.call(LIST_RUNS))

        agent = arm(h.wrap(target, id=AGENT), [stock, research])
        working = asyncio.create_task(agent.run(WORKING[0], user=USER, thread=WORKING[1]))
        await busy.wait()
        result = await agent.run("How far along is it?", user=USER, thread=NEW_CHAT)
        release.set()
        assert (await working).status is RunStatus.SUCCESS
    text = str(result.answer)
    [shown] = json.loads(text)["runs"]
    assert brief not in text and found not in text, text
    assert set(shown) <= SHOWN and "warnings" not in shown, shown
    assert (shown["steps"], shown["last_step"]) == (1, "stock"), shown
    assert shown["sub_agents"] == [
        {
            "agent": "research",
            "steps": 3,  # the stalled call, refused, a step on its record (``bridge.REFUSED``)
            "last_step": "stock",
            "warnings": ["stopped stock: the same call 3 times in a row (a stall)"],
        }
    ], shown


async def test_the_call_is_a_governed_read_journaled_as_a_step_with_no_approval() -> None:
    lister = Lister()
    async with Harness(config=Settings()) as h:
        await three(h.runs, tenant=await tenant(h), agent_id=AGENT, user=USER)
        agent = h.wrap(lister, id=AGENT)
        events = [e async for e in agent.stream("What is running?", user=USER, thread=NEW_CHAT)]
        decision = await h._governance(await tenant(h)).check(
            LIST_RUNS, {}, side_effects="read", agent_id=AGENT
        )
    [spec] = [t.spec for t in runs_tools()]
    assert spec.side_effects == "read" and not decision.asks
    started_ = [e for e in events if e.type is RunEventType.TOOL_CALL_START]
    assert [e.data["tool"] for e in started_] == [LIST_RUNS], started_
    assert not [e for e in events if e.type is RunEventType.INTERRUPT]
    [(call, outcome)] = lister.trajectory
    assert call.tool == LIST_RUNS and outcome.status is ToolStatus.OK


async def test_offered_with_the_schedule_tools_and_off_with_them() -> None:
    lister = Lister()
    async with Harness(config=Settings()) as h:
        assert isinstance(h.runs, LocalRuns)
        await listed(h, lister)
        await listed(h, lister, agent_id="off", without=["runs"])
        off_lister = Lister()
        await h.wrap(off_lister, id="wrapped-off", without=["runs"]).run("hi", user=USER)
        handed = {t.name for t in await h.harness_tools()}
    assert set(RUNS_TOOLS) <= lister.toolboxes[0]
    assert LIST_RUNS not in lister.toolboxes[1]
    assert LIST_RUNS not in off_lister.toolboxes[0]
    assert LIST_RUNS in handed


async def test_a_run_a_chat_schedule_fired_is_not_offered_it() -> None:
    from tests.integration.test_schedules import Chat, fire, said

    chat = Chat()
    async with Harness(config=Settings()) as h:
        agent = h.wrap(chat, id=AGENT)
        made = await said(agent, chat, USER, ("schedule_task", {"task": "t", "when": "0 9 * * *"}))
        schedule_id = made.split()[1].rstrip(":")
        chat.fired.append("report")
        await fire(h, agent, schedule_id)
    assert LIST_RUNS in chat.toolboxes[0] and LIST_RUNS not in chat.toolboxes[-1]


async def test_another_users_runs_are_not_read_and_the_users_older_run_is_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The listing asks the store for the user's own runs: another user's runs of the agent,
    however many and however new, are never read, so the user's run older than all of them is
    listed. The call still reads at most LOOKED x LOOK_PAGES of the user's own, and says when an
    older one of theirs may not be listed."""
    monkeypatch.setattr(own_runs, "LOOKED", 2)
    monkeypatch.setattr(own_runs, "LOOK_PAGES", 2)
    lister = Lister()
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT}
        oldest = await started(h.runs, user=USER, asked="my oldest", thread="chat-old", **scope)
        bobs: set[str] = set()
        for n in range(5):
            bob = await started(h.runs, user="bob", asked=f"bob {n}", thread=f"chat-b{n}", **scope)
            bobs.add(bob.run_id)
        store = h.runs
        reads: list[str] = []
        get = store.get

        async def counted(run_id: str, **kw: Any) -> Any:
            reads.append(run_id)
            return await get(run_id, **kw)

        monkeypatch.setattr(store, "get", counted)
        first = json.loads(await listed(h, lister))
        assert not bobs & set(reads), reads
        seeded = {oldest.run_id} | bobs
        for n in range(3):
            mine = await started(h.runs, user=USER, asked=f"mine {n}", thread=f"chat-m{n}", **scope)
            await h.runs.finish(mine.run_id, RunStatus.SUCCESS, tenant=here)
            seeded.add(mine.run_id)
        reads.clear()
        shown = json.loads(await listed(h, lister))
    assert [r["asked"] for r in first["runs"]] == ["my oldest"] and "more" not in first, first
    looked = own_runs.LOOKED_SAID.format(count=4)
    among = [r for r in reads if r in seeded]  # (the harness reads the asking run itself)
    assert len(among) == len(set(among)) == 4 and not bobs & set(among), among
    # the open one, then the newest ended until the reads are spent (the first call's own run,
    # older, left out), and the bound said
    asked = [r["asked"] for r in shown["runs"]]
    assert asked == ["mine 2", "mine 1", "mine 0", "my oldest"] and shown["more"] == looked


#: The agents a stand-in agent starts in the background, by how many it has.
HELPERS = [f"{AGENT}.helper-{n}" for n in range(2)]


class Counted:
    """A stand-in run store that counts what a call asks of it: each listing it starts, each
    page it starts reading, and each run read. It filters by agent and status, and by user and
    top level as agent-runs does — or, not ``honours``, ignores those two, as a store that does
    not know them would. Its runs, oldest first: ``ended`` ended ones (the user's, or another
    user's: ``whose``), ``others_open`` of another user's queued and as many running, ``open_``
    of the user's at work, ``failed`` of the user's failed, ``moved``: listed as running, ended
    by the time it is read; then the user's ``elsewhere`` runs of another agent,
    ``foreground`` calls of the agent's helpers (child runs of its turns), ``tasks`` the agent
    started in the background (done, on its first helper) and ``strangers``, background tasks
    of the same helper another agent started."""

    def __init__(
        self,
        *,
        ended: int,
        whose: str = USER,
        others_open: int = 0,
        open_: int = 0,
        failed: int = 0,
        moved: int = 0,
        elsewhere: int = 0,
        foreground: int = 0,
        tasks: int = 0,
        strangers: int = 0,
        honours: bool = True,
    ) -> None:
        start = datetime(2026, 11, 1, tzinfo=UTC)
        mine: dict[str, Any] = {"agent_id": AGENT, "user_id": USER}
        helper: dict[str, Any] = {"user_id": USER, "parent_run_id": "turn"}
        #: a task's run of the first helper, on a thread of its own (``background.start``)
        on_task: dict[str, Any] = {**helper, "agent_id": HELPERS[0], "thread_id": "task_1"}
        task: dict[str, Any] = {"name": "helper-0", "thread": "chat-0", "depth": 0}
        kinds: Sequence[tuple[RunStatus, RunStatus, dict[str, Any]]] = (
            [(RunStatus.SUCCESS, RunStatus.SUCCESS, {**mine, "user_id": whose})] * ended
            + [(RunStatus.QUEUED, RunStatus.QUEUED, {**mine, "user_id": "bob"})] * others_open
            + [(RunStatus.RUNNING, RunStatus.RUNNING, {**mine, "user_id": "bob"})] * others_open
            + [(RunStatus.ERROR, RunStatus.ERROR, mine)] * failed
            + [(RunStatus.RUNNING, RunStatus.RUNNING, mine)] * open_
            + [(RunStatus.SUCCESS, RunStatus.RUNNING, mine)] * moved
            + [(RunStatus.SUCCESS, RunStatus.SUCCESS, {**mine, "agent_id": "other"})] * elsewhere
            + [
                (RunStatus.SUCCESS, RunStatus.SUCCESS, {**helper, "agent_id": HELPERS[n % 2]})
                for n in range(foreground)
            ]
            + [
                (
                    RunStatus.SUCCESS,
                    RunStatus.SUCCESS,
                    {**on_task, "metadata": {BACKGROUND: who}},
                )
                for who in [{**task, "agent": AGENT}] * tasks
                + [{**task, "agent": "other"}] * strangers
            ]
        )
        #: each run's record and the status its own listing names it by
        self.runs: list[tuple[RunRecord, RunStatus]] = []
        for n, (status, listed, fields) in enumerate(kinds):
            at = start + timedelta(seconds=n)
            record = RunRecord(
                run_id=f"run-{n}",
                tenant_id="t",
                input=f"task {n}",
                status=status,
                worked_seconds=float(n % 200),
                created_at=at,
                updated_at=at,
                **{"thread_id": f"chat-{n}", **fields},
            )
            self.runs.append((record, listed))
        self.honours = honours
        self.listings = 0
        self.pages = 0
        self.reads = 0

    async def iterate(
        self,
        *,
        status: RunStatus | None,
        agent_id: str,
        limit: int,
        max_pages: int,
        user: str | None = None,
        top_level: bool = False,
        **_: Any,
    ) -> AsyncIterator[RunSummary]:
        self.listings += 1
        found = [
            (r, r.status if status is None else listed)
            for r, listed in reversed(self.runs)
            if status in (None, listed)
            and r.agent_id == agent_id
            and (not self.honours or user in (None, r.user_id))
            and not (self.honours and top_level and r.parent_run_id is not None)
        ][: limit * max_pages]
        if not found:
            self.pages += 1  # an empty page, asked for
        for n, (record, said) in enumerate(found):
            if n % limit == 0:
                self.pages += 1
            yield RunSummary(
                run_id=record.run_id,
                agent_id=agent_id,
                status=said,
                thread_id=record.thread_id,
                updated_at=record.updated_at,
            )

    async def get(self, run_id: str, **_: Any) -> RunRecord:
        self.reads += 1
        return next(r for r, _ in self.runs if r.run_id == run_id)


async def counted_call(
    monkeypatch: pytest.MonkeyPatch, counted: Counted, status: str | None, *, helpers: int = 0
) -> Any:
    """What ``list_runs`` says, asked in a stand-in run of an agent with ``helpers`` agents it
    starts in the background, on the store ``counted``."""
    runtime = SimpleNamespace(
        agent=SimpleNamespace(
            harness=SimpleNamespace(runs=counted, agents={}),  # no run at work here
            id=AGENT,
            background_agents=HELPERS[:helpers],
            adapter=SimpleNamespace(fixed_tools=False),
        ),
        tenant="t",
        user=USER,
        run_id="asking",
        thread="chat-asking",
        frontend=None,
        scheduled=None,
    )
    monkeypatch.setattr(own_runs, "current", lambda: runtime)
    return await own_runs._list_runs({"status": status} if status else {})


async def test_runs_started_in_the_same_minute_say_when_to_the_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a real model three workflows started in one minute all read "22:17": their order
    showed only in the list's place. Two runs a second apart say when each started and ended
    to the second, in the user's zone as the harness says a time (``snapshots.said_at``)."""
    said = await counted_call(monkeypatch, Counted(ended=2), None)
    assert [(r["started"], r["ended"]) for r in said["runs"]] == [
        ("Sun 2026-11-01 00:00:01 UTC", "Sun 2026-11-01 00:00:01 UTC"),
        ("Sun 2026-11-01 00:00:00 UTC", "Sun 2026-11-01 00:00:00 UTC"),
    ], said


#: (the store, the status asked) -> (pages, runs read, runs said, the bound said)
READS = [
    pytest.param({"ended": 5_000}, None, (4, 11, 10, False), id="none-open-5000-mine"),
    pytest.param({"ended": 5_000, "open_": 3}, None, (4, 11, 10, False), id="3-open-5000-mine"),
    # another user's runs are not listed, so none is read ...
    pytest.param(
        {"ended": 5_000, "whose": "bob"}, None, (4, 0, 0, False), id="none-open-5000-others"
    ),
    pytest.param(
        {"ended": 5_000, "whose": "bob", "open_": 3},
        None,
        (4, 3, 3, False),
        id="3-open-5000-others",
    ),
    # ... and from a store that lists them anyway, each is read and never said, at most 200
    pytest.param(
        {"ended": 5_000, "whose": "bob", "honours": False},
        None,
        (7, 200, 0, True),
        id="none-open-5000-others-unfiltered",
    ),
    pytest.param(
        {"ended": 5_000, "whose": "bob", "open_": 3, "honours": False},
        None,
        (7, 200, 3, True),
        id="3-open-5000-others-unfiltered",
    ),
    pytest.param({"ended": 5_000, "failed": 2}, "failed", (2, 2, 2, False), id="2-failed"),
    pytest.param({"ended": 0, "moved": 1}, None, (4, 1, 1, False), id="ended-while-listed"),
    # the bound is the call's: two open statuses full of another user's runs read 200 in all,
    # and once they are spent no other listing starts
    pytest.param(
        {"ended": 300, "whose": "bob", "others_open": 300, "honours": False},
        None,
        (4, 200, 0, True),
        id="two-open-statuses-of-others-unfiltered",
    ),
    pytest.param(
        {"ended": 300, "whose": "bob", "others_open": 300},
        None,
        (4, 0, 0, False),
        id="two-open-statuses-of-others",
    ),
    # the open runs fill the page: no ended listing is started, and "more" is said
    pytest.param({"ended": 5_000, "open_": 15}, None, (3, 15, 10, False), id="open-fill-page"),
]


@pytest.mark.parametrize(("store", "status", "expected"), READS)
async def test_reads_stay_bounded_open_runs_complete_then_the_newest_ended(
    monkeypatch: pytest.MonkeyPatch,
    store: dict[str, Any],
    status: str | None,
    expected: tuple[int, int, int, bool],
) -> None:
    """With no status: each open status listed whole, then one newest-first listing fills the
    page with ended runs, each read once (an open one is not read twice); with a status, only
    it. Only the user's runs are listed; each run read is checked to be theirs all the same. At
    most 200 runs read a call; a call that reached that says so."""
    counted = Counted(**store)
    said = await counted_call(monkeypatch, counted, status)
    shown = [] if isinstance(said, str) else said["runs"]
    bounded = own_runs.LOOKED_SAID.format(count=200) in json.dumps(said)
    assert (counted.pages, counted.reads, len(shown), bounded) == expected, said
    assert len({r["id"] for r in shown}) == len(shown), shown
    if status == "failed":
        assert {r["status"] for r in shown} == {"failed"}, shown
    if store.get("open_", 0) > own_runs.PAGE:
        assert isinstance(said, dict), said
        assert said["more"] == own_runs.MORE_OPEN.format(page=own_runs.PAGE), said


#: (the store, the agents the agent starts in the background) -> (listings, pages, runs read,
#: runs said, background tasks said)
CALLS = [
    pytest.param({"ended": 5}, 0, (4, 4, 5, 5, 0), id="no-helpers"),
    # a helper's calls in the foreground run on the chat's thread, a task on its own: listed,
    # never read, however many
    pytest.param(
        {"ended": 5, "foreground": 30, "tasks": 1}, 2, (12, 12, 6, 6, 1), id="2-helpers-30-calls"
    ),
    pytest.param(
        {"ended": 5, "foreground": 300, "tasks": 1}, 2, (12, 17, 6, 6, 1), id="2-helpers-300-calls"
    ),
    pytest.param({"ended": 5, "elsewhere": 300}, 2, (12, 12, 5, 5, 0), id="300-of-another-agent"),
    # a store that ignores the user filters: each read is checked, so another agent's task of
    # the same helper is never said
    pytest.param(
        {"ended": 0, "tasks": 1, "strangers": 2, "honours": False},
        1,
        (8, 8, 3, 1, 1),
        id="another-agents-tasks-unfiltered",
    ),
]


@pytest.mark.parametrize(("store", "helpers", "expected"), CALLS)
async def test_background_tasks_are_listed_per_helper_and_cost_nothing_without_one(
    monkeypatch: pytest.MonkeyPatch,
    store: dict[str, Any],
    helpers: int,
    expected: tuple[int, int, int, int, int],
) -> None:
    """The agent's background tasks, in any of the user's chats, are listed per agent it starts
    in the background (its runs of the user's): an agent with none lists nothing more; the
    user's runs of another agent are never listed or read; a helper's calls in the foreground
    (on the chat's thread: a task runs on its own) are never read, so however many there are
    the reads go to the tasks and the bound is not reached. A task is said as any run is, its
    name and that it is a background task with it, and nothing said in it."""
    counted = Counted(**store)
    said = await counted_call(monkeypatch, counted, None, helpers=helpers)
    shown = [] if isinstance(said, str) else said["runs"]
    tasks = [r for r in shown if "background_task" in r]
    found = (counted.listings, counted.pages, counted.reads, len(shown), len(tasks))
    assert found == expected, said
    assert own_runs.LOOKED_SAID.format(count=200) not in json.dumps(said), said
    assert all(set(r) <= SHOWN for r in shown), shown
    for task in tasks:
        assert (task["background_task"], task["chat"]) == ("helper-0", "chat-0"), task
        assert "asked" not in task, task  # what the agent asked of it: its arguments


async def test_a_background_task_started_in_another_chat_is_listed_with_what_it_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``ReAct`` started a sub-agent's task in the background in one chat; asked in another,
    ``list_runs`` lists it beside the turn that started it: how it stands, its chat, its name and
    that it is a background task, and once ended what it found (memory off: the store's record
    of its answer) — never what the agent asked of it (the agent wrote that)."""
    from langchain_core.messages import BaseMessage, ToolMessage

    from tests.integration.test_react_async_subagent import Model
    from tests.integration.test_react_background import chatted, until

    monkeypatch.setattr(admission, "ADMISSION", admission.Admission())
    monkeypatch.setattr(background, "idle", _busy)  # the outcome waits for chat-1's next turn
    brief, found = "BRIEF-ON-LIGHTHOUSES", "FOUND-SEVEN-LIGHTHOUSES"
    opened = asyncio.Event()

    async def researcher(input: str, agent: Runtime) -> str:
        """Research a topic in depth."""
        await opened.wait()
        return found

    def answers(messages: list[BaseMessage]) -> str:
        return str(next(m for m in reversed(messages) if isinstance(m, ToolMessage)).content)

    start = ("start_async_task", {"description": brief, "subagent_type": "research"})
    model = Model(turns=[start, "Started.", (LIST_RUNS, {}), answers, (LIST_RUNS, {}), answers])
    async with Harness(config=Settings()) as h:
        research = h.wrap(researcher, id="research")
        agent = h.wrap(ReAct("You help.", model, subagents=[research]), id=AGENT)
        first = await chatted(agent, "Look into lighthouses", thread="chat-1")
        running = json.loads(str((await chatted(agent, "Busy?", thread=NEW_CHAT)).answer))
        opened.set()
        [task] = [s async for s in h.runs.iterate(agent_id="research")]
        await until(lambda: _ended(h, task.run_id))
        done = json.loads(str((await chatted(agent, "Done?", thread="chat-3")).answer))
    for said in (running, done):
        assert brief not in json.dumps(said), said
        assert all(set(r) <= SHOWN for r in said["runs"]), said
    assert found not in json.dumps(running), running  # at work: nothing found yet
    [busy] = [r for r in running["runs"] if "background_task" in r]
    assert busy["id"] == task.run_id and busy["chat"] == "chat-1", busy
    assert (busy["background_task"], busy["status"]) == ("research", "running"), busy
    assert "asked" not in busy and "ended" not in busy, busy
    assert busy["steps"] == 0, busy  # at work here, its sub-agent's attempt: no step yet
    assert first.run_id in {r["id"] for r in running["runs"]}, running
    [ended] = [r for r in done["runs"] if "background_task" in r]
    assert (ended["id"], ended["status"]) == (task.run_id, "done") and "worked" in ended, ended
    assert ended["answer"] == found, ended


async def _busy(*args: Any, **kwargs: Any) -> bool:
    return False


async def _ended(h: Harness, run_id: str) -> bool:
    record = await h.runs.get(run_id)
    return record is not None and record.final
