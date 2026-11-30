"""``list_runs``: the user's runs of this agent in any of their chats, in any state, and how each
stands — queued, running, waiting and on what, done (or cut short at a limit), failed and why,
out of time, cancelled; when an ended one ended and how long it worked — read from the run
store, memory on or off, offered where the schedule tools are (off with them:
``without=["schedules"]``), a governed read. A run's own facts are the run store's; what was
said in a chat (an answer's text, any output) is memory's and is never given. Never another
user's, agent's, tenant's or a child's run."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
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
from trellis.harness import own_runs
from trellis.harness.automatic import JournalBackend
from trellis.harness.own_runs import LIST_RUNS, NO_RUNS, RUNS_TOOLS, runs_tools
from trellis.harness.runs import LocalRuns
from trellis.harness.tools.convert import text_of
from trellis.runs import RunSummary

USER = "ada"
AGENT = "desk"
NEW_CHAT = "chat-new"
#: What a run may say, and nothing else: never an answer or any output.
SHOWN = {
    "id",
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


async def test_a_new_chat_lists_the_users_runs_in_other_chats_with_their_facts_not_answers() -> (
    None
):
    async with Harness(config=Settings()) as h:
        made = await three(h.runs, tenant=await tenant(h), agent_id=AGENT, user=USER)
        answer = await listed(h, Lister())
    runs = json.loads(answer)["runs"]
    by_chat = {r["chat"]: r for r in runs}
    assert set(by_chat) == {WORKING[1], WAITING[1], DONE[1]}, runs
    assert ANSWERED not in answer, answer  # what was said is memory's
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
    }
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
    assert "secret output" not in answer, answer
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
    assert ANSWERED not in answer, answer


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
    assert schema is not None and set(schema["properties"]) == {"status"}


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
        await listed(h, lister, agent_id="off", without=["schedules"])
        off_lister = Lister()
        await h.wrap(off_lister, id="wrapped-off", without=["schedules"]).run("hi", user=USER)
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


async def test_a_call_reads_at_most_its_bound_of_runs_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each run listed is read to check whose it is: a call reads at most LOOKED x LOOK_PAGES,
    whoever's they are, lists no more than that, and says when an older run of the user's may
    not be listed."""
    monkeypatch.setattr(own_runs, "LOOKED", 2)
    monkeypatch.setattr(own_runs, "LOOK_PAGES", 2)
    lister = Lister()
    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT}
        oldest = await started(h.runs, user=USER, asked="my oldest", thread="chat-old", **scope)
        seeded = {oldest.run_id}
        for n in range(5):
            bob = await started(h.runs, user="bob", asked=f"bob {n}", thread=f"chat-b{n}", **scope)
            seeded.add(bob.run_id)
        store = h.runs
        reads: list[str] = []
        get = store.get

        async def counted(run_id: str, **kw: Any) -> Any:
            reads.append(run_id)
            return await get(run_id, **kw)

        monkeypatch.setattr(store, "get", counted)
        hidden = await listed(h, lister)
        among = [r for r in reads if r in seeded]
        await started(h.runs, user=USER, asked="my newest", thread="chat-new2", **scope)
        reads.clear()
        shown = json.loads(await listed(h, lister))
    looked = own_runs.LOOKED_SAID.format(count=4)
    assert hidden == f"{NO_RUNS} {looked}", hidden
    assert len(among) == len(set(among)) <= 4 and oldest.run_id not in among, among
    asked = [r["asked"] for r in shown["runs"]]  # and the first call's own run, ended
    assert asked == ["my newest", "What is running right now?"] and shown["more"] == looked


class Counted:
    """A stand-in run store that counts what a call asks of it: each listing page it starts
    reading, and each run read. Its runs, oldest first: ``ended`` ended ones (the user's, or
    another user's), ``others_open`` of another user's queued and as many running, ``open_`` of
    the user's at work, ``failed`` of the user's failed, and ``moved``: listed as running, ended
    by the time it is read."""

    def __init__(
        self,
        *,
        ended: int,
        whose: str = USER,
        others_open: int = 0,
        open_: int = 0,
        failed: int = 0,
        moved: int = 0,
    ) -> None:
        start = datetime(2026, 11, 1, tzinfo=UTC)
        kinds = (
            [(RunStatus.SUCCESS, whose, RunStatus.SUCCESS)] * ended
            + [(RunStatus.QUEUED, "bob", RunStatus.QUEUED)] * others_open
            + [(RunStatus.RUNNING, "bob", RunStatus.RUNNING)] * others_open
            + [(RunStatus.ERROR, USER, RunStatus.ERROR)] * failed
            + [(RunStatus.RUNNING, USER, RunStatus.RUNNING)] * open_
            + [(RunStatus.SUCCESS, USER, RunStatus.RUNNING)] * moved
        )
        #: each run's record and the status its own listing names it by
        self.runs: list[tuple[RunRecord, RunStatus]] = []
        for n, (status, user, listed) in enumerate(kinds):
            at = start + timedelta(seconds=n)
            record = RunRecord(
                run_id=f"run-{n}",
                tenant_id="t",
                agent_id=AGENT,
                user_id=user,
                thread_id=f"chat-{n}",
                input=f"task {n}",
                status=status,
                worked_seconds=float(n % 200),
                created_at=at,
                updated_at=at,
            )
            self.runs.append((record, listed))
        self.pages = 0
        self.reads = 0

    async def iterate(
        self, *, status: RunStatus | None, limit: int, max_pages: int, **_: Any
    ) -> AsyncIterator[RunSummary]:
        found = [
            (r, r.status if status is None else listed)
            for r, listed in reversed(self.runs)
            if status in (None, listed)
        ][: limit * max_pages]
        if not found:
            self.pages += 1  # an empty page, asked for
        for n, (record, said) in enumerate(found):
            if n % limit == 0:
                self.pages += 1
            yield RunSummary(
                run_id=record.run_id, agent_id=AGENT, status=said, updated_at=record.updated_at
            )

    async def get(self, run_id: str, **_: Any) -> RunRecord:
        self.reads += 1
        return next(r for r, _ in self.runs if r.run_id == run_id)


#: (the store, the status asked) -> (pages, runs read, runs said, the bound said)
READS = [
    pytest.param({"ended": 5_000}, None, (4, 11, 10, False), id="none-open-5000-mine"),
    pytest.param({"ended": 5_000, "open_": 3}, None, (4, 11, 10, False), id="3-open-5000-mine"),
    pytest.param(
        {"ended": 5_000, "whose": "bob"}, None, (7, 200, 0, True), id="none-open-5000-others"
    ),
    pytest.param(
        {"ended": 5_000, "whose": "bob", "open_": 3},
        None,
        (7, 200, 3, True),
        id="3-open-5000-others",
    ),
    pytest.param({"ended": 5_000, "failed": 2}, "failed", (2, 2, 2, False), id="2-failed"),
    pytest.param({"ended": 0, "moved": 1}, None, (4, 1, 1, False), id="ended-while-listed"),
    # the bound is the call's: two open statuses full of another user's runs read 200 in all,
    # and once they are spent no other listing starts
    pytest.param(
        {"ended": 300, "whose": "bob", "others_open": 300},
        None,
        (4, 200, 0, True),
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
    it. At most 200 runs read a call; a call that reached that says so."""
    counted = Counted(**store)
    runtime = SimpleNamespace(
        agent=SimpleNamespace(harness=SimpleNamespace(runs=counted), id=AGENT, running={}),
        tenant="t",
        user=USER,
        run_id="asking",
        frontend=None,
        scheduled=None,
    )
    monkeypatch.setattr(own_runs, "current", lambda: runtime)
    said = await own_runs._list_runs({"status": status} if status else {})
    shown = [] if isinstance(said, str) else said["runs"]
    bounded = own_runs.LOOKED_SAID.format(count=200) in json.dumps(said)
    assert (counted.pages, counted.reads, len(shown), bounded) == expected, said
    assert len({r["id"] for r in shown}) == len(shown), shown
    if status == "failed":
        assert {r["status"] for r in shown} == {"failed"}, shown
    if store.get("open_", 0) > own_runs.PAGE:
        assert isinstance(said, dict), said
        assert said["more"] == own_runs.MORE_OPEN.format(page=own_runs.PAGE), said
