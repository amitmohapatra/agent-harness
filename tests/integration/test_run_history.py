"""What earlier runs produced, read by a later run on every adapter, memory off
(``tools.past_runs``): a run of the user's, in this chat or another, is offered (``list_runs``,
and the readers with it), given each run's addresses, and reads at them its whole answer, its
steps (each one's kind, arguments, status, time), each result whole — small, large, a table —
and its files (a CSV, images); another user reads none of it, and what is not kept is said so.
Asserted on what each arm's model was actually sent (``_read``: its requests, a CLI's record),
never on what a model decides."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import pytest

from tests.integration.test_fired_runs_everywhere import _read
from tests.integration.test_schedules import fire
from tests.integration.test_weekly_skill_compare import (
    ARMS,
    DATA,
    PARAMS,
    WEEK1,
    WEEK2,
    fetch_figures,
    replan,
    total,
    wrapped,
)
from tests.support.arm import arm
from tests.support.planned import Call, PlannedChat
from tests.support.runlog import LoggedRuns
from trellis import Harness, ReAct, Settings, current, tool
from trellis import skills as sk
from trellis.contracts import RunRecord, RunStatus
from trellis.harness import own_runs, trail
from trellis.harness.conversation import BACKGROUND
from trellis.harness.runs import LocalRuns
from trellis.harness.tools import past_runs

#: A result past the large-result threshold (``tools.results.MAX_CHARS``): its every line.
BIG_LINES: Final = 3_000
PNG: Final = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@tool(side_effects="read")
def big_report() -> str:
    """The long report."""
    return "\n".join(
        f"line {n:05d} of the long report, padded to be long enough" for n in range(BIG_LINES)
    )


@tool(side_effects="read")
async def keep_files(name: str) -> str:
    """Keep the figures and two charts as files for the user.

    Args:
        name: The figures file's name.
    """
    runtime = current()
    assert runtime is not None
    await runtime.save_file(name, WEEK1.encode(), source="keep_files")
    for chart in ("north.png", "south.png"):
        await runtime.save_file(chart, PNG, source="keep_files", content_type="image/png")
    return "kept"


@pytest.fixture(autouse=True)
def figures() -> Iterator[None]:
    DATA["now"] = WEEK1
    yield
    DATA.clear()


def plain(sent: str) -> str:
    """What a model was sent, its JSON quoting undone: the text it read."""
    return sent.replace('\\"', '"').replace("\\n", "\n")


async def given(h: Harness, seen: list[Any], run_id: str) -> str:
    """What run ``run_id``'s model was given: every request it was sent — a CLI's (Claude
    Code's record holds what it was started with, not its tool results), with the results its
    calls of the harness's tools returned, as the run kept them."""
    sent = plain(_read(seen[0]))
    if not isinstance(seen[0], Path):
        return sent
    record = await h.runs.get(run_id)
    assert record is not None
    kept = await trail.read(h.runs.artifacts, record)
    assert kept is not None
    return "\n".join([sent, *(s.get("output", "") for s in kept["steps"])])


def settings(tmp: Path, **more: Any) -> Settings:
    return Settings(files_url=(tmp / "files").as_uri(), host_execution="allow", **more)


async def agent_of(
    h: Harness, name: str, tmp: Path, seen: list[Any], plan: list[Call]
) -> tuple[Any, Any]:
    tools = [fetch_figures, big_report, keep_files]
    target, given = await ARMS[name](h, tools, tmp, plan, seen=seen)
    return target, wrapped(h, target, given)


def reads(run: str) -> list[Call]:
    """A later run's reads of run ``run``'s every address."""
    at = f"{past_runs.PREFIX}/{run}"
    return [
        ("read_file", {"file_path": at}),
        ("read_file", {"file_path": f"{at}/answer"}),
        ("read_file", {"file_path": f"{at}/steps"}),
        ("read_file", {"file_path": f"{at}/results/1"}),
        ("read_file", {"file_path": f"{at}/results/2"}),
        ("read_file", {"file_path": f"{at}/results/2", "offset": BIG_LINES - 1}),
    ]


async def first_run(
    h: Harness, agent: Any, target: Any, seen: list[Any], plan: list[Call]
) -> RunRecord:
    replan(target, seen, plan, [("fetch_figures", {}), ("big_report", {}),
                                ("keep_files", {"name": "figures.csv"})], chat=False)  # fmt: skip
    done = await agent.run("the figures, please", user="ada", thread="first")
    assert done.status is RunStatus.SUCCESS, done.error
    record = await h.runs.get(done.run_id)
    assert record is not None
    return record


@pytest.mark.parametrize("name", PARAMS)
async def test_a_later_run_in_another_chat_is_given_everything_an_earlier_run_produced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    seen: list[Any] = []
    plan: list[Call] = []
    async with Harness(config=settings(tmp_path)) as h:
        target, agent = await agent_of(h, name, tmp_path, seen, plan)
        first = await first_run(h, agent, target, seen, plan)
        run = first.run_id
        before = 0 if isinstance(seen[0], Path) else len(plain(_read(seen[0])))
        [csv_file] = [f for f in (await h.files.files("default/ada")) if f[1] == "figures.csv"]
        path = f"/files/{csv_file[0].split('/', 2)[2]}/figures.csv"
        compare = "SELECT (SELECT sum(total) FROM result) - (SELECT sum(total) FROM t1) AS change"
        later = [
            ("list_runs", {}),
            *reads(run),
            ("read_file", {"file_path": path}),
            (
                "query_result",
                {"file_path": f"/runs/{run}/results/1", "sql": compare, "results": [path]},
            ),
        ]
        replan(target, seen, plan, later, chat=False)
        asked = await agent.run("what did my last run produce?", user="ada", thread="second")
        assert asked.status is RunStatus.SUCCESS, asked.error
        sent = (await given(h, seen, asked.run_id))[before:]  # the later run's requests alone
        # (d) another user, guessing the address: not kept, nothing of it
        replan(target, seen, plan, [("list_runs", {}), *reads(run)[:1]], chat=False)
        other = await agent.run("what did my last run produce?", user="bob", thread="second")
        assert other.status is RunStatus.SUCCESS, other.error
        theirs = await given(h, seen, other.run_id)
        if not isinstance(seen[0], Path):  # every request so far: bob's come after ada's
            theirs = theirs[before + len(sent) - 10 :]
    # (a) told it exists: list_runs offered, with the readers; (b) told how: its addresses
    assert "list_runs" in sent and f'"id": "{run}"' in sent
    if name == "graph":  # it binds no reader of the harness's: given no address it cannot read
        assert f"/runs/{run}" not in sent.split("by when each started")[1]
    else:
        assert f"/runs/{run}/answer" in sent and f"/runs/{run}/steps" in sent
    # (d) bob is told of no run of ada's, and reads none
    assert own_runs.NO_RUNS in theirs and f'"id": "{run}"' not in theirs
    assert "north,120" not in theirs
    if name == "graph":  # a graph built by hand binds only its own tools: no reader of ours
        return
    # bob was given no run's address: OpenAI Agents offers him no reader at all (``results.kept``)
    refused = "Tool 'read_file' not found" if name == "openai_agents" else past_runs.NOT_KEPT
    assert refused.format(run=run) in theirs
    assert "read_file" in sent and "query_result" in sent
    # (c) really there: the manifest, the answer whole, the steps with their arguments and
    # kinds, a small result, a large one, a file kept, the images listed, a table compared
    assert "by a message in a chat" in sent and "Skills it used" in sent
    assert f"1  {first.output}" in sent
    assert "fetch_figures [agent's own] ok" in sent and '{"name": "figures.csv"}' in sent
    assert "north,120" in sent  # the small result, and the file
    assert "line 00000 of the long report" in sent  # the large result, read from its start
    assert f"line {BIG_LINES - 1:05d} of the long report" in sent  # and whole: its last line
    assert f"{run}/north.png: a file it kept (image/png" in sent
    assert f"{run}/south.png: a file it kept (image/png" in sent
    assert "change\n0" in sent  # the run's table less the file's: one query over both


async def test_what_is_not_kept_is_said_so(tmp_path: Path) -> None:
    """(e) A run that was never there, a result past the history budget, a run whose record
    outlived what it kept, and a step it never took: each said plainly, nothing made up."""
    seen: list[Any] = []
    plan: list[Call] = []
    async with Harness(config=settings(tmp_path, history_chars=20_000)) as h:
        target, agent = await agent_of(h, "react", tmp_path, seen, plan)
        first = await first_run(h, agent, target, seen, plan)
        run = first.run_id
        later = [
            ("read_file", {"file_path": f"/runs/{run}/results/2"}),  # past the budget
            ("read_file", {"file_path": f"/runs/{run}/results/9"}),
            ("read_file", {"file_path": "/runs/run_0123456789abcdef"}),
            ("read_file", {"file_path": f"/runs/{run}"}),
            ("read_file", {"file_path": f"/runs/{run}/steps"}),
            ("read_file", {"file_path": f"/runs/{run}/everything"}),
            ("query_result", {"sql": "select 1", "results": ["/runs/run_0123456789abcdef"]}),
        ]
        replan(target, seen, plan, [("list_runs", {}), *later], chat=False)
        asked = await agent.run("and before?", user="ada", thread="second")
        assert asked.status is RunStatus.SUCCESS, asked.error
        sent = plain(_read(seen[0]))
        queried = str(seen[0].requests[-1]["messages"][-1]["content"])  # query_result's answer
        # past retention: the run store let go of what it kept (its artifact)
        h.runs._artifacts.clear()  # type: ignore[attr-defined]
        replan(
            target,
            seen,
            plan,
            [("list_runs", {}), ("read_file", {"file_path": f"/runs/{run}/steps"})],
            chat=False,
        )
        again = await agent.run("and before?", user="ada", thread="third")
        gone = plain(_read(seen[0]))[len(sent) :]
    assert past_runs.DROPPED.format(n=2, run=run, budget=20_000) in sent
    assert past_runs.NO_STEP.format(run=run, n=9, count=3) in sent
    assert past_runs.NOT_KEPT.format(run="run_0123456789abcdef") in sent
    assert "1 results were not kept: past its history budget of 20000 characters" in sent
    assert "result: not kept (past the history budget of 20000)" in sent  # its steps say so
    assert past_runs.NO_PATH.format(path=f"/runs/{run}/everything") in sent
    assert queried == past_runs.NOT_KEPT.format(run="run_0123456789abcdef"), queried
    assert again.status is RunStatus.SUCCESS
    assert past_runs.NO_RECORD.format(run=run) in gone


def test_the_record_keeps_whole_results_within_its_budget() -> None:
    """Whole results up to the budget, a later one dropped; a step of an earlier attempt keeps
    its preview alone (said so), a step with no result an empty one; step facts past their
    bound are counted, not kept — each said where the steps are read."""
    from trellis.contracts import ToolCall, ToolOutcome
    from trellis.harness.events import PREVIEW_CHARS
    from trellis.harness.journal import Journal

    long = "x" * 5_000
    outcome = ToolOutcome(tool="t", output=long[:PREVIEW_CHARS] + "…")
    earlier = ToolOutcome(tool="t", output=long[:PREVIEW_CHARS] + "…")  # its whole is gone
    empty = ToolOutcome(tool="t", output=None)
    call = ToolCall(tool="t", args={})
    journal = Journal(trajectory=[(call, outcome)] * 3 + [(call, earlier), (call, empty)])
    journal.whole[id(outcome)] = long
    said = json.loads(trail.record_of(journal, {"status": "SUCCESS"}, {}, budget=13_000))
    assert [len(s.get("output", "")) for s in said["steps"]] == [5_000, 5_000, 0, 2_001, 0]
    assert said["results_dropped"] == 1 and said["steps"][2]["dropped"]
    assert said["steps"][3]["preview_only"] and "preview_only" not in said["steps"][0]
    steps = past_runs._steps("run_x", said)
    assert past_runs._facts(said)[1:] == ["Skills it used (as the harness saw them read): none."]
    assert f"(only its first {PREVIEW_CHARS} characters were kept)" in steps
    secret = ToolOutcome(tool="t", output="z" * 3_000 + " key sk-live0123456789abcdef")
    masked = json.loads(trail.record_of(Journal(trajectory=[(call, secret)]), {}, {}))
    assert "sk-live0123456789abcdef" not in masked["steps"][0]["output"]  # past 2,000 too
    assert masked["steps"][0]["output"].startswith("z" * 3_000)  # and kept whole
    wide = ToolCall(tool="t", args={"text": "y" * 5_000})  # each cut at 2,000 by the redactor
    many = Journal(trajectory=[(wide, ToolOutcome(tool="t", output="ok"))] * 60)
    cut = json.loads(trail.record_of(many, {"status": "SUCCESS"}, {}))
    kept = len(cut["steps"])
    assert kept < 60 and cut["steps_dropped"] == 60 - kept
    assert f"- {60 - kept} later steps were not kept (past its bound)" in past_runs._steps("r", cut)


async def test_the_stores_records_alone_say_how_a_run_started_and_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read from the run store's records alone: a failed run says its error and that it has no
    answer, a background task how it started, a run at work that it has not ended; a reader
    with no user reads nothing. ``list_runs`` says what is wrong with a day or a page, and a
    narrowed list pages; a fire whose schedule is gone, or whose store fails, is told nothing
    (a warning)."""
    from types import SimpleNamespace

    from tests.integration.test_list_runs import AGENT, USER, asked_in, tenant
    from tests.support.own_runs import started
    from trellis.contracts import AgentError
    from trellis.harness.journal import Journal

    async with Harness(config=Settings()) as h:
        here = await tenant(h)
        scope = {"tenant": here, "agent_id": AGENT, "user": USER}
        failed = await started(h.runs, asked="the report", thread="c1", **scope)
        kept = await Journal().checkpoint(  # a journal that kept no record of its steps
            h.runs.artifacts, failed.run_id, worker_id=None, tenant=here
        )
        await h.runs.finish(
            failed.run_id, RunStatus.ERROR, error=AgentError(code="X", message="no data"),
            tenant=here, keep_checkpoint=True, checkpoint=kept,
        )  # fmt: skip
        task = await started(
            h.runs, asked="digest", thread="c1", metadata={BACKGROUND: {"name": "digest"}},
            **scope,
        )  # fmt: skip
        await h.runs.finish(task.run_id, RunStatus.SUCCESS, output="done", tenant=here)
        working = await started(h.runs, asked="still going", thread="c2", **scope)
        runtime = await asked_in(h, monkeypatch, thread="c1")
        runtime.events = SimpleNamespace(said=[])
        runtime.events.warning = lambda kind, text: runtime.events.said.append(text)
        monkeypatch.setattr(past_runs, "current", lambda: runtime)
        manifest = await past_runs.read(f"/runs/{failed.run_id}")
        answer = await past_runs.read(f"/runs/{failed.run_id}/answer")
        steps = await past_runs.read(f"/runs/{failed.run_id}/steps")
        background = await past_runs.read(f"/runs/{task.run_id}")
        at_work = await past_runs.read(f"/runs/{working.run_id}")
        bad_day = await own_runs._list_runs({"since": "last week"})
        bad_page = await own_runs._list_runs({"page": 0})
        monkeypatch.setattr(own_runs, "PAGE", 1)
        first = await own_runs._list_runs({"this_chat": True})
        second = await own_runs._list_runs({"this_chat": True, "page": 2})
        runtime.scheduled = SimpleNamespace(schedule_id="sched_gone")
        gone = await own_runs.note(runtime)

        async def failing(*_: Any) -> Any:
            raise OSError("the store is down")

        monkeypatch.setattr(own_runs, "_fired_by", failing)
        down = await own_runs.note(runtime)
        runtime.user = None
        nobody = await past_runs.read(f"/runs/{task.run_id}")
    assert "Its error: no data" in manifest and "- no answer" in manifest
    assert answer == past_runs.NO_ANSWER.format(run=failed.run_id)
    assert steps == past_runs.NO_RECORD.format(run=failed.run_id)
    assert "by a background task (digest)" in background
    assert at_work == past_runs.NOT_ENDED.format(run=working.run_id)
    assert bad_day == "since is a day as YYYY-MM-DD, not 'last week'."
    assert bad_page == "page is a whole number from 1, not 0."
    assert [r["id"] for r in first["runs"]] == [task.run_id]
    assert first["more"] == own_runs.MORE_PAGE.format(page=2)
    assert [r["id"] for r in second["runs"]] == [failed.run_id]
    assert gone is None and down is None
    assert runtime.events.said == ["the schedule's previous fire: OSError"]
    assert nobody == past_runs.NOT_KEPT.format(run=task.run_id)


# ------------------------------------------------------------------ any run with any other
SKILL: Final = "---\nname: {name}\ndescription: The {name} figures.\n---\nCall fetch_figures.\n"


def two_skills(tmp: Path) -> Any:
    for name in ("alpha", "beta"):
        folder = tmp / "skills" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(SKILL.format(name=name))
    return sk.directory(tmp / "skills")


#: The arms whose skill loading the harness sees in these fixtures: its ``load_skill`` bound
#: or offered. Claude Code loads a skill with its own ``Skill``, which reaches the harness as no
#: step (its use is not known); the planned models of the other arms here make no
#: ``load_skill`` call it does not list for them.
SKILL_ARMS: Final = ["deepagents", "graph", "langgraph"]


COMPARE: Final = "SELECT (SELECT sum(total) FROM result) - (SELECT sum(total) FROM t1) AS change"


@pytest.mark.parametrize("name", SKILL_ARMS)
async def test_two_different_skills_runs_are_found_by_skill_and_compared_in_one_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Two skills' runs in two chats: ``list_runs(skill=)`` finds each one's alone, and one
    ``query_result`` compares their fetched figures (``results=`` loads the second)."""
    monkeypatch.chdir(tmp_path)
    seen: list[Any] = []
    plan: list[Call] = []
    async with Harness(config=settings(tmp_path)) as h:
        built = [fetch_figures]
        target, given_tools = await ARMS[name](
            h, built, tmp_path, plan, seen=seen, skills=two_skills(tmp_path)
        )
        agent = wrapped(h, target, given_tools)
        made = {}
        for skill, figures, chat in (("alpha", WEEK1, "a"), ("beta", WEEK2, "b")):
            DATA["now"] = figures
            replan(
                target,
                seen,
                plan,
                [("load_skill", {"name": skill}), ("fetch_figures", {})],
                chat=False,
            )
            done = await agent.run(f"run the {skill} skill", user="ada", thread=chat)
            assert done.status is RunStatus.SUCCESS, done.error
            made[skill] = done.run_id
        a, b = made["alpha"], made["beta"]
        later: list[Call] = [("list_runs", {"skill": "alpha"}), ("list_runs", {"skill": "beta"})]
        if name != "graph":
            ask = {"file_path": f"/runs/{b}/results/2", "sql": COMPARE,
                   "results": [f"/runs/{a}/results/2"]}  # fmt: skip
            later += [("read_file", {"file_path": f"/runs/{a}"}), ("query_result", ask)]
        replan(target, seen, plan, later, chat=False)
        asked = await agent.run("compare the two skills' results", user="ada", thread="c")
        assert asked.status is RunStatus.SUCCESS, asked.error
        sent = await given(h, seen, asked.run_id)
    listed = [x for x in sent.split("by when each started")[1:] if '"id": "' in x]
    assert len(listed) >= 2, sent[-3000:]
    assert f'"id": "{a}"' in listed[-2] and f'"id": "{b}"' not in listed[-2]
    assert f'"id": "{b}"' in listed[-1] and f'"id": "{a}"' not in listed[-1]
    if name == "graph":
        return
    assert "Skills it used (as the harness saw them read): alpha (version " in sent
    assert f"change\n{total(WEEK2) - total(WEEK1)}" in sent


@pytest.mark.parametrize("name", PARAMS)
async def test_two_schedules_last_fires_and_another_chats_result_are_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Two schedules fire into their chats, and a run of another chat fetches figures by hand:
    ``list_runs(schedule=)`` finds each schedule's last fire, each fire is read, and one query
    compares a fire's result with the hand-run one."""
    monkeypatch.chdir(tmp_path)
    seen: list[Any] = []
    plan: list[Call] = []
    async with Harness(config=settings(tmp_path)) as h:
        target, agent = await agent_of(h, name, tmp_path, seen, plan)
        sids = []
        for chat in ("weekly", "daily"):
            task = {"task": f"the {chat} figures", "when": "0 8 * * 1"}
            replan(
                target, seen, plan, [("list_schedules", {}), ("schedule_task", task)], chat=False
            )
            await agent.run("schedule it", user="ada", thread=chat)
            listed = (await h.runs.schedules.list(on_behalf_of="ada")).items
            [sid] = [s.schedule_id for s in listed if s.schedule_id not in sids]
            sids.append(sid)
        fires = []
        for sid, figures in zip(sids, (WEEK1, WEEK2), strict=True):
            DATA["now"] = figures
            replan(target, seen, plan, [("fetch_figures", {})], chat=False)
            fired = await fire(h, agent, sid)
            assert fired.status is RunStatus.SUCCESS, fired.error
            fires.append(fired.run_id)
        DATA["now"] = WEEK2
        replan(target, seen, plan, [("fetch_figures", {})], chat=False)
        by_hand = await agent.run("the figures now", user="ada", thread="adhoc")
        later: list[Call] = [("list_runs", {"schedule": s}) for s in sids]
        if name != "graph":
            ask = {"file_path": f"/runs/{fires[0]}/results/1", "sql": COMPARE,
                   "results": [f"/runs/{by_hand.run_id}/results/1"]}  # fmt: skip
            later += [("read_file", {"file_path": f"/runs/{f}"}) for f in fires]
            later.append(("query_result", ask))
        replan(target, seen, plan, later, chat=False)
        asked = await agent.run("compare the schedules", user="ada", thread="c")
        assert asked.status is RunStatus.SUCCESS, asked.error
        sent = await given(h, seen, asked.run_id)
    for fired in fires:
        assert f'"id": "{fired}"' in sent
    if name == "graph":  # given no address it cannot read
        assert "/runs/" not in sent.split("by when each started", 1)[1]
        return
    for fired in fires:
        assert f"/runs/{fired}/steps" in sent
    assert sent.count("by a fire of the schedule") >= 2
    assert f"change\n{total(WEEK1) - total(WEEK2)}" in sent


# ------------------------------------------------------------------ where it is kept, and found
async def helper(message: str, agent: Any) -> str:
    """A sub-agent's work: its answer."""
    return f"the helper found: {message}"


@pytest.mark.parametrize(
    ("files", "runs", "restart"),
    [("file", "local", False), ("memory", "logged", True), ("memory", "local", True)],
    ids=["disk-local", "gcs-runs-service-restart", "gcs-local-restart"],
)
async def test_a_sub_agents_run_and_the_filters_on_every_store(
    tmp_path: Path, files: str, runs: str, restart: bool
) -> None:
    """On disk or the GCS stand-in (fsspec's ``memory://``), ``LocalRuns`` or the runs
    service's double (an event log: ``LoggedRuns``), on this server or another after a
    restart: a run's steps name each tool's kind and the child run its sub-agent's call
    started, whose answer and start are read at its own addresses; ``list_runs`` narrows by
    chat and by day, and pages."""
    url = (tmp_path / "files").as_uri() if files == "file" else f"memory://hist-{tmp_path.name}"
    store = LoggedRuns() if runs == "logged" else LocalRuns()
    config = Settings(files_url=url, host_execution="allow")
    today = date.today().isoformat()
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    async with Harness(config=config, runs=store) as h:
        model = PlannedChat([("helper", {"message": "north"}), ("fetch_figures", {})])
        target = ReAct(system_prompt="You work.", model=model)
        kid = h.wrap(helper, id="helper")
        agent = arm(h.wrap(target, id="lead", without={"memory"}), [fetch_figures, kid])
        first = await agent.run("ask the helper", user="ada", thread="a")
        assert first.status is RunStatus.SUCCESS, first.error
    async with Harness(config=config, runs=store) as again:
        h2 = again if restart else h
        model.script.plan = [
            ("list_runs", {"this_chat": True}),
            ("list_runs", {"since": today, "until": today}),
            ("list_runs", {"until": yesterday}),
            ("list_runs", {"page": 2}),
            ("read_file", {"file_path": f"/runs/{first.run_id}/steps"}),
        ]
        later = agent
        if restart:
            lead = h2.wrap(
                ReAct(system_prompt="You work.", model=model), id="lead", without={"memory"}
            )
            later = arm(lead, [fetch_figures, h2.wrap(helper, id="helper")])
        asked = await later.run("what did the helper find?", user="ada", thread="b")
        assert asked.status is RunStatus.SUCCESS, asked.error
        sent = plain(_read(model))
        results = [str(m["content"]) for m in model.requests[-1]["messages"] if m["role"] == "tool"]
        child = sent.split("started the run ")[1].split(":")[0]
        model.script.plan = [
            ("read_file", {"file_path": f"/runs/{child}/answer"}),
            ("read_file", {"file_path": f"/runs/{child}"}),
        ]
        read = await later.run("and the helper's own run?", user="ada", thread="b")
        assert read.status is RunStatus.SUCCESS, read.error
        told = "\n".join(  # this run's reads alone: the first run's own results are not in it
            str(m["content"]) for m in model.requests[-1]["messages"] if m["role"] == "tool"
        )
    assert "1. helper [sub-agent] ok" in sent and "2. fetch_figures [agent's own] ok" in sent
    this_chat, by_day, before, paged = results[:4]
    assert this_chat.startswith(own_runs.NO_RUNS), this_chat  # chat b had no run before
    assert f'"id": "{first.run_id}"' in by_day
    assert before.startswith(own_runs.NO_RUNS) and f'"id": "{first.run_id}"' not in paged
    assert "the helper found: north" in told
    assert f"by a sub-agent's call in run {first.run_id}" in told


def test_a_tools_kind_is_said_from_its_spec() -> None:
    """Each kind a step can be, from the run's tool set: an MCP server's (named), an OpenAPI
    operation, a sub-agent, one of the harness's, the agent's own, the framework's own."""
    from types import SimpleNamespace

    from trellis.contracts import ToolSpec
    from trellis.harness.tools.base import Tool

    async def run(args: dict[str, Any]) -> Any:
        return None

    toolbox = {
        "search": Tool(ToolSpec(name="search", source="mcp", server="docs"), run),
        "getOrder": Tool(ToolSpec(name="getOrder", source="openapi"), run),
        "helper": Tool(ToolSpec(name="helper"), run, resumable=True, confined=True),
        "list_runs": Tool(ToolSpec(name="list_runs"), run, feature="runs", confined=True),
        "mine": Tool(ToolSpec(name="mine"), run),
    }
    runtime: Any = SimpleNamespace(toolbox=toolbox, native={"Bash": ToolSpec(name="Bash")})
    kinds = {n: past_runs.kind_of(runtime, n) for n in [*toolbox, "Bash", "read_file", "gone"]}
    assert kinds == {
        "search": "mcp (docs)",
        "getOrder": "openapi",
        "helper": "sub-agent",
        "list_runs": "harness",
        "mine": "agent's own",
        "Bash": "framework's own",
        "read_file": "harness",
        "gone": "unknown",
    }
