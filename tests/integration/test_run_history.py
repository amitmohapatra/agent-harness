"""What earlier runs produced, read by a later run on every adapter, memory off
(``tools.past_runs``): a run of the user's, in this chat or another, is offered (``list_runs``,
and the readers with it), given each run's addresses, and reads at them its whole answer, its
steps (each one's kind, arguments, status, time), each result whole — small, large, a table —
and its files (a CSV, images); another user reads none of it, and what is not kept is said so.
Asserted on what each arm's model was actually sent (``_read``: its requests, a CLI's record),
never on what a model decides."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
import respx

from tests.integration.test_credentials import DOC as ORDERS
from tests.integration.test_every_call_decided import EVERY_ARM, target_of
from tests.integration.test_fired_runs_everywhere import _read
from tests.integration.test_mcp_servers import SERVER
from tests.integration.test_react_provider_tools import SEARCH, ProviderChat, searched
from tests.integration.test_schedules import fire
from tests.integration.test_shared_sandbox import engine, helper, root  # noqa: F401 - fixtures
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
from tests.support.adapters import options_of
from tests.support.arm import arm
from tests.support.planned import Call, PlannedChat
from tests.support.remote_sandbox import RemoteSandboxes
from tests.support.runlog import LoggedRuns
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, ReAct, Settings, current, mcp, openapi, sandbox, stdio, tool
from trellis import skills as sk
from trellis.contracts import RunRecord, RunStatus
from trellis.harness import chats, conversation, journal, own_runs, trail
from trellis.harness.conversation import BACKGROUND
from trellis.harness.journal import OBSERVED, RAN, UNTIMED
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox import DockerSandbox, SharedDockerSandbox, docker_answers
from trellis.harness.tools import past_runs
from trellis.harness.tools.convert import MCP_PREFIX

#: A result past the large-result threshold (``tools.results.MAX_CHARS``): its every line.
BIG_LINES: Final = 3_000
ERP: Final = {"url": "http://erp.test"}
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
        assert own_runs.UNREADABLE in sent  # and is told so, and how its developer binds one
    else:
        assert f"/runs/{run}/answer" in sent and f"/runs/{run}/steps" in sent
        assert own_runs.UNREADABLE not in sent
    # (d) bob is told of no run of ada's, and reads none
    assert own_runs.NO_RUNS in theirs and f'"id": "{run}"' not in theirs
    assert "north,120" not in theirs
    if name == "graph":  # a graph built by hand binds only its own tools: no reader of ours
        return
    # bob was given no run's address: OpenAI Agents offers him no reader at all (``results.kept``)
    openai = name in ("openai_agents", "openai-sandbox")
    refused = "Tool 'read_file' not found" if openai else past_runs.NOT_KEPT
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
    # explain: what it was asked, what it was offered and did not call, each step's time and
    # the files it made, and what "why" can and cannot be drawn from
    assert f"/runs/{run}/question" in sent and "It was asked: the figures, please" in sent
    assert re.search(r"Tools it was offered: [^\n]*fetch_figures \[agent's own\]", sent)
    assert re.search(r"Not called: [^\n]*schedule_task", sent)  # offered, never called
    assert past_runs.WHY.split(" —")[0] in sent  # its JSON quotes the dash
    assert "started 20" in sent and " ms" in sent  # an ISO start, a measured duration
    assert "time unknown" not in sent  # every step of it timed, on every arm
    assert "made the file " in sent and "/figures.csv" in sent.split("made the file ", 1)[1]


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
    from trellis.contracts import ToolCall, ToolOutcome, ToolStatus
    from trellis.harness.events import PREVIEW_CHARS
    from trellis.harness.journal import Journal

    long = "x" * 5_000
    outcome = ToolOutcome(tool="t", output=long[:PREVIEW_CHARS] + "…")
    earlier = ToolOutcome(tool="t", output=long[:PREVIEW_CHARS] + "…")  # its whole is gone
    empty = ToolOutcome(tool="t", output=None)
    call = ToolCall(tool="t", args={})
    journal = Journal(trajectory=[(call, outcome)] * 3 + [(call, earlier), (call, empty)])
    journal.seen.whole[id(outcome)] = long
    said = json.loads(trail.record_of(journal, {"status": "SUCCESS"}, {}, budget=13_000))
    assert [len(s.get("output", "")) for s in said["steps"]] == [5_000, 5_000, 0, 2_001, 0]
    assert said["results_dropped"] == 1 and said["steps"][2]["dropped"]
    assert said["steps"][3]["preview_only"] and "preview_only" not in said["steps"][0]
    steps = past_runs._steps("run_x", said)
    assert past_runs._facts(said)[1:] == [
        "Skills it used (as the harness saw them read): none.",
        "Tools it was offered: none recorded. Not called: none.",
    ]
    assert f"(only its first {PREVIEW_CHARS} characters were kept)" in steps
    secret = ToolOutcome(tool="t", output="z" * 3_000 + " key sk-live0123456789abcdef")
    masked = json.loads(trail.record_of(Journal(trajectory=[(call, secret)]), {}, {}))
    assert "sk-live0123456789abcdef" not in masked["steps"][0]["output"]  # past 2,000 too
    assert masked["steps"][0]["output"].startswith("z" * 3_000)  # and kept whole
    skill_md = {"file_path": "/home/a/.claude/skills/{}/SKILL.md"}
    opened = Journal(
        trajectory=[
            (ToolCall(tool="Read", args={"file_path": skill_md["file_path"].format("pdf")}), empty),
            (
                ToolCall(tool="Read", args={"file_path": skill_md["file_path"].format("xlsx")}),
                ToolOutcome(tool="Read", status=ToolStatus.ERROR, output="no such file"),
            ),
            (call, ToolOutcome(tool="t", output="see notes/SKILL.md")),  # a result names one
        ]
    )
    facts = {"skills": {"pdf": "v2"}}
    used = json.loads(trail.record_of(opened, {}, {}, facts=facts))["skills"]
    assert used == [{"name": "pdf", "version": "v2"}]  # read by a step that ended ok, alone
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

        async def failing(*_: Any, **__: Any) -> Any:
            raise OSError("the store is down")

        monkeypatch.setattr(own_runs, "_fired_by", failing)
        down = await own_runs.note(runtime)
        other = {**scope, "agent_id": "another"}  # the same user's run of another agent
        theirs = await started(h.runs, asked="another agent's", thread="c3", **other)
        await h.runs.finish(theirs.run_id, RunStatus.SUCCESS, output="theirs", tenant=here)
        child = await started(  # a call of a sub-agent's in a run this agent may read
            h.runs, asked="look", thread="c1", parent_run_id=failed.run_id, **other
        )
        await h.runs.finish(child.run_id, RunStatus.SUCCESS, output="the child's", tenant=here)
        guessed = await past_runs.read(f"/runs/{theirs.run_id}/answer")
        reached = await past_runs.read(f"/runs/{child.run_id}/answer")
        chain, above = [], failed.run_id  # sub-agents' runs, each started by the one before
        for depth in range(past_runs.PARENTS + 1):
            below = await started(
                h.runs, asked=f"depth {depth}", thread="c1", parent_run_id=above, **other
            )
            await h.runs.finish(below.run_id, RunStatus.SUCCESS, output="deep", tenant=here)
            chain.append(above := below.run_id)
        deepest = [await past_runs.read(f"/runs/{run}/answer") for run in chain[-2:]]
        monkeypatch.setattr(own_runs._Reader, "listed", failing)
        unsaid = await own_runs.skill_note(runtime, "alpha")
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
    assert unsaid == ""  # the store cannot say: nothing told, the run goes on
    assert runtime.events.said == [
        "the schedule's previous fire: OSError",
        "the previous use of the skill: OSError",
    ]
    # a child run is read through at most PARENTS runs above it
    assert deepest[0].endswith("deep") and deepest[1] == past_runs.NOT_KEPT.format(run=chain[-1])
    assert nobody == past_runs.NOT_KEPT.format(run=task.run_id)
    assert guessed == past_runs.NOT_KEPT.format(run=theirs.run_id)  # not through this agent
    assert reached.endswith("the child's")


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
        # a later run of alpha, in a new chat, the user saying nothing of the earlier one
        replan(target, seen, plan, [("load_skill", {"name": "alpha"})], chat=False)
        again = await agent.run("run the alpha skill", user="ada", thread="d")
        assert again.status is RunStatus.SUCCESS, again.error
        noted = await given(h, seen, again.run_id)
    told = own_runs.USED_BEFORE.split("{run}")[0].format(skill="alpha") + a
    if name == "graph":  # it cannot read the run: told of none
        assert "You used the skill" not in noted
    else:  # the previous run of the same skill, named as its text is read; none for beta's one
        assert told in noted and "You used the skill beta" not in noted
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
    compares a fire's result with the hand-run one. A fire runs in its schedule's chat
    (``replan`` by chat: Kimi Code resumes its own session of it)."""
    monkeypatch.chdir(tmp_path)
    seen: list[Any] = []
    plans: dict[str, list[Call]] = {"weekly": [], "daily": []}
    async with Harness(config=settings(tmp_path)) as h:
        target, agent = await agent_of(h, name, tmp_path, seen, plans["weekly"])
        sids = []
        for chat, made in plans.items():
            task = {"task": f"the {chat} figures", "when": "0 8 * * 1"}
            replan(target, seen, made, [("list_schedules", {}), ("schedule_task", task)])
            await agent.run("schedule it", user="ada", thread=chat)
            listed = (await h.runs.schedules.list(on_behalf_of="ada")).items
            [sid] = [s.schedule_id for s in listed if s.schedule_id not in sids]
            sids.append(sid)
        fires = []
        for sid, made, figures in zip(sids, plans.values(), (WEEK1, WEEK2), strict=True):
            DATA["now"] = figures
            replan(target, seen, made, [("fetch_figures", {})])
            fired = await fire(h, agent, sid)
            assert fired.status is RunStatus.SUCCESS, fired.error
            fires.append(fired.run_id)
        DATA["now"] = WEEK2
        replan(target, seen, [], [("fetch_figures", {})], chat=False)
        by_hand = await agent.run("the figures now", user="ada", thread="adhoc")
        later: list[Call] = [("list_runs", {"schedule": s}) for s in sids]
        if name != "graph":
            ask = {"file_path": f"/runs/{fires[0]}/results/1", "sql": COMPARE,
                   "results": [f"/runs/{by_hand.run_id}/results/1"]}  # fmt: skip
            later += [("read_file", {"file_path": f"/runs/{f}"}) for f in fires]
            later.append(("query_result", ask))
        replan(target, seen, [], later, chat=False)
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
async def finder(message: str, agent: Any) -> str:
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
        kid = h.wrap(finder, id="helper")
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
            later = arm(lead, [fetch_figures, h2.wrap(finder, id="helper")])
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


async def test_only_a_run_whose_record_is_kept_reads_what_its_record_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child run keeps no record of its own (its parent's step names it): what a record says
    beyond the journal (``past_runs.about``: the tools offered, their kinds) is read for its
    parent alone, as the record is written — not for every run that ends."""
    read: list[str] = []
    about = past_runs.about

    def spied(runtime: Any, skills: set[str]) -> dict[str, Any]:
        read.append(runtime.agent_id)
        return about(runtime, skills)

    monkeypatch.setattr(past_runs, "about", spied)
    async with Harness(config=Settings()) as h:
        kid = h.wrap(finder, id="helper")

        async def lead(input: str, agent: Any) -> Any:
            return (await kid.run(input, user="ada")).answer

        ran = await arm(h.wrap(lead, id="lead"), [kid]).run("north", user="ada")
    assert ran.status is RunStatus.SUCCESS, ran.error
    assert read == ["lead"]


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
        "search": "mcp (server docs, tool search)",
        "getOrder": "openapi (operation getOrder)",
        "helper": "sub-agent",
        "list_runs": "harness",
        "mine": "agent's own",
        "Bash": "framework's own",
        "read_file": "harness",
        "gone": "unknown",
    }


def test_the_tools_offered_are_read_once_per_tool_set_and_anew_when_it_differs() -> None:
    """What a run's record says it was offered, and each tool's kind, is read once for a tool
    set (``past_runs._OFFERED``) and said again for a run given the same: a run whose tools
    differ — a tool of the same name from elsewhere, one its code added, one held back, the
    framework's own — is told its own, never another run's."""
    from types import SimpleNamespace

    from trellis.contracts import ToolSpec
    from trellis.harness.tools.base import Tool

    async def run(args: dict[str, Any]) -> Any:
        return None

    def runtime(tools: dict[str, Tool], native: tuple[str, ...] = ()) -> Any:
        given = {n: ToolSpec(name=n) for n in native}
        return SimpleNamespace(toolbox=tools, native=given, skill_versions={}, conversation="c")

    search = Tool(ToolSpec(name="search", source="mcp", server="docs"), run)
    mine = Tool(ToolSpec(name="mine"), run)
    runs = {
        "first": runtime({"search": search, "mine": mine}),
        "again": runtime({"search": search, "mine": mine}),
        "rebuilt": runtime({"search": Tool(search.spec, run), "mine": Tool(mine.spec, run)}),
        "its own search": runtime({"search": Tool(ToolSpec(name="search"), run), "mine": mine}),
        "added": runtime(
            {"search": search, "mine": mine, "extra": Tool(ToolSpec(name="extra"), run)}
        ),
        "held back": runtime({"mine": mine}),
        "framework's": runtime({"mine": mine}, native=("Bash",)),
    }
    said = {k: past_runs.about(r, set()) for k, r in runs.items()}
    for k, r in runs.items():
        names = sorted({*r.toolbox, *r.native})
        assert json.loads(said[k]["offered"]) == [
            {"tool": n, "kind": past_runs.kind_of(r, n)} for n in names
        ], k
        assert said[k]["kinds"] == {
            n: past_runs.kind_of(r, n) for n in {*names, "read_file", "query_result"}
        }, k
    assert said["first"]["offered"] is said["again"]["offered"] is said["rebuilt"]["offered"]


#: Two chats' questions, oldest first: ``a`` ended before ``b`` began.
CHATS: Final = [("a", f"question-a{n}-zq") for n in (1, 2)] + [
    ("b", f"question-b{n}-zq") for n in range(1, 7)
]


@pytest.mark.parametrize("name", PARAMS)
async def test_the_users_questions_are_recalled_past_the_replay_in_either_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The model answers "what did I ask before / the time before / first in this chat / last
    in my previous chat / first and last of all" from ``list_runs`` (newest first, or
    ``oldest_first``; this chat, or all) and a run's ``/question`` — the chat longer than its
    replay, its first question no longer replayed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(conversation, "EARLIER_TOKENS", 40)  # the newest turns alone
    seen: list[Any] = []
    plans: dict[str, list[Call]] = {"a": [], "b": []}
    async with Harness(config=settings(tmp_path)) as h:
        target, agent = await agent_of(h, name, tmp_path, seen, plans["a"])
        ids: dict[str, str] = {}
        for chat, asked in CHATS:
            replan(target, seen, plans[chat], [])
            done = await agent.run(asked, user="ada", thread=chat)
            assert done.status is RunStatus.SUCCESS, done.error
            ids[asked] = done.run_id
        b1 = ids["question-b1-zq"]
        before = 0 if isinstance(seen[0], Path) else len(plain(_read(seen[0])))
        recall = [
            ("list_runs", {"this_chat": True}),
            ("list_runs", {"this_chat": True, "oldest_first": True}),
            ("list_runs", {}),
            ("list_runs", {"oldest_first": True}),
            ("read_file", {"file_path": f"{past_runs.PREFIX}/{b1}/question"}),
        ]
        replan(target, seen, plans["b"], recall)
        last = await agent.run("what did I ask before?", user="ada", thread="b")
        assert last.status is RunStatus.SUCCESS, last.error
        sent = (await given(h, seen, last.run_id))[before:]
    if not agent.adapter.sessions:  # a framework's own session of the chat (Claude Code's, an
        # ACP agent's) holds its earlier turns: the harness replays none into it
        assert "question-b1-zq" not in sent.split('"order": ')[0]  # no longer replayed
        # and told how to read it: its chat's runs oldest first, and a run's question whole
        told = sent.split('"order": ')[0]
        assert chats.NOT_SHOWN_LISTED.format(read="").removesuffix(".") in told, told
        assert (chats.QUESTION_READ in told) is (name != "graph"), told  # (no reader bound)
    at = [m.start() for m in re.finditer(r'\{"(open": "[^"]*", ")?order": ', sent)]
    listed = [list(q) for q in dict.fromkeys(_asked(sent, n) for n in at)]
    newest, oldest = [q for _, q in reversed(CHATS)], [q for _, q in CHATS]
    in_b = [q for c, q in CHATS if c == "b"]
    assert listed == [in_b[::-1], in_b, newest, oldest]
    this_chat, this_chat_oldest, everything, everything_oldest = listed
    assert this_chat[:2] == ["question-b6-zq", "question-b5-zq"]  # before, and the time before
    assert this_chat_oldest[0] == "question-b1-zq"  # first in this chat
    assert next(q for q in everything if "-a" in q) == "question-a2-zq"  # last, previous chat
    assert (everything_oldest[0], everything[0]) == ("question-a1-zq", "question-b6-zq")
    if name != "graph":  # its whole question, at its address
        assert "question-b1-zq" in sent.rsplit('"order": ', 1)[1].split('"asked"')[-1]


def _asked(sent: str, at: int) -> tuple[str, ...]:
    """The questions the ``list_runs`` reply at ``at`` in ``sent`` gives, in its order."""
    reply, _ = json.JSONDecoder().raw_decode(sent, at)
    return tuple(r["asked"] for r in reply["runs"])


async def test_a_step_the_harness_only_saw_is_timed_from_its_call_to_its_result(
    tmp_path: Path,
) -> None:
    """A call the provider ran for the model (a server's web search: ``bridge.observed``) is
    a step of the run's record, timed from when the harness saw it called to when it saw its
    result, and said to be — never a duration made up, never "unknown" when it was seen."""
    model = ProviderChat(turns=[searched("trellis harness")])
    async with Harness(config=settings(tmp_path)) as h:
        agent = h.wrap(ReAct("You answer with sources.", model, tools=[SEARCH]), id="web")
        done = await agent.run("Search the web for trellis", user="ada")
        assert done.status is RunStatus.SUCCESS, done.error
        record = await h.runs.get(done.run_id)
        assert record is not None
        kept = await trail.read(h.runs.artifacts, record)
    assert kept is not None
    [step] = kept["steps"]
    assert (step["tool"], step["timing"]) == ("web_search", OBSERVED)
    assert step["latency_ms"] >= 0 and step["started_at"].startswith("20")
    assert past_runs.TIMED[OBSERVED] in past_runs._steps(done.run_id, kept)


@respx.mock
async def test_an_mcp_servers_and_an_openapi_operations_steps_say_where_each_came_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run calls a real MCP server's tool (``tests.support.mcp_server``, over stdio) and an
    OpenAPI operation (its service mocked at the HTTP layer); a later run reads its steps and
    each says its kind: the server and its tool, the operation."""
    monkeypatch.chdir(tmp_path)
    respx.get("http://erp.test/orders/7").mock(return_value=httpx.Response(200, json={"id": 7}))
    (tmp_path / "a.md").write_text("note a")
    plan: list[Call] = [("notes_box-read_note", {"path": "a.md"}), ("get_order", {"id": "7"})]
    model = PlannedChat(plan)
    async with Harness(config=settings(tmp_path)) as h:
        target = ReAct("You work.", model)
        agent = arm(h.wrap(target, id="sourced"), [mcp(stdio(sys.executable, str(SERVER))),
                                                  openapi({**ORDERS, "servers": [ERP]})])  # fmt: skip
        done = await agent.run("the order and the note", user="ada", thread="first")
        assert done.status is RunStatus.SUCCESS, done.error
        replan(target, [model], [], [("read_file", {"file_path": f"/runs/{done.run_id}"}),
                                     ("read_file", {"file_path": f"/runs/{done.run_id}/steps"})],
               chat=False)  # fmt: skip
        later = await agent.run("what did it call?", user="ada", thread="second")
        assert later.status is RunStatus.SUCCESS, later.error
    sent = plain(_read(model))
    assert "notes_box-read_note [mcp (server notes_box, tool read_note)] ok" in sent
    assert "get_order [openapi (operation get_order)] ok" in sent
    assert '{"id": 7}' in sent  # the operation's result, read back


# ------------------------------------------------------------------ in a sandbox
#: the earlier run's calls in its sandbox: a file it gives the user, a command it runs
BOXED: Final[list[Call]] = [
    ("sandbox_write", {"path": "outputs/report.csv", "content": "file-made-zq\n"}),
    ("sandbox_exec", {"command": "echo exec-made-zq"}),
]


@pytest.fixture
def boxes(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    """The sandbox provider a run works in: per run (the double), a custom one (the remote
    double), the tenant's shared container (its Engine API in process), a real Docker one."""
    if request.param == "per-run":
        return FakeSandboxes()
    if request.param == "custom":
        return RemoteSandboxes(tmp_path / "service")
    if request.param == "shared":  # its Engine API in process, running while the test does
        request.getfixturevalue("engine")
        return SharedDockerSandbox(root=request.getfixturevalue("root"))
    return DockerSandbox()


@pytest.mark.parametrize(
    "boxes",
    [
        "per-run",
        "custom",
        "shared",
        pytest.param(
            "docker",
            marks=[
                pytest.mark.live,  # a real daemon: never make test's
                pytest.mark.skipif(not docker_answers(), reason="no Docker daemon answers"),
            ],
        ),
    ],
    indirect=True,
)
@pytest.mark.host_execution
async def test_a_later_run_reads_what_an_earlier_run_made_in_its_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boxes: Any
) -> None:
    """Whatever sandbox the earlier run worked in — none is the other tests' — its command's
    result and the file it gave the user are read by a later run in another chat, after its
    sandbox is gone."""
    monkeypatch.chdir(tmp_path)
    model = PlannedChat(BOXED)
    async with Harness(config=settings(tmp_path)) as h:
        agent = arm(h.wrap(ReAct("You work.", model), id="boxed"), [sandbox(boxes).tools()])
        done = await agent.run("make the report", user="ada", thread="first")
        assert done.status is RunStatus.SUCCESS, done.error
        [kept] = [f for f in await h.files.files("default/ada") if f[1] == "report.csv"]
        path = f"/files/{kept[0].split('/', 2)[2]}/report.csv"
        before = len(plain(_read(model)))
        later = [
            ("list_runs", {}),
            ("read_file", {"file_path": f"/runs/{done.run_id}/results/2"}),
            ("read_file", {"file_path": path}),
        ]
        replan(None, [model], [], later, chat=False)
        asked = await agent.run("what did the report run make?", user="ada", thread="second")
        assert asked.status is RunStatus.SUCCESS, asked.error
    sent = plain(_read(model))[before:]
    assert f"/runs/{done.run_id}" in sent.split("by when each started")[1]  # told of it
    assert "exec-made-zq" in sent and "file-made-zq" in sent


# ------------------------------------------------------------------ a CLI's route
@pytest.mark.parametrize("adapter", ["claude", "kimi"])
async def test_a_clis_model_reads_an_earlier_run_through_the_harness_server_it_is_given(
    tmp_path: Path, adapter: str
) -> None:
    """Claude Code and Kimi Code (their stand-ins: ``fake_claude_cli``, ``fake_acp_agent``)
    read ``/runs/...`` and ``/files/...`` by one route: the harness's ``read_file`` on the
    server the CLI is given (its own ``Read`` opens this machine's files, where no ``/runs``
    is). The server lists ``list_runs``, ``read_file`` and ``query_result`` as the turn starts,
    and the reads return the run's manifest and its result whole."""
    async with Harness(config=settings(tmp_path)) as h:
        made = [("fetch_figures", {}), ("keep_files", {"name": "figures.csv"})]
        target = await target_of(h, adapter, tmp_path, made, [])
        agent = arm(h.wrap(target, id=f"cli-{adapter}"), [fetch_figures, keep_files])
        first = await agent.run("the figures", user="ada", thread="first")
        assert first.status is RunStatus.SUCCESS, first.error
        at = f"{past_runs.PREFIX}/{first.run_id}"
        [csv] = [f for f in await h.files.files("default/ada") if f[1] == "figures.csv"]
        later = [("list_runs", {}), ("read_file", {"file_path": at}),
                 ("read_file", {"file_path": f"{at}/results/1"}),
                 ("read_file", {"file_path": f"/files/{csv[0].split('/', 2)[2]}/figures.csv"})]  # fmt: skip
        script = json.dumps([{"tool": n, "args": a} for n, a in later] + [{"text": "Done."}])
        target.env["FAKE_CLAUDE_SCRIPT" if adapter == "claude" else "FAKE_ACP_SCRIPT"] = script
        asked = await agent.run("what did it fetch?", user="ada", thread="second")
        assert asked.status is RunStatus.SUCCESS, asked.error
        record = await h.runs.get(asked.run_id)
        assert record is not None
        kept = await trail.read(h.runs.artifacts, record)
    assert kept is not None
    read = [s["output"] for s in kept["steps"] if s["tool"] == "read_file"]
    assert "Its addresses:" in read[0] and "north,120" in read[1]  # the manifest, the result
    assert "north,120" in read[2] and "figures.csv" in read[2]  # the file it kept
    said = json.loads(
        (tmp_path / ("cli.json" if adapter == "claude" else "record.json")).read_text()
    )
    offered = said["tools"] if adapter == "claude" else said["listed"][-1]  # the later run
    assert {"list_runs", "read_file", "query_result"} <= set(offered)


# ------------------------------------------------------------------ memory, runs, schedules
#: what each tool's first sentence says it is for: what is known of the user (memory), what
#: was asked, done and produced (runs), what is set to run and when (schedules)
DOMAINS: Final = {
    "memory_search": "long-term memory",
    "list_runs": "asked in each of their runs",
    "list_schedules": "scheduled tasks",
}


def _described(model: Any) -> dict[str, str]:
    """The tools the model's latest request offered, each with its description: a CLI's
    record, a LangChain or OpenAI Agents double's binding, a gateway's or Kimi Code's request
    body — a harness tool by its own name, not the one the harness's MCP server gives it
    (``MCP_PREFIX``: Kimi's request names it ``mcp__trellis__<tool>``)."""
    if isinstance(model, Path):
        return dict(json.loads(model.read_text())["described"])
    if getattr(model, "described", None):
        return dict(model.described[-1])
    offered = [t["function"] for t in model.requests[-1]["tools"]]
    names = [t["name"].removeprefix(MCP_PREFIX) for t in offered]
    assert len(set(names)) == len(offered)  # no name offered twice
    return {n: t.get("description") or "" for n, t in zip(names, offered, strict=True)}


@pytest.mark.parametrize("name", PARAMS)
async def test_with_memory_on_memory_runs_and_schedules_are_each_offered_for_their_own_part(
    memory_harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Memory on and the runs too: the memory tools, ``list_runs``, ``list_schedules`` and the
    readers are all offered on the request, no name or address shared, and each one's first
    sentence says its own part — the model is not left to guess which holds what."""
    monkeypatch.chdir(tmp_path)
    h, seen, plan = memory_harness, [], []
    target, given = await ARMS[name](h, [fetch_figures], tmp_path, plan, seen=seen)
    agent = arm(h.wrap(target, id="remembering", framework_options=options_of(target)), given)
    replan(target, seen, plan, [], chat=False)
    assert (await agent.run("hello", user="ada", thread="a")).status is RunStatus.SUCCESS
    replan(target, seen, plan, [("list_runs", {})], chat=False)
    asked = await agent.run("what did I ask before?", user="ada", thread="b")
    assert asked.status is RunStatus.SUCCESS, asked.error
    offered = _described(seen[0])
    readers = set() if name == "graph" else {"read_file", "query_result"}
    assert {"memory_search", "memory_remember", *DOMAINS, *readers} <= set(offered), offered
    for named, part in DOMAINS.items():
        first = offered[named].split(". ")[0].split(": ")[0]
        assert part in first, (named, first)
    memory = [d for n, d in offered.items() if n.startswith("memory_")]
    assert not any(past_runs.PREFIX in d or "list_runs" in d for d in memory)
    assert "memory" not in offered["list_runs"] and "memory" not in offered["list_schedules"]


def test_a_steps_time_is_measured_where_it_can_be_and_unknown_only_where_it_cannot() -> None:
    """``journal._timed``: timed as the harness ran it; else from when it saw the call made to
    now; neither known: unknown — never a made-up figure."""
    assert journal._timed(250.0, 100.0, 101.0) == (100.0, 250.0, RAN)
    assert journal._timed(250.0, None, 101.0) == (100.75, 250.0, RAN)
    assert journal._timed(None, 100.0, 100.5) == (100.0, 500.0, OBSERVED)
    assert journal._timed(None, None, 100.5) == (None, None, UNTIMED)


#: every arm
KINDS_ARMS: Final = EVERY_ARM


@respx.mock
@pytest.mark.usefixtures("writes_unasked")
@pytest.mark.parametrize("adapter", KINDS_ARMS)
async def test_each_steps_kind_is_on_the_record_of_every_arm(
    adapter: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run calls an MCP server's tool, an OpenAPI operation, its framework's own tool and a
    sub-agent; a later read of its steps says each one's kind, and its own tool's and its
    sub-agent's results are read back at their addresses — on every arm."""
    from tests.integration.test_every_call_decided import MCP_NOTE, OWN, ledger
    from tests.integration.test_list_runs import AGENT, USER, asked_in
    from tests.integration.test_subagents import finder
    from tests.support.arm import declaring

    monkeypatch.chdir(tmp_path)
    respx.get("http://erp.test/orders/7").mock(return_value=httpx.Response(200, json={"id": 7}))
    plan: list[Call] = [(MCP_NOTE, {"n": 1}), ("get_order", {"id": "7"}), OWN[adapter],
                        ("helper", {"message": "north"})]  # fmt: skip
    async with Harness(config=settings(tmp_path)) as h:
        declaring(h, stamp="write", seal="write", Write="write")
        kid = h.wrap(finder, id="helper")
        sources = [ledger(tmp_path), openapi({**ORDERS, "servers": [ERP]}), kid]
        target = await target_of(h, adapter, tmp_path, plan, sources)
        wrapped = h.wrap(target, id=AGENT, framework_options=options_of(target))
        done = await arm(wrapped, sources).run("note, order, seal", user=USER, thread="a")
        assert done.status is RunStatus.SUCCESS, done.error
        await asked_in(h, monkeypatch)
        monkeypatch.setattr(past_runs, "current", own_runs.current)
        steps = await past_runs.read(f"/runs/{done.run_id}/steps")
        found = await past_runs.read(f"/runs/{done.run_id}/results/4")
        own_result = await past_runs.read(f"/runs/{done.run_id}/results/3")
    own = OWN[adapter][0]
    assert f"1. {MCP_NOTE} [mcp (server ledger, tool note)] ok" in steps, steps
    assert "2. get_order [openapi (operation get_order)] ok" in steps, steps
    assert f"3. {own} [framework's own] ok" in steps, steps
    assert "4. helper [sub-agent] ok" in steps, steps
    assert "the helper found: north" in found, found  # the sub-agent's result, read back
    said = {"seal": "sealed a", "Write": "Write ran", "exec_command": "exited with code 0"}.get(
        own, "stamped a"
    )
    assert said in own_result, own_result  # the framework's own tool's result, read back


@pytest.mark.parametrize("given", ["slotted", "own"])
async def test_a_sandbox_agents_skill_load_is_on_the_record_as_its_frameworks_own(
    given: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``SandboxAgent`` given skills — put by the harness in the SDK's ``Skills`` capability
    on its copy of the agent (``slotted``: carried as ``skills.function_tools``), or given that
    capability itself (``own``: ``skills.openai``) — loads one: the step is the framework's own
    on the record, offered so, the skill among those it used, and its result read back."""
    from agents.sandbox import SandboxAgent
    from agents.sandbox.capabilities import Shell

    from tests.integration.test_list_runs import AGENT, USER, asked_in
    from tests.integration.test_skills_given_once import source
    from tests.support.planned import PlannedModel

    monkeypatch.chdir(tmp_path)
    model = PlannedModel([("load_skill", {"skill_name": "sql-review"})])
    capabilities: list[Any] = [Shell()]
    tools: list[Any] = []
    if given == "own":
        capabilities.append(sk.openai(source()))
    else:
        tools = sk.function_tools(source())
    target = SandboxAgent(
        name="box", instructions="Work.", model=model, capabilities=capabilities, tools=tools
    )
    async with Harness(config=settings(tmp_path)) as h:
        wrapped = h.wrap(target, id=AGENT, framework_options=options_of(target))
        done = await wrapped.run("review", user=USER, thread="a")
        assert done.status is RunStatus.SUCCESS, done.error
        await asked_in(h, monkeypatch)
        monkeypatch.setattr(past_runs, "current", own_runs.current)
        steps = await past_runs.read(f"/runs/{done.run_id}/steps")
        record = await past_runs.read(f"/runs/{done.run_id}")
        loaded = await past_runs.read(f"/runs/{done.run_id}/results/1")
    assert "1. load_skill [framework's own] ok" in steps, steps
    [offered] = [n for n in record.splitlines() if "Tools it was offered:" in n]
    assert "load_skill [framework's own]" in offered and "exec_command [framework's own]" in offered
    [used] = [n for n in record.splitlines() if "Skills it used" in n]
    assert "sql-review" in used, record  # the skill it loaded, as the harness saw it read
    assert '"status": "loaded"' in loaded and "sql-review" in loaded, loaded


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_list_runs_narrows_by_chat_and_day_and_pages_on_every_arm(
    adapter: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of the user's in one chat (as the store keeps it); in another, the arm's model lists their runs by this
    chat, by today, before today and on the second page: each answer, kept with its run, says
    only what it was asked for — on every arm."""
    from tests.integration.test_list_runs import AGENT, USER, asked_in, tenant
    from tests.support.own_runs import started

    today = date.today().isoformat()
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    plan: list[Call] = [("list_runs", {"this_chat": True}),
                        ("list_runs", {"since": today, "until": today}),
                        ("list_runs", {"until": yesterday}), ("list_runs", {"page": 2})]  # fmt: skip
    async with Harness(config=settings(tmp_path)) as h:
        here = await tenant(h)
        first = await started(h.runs, asked="north", thread="a", tenant=here, agent_id=AGENT,
                              user=USER)  # fmt: skip
        await h.runs.finish(first.run_id, RunStatus.SUCCESS, output="found north", tenant=here)
        target = await target_of(h, adapter, tmp_path, plan, [])
        wrapped = h.wrap(target, id=AGENT, framework_options=options_of(target))
        done = await arm(wrapped, []).run("my runs?", user=USER, thread="b", run_timeout=30)
        assert done.status is RunStatus.SUCCESS, done.error
        await asked_in(h, monkeypatch)
        monkeypatch.setattr(past_runs, "current", own_runs.current)
        this_chat, by_day, before, paged = [
            await past_runs.read(f"/runs/{done.run_id}/results/{n}") for n in (1, 2, 3, 4)
        ]
    assert own_runs.NO_RUNS in this_chat, this_chat  # chat b had no run before
    assert f'"id": "{first.run_id}"' in by_day, by_day
    assert own_runs.NO_RUNS in before and first.run_id not in before, before
    assert first.run_id not in paged, paged


@tool(side_effects="irreversible")
def wire(to: str) -> str:
    """Wire money (asks a person first)."""
    return f"wired {to}"


@tool(side_effects="read")
def peek(topic: str) -> str:
    """Look a topic up."""
    return f"{topic}: fine"


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_a_runs_record_says_its_approvals_and_the_tools_it_did_not_call_on_every_arm(
    adapter: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose call a person approved, offered a tool it never called: its record, read at
    its address, says the decision and who made it, and names the tool offered and not called — on every
    arm."""
    from tests.integration.test_list_runs import AGENT, USER, asked_in

    async with Harness(config=settings(tmp_path)) as h:
        target = await target_of(h, adapter, tmp_path, [("wire", {"to": "ada"})], [wire, peek])
        wrapped = h.wrap(target, id=AGENT, framework_options=options_of(target))
        agent = arm(wrapped, [wire, peek])
        paused = await agent.run("wire ada", user=USER, thread="a", run_timeout=30)
        assert paused.interrupt is not None, paused
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="cfo")
        assert done.status is RunStatus.SUCCESS, done.error
        await asked_in(h, monkeypatch)
        monkeypatch.setattr(past_runs, "current", own_runs.current)
        said = await past_runs.read(f"/runs/{done.run_id}")
    [approvals] = [line for line in said.splitlines() if "Decisions on its calls" in line]
    assert '"decision": "APPROVE", "reviewer": "cfo"' in approvals, approvals
    [offered] = [line for line in said.splitlines() if "Tools it was offered" in line]
    unused = offered.split("Not called: ")[1]
    assert "peek" in unused and "wire" not in unused, offered


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_list_runs_narrows_by_skill_on_every_arm(
    adapter: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of the user's loaded the skill alpha (``load_skill``, as the harness saw it);
    later, in another chat, the arm's model lists their runs that used alpha, then beta: the
    first answer names that run, the second none — on every arm."""
    from tests.integration.test_list_runs import AGENT, USER, asked_in

    store = LocalRuns()  # the runs both servers read: the first's run kept for the second
    async with Harness(config=settings(tmp_path), runs=store) as h:
        loads: list[Call] = [("load_skill", {"name": "alpha"})]
        made, given = await ARMS["langgraph"](h, [], tmp_path, loads, skills=two_skills(tmp_path))
        reader = h.wrap(made, id=AGENT, without={"memory"})
        first = await arm(reader, given).run("alpha, please", user=USER, thread="a")
        assert first.status is RunStatus.SUCCESS, first.error
    plan: list[Call] = [("list_runs", {"skill": "alpha"}), ("list_runs", {"skill": "beta"})]
    async with Harness(config=settings(tmp_path), runs=store) as h:
        target = await target_of(h, adapter, tmp_path, plan, [])
        wrapped = h.wrap(target, id=AGENT, framework_options=options_of(target))
        done = await arm(wrapped, []).run("my runs?", user=USER, thread="b", run_timeout=30)
        assert done.status is RunStatus.SUCCESS, done.error
        await asked_in(h, monkeypatch)
        monkeypatch.setattr(past_runs, "current", own_runs.current)
        alpha, beta = [await past_runs.read(f"/runs/{done.run_id}/results/{n}") for n in (1, 2)]
    assert f'"id": "{first.run_id}"' in alpha, alpha
    no_beta = own_runs.NONE_WITH_SKILL.format(status="", skill="beta")
    assert no_beta in beta and first.run_id not in beta, beta
