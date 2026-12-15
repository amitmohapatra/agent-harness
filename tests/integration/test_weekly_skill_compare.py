"""A weekly skill set in chat, memory off: "run this skill every week and compare with last
week". The skill (fetch this period's figures, save them as a file, compare with the most
recent earlier result, report the difference) is scheduled with ``schedule_task``; each week
the run store fires a run into the same chat for the same user (``schedules``), and that run
compares with the previous fired run's result.

What a fired run is given of the earlier one is the files note (``tools.stored.note``: the
kept file's path ``/files/<run>/<name>``, what saved it), its commands find the file at that
path (``SandboxSource.with_files``), and ``query_result`` loads it as the table ``result``
beside this run's own results, each a table named by its tool (``tools.query.tables``). Proven
per arm of the schedule tests (``test_fired_runs_everywhere.FRAMEWORKS``: the adapters' table
and ``ReAct`` on Deep Agents), each with the skill given and a shell (``sandbox_exec`` in the
runs' folders here), less the function target, which is told no files (``stored.looks``). The
graph built by hand binds only the tools it is built with (``h.harness_tools()`` is how it
takes ``query_result``): it compares by its shell alone. The edges run on ``ReAct``."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import pytest
from claude_agent_sdk import ClaudeAgentOptions
from deepagents.backends import StateBackend

from tests.integration.test_agui_threads import events
from tests.integration.test_fired_runs_everywhere import _read
from tests.integration.test_schedules import fire
from tests.support.adapters import ARMS as ALL_ARMS
from tests.support.adapters import BUILDERS, SYSTEM, Built, _saw, options_of
from tests.support.arm import arm
from tests.support.kimi import PlannedEndpoint, needs_kimi
from tests.support.models import ScriptedChat
from tests.support.planned import FINAL, Call, PlannedChat, PlannedChatModel, _Planned
from trellis import Harness, ReAct, Settings, current, sandbox, tool
from trellis import skills as sk
from trellis.contracts import RunRecord, RunStart, RunStatus
from trellis.harness.agui.threads import Threads
from trellis.harness.files import part, scope
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.identity import conversation_key
from trellis.harness.runs import THREAD as THREAD_KEY
from trellis.harness.runs import LocalRuns
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.schedules import NO_REPORT
from trellis.harness.tools import query, stored

pytestmark = pytest.mark.host_execution

THREAD: Final = "weekly"
ASKED: Final = "Run the weekly-figures skill every week and compare with last week."
WEEKLY: Final = {"task": "run the weekly-figures skill", "when": "0 8 * * 1"}
#: Each week's figures, as the data tool returns them (six rows: a table the run keeps).
WEEK1: Final = "region,total\nnorth,120\nsouth,80\neast,95\nwest,60\ncentre,45\nisles,20\n"
WEEK2: Final = "region,total\nnorth,100\nsouth,85\neast,70\nwest,66\ncentre,40\nisles,25\n"
WEEK3: Final = "region,total\nnorth,70\nsouth,60\neast,64\nwest,50\ncentre,33\nisles,21\n"
#: The file the skill saves each week (the same name: each fire's is its own run's).
SAVED: Final = "figures.csv"
SKILL: Final = (
    "---\nname: weekly-figures\ndescription: This period's figures compared with the last.\n"
    "---\n1. Call fetch_figures for this period's figures.\n2. Save them with save_figures "
    f"as {SAVED}.\n3. Compare them with the most recent earlier {SAVED} kept in this chat "
    "(query_result over both).\n4. Report the difference.\n"
)
#: What the data tool returns now (each test starts at week 1).
DATA: dict[str, str] = {}


def total(figures: str) -> int:
    return sum(int(row["total"]) for row in csv.DictReader(io.StringIO(figures)))


def compared(now: str, then: str) -> str:
    """What ``query_result`` answers of :func:`compare_sql` for these weeks: the difference
    and last week's total, computed from the data sets."""
    return f"change,last_week\n{total(now) - total(then)},{total(then)}"


def compare_sql(table: str) -> str:
    """This week's total (the table ``table``: this run's figures) less the earlier file's."""
    return (
        f"SELECT (SELECT sum(total) FROM {table}) - (SELECT sum(total) FROM result) AS change, "
        "(SELECT sum(total) FROM result) AS last_week"
    )


@tool(side_effects="read")
def fetch_figures() -> str:
    """This period's figures, by region."""
    return DATA["now"]


@tool(side_effects="read")
async def save_figures(name: str, text: str) -> str:
    """Keep the figures as a file for the user.

    Args:
        name: The file's name.
        text: The figures, as CSV.
    """
    runtime = current()
    assert runtime is not None
    await runtime.save_file(name, text.encode(), source="save_figures")
    return f"{name} kept"


async def _react_deep(
    h: Harness,
    tools: list[Any],
    tmp: Path,
    plan: list[Call],
    *,
    system: str = SYSTEM,
    seen: list[Any] | None = None,
    skills: Any = None,
    **_: Any,
) -> Built:
    """``ReAct`` on Deep Agents (the schedule tests' ``react_deep``), given the skill."""
    model = PlannedChat(plan)
    _saw(seen, model)
    return ReAct(system_prompt=system, model=model, backend=StateBackend(), skills=skills), tools


ARMS: Final = {
    **{n: b for n, b in BUILDERS.items() if n != "function"},
    "react_deep": _react_deep,
    "openai-sandbox": ALL_ARMS["openai-sandbox"],
}
PARAMS: Final = [pytest.param(n, marks=needs_kimi) if n == "kimi" else n for n in sorted(ARMS)]


@pytest.fixture(autouse=True)
def week_one() -> Iterator[None]:
    DATA["now"] = WEEK1
    yield
    DATA.clear()


@pytest.fixture
def notes(monkeypatch: pytest.MonkeyPatch) -> dict[str, str | None]:
    """What each run was told of the files kept for its user (``stored.told``), by run."""
    told, kept = stored.told, {}

    def noted(runtime: Any, said: str | None) -> None:
        kept[runtime.run_id] = said
        told(runtime, said)

    monkeypatch.setattr(stored, "told", noted)
    return kept


def weekly_skill(tmp: Path) -> Any:
    folder = tmp / "skills" / "weekly-figures"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(SKILL)
    return sk.directory(tmp / "skills")


def replan(
    target: Any, seen: list[Any], plan: list[Call], new: list[Call], *, chat: bool = True
) -> None:
    """The arm's model makes ``new`` in its next run (in the weekly chat, or with ``chat``
    false another). ``plan`` is the calls the weekly chat's runs made so far. Memory off, a
    run is given its chat's earlier turns as text, never their tool messages: a planned model
    counts this run's results alone — but Kimi Code resumes its own session of the chat, whose
    every earlier result its endpoint reads, so its plan is the chat's so far and then
    ``new``."""
    model = seen[0] if seen else None
    if isinstance(model, PlannedEndpoint):
        model.plan = [*plan, *new] if chat else list(new)
    elif isinstance(model, PlannedChatModel):
        model.plan = list(new)
    elif isinstance(script := getattr(model, "script", None), _Planned):
        script.plan = list(new)
    elif model is not None and hasattr(model, "plan"):  # OpenAI Agents'
        model.plan = list(new)
    if isinstance(target, ClaudeAgentOptions):  # the CLI's script, read as each run starts
        script = [{"tool": n, "args": a} for n, a in new] + [{"text": FINAL}]
        target.env["FAKE_CLAUDE_SCRIPT"] = json.dumps(script)
    if chat:
        plan.extend(new)


def settings(tmp: Path) -> Settings:
    return Settings(files_url=(tmp / "files").as_uri(), host_execution="allow")


def tools_for(tmp: Path) -> list[Any]:
    """The data tool, the saver and a shell (the runs' folders here)."""
    return [fetch_figures, save_figures, sandbox(LocalFolders(tmp / "runs")).tools()]


def wrapped(h: Harness, target: Any, tools: list[Any]) -> Any:
    """The weekly agent, memory off."""
    return arm(
        h.wrap(target, id="weekly", without={"memory"}, framework_options=options_of(target)), tools
    )


async def weekly(
    h: Harness, name: str, tmp: Path, seen: list[Any], plan: list[Call]
) -> tuple[Any, Any]:
    """The arm's target and agent, given the skill and :func:`tools_for`."""
    built = tools_for(tmp)
    target, tools = await ARMS[name](h, built, tmp, plan, seen=seen, skills=weekly_skill(tmp))
    return target, wrapped(h, target, tools)


async def scheduled(h: Harness, agent: Any, user: str = "ada") -> str:
    said = await agent.run(ASKED, user=user, thread=THREAD)
    assert said.status is RunStatus.SUCCESS, said.error
    [schedule] = (await h.runs.schedules.list(on_behalf_of=user)).items
    assert schedule.metadata[THREAD_KEY] == THREAD, schedule.metadata
    return schedule.schedule_id


def kept_at(record: RunRecord, user: str = "ada", thread: str = THREAD) -> str:
    """Where a run's files are kept: its chat's, its run's."""
    return scope("default", user, conversation_key("default", user, thread), record.run_id)


def path_of(record: RunRecord, name: str = SAVED) -> str:
    """Where a run of the same chat reads a file ``record``'s run kept."""
    return f"{stored.PREFIX}/{record.run_id}/{name}"


async def delivered(agent: Any, until: str, user: str = "ada") -> dict[str, str]:
    """The chat's thread as its user sees it (``Threads``: every run of the thread, fired runs
    included), replayed until ``until`` finished: each run's text, by run."""
    stream = Threads(agent).stream(LOCAL_TENANT, user, THREAD, None)
    texts: dict[str, str] = {}
    try:
        while True:
            [(_, event)] = await events(stream, 1)
            if event.get("type") == "TEXT_MESSAGE_CONTENT":
                run = str(event.get("runId") or "")
                texts[run] = texts.get(run, "") + str(event.get("delta", ""))
            if event.get("type") == "RUN_FINISHED" and event.get("runId") == until:
                return texts
    finally:
        await stream.aclose()


# ------------------------------------------------------------------ the scenario, every arm
@pytest.mark.parametrize("name", PARAMS)
async def test_the_second_weekly_run_compares_with_the_first_runs_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, notes: dict[str, str | None], name: str
) -> None:
    monkeypatch.chdir(tmp_path)  # a CLI given no folder works in this process's
    seen: list[Any] = []
    plan: list[Call] = [("schedule_task", WEEKLY)]
    async with Harness(config=settings(tmp_path)) as h:
        target, agent = await weekly(h, name, tmp_path, seen, plan)
        # 1. the user asks in chat: the model schedules it, for this user and chat
        sid = await scheduled(h, agent)

        # 2. week 1: the run fetches the figures and saves them (the skill's step)
        save: Call = ("save_figures", {"name": SAVED, "text": WEEK1})
        replan(target, seen, plan, [("fetch_figures", {}), save])
        first = await fire(h, agent, sid)
        assert first.status is RunStatus.SUCCESS, first.error
        assert (first.thread_id, first.on_behalf_of) == (THREAD, "ada")
        assert notes[first.run_id] is None  # nothing earlier to be told of
        assert not seen or "weekly-figures" in _read(seen[0])  # the skill, offered
        assert await h.files.read(kept_at(first), SAVED) == WEEK1.encode()

        # 3. week 2: other figures; the run is given week 1's file, by its path and its run
        DATA["now"] = WEEK2
        # where its commands find it (``stored.placed_at``): a sandbox's /files, or the .files
        # of the folder a CLI works in on this machine
        folder = agent.adapter.workdir(target, {}) if hasattr(agent.adapter, "workdir") else None
        where = stored.PREFIX if folder is None else f"{folder.as_posix()}/{query.FILES_FOLDER}"
        copy = f"cp {where}/{first.run_id}/{SAVED} outputs/last.csv"
        shell: Call = ("sandbox_exec", {"command": copy})
        sql = compare_sql("fetch_figures_2")  # the table this run's fetch was said to be
        compare: Call = ("query_result", {"file_path": path_of(first), "sql": sql})
        compares = [shell] if name == "graph" else [shell, compare]
        replan(target, seen, plan, [("fetch_figures", {}), *compares])
        second = await fire(h, agent, sid)
        assert second.status is RunStatus.SUCCESS, second.error
        told = str(notes[second.run_id])
        assert f"- {path_of(first)} (" in told and "by save_figures" in told, told
        # it names only the readers the run is offered: a graph built by hand binds neither
        readers = name != "graph"
        assert ("read_file(" in told, "query_result(" in told) == (readers, readers), told
        assert stored.PLACED.format(where=where) in told, told
        # its shell read week 1's file where it was told it is
        assert await h.files.read(kept_at(second), "last.csv") == WEEK1.encode()
        if name != "graph":  # a graph built by hand binds no query_result of the harness's
            assert compared(WEEK2, WEEK1) in str(second.output), second.output

        # both replies are in the chat the user sees
        shown = await delivered(agent, until=second.run_id)
        assert str(first.output) in shown[first.run_id], shown
        assert str(second.output) in shown[second.run_id], shown

        # 4. another user's chat of the same name, and the user's other chat: neither is told
        # of week 1's file, and its path guessed reads nothing
        guess: list[Call] = [("sandbox_exec", {"command": "cp /files/*/*.csv outputs/"})]
        if name != "graph":
            rows = {"file_path": path_of(first), "sql": "SELECT * FROM result"}
            guess.append(("query_result", rows))
        # another chat's files are listed by read_file alone: none told where none is bound
        elsewhere = stored.ELSEWHERE if readers else None
        for user, thread, note in (("bob", THREAD, None), ("ada", "other", elsewhere)):
            replan(target, seen, plan, guess, chat=False)
            other = await agent.run("compare with last week", user=user, thread=thread)
            assert other.status is RunStatus.SUCCESS, other.error
            assert notes[other.run_id] == note, notes[other.run_id]
            assert await h.files.files(kept_at(other, user, thread)) == []
            assert "north,120" not in str(other.answer), other.answer
            # OpenAI Agents is offered the readers only with something to read (results.kept)
            openai = name in ("openai_agents", "openai-sandbox")
            offered = name != "graph" and not (openai and note is None)
            if offered:
                missing = stored.MISSING.format(path=path_of(first))
                assert missing in str(other.answer), other.answer


async def test_a_graph_built_by_hand_is_told_of_the_readers_it_binds(
    tmp_path: Path, notes: dict[str, str | None]
) -> None:
    """The files note names the readers a run is offered, from its tools: a graph built by
    hand binding the harness's tools (``h.harness_tools()``: ``read_file``, ``query_result``)
    is told of both, as a run the harness offers them is."""
    from langchain_core.messages import SystemMessage
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    async with Harness(config=settings(tmp_path)) as h:
        chat = await Chat.set(h, tmp_path)
        first = await chat.week(WEEK1, saved(WEEK1))
        model = PlannedChatModel(plan=[])
        built = await h.harness_tools()
        bound = model.bind_tools(built)

        async def think(state: MessagesState) -> dict[str, Any]:
            return {"messages": [await bound.ainvoke([SystemMessage(SYSTEM), *state["messages"]])]}

        graph = StateGraph(MessagesState)
        graph.add_node("model", think)
        graph.add_node("tools", ToolNode(built))
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", tools_condition)
        graph.add_edge("tools", "model")
        agent = h.wrap(graph.compile(), id="reader", without={"memory"})
        asked = await agent.run("what did last week's file say?", user="ada", thread=THREAD)
    assert asked.status is RunStatus.SUCCESS, asked.error
    told = str(notes[asked.run_id])
    assert f"- {path_of(first)} (" in told, told
    assert "read_file(file_path=...)" in told and "query_result(file_path=..." in told, told


CLIS: Final = [n for n in PARAMS if getattr(n, "values", (n,))[0] in ("claude_agent_sdk", "kimi")]


@pytest.mark.parametrize("name", CLIS)
async def test_a_cli_run_given_the_file_leaves_no_files_folder_in_its_folder(
    tmp_path: Path, notes: dict[str, str | None], name: str
) -> None:
    """A CLI's run finds week 1's file as a copy at ``<its folder>/.files/<run>/<name>``
    (``stored.PLACED``); as the run ends the copies go and the ``.files`` folder with them: the
    folder it works in (the developer's own, not this process's) is left as it was."""
    seen: list[Any] = []
    plan: list[Call] = [("schedule_task", WEEKLY)]
    async with Harness(config=settings(tmp_path)) as h:
        built = tools_for(tmp_path)
        skills = weekly_skill(tmp_path)
        target, tools = await ARMS[name](h, built, tmp_path, plan, seen=seen, skills=skills)
        if isinstance(target, ClaudeAgentOptions):  # Kimi's works in its own folder already
            target.cwd = tmp_path / "claude-work"
            target.cwd.mkdir()
        agent = wrapped(h, target, tools)
        folder = agent.adapter.workdir(target, {})
        assert folder is not None and folder.is_relative_to(tmp_path), folder
        sid = await scheduled(h, agent)
        replan(target, seen, plan, [("fetch_figures", {}), saved(WEEK1)])
        first = await fire(h, agent, sid)
        assert not (folder / query.FILES_FOLDER).exists()  # nothing to place: none made
        copy = f"cp {folder}/{query.FILES_FOLDER}/{first.run_id}/{SAVED} outputs/last.csv"
        replan(target, seen, plan, [("fetch_figures", {}), ("sandbox_exec", {"command": copy})])
        second = await fire(h, agent, sid)
        assert second.status is RunStatus.SUCCESS, second.error
        assert stored.PLACED.format(where=f"{folder}/{query.FILES_FOLDER}") in str(
            notes[second.run_id]
        )
        assert await h.files.read(kept_at(second), "last.csv") == WEEK1.encode()  # it was there
    assert not (folder / query.FILES_FOLDER).exists(), list((folder / query.FILES_FOLDER).iterdir())


# ------------------------------------------------------------------ the edges, on ReAct
def saved(figures: str) -> Call:
    return ("save_figures", {"name": SAVED, "text": figures})


def comparing(record: RunRecord, table: str, sql: Any = compare_sql) -> Call:
    """``query_result`` of ``record``'s kept file beside this run's figures (``table``)."""
    return ("query_result", {"file_path": path_of(record), "sql": sql(table)})


class Chat:
    """The weekly chat on ``ReAct``, set in chat: its harness, model, agent and schedule."""

    def __init__(self, h: Harness, tmp: Path, target: Any, seen: list[Any], plan: list[Call]):
        self.h, self.tmp, self.target, self.seen, self.plan = h, tmp, target, seen, plan
        self.agent = wrapped(h, target, tools_for(tmp))
        self.sid = ""

    @classmethod
    async def set(cls, h: Harness, tmp: Path, **schedule: Any) -> Chat:
        seen: list[Any] = []
        plan: list[Call] = [("schedule_task", {**WEEKLY, **schedule})]
        target, _ = await ARMS["react"](h, [], tmp, plan, seen=seen, skills=weekly_skill(tmp))
        chat = cls(h, tmp, target, seen, plan)
        chat.sid = await scheduled(h, chat.agent)
        return chat

    def restarted(self, h: Harness) -> Chat:
        """The same chat served by another harness (``h``: a restart)."""
        chat = Chat(h, self.tmp, self.target, self.seen, self.plan)
        chat.sid = self.sid
        return chat

    async def week(self, figures: str, *calls: Call) -> RunRecord:
        """A fire of the schedule: the data tool returns ``figures``; the run fetches them,
        then makes ``calls``."""
        DATA["now"] = figures
        replan(self.target, self.seen, self.plan, [("fetch_figures", {}), *calls])
        record = await fire(self.h, self.agent, self.sid)
        assert record.status is RunStatus.SUCCESS, record.error
        return record

    def sent(self) -> str:
        """What the model was sent last."""
        return json.dumps(self.seen[0].requests[-1]["messages"])


async def test_the_first_weekly_run_is_told_of_no_earlier_result(
    tmp_path: Path, notes: dict[str, str | None]
) -> None:
    """(a) The first fire has nothing earlier: it is told of no file, and a made-up earlier
    path reads as no file kept, said plainly."""
    made_up = f"{stored.PREFIX}/run_0123456789abcdef/{SAVED}"
    async with Harness(config=settings(tmp_path)) as h:
        chat = await Chat.set(h, tmp_path)
        query = ("query_result", {"file_path": made_up, "sql": compare_sql("fetch_figures")})
        first = await chat.week(WEEK1, saved(WEEK1), query)
    assert notes[first.run_id] is None
    assert stored.MISSING.format(path=made_up) in str(first.output), first.output


async def test_a_deleted_earlier_file_is_said_gone_not_read(
    tmp_path: Path, notes: dict[str, str | None]
) -> None:
    """(b) Week 1's file was deleted before week 2: the run is told it is gone (its record
    left), and reading it says so — no week 1 figures."""
    async with Harness(config=settings(tmp_path)) as h:
        chat = await Chat.set(h, tmp_path)
        first = await chat.week(WEEK1, saved(WEEK1))
        await h.files.remove(kept_at(first), SAVED)
        second = await chat.week(WEEK2, comparing(first, "fetch_figures_2"))
    told = str(notes[second.run_id])
    assert f"- {path_of(first)}: deleted, no longer kept (" in told, told
    gone = f"Error: {path_of(first)} was deleted: it is no longer kept."
    assert gone in str(second.output), second.output
    assert "last_week" not in str(second.output) and "north,120" not in str(second.output)


async def test_the_second_weekly_run_after_a_restart_still_compares(
    tmp_path: Path, notes: dict[str, str | None]
) -> None:
    """(c) Week 2 fires on a new harness sharing only the run store and the file store: it is
    told of week 1's file and compares with it. (Its own figures are ``fetch_figures_2``
    there too: week 1's fire, a turn of the chat, hands its kept result on as ``fetch_figures``.)"""
    runs = LocalRuns()
    async with Harness(config=settings(tmp_path), runs=runs) as h:
        chat = await Chat.set(h, tmp_path)
        first = await chat.week(WEEK1, saved(WEEK1))
    async with Harness(config=settings(tmp_path), runs=runs) as h:
        second = await chat.restarted(h).week(WEEK2, comparing(first, "fetch_figures_2"))
    assert f"- {path_of(first)} (" in str(notes[second.run_id]), notes[second.run_id]
    assert compared(WEEK2, WEEK1) in str(second.output), second.output


#: What the run reports when the total dropped more than 10% (the condition holds).
DROPPED: Final = "dropped"


def verdict_sql(table: str) -> str:
    """Whether this week's total dropped more than 10% from the earlier file's, the
    difference and last week's total."""
    return (
        f"SELECT CASE WHEN n.t < 0.9 * l.t THEN '{DROPPED}' ELSE 'held' END AS verdict, "
        "n.t - l.t AS change, l.t AS last_week "
        f"FROM (SELECT sum(total) AS t FROM {table}) n, (SELECT sum(total) AS t FROM result) l"
    )


class Reports(_Planned):
    """A planned model that, once ``judging``, answers ``NO_REPORT`` unless the last result it
    read says the drop (:data:`DROPPED`): the model judges the condition from the query."""

    judging = False

    def next(self, body: dict[str, Any]) -> Any:
        turn = super().next(body)
        if self.judging and isinstance(turn, str) and DROPPED not in turn:
            return NO_REPORT
        return turn


async def test_a_condition_on_the_comparison_delivers_only_the_week_it_holds(
    tmp_path: Path,
) -> None:
    """(d) "Only if the total dropped more than 10%": week 2 (down under 10%) is not delivered
    to the chat; week 3 (down more) is, with the comparison."""
    assert 0.9 * total(WEEK1) <= total(WEEK2) and total(WEEK3) < 0.9 * total(WEEK2)
    condition = "the total dropped more than 10% since last week"
    async with Harness(config=settings(tmp_path)) as h:
        seen: list[Any] = []
        plan: list[Call] = [("schedule_task", {**WEEKLY, "condition": condition})]
        script = Reports(plan, FINAL)
        model = ScriptedChat(script=script)
        _saw(seen, model)
        target = ReAct(system_prompt=SYSTEM, model=model, skills=weekly_skill(tmp_path))
        chat = Chat(h, tmp_path, target, seen, plan)
        chat.sid = await scheduled(h, chat.agent)
        script.judging = True
        first = await chat.week(WEEK1, saved(WEEK1))
        second = await chat.week(
            WEEK2, saved(WEEK2), comparing(first, "fetch_figures_2", verdict_sql)
        )
        third = await chat.week(
            WEEK3, saved(WEEK3), comparing(second, "fetch_figures_3", verdict_sql)
        )
        assert (first.output, second.output) == (NO_REPORT, NO_REPORT)
        change = total(WEEK3) - total(WEEK2)
        assert f"{DROPPED},{change},{total(WEEK2)}" in str(third.output), third.output
        shown = await delivered(chat.agent, until=third.run_id)
    assert str(third.output) in shown[third.run_id], shown
    assert first.run_id not in shown and second.run_id not in shown, shown


@pytest.mark.parametrize(
    ("rows", "restart", "table"),
    [(6, False, True), (6, True, True), (3, False, False)],
    ids=["kept-table", "after-restart", "few-rows"],
)
async def test_without_a_saved_file_week_two_is_given_week_ones_reply(
    tmp_path: Path, notes: dict[str, str | None], rows: int, restart: bool, table: bool
) -> None:
    """(e) The skill saves no file, week 1's result small (far under the large-result
    threshold). Week 2's note names no file, but week 1's fire is a turn of its chat: memory
    off, the replay gives week 2 that turn's reply (here it repeats the figures it fetched).
    A result of five rows or more (``results.TABLE_ROWS``) is also handed on, in the same
    process or after a restart, as the table ``fetch_figures`` (week 1's, this run's own being
    ``fetch_figures_2``): a name week 2 is never told; with fewer rows, no table at all."""
    weeks = ["\n".join(w.splitlines()[: rows + 1]) + "\n" for w in (WEEK1, WEEK2)]
    runs = LocalRuns()
    async with Harness(config=settings(tmp_path), runs=runs) as h:
        chat = await Chat.set(h, tmp_path)
        first = await chat.week(weeks[0])
        query = ("query_result", {"sql": "SELECT sum(total) AS last_week FROM fetch_figures"})
        if restart:
            async with Harness(config=settings(tmp_path), runs=runs) as again:
                second = await chat.restarted(again).week(weeks[1], query)
        else:
            second = await chat.week(weeks[1], query)
        told = chat.sent()
    assert notes[second.run_id] is None
    assert json.dumps(str(first.output)) in told, told  # week 1's reply, whole
    output = str(second.output)
    if table:
        assert f"last_week\n{total(weeks[0])}" in output, output
    else:
        assert "there is no table fetch_figures" in output, output


async def test_the_third_weekly_run_compares_with_the_most_recent(
    tmp_path: Path, notes: dict[str, str | None]
) -> None:
    """(f) Three fires: the third is told of both earlier files, the most recent first, and
    compares with it (week 2), not week 1."""
    async with Harness(config=settings(tmp_path)) as h:
        chat = await Chat.set(h, tmp_path)
        first = await chat.week(WEEK1, saved(WEEK1))
        second = await chat.week(WEEK2, saved(WEEK2))
        third = await chat.week(WEEK3, saved(WEEK3), comparing(second, "fetch_figures_3"))
    told = str(notes[third.run_id])
    newest, older = told.find(f"- {path_of(second)} ("), told.find(f"- {path_of(first)} (")
    assert -1 < newest < older, told
    assert compared(WEEK3, WEEK2) in str(third.output), third.output


async def test_the_same_users_other_chat_reads_it_only_by_its_chats_path(
    tmp_path: Path, notes: dict[str, str | None]
) -> None:
    """The user's other chat is told only that other chats have files (``ELSEWHERE``); the
    path of this chat (``/files/<run>/<name>``) reads nothing there, and the path naming the
    weekly chat (``/files/<chat>/<run>/<name>``, as ``read_file("/files")`` lists it) reads
    it: the user's own file, by design (``tools.stored``)."""
    async with Harness(config=settings(tmp_path)) as h:
        chat = await Chat.set(h, tmp_path)
        first = await chat.week(WEEK1, saved(WEEK1))
        folder = part(conversation_key("default", "ada", THREAD))
        long = f"{stored.PREFIX}/{folder}/{first.run_id}/{SAVED}"
        reads = [
            ("query_result", {"file_path": path, "sql": "SELECT sum(total) AS t FROM result"})
            for path in (path_of(first), long)
        ]
        said = []
        for read in reads:
            replan(chat.target, chat.seen, chat.plan, [read], chat=False)
            other = await chat.agent.run("and last week?", user="ada", thread="other")
            assert notes[other.run_id] == stored.ELSEWHERE
            said.append(str(other.answer))
    assert stored.MISSING.format(path=path_of(first)) in said[0], said[0]
    assert f"t\n{total(WEEK1)}" in said[1], said[1]


#: The arms whose chat the harness replays from the run store, memory off (the others keep
#: it in the framework's own thread).
#: The chat's next question, after a weekly run.
LATER: Final = "what did last week's run say?"
REPLAYED: Final = [n for n in PARAMS if getattr(n, "values", (n,))[0] in
                   ("react", "react_deep", "openai_agents", "claude_agent_sdk", "kimi")]  # fmt: skip


def history_given(seen: list[Any]) -> str:
    """What the arm's model was given of its chat: everything it was sent; Claude Code's, the
    prompts of the session it resumed (the scripted CLI's record: ``earlier``)."""
    if isinstance(seen[0], Path):
        return json.dumps(json.loads(seen[0].read_text()).get("earlier"))
    return _read(seen[0])


@pytest.mark.parametrize("restart", [False, True], ids=["same-server", "after-restart"])
@pytest.mark.parametrize("name", REPLAYED)
async def test_a_weekly_runs_reply_is_in_the_history_the_chats_next_turn_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, restart: bool
) -> None:
    """The schedules' claim, memory off: "its reply is in that chat's history" — the turn a
    schedule fired is a turn of its owner's chat, given to the chat's next turn (the run
    store's replay, ADR 0005; a CLI's session goes on from it), on this server or after a
    restart."""
    monkeypatch.chdir(tmp_path)
    seen: list[Any] = []
    plan: list[Call] = [("schedule_task", WEEKLY)]
    runs = LocalRuns()
    async with Harness(config=settings(tmp_path), runs=runs) as h:
        target, agent = await weekly(h, name, tmp_path, seen, plan)
        sid = await scheduled(h, agent)
        replan(target, seen, plan, [("fetch_figures", {})])
        first = await fire(h, agent, sid)
        assert first.status is RunStatus.SUCCESS, first.error
        replan(target, seen, plan, [])
        asked = None if restart else await agent.run(LATER, user="ada", thread=THREAD)
    if asked is None:
        async with Harness(config=settings(tmp_path), runs=runs) as again:
            later = wrapped(again, target, tools_for(tmp_path))
            asked = await later.run(LATER, user="ada", thread=THREAD)
    assert asked.status is RunStatus.SUCCESS, asked.error
    given = history_given(seen)
    # its reply ("Done. region,total..."); a CLI's session: the fired run's own prompt
    said = "Scheduled task:" if isinstance(seen[0], Path) else str(first.output).splitlines()[0]
    assert said in given, given[-3000:]


async def test_another_users_fire_or_a_run_of_no_user_is_not_this_users_history(
    tmp_path: Path,
) -> None:
    """A fire is its schedule's owner's turn only: bob's schedule firing into his chat named
    alike, and a run of the thread with no user that no schedule fired (on behalf of ada all
    the same), are not given to ada's chat."""
    async with Harness(config=settings(tmp_path)) as h:
        chat = await Chat.set(h, tmp_path)
        DATA["now"] = WEEK1
        replan(chat.target, chat.seen, chat.plan, [("schedule_task", WEEKLY)], chat=False)
        await chat.agent.run(ASKED, user="bob", thread=THREAD)
        [bobs] = (await h.runs.schedules.list(on_behalf_of="bob")).items
        replan(chat.target, chat.seen, chat.plan, [("fetch_figures", {})], chat=False)
        fired = await h.runs.schedules.fire(bobs.schedule_id)
        assert await h.worker([chat.agent]).run_once() is True
        theirs = await h.runs.get(fired.run_id)
        assert theirs is not None and theirs.on_behalf_of == "bob" and theirs.output
        stray = await h.runs.start(RunStart(
            tenant_id=theirs.tenant_id, agent_id=theirs.agent_id, thread_id=THREAD,
            on_behalf_of="ada", input="userless", metadata={},
        ))  # fmt: skip
        await h.runs.finish(stray.run_id, RunStatus.SUCCESS, output="Not ada's turn.")
        asked = await chat.agent.run("what did my runs say?", user="ada", thread=THREAD)
        assert asked.status is RunStatus.SUCCESS, asked.error
        given = chat.sent()
    assert "Not ada" not in given and "userless" not in given, given
    assert str(theirs.output).splitlines()[0] not in given, given


# ------------------------------------------------------------------ the previous fire, kept
@pytest.mark.parametrize("name", PARAMS)
async def test_the_second_fire_is_told_of_the_first_and_reads_all_it_produced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A fire starts told of its schedule's previous fire (``own_runs.PREVIOUS``: its run and
    its address), on every arm offered read_file (a graph built by hand binds none: told
    nothing); the first fire is told of none. What that fire produced is read at its
    addresses — its manifest, its fetched figures whole — and compared in one query with this
    fire's own (``tools.past_runs``), with no file saved by the skill."""
    monkeypatch.chdir(tmp_path)
    seen: list[Any] = []
    plan: list[Call] = [("schedule_task", WEEKLY)]
    async with Harness(config=settings(tmp_path)) as h:
        target, agent = await weekly(h, name, tmp_path, seen, plan)
        sid = await scheduled(h, agent)
        replan(target, seen, plan, [("fetch_figures", {})])
        first = await fire(h, agent, sid)
        assert first.status is RunStatus.SUCCESS, first.error
        before = _read(seen[0])
        DATA["now"] = WEEK2
        at = f"/runs/{first.run_id}"
        sql = (
            "SELECT (SELECT sum(total) FROM fetch_figures_2) - (SELECT sum(total) FROM result) "
            "AS change, (SELECT sum(total) FROM result) AS last_week"
        )
        later: list[Call] = [("fetch_figures", {}), ("read_file", {"file_path": at})]
        if name != "graph":  # a graph built by hand binds no reader of the harness's
            later.append(("query_result", {"file_path": f"{at}/results/1", "sql": sql}))
        replan(target, seen, plan, later)
        second = await fire(h, agent, sid)
        assert second.status is RunStatus.SUCCESS, second.error
        told = _read(seen[0])
    assert "Its previous fire" not in before  # the first fire: nothing earlier
    if name == "graph":  # it binds no reader of the harness's: told of no address it cannot read
        assert "Its previous fire" not in told[len(before) :]
        return
    assert f'"/runs/{first.run_id}' in told.replace('\\"', '"'), told[-2000:]
    assert "Its previous fire, run " + first.run_id in told, told[-2000:]
    assert compared(WEEK2, WEEK1) in str(second.output), second.output
