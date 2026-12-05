"""A large result a conversation's turn saved stays readable in its later turns (ADV-6): the
history names its path (``/large_tool_results/...``), and a follow-up's ``query_result`` or
``read_file`` on it finds it — on ``ReAct``, a ``create_agent`` graph with ``middleware()`` and
OpenAI Agents, as Deep Agents keeps its files in the thread's state. Kept in this process per
conversation (``Agent.results``), and on any server after a restart (F-36) by the reference the
turn's run keeps past its end (``Journal.result_refs``: its text a run artifact), never another
user's or another thread's, as long as the run that kept it is; a path no longer kept says so
and how to fetch it again (``results.GONE``)."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from agents import Agent
from langchain.agents import create_agent

from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import Harness, ReAct, Result, Settings, middleware, tool
from trellis.contracts import ArtifactRef, RunStart, RunStatus
from trellis.harness.history import Said, Speaker
from trellis.harness.journal import Journal, content_key
from trellis.harness.middleware import RunCheckpointer
from trellis.harness.runs import KEEP_FINISHED, LocalArtifacts, LocalRuns
from trellis.harness.tools import query, results
from trellis.runs import PayloadTooLargeError

ROWS = 6000
TEXT = "sku,stock\n" + "\n".join(f"S{n:05d},{n % 13}" for n in range(ROWS))
PATH = f"{results.PREFIX}/{content_key('result', TEXT)}"
COUNT = sum(1 for n in range(ROWS) if n % 13 < 2)
SQL = "SELECT count(*) AS low FROM result WHERE stock < 2"
FOLLOW_UP: list[Any] = [("query_result", {"file_path": PATH, "sql": SQL}), "counted"]
#: What a turn is told of a path its conversation does not keep (``query.GONE``).
GONE = "not a result this conversation keeps"
PRICES = "sku,price\n" + "\n".join(f"S{n:05d},{n % 97}.50" for n in range(ROWS))
PRICES_PATH = f"{results.PREFIX}/{content_key('result', PRICES)}"
#: The second large result's count (``priced``), queried as the first's is.
DEAR = sum(1 for n in range(ROWS) if n % 97 + 0.5 > 90)
PRICED: list[Any] = [
    (
        "query_result",
        {"file_path": PRICES_PATH, "sql": "SELECT count(*) AS dear FROM result WHERE price > 90"},
    ),
    "priced",
]


@tool(side_effects="read")
def stock_list() -> str:
    """Every SKU's stock."""
    return TEXT


@tool(side_effects="read")
def price_list() -> str:
    """Every SKU's price."""
    return PRICES


async def restarted(
    runs: LocalRuns, target: Any, *turns: tuple[str, str, str], id: str = "kept"
) -> list[Result]:
    """Each turn (its message, user and thread) on a server of its own — another harness on the
    same run store, as after a restart, holding nothing of the turns before — and how each
    ended."""
    ended = []
    for asked, user, thread in turns:
        async with Harness(config=Settings(), runs=runs) as harness:
            agent = arm(harness.wrap(target, id=id, without={"memory"}), [stock_list, price_list])
            ended.append(await agent.run(asked, user=user, thread=thread))
            assert ended[-1].status is RunStatus.SUCCESS, ended[-1].error
    return ended


def targets() -> dict[str, tuple[Any, Any]]:
    """Each adapter's target, scripted over two turns: the large fetch, then a query on it."""
    turns: list[Any] = [("stock_list", {}), "saved", *FOLLOW_UP]
    react = ScriptedChat(list(turns))
    graph = ScriptedChatModel(turns=list(turns))
    openai = ScriptedModel(list(turns))
    return {
        "react": (ReAct(system_prompt="s", model=react), react),
        "middleware": (
            create_agent(graph, tools=[], middleware=middleware(), checkpointer=RunCheckpointer()),
            graph,
        ),
        "openai_agents": (Agent(name="stock", instructions="s", model=openai), openai),
    }


def said(model: Any) -> str:
    kept = getattr(model, "seen", None) or getattr(model, "inputs", None) or model.requests
    return str(kept[-1])


@pytest.mark.parametrize("framework", ["react", "middleware", "openai_agents"])
async def test_a_result_saved_in_one_turn_is_queried_in_the_next(
    harness: Harness, framework: str
) -> None:
    target, model = targets()[framework]
    agent = arm(harness.wrap(target, id=f"kept-{framework}", without={"memory"}), [stock_list])
    first = await agent.run("list the stock", user="ada", thread="t1")
    assert first.status is RunStatus.SUCCESS, first.error
    second = await agent.run("how many are low?", user="ada", thread="t1")
    assert second.status is RunStatus.SUCCESS, second.error
    told = said(model)
    assert f"low\\n{COUNT}" in told, told[-600:]


@pytest.mark.parametrize("framework", ["react", "middleware", "openai_agents"])
async def test_a_result_kept_in_one_turn_is_queried_in_the_next_after_a_restart(
    framework: str,
) -> None:
    """F-36: the server restarts between the two turns (another harness on the same run store,
    which kept nothing of the first): the next turn reads the result by the reference its first
    turn's run keeps — the run's journal holds that reference only, the text is a run artifact."""
    target, model = targets()[framework]
    runs = LocalRuns()
    asked = (("list the stock", "ada", "t1"), ("how many are low?", "ada", "t1"))
    ended = await restarted(runs, target, *asked, id=f"kept-{framework}")
    told = said(model)
    assert f"low\\n{COUNT}" in told, told[-600:]
    record = await runs.get(ended[0].run_id)
    assert record is not None
    kept = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
    assert kept.results == {} and list(kept.result_refs) == [PATH]
    ref = kept.result_refs[PATH]
    assert ref.run_id == ended[0].run_id and ref.tool == "stock_list"
    stored = await runs.artifacts.download(ref.artifact.artifact_id, tenant=record.tenant_id)
    assert stored == TEXT.encode()
    await runs.aclose()


async def test_another_thread_or_user_does_not_read_it(harness: Harness) -> None:
    model = ScriptedChat([("stock_list", {}), "saved", *FOLLOW_UP, *FOLLOW_UP])
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id="scoped"), [stock_list])
    await agent.run("list the stock", user="ada", thread="t1")
    for user, thread in (("ada", "t2"), ("bob", "t1")):
        await agent.run("how many are low?", user=user, thread=thread)
        told = said(model)
        assert "not a result this conversation keeps" in told, told[-400:]


async def test_after_a_restart_another_thread_or_user_does_not_read_it() -> None:
    """Read by its reference for the same tenant, user and chat only: after a restart the
    user's other chat, and another user's chat named alike, are told it is not kept; the chat
    that kept it reads it."""
    model = ScriptedChat([("stock_list", {}), "saved", *FOLLOW_UP * 3])
    target, runs = ReAct(system_prompt="s", model=model), LocalRuns()
    await restarted(runs, target, ("list the stock", "ada", "t1"))
    read = f"low\\n{COUNT}"
    for user, thread, told in (("ada", "t2", GONE), ("bob", "t1", GONE), ("ada", "t1", read)):
        await restarted(runs, target, ("how many are low?", user, thread))
        assert told in said(model), (user, thread, said(model)[-400:])


@pytest.mark.parametrize(("finished", "told"), [(KEEP_FINISHED, f"low\\n{COUNT}"), (1, GONE)])
async def test_it_is_kept_as_long_as_the_run_that_kept_it_is(finished: int, told: str) -> None:
    """A turn that read nothing hands it on all the same: the third turn reads it after two
    restarts. Once the run store forgets the run that kept it (``LocalRuns`` keeps its newest
    finished runs, with their artifacts; agent-runs a run's artifacts for their retention), it
    is gone with that run, though the turn after it still names it."""
    model = ScriptedChat([("stock_list", {}), "saved", "fine", *FOLLOW_UP])
    target, runs = ReAct(system_prompt="s", model=model), LocalRuns(keep_finished=finished)
    turns = ("list the stock", "thanks", "how many are low?")
    await restarted(runs, target, *((asked, "ada", "t1") for asked in turns))
    assert told in said(model), said(model)[-400:]


async def test_a_result_whose_run_is_forgotten_is_said_gone_with_the_tool_that_returned_it() -> (
    None
):
    """The run store let go of the run that kept it: the turn that reads its path is told it is
    not kept any more and which tool returned it, which runs again if called; another
    conversation's path (``ada`` in ``t2``) was never this one's: no tool to call again."""
    model = ScriptedChat([("stock_list", {}), "saved", "fine", *FOLLOW_UP, *FOLLOW_UP])
    target, runs = ReAct(system_prompt="s", model=model), LocalRuns(keep_finished=1)
    turns = ("list the stock", "thanks", "how many are low?")
    await restarted(runs, target, *((asked, "ada", "t1") for asked in turns))
    told = said(model)
    assert query.GONE.format(path=PATH, tool="stock_list") in told, told[-600:]
    await restarted(runs, target, ("how many are low?", "ada", "t2"))
    told = said(model)
    assert query.NOT_KEPT.format(path=PATH) in told and "again" not in told[-400:], told[-600:]


async def test_a_run_that_kept_nothing_ending_after_the_turn_hides_nothing() -> None:
    """A run of the chat that kept no checkpoint and ended after the turn that kept the result
    (a sub-agent's call, a helper the turn left at work) is passed over: the next turn reads
    what the newest turn that kept one handed on."""
    model = ScriptedChat([("stock_list", {}), "saved", *FOLLOW_UP])
    target, runs = ReAct(system_prompt="s", model=model), LocalRuns()
    (first,) = await restarted(runs, target, ("list the stock", "ada", "t1"))
    record = await runs.get(first.run_id)
    assert record is not None
    helper = RunStart(
        run_id="run_helper",
        tenant_id=record.tenant_id,
        agent_id=record.agent_id,
        thread_id=record.thread_id,
        user_id="ada",
        parent_run_id=first.run_id,
        input="help",
    )
    await runs.start(helper)
    await runs.finish(helper.run_id, RunStatus.SUCCESS, output="helped")
    await restarted(runs, target, ("how many are low?", "ada", "t1"))
    assert f"low\\n{COUNT}" in said(model), said(model)[-400:]


async def test_the_newest_are_handed_on_as_far_as_one_query_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a chat hands on is bounded as what this process keeps of it is
    (``results.KEPT_CHARS``: every result is a table of a query, which loads them all): the
    newest first, so past the bound an older result is gone and the newer one reads."""
    monkeypatch.setattr(results, "KEPT_CHARS", len(PRICES) + len(TEXT) // 2)
    model = ScriptedChat(
        [("stock_list", {}), "saved", ("price_list", {}), "saved", *FOLLOW_UP, *PRICED]
    )
    target, runs = ReAct(system_prompt="s", model=model), LocalRuns()
    turns = ("list the stock", "list the prices", "how many are low?", "how many are dear?")
    for asked in turns:
        await restarted(runs, target, (asked, "ada", "t1"))
        if asked == turns[2]:
            assert GONE in said(model), said(model)[-400:]
    assert f"dear\\n{DEAR}" in said(model), said(model)[-400:]


class Faulty(LocalRuns):
    """A run store that takes no artifact (``refused``: past its bound on one) or reads no
    payload object (``unread``: a journal's objects swept, the store out of reach)."""

    def __init__(self) -> None:
        super().__init__()
        self.refused = self.unread = False
        self.artifacts = FaultyArtifacts(self)


class FaultyArtifacts(LocalArtifacts):
    def __init__(self, runs: Faulty) -> None:
        super().__init__(runs)
        self.faulty = runs

    async def upload(self, run_id: str, data: bytes, **given: Any) -> ArtifactRef:
        if self.faulty.refused:
            raise PayloadTooLargeError("an artifact is at most 50 MiB", code="PAYLOAD_TOO_LARGE")
        return await super().upload(run_id, data, **given)

    async def get_payloads(self, refs: Any, *, tenant: str | None = None) -> list[bytes]:
        if self.faulty.unread:
            raise ConnectionError("the run store is out of reach")
        return await super().get_payloads(refs, tenant=tenant)


@pytest.mark.parametrize("fault", ["refused", "unread"])
async def test_a_result_the_store_does_not_keep_or_read_is_said_and_the_turns_go_on(
    fault: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A result the run store does not take as the turn ends, or a handed-on journal it cannot
    read as the next turn starts, is a warning: both turns end as ever, and the next one (after
    a restart) is told the result is not kept."""
    model = ScriptedChat([("stock_list", {}), "saved", *FOLLOW_UP])
    target, runs = ReAct(system_prompt="s", model=model), Faulty()
    runs.refused = fault == "refused"
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        await restarted(runs, target, ("list the stock", "ada", "t1"))
        runs.unread = fault == "unread"
        await restarted(runs, target, ("how many are low?", "ada", "t1"))
    assert GONE in said(model), said(model)[-400:]
    warned = {"refused": "is not kept past the run", "unread": "kept were not read"}[fault]
    assert warned in caplog.text, caplog.text


def test_the_least_recently_used_conversation_goes_past_the_bound() -> None:
    kept = results.Conversations(most=10)
    kept.add("a", {"/x": "12345"}, {"/x": "tool_a"})
    kept.add("b", {"/y": "123456"}, {})
    assert kept.of("a") == ({}, {}) and kept.of("b") == ({"/y": "123456"}, {})
    kept.add("b", {"/y": "123456", "/z": "1234"}, {"/z": "tool_z", "/w": "none"})
    assert kept.of("b") == ({"/y": "123456", "/z": "1234"}, {"/z": "tool_z"})
    kept.add("c", {"/q": "12345678901"}, {})  # alone past the bound: kept by nobody
    assert kept.chars == 0 and kept.of("c") == ({}, {})


def test_a_turns_transcript_is_kept_and_counted_with_the_results() -> None:
    kept = results.Conversations(most=20)
    first = [Said(Speaker.USER, "12345"), Said(Speaker.ASSISTANT, "123")]
    kept.said("a", "run_1", first)
    kept.said("a", "run_1", [*first, Said(Speaker.ASSISTANT, "12")])  # a later attempt's
    assert kept.chars == 10 and len(kept.turns("a")["run_1"]) == 3
    assert kept.turns("b") == {}
    kept.add("b", {"/x": "1234567890123"}, {})  # past the bound: "a" goes, results and turns
    assert kept.turns("a") == {} and kept.chars == 13


def test_the_graph_state_a_turn_ended_with_is_kept_and_counted_with_the_results() -> None:
    kept = results.Conversations(most=40)
    kept.left("a", {"tasks": {"t": 1}})
    kept.left("a", {"tasks": {"t": 1, "u": 2}})  # the next turn's, in its place
    assert kept.state("a") == {"tasks": {"t": 1, "u": 2}} and kept.state("b") == {}
    assert kept.chars == len(repr(kept.state("a")))
    kept.add("b", {"/x": "1" * 30}, {})  # past the bound: "a" goes, its state too
    assert kept.state("a") == {} and kept.chars == 30
