"""What a later turn's model is sent of the earlier turns' steps with memory off, where the
target keeps no session of its own and the harness sends the conversation's earlier turns
(``chats``: the list under ``## This conversation``) — on ReAct, ReAct on Deep Agents, a Deep
Agents graph and OpenAI Agents, each with a scripted model, asserted on the request the model
was sent at the next turn:

* every step of a turn, within the list's budget (``chats.facts_budget``) — never a count of
  steps; past the budget the oldest turns' steps are shortened first, each saying how many
  were left out (F-28);
* a step a person approved, or rejected, says so (F-29);
* a turn that was cancelled, failed or ran out of time says its steps and how it ended, the
  step it cut short as not completed (F-37);
* a step is the call made, with the arguments given, how it ended and the start of what it
  returned (``chats.RESULT_CHARS``, a longer one cut short and saying so, its run's address
  where it is whole named), as the list's first line says (``chats.TURNS``) — a failed call's
  error as what it returned, and nothing of a result the later
  turn holds already (ReAct replaying whole turns in this process, Claude's own session:
  ``test_claude_background_session``); on OpenAI Agents, a Deep Agents graph and ReAct served
  by another process the result is in the request once, in the list."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, Final

import pytest
from agents import Agent as OpenAIAgent
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from tests.support.arm import arm, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from tests.support.planned import PlannedChat, PlannedChatModel, PlannedModel
from tests.support.runlog import LoggedRuns
from trellis import Harness, ReAct, Settings, middleware, tool
from trellis.contracts import RunStatus
from trellis.harness import chats, conversation, figures, frontend, snapshots
from trellis.harness.adapters.base import TOOLS_ATTRIBUTE
from trellis.harness.automatic import JournalBackend
from trellis.harness.tools import past_runs

KINDS: Final = ["react", "react_deepagents", "deepagents", "openai_agents"]
#: the kinds a LangChain chat model of the tests drives (``ScriptedChatModel``): a Deep Agents
#: graph, a ``create_agent`` graph, and one with the harness's middleware and a checkpointer
#: (the framework keeps the conversation itself)
GRAPHS: Final = ("deepagents", "create_agent", "kept", "kept_deep")
THREAD: Final = "steps"
#: the step of an audit that never returns (the run is cancelled, or runs out of time, in it)
STUCK: Final = 3
BLOCKED: dict[str, asyncio.Event] = {}


@tool(side_effects="read")
def count(n: int) -> str:
    """Count item n (n: a number such as 3)."""
    return f"item {n} counted"


@tool(side_effects="read")
def note(n: int, text: str) -> str:
    """Note item n with a text (n: a number; text: what to note)."""
    return f"item {n} noted"


@tool(side_effects="write")
def post_count(n: int) -> str:
    """Post the count n to the ledger (n: a number such as 24)."""
    return f"posted {n}"


@tool(side_effects="read")
def close_count(ref: str) -> str:
    """Close the count filed under a reference (ref: such as K-5767)."""
    return "count closed: result code RC-7048"


#: What ``freight_quote`` returns: the time a real model, told only the call, said the tool
#: had not returned (it had).
QUOTE: Final = {"price": 331.45, "quoted_at": "2026-11-30T00:16:40Z", "valid_s": 30}
QUOTED_AT: Final = "2026-11-30T00:16:40Z"


@tool(side_effects="read")
def freight_quote(lane: str) -> dict[str, Any]:
    """A freight quote for a lane (lane: such as LN-1)."""
    return QUOTE


@tool(side_effects="read")
def rows(n: int) -> str:
    """The rows of report n (n: a number such as 1)."""
    return "\n".join(f"row {k} of report {n}: SKU-{k} 140 units in Hartford" for k in range(40))


@tool(side_effects="read")
def failing(n: int) -> str:
    """Check item n (n: a number such as 1)."""
    raise RuntimeError(f"secret-failure-{n}")


@tool(side_effects="read")
async def audit(part: int) -> str:
    """Audit part n of the books (part: a number such as 1)."""
    if part == STUCK:
        BLOCKED["started"].set()
        await asyncio.Event().wait()  # never returns: the run ends in it
    return f"part {part} audited"


def _model(kind: str, *, turns: list[Any] | None = None, plan: list[Any] | None = None) -> Any:
    """A scripted model for ``kind`` answering ``turns`` in order, or a planned one making
    ``plan``'s calls (``tests.support.planned``: one that a resume asks again follows it)."""
    if kind == "openai_agents":
        return ScriptedModel(list(turns or [])) if plan is None else PlannedModel(plan)
    if kind in GRAPHS:
        return (
            ScriptedChatModel(turns=list(turns or []))
            if plan is None
            else PlannedChatModel(plan=plan)
        )
    return ScriptedChat(list(turns or [])) if plan is None else PlannedChat(plan)


async def _agent(h: Harness, kind: str, model: Any, tools: list[Any]) -> Any:
    """An agent of ``kind`` on ``model``, memory off."""
    if kind == "openai_agents":
        target: Any = OpenAIAgent(name="worker", instructions="You work.", model=model)
    elif kind == "deepagents":
        built = await native_tools(h, *tools, framework="deepagents")
        target = create_deep_agent(model=model, tools=built, system_prompt="You work.")
    elif kind == "create_agent":
        built = await native_tools(h, *tools, framework="langgraph")
        target = create_agent(model, tools=built, system_prompt="You work.")
    elif kind == "kept":  # its own checkpointer: the framework keeps the conversation
        target = create_agent(
            model, tools=[], middleware=middleware(), checkpointer=InMemorySaver()
        )
        setattr(target, TOOLS_ATTRIBUTE, list(tools))
    elif kind == "kept_deep":  # a Deep Agents graph keeping the conversation itself
        built = await native_tools(h, *tools, framework="deepagents")
        target = create_deep_agent(
            model=model, tools=built, system_prompt="You work.", checkpointer=InMemorySaver()
        )
    elif kind == "react_deepagents":
        target = ReAct(system_prompt="You work.", model=model, backend=JournalBackend())
    elif kind == "react_window":  # a known window: the turns this process kept replayed whole
        target = ReAct(system_prompt="You work.", model=model, context_window=128_000)
    else:
        target = ReAct(system_prompt="You work.", model=model)
    name = "react" if kind == "react_elsewhere" else kind
    return arm(h.wrap(target, id=f"steps-{name}", without={"memory"}), tools)


def _strings(value: Any) -> Iterator[str]:
    """Every text in what a model was sent."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)
    elif hasattr(value, "content"):  # a LangChain message
        yield from _strings(value.content)


def _sent(kind: str, model: Any) -> list[str]:
    """Every text in the last request the model was sent."""
    if kind == "openai_agents":
        sent: Any = [model.system[-1], model.inputs[-1]]
    elif kind in GRAPHS:
        sent = model.seen[-1]
    else:
        sent = model.requests[-1]["messages"]
    return list(_strings(sent))


def _listed(kind: str, model: Any) -> str:
    """The earlier turns' list (``chats.HEADING`` to the next heading) in the last request the
    model was sent."""
    found = next(t for t in _sent(kind, model) if chats.HEADING in t)
    listed = found[found.index(chats.HEADING) :]
    end = listed.find("\n## ", 1)
    return listed if end < 0 else listed[:end]


def _again(kind: str, model: Any, *turns: Any) -> None:
    """``model`` answers ``turns`` from now on (a planned one: makes no more calls)."""
    if isinstance(model, PlannedChat):
        model.script.plan = []
    elif isinstance(model, PlannedChatModel | PlannedModel):
        model.plan = []
    else:
        model.turns = list(turns)


async def _ran(agent: Any, text: str, status: RunStatus = RunStatus.SUCCESS, **given: Any) -> Any:
    done = await asyncio.wait_for(agent.run(text, user="ada", thread=THREAD, **given), 60)
    assert done.status is status, done.error
    return done


@pytest.mark.parametrize("kind", KINDS)
async def test_after_a_turn_of_24_tool_calls_the_next_request_names_all_24(
    harness: Harness, kind: str
) -> None:
    """F-28: "which tools did you call and how many steps?" after 24 steps was answered "12
    steps and 13 more that I can't see": a turn's steps were cut at 12, by count."""
    first = [("count", {"n": n}) for n in range(1, 13)]
    second = [("count", {"n": n}) for n in range(13, 25)]
    model = _model(kind, turns=[first, second, "Counted 24 items.", "24 steps, all count."])
    agent = await _agent(harness, kind, model, [count])
    await _ran(agent, "Count items 1 to 24.")
    await _ran(agent, "Which tools did you call and how many steps?")
    listed = _listed(kind, model)
    assert [n for n in range(1, 25) if f"count(n={n}) ok" not in listed] == [], listed
    # no step was decided: the list is as ever, its turns right under its first line
    assert chats.DECISIONS not in listed and listed.splitlines()[2].startswith("1. "), listed


@pytest.mark.parametrize("kind", KINDS)
async def test_the_next_request_says_which_step_a_person_approved_and_which_they_rejected(
    harness: Harness, kind: str
) -> None:
    """F-29: "at which step did you need my approval?" was answered "none": nothing the model
    was sent said a person approved a step."""
    plan = [("post_count", {"n": 24}), ("post_count", {"n": 25})]
    model = _model(kind, plan=plan)
    agent = await _agent(harness, kind, model, [post_count])
    paused = await _ran(agent, "Post the counts 24 and 25.", RunStatus.PAUSED)
    again = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
    assert again.status is RunStatus.PAUSED, again.error
    done = await agent.resume(again.interrupt.interrupt_id, "reject", reviewer="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    _again(kind, model, "At the first step.")
    await _ran(agent, "At which step did you need my approval?")
    listed = _listed(kind, model)
    assert f"post_count(n=24) ok ({chats.APPROVED})" in listed, listed
    assert f"post_count(n=25) rejected ({chats.REJECTED})" in listed, listed
    assert "ada" not in listed  # no person's name


@pytest.mark.parametrize("kind", KINDS)
async def test_a_call_cancelled_while_awaiting_approval_is_said_asked_and_never_run(
    harness: Harness, kind: str
) -> None:
    """A person cancelled the run at a call's approval: the next turn's list said only the
    turn's other steps and "it was cancelled before it answered", never the call asked about,
    and the model made it again (``hitl-cancel`` on OpenAI Agents): it says the call was asked
    about, cancelled by the person, and never run."""
    plan = [("count", {"n": 1}), ("post_count", {"n": 24})]
    model = _model(kind, plan=plan)
    agent = await _agent(harness, kind, model, [count, post_count])
    paused = await _ran(agent, "Count item 1 and post the count 24.", RunStatus.PAUSED)
    done = await agent.resume(paused.interrupt.interrupt_id, "cancel", reviewer="ada")
    assert done.status is RunStatus.CANCELLED, done.error
    _again(kind, model, "It was not posted.")
    await _ran(agent, "Was the count posted?")
    listed = _listed(kind, model)
    assert f"post_count(n=24) cancelled ({chats.CANCELLED})" in listed, listed
    assert "it was cancelled before it answered" in listed and "ada" not in listed, listed


@pytest.mark.parametrize("kind", KINDS)
async def test_the_list_says_each_step_is_the_call_made_and_the_start_of_what_it_returned(
    harness: Harness, kind: str
) -> None:
    """A real model on OpenAI Agents answered rightly that ``close_count`` returned RC-7048,
    then, asked which tools it had called, took that answer back: its steps said
    ``close_count(ref="K-5767") ok`` and no RC-7048, and it read the call's argument as what the
    step returned. Here, as there, the later turn holds no tool result of the earlier one (no
    session, no window known: its question and answer are replayed) but the list — whose step
    now says what the call returned, as the line that introduces it says."""
    first = [("close_count", {"ref": "K-5767"})]
    replies = ["close_count returned RC-7048.", "One step: close_count."]
    model = _model(kind, turns=[first, *replies])
    agent = await _agent(harness, kind, model, [close_count])
    await _ran(agent, "Please run the cycle-count workflow.")
    await _ran(agent, "Which tools did you call, and how many steps were there?")
    listed = _listed(kind, model)
    said = 'close_count(ref="K-5767") ok, returned "count closed: result code RC-7048"'
    assert said in listed, listed  # the call, its arguments given, and what it returned
    # what it returned is in the request once: in the list, not replayed
    assert sum(t.count("count closed: result code") for t in _sent(kind, model)) == 1
    # and the line that introduces the list says what a step holds
    assert listed.splitlines()[1] == chats.TURNS.format(which="earlier"), listed
    assert listed.splitlines()[1].endswith(
        "each a call with the arguments you gave it, how it ended and the start of what it "
        "returned; a result cut short says so."
    ), listed


async def _quoted(h: Harness, kind: str, model: Any) -> Any:
    """The agent, after a first turn whose one call is ``freight_quote(lane="LN-1")``, answered
    with the time said otherwise than the result says it."""
    agent = await _agent(h, kind, model, [freight_quote])
    await _ran(agent, "Quote freight for lane LN-1.")
    return agent


@pytest.mark.parametrize("kind", [*KINDS, "react_elsewhere"])
async def test_a_later_turn_is_sent_what_an_earlier_call_returned_once_in_the_list(
    harness: Harness, kind: str
) -> None:
    """On a real model (OpenAI Agents, whose later turn holds only its earlier questions and
    answers and the list) the model disowned its right earlier answer: "I gave the freight
    quote time as 00:16:40 UTC, but the tool didn't return a time" — it did, and nothing it was
    sent showed it. On OpenAI Agents, a Deep Agents graph, ReAct with no window known and ReAct
    served by another process (another harness on the same run store, which keeps runs'
    events: the steps read from the event log) the later request holds the result once: in the
    list's step."""
    replies = ["Quoted 331.45 at 00:16:40 UTC, valid 30 s.", "At 00:16:40 UTC."]
    first = [("freight_quote", {"lane": "LN-1"})]
    if kind == "react_elsewhere":
        store = LoggedRuns()
        async with Harness(config=Settings(), runs=store) as one:
            await _quoted(one, kind, _model(kind, turns=[first, replies[0]]))
        async with Harness(config=Settings(), runs=store) as two:
            model = _model(kind, turns=[replies[1]])
            agent = await _agent(two, kind, model, [freight_quote])
            await _ran(agent, "When was the quote made?")
    else:
        model = _model(kind, turns=[first, *replies])
        agent = await _quoted(harness, kind, model)
        await _ran(agent, "When was the quote made?")
    listed = _listed(kind, model)
    said = (
        'freight_quote(lane="LN-1") ok, returned {"price": 331.45, "quoted_at": '
        '"2026-11-30T00:16:40Z", "valid_s": 30}'
    )
    assert said in listed, listed
    sent = _sent(kind, model)
    assert sum(t.count(QUOTED_AT) for t in sent) == 1, sent  # once: in the list
    assert sum(t.count("quoted_at") for t in sent) == 1, sent


@tool(side_effects="read", freshness="static")
def lane_name(lane: str) -> str:
    """A lane's name (reference data: it does not change)."""
    return "Hartford to Leeds"


def _requests(kind: str, model: Any) -> list[str]:
    """Each request the model was sent, as one text."""
    if kind == "openai_agents":
        made: list[Any] = [[s, i] for s, i in zip(model.system, model.inputs, strict=False)]
    elif kind in GRAPHS:
        made = list(model.seen)
    else:
        made = [r["messages"] for r in model.requests]
    return ["\n".join(_strings(r)) for r in made]


#: How the freshness note starts (``snapshots.NOTE``), whatever tools it names.
NOTE_START: Final = snapshots.NOTE.split("{", 1)[0]


@pytest.mark.parametrize(
    ("kind", "shows"),
    [
        # the later request holds the result in the list alone
        ("deepagents", "list"),
        ("create_agent", "list"),
        ("react", "list"),
        ("react_elsewhere", "list"),
        ("openai_agents", "list"),
        # the later request replays it whole (marked), or the framework keeps it
        ("react_window", "replay"),
        ("kept", "kept"),
    ],
)
async def test_an_earlier_live_result_shown_to_a_later_turn_comes_with_the_note_once(
    harness: Harness, kind: str, shows: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whenever a later turn is shown an earlier turn's result of a live tool — in the steps
    list, in the replayed messages, or in the thread its framework keeps — the same request
    says those values were current when fetched and how a current one is got
    (``snapshots.NOTE``, #312), once: never twice (F-26), never without it."""
    fetched = datetime.now(UTC)  # the clock an event log stamps a result with (another process)
    replies = ["Quoted 331.45 at 00:16:40 UTC, valid 30 s.", "At 00:16:40 UTC."]
    first = [("freight_quote", {"lane": "LN-1"})]
    monkeypatch.setattr(snapshots, "now", lambda: fetched)
    if kind == "react_elsewhere":
        store = LoggedRuns()
        async with Harness(config=Settings(), runs=store) as one:
            await _quoted(one, kind, _model(kind, turns=[first, replies[0]]))
        monkeypatch.setattr(snapshots, "now", lambda: fetched + timedelta(hours=1))
        async with Harness(config=Settings(), runs=store) as two:
            model = _model(kind, turns=[replies[1]])
            agent = await _agent(two, kind, model, [freight_quote])
            await _ran(agent, "When was the quote made?")
    else:
        model = _model(kind, turns=[first, *replies])
        agent = await _quoted(harness, kind, model)
        monkeypatch.setattr(snapshots, "now", lambda: fetched + timedelta(hours=1))
        await _ran(agent, "When was the quote made?")
    listed = _listed(kind, model)
    shown = QUOTED_AT in listed
    assert shown is (shows == "list"), listed  # the list says the result where nothing else does
    sent = "\n".join(_sent(kind, model))
    assert sent.count(QUOTED_AT) == 1, sent  # the value, once: in the list, the replay or thread
    assert snapshots.NOTE.format(tools="freight_quote") in sent, sent
    assert all(r.count(NOTE_START) <= 1 for r in _requests(kind, model)), _requests(kind, model)
    if shows != "list":  # the replayed (or kept) result is marked as one, as before
        assert snapshots.STALE.format(tool="freight_quote") in sent, sent


@tool(side_effects="read")
def fuel_index(region: str) -> str:
    """Today's fuel index of a region (region: such as EU)."""
    return "fuel index 1.42"


@pytest.mark.parametrize("parts", [False, True])
@pytest.mark.parametrize("kind", ["kept", "kept_deep"])
async def test_a_thread_kept_turn_and_a_listed_one_come_with_one_note_naming_both(
    kind: str, parts: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2b: a graph whose checkpointer keeps the thread, and a turn of the conversation its
    thread does not hold (served before its checkpointer was new: a restart) — the thread's
    earlier result is noted by the middleware, the listed one in the run's context. The request
    is sent one note naming both tools, never two (the paid middleware run was sent two) — a
    question in parts too (a multimodal message: the note a part of its own, merged there)."""
    fetched = datetime.now(UTC)
    monkeypatch.setattr(snapshots, "now", lambda: fetched)
    store = LoggedRuns()
    async with Harness(config=Settings(), runs=store) as one:
        model = _model(kind, turns=[[("fuel_index", {"region": "EU"})], "1.42."])
        agent = await _agent(one, kind, model, [fuel_index, freight_quote])
        await _ran(agent, "Fuel index for EU?")
    async with Harness(config=Settings(), runs=store) as two:
        first = [("freight_quote", {"lane": "LN-1"})]
        model = _model(kind, turns=[first, "Quoted 331.45.", "Both as said."])
        agent = await _agent(two, kind, model, [fuel_index, freight_quote])
        await _ran(agent, "Quote freight for lane LN-1.")
        monkeypatch.setattr(snapshots, "now", lambda: fetched + timedelta(hours=1))
        asked = "Are those still right?"
        given: Any = asked
        if parts:
            given = [{"role": "user", "content": [{"type": "text", "text": asked}]}]
        await _ran(agent, given)
    last = _requests(kind, model)[-1]
    assert last.count(NOTE_START) == 1, last
    assert "freight_quote" in _noted(last) and "fuel_index" in _noted(last), last


@tool(side_effects="read")
def stock_rows(region: str) -> str:
    """Every SKU's stock in a region, as CSV (region: such as EU)."""
    return "sku,units\n" + "\n".join(f"SKU-{n:05d},{n % 97}" for n in range(1, 4001))


@pytest.mark.parametrize("kind", [*KINDS, "kept"])
async def test_the_note_says_a_kept_earlier_result_is_shown_again_with_no_new_call(
    harness: Harness, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2b: an earlier turn's live result the conversation keeps (too large to send whole):
    the later turn's note says that showing, narrowing or redrawing it needs no new call —
    once; a tool none of whose results is kept is noted as before (the tests above)."""
    fetched = datetime.now(UTC)
    monkeypatch.setattr(snapshots, "now", lambda: fetched)
    model = _model(kind, turns=[[("stock_rows", {"region": "EU"})], "Kept.", "Drawn."])
    agent = await _agent(harness, kind, model, [stock_rows])
    await _ran(agent, "Stock for EU?")
    monkeypatch.setattr(snapshots, "now", lambda: fetched + timedelta(hours=1))
    await _ran(agent, "Draw only the SKUs under 5 units.")
    last = _requests(kind, model)[-1]
    assert last.count(NOTE_START) == 1 and last.count(snapshots.KEPT_SAID) == 1, last
    assert "stock_rows" in _noted(last), last


def _offered(kind: str, model: Any) -> list[list[str]]:
    """The tools each request offered the model, by name."""
    if kind == "openai_agents":
        return list(model.tools)
    if kind in GRAPHS:
        return [list(d) for d in model.described]
    return [[t["function"]["name"] for t in r.get("tools", [])] for r in model.requests]


@pytest.mark.parametrize("kind", [*KINDS, "kept"])
async def test_a_later_turn_whose_conversation_keeps_a_result_is_offered_its_readers_at_once(
    harness: Harness, kind: str
) -> None:
    """Readers rule (b): a turn whose conversation keeps an earlier turn's result it can query
    at once is offered ``query_result`` and ``read_file`` from its first request — the tools
    stay the same from its first request to its last (a prefix the provider caches); a turn
    that holds none is offered none (``test_large_data``)."""
    again = [("stock_rows", {"region": "US"})]
    model = _model(kind, turns=[[("stock_rows", {"region": "EU"})], "Kept.", again, "Drawn."])
    agent = await _agent(harness, kind, model, [stock_rows])
    await _ran(agent, "Stock for EU?")
    first = len(_offered(kind, model))
    await _ran(agent, "Draw only the SKUs under 5 units.")
    later = _offered(kind, model)[first:]
    assert len(later) == 2 and {"query_result", "read_file"} <= set(later[0]), later
    assert all(r == later[0] for r in later), later


@pytest.mark.parametrize("kind", [*KINDS, "create_agent", "kept"])
async def test_a_request_names_query_result_only_where_it_offers_it(
    harness: Harness, kind: str
) -> None:
    """Never told of a tool its request does not offer: a request offering no reader (nothing
    kept yet) names no ``query_result``; one offering it (a large result kept) may."""
    model = _model(kind, turns=[[("stock_rows", {"region": "EU"})], "Kept."])
    agent = await _agent(harness, kind, model, [stock_rows])
    await _ran(agent, "Stock for EU?")
    offered, sent = _offered(kind, model), _requests(kind, model)
    assert len(offered) == len(sent) >= 2, (offered, sent)
    for tools, text in zip(offered, sent, strict=True):
        if "query_result" not in tools:
            assert "query_result" not in text, text
    assert "query_result" in offered[-1], offered


def _noted(text: str) -> str:
    """The tools the freshness note in ``text`` names."""
    return text.split(NOTE_START, 1)[1].split(" returned in earlier turns", 1)[0]


@pytest.mark.parametrize("kind", ["deepagents", "create_agent", "react", "openai_agents"])
async def test_an_earlier_result_of_a_tool_that_does_not_age_comes_with_no_note(
    harness: Harness, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn whose earlier calls were all of tools whose values do not change (declared
    ``static``, as the harness's readers, ``load_skill`` and ``ask_user`` are): the list says
    what they returned, and no note is due."""
    fetched = datetime(2026, 11, 30, 0, 16, 40, tzinfo=UTC)
    model = _model(kind, turns=[[("lane_name", {"lane": "LN-1"})], "Hartford to Leeds.", "Yes."])
    monkeypatch.setattr(snapshots, "now", lambda: fetched)
    agent = await _agent(harness, kind, model, [lane_name])
    await _ran(agent, "Name lane LN-1.")
    monkeypatch.setattr(snapshots, "now", lambda: fetched + timedelta(hours=1))
    await _ran(agent, "Is that its full name?")
    assert "Hartford to Leeds" in _listed(kind, model)
    assert not [r for r in _requests(kind, model) if NOTE_START in r]


async def test_a_turn_replayed_whole_in_this_process_says_when_it_was_asked_not_its_steps(
    harness: Harness,
) -> None:
    """ReAct with a known window replays the turns this process kept whole — the calls and
    their results among its messages: the list says when each was asked, and neither the steps
    nor their results again."""
    first = [("freight_quote", {"lane": "LN-1"})]
    replies = ["Quoted 331.45 at 00:16:40 UTC, valid 30 s.", "At 00:16:40 UTC."]
    model = _model("react_window", turns=[first, *replies])
    agent = await _agent(harness, "react_window", model, [freight_quote])
    await _ran(agent, "Quote freight for lane LN-1.")
    await _ran(agent, "When was the quote made?")
    listed = _listed("react_window", model)
    assert chats.TIMES.format(which="earlier") in listed, listed
    [line] = [line for line in listed.splitlines() if line.startswith("1. ")]
    assert line.endswith('"Quote freight for lane LN-1."'), listed
    assert "freight_quote(" not in listed and QUOTED_AT not in listed, listed
    sent = _sent("react_window", model)
    assert sum(t.count(QUOTED_AT) for t in sent) == 1, sent  # once: in the replayed result


@pytest.mark.parametrize("kind", KINDS)
async def test_a_long_result_is_said_to_the_cap_and_says_it_was_cut_short(
    harness: Harness, kind: str
) -> None:
    """A result longer than ``chats.RESULT_CHARS`` is said to there, with a plain mark that it
    goes on (``chats.CUT_SHORT``)."""
    model = _model(kind, turns=[[("rows", {"n": 1})], "40 rows."])
    agent = await _agent(harness, kind, model, [rows])
    first = await _ran(agent, "Read report 1.")
    # told where the whole result is, the model reads it there: the run's steps, then the step's
    steps = past_runs.addresses(first.run_id)["steps"]
    whole = f"{past_runs.PREFIX}/{first.run_id}/results/1"
    reads = [[("read_file", {"file_path": steps})], [("read_file", {"file_path": whole})]]
    _again(kind, model, *reads, "Yes: row 39 is the last.")
    await _ran(agent, "Did you read it all?")
    listed = _listed(kind, model)
    start = 'rows(n=1) ok, returned "'
    assert start in listed, listed
    said = listed[listed.index(start) + len(start) - 1 :]
    assert said.index(chats.CUT_SHORT) == chats.RESULT_CHARS, said
    assert said.startswith('"row 0 of report 1: SKU-0 140 units in Hartford\\nrow 1'), said
    assert chats.WHOLE.format(at=steps) in listed, listed
    sent = "\n".join(_sent(kind, model))
    assert f"whole at {whole}" in sent and "row 39 of report 1" in sent, sent


@pytest.mark.parametrize("kind", [*KINDS, "react_elsewhere"])
async def test_a_failed_call_says_how_it_ended_and_its_error(harness: Harness, kind: str) -> None:
    """A later "why did that fail?" is answered from the call's error: the step says
    how it ended and the error it returned, as the model read it then (a short one whole) — in
    the process that ran it, and read from the event log by another (``react_elsewhere``)."""
    turns = [[("failing", {"n": 1})], "It failed.", "It failed: secret-failure-1."]
    if kind == "react_elsewhere":
        store = LoggedRuns()
        async with Harness(config=Settings(), runs=store) as one:
            first = await _agent(one, kind, _model(kind, turns=turns[:2]), [failing])
            await _ran(first, "Check item 1.")
        async with Harness(config=Settings(), runs=store) as two:
            model = _model(kind, turns=turns[2:])
            await _ran(await _agent(two, kind, model, [failing]), "Why did the check fail?")
    else:
        model = _model(kind, turns=turns)
        agent = await _agent(harness, kind, model, [failing])
        await _ran(agent, "Check item 1.")
        await _ran(agent, "Why did the check fail?")
    listed = _listed(kind, model)
    assert 'failing(n=1) error, returned "failing failed: secret-failure-1"' in listed, listed


#: Each decision a person makes of a call, and the step the list then says. OpenAI Agents'
#: ``edit`` is the SDK's rejection telling its model to call again with the edited arguments
#: (docs/frameworks/openai-agents.md): a planned model, which makes its plan's call, does not.
DECIDING: Final = [
    pytest.param(kind, decision, said, id=f"{kind}-{decision}")
    for kind in KINDS
    for decision, said in [
        ("approve", f"post_count(n=24) ok ({chats.APPROVED})"),
        ("reject", f"post_count(n=24) rejected ({chats.REJECTED})"),
        ("edit", f"post_count(n=26) ok ({chats.EDITED})"),
    ]
    if (kind, decision) != ("openai_agents", "edit")
]


@pytest.mark.parametrize(("kind", "decision", "said"), DECIDING)
async def test_a_decided_step_is_said_with_where_the_decision_comes_from(
    harness: Harness, kind: str, decision: str, said: str
) -> None:
    """A real model told a step was approved trusted its transcript instead, where the call
    and its result show no approval: the list says once, under its first line, that a
    person's decision is the system's record, asked outside the tool (``chats.DECISIONS``)."""
    model = _model(kind, plan=[("post_count", {"n": 24})])
    agent = await _agent(harness, kind, model, [post_count])
    paused = await _ran(agent, "Post the count 24.", RunStatus.PAUSED)
    edited = {"answer": {"n": 26}} if decision == "edit" else {}
    done = await agent.resume(paused.interrupt.interrupt_id, decision, reviewer="ada", **edited)
    assert done.status is RunStatus.SUCCESS, done.error
    _again(kind, model, "At the first step.")
    await _ran(agent, "At which step did you need my approval?")
    listed = _listed(kind, model)
    assert said in listed, listed
    assert listed.splitlines()[2] == chats.DECISIONS, listed  # once, under its first line
    assert listed.count(chats.DECISIONS) == 1


async def _cancelled(agent: Any) -> None:
    """A turn whose run is cancelled in its third step."""
    task = asyncio.ensure_future(agent.run("Audit the books.", user="ada", thread=THREAD))
    await asyncio.wait_for(BLOCKED["started"].wait(), 30)
    [run_id] = agent.running
    await agent.cancel(run_id, reason="enough")
    assert (await asyncio.wait_for(task, 30)).status is RunStatus.CANCELLED


@pytest.mark.parametrize("ending", [RunStatus.CANCELLED, RunStatus.TIMEOUT, RunStatus.ERROR])
@pytest.mark.parametrize("kind", KINDS)
async def test_an_unfinished_turn_is_sent_with_its_steps_and_how_it_ended(
    harness: Harness, kind: str, ending: RunStatus
) -> None:
    """F-37: after a cancelled audit, "did my audit finish?" was sent the cancelled turn's
    question alone — no step, no ending — and the model began the audit again."""
    BLOCKED["started"] = asyncio.Event()
    parts = [("audit", {"part": n}) for n in range(1, STUCK + 1)]
    # failing, the model answers two steps and no more (no reply is scripted after them)
    failing = ending is RunStatus.ERROR
    model = _model(kind, turns=parts[:2]) if failing else _model(kind, plan=parts)
    agent = await _agent(harness, kind, model, [audit])
    if ending is RunStatus.CANCELLED:
        await _cancelled(agent)
    else:
        await _ran(agent, "Audit the books.", ending, run_timeout=3)
    _again(kind, model, "No: it did not finish.")
    await _ran(agent, "Did my audit finish?")
    listed = _listed(kind, model)
    assert '"Audit the books."' in listed, listed
    assert "audit(part=1) ok" in listed and "audit(part=2) ok" in listed, listed
    assert chats.ENDINGS[ending] in listed, listed
    if ending is not RunStatus.ERROR:  # the step it was in when it ended
        assert f"audit(part={STUCK}) {chats.NOT_COMPLETED}" in listed, listed


@pytest.mark.parametrize("kind", KINDS)
async def test_a_long_chat_keeps_the_newest_steps_whole_and_shortens_the_oldest_first(
    harness: Harness, kind: str
) -> None:
    """Past its budget, the list shortens the oldest turns' steps first, each saying how many
    it left out, and keeps every turn and the newest turns' steps whole: the whole list within
    ``chats.facts_budget``."""
    turns: list[Any] = []
    long = 12
    for t in range(long):
        turns += [
            [("note", {"n": 100 * t + k, "text": "x" * 60}) for k in range(24)],
            f"Noted {t}.",
        ]
    model = _model(kind, turns=[*turns, "All noted."])
    agent = await _agent(harness, kind, model, [note])
    for t in range(long):
        await _ran(agent, f"Note batch {t}.")
    await _ran(agent, "What did you note?")
    listed = _listed(kind, model)
    whole = agent.context_budget  # the list's budget (``chats.facts_budget``)
    budget = whole - int(whole * frontend.SHARE)
    assert chats.tokens(listed) <= budget, (chats.tokens(listed), budget)
    lines = [line for line in listed.splitlines() if line[:1].isdigit()]
    assert [f'"Note batch {t}."' in line for t, line in enumerate(lines)] == [True] * long
    shown = [
        sum(f"note(n={100 * t + k}," in line for k in range(24)) for t, line in enumerate(lines)
    ]
    assert shown == sorted(shown) and shown[-1] == 24 and shown[0] < 24, shown  # oldest first
    for t, line in enumerate(lines):
        if shown[t] < 24:  # each shortened turn says how many it left out
            assert chats.LEFT_OUT.format(left=24 - shown[t]) in line, line


@pytest.mark.parametrize("kind", KINDS)
async def test_turns_of_24_steps_with_long_results_stay_within_the_budget(
    harness: Harness, kind: str
) -> None:
    """Every step says the start of its result, and the list stays within its budget as ever:
    the oldest turns' steps fall out whole (each shortened turn says how many), the newest
    turn's 24 steps all said, each with its result cut at the cap."""
    turns: list[Any] = []
    long = 5
    for t in range(long):
        turns += [[("rows", {"n": 100 * t + k}) for k in range(24)], f"Read {t}."]
    model = _model(kind, turns=[*turns, "All read."])
    agent = await _agent(harness, kind, model, [rows])
    for t in range(long):
        await _ran(agent, f"Read batch {t}.")
    await _ran(agent, "What did you read?")
    listed = _listed(kind, model)
    whole = agent.context_budget  # the list's budget (``chats.facts_budget``)
    budget = whole - int(whole * frontend.SHARE)
    assert chats.tokens(listed) <= budget, (chats.tokens(listed), budget)
    lines = [line for line in listed.splitlines() if line[:1].isdigit()]
    assert [f'"Read batch {t}."' in line for t, line in enumerate(lines)] == [True] * long
    shown = [line.count("rows(n=") for line in lines]
    assert shown[-1] == 24 and shown[0] < 24 and shown == sorted(shown), shown
    for t, line in enumerate(lines):
        # each step said is whole: its call, how it ended, its result to the cap
        assert line.count(", returned ") == line.count(chats.CUT_SHORT) == shown[t], line
        if shown[t] < 24:
            assert chats.LEFT_OUT.format(left=24 - shown[t]) in line, line


@pytest.mark.parametrize("kind", ["react", "openai_agents"])
async def test_a_32_turn_chat_says_its_newest_turns_steps_and_results_within_the_budget(
    harness: Harness, kind: str
) -> None:
    """A 32-turn chat of a quote each: the list within its budget, every turn its quote's
    result, the newest turns' steps whole."""
    long = 32
    turns: list[Any] = []
    for t in range(long):
        turns += [[("freight_quote", {"lane": f"LN-{t}"})], f"Quoted lane {t}."]
    model = _model(kind, turns=[*turns, "32 quotes."])
    agent = await _agent(harness, kind, model, [freight_quote])
    for t in range(long):
        await _ran(agent, f"Quote freight for lane LN-{t}.")
    await _ran(agent, "How many quotes did I get?")
    listed = _listed(kind, model)
    whole = agent.context_budget
    budget = whole - int(whole * frontend.SHARE)
    assert chats.tokens(listed) <= budget, (chats.tokens(listed), budget)
    lines = [line for line in listed.splitlines() if line[:1].isdigit()]
    assert lines and all(QUOTED_AT in line for line in lines), listed
    assert f'freight_quote(lane="LN-{long - 1}") ok, returned' in lines[-1], listed


@pytest.mark.parametrize("ending", [RunStatus.ERROR, RunStatus.TIMEOUT])
@pytest.mark.parametrize("kind", ["react", "openai_agents"])
async def test_a_failed_turn_larger_than_the_replay_leaves_the_turns_before_it_replayed(
    harness: Harness, kind: str, ending: RunStatus
) -> None:
    """A failed or timed-out turn is never replayed: its question, however large (a pasted
    document), takes none of the replay's budget, so the answered turn before it is still
    replayed — and the list still names it, with how it ended."""
    model = _model(kind, turns=["Freight for order 7 to Lyon is 412 EUR."])
    agent = await _agent(harness, kind, model, [])
    await _ran(agent, "Quote freight for order 7 to Lyon.")
    pasted = "Audit this document: " + "lorem ipsum " * (conversation.EARLIER_TOKENS // 2)
    if ending is RunStatus.ERROR:  # no reply is scripted: the model call fails
        await _ran(agent, pasted, ending)
    else:  # past its deadline before it starts
        late = datetime.now(UTC) - timedelta(seconds=1)
        await _ran(agent, pasted, ending, run_timeout=60, deadline=late)
    _again(kind, model, "412 EUR.")
    await _ran(agent, "What freight did I get?")
    sent = "\n".join(
        _strings([model.system[-1], model.inputs[-1]])
        if kind == "openai_agents"
        else _strings(model.requests[-1]["messages"])
    )
    assert "Quote freight for order 7 to Lyon." in sent, sent[:2000]
    assert "Freight for order 7 to Lyon is 412 EUR." in sent, sent[:2000]
    listed = _listed(kind, model)
    assert '"Audit this document: lorem ipsum' in listed and chats.ENDINGS[ending] in listed, listed


#: What ``plan_costs`` returns: a short CSV, quoted whole in a later turn's list, its line break
#: escaped there ("\n5413.0"): the figure a follow-up's answer gives (``advscen-02`` turn 5).
COSTS: Final = "units,ordering,holding\n5413.0,9988.57,26436.75"
RISKS: Final = "14 days orders 5,413 units, so more cash sits in stock (holding £26,436.75)."


@tool(side_effects="read")
def plan_costs(review_days: int) -> str:
    """The quarter's units, ordering and holding cost of a review period (review_days: 14)."""
    return COSTS


@pytest.mark.parametrize("kind", [*KINDS, "create_agent", "react_elsewhere"])
async def test_a_follow_up_answer_from_a_figure_the_list_quoted_is_backed_and_sent_once(
    harness: Harness, kind: str
) -> None:
    """A follow-up ("what are the risks?") answered from a figure an earlier turn's call
    returned, which the later request holds in the list's step, quoted as JSON
    (``"...holding\\n5413.0,..."``): the figure is one the model was sent (``figures.unbacked``
    reads past the escape), so the answer is the run's as the model first gave it — not sent
    back to be computed again (``middleware.figures_checked``, on ReAct and a graph with the
    middleware), as it was on every such arm (``advscen-02``/``advscen-03`` turn 5, scripted)."""
    first = [("plan_costs", {"review_days": 14})]
    if kind == "react_elsewhere":  # another process on the same run store: the event log's
        store = LoggedRuns()
        async with Harness(config=Settings(), runs=store) as one:
            agent = await _agent(one, kind, _model(kind, turns=[first, "14 days."]), [plan_costs])
            await _ran(agent, "Which review period is cheapest?")
        async with Harness(config=Settings(), runs=store) as two:
            model = _model(kind, turns=[RISKS, "sent back"])
            agent = await _agent(two, kind, model, [plan_costs])
            done = await _ran(agent, "What are the risks?")
    else:
        model = _model(kind, turns=[first, "14 days.", RISKS, "sent back"])
        agent = await _agent(harness, kind, model, [plan_costs])
        await _ran(agent, "Which review period is cheapest?")
        done = await _ran(agent, "What are the risks?")
    assert "5413.0" in _listed(kind, model)
    assert figures.unbacked(RISKS, "\n".join(_sent(kind, model))) == []
    assert done.answer == RISKS
