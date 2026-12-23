"""A conversation across runs, on every adapter (``BUILDERS``): a follow-up has the earlier
turns with memory on (memory's window, or the framework's session) and off (the run store's
questions and answers, or the session the framework kept); a message sent to a busy
conversation waits (``queue``), cancels the working run and continues from it
(``interrupt``), or is given to it at its next step (``steer``, where the target can take one —
else it waits, said once); every message keeps one id, the one the stream says and memory
keeps, across a resume."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Set
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import ToolMessage

from tests.support import paying
from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from tests.support.models import ScriptedChat
from tests.support.planned import PlannedChat
from tests.support.today import dated
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.contracts import ConfigurationError, RunEventType, RunStatus
from trellis.harness import chats, conversation, snapshots
from trellis.harness.bounded import LRU
from trellis.harness.conversation import (
    Mode,
    Turns,
    answer_id,
    earlier,
    identified,
    message_id,
    question_id,
    rendered,
    result_id,
    said_id,
)
from trellis.harness.history import Called, Said, Speaker, recorded, said_of
from trellis.harness.identity import conversation_key
from trellis.harness.journal import Journal
from trellis.harness.middleware import FITTED

THREAD = "chat-7"
#: the targets whose model a test reads (a function has none: its own test)
MODELLED = sorted(set(BUILDERS) - {"function"})


def forget(seen: list[Any]) -> None:
    """What the model was sent so far, forgotten: a test reads one turn's."""
    for model in seen:
        for name in ("seen", "inputs", "system", "requests"):
            kept = getattr(model, name, None)
            if isinstance(kept, list):
                kept.clear()
        if isinstance(model, Path):
            model.unlink(missing_ok=True)
            Path(f"{model}.added").unlink(missing_ok=True)


def told(seen: list[Any]) -> str:
    """Everything the model was sent since :func:`forget` — for Claude, what its CLI was
    started with (the session it resumed and that session's earlier prompts, the context) and
    what the hooks added after its calls."""
    model = seen[-1]
    if isinstance(model, Path):
        record = json.loads(model.read_text()) if model.exists() else {}
        added = Path(f"{model}.added")
        return json.dumps([record, added.read_text() if added.exists() else ""])
    if hasattr(model, "said"):
        return model.said()
    return "\n".join(str(getattr(m, "content", m)) for call in model.seen for m in call)


def requests(seen: list[Any]) -> list[str]:
    """Each model call's input, as text (Claude: what its CLI was started with last)."""
    model = seen[-1]
    if isinstance(model, Path):
        return [told(seen)]
    for name in ("seen", "inputs", "requests"):  # a chat model's ``requests`` are its kwargs
        kept = getattr(model, name, None)
        if isinstance(kept, list):
            return [json.dumps(r, default=str) for r in kept]
    raise AssertionError(f"no requests kept by {model!r}")


# --------------------------------------------------------------------------- follow-ups
@pytest.mark.parametrize("memory", ["on", "off"])
@pytest.mark.parametrize("framework", MODELLED)
async def test_a_follow_up_has_the_conversation(
    memory_harness: Harness, tmp_path: Path, framework: str, memory: str
) -> None:
    seen: list[Any] = []
    target, tools = await BUILDERS[framework](memory_harness, [], tmp_path, [], seen=seen)
    without = {"memory"} if memory == "off" else set()
    agent = arm(memory_harness.wrap(target, id=f"follow-{framework}", without=without), tools)
    first = await agent.run("The locker code is 4242.", user="ada", thread=THREAD)
    assert first.status is RunStatus.SUCCESS, first.error
    await memory_harness.writes.drain()
    forget(seen)
    second = await agent.run("What is the locker code?", user="ada", thread=THREAD)
    assert second.status is RunStatus.SUCCESS, second.error
    assert "4242" in told(seen)  # the earlier turn reached the model
    if framework == "claude_agent_sdk":  # the session the first turn ran in, continued —
        # in the process that ran it, kept for the conversation (none started to resume it)
        record = json.loads(seen[-1].read_text())
        assert record["earlier"] == ["The locker code is 4242."] and record["resume"] is None
    forget(seen)
    other = await agent.run("What is the locker code?", user="bob", thread=THREAD)
    assert other.status is RunStatus.SUCCESS, other.error
    assert "4242" not in told(seen)  # another user's thread named alike is not this one


@pytest.mark.parametrize("window", [32_000, None])
async def test_with_memory_off_react_replays_an_earlier_turns_tool_results(
    harness: Harness, window: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADV-7: a follow-up ("why was that?") needs the figures behind the earlier answer, not
    only its question and answer. With memory off and a known window, ``ReAct``'s history is
    each earlier turn whole — its tool calls and their results, kept in this process — which
    ``FitWindow`` and clearing fit to the window, a result past its tool's age marked out of
    date as memory's window marks it; with no window known (nothing would fit it), its
    question and answer, as before."""

    @tool(side_effects="read")
    def supplier(sku: str) -> str:
        """The supplier of a SKU and its lead time."""
        return "Acme Fasteners Ltd, lead time 21 days (portal: 503 on retry)"

    turns: list[Any] = [("supplier", {"sku": "NV-1"}), "Acme supplies it.", "Because of Acme."]
    model = ScriptedChat([*turns, "I do not know."])
    react = ReAct(system_prompt="You work.", model=model, context_window=window)
    agent = arm(harness.wrap(react, id=f"whole-{window}", without={"memory"}), [supplier])
    fetched = datetime(2026, 10, 30, 9, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(snapshots, "now", lambda: fetched)
    first = await agent.run("Who supplies NV-1?", user="ada", thread=THREAD)
    assert first.status is RunStatus.SUCCESS, first.error
    monkeypatch.setattr(snapshots, "now", lambda: fetched + timedelta(hours=1))
    second = await agent.run("Why is its lead time so long?", user="ada", thread=THREAD)
    assert second.status is RunStatus.SUCCESS, second.error
    sent = json.dumps(model.requests[-1]["messages"])
    assert "Who supplies NV-1?" in sent and "Acme supplies it." in sent
    roles = [m["role"] for m in model.requests[-1]["messages"]]
    if window is None:  # its question and answer replayed; the result once, in the list's step
        assert sent.count("21 days") == 1 and "tool" not in roles, sent
        return
    assert sent.count("21 days") == 1  # the tool result behind the answer, not said twice
    assert json.dumps(snapshots.STALE.format(tool="supplier"))[1:-1] in sent  # live data
    assert roles[1:] == ["user", "assistant", "tool", "assistant", "user"], roles
    # and the question says so, after it, as a thread the framework keeps is told it: without
    # it a model took an on-hand count of the turn before as an input of the next turn's
    # formula (``freshness-03``, wrong in 4 of 5 runs); before it, the earlier turns' times
    # (``chats``): their steps are in the history replayed above, not said again
    told_first, asked = model.requests[-1]["messages"][-1]["content"]
    assert chats.TIMES.format(which="earlier") in told_first["text"]
    assert "supplier(sku=" not in told_first["text"]
    note = snapshots.NOTE.format(tools="supplier")
    assert asked["text"] == f"Why is its lead time so long?\n\n{note}"
    # a turn with no out-of-date result is sent what it was: its question, as asked
    assert model.requests[0]["messages"][-1]["content"][-1]["text"] == "Who supplies NV-1?"
    other = await agent.run("Why so long?", user="bob", thread=THREAD)
    assert other.status is RunStatus.SUCCESS
    assert "21 days" not in json.dumps(model.requests[-1]["messages"])  # another user's chat


async def test_with_memory_off_the_replayed_turns_fit_what_the_window_leaves(
    harness: Harness,
) -> None:
    """On a small window, the earlier turns ``ReAct`` replays with memory off are sized for the
    request they go into, as memory's window is (``Agent.conversation_budget``): each turn's
    question and answer from the newest back, then the newest whole while it fits — not every
    turn's 250-row result, which left the window no room (on Deep Agents, one summary request
    of 23,000 tokens on a 6,000-token window; on ``create_agent``, every earlier turn left
    out)."""

    @tool(side_effects="read")
    def catalog(category: str) -> str:
        """The SKUs of a category, with their prices."""
        return "\n".join(f"SKU-{n:05d},{category},{100 + n}.00" for n in range(250))

    categories = ["knitwear", "denim", "shirts", "footwear"]
    turns: list[Any] = []
    for n, category in enumerate(categories):
        turns += [("catalog", {"category": category}), f"{120 + n} {category} SKUs."]
    model = ScriptedChat([*turns, "Done."])
    react = ReAct(system_prompt="You work.", model=model, context_window=6_000)
    agent = arm(harness.wrap(react, id="fitted", without={"memory"}), [catalog])
    for category in categories:
        done = await agent.run(f"How many {category} SKUs?", user="ada", thread=THREAD)
        assert done.status is RunStatus.SUCCESS, done.error
    fitted = sum(FITTED.values())
    last = await agent.run("And all of them?", user="ada", thread=THREAD)
    assert last.status is RunStatus.SUCCESS, last.error
    sent = json.dumps(model.requests[-1]["messages"])
    for n, category in enumerate(categories):  # every earlier question and answer
        assert f"How many {category} SKUs?" in sent and f"{120 + n} {category} SKUs." in sent
    # older results: not replayed (the list under the question says their start, cut short)
    replayed = json.dumps(model.requests[-1]["messages"][:-1])
    assert ",shirts," not in replayed and ",knitwear," not in replayed
    assert ",footwear," in replayed  # the newest turn whole: its result fits
    assert sum(FITTED.values()) == fitted  # nothing left out or cut to fit the window


def _catalog_chat(window: int) -> tuple[Any, list[Any], list[str], Any]:
    """The four-turn catalog chat of the test above: its target, tools, categories and model."""

    @tool(side_effects="read")
    def catalog(category: str) -> str:
        """The SKUs of a category, with their prices."""
        return "\n".join(f"SKU-{n:05d},{category},{100 + n}.00" for n in range(250))

    categories = ["knitwear", "denim", "shirts", "footwear"]
    turns: list[Any] = []
    for n, category in enumerate(categories):
        turns += [("catalog", {"category": category}), f"{120 + n} {category} SKUs."]
    model = ScriptedChat([*turns, "Done."])
    return (
        ReAct(system_prompt="You work.", model=model, context_window=window),
        [catalog],
        categories,
        model,
    )


async def test_with_memory_unreachable_the_replay_takes_memorys_unused_part_too() -> None:
    """Memory down for the whole chat (an outage): the run store's turns are replayed as with
    memory off, and memory's part of the context budget, which holds nothing then (no memory
    context, no earlier turn said under ``## This conversation``), goes to the newest turns
    whole as the facts' unused room does with memory off: on the small window the newest
    turn's result is still replayed whole."""
    service = FakeMemoryService()
    service.fail = {"context", "messages"}
    async with Harness(config=Settings(), memory=service.client()) as h:
        react, tools, categories, model = _catalog_chat(6_000)
        agent = arm(h.wrap(react, id="unreachable"), tools)
        for category in categories:
            done = await agent.run(f"How many {category} SKUs?", user="ada", thread=THREAD)
            assert done.status is RunStatus.SUCCESS, done.error
        last = await agent.run("And all of them?", user="ada", thread=THREAD)
        assert last.status is RunStatus.SUCCESS, last.error
    sent = json.dumps(model.requests[-1]["messages"])
    for n, category in enumerate(categories):
        assert f"How many {category} SKUs?" in sent and f"{120 + n} {category} SKUs." in sent
    assert ",shirts," not in sent and ",knitwear," not in sent
    assert ",footwear," in sent  # the newest turn whole


def _lists_any(status: Any, endings: Set[RunStatus]) -> bool:
    """Whether a listing of ``status`` (one, several or ``None``) lists any of ``endings``."""
    statuses = {status} if isinstance(status, RunStatus) else set(status or ())
    return bool(statuses & endings)


async def test_a_run_store_that_cannot_list_the_earlier_turns_is_one_warning(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run store answers no listing of the chat's ended turns (it is down): the turn still
    answers, its request is its question alone — no earlier turn, nothing past the window —
    and the run says so once (``earlier_turns``), whichever read met the failure first."""
    react, tools, categories, model = _catalog_chat(6_000)
    agent = arm(harness.wrap(react, id="unlisted", without={"memory"}), tools)
    for category in categories[:2]:
        done = await agent.run(f"How many {category} SKUs?", user="ada", thread=THREAD)
        assert done.status is RunStatus.SUCCESS, done.error
    listed = harness.runs.iterate

    def down(**kwargs: Any) -> Any:
        if _lists_any(kwargs.get("status"), conversation.ASKED):
            raise ConnectionError("the run store is down")
        return listed(**kwargs)

    monkeypatch.setattr(harness.runs, "iterate", down)
    before = len(model.requests)
    events = [e async for e in agent.stream("And all of them?", user="ada", thread=THREAD)]
    assert events[-1].type is RunEventType.RUN_FINISHED
    warned = [e.data["message"] for e in events if e.data.get("code") == "earlier_turns"]
    assert warned == ["the conversation's earlier turns: the run store is down"]
    asked = [m for m in model.requests[before]["messages"] if m["role"] != "system"]
    assert len(asked) == 1 and "And all of them?" in json.dumps(asked)


def test_the_turns_are_spent_from_the_newest_back_question_and_answer_first() -> None:
    called = Said(Speaker.ASSISTANT, "", tool_calls=(Called("c1", "catalog"),))

    def turn(n: int) -> list[Said]:
        return [
            Said(Speaker.USER, f"question {n}"),
            called,
            Said(Speaker.TOOL, "row " * 400, tool_call_id="c1"),
            Said(Speaker.ASSISTANT, f"answer {n}"),
        ]

    turns = [turn(n) for n in range(3)]
    said = [[s.content for s in t] for t in conversation._fitted(turns, 1)]
    assert said == [["question 2", "answer 2"]]  # the newest turn's text, even over the budget
    said = [[s.content for s in t] for t in conversation._fitted(turns, 60)]
    assert said == [[f"question {n}", f"answer {n}"] for n in range(3)]  # older ones: their text
    assert conversation._fitted(turns, 100_000) == turns  # all of it whole, where it fits


@pytest.mark.parametrize("framework", MODELLED)
async def test_a_blank_message_is_no_run_and_never_reaches_the_thread(
    memory_harness: Harness, tmp_path: Path, framework: str
) -> None:
    """An empty or whitespace-only message is refused before a run opens (ADV-1): a provider
    refuses a blank user message (Anthropic does), and kept in the thread it would fail every
    later turn. Nothing is sent to the model, nothing recorded; the next message goes on."""
    seen: list[Any] = []
    target, tools = await BUILDERS[framework](memory_harness, [], tmp_path, [], seen=seen)
    agent = arm(memory_harness.wrap(target, id=f"blank-{framework}", without={"memory"}), tools)
    for blank in ("", "  \n\t "):
        with pytest.raises(ConfigurationError, match="blank"):
            await agent.run(blank, user="ada", thread=THREAD)
        with pytest.raises(ConfigurationError, match="blank"):
            [e async for e in agent.stream(blank, user="ada", thread=THREAD)]
        with pytest.raises(ConfigurationError, match="blank"):
            await agent.start(blank, user="ada", thread=THREAD)
    assert runs_in_order(memory_harness) == []  # no run opened
    forget(seen)
    after = await agent.run("What is the locker code?", user="ada", thread=THREAD)
    assert after.status is RunStatus.SUCCESS, after.error
    assert "What is the locker code?" in told(seen)


async def test_a_function_reads_the_earlier_turns_as_its_history(harness: Harness) -> None:
    given: list[tuple[list[Said] | None, str | None]] = []

    async def answer(input: str, agent: Runtime) -> str:
        given.append((agent.history, agent.context))
        return f"noted: {input}"

    agent = harness.wrap(answer, id="fn-history")
    await agent.run("The locker code is 4242.", user="ada", thread=THREAD)
    await agent.run("What is the locker code?", user="ada", thread=THREAD)
    await agent.run("alone", user="ada")  # no conversation: no history
    (first, _), (second, context), (alone, alone_context) = given
    assert first is None and alone is None and alone_context is None
    assert second is not None
    # its context says when the earlier turn was asked (``chats``), and no more
    assert context is not None and context.startswith(chats.HEADING) and "4242." in context
    assert [(s.role, s.content) for s in second] == [
        (Speaker.USER, "The locker code is 4242."),
        (Speaker.ASSISTANT, "noted: The locker code is 4242."),
    ]
    key = conversation_key("default", "ada", THREAD)
    one = runs_in_order(harness)[0]
    assert [s.id for s in second] == [question_id(key, one), answer_id(key, one)]


def runs_in_order(harness: Harness) -> list[str]:
    """The ids of the runs the in-process store keeps, oldest first."""
    runs = harness.runs._runs.values()  # type: ignore[attr-defined]
    return [r.run_id for r in sorted(runs, key=lambda r: r.created_at)]


async def test_the_earlier_turns_are_the_run_stores_answered_ones_in_order(
    harness: Harness,
) -> None:
    seen: list[list[Said]] = []

    async def answer(input: str, agent: Runtime) -> str:
        if input == "fail":
            raise RuntimeError("no")
        if input == "three":
            seen.append(await earlier(agent))
        return f"re: {input}"

    agent = harness.wrap(answer, id="fn-turns")
    for text in ("one", "fail", "two"):
        await agent.run(text, user="ada", thread=THREAD)
    await agent.run("other user", user="bob", thread=THREAD)
    await agent.run("other thread", user="ada", thread="elsewhere")
    await agent.run("three", user="ada", thread=THREAD)
    runs = runs_in_order(harness)
    one, two = runs[0], runs[2]
    key = conversation_key("default", "ada", THREAD)
    assert [(s.role.value, s.content, s.id) for s in seen[0]] == [
        ("user", "one", question_id(key, one)),
        ("assistant", "re: one", answer_id(key, one)),
        ("user", "two", question_id(key, two)),
        ("assistant", "re: two", answer_id(key, two)),
    ]  # a failed turn, another user's, another thread's and the run itself left out
    assert rendered(seen[0]).splitlines()[1:] == [
        "user: one",
        "assistant: re: one",
        "user: two",
        "assistant: re: two",
    ]


async def test_a_turn_cut_short_by_its_budget_is_a_turn_with_its_answer(harness: Harness) -> None:
    from trellis import Budget

    @tool(side_effects="read")
    def stock(sku: str) -> int:
        """Units of a SKU in stock."""
        return 7

    seen: list[list[Said]] = []

    async def answer(input: str, agent: Runtime) -> str:
        if input == "again":
            seen.append(await earlier(agent))
            return "ok"
        said = await agent.tools.call("stock", sku="a")  # past the budget: not run
        return f"partly: {said}"

    agent = arm(harness.wrap(answer, id="fn-partial", budget=Budget(max_tool_calls=0)), [stock])
    first = await agent.run("count", user="ada", thread=THREAD)
    assert first.status is RunStatus.PARTIAL
    await agent.run("again", user="ada", thread=THREAD)
    assert [(s.role.value, s.content) for s in seen[0]] == [
        ("user", "count"),
        ("assistant", first.answer),
    ]


async def test_no_earlier_turns_outside_a_conversation_or_inside_a_child() -> None:
    from types import SimpleNamespace

    alone = SimpleNamespace(parent=None, thread="run_1", run_id="run_1")
    child = SimpleNamespace(parent=object(), thread="t", run_id="run_2")
    assert await earlier(alone) == [] and await earlier(child) == []  # type: ignore[arg-type]


async def test_a_framework_keeping_its_own_thread_gets_no_earlier_turns(harness: Harness) -> None:
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.chat_model import ScriptedChatModel

    model = ScriptedChatModel(turns=["noted", "4242"])
    agent = harness.wrap(create_agent(model, tools=[], checkpointer=InMemorySaver()), id="own")
    await agent.run("The locker code is 4242.", user="ada", thread=THREAD)
    await agent.run("What is the locker code?", user="ada", thread=THREAD)
    # the checkpointer replays the thread once; the run store's turns are not added beside it
    said = [str(m.content) for m in model.seen[1]]
    assert said.count("The locker code is 4242.") == 1


async def test_a_failing_run_store_read_is_a_warning(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(runtime: Any) -> list[Said]:
        raise RuntimeError("the store is down")

    monkeypatch.setattr(conversation, "earlier", broken)
    events = []

    async def answer(input: str, agent: Runtime) -> str:
        return "ok"

    agent = harness.wrap(answer, id="fn-down")
    async for event in agent.stream("hi", user="ada", thread=THREAD):
        events.append(event)
    warned = [e.data for e in events if e.type is RunEventType.CUSTOM]
    assert any(w.get("code") == "earlier_turns" for w in warned)
    assert events[-1].type is RunEventType.RUN_FINISHED


# --------------------------------------------------------------------------- the sessions
@pytest.mark.parametrize("framework", ["claude_agent_sdk", "kimi"])
async def test_the_conversations_session_is_continued_only_where_it_is_kept(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    seen: list[Any] = []
    target, tools = await BUILDERS[framework](harness, [], tmp_path, [], seen=seen)
    agent = arm(harness.wrap(target, id=f"sess-{framework}"), tools)
    await agent.run("The locker code is 4242.", user="ada", thread=THREAD)
    key = conversation_key("default", "ada", THREAD)
    session = agent.sessions[key].session
    forget(seen)
    await agent.run("What is the locker code?", user="ada", thread=THREAD)
    assert agent.sessions[key].session == session  # the same session, one turn on
    assert "4242" in told(seen)
    # another process holds no session (its agent kept none). Claude's is in the run store,
    # where the last turn ended (``_history_kept``): resumed from there, its transcript and all.
    # An ACP agent keeps its own on its machine: the run store's turns instead
    agent.sessions = LRU()
    await agent.aclose()  # nor any live process of the conversation's
    forget(seen)
    await agent.run("And again?", user="ada", thread=THREAD)
    assert "4242" in told(seen)
    record = json.loads(seen[-1].read_text()) if framework == "claude_agent_sdk" else None
    if record is not None:
        assert record["resume"] == session, record
        assert "Earlier in this conversation" not in record["context"]
        assert agent.sessions[key].session == session  # and kept here for the turn after
    await agent.run("no thread", user="ada")  # a run of its own keeps no session for later
    assert list(agent.sessions) == [key]


async def test_a_session_whose_turn_failed_is_not_the_next_turns(
    harness: Harness, tmp_path: Path
) -> None:
    """A session its framework can no longer send — its provider refused the session's own
    request and said a retry will not help — is refused again at every turn that continues it
    (Kimi Code's, whose reloaded log held a tool call its provider refuses: one such turn,
    then every later turn of the conversation, 21 of them in one suite). That turn keeps no
    session, here or in the run store: the next turn starts a new one, and is given the
    conversation as a worker that kept none is (the run store's turns). A turn that failed any
    other way keeps it."""
    from types import SimpleNamespace

    from trellis import Hooks
    from trellis.harness.pipeline import _kept_session

    class Refused(Hooks):
        """A turn whose session its provider refused for good, as an ACP agent's adapter marks
        it (``Runtime.session_refused``)."""

        async def on_run_start(self, run: Runtime) -> None:
            run.session_refused = run.task == "Never mind."

    seen: list[Any] = []
    target, tools = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [], seen=seen)
    agent = arm(harness.wrap(target, id="sess-failed", hooks=[Refused()]), tools)
    await agent.run("The locker code is 4242.", user="ada", thread=THREAD)
    key = conversation_key("default", "ada", THREAD)
    session = agent.sessions[key].session
    journal = SimpleNamespace(
        session=session, transcripts={}, in_background=[], handed_on=[], session_note=None
    )
    failed = SimpleNamespace(status=RunStatus.ERROR)
    other = SimpleNamespace(
        parent=None, conversation=key, run_id="run_failed", session_refused=False
    )
    _kept_session(agent, other, journal, failed)  # type: ignore[arg-type]
    assert agent.sessions[key].session == session  # failed another way (its process died): resumed

    refused = await agent.run("Never mind.", user="ada", thread=THREAD)
    assert key not in agent.sessions
    record = await harness.runs.get(refused.run_id)
    assert record is not None  # nor kept past its end: what it kept holds no session
    kept = await Journal.read(record.checkpoint, harness.runs.artifacts, tenant="default")
    assert kept.session is None and not kept.transcripts
    forget(seen)
    again = await agent.run("What is the locker code?", user="ada", thread=THREAD)
    assert again.status is RunStatus.SUCCESS, again.error
    record = json.loads(seen[-1].read_text())
    assert record["resume"] is None and "4242" in record["context"]
    assert agent.sessions[key].session != session  # the new session, kept for the turn after


@pytest.mark.parametrize("framework", ["claude_agent_sdk", "kimi"])
async def test_a_continued_session_with_memory_on_gets_no_memory_window_beside_it(
    memory_harness: Harness, tmp_path: Path, framework: str
) -> None:
    """The session the framework continues replays the earlier turns; memory's window of the
    same turns is not put into the context beside it (ADR 0005 §4: one owner of the history).
    Where no session is kept (another process), the window is the history again."""
    seen: list[Any] = []
    target, tools = await BUILDERS[framework](memory_harness, [], tmp_path, [], seen=seen)
    agent = arm(memory_harness.wrap(target, id=f"sess-mem-{framework}"), tools)
    earlier_turn = "The locker code is 4242."
    await agent.run(earlier_turn, user="ada", thread=THREAD)
    await memory_harness.writes.drain()
    forget(seen)
    second = await agent.run("What is the locker code?", user="ada", thread=THREAD)
    assert second.status is RunStatus.SUCCESS, second.error
    # the continued session carries the earlier turn once; the window adds no second copy
    assert told(seen).count(earlier_turn) == 1
    await memory_harness.writes.drain()
    agent.sessions = LRU()  # another process: no session kept, memory's window instead
    forget(seen)
    third = await agent.run("And again?", user="ada", thread=THREAD)
    assert third.status is RunStatus.SUCCESS, third.error
    assert told(seen).count(earlier_turn) == 1


# --------------------------------------------------------------------------- busy conversations
@pytest.mark.parametrize("mode", [m.value for m in Mode])
@pytest.mark.parametrize("framework", sorted(BUILDERS))
async def test_a_message_to_a_busy_conversation(
    harness: Harness,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    framework: str,
    mode: str,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    held: list[str] = []

    @tool(side_effects="read")
    async def hold() -> str:
        """Wait for the record to come in."""
        held.append("started")
        started.set()
        await release.wait()
        return "held"

    seen: list[Any] = []
    plan = [("hold", {})]
    target, tools = await BUILDERS[framework](harness, [hold], tmp_path, plan, seen=seen)
    agent = arm(harness.wrap(target, id=f"busy-{framework}"), tools)
    first = asyncio.create_task(agent.run("Look it up.", user="ada", thread=THREAD))
    await asyncio.wait_for(started.wait(), 60)
    second = asyncio.create_task(agent.run("Also say hello.", user="ada", thread=THREAD, mode=mode))
    await asyncio.sleep(0.3)  # it arrives while the first works
    if mode == "interrupt":
        a = await asyncio.wait_for(first, 60)
        assert a.status is RunStatus.CANCELLED  # the newer message took over
        release.set()
        b = await asyncio.wait_for(second, 60)
        assert b.status is RunStatus.SUCCESS, b.error
        if seen:  # (a function has no model: its history is its own test's)
            # the conversation went on from the cancelled turn: the newer turn's model call
            # has the cancelled question
            assert any("Look it up." in r and "Also say hello." in r for r in requests(seen))
        return
    assert not second.done()  # it waits, or the first run took it
    release.set()
    a, b = await asyncio.wait_for(asyncio.gather(first, second), 60)
    assert a.status is RunStatus.SUCCESS and b.status is RunStatus.SUCCESS, (a.error, b.error)
    assert b.run_id != a.run_id
    steered = mode == "steer" and agent.adapter.steers(agent.target)
    if steered:
        assert b.answer == a.answer and held == ["started"]  # the first run answered both
        assert "Also say hello." in told(seen)
        record = await harness.runs.get(b.run_id, tenant="default")
        assert record is not None and record.output == a.answer
    else:
        # its own turn, after the first: its model calls the tool again — Kimi's continues
        # the first turn's session, whose history holds the call's result already
        assert held == ["started"] * (1 if framework == "kimi" else 2)
    unsteered = "waits for the working run to end" in caplog.text
    assert unsteered is (mode == "steer" and not steered)


async def test_a_steered_message_is_in_the_runs_transcript_with_its_own_id(
    memory_service: FakeMemoryService,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @tool(side_effects="read")
    async def hold() -> str:
        """Wait for the record to come in."""
        started.set()
        await release.wait()
        return "held"

    async with Harness(config=Settings(), memory=memory_service.client()) as h:
        model = PlannedChat([("hold", {})])
        agent = arm(h.wrap(ReAct(system_prompt="You work.", model=model), id="steered"), [hold])
        first = asyncio.create_task(agent.run("Look it up.", user="ada", thread=THREAD))
        await asyncio.wait_for(started.wait(), 30)
        events: list[Any] = []

        async def follow() -> None:
            async for event in agent.stream(
                "Also say hello.", user="ada", thread=THREAD, mode="steer"
            ):
                events.append(event)

        second = asyncio.create_task(follow())
        await asyncio.sleep(0.2)
        release.set()
        a = await first
        await second
        await h.writes.drain()
    key = conversation_key("acme", "ada", THREAD)
    b_run = events[0].run_id
    stored = memory_service.threads[key]
    ids = {m["content"]: (m.get("custom_metadata") or {}).get("message_id") for m in stored}
    assert ids["Also say hello."] == question_id(key, b_run)  # steered: its own run's id
    assert ids["Look it up."] == question_id(key, a.run_id)
    # the steered run streams the first run's answer under that answer's id, and ends
    texts = [e for e in events if e.type is RunEventType.TEXT_MESSAGE_START]
    assert [e.message_id for e in texts] == [answer_id(key, a.run_id)]
    assert events[-1].type is RunEventType.RUN_FINISHED and events[-1].data["result"] == a.answer


async def test_a_steer_the_working_run_never_takes_runs_as_its_own_turn(
    harness: Harness,
) -> None:
    model = PlannedChat([], stall=0.5)  # its one model call: under way as the message comes
    agent = harness.wrap(ReAct(system_prompt="You work.", model=model), id="late")
    first = asyncio.create_task(agent.run("Look it up.", user="ada", thread=THREAD))
    # the call is under way when the message comes, whatever the machine's speed: on a slow
    # runner a fixed wait ended before the call began, and the first run took the message
    await asyncio.wait_for(model.script.arrived.wait(), 30)
    b = await agent.run("Also say hello.", user="ada", thread=THREAD, mode="steer")
    a = await first
    assert a.status is RunStatus.SUCCESS and b.status is RunStatus.SUCCESS
    # no model call after the message came: the first run did not take it, so it ran itself,
    # its question the last the model was asked, the earlier turn before it
    said = [
        c if isinstance(c := m["content"], str) else c[-1]["text"]  # the context comes first
        for m in model.requests[-1]["messages"]
        if m["role"] == "user"
    ]
    assert said == ["Look it up.", "Also say hello."]
    assert len(model.requests) == 2


async def test_a_steered_message_is_in_the_follow_ups_history_before_the_answer_it_got(
    harness: Harness,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @tool(side_effects="read")
    async def hold() -> str:
        """Wait for the record to come in."""
        started.set()
        await release.wait()
        return "held"

    model = PlannedChat([("hold", {})])
    agent = arm(harness.wrap(ReAct(system_prompt="You work.", model=model), id="told"), [hold])
    first = asyncio.create_task(agent.run("Look it up.", user="ada", thread=THREAD))
    await asyncio.wait_for(started.wait(), 30)
    second = asyncio.create_task(agent.run("Also hi.", user="ada", thread=THREAD, mode="steer"))
    await asyncio.sleep(0.2)
    release.set()
    a, b = await asyncio.gather(first, second)
    assert b.answer == a.answer
    seen: list[list[Said]] = []

    async def look(input: str, agent: Runtime) -> str:
        seen.append(await earlier(agent))
        return "ok"

    looking = harness.wrap(look, id="told-look")
    looking.id = agent.id  # read the same agent's turns
    await looking.run("And now?", user="ada", thread=THREAD)
    assert [(s.role.value, s.content) for s in seen[0]] == [
        ("user", "Look it up."),
        ("user", "Also hi."),
        ("assistant", a.answer),
    ]  # the steered message once, before the answer that answered both


async def test_a_steered_runs_structured_answer_is_its_result_without_text(
    harness: Harness,
) -> None:
    from trellis.contracts import RunOutcome
    from trellis.harness import pipeline
    from trellis.harness.result import Result

    async def answer(input: str, agent: Runtime) -> str:
        return "unused"

    agent = harness.wrap(answer, id="structured")
    record = await agent._opened("q", user="ada", thread=THREAD, tenant=None)
    events: list[Any] = []
    answered = Result(run_id="run_x", status=RunStatus.SUCCESS, answer={"total": 3})
    result = await pipeline._answered_by(agent, record, answered, events.append)
    assert result.answer == {"total": 3} and result.run_id == record.run_id
    kinds = [e.type for e in events]
    assert RunEventType.TEXT_MESSAGE_START not in kinds
    assert events[-1].outcome is RunOutcome.SUCCESS


async def test_a_steered_run_its_store_ended_first_ends_as_the_store_says(
    harness: Harness,
) -> None:
    from trellis.harness import pipeline
    from trellis.harness.result import Result

    async def answer(input: str, agent: Runtime) -> str:
        return "unused"

    agent = harness.wrap(answer, id="steered")
    record = await agent._opened("q", user="ada", thread=THREAD, tenant=None)
    await harness.runs.finish(record.run_id, RunStatus.CANCELLED)
    events: list[Any] = []
    answered = Result(run_id="run_x", status=RunStatus.SUCCESS, answer={"total": 3})
    result = await pipeline._answered_by(agent, record, answered, events.append)
    assert result.status is RunStatus.CANCELLED and result.answer is None
    assert [e.outcome for e in events if e.type is RunEventType.RUN_FINISHED] == ["cancelled"]


async def test_turns_give_each_message_to_the_run_holding_the_turn_once() -> None:
    turns = Turns()
    async with turns.taken("c", "run_1", steers=True) as live:
        assert live is not None and turns.live("c") is live
        waiting = asyncio.create_task(live.steered("hello", "run_2"))
        await asyncio.sleep(0)
        assert turns.steered("c", "run_other") == []  # not the run holding the turn
        [taken] = turns.steered("c", "run_1")
        assert (taken.text, taken.run_id, taken.taken) == ("hello", "run_2", True)
        assert turns.steered("c", "run_1") == []  # once
    assert await waiting is True and turns.live("c") is None
    assert turns.steered("c", "run_1") == []


# --------------------------------------------------------------------------- message ids
async def test_every_message_keeps_one_id_on_the_stream_and_in_memory_across_a_resume(
    memory_service: FakeMemoryService,
) -> None:
    @tool(side_effects="irreversible")
    def refund(order: str) -> str:
        """Refund an order."""
        return f"refunded {order}"

    async with Harness(config=Settings(), memory=memory_service.client()) as h:
        model = PlannedChat([("refund", {"order": "o-1"})])
        agent = arm(h.wrap(ReAct(system_prompt="You work.", model=model), id="ids"), [refund])
        events = [e async for e in agent.stream("Refund o-1.", user="ada", thread=THREAD)]
        paused = events[-1]
        assert paused.outcome is not None and paused.outcome.value == "interrupt"
        interrupt = paused.data["interrupt"]["interrupt_id"]
        done = await agent.resume(interrupt, "approve", reviewer="lead")
        assert done.status is RunStatus.SUCCESS
        await h.writes.drain()
    key = conversation_key("acme", "ada", THREAD)
    run = done.run_id
    stored = memory_service.threads[key]
    meta = [m.get("custom_metadata") or {} for m in stored]
    assert all(m["run_id"] == run for m in meta)  # each linked to its run
    questions = {m["message_id"] for s, m in zip(stored, meta, strict=True) if s["role"] == "USER"}
    assert questions == {question_id(key, run)}  # the same question in both attempts
    results = [(s, m) for s, m in zip(stored, meta, strict=True) if s["role"] == "TOOL"]
    assert results
    for said, m in results:
        assert m["message_id"] == result_id(key, said["tool_call_id"])
        assert m["tool_call_id"] == said["tool_call_id"]
    answers = [m for s, m in zip(stored, meta, strict=True) if s["role"] == "ASSISTANT"]
    assert answers[-1]["message_id"] == answer_id(key, run)
    calls = [m for s, m in zip(stored, meta, strict=True) if s.get("tool_calls")]
    assert calls and all(m["tool_call_id"] == calls[0]["tool_call_id"] for m in calls)


async def test_the_stream_says_the_ids_memory_keeps(
    memory_service: FakeMemoryService,
) -> None:
    @tool(side_effects="read")
    def lookup(sku: str) -> str:
        """Units of a SKU."""
        return f"{sku}: 3"

    async with Harness(config=Settings(), memory=memory_service.client()) as h:
        model = PlannedChat([("lookup", {"sku": "a"})])
        agent = arm(h.wrap(ReAct(system_prompt="You work.", model=model), id="sids"), [lookup])
        events = [e async for e in agent.stream("How many a?", user="ada", thread=THREAD)]
        await h.writes.drain()
    key = conversation_key("acme", "ada", THREAD)
    run = events[0].run_id
    text = {e.message_id for e in events if e.type is RunEventType.TEXT_MESSAGE_START}
    result = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert text == {answer_id(key, run)}
    assert [e.message_id for e in result] == [result_id(key, str(e.tool_call_id)) for e in result]
    stored = {
        (m.get("custom_metadata") or {}).get("message_id") for m in memory_service.threads[key]
    }
    assert text <= stored and {e.message_id for e in result} <= stored


def test_ids_are_the_conversations_and_survive_a_cleared_result() -> None:
    from types import SimpleNamespace

    runtime = SimpleNamespace(conversation="conv_a", run_id="run_1", attempt=2)
    call = Called("c1", "lookup", {"q": "x"})
    said = [
        Said(Speaker.USER, "q"),
        Said(Speaker.ASSISTANT, "", tool_calls=(call,)),
        Said(Speaker.TOOL, "a long result", tool_call_id="c1"),
        Said(Speaker.ASSISTANT, "thinking"),
        Said(Speaker.USER, "steered", id="msg_given"),
        Said(Speaker.ASSISTANT, "the answer"),
    ]
    ids = [s.id for s in identified(said, runtime)]  # type: ignore[arg-type]
    assert ids == [
        question_id("conv_a", "run_1"),
        message_id("conv_a", "call:c1"),
        result_id("conv_a", "c1"),
        said_id("conv_a", "run_1", said[3], 0),
        "msg_given",
        answer_id("conv_a", "run_1"),
    ]
    # what the run said on the way is named by what it said, not by the attempt: a resumed
    # attempt that says it again names it the same, and another time it is said is another
    later = SimpleNamespace(conversation="conv_a", run_id="run_1", attempt=3)
    again = identified([*said[:4], said[3], *said[4:]], later)  # type: ignore[arg-type]
    assert again[3].id == ids[3] and again[4].id == said_id("conv_a", "run_1", said[3], 1)
    assert len({s.id for s in again}) == len(again)
    # a paused attempt has not answered: its last words are not the run's answer
    paused = identified(said, runtime, answered=False)  # type: ignore[arg-type]
    assert paused[-1].id == said_id("conv_a", "run_1", said[-1], 0) != ids[-1]
    cleared = [*said[:2], Said(Speaker.TOOL, "[cleared]", tool_call_id="c1"), *said[3:]]
    assert [s.id for s in identified(cleared, runtime)] == ids  # type: ignore[arg-type]
    other = SimpleNamespace(conversation="conv_b", run_id="run_1", attempt=2)
    assert not set(ids[:4]) & {s.id for s in identified(said, other)}  # type: ignore[arg-type]
    kept = recorded(identified(said, runtime)[2])  # type: ignore[arg-type]
    assert said_of(kept).id == result_id("conv_a", "c1")  # through the write spool


async def test_a_langgraph_transcript_keeps_a_steered_message_as_said() -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    from trellis.harness.adapters.langgraph import added
    from trellis.harness.middleware import STEERED

    messages = [
        HumanMessage("question"),
        AIMessage("", tool_calls=[{"id": "c1", "name": "hold", "args": {}}]),
        ToolMessage("held", tool_call_id="c1"),
        HumanMessage("also", id="msg_x", response_metadata={STEERED: "run_2"}),
        AIMessage("done"),
    ]
    said = added(messages)
    assert [(s.role, s.content, s.id) for s in said if s.role is Speaker.USER] == [
        (Speaker.USER, "also", "msg_x")
    ]
    assert said[-1].content == "done"


def test_unsteered_targets_say_so_once(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        conversation.steering("agent-x", "acp")
        conversation.steering("agent-x", "acp")
    assert caplog.text.count("waits for the working run to end") == 1


@pytest.mark.parametrize("awaited", [False, True])
async def test_the_runs_own_model_input_filter_goes_first(harness: Harness, awaited: bool) -> None:
    from agents import Agent as OpenAIAgent
    from agents import RunConfig
    from agents.run_config import ModelInputData

    from tests.support.openai_model import ScriptedModel

    def own(data: Any) -> ModelInputData:
        given = data.model_data
        return ModelInputData(input=[*given.input], instructions="Answer briefly.")

    async def own_async(data: Any) -> ModelInputData:
        return own(data)

    model = ScriptedModel(["ok"])
    agent = harness.wrap(OpenAIAgent(name="f", model=model), id=f"filter-{awaited}")
    config = RunConfig(call_model_input_filter=own_async if awaited else own)
    result = await agent.run("hi", user="ada", framework_options={"run_config": config})
    assert result.status is RunStatus.SUCCESS
    assert model.system == [dated("Answer briefly.")]  # theirs ran, ours after it


async def test_a_last_turns_session_the_cli_cannot_continue_gives_the_turns_instead(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session read from the run store for a worker that kept none is one the CLI could
    not continue (a transcript it refuses): the turn runs again from its prompt, given the
    conversation's turns, as a turn with no session is — never without them."""
    from trellis.harness import pipeline

    seen: list[Any] = []
    target, tools = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [], seen=seen)
    agent = arm(harness.wrap(target, id="sess-unresumable"), tools)
    await agent.run("The locker code is 4242.", user="ada", thread=THREAD)

    async def unloadable(agent: Any, identity: Any, asked: Any, journal: Any) -> bool:
        journal.session, journal.transcripts = "a-session-no-cli-holds", {}
        return True

    monkeypatch.setattr(pipeline, "_last_turns_session", unloadable)
    agent.sessions = LRU()
    await agent.aclose()
    forget(seen)
    events: list[Any] = []
    async for event in agent.stream("What is the locker code?", user="ada", thread=THREAD):
        events.append(event)
    assert events[-1].type is RunEventType.RUN_FINISHED
    warned = [e.data["message"] for e in events if e.data.get("code") == "claude_session"]
    assert warned and "a-session-no-cli-holds" in warned[0]
    record = json.loads(seen[-1].read_text())
    assert record["resume"] is None and "Earlier in this conversation" in record["context"]
    assert "4242" in record["context"]


async def test_a_turn_another_worker_served_is_resumed_from_the_run_store(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session kept here never saw the turn another worker served since (the second): it
    is dropped (``_served_elsewhere``), and the session that worker's turn ended in, kept in
    the run store, is resumed — its transcript holds both turns."""
    from trellis.harness import pipeline

    read: list[tuple[bool, str | None, list[str]]] = []
    real = pipeline._last_turns_session

    async def reading(agent: Any, identity: Any, asked: Any, journal: Any) -> bool:
        found = await real(agent, identity, asked, journal)
        kept = journal.transcripts.get(journal.session) or []
        read.append((found, journal.session, [e["prompt"] for e in kept if "prompt" in e]))
        return found

    monkeypatch.setattr(pipeline, "_last_turns_session", reading)
    seen: list[Any] = []
    target, tools = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [], seen=seen)
    agent = arm(harness.wrap(target, id="sess-elsewhere"), tools)
    first = await agent.run("The locker code is 4242.", user="ada", thread=THREAD)
    key = conversation_key("default", "ada", THREAD)
    stale = agent.sessions[key].model_copy(deep=True)
    session = stale.session
    await agent.run("The gate code is 1717.", user="ada", thread=THREAD)
    # as on the worker that served only the first turn: its session, its last turn
    agent.sessions[key], agent.turned[key] = stale, first.run_id
    await agent.aclose()
    forget(seen)
    read.clear()
    await agent.run("What are the codes?", user="ada", thread=THREAD)
    assert json.loads(seen[-1].read_text())["resume"] == session
    # the session read from the run store: the other worker's turn in its transcript
    assert read == [(True, session, ["The locker code is 4242.", "The gate code is 1717."])]


@pytest.mark.host_execution
@pytest.mark.parametrize("framework", paying.SESSIONED)
async def test_the_turn_after_a_resumed_one_continues_the_session_kept_here(
    harness: Harness, tmp_path: Path, framework: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn paused on a write, a new message while it waits — served here, in the session
    kept here — then the answer that resumes the paused turn: the resumed turn is no later than
    that message, so the turn after it goes on in the session kept here. It was taken for a
    turn another worker served (``_served_elsewhere``): the session was dropped, and Kimi was
    given the whole conversation again in a new one."""
    from trellis.harness import pipeline

    paying.PAID.clear()
    agent, _ = await paying.payer(framework, harness, tmp_path)
    read: list[str] = []
    real = pipeline._last_turns_session

    async def reading(agent: Any, identity: Any, asked: Any, journal: Any) -> bool:
        read.append(identity.run_id)
        return await real(agent, identity, asked, journal)

    monkeypatch.setattr(pipeline, "_last_turns_session", reading)
    await paying.paused_and_answered(agent)
    assert len(read) == 1  # the first turn's, which no session kept here could serve


async def test_a_resumed_turn_that_keeps_a_session_of_its_own_is_its_latest_turn(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The message sent while a turn waited went on in another session than the one the
    resumed turn keeps (another worker's): that session never saw the message, so the turn
    after reads the conversation's session from the run store, as after any turn served
    elsewhere."""
    from trellis.harness import pipeline
    from trellis.harness.journal import Journal

    paying.PAID.clear()
    agent, _ = await paying.payer("claude_agent_sdk", harness, tmp_path)
    key = conversation_key("default", "ada", paying.THREAD)
    read: list[str] = []
    real = pipeline._last_turns_session

    async def reading(agent: Any, identity: Any, asked: Any, journal: Any) -> bool:
        read.append(identity.run_id)
        return await real(agent, identity, asked, journal)

    monkeypatch.setattr(pipeline, "_last_turns_session", reading)
    await agent.run("hello", user="ada", thread=paying.THREAD)
    paused = await agent.run(paying.PAY, user="ada", thread=paying.THREAD)
    assert paused.interrupt is not None
    await agent.run("is it paid?", user="ada", thread=paying.THREAD)
    agent.sessions[key] = Journal(session="another-workers")  # where the message went on
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS and agent.turned[key] == paused.run_id
    after = await agent.run("thanks", user="ada", thread=paying.THREAD)
    assert after.status is RunStatus.SUCCESS and read[-1] == after.run_id
