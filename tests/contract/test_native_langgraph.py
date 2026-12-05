"""Contract: what the harness adds to a LangChain or Deep Agents graph changes nothing else of
the framework's own behaviour ([frameworks/capabilities.md](../../docs/frameworks/capabilities.md),
"What the harness adds to each request").

Each graph runs alone — its own ``ainvoke``, its own checkpointer, a turn at a time — and
wrapped (``h.wrap``), on a scripted chat-completions endpoint behind a real ``ChatOpenAI``
(:class:`ScriptedChat`: the same replies by call order, so both runs take the same path) that
keeps every request body as the provider gets it. Three graphs as a team builds them:
LangChain's ``create_agent``, the same with ``middleware=trellis.middleware()``, and
``create_deep_agent`` on its default backend; each with commands on this machine allowed and
denied. Two turns: the team's tool called, then words; then words. Every model call is
compared with the alone run's:

* the graph's own tools word for word, in their order. With ``middleware()``: the harness's
  after them (the scheduling tools, ``list_runs``, and ``sandbox_exec`` where commands may run).
  A Deep Agents graph where commands may run: Deep Agents' own ``execute`` on the harness's
  working folder, and what Deep Agents itself says with it (its ``grep``'s line on regex);
* its system prompt the alone run's, then — each a part of its own after a blank line — what
  ``middleware()`` says of a large result (``KEPT_SAID``), Deep Agents' own section on shell
  paths where it has ``execute``, and the day;
* the conversation the alone run's but for the question, which has the per-turn note before
  it as a part of its own; a result of an earlier turn, marked as current when fetched; and the
  question of a later turn, followed by the note that such values may have changed (**decide**:
  the freshness the harness keeps for every framework);
* everything else of the request the same.

What the graph's checkpointer keeps is what it keeps alone, and the per-turn note: one system
message of a fixed id, replaced each turn. Two expected failures, the doc's **fix** items: the
note is kept in the graph's checkpoint; and without ``middleware()``, the graph is offered no
harness tool.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.middleware.filesystem import _GREP_REGEX_EXECUTE_FALLBACK, _route_host_path_prompt
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from tests.support.models import ScriptedChat
from trellis import Harness, Settings, middleware, sandbox
from trellis.contracts import RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters.langgraph import CONTEXT_MESSAGE_ID
from trellis.harness.middleware import KEPT_SAID
from trellis.harness.own_runs import runs_tools
from trellis.harness.sandbox import given_code
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.schedules import schedule_tools
from trellis.harness.snapshots import EARLIER, NOTE

SYSTEM = "You run a shop. Answer in one line."
TURNS = ["How many JEANS-32 are in stock?", "Should we reorder?"]
REPLIES = [("stock", {"sku": "JEANS-32"}), "7 in stock.", "Yes, reorder."]
DAY = r"It is now \w{3} \d{4}-\d{2}-\d{2} \(UTC; the user's zone is not known\)\."
GRAPHS = ("langchain", "langchain-middleware", "deepagents")
#: The per-turn note's part: ``<memory_context>`` ... ``</memory_context>``.
NOTED = re.compile(r"<memory_context>\n.*\n</memory_context>", re.DOTALL)


@tool
def stock(sku: str) -> str:
    """Units of a SKU in stock, by its SKU code (for example JEANS-32)."""
    return f"{sku}: 7"


stock.metadata = {"side_effects": "read"}


def built(graph: str, model: ScriptedChat, *, wrapped: bool) -> Any:
    """The team's graph: ``middleware()`` only where it is wrapped (alone, the framework's)."""
    saver = InMemorySaver()
    if graph == "deepagents":
        return create_deep_agent(
            model=model, tools=[stock], system_prompt=SYSTEM, checkpointer=saver
        )
    given = middleware() if wrapped and graph == "langchain-middleware" else ()
    return create_agent(
        model, tools=[stock], system_prompt=SYSTEM, middleware=given, checkpointer=saver
    )


@dataclass
class Both:
    alone: list[dict[str, Any]]
    wrapped: list[dict[str, Any]]
    kept: list[Any]  # the alone graph's checkpoint, then the wrapped one's
    statuses: list[RunStatus]


async def both(graph: str, *, commands: bool) -> Both:
    model = ScriptedChat(list(REPLIES))
    alone = built(graph, model, wrapped=False)
    config = {"configurable": {"thread_id": "t"}}
    for question in TURNS:
        await alone.ainvoke({"messages": [{"role": "user", "content": question}]}, config)
    kept = [(await alone.aget_state(config)).values["messages"]]
    theirs = ScriptedChat(list(REPLIES))
    graphed = built(graph, theirs, wrapped=True)
    settings = Settings(host_execution="allow" if commands else "deny")
    async with Harness(config=settings) as h:
        agent = h.wrap(graphed, id=f"contract-{graph}")
        statuses = [(await agent.run(q, user="u", thread="t")).status for q in TURNS]
        key = await h.conversation(user="u", thread="t")
        state = await graphed.aget_state({"configurable": {"thread_id": key}})
    kept.append(state.values.get("messages", []))
    return Both(model.requests, theirs.requests, kept, statuses)


def tools_of(body: dict[str, Any]) -> dict[str, Any]:
    return {t["function"]["name"]: t for t in body.get("tools", [])}


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content)


def harness_tools(graph: str, *, commands: bool) -> set[str]:
    """What the harness offers a graph beside its own tools, per the doc's list."""
    if graph == "deepagents":
        return {"execute"} if commands else set()
    if graph == "langchain":
        return set()  # fix: no harness tool without middleware()
    host = "allow" if commands else "deny"
    return {t.spec.name for t in (*schedule_tools(), *runs_tools(), *given_code(host))}


def system_added(graph: str, *, commands: bool) -> str:
    """The pattern of what follows the team's system prompt, each a part after a blank line."""
    parts = []
    if graph == "langchain-middleware":
        parts.append(re.escape(KEPT_SAID))
    if graph == "deepagents" and commands:  # Deep Agents' own, for a default it cannot map
        shell = _route_host_path_prompt(CompositeBackend(StateBackend(), {"/": StateBackend()}))
        parts.append(re.escape(shell))
    return "".join(f"\n\n{p}" for p in [*parts, DAY])


def turn_of(messages: list[dict[str, Any]]) -> int:
    return sum(m["role"] == "user" for m in messages) - 1


def plain(messages: list[Any]) -> list[tuple[str, Any, str]]:
    """Messages as a conversation reads: their kind, content and calls (not their ids)."""
    return [
        (type(m).__name__, m.content, json.dumps(getattr(m, "tool_calls", []))) for m in messages
    ]


@pytest.fixture(params=[False, True], ids=["commands-denied", "commands-allowed"])
def commands(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> bool:
    """Commands on this machine denied, or allowed: the harness's own default shell given (the
    suite gives none), its runs' folders under the test's."""
    if request.param:
        given = sandbox(LocalFolders(tmp_path / "runs"))
        monkeypatch.setitem(sandbox_module._DEFAULT, "default", given)
    return bool(request.param)


@pytest.mark.parametrize("graph", GRAPHS)
async def test_requests_are_the_frameworks_own_with_listed_additions(
    graph: str, commands: bool
) -> None:
    found = await both(graph, commands=commands)
    assert found.statuses == [RunStatus.SUCCESS] * len(TURNS)
    assert len(found.wrapped) == len(found.alone) == len(REPLIES)
    for kept, given in zip(found.alone, found.wrapped, strict=True):
        for key in (set(kept) | set(given)) - {"messages", "tools"}:
            assert given.get(key) == kept.get(key), key
        theirs, mine = tools_of(kept), tools_of(given)
        assert [n for n in mine if n in theirs] == list(theirs)  # their order kept
        assert set(mine) - set(theirs) == harness_tools(graph, commands=commands)
        for name, spec in theirs.items():
            if graph == "deepagents" and commands and name == "grep":  # Deep Agents' own words
                said = mine[name]["function"]["description"]
                mine[name]["function"]["description"] = said.replace(
                    _GREP_REGEX_EXECUTE_FALLBACK, "", 1
                )
                assert said != mine[name]["function"]["description"]
            assert mine[name] == spec, name
        before, after = kept["messages"], given["messages"]
        assert before[0] == {"role": "system", "content": SYSTEM}
        assert after[0]["role"] == "system"
        added = text_of(after[0]["content"]).removeprefix(SYSTEM)
        assert re.fullmatch(system_added(graph, commands=commands), added), added
        assert len(after) == len(before)
        turn, question = turn_of(before), len(before) - 1
        while before[question]["role"] != "user":
            question -= 1
        for at, (was, now) in enumerate(zip(before, after, strict=True)):
            if at == 0:
                continue
            if at == question:
                note, asked = now["content"]
                assert NOTED.fullmatch(note["text"]), note
                fresh = f"\n\n{NOTE.format(tools='stock')}" if turn else ""
                assert asked == {"type": "text", "text": f"{was['content']}{fresh}"}
            elif was["role"] == "tool" and at < question and turn:
                marked = EARLIER.format(tool="stock")
                assert now == {**was, "content": f"{marked}\n{was['content']}"}
            else:
                assert now == was, at


@pytest.mark.parametrize("graph", GRAPHS)
async def test_the_checkpoint_keeps_the_conversation_and_one_note(graph: str) -> None:
    """The graph's checkpointer keeps the conversation it keeps alone, and the per-turn note as
    one system message of a fixed id, replaced each turn ([frameworks/langgraph.md]
    (../../docs/frameworks/langgraph.md), "Memory push"): never one a turn."""
    found = await both(graph, commands=False)
    alone, wrapped = found.kept
    notes = [m for m in wrapped if m.id == CONTEXT_MESSAGE_ID]
    assert len(notes) == 1 and isinstance(notes[0], SystemMessage)
    assert TURNS[0] in notes[0].text  # the latest turn's note: it names the turn before
    assert alone and plain([m for m in wrapped if m.id != CONTEXT_MESSAGE_ID]) == plain(alone)


@pytest.mark.xfail(
    strict=True,
    reason="fix: the per-turn note is kept in the graph's checkpoint (one, replaced each turn)",
)
async def test_nothing_of_the_harness_is_stored() -> None:
    found = await both("langchain", commands=False)
    assert plain(found.kept[1]) == plain(found.kept[0])


@pytest.mark.xfail(strict=True, reason="fix: without middleware(), no harness tool at all")
async def test_a_graph_without_middleware_is_offered_the_harness_tools() -> None:
    found = await both("langchain", commands=False)
    wanted = harness_tools("langchain-middleware", commands=False)
    assert all(set(tools_of(call)) >= wanted for call in found.wrapped)


def test_the_allow_list_is_the_docs() -> None:
    """What the test allows is what the doc's LangChain section says."""
    doc = (Path(__file__).parents[2] / "docs" / "frameworks" / "capabilities.md").read_text()
    section = doc[doc.index("**LangChain, Deep Agents") : doc.index("## Recorded for the per-turn")]
    for named in (CONTEXT_MESSAGE_ID, "middleware.KEPT_SAID", "execute", "grep", "list_runs"):
        assert f"`{named}`" in section, named
    assert "`sandbox_exec` where commands may run" in section
