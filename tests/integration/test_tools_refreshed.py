"""A tool its source gains (an MCP server the agent reaches, an OpenAPI document named by URL;
the gateway's MCP tools are listed by the same toolbox) is offered at the agent's next run once
the listing is older than ``toolbox.TOOLS_TTL_SECONDS``, with no restart, on every adapter the
harness gives its tools to at each run: ``ReAct``, a ``create_agent`` or Deep Agents graph with
``middleware()``, an OpenAI Agents SDK agent, Claude Code and Kimi Code (a new process, resuming
the session, when a kept one lists other tools). A target built with its tools has the tools it
was built with. No model is called: each is scripted."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agents import Agent as OpenAIAgent
from deepagents import create_deep_agent
from langchain.agents import create_agent

from tests.integration.test_acp import fake, recorded
from tests.integration.test_acp_background import END, LOOK, kept, until
from tests.integration.test_claude_background_session import (
    BACKGROUND,
    child_of,
    live_of,
    served,
    when,
)
from tests.integration.test_claude_background_session import options as claude_options
from tests.support.arm import arm, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.openai_model import ScriptedModel
from trellis import Harness, ReAct, middleware, tool
from trellis.contracts import RunStatus
from trellis.harness import fresh
from trellis.harness.agent import Agent
from trellis.harness.tools import toolbox
from trellis.harness.tools.sources import as_source

pytestmark = pytest.mark.host_execution

USER, THREAD = "u1", "chat"


@tool(side_effects="read")
def get_stock(sku: str) -> int:
    """Units of a SKU in stock."""
    return 1


@tool(side_effects="read")
def get_price(sku: str) -> int:
    """A SKU's price in pence."""
    return 1


class Server:
    """A tool source whose tools grow: each listing is what it has now."""

    def __init__(self) -> None:
        self.has = [get_stock]

    async def resolve(self) -> list[Any]:
        return [t for f in self.has for t in await as_source(f).resolve()]


@pytest.fixture
def server() -> Server:
    return Server()


@pytest.fixture
def grown(server: Server, monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """The server gains ``get_price``, and ``seconds`` pass on the toolbox's clock."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])

    def grow(seconds: float) -> None:
        if get_price not in server.has:
            server.has.append(get_price)
        now[0] += seconds

    return grow


async def twice(
    agent: Agent, grown: Callable[[float], None], offered: Callable[[], list[str]]
) -> list[list[str]]:
    """What the model was offered in a run, in a run after the server gained a tool but before
    the TTL, and in one after it."""
    seen = []
    for seconds in (None, toolbox.TOOLS_TTL_SECONDS - 1, 2):
        if seconds is not None:
            grown(seconds)
        result = await agent.run("price of A?", user=USER)
        assert result.status is RunStatus.SUCCESS, result.error
        seen.append(sorted(n for n in offered() if n.startswith("get_")))
    return seen


BEFORE_AND_AFTER = [["get_stock"], ["get_stock"], ["get_price", "get_stock"]]


# --------------------------------------------------------------------------- given at each run
async def test_react_is_offered_a_tool_its_source_gained_once_the_listing_is_stale(
    harness: Harness, server: Server, grown: Callable[[float], None]
) -> None:
    model = ScriptedChatModel(turns=["one", "two", "three"])
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id="react"), [server])
    assert await twice(agent, grown, lambda: list(model.described[-1])) == BEFORE_AND_AFTER


async def test_a_middleware_graph_is_offered_a_tool_its_source_gained(
    harness: Harness, server: Server, grown: Callable[[float], None]
) -> None:
    model = ScriptedChatModel(turns=["one", "two", "three"])
    graph = create_agent(model, tools=[], middleware=middleware())
    agent = arm(harness.wrap(graph, id="graph"), [server])
    assert await twice(agent, grown, lambda: list(model.described[-1])) == BEFORE_AND_AFTER


async def test_a_deep_agents_graph_is_offered_a_tool_its_source_gained(
    harness: Harness, server: Server, grown: Callable[[float], None]
) -> None:
    model = ScriptedChatModel(turns=["one", "two", "three"])
    graph = create_deep_agent(model, middleware=middleware())
    agent = arm(harness.wrap(graph, id="deep"), [server])
    assert await twice(agent, grown, lambda: list(model.described[-1])) == BEFORE_AND_AFTER


async def test_an_openai_agent_is_offered_a_tool_its_source_gained(
    harness: Harness, server: Server, grown: Callable[[float], None]
) -> None:
    model = ScriptedModel(["one", "two", "three"])
    agent = arm(harness.wrap(OpenAIAgent(name="o", model=model), id="openai"), [server])
    assert await twice(agent, grown, lambda: model.tools[-1]) == BEFORE_AND_AFTER


async def test_a_graph_built_with_its_tools_has_the_tools_it_was_built_with(
    harness: Harness, server: Server, grown: Callable[[float], None]
) -> None:
    """Its tools bound as it was built (``h.harness_tools()``, a source's tools converted): the
    harness cannot add one to it. ``middleware()`` gives a graph the harness's tools at each
    model call instead."""
    model = ScriptedChatModel(turns=["one", "two", "three"])
    built = await native_tools(harness, server, framework="langgraph", without={"schedules"})
    agent = harness.wrap(create_agent(model, tools=built), id="built")
    seen = await twice(agent, grown, lambda: list(model.described[-1]))
    assert seen == [["get_stock"], ["get_stock"], ["get_stock"]]


# --------------------------------------------------------------------------- Claude Code
async def test_claude_lists_a_tool_its_source_gained_in_a_new_process_resuming_the_session(
    harness: Harness, tmp_path: Path, server: Server, grown: Callable[[float], None]
) -> None:
    """A kept process lists what it listed as it started: a turn that lists more is served by
    a new one, resuming the session."""
    turns: list[list[dict[str, Any]]] = [[{"text": "one"}], [{"text": "two"}]]
    agent = arm(harness.wrap(claude_options(tmp_path, turns), id="claude"), [server])
    assert (await agent.run("hi", user=USER, thread=THREAD)).status is RunStatus.SUCCESS
    grown(toolbox.TOOLS_TTL_SECONDS + 1)
    second = await agent.run("price of A?", user=USER, thread=THREAD)
    assert second.status is RunStatus.SUCCESS, second.error
    first_turn, second_turn = served(tmp_path)
    assert "get_price" not in first_turn["tools"] and "get_price" in second_turn["tools"]
    assert second_turn["session"] == first_turn["session"]  # the same session, resumed


async def test_claudes_background_subagent_works_on_when_its_source_gains_a_tool(
    harness: Harness, tmp_path: Path, server: Server, grown: Callable[[float], None]
) -> None:
    """A tool the source gained while a background sub-agent works in the kept process is not
    a reason to end that work: the turn is served by the process, which lists what it listed as
    it started; the first turn once its background is done lists the new tool."""
    scripts = [[BACKGROUND, {"text": "started it"}], [{"text": "ok"}], [{"text": "and now"}]]
    agent = arm(harness.wrap(claude_options(tmp_path, scripts), id="claude-bg"), [server])
    first = await agent.run("research the market", user=USER, thread=THREAD)
    child = await child_of(harness, first.run_id)
    grown(toolbox.TOOLS_TTL_SECONDS + 1)
    second = await agent.run("price of A?", user=USER, thread=THREAD)
    assert second.status is RunStatus.SUCCESS, second.error
    record = await harness.runs.get(child.run_id, tenant="default")
    assert record is not None and record.status is RunStatus.RUNNING, record and record.error
    assert len({turn["pid"] for turn in served(tmp_path)}) == 1  # the process kept
    (tmp_path / "tasks" / "t1.done").write_text("the market is growing")
    await when(harness, child.run_id, RunStatus.SUCCESS)
    process = live_of(agent, USER, THREAD)
    assert process is not None
    await until(lambda: not process.at_work())  # its own turn for the task's end done too
    third = await agent.run("and now?", user=USER, thread=THREAD)
    assert third.status is RunStatus.SUCCESS, third.error
    assert "get_price" in served(tmp_path)[-1]["tools"]


# --------------------------------------------------------------------------- Kimi Code
async def test_kimi_lists_a_tool_its_source_gained_once_the_listing_is_stale(
    harness: Harness, tmp_path: Path, server: Server, grown: Callable[[float], None]
) -> None:
    """A turn that leaves nothing at work ends its process: the next turn's lists the tools
    the run has, a tool the source gained among them once the listing is stale."""

    def turn(name: str, text: str) -> list[dict[str, Any]]:
        return [{"tool": name, "args": {"sku": "A"}}, {"text": text}, END]

    script = [*turn("get_stock", "one"), *turn("get_stock", "two"), *turn("get_price", "{last}")]
    agent = arm(harness.wrap(fake(tmp_path, script), id="kimi"), [server])
    for seconds in (None, toolbox.TOOLS_TTL_SECONDS - 1, 2):
        if seconds is not None:
            grown(seconds)
        done = await agent.run("price of A?", user=USER, thread=THREAD)
        assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer == "1"  # get_price ran
    first, before, after = (
        sorted(n for n in names if n.startswith("get_")) for names in recorded(tmp_path)["listed"]
    )
    assert [first, before, after] == BEFORE_AND_AFTER


async def test_kimis_background_subagent_works_on_when_its_source_gains_a_tool(
    harness: Harness, tmp_path: Path, server: Server, grown: Callable[[float], None]
) -> None:
    """As Claude's: the kept process serves the turn while its background works."""
    script = [
        {"agent": LOOK, "background": {"after": 30.0, "result": "never"}},
        {"text": "started it"},
        END,
        {"text": "ok"},
    ]
    agent = arm(harness.wrap(fake(tmp_path, script), id="kimi-bg"), [server])
    first = await agent.run("look for tea in the background", user=USER, thread=THREAD)
    assert first.status is RunStatus.SUCCESS, first.error
    process = kept(agent)
    assert process is not None
    [child] = [s async for s in harness.runs.iterate(parent_run_id=first.run_id)]
    grown(toolbox.TOOLS_TTL_SECONDS + 1)
    second = await agent.run("and now?", user=USER, thread=THREAD)
    assert second.status is RunStatus.SUCCESS, second.error
    record = await harness.runs.get(child.run_id)
    assert record is not None and not record.status.final, record and record.error
    assert kept(agent) is process


async def test_a_tool_its_source_lost_while_claudes_background_works_answers_it_is_gone(
    harness: Harness, tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kept process still lists a tool the turn has no more: a call of it runs nothing and
    says so."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])
    call = {"tool": "get_stock", "args": {"sku": "A"}}
    scripts = [[BACKGROUND, {"text": "started it"}], [call, {"text": "read: {last}"}]]
    agent = arm(harness.wrap(claude_options(tmp_path, scripts), id="claude-lost"), [server])
    first = await agent.run("research the market", user=USER, thread=THREAD)
    child = await child_of(harness, first.run_id)
    server.has = []  # the source lost its tool
    now[0] += toolbox.TOOLS_TTL_SECONDS + 1
    second = await agent.run("stock of A?", user=USER, thread=THREAD)
    assert second.answer == "read: no tool named 'get_stock'"
    record = await harness.runs.get(child.run_id, tenant="default")
    assert record is not None and record.status is RunStatus.RUNNING
