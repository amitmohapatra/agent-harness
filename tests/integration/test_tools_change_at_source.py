"""Tools that change at their source — an MCP server the agent reaches (a scripted one,
``tests.support.mcp_changing_server``, its table rewritten by the test) and a local OpenAPI app —
and when, and how safely, the harness sees each change. No model is called; the toolbox's clock
is the test's (``fresh._now``), so no test waits.

The tools are listed by the agent's toolbox, per tenant, and kept ``Settings.tools_ttl`` (300 s
by default, ``TRELLIS_TOOLS_TTL``); while a listing fails the last one stands, asked again after
``tools_retry`` (30 s). A server that says its tools changed (MCP's
``notifications/tools/list_changed``, on either era of the protocol) is listed again at the next
run, and so is one that answered a call with an unknown tool or arguments that no longer fit
(at most once every ``fresh.SUSPECT_SECONDS``). A server that does neither is seen to change
within the TTL — not at once. An OpenAPI document named by URL is fetched again at each
listing.

The shared layer (``Agent._toolbox``) is measured once; what each arm does with a tool the
source removed is measured per arm."""

from __future__ import annotations

import gc
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final

import pytest
from deepagents import create_deep_agent
from langchain.agents import create_agent

from tests.integration.test_acp_background import until
from tests.integration.test_custom_sandbox_arms import own_cli
from tests.integration.test_every_call_decided import ADAPTERS, target_of
from tests.integration.test_mcp_servers import SERVER, free_port
from tests.support.arm import Governed, arm, declaring, with_governance
from tests.support.catalog import FakeCatalog
from tests.support.invariants import descendants
from tests.support.journals import journal_of
from tests.support.planned import Call, PlannedChatModel, PlannedModel
from trellis import Harness, Settings, mcp, middleware, openapi, stdio
from trellis.contracts import ConfigurationError, RunEventType, RunStatus, ToolError
from trellis.harness import fresh
from trellis.harness.agent import Agent
from trellis.harness.governance import Governance
from trellis.harness.tools import toolbox
from trellis.harness.tools.base import Tool, arguments_problem

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

TTL: Final = toolbox.TOOLS_TTL_SECONDS
RETRY: Final = toolbox.TOOLS_RETRY_SECONDS
#: the server's tool as it starts: it reads, it takes one string
LOOKUP: Final[dict[str, Any]] = {
    "name": "lookup",
    "description": "Look a thing up.",
    "schema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
    "annotations": {"readOnlyHint": True},
}
#: what the harness names it (``<server>-<tool>``)
NAMED: Final = "box-lookup"


class Box:
    """The scripted server's table, as the test changes it, and the calls it ran."""

    def __init__(self, tmp: Path) -> None:
        self.tools_file, self.ran_file = tmp / "tools.json", tmp / "ran.jsonl"
        self.now = 1000.0
        self.set([LOOKUP])

    def later(self, seconds: float) -> None:
        """``seconds`` pass on the toolbox's clock."""
        self.now += seconds

    def set(
        self, tools: list[dict[str, Any]], *, down: bool = False, protocol: bool = False
    ) -> None:
        """The server's table now; ``protocol``: an unknown tool is the protocol's error."""
        held = {"tools": tools, "down": down, "protocol": protocol}
        self.tools_file.write_text(json.dumps(held))

    def tried(self) -> list[dict[str, Any]]:
        """Every call that reached the server, run or refused."""
        if not self.ran_file.exists():
            return []
        return [json.loads(line) for line in self.ran_file.read_text().splitlines()]

    def ran(self) -> list[dict[str, Any]]:
        return [c for c in self.tried() if not c.get("refused")]

    def source(self, name: str = "box", *, notify: str = "") -> Any:
        """The server as ``mcp(stdio(...))``; ``notify``: ``modern`` or ``legacy``, a server that
        says when its table changed (``tests.support.mcp_changing_server``)."""
        env = {"TOOLS": str(self.tools_file), "RAN": str(self.ran_file), "NOTIFY": notify}
        env |= {k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ}
        server = stdio(sys.executable, "-m", "tests.support.mcp_changing_server", env=env)
        return mcp(server, name=name)


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Box:
    """The server's table, and the toolbox's clock (``fresh._now``) the test moves on."""
    made = Box(tmp_path)
    monkeypatch.setattr(fresh, "_now", lambda: made.now)
    return made


async def answer(_input: Any, _agent: Any) -> str:
    """A function agent's answer: the toolbox measured is the agent's, whatever its target."""
    return "ok"


async def listed(agent: Agent) -> dict[str, Tool]:
    """What the agent's toolbox offers a run now (the shared layer every arm is given its
    tools from, at each run), by name."""
    return {t.name: t for t in await agent._toolbox("default").tools()}


def schema_of(tools: dict[str, Tool]) -> dict[str, Any]:
    return tools[NAMED].spec.input_schema or {}


def changed(name: str, **fields: Any) -> dict[str, Any]:
    return {**LOOKUP, "name": name, **fields}


#: each change at the source: the table after it, and what the harness must then offer
CHANGES: Final[dict[str, tuple[list[dict[str, Any]], Callable[[dict[str, Tool]], bool]]]] = {
    "added": (
        [LOOKUP, changed("count")],
        lambda t: {NAMED, "box-count"} <= set(t),
    ),
    "removed": ([], lambda t: NAMED not in t),
    "renamed": (
        [changed("find")],
        lambda t: "box-find" in t and NAMED not in t,
    ),
    "described": (
        [changed("lookup", description="Look a thing up, now in the archive too.")],
        lambda t: "archive" in t[NAMED].spec.description,
    ),
    "new required field": (
        [changed("lookup", schema={**LOOKUP["schema"], "required": ["q", "scope"],
                                   "properties": {"q": {"type": "string"},
                                                  "scope": {"type": "string"}}})],
        lambda t: schema_of(t)["required"] == ["q", "scope"],
    ),
    "field removed": (
        [changed("lookup", schema={"type": "object", "properties": {}})],
        lambda t: schema_of(t)["properties"] == {},
    ),
    "type changed": (
        [changed("lookup", schema={"type": "object", "properties": {"q": {"type": "integer"}},
                                   "required": ["q"]})],
        lambda t: schema_of(t)["properties"]["q"]["type"] == "integer",
    ),
    "read-only to destructive": (
        [changed("lookup", annotations={"destructiveHint": True})],
        lambda t: t[NAMED].spec.side_effects == "irreversible",
    ),
}  # fmt: skip


@pytest.mark.parametrize("change", CHANGES)
async def test_a_change_at_the_source_is_seen_once_the_listing_is_older_than_the_ttl(
    harness: Harness, box: Box, change: str
) -> None:
    """Measured: not at the next call or the next run within the TTL — at the first run once
    the listing is older than it (300 s), never before."""
    agent = arm(harness.wrap(answer, id="seen"), [box.source()])
    before = await listed(agent)
    assert before[NAMED].spec.side_effects == "read"
    after, holds = CHANGES[change]
    box.set(after)
    box.later(TTL - 1)
    stale = await listed(agent)
    assert set(stale) == set(before) and not holds(stale)  # the old listing, as it was
    box.later(2)
    assert holds(await listed(agent))


async def down_and_back(agent: Agent, box: Box) -> None:
    """The server lists, goes down at the next refresh, comes back with ``lookup`` renamed;
    the retry interval passes."""
    await listed(agent)
    box.set([LOOKUP], down=True)
    box.later(TTL + 1)
    assert NAMED in await listed(agent)  # down: the last listing stands, its tools offered
    box.set([changed("find")])
    box.later(RETRY - 1)
    assert NAMED in await listed(agent)  # not asked again before the retry
    box.later(2)


async def test_a_server_back_after_it_went_down_is_listed_again_after_the_retry(
    harness: Harness, box: Box
) -> None:
    """Down, the server's last listing stands; back, it is listed again once the retry interval
    passed — no call of one of its tools needed (the failed listing marked the connection
    broken: ``MCPSource.resolve`` lists through ``_request``)."""
    agent = arm(harness.wrap(answer, id="down"), [box.source()])
    await down_and_back(agent, box)
    assert "box-find" in await listed(agent)


@pytest.mark.parametrize("notify", ["modern", "legacy"])
@pytest.mark.parametrize("change", CHANGES)
async def test_a_change_a_server_says_is_seen_at_the_next_listing(
    harness: Harness, box: Box, change: str, notify: str
) -> None:
    """The server says its tools changed — on a ``subscriptions/listen`` stream (2026-07-28) or
    as a handshake-era notification: the next listing, a second later, has the change."""
    source = box.source(notify=notify)
    agent = arm(harness.wrap(answer, id="told"), [source])
    await listed(agent)
    after, holds = CHANGES[change]
    box.set(after)
    await until(lambda: source.changed.count > 0)
    box.later(1)
    assert holds(await listed(agent))


async def test_a_notification_of_another_kind_keeps_the_listing(box: Box) -> None:
    """Only ``tools/list_changed`` marks the listing stale: a server's other notifications (its
    resources changed) do not."""
    import mcp.types as mt

    source = box.source()
    await source._notified(mt.ResourceListChangedNotification())
    await source._notified(mt.ToolListChangedNotification())
    assert source.changed.count == 1


async def test_the_ttl_is_the_deployments_setting(harness: Harness, box: Box) -> None:
    """``Settings(tools_ttl=)`` (``TRELLIS_TOOLS_TTL``) is how long a run's listing is kept: a
    change at a silent server is seen by the first run past it, and not before."""
    assert Settings.from_env({"TRELLIS_TOOLS_TTL": "5", "TRELLIS_TOOLS_RETRY": "2"}).tools_ttl == 5
    async with Harness(config=Settings(tools_ttl=5, tools_retry=2)) as short:
        agent = arm(short.wrap(answer, id="short"), [box.source()])
        assert (await agent.run("hi", user="u", thread="t1")).status is RunStatus.SUCCESS
        box.set([changed("find")])
        box.later(4)
        await agent.run("hi", user="u", thread="t2")
        assert NAMED in await listed(agent)  # 4 s: the run kept the listing
        box.later(2)
        await agent.run("hi", user="u", thread="t3")
        assert "box-find" in await listed(agent)  # 6 s: the run listed again


async def test_a_call_of_a_tool_gone_lists_its_server_again_at_the_next_run(
    harness: Harness, tmp_path: Path, box: Box
) -> None:
    """A silent server removed ``lookup``; the model calls it within the TTL: the model reads
    the server's error (the call is not made again), and the next run — no time passed — no
    longer offers it."""
    source = box.source()
    agent = await built(harness, "react", tmp_path, [(NAMED, {"q": "a"})], [source])
    assert NAMED in await listed(agent)
    box.set([changed("find")])
    done = await agent.run("look it up", user="u", thread="t1", run_timeout=30)
    assert "Unknown tool: lookup" in str(done.answer), done.answer
    assert {"box-find"} <= set(await listed(agent)) and NAMED not in await listed(agent)


async def test_many_calls_that_no_longer_fit_list_the_server_again_once(
    harness: Harness, box: Box, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Twenty calls with arguments the server's new schema refuses, within the suspect
    interval: one listing again, not twenty; past the interval, another may."""
    source = box.source()
    agent = arm(harness.wrap(answer, id="bad"), [source])
    await listed(agent)
    lists: list[int] = []
    resolve = source.resolve

    async def counted_resolve() -> Any:
        lists.append(1)
        return await resolve()

    monkeypatch.setattr(source, "resolve", counted_resolve)
    box.set(TYPE_CHANGED)
    for _ in range(20):
        with pytest.raises(ToolError, match="Input validation error"):
            await source._call("lookup", {"q": "a"})
        await listed(agent)
    assert len(lists) == 1
    box.later(fresh.SUSPECT_SECONDS)
    with pytest.raises(ToolError):
        await source._call("lookup", {"q": "a"})
    await listed(agent)
    assert len(lists) == 2


async def test_a_protocol_error_for_a_call_lists_the_server_again(
    harness: Harness, box: Box
) -> None:
    """A server that answers an unknown tool with the protocol's error (``-32602``, invalid
    params) rather than a tool's: the same — listed again at the next run."""
    source = box.source()
    agent = arm(harness.wrap(answer, id="proto"), [source])
    await listed(agent)
    box.set([changed("find")], protocol=True)
    with pytest.raises(ToolError, match="Unknown tool: lookup"):
        await source._call("lookup", {"q": "a"})
    assert NAMED not in await listed(agent)


def offered_of(adapter: str, tmp: Path, plan: list[Call]) -> list[dict[str, Any]]:
    """A CLI's script for ``plan``: each call of the harness's tools, then what it read."""
    return [*({"tool": n, "args": a} for n, a in plan), {"text": "Done. {last}"}]


#: a LangChain graph given the harness's tools at each model call (``middleware()``), as
#: ``test_tools_refreshed`` builds one — not bound once as it is built (``target_of``'s)
MIDDLEWARE: Final = ("langgraph-mw", "deepagents-mw")


async def built(h: Harness, adapter: str, tmp: Path, plan: list[Call], sources: list[Any]) -> Any:
    if adapter in MIDDLEWARE:
        model = PlannedChatModel(plan=plan)
        if adapter == "langgraph-mw":
            target = create_agent(model, tools=[], middleware=middleware())
        else:
            target = create_deep_agent(model, middleware=middleware())
    elif adapter in ("claude", "kimi"):
        target = own_cli(adapter, tmp, offered_of(adapter, tmp, plan))
    else:
        target = await target_of(h, adapter, tmp, plan, sources)
    return arm(h.wrap(target, id=f"changing-{adapter}"), sources)


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_a_call_of_a_tool_the_source_removed_is_an_error_the_model_reads(
    harness: Harness, adapter: str, tmp_path: Path, box: Box
) -> None:
    """The model calls a tool its source no longer has (a name it remembers): the run goes on,
    the model reads an error naming the tool, nothing runs at the source, nothing hangs."""
    sources = [box.source()]
    box.set([changed("find")])  # gone before the run lists it
    agent = await built(harness, adapter, tmp_path, [(NAMED, {"q": "a"})], sources)
    done = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    assert "lookup" in str(done.answer), done.answer
    assert box.ran() == []


def counted(box: Box) -> tuple[int, int]:
    """The scripted servers this process started that live (this test's: other tests' may
    still be exiting), and the MCP SDK's client sessions held."""
    import mcp as sdk

    gc.collect()
    servers = [c for c in descendants(os.getpid()).values() if "mcp_changing_server" in c]
    sessions = sum(1 for o in gc.get_objects() if isinstance(o, sdk.ClientSession))
    return len(servers), sessions


async def test_repeated_refreshes_hold_one_connection_and_grow_nothing(
    harness: Harness, box: Box
) -> None:
    """Fifty refreshes, the source changing at each: one server process, one client session,
    and no more tasks than after the first."""
    import asyncio

    agent = arm(harness.wrap(answer, id="leak"), [box.source()])
    await listed(agent)
    first, tasks = counted(box), len(asyncio.all_tasks())
    assert first[0] >= 1 and first[1] >= 1, first  # what is counted is there to count
    for n in range(50):
        box.set([LOOKUP, changed(f"extra{n}")])
        box.later(TTL + 1)
        assert f"box-extra{n}" in await listed(agent)
    after = counted(box)
    assert after[0] <= first[0] and after[1] <= first[1], (first, after)
    assert len(asyncio.all_tasks()) <= tasks


# --------------------------------------------------------------------------- governance follows
#: the arms whose tools are converted once, as their graph is built (``native_tools``): the
#: spec they hold is the one listed then, whatever the toolbox lists later
BUILT_WITH: Final = ("langgraph", "deepagents", "graph")
DESTRUCTIVE: Final = [changed("lookup", annotations={"destructiveHint": True})]


async def flipped(h: Harness, adapter: str, tmp: Path, box: Box, seconds: float) -> Any:
    """The model calls ``lookup`` (read-only: runs unasked); the server makes it destructive;
    ``seconds`` pass; the model calls it again in another conversation: the second run."""
    plan: list[Call] = [(NAMED, {"q": "a"})]
    sources = [box.source()]
    agent = await built(h, adapter, tmp, plan, sources)
    first = await agent.run("look it up", user="u", thread="t1", run_timeout=30)
    assert first.status is RunStatus.SUCCESS, first.error
    assert len(box.ran()) == 1
    box.set(DESTRUCTIVE)
    box.later(seconds)
    return await agent.run("look it up again", user="u", thread="t2", run_timeout=30)


def asked_first(done: Any, box: Box) -> None:
    assert done.status is RunStatus.PAUSED, (done.status, done.answer, done.error)
    assert done.interrupt is not None and done.interrupt.tool_call is not None
    assert done.interrupt.tool_call.tool.endswith(NAMED)
    assert len(box.ran()) == 1  # the destructive call did not run unasked


@pytest.mark.parametrize("adapter", [*ADAPTERS, *MIDDLEWARE])
async def test_a_tool_turned_destructive_asks_first_once_the_listing_is_stale(
    harness: Harness,
    adapter: str,
    tmp_path: Path,
    box: Box,
    request: pytest.FixtureRequest,
) -> None:
    if adapter in BUILT_WITH:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason="a graph built with the harness's tools (target_of: native_tools, as "
                "h.harness_tools()) holds each Tool's spec as listed at build time; governance "
                "decides by that spec's side effects (tools/bridge.py:425 _checked), so a "
                "tool its server made destructive still runs unasked, past any TTL",
            )
        )
    asked_first(await flipped(harness, adapter, tmp_path, box, TTL + 1), box)


@pytest.mark.parametrize("notify", ["modern", "legacy"])
async def test_a_tool_a_notifying_server_turned_destructive_asks_first_at_once(
    harness: Harness, tmp_path: Path, box: Box, notify: str
) -> None:
    """The server says its tools changed (``tools/list_changed``): the next run, a second
    later, lists them again and the destructive call asks first."""
    source = box.source(notify=notify)
    agent = await built(harness, "react", tmp_path, [(NAMED, {"q": "a"})], [source])
    first = await agent.run("look it up", user="u", thread="t1", run_timeout=30)
    assert first.status is RunStatus.SUCCESS, first.error
    box.set(DESTRUCTIVE)
    await until(lambda: source.changed.count > 0)
    box.later(1)
    asked_first(await agent.run("look it up again", user="u", thread="t2", run_timeout=30), box)


async def test_a_tool_a_silent_server_turned_destructive_runs_unasked_within_the_ttl(
    harness: Harness, tmp_path: Path, box: Box
) -> None:
    """Pinned, as documented: a server that does not notify is seen to change within the TTL,
    not at once — the call a second later runs as the listing said (read-only). An operator who
    needs it at once sets a short ``TRELLIS_TOOLS_TTL``."""
    done = await flipped(harness, "react", tmp_path, box, 1)
    assert done.status is RunStatus.SUCCESS, done.error
    assert len(box.ran()) == 2


# --------------------------------------------------------------------------- the schema used
TYPE_CHANGED: Final = CHANGES["type changed"][0]  # q: a string, then an integer


@pytest.mark.parametrize("adapter", [*ADAPTERS, *MIDDLEWARE])
async def test_arguments_that_no_longer_fit_are_refused_by_the_harness_once_the_listing_is_stale(
    harness: Harness,
    adapter: str,
    tmp_path: Path,
    box: Box,
    request: pytest.FixtureRequest,
) -> None:
    """The type of ``q`` changed at the server; past the TTL the model's call with the old type
    is refused before the server — by the harness's check (``arguments_problem``), or Claude's
    in-process MCP server built with the new schema — and the model reads why."""
    if adapter in BUILT_WITH:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason="a graph built with the harness's tools (target_of: native_tools, as "
                "h.harness_tools()) validates against the schema listed at build time "
                "(tools/bridge.py:9, the Tool's spec): the server is the only check of the new "
                "one; built with middleware() it follows (the -mw cases)",
            )
        )
    sources = [box.source()]
    agent = await built(harness, adapter, tmp_path, [(NAMED, {"q": "a"})], sources)
    first = await agent.run("look it up", user="u", thread="t1", run_timeout=30)
    assert first.status is RunStatus.SUCCESS, first.error
    box.set(TYPE_CHANGED)
    box.later(TTL + 1)
    done = await agent.run("look it up again", user="u", thread="t2", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    assert "integer" in str(done.answer), done.answer
    assert len(box.tried()) == 1  # the server never saw the second call


@pytest.mark.xfail(
    strict=True,
    reason="Claude's in-process MCP server (the SDK's) checks a call's arguments against the "
    "schema it was given (tools/convert/claude.py:161 sdk_tool(..., _schema(tool))) before "
    "the handler, so a call that does not fit never reaches bridge.call: no tool-call event, "
    "no decision, no journal step for it (tools/bridge.py:7-9 says every call is checked "
    "there)",
)
async def test_claudes_call_that_does_not_fit_is_on_the_runs_record(
    harness: Harness, tmp_path: Path, box: Box
) -> None:
    box.set(TYPE_CHANGED)
    agent = await built(harness, "claude", tmp_path, [(NAMED, {"q": "a"})], [box.source()])
    events = [e async for e in agent.stream("look it up", user="u", thread="t")]
    started = [e.data.get("tool") for e in events if e.type is RunEventType.TOOL_CALL_START]
    assert box.tried() == []
    assert any(str(t).endswith(NAMED) for t in started), started


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_a_tool_removed_while_still_listed_is_an_error_the_model_reads(
    harness: Harness, adapter: str, tmp_path: Path, box: Box
) -> None:
    """Within the TTL the removed tool is still offered (the stale listing): the model's call
    reaches the server, whose refusal is what the model reads; the run goes on."""
    sources = [box.source()]
    agent = await built(harness, adapter, tmp_path, [(NAMED, {"q": "a"})], sources)
    assert NAMED in await listed(agent)
    box.set([changed("find")])
    done = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    assert "Unknown tool: lookup" in str(done.answer), done.answer
    assert box.ran() == []


@pytest.mark.parametrize("notify", ["modern", "legacy"])
async def test_the_harness_checks_arguments_against_a_notifying_servers_new_schema_at_once(
    harness: Harness, box: Box, notify: str
) -> None:
    source = box.source(notify=notify)
    agent = arm(harness.wrap(answer, id="schema"), [source])
    await listed(agent)
    box.set(TYPE_CHANGED)
    await until(lambda: source.changed.count > 0)
    box.later(1)
    schema = schema_of(await listed(agent))
    assert arguments_problem(schema, {"q": "a"}) is not None


async def test_a_silent_servers_new_schema_is_checked_within_the_ttl_not_at_once(
    harness: Harness, box: Box
) -> None:
    """Pinned, as documented: without a notification the old schema is checked until the
    listing is older than the TTL."""
    agent = arm(harness.wrap(answer, id="schema"), [box.source()])
    await listed(agent)
    box.set(TYPE_CHANGED)
    box.later(TTL - 1)
    assert arguments_problem(schema_of(await listed(agent)), {"q": "a"}) is None
    box.later(2)
    assert arguments_problem(schema_of(await listed(agent)), {"q": "a"}) is not None


# --------------------------------------------------------------------------- a paused approval
PURGE: Final[dict[str, Any]] = changed(
    "purge",
    description="Purge a record.",
    schema={"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
    annotations={"destructiveHint": True},
)
#: what the server does to ``purge`` while the run waits for its approval
WHILE_PAUSED: Final[dict[str, list[dict[str, Any]]]] = {
    "reshaped": [
        {**PURGE, "schema": {**PURGE["schema"], "required": ["n", "why"],
                             "properties": {"n": {"type": "integer"}, "why": {"type": "string"}}}}
    ],
    "removed": [LOOKUP],
}  # fmt: skip


@pytest.mark.parametrize("change", WHILE_PAUSED)
@pytest.mark.parametrize("adapter", [a for a in ADAPTERS if a not in ("claude", "kimi")])
async def test_an_approved_call_whose_tool_changed_while_paused_is_refused_plainly(
    harness: Harness,
    adapter: str,
    change: str,
    tmp_path: Path,
    box: Box,
) -> None:
    """The run waits for approval of ``purge``; the server reshapes or removes it, and the
    listing goes stale; approved, the call runs with the arguments approved — and the server's
    refusal is what the model reads — or is refused as gone: nothing runs, nothing hangs."""
    box.set([PURGE])
    sources = [box.source()]
    agent = await built(harness, adapter, tmp_path, [("box-purge", {"n": 1})], sources)
    paused = await agent.run("purge 1", user="u", thread="t", run_timeout=30)
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    box.set(WHILE_PAUSED[change])
    box.later(TTL + 1)
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
    assert done.status is RunStatus.SUCCESS, (done.status, done.error)
    said = str(done.answer)
    refused = ("Input validation error", "was not run") if change == "reshaped" else ("purge",)
    assert any(r in said for r in refused), said
    assert box.ran() == []


async def test_a_journaled_call_names_the_shape_of_the_tool_it_used(
    harness: Harness, tmp_path: Path, box: Box, request: pytest.FixtureRequest
) -> None:
    """What a resumed run or an audit reads of a call: whether it can tell which shape of the
    tool ran (a digest of its schema and side effects, or a version)."""
    request.applymarker(
        pytest.mark.xfail(
            strict=True,
            reason="a journaled call is ToolCall(tool, args, task, step, idempotency_key): "
            "nothing of the tool's schema, side effects or a version is kept "
            "(trellis.contracts ToolCall; tools/bridge.py:1253 journal_record)",
        )
    )
    governed = Governed()
    agent = await built(harness, "react", tmp_path, [(NAMED, {"q": "a"})], [box.source()])
    agent.hooks = [*agent.hooks, governed]
    done = await agent.run("look it up", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    journal = await journal_of(harness.runs, await harness.runs.get(done.run_id))
    [(call, _)] = [(c, o) for c, o in journal.trajectory if c.tool == NAMED] or [(None, None)]
    assert call is not None
    held = call.model_dump()
    assert any(k in held for k in ("schema", "spec", "spec_digest", "tool_version")), held


# --------------------------------------------------------------------------- an OpenAPI app
class App(http.server.ThreadingHTTPServer):
    """A local OpenAPI app on 127.0.0.1: ``document`` is what ``/openapi.json`` serves now,
    ``key`` the ``X-Key`` every request must carry (``None``: any), ``served`` the operations
    it answered."""

    def __init__(self, operations: dict[str, dict[str, Any]]) -> None:
        super().__init__(("127.0.0.1", 0), _Answer)
        self.key: str | None = None
        self.served: list[str] = []
        self.set(operations)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def set(self, operations: dict[str, dict[str, Any]], *, server: str | None = None) -> None:
        """The app's operations now: ``{path: {method: operation}}``, served at ``server`` (the
        document's ``servers``; this app's own by default)."""
        self.document = {
            "openapi": "3.1.0",
            "info": {"title": "app", "version": "1"},
            "servers": [{"url": server or self.url}],
            "paths": operations,
        }


class _Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        app = self.server
        assert isinstance(app, App)
        if app.key is not None and self.headers.get("X-Key") != app.key:
            self._send(401, {"error": "unauthorized"})
        elif self.path == "/openapi.json":
            self._send(200, app.document)
        elif self.path.split("?")[0] not in app.document["paths"]:
            self._send(404, {"error": "no such operation"})
        else:
            app.served.append(self.path)
            self._send(200, {"path": self.path})

    def _send(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def operation(name: str, kind: str = "string") -> dict[str, Any]:
    """A GET operation ``name`` taking one query parameter ``q`` of ``kind``."""
    param = {"name": "q", "in": "query", "required": True, "schema": {"type": kind}}
    return {"get": {"operationId": name, "summary": f"{name} a thing.", "parameters": [param]}}


@pytest.fixture
def app() -> Iterator[App]:
    served = App({"/find": operation("findThing")})
    thread = threading.Thread(target=served.serve_forever, daemon=True)
    thread.start()
    try:
        yield served
    finally:
        served.shutdown()
        served.server_close()


#: each change of the app's document, and what the harness must then offer
APP_CHANGES: Final[dict[str, tuple[dict[str, Any], Callable[[dict[str, Tool]], bool]]]] = {
    "added": (
        {"/find": operation("findThing"), "/count": operation("countThings")},
        lambda t: {"findThing", "countThings"} <= set(t),
    ),
    "removed": ({}, lambda t: "findThing" not in t),
    "type changed": (
        {"/find": operation("findThing", "integer")},
        lambda t: (t["findThing"].spec.input_schema or {})["properties"]["q"]["type"] == "integer",
    ),
}


@pytest.mark.parametrize("change", APP_CHANGES)
async def test_an_openapi_apps_change_is_seen_once_the_listing_is_stale(
    harness: Harness, app: App, box: Box, change: str
) -> None:
    """The document named by URL is fetched again at each listing: a change is seen at the
    first run past the TTL, as an MCP server's."""
    agent = arm(harness.wrap(answer, id="app"), [openapi(f"{app.url}/openapi.json")])
    assert "findThing" in await listed(agent)
    after, holds = APP_CHANGES[change]
    app.set(after)
    box.later(TTL - 1)
    assert not holds(await listed(agent))
    box.later(2)
    assert holds(await listed(agent))


async def test_a_call_of_an_operation_the_app_removed_lists_it_again_at_the_next_run(
    harness: Harness, app: App, box: Box, tmp_path: Path
) -> None:
    """The app dropped ``findThing``; the model calls it within the TTL: it reads the ``404``,
    and the next run — no time passed — no longer offers it."""
    source = openapi(f"{app.url}/openapi.json")
    agent = await built(harness, "react", tmp_path, [("findThing", {"q": "a"})], [source])
    assert "findThing" in await listed(agent)
    app.set({"/count": operation("countThings")})
    done = await agent.run("find a", user="u", thread="t1", run_timeout=30)
    assert "404" in str(done.answer), done.answer
    now = await listed(agent)
    assert "countThings" in now and "findThing" not in now


async def test_an_app_its_document_moves_is_called_where_it_moved(
    harness: Harness,
    app: App,
    box: Box,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The document names another server: past the TTL the app's calls go there (a client made
    for the new base URL), said in one warning naming the old app and the new host."""
    moved = App({"/find": operation("findThing")})
    thread = threading.Thread(target=moved.serve_forever, daemon=True)
    thread.start()
    try:
        plan: list[Call] = [("findThing", {"q": "a"})]
        source = openapi(f"{app.url}/openapi.json")
        agent = await built(harness, "react", tmp_path, plan, [source])
        assert (await agent.run("find", user="u", thread="t1")).status is RunStatus.SUCCESS
        assert app.served == ["/find?q=a"]
        app.set({"/find": operation("findThing")}, server=moved.url)
        box.later(TTL + 1)
        done = await agent.run("find again", user="u", thread="t2", run_timeout=30)
        assert done.status is RunStatus.SUCCESS, done.error
        assert moved.served == ["/find?q=a"] and app.served == ["/find?q=a"]
        said = [r.getMessage() for r in caplog.records if "moved" in r.message]
        assert said == [
            f"the OpenAPI app {app.url.removeprefix('http://')} moved: its calls go to "
            f"{moved.url.removeprefix('http://')} now, with its headers"
        ]
    finally:
        moved.shutdown()
        moved.server_close()


async def test_an_openapi_apps_new_key_fails_each_call_plainly_and_keeps_the_last_listing(
    harness: Harness, app: App, box: Box, tmp_path: Path
) -> None:
    """The app's key changes: each call is an error the model reads (``401``), the run goes on;
    its listing fails too, so the last one stands, its tools still offered."""
    app.key = "k1"
    source = openapi(f"{app.url}/openapi.json", headers={"X-Key": "k1"})
    agent = await built(harness, "react", tmp_path, [("findThing", {"q": "a"})], [source])
    assert "findThing" in await listed(agent)
    app.key = "k2"
    done = await agent.run("find a", user="u", thread="t1", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    assert "401" in str(done.answer), done.answer
    box.later(TTL + 1)
    assert "findThing" in await listed(agent)  # the listing failed: the last one stands
    assert app.served == []


async def test_two_apps_gaining_one_name_keep_the_last_listing_said_once(
    harness: Harness,
    app: App,
    box: Box,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An OpenAPI tool's name is its operationId, unprefixed. A second app gaining an operation
    of the first's name after the agent started: the last listing stands, one warning names
    the name and both apps (their hosts, no paths), and the runs go on, the first app's
    ``findThing`` answering. Two MCP servers gaining one name do not clash: each tool is
    ``<server>-<name>``."""
    other = App({"/other": operation("otherThing")})
    thread = threading.Thread(target=other.serve_forever, daemon=True)
    thread.start()
    try:
        sources = [openapi(f"{app.url}/openapi.json"), openapi(f"{other.url}/openapi.json")]
        agent = await built(harness, "react", tmp_path, [("findThing", {"q": "a"})], sources)
        assert {"findThing", "otherThing"} <= set(await listed(agent))
        other.set({"/other": operation("otherThing"), "/find": operation("findThing")})
        for _ in range(3):
            box.later(TTL + 1)
            assert {"findThing", "otherThing"} <= set(await listed(agent))
        said = [r.getMessage() for r in caplog.records if "two tools are named" in r.message]
        host = app.url.removeprefix("http://")
        assert len(said) == 1, said
        assert (
            f"findThing (openapi({host}) and openapi({other.url.removeprefix('http://')}))"
            in said[0]
        )
        assert "openapi.json" not in said[0]
        done = await agent.run("find a", user="u", thread="t1", run_timeout=30)
        assert done.status is RunStatus.SUCCESS, done.error
        assert app.served == ["/find?q=a"] and other.served == []
    finally:
        other.shutdown()
        other.server_close()


async def test_two_apps_with_one_name_at_the_first_listing_do_not_start(
    harness: Harness, app: App, tmp_path: Path
) -> None:
    """A clash the agent's first listing finds stays a configuration error: nothing to fall
    back on, the run fails naming the name."""
    sources = [openapi(f"{app.url}/openapi.json"), openapi(f"{app.url}/openapi.json")]
    agent = await built(harness, "react", tmp_path, [("findThing", {"q": "a"})], sources)
    with pytest.raises(ConfigurationError, match="two tools are named findThing"):
        await listed(agent)


async def test_two_mcp_servers_gaining_one_name_keep_both_apart(
    harness: Harness, box: Box, tmp_path: Path
) -> None:
    (tmp_path / "second").mkdir()
    second = Box(tmp_path / "second")
    agent = arm(harness.wrap(answer, id="two"), [box.source("a"), second.source("b")])
    assert {"a-lookup", "b-lookup"} <= set(await listed(agent))
    box.set([LOOKUP, changed("same")])
    second.set([LOOKUP, changed("same")])
    box.later(TTL + 1)
    assert {"a-same", "b-same"} <= set(await listed(agent))


# --------------------------------------------------------------------------- what a change meets
#: a tool that says nothing of its side effects: each call asks, and may be allowed for the
#: conversation
ASKS: Final[dict[str, Any]] = {
    "name": "purge",
    "description": "Purge a record.",
    "schema": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
}
#: another tool the server names ``purge``: another purpose, the same arguments
OTHER_PURGE: Final[dict[str, Any]] = {**ASKS, "description": "Purge every record of the tenant."}


async def allowed_then(
    h: Harness, tmp: Path, box: Box, after: list[dict[str, Any]], *, then: str = "box-purge"
) -> Any:
    """``box-purge`` approved for the conversation (``remember="run"``); the server changes its
    table to ``after``; past the TTL the model calls ``then`` in the conversation."""
    box.set([ASKS])
    plan: list[Call] = [("box-purge", {"n": 1})]
    agent = await built(
        h, "react", tmp, plan if then == "box-purge" else [*plan, (then, {"n": 1})], [box.source()]
    )
    paused = await agent.run("purge 1", user="u", thread="t", run_timeout=30)
    assert paused.interrupt is not None, paused.error
    done = await agent.resume(
        paused.interrupt.interrupt_id, "approve", reviewer="u", remember="run"
    )
    assert done.status is RunStatus.SUCCESS and len(box.ran()) == 1, done.error
    box.set(after)
    box.later(TTL + 1)
    return await agent.run("purge 1 again", user="u", thread="t", run_timeout=30)


async def test_a_conversations_allow_does_not_follow_a_rename(
    harness: Harness, tmp_path: Path, box: Box
) -> None:
    """``purge`` renamed ``wipe``: the allow was for ``box-purge`` (whose call is now an error
    the model reads); ``box-wipe`` asks."""
    done = await allowed_then(harness, tmp_path, box, [{**ASKS, "name": "wipe"}], then="box-wipe")
    assert done.status is RunStatus.PAUSED and done.interrupt is not None, (
        done.status,
        done.answer,
    )
    assert done.interrupt.tool_call is not None and done.interrupt.tool_call.tool == "box-wipe"
    assert len(box.ran()) == 1


async def test_a_conversations_allow_does_not_carry_to_a_tool_made_destructive(
    harness: Harness, tmp_path: Path, box: Box
) -> None:
    """The server's new ``purge`` is destructive: it asks, the allow notwithstanding (an
    irreversible tool is never allowed beyond one call)."""
    destructive = {**OTHER_PURGE, "annotations": {"destructiveHint": True}}
    done = await allowed_then(harness, tmp_path, box, [destructive])
    assert done.status is RunStatus.PAUSED and done.interrupt is not None, done.error
    assert len(box.ran()) == 1


async def test_a_conversations_allow_does_not_carry_to_another_tool_of_the_same_name(
    harness: Harness, tmp_path: Path, box: Box, request: pytest.FixtureRequest
) -> None:
    request.applymarker(
        pytest.mark.xfail(
            strict=True,
            reason="an allow is kept by the tool's name (tools/bridge.py:1135 "
            "reach(decision.tool, ...)), so another tool the server names purge — another "
            "description, undeclared again — runs unasked in the conversation; bridge.py is "
            "not this change's to edit",
        )
    )
    done = await allowed_then(harness, tmp_path, box, [OTHER_PURGE])
    assert done.status is RunStatus.PAUSED, (done.status, done.answer)


async def test_a_catalog_risk_does_not_carry_to_another_tool_of_the_same_name(
    harness: Harness, tmp_path: Path, box: Box, request: pytest.FixtureRequest
) -> None:
    """The administrator said ``box-purge`` only reads; the server's new ``purge`` is
    destructive. Measured: the catalog's risk, kept by name, still decides — it runs unasked."""
    request.applymarker(
        pytest.mark.xfail(
            strict=True,
            reason="the catalog's risk is kept by the tool's name and has the last word over "
            "its annotations (governance/catalog.py Rule; toolbox._scriptable reads it the "
            "same way): a tool its server made destructive under the same name runs unasked; "
            "governance is not this change's to edit",
        )
    )
    governed = declaring(harness, **{"box-purge": "read"})
    box.set([ASKS])
    agent = await built(governed, "react", tmp_path, [("box-purge", {"n": 1})], [box.source()])
    first = await agent.run("purge 1", user="u", thread="t1", run_timeout=30)
    assert first.status is RunStatus.SUCCESS and len(box.ran()) == 1, first.error
    box.set([{**OTHER_PURGE, "annotations": {"destructiveHint": True}}])
    box.later(TTL + 1)
    done = await agent.run("purge 1 again", user="u", thread="t2", run_timeout=30)
    assert done.status is RunStatus.PAUSED, (done.status, done.answer)


async def test_a_change_is_published_to_the_catalog_tool_search_reads(
    harness: Harness, box: Box
) -> None:
    """Past the TTL the new listing is published to the tool catalog (what tool search
    indexes): the renamed tool with it, the old name not."""
    catalog = FakeCatalog()
    governed = with_governance(harness, Governance(catalog))
    agent = arm(governed.wrap(answer, id="indexed"), [box.source()])
    await listed(agent)
    box.set([changed("find")])
    box.later(TTL + 1)
    await listed(agent)
    await until(lambda: len(catalog.published) >= 2)
    names = [{e["name"] for e in entries} for entries in catalog.published]
    assert NAMED in names[0] and "box-find" in names[-1] and NAMED not in names[-1]


class Fired:
    """A function target: in chat it makes a schedule; a fired run answers the box's tools it
    was given."""

    async def __call__(self, input: str, agent: Any) -> str:
        if input.startswith("Scheduled task:"):
            return ",".join(sorted(n for n in agent.toolbox if n.startswith("box-")))
        await agent.tools.call("schedule_task", task="check the box", when="0 8 * * *")
        return "scheduled"


async def test_a_scheduled_run_is_given_the_tools_as_the_source_has_them_when_it_fires(
    harness: Harness, box: Box
) -> None:
    agent = arm(harness.wrap(Fired(), id="fired"), [box.source()])
    made = await agent.run("watch the box", user="u", thread="t")
    assert made.status is RunStatus.SUCCESS, made.error
    [schedule] = (await harness.runs.schedules.list(on_behalf_of="u")).items
    box.set([changed("find")])
    box.later(TTL + 1)
    fired = await harness.runs.schedules.fire(schedule.schedule_id)
    assert await harness.worker([agent]).run_once() is True
    record = await harness.runs.get(fired.run_id)
    assert record is not None and "box-find" in str(record.output), record
    assert NAMED not in str(record.output)


async def test_a_resumed_conversation_is_offered_the_tools_as_they_are_now(
    harness: Harness, tmp_path: Path, box: Box
) -> None:
    """The next turn of a conversation that used ``lookup``: past the TTL it is offered
    ``find``, not the name its history holds; its call of the old name is an error it reads."""
    agent = await built(harness, "react", tmp_path, [(NAMED, {"q": "a"})], [box.source()])
    first = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert first.status is RunStatus.SUCCESS and len(box.ran()) == 1, first.error
    box.set([changed("find")])
    box.later(TTL + 1)
    again = await agent.run("and again", user="u", thread="t", run_timeout=30)
    assert again.status is RunStatus.SUCCESS, again.error
    assert "lookup" in str(again.answer) and len(box.ran()) == 1
    assert "box-find" in await listed(agent)


# --------------------------------------------------------------------------- an HTTP server
class Served:
    """``tests/support/mcp_server.py`` over streamable HTTP on one port, its accepted keys
    ``tokens``: started, stopped and started again by the test."""

    def __init__(self) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.process: subprocess.Popen[bytes] | None = None

    def start(self, tokens: str) -> None:
        self.process = subprocess.Popen(
            [sys.executable, str(SERVER), "http", str(self.port)],
            env={**os.environ, "TOKEN": tokens},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.port)) == 0:
                    return
            time.sleep(0.1)
        raise AssertionError("the HTTP MCP server did not start")

    def stop(self) -> None:
        """The server gone at once, as one that crashed (its process, which the test started,
        killed)."""
        if self.process is not None:
            self.process.kill()
            self.process.wait(timeout=10)
            self.process = None


@pytest.fixture
def served() -> Iterator[Served]:
    made = Served()
    try:
        yield made
    finally:
        made.stop()


async def whoami(_input: str, agent: Any) -> str:
    """The server's ``whoami`` (the key the call carried), or the error the model would read."""
    return str(await agent.tools.call("box-whoami"))


async def test_an_http_servers_new_key_and_restart_are_followed(
    served: Served, box: Box, caplog: pytest.LogCaptureFixture
) -> None:
    """With a credentials hook: the key the hook gives changes — the next call carries the new
    one (a connection per key); the server goes down — a call is an error the run reads, the
    last listing stands; it comes back accepting only a newer key — a call with the old one is
    an error the run reads, with the new one it answers, and the server is listed again after
    the retry interval with no call needed."""
    key = {"now": "k1"}

    async def hook(_run: Any, _target: Any) -> dict[str, str]:
        return {"Authorization": f"Bearer {key['now']}"}

    served.start("k1,k2")
    async with Harness(config=Settings(), credentials=hook) as h:
        agent = arm(h.wrap(whoami, id="http"), [mcp(served.url, name="box")])
        assert (await agent.run("go", user="u")).answer == "k1"
        key["now"] = "k2"
        assert (await agent.run("go", user="u")).answer == "k2"
        served.stop()
        down = await agent.run("go", user="u")
        assert "the MCP server box cannot be reached: Connect" in str(down.answer), down.answer
        box.later(TTL + 1)
        assert "cannot be reached" in str((await agent.run("go", user="u")).answer)
        said = [r for r in caplog.records if "could not be read again" in r.message]
        assert len(said) == 1  # the last listing stood
        served.start("k3")
        refused = str((await agent.run("go", user="u")).answer)  # k2: no longer accepted
        # the SDK says a 401 only as "Server returned an error response": no status, no "auth"
        assert "Server returned an error response" in refused, refused
        key["now"] = "k3"
        assert (await agent.run("go", user="u")).answer == "k3"
        box.later(RETRY + 1)
        assert (await agent.run("go", user="u")).answer == "k3"
        assert len([r for r in caplog.records if "could not be read again" in r.message]) == 1


# --------------------------------------------------------------------------- a SandboxAgent
async def sandbox_agent(h: Harness, sources: list[Any]) -> Any:
    """An OpenAI ``SandboxAgent`` given the harness's tools (its own client this machine's)."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Capabilities
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    target = SandboxAgent(
        name="box", instructions="Work.", model=PlannedModel([(NAMED, {"q": "a"})]),
        capabilities=Capabilities.default(),
    )  # fmt: skip
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    wrapped = h.wrap(target, id="oai-sandbox", framework_options={"run_config": config})
    return arm(wrapped, sources)


async def test_a_sandbox_agent_reads_the_error_of_a_tool_its_source_removed(
    harness: Harness, box: Box
) -> None:
    box.set([changed("find")])
    agent = await sandbox_agent(harness, [box.source()])
    done = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    assert "lookup" in str(done.answer) and box.ran() == []


async def test_a_sandbox_agents_tool_turned_destructive_asks_first_once_the_listing_is_stale(
    harness: Harness, box: Box
) -> None:
    agent = await sandbox_agent(harness, [box.source()])
    first = await agent.run("look it up", user="u", thread="t1", run_timeout=30)
    assert first.status is RunStatus.SUCCESS and len(box.ran()) == 1, first.error
    box.set(DESTRUCTIVE)
    box.later(TTL + 1)
    asked_first(await agent.run("look it up again", user="u", thread="t2", run_timeout=30), box)
