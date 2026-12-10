"""Tools that change at their source — an MCP server the agent reaches (a scripted one,
``tests.support.mcp_changing_server``, its table rewritten by the test) and a local OpenAPI app —
and when, and how safely, the harness sees each change. No model is called; the toolbox's clock
is the test's (``fresh._now``), so no test waits.

What exists today (measured here, the cause by file:line in the report): the tools are listed
by the agent's toolbox, per tenant, and kept ``toolbox.TOOLS_TTL_SECONDS`` (300 s) — a constant,
no setting; while a listing fails the last one stands, asked again after
``TOOLS_RETRY_SECONDS`` (30 s). MCP's ``notifications/tools/list_changed`` is not handled, and a
call to an unknown tool does not list again. An OpenAPI document named by URL is fetched again
at each listing.

The shared layer (``Agent._toolbox``) is measured once; what each arm does with a tool the
source removed is measured per arm."""

from __future__ import annotations

import gc
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import pytest

from tests.integration.test_custom_sandbox_arms import own_cli
from tests.integration.test_every_call_decided import ADAPTERS, target_of
from tests.support.arm import arm
from tests.support.invariants import descendants
from tests.support.planned import Call
from trellis import Harness, mcp, stdio
from trellis.contracts import RunStatus
from trellis.harness import fresh
from trellis.harness.agent import Agent
from trellis.harness.tools import toolbox
from trellis.harness.tools.base import Tool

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
        self.set([LOOKUP])

    def set(self, tools: list[dict[str, Any]], *, down: bool = False) -> None:
        self.tools_file.write_text(json.dumps({"tools": tools, "down": down}))

    def ran(self) -> list[dict[str, Any]]:
        if not self.ran_file.exists():
            return []
        return [json.loads(line) for line in self.ran_file.read_text().splitlines()]

    def source(self) -> Any:
        env = {"TOOLS": str(self.tools_file), "RAN": str(self.ran_file)}
        env |= {k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ}
        server = stdio(sys.executable, "-m", "tests.support.mcp_changing_server", env=env)
        return mcp(server, name="box")


@pytest.fixture
def box(tmp_path: Path) -> Box:
    return Box(tmp_path)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """The toolbox's clock, moved on by the test."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])

    def later(seconds: float) -> None:
        now[0] += seconds

    return later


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
    harness: Harness, box: Box, clock: Callable[[float], None], change: str
) -> None:
    """Measured: not at the next call or the next run within the TTL — at the first run once
    the listing is older than it (300 s), never before."""
    agent = arm(harness.wrap(answer, id="seen"), [box.source()])
    before = await listed(agent)
    assert before[NAMED].spec.side_effects == "read"
    after, holds = CHANGES[change]
    box.set(after)
    clock(TTL - 1)
    stale = await listed(agent)
    assert set(stale) == set(before) and not holds(stale)  # the old listing, as it was
    clock(2)
    assert holds(await listed(agent))


async def down_and_back(agent: Agent, box: Box, clock: Callable[[float], None]) -> None:
    """The server lists, goes down at the next refresh, comes back with ``lookup`` renamed;
    the retry interval passes."""
    await listed(agent)
    box.set([LOOKUP], down=True)
    clock(TTL + 1)
    assert NAMED in await listed(agent)  # down: the last listing stands, its tools offered
    box.set([changed("find")])
    clock(RETRY - 1)
    assert NAMED in await listed(agent)  # not asked again before the retry
    clock(2)


async def test_a_server_back_is_listed_again_once_a_call_reached_it(
    harness: Harness, box: Box, clock: Callable[[float], None]
) -> None:
    """Measured: back after it went down, the server's tools are listed again only once a call
    of one of them reopened the connection (``MCPSource._request``: ``broken()``)."""
    source = box.source()
    agent = arm(harness.wrap(answer, id="down"), [source])
    await down_and_back(agent, box, clock)
    assert "box-find" not in await listed(agent)  # every listing: "Connection closed"
    with pytest.raises(Exception, match="cannot be reached"):
        await source._call("lookup", {"q": "a"})  # a call: the connection marked broken
    clock(RETRY + 1)
    assert "box-find" in await listed(agent)


@pytest.mark.xfail(
    strict=True,
    reason="MCPSource.resolve lists through the connection without marking it broken when the "
    "server went away (tools/mcp.py:196-207; only _request calls _Connection.broken, :311): "
    "every later listing fails 'Connection closed' and the stale listing stands for good "
    "(fresh.py:52-59) until some call of one of its tools reopens it",
)
async def test_a_server_back_after_it_went_down_is_listed_again_after_the_retry(
    harness: Harness, box: Box, clock: Callable[[float], None]
) -> None:
    agent = arm(harness.wrap(answer, id="down"), [box.source()])
    await down_and_back(agent, box, clock)
    assert "box-find" in await listed(agent)


def offered_of(adapter: str, tmp: Path, plan: list[Call]) -> list[dict[str, Any]]:
    """A CLI's script for ``plan``: each call of the harness's tools, then what it read."""
    return [*({"tool": n, "args": a} for n, a in plan), {"text": "Done. {last}"}]


async def built(h: Harness, adapter: str, tmp: Path, plan: list[Call], sources: list[Any]) -> Any:
    if adapter in ("claude", "kimi"):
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


def counted() -> tuple[int, int]:
    """The processes this one started that live, and the objects of the MCP SDK's client."""
    gc.collect()
    clients = sum(1 for o in gc.get_objects() if type(o).__name__ == "ClientSession")
    return len(descendants(os.getpid())), clients


async def test_repeated_refreshes_hold_one_connection_and_grow_nothing(
    harness: Harness, box: Box, clock: Callable[[float], None]
) -> None:
    """Fifty refreshes, the source changing at each: one server process, one client session,
    and no more tasks than after the first."""
    import asyncio

    agent = arm(harness.wrap(answer, id="leak"), [box.source()])
    await listed(agent)
    first, tasks = counted(), len(asyncio.all_tasks())
    for n in range(50):
        box.set([LOOKUP, changed(f"extra{n}")])
        clock(TTL + 1)
        assert f"box-extra{n}" in await listed(agent)
    assert counted() == first and first[0] == 1
    assert len(asyncio.all_tasks()) <= tasks
