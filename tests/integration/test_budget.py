"""A run's budget whatever the framework (``budget.py``): tool calls counted as they start —
the calls of one step decided together, a sub-agent's toward its parent's, a resumed run's
from what it spent — and a read tool's retries: after an error that may
pass, waiting what its ``Retry-After`` says when there is time left; a write never."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from tests.support.arm import arm
from trellis import Budget, Harness, Runtime, tool
from trellis.contracts import ConfigurationError, RunEventType, RunStatus, ToolError
from trellis.harness import budget
from trellis.harness.tools import base

#: These tests are about what a write does once it runs, not whether it asks.
pytestmark = pytest.mark.usefixtures("writes_unasked")


#: The module's own backoff, which one test reads (the others wait :func:`_no_backoff`'s).
BACKOFF = base.RETRY_BACKOFF_SECONDS


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "RETRY_BACKOFF_SECONDS", 0.001)


class Shop:
    """What the tools did."""

    def __init__(self, fails: int = 0, after: float | None = None) -> None:
        self.reads: list[str] = []
        self.writes: list[str] = []
        self.fails = fails
        self.after = after

    def tools(self) -> list[Any]:
        @tool(side_effects="read")
        async def stock(sku: str) -> int:
            """Units of a SKU in stock."""
            self.reads.append(sku)
            await asyncio.sleep(0)
            if len(self.reads) <= self.fails:
                error = ToolError("the stock service is busy", retryable=True)
                error.retry_after = self.after  # type: ignore[attr-defined]
                raise error
            return 7

        @tool(side_effects="write")
        async def order(sku: str) -> str:
            """Order a SKU."""
            self.writes.append(sku)
            raise ToolError("the shop is busy", retryable=True)

        return [stock, order]


# --------------------------------------------------------------------------- budget
async def test_the_calls_of_one_step_past_the_limit_are_not_started(harness: Harness) -> None:
    shop = Shop()

    async def counter(input: str, agent: Runtime) -> list[Any]:
        calls = [agent.tools.call("stock", sku=s) for s in ("a", "b", "c")]
        return list(await asyncio.gather(*calls))

    agent = arm(harness.wrap(counter, id="count", budget=Budget(max_tool_calls=2)), shop.tools())
    result = await agent.run("count", user="u")
    assert sorted(shop.reads) == ["a", "b"]  # the two under way finished; the third never ran
    assert result.answer[:2] == [7, 7]
    assert str(result.answer[2]).startswith("stock was not run: " + budget.SPENT)
    assert result.status is RunStatus.PARTIAL and result.error is not None
    assert result.error.code == budget.BUDGET_EXCEEDED


async def test_a_runs_own_budget_goes_over_its_agents_and_is_kept_with_its_record(
    harness: Harness,
) -> None:
    """``run``/``start(budget=)``: this run's cap, over the agent's — kept with the queued run,
    so the worker's attempt holds to it."""
    shop = Shop()

    async def counter(input: str, agent: Runtime) -> list[Any]:
        return [await agent.tools.call("stock", sku=s) for s in ("a", "b", "c")]

    agent = arm(harness.wrap(counter, id="count", budget=Budget(max_tool_calls=3)), shop.tools())
    handle = await agent.start("count", user="u", budget=Budget(max_tool_calls=1))
    record = await handle.status()
    assert record.metadata["budget"] == {"max_tool_calls": 1}
    assert Budget.of(record.metadata["budget"]) == Budget(max_tool_calls=1)
    assert await harness.worker([agent]).run_once()
    done = await handle.result(wait=5)
    assert shop.reads == ["a"] and done.status is RunStatus.PARTIAL
    assert Budget.of(None) is None


async def test_a_sub_agents_calls_count_toward_its_parents_budget(harness: Harness) -> None:
    shop = Shop()

    async def counter(input: str, agent: Runtime) -> list[Any]:
        return [await agent.tools.call("stock", sku=s) for s in ("a", "b", "c")]

    child = arm(harness.wrap(counter, id="child"), shop.tools())

    async def lead(input: str, agent: Runtime) -> Any:
        return await agent.tools.call(child.id, message="count")

    parent = arm(harness.wrap(lead, id="lead", budget=Budget(max_tool_calls=2)), [child])
    result = await parent.run("count", user="u")
    # the parent's call to the child is one, the child's first read the second: the limit
    assert shop.reads == ["a"], result
    assert result.status is RunStatus.PARTIAL


async def test_a_sub_agents_tokens_count_toward_its_parents_and_its_own_limit_is_its_own(
    harness: Harness,
) -> None:
    shop = Shop()

    async def thinker(input: str, agent: Runtime) -> Any:
        budget.account(agent, model="m", input_tokens=60, output_tokens=0, cost=0.5)
        return await agent.tools.call("stock", sku="a")

    child = arm(harness.wrap(thinker, id="thinker"), shop.tools())
    capped = arm(harness.wrap(thinker, id="capped", budget=Budget(max_tokens=50)), shop.tools())

    async def lead(input: str, agent: Runtime) -> Any:
        said = await agent.tools.call(input, message="think")
        return said, dict(budget.spent(agent))

    parent = arm(harness.wrap(lead, id="lead", budget=Budget(max_tokens=100)), [child, capped])
    own = await parent.run("thinker", user="u")
    assert own.status is RunStatus.SUCCESS and own.answer[1]["tokens"] == 60  # the child's
    assert own.answer[1]["cost"] == 0.5 and shop.reads == ["a"]
    cut = await parent.run("capped", user="u")
    assert shop.reads == ["a"]  # the child's own limit: its call not run
    assert cut.status is RunStatus.SUCCESS  # the parent's is not reached: its run is whole
    [record] = [r async for r in harness.runs.iterate(agent_id="capped")]
    assert record.status is RunStatus.PARTIAL


def test_a_replys_cache_reads_cache_writes_and_cost_are_read_from_its_usage() -> None:
    """A reply's input tokens read from the prompt cache and written to it are counted apart
    (a cache write is priced above plain input, a read below it), with the gateway's cost."""
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from trellis.harness.journal import Journal, Replay

    runtime: Any = SimpleNamespace(
        called=None,
        replay=Replay(Journal()),
        parent=None,
        budget=None,
        spent_more=lambda: None,
        running_in=None,
    )
    reply = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 10,
            "total_tokens": 110,
            "input_token_details": {"cache_read": 70, "cache_creation": 20},
        },
        response_metadata={"model_name": "m", "token_usage": {"cost": {"total_cost": 0.02}}},
    )
    budget.account_reply(runtime, SimpleNamespace(result=[reply]))
    assert budget.spent(runtime) == {
        "tokens": 110,
        "cached_tokens": 70,
        "cache_written_tokens": 20,
        "cost": 0.02,
        "model_calls": 1,
        "tool_calls": 0,
    }


async def test_a_resumed_run_goes_on_from_what_it_spent(harness: Harness) -> None:
    shop = Shop()

    async def counter(input: str, agent: Runtime) -> list[Any]:
        first = await agent.tools.call("stock", sku="a")
        await agent.ask("Count b too?")
        return [first, await agent.tools.call("stock", sku="b")]

    agent = arm(harness.wrap(counter, id="count", budget=Budget(max_tool_calls=1)), shop.tools())
    paused = await agent.run("count", user="u")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="r")
    assert shop.reads == ["a"]  # a replayed from the journal, b refused: one call was the budget
    assert done.status is RunStatus.PARTIAL
    assert str(done.answer[1]).startswith("stock was not run")


async def test_without_a_budget_nothing_is_refused(harness: Harness) -> None:
    shop = Shop()

    async def counter(input: str, agent: Runtime) -> list[Any]:
        return [await agent.tools.call("stock", sku=s) for s in ("a", "b")]

    agent = arm(harness.wrap(counter, id="count"), shop.tools())
    result = await agent.run("count", user="u")
    assert result.answer == [7, 7] and result.status is RunStatus.SUCCESS


def test_a_budget_is_numbers_from_zero() -> None:
    assert Budget() == Budget(max_tokens=None, max_cost=None, max_tool_calls=None)  # no cap
    assert (
        Budget(max_tokens=0, max_cost=0, max_tool_calls=0).over({})
        == "max_tokens 0 reached (0 spent)"
    )
    with pytest.raises(ConfigurationError, match="max_cost is a number from 0"):
        Budget(max_cost=-1)


async def test_a_budget_in_dollars_counts_what_the_gateway_said(harness: Harness) -> None:
    async def spender(input: str, agent: Runtime) -> Any:
        budget.account(agent, model="m", input_tokens=10, output_tokens=0, cost=0.6)
        assert budget.reached(agent) is None
        budget.account(agent, model="m", input_tokens=10, output_tokens=0, cost=0.6)
        return budget.reached(agent)

    agent = harness.wrap(spender, id="spend", budget=Budget(max_cost=1.0))
    said = (await agent.run("spend", user="u")).answer
    assert said == "max_cost 1 reached (1.2 spent)"


# --------------------------------------------------------------------------- tool retries
async def test_a_read_is_retried_after_an_error_that_may_pass(harness: Harness) -> None:
    shop = Shop(fails=2)

    async def reader(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("stock", sku="a")

    result = await arm(harness.wrap(reader, id="r"), shop.tools()).run("read", user="u")
    assert result.answer == 7 and shop.reads == ["a", "a", "a"]


async def test_a_reads_retries_wait_at_random_under_half_a_second_then_doubled(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the module's own backoff, not this file's: only it (an undo() would undo every patch,
    # conftest's too, and give the agent the default shell)
    monkeypatch.setattr(base, "RETRY_BACKOFF_SECONDS", BACKOFF)
    ranges: list[tuple[float, float]] = []

    def uniform(low: float, high: float) -> float:
        ranges.append((low, high))
        return 0.0

    monkeypatch.setattr(base.random, "uniform", uniform)
    shop = Shop(fails=3)

    async def reader(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("stock", sku="a")

    result = await arm(harness.wrap(reader, id="r"), shop.tools()).run("read", user="u")
    assert shop.reads == ["a", "a", "a"]  # 3 attempts in all
    assert ranges[:2] == [(0, 0.5), (0, 1.0)] and "stock failed" in str(result.answer)


async def test_a_read_waits_what_retry_after_says_when_there_is_time(harness: Harness) -> None:
    shop = Shop(fails=1, after=0.05)

    async def reader(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("stock", sku="a")

    began = asyncio.get_running_loop().time()
    result = await arm(harness.wrap(reader, id="r"), shop.tools()).run("read", user="u")
    assert result.answer == 7 and asyncio.get_running_loop().time() - began >= 0.05


async def test_a_retry_after_past_the_time_left_is_not_waited(harness: Harness) -> None:
    shop = Shop(fails=1, after=30.0)

    async def reader(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("stock", sku="a")

    agent = arm(harness.wrap(reader, id="r", run_timeout=2), shop.tools())
    result = await agent.run("read", user="u")
    assert result.answer == "stock failed: the stock service is busy" and shop.reads == ["a"]


async def test_a_write_is_never_retried(harness: Harness) -> None:
    shop = Shop()

    async def writer(input: str, agent: Runtime) -> Any:
        return await agent.tools.call("order", sku="a")

    result = await arm(harness.wrap(writer, id="w"), shop.tools()).run("order", user="u")
    assert result.answer == "order failed: the shop is busy" and shop.writes == ["a"]


# --------------------------------------------------------------------------- the pieces
def test_when_an_error_says_to_come_back() -> None:
    import httpx

    assert base.retry_after(ValueError("no")) is None
    caused = ToolError("busy", retryable=True)
    caused.__cause__ = httpx.HTTPStatusError(
        "busy",
        request=httpx.Request("GET", "http://x"),
        response=httpx.Response(503, headers={"Retry-After": "3"}),
    )
    assert base.retry_after(caused) == 3.0
    dated = httpx.HTTPStatusError(
        "busy",
        request=httpx.Request("GET", "http://x"),
        response=httpx.Response(503, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
    )
    assert base.retry_after(dated) is None  # a date is not read


def test_a_reply_with_no_model_message_spends_nothing() -> None:
    from types import SimpleNamespace

    runtime: Any = SimpleNamespace()  # never read: there is nothing to account
    budget.account_reply(runtime, SimpleNamespace(result=["not a message"]))


# --------------------------------------------------------------------------- what a run spent
async def test_a_finished_run_says_what_it_spent_on_its_end(harness: Harness) -> None:
    """Its tokens, model calls, dollars and tool calls — counted in its journal while it works
    — are on its ``RUN_FINISHED`` event, whatever its ending (ADV-11)."""
    shop = Shop()

    async def spender(input: str, agent: Runtime) -> Any:
        budget.account(
            agent, model="m", input_tokens=100, output_tokens=20, cached=40, written=30, cost=0.25
        )
        budget.account(agent, model="m", input_tokens=50, output_tokens=5, cost=0.5)
        await agent.tools.call("stock", sku="a")
        if input == "fail":
            raise ValueError("broken")
        return "done"

    agent = arm(harness.wrap(spender, id="spender"), shop.tools())
    spent = {"tokens": 175, "cached_tokens": 40, "cache_written_tokens": 30, "cost": 0.75}
    spent |= {"model_calls": 2, "tool_calls": 1}
    for asked in ("ok", "fail"):
        events = [e async for e in agent.stream(asked, user="u")]
        finished = events[-1]
        assert finished.type is RunEventType.RUN_FINISHED, finished
        assert finished.data["spent"] == spent, (asked, finished.data)


async def test_a_run_that_spent_nothing_says_so(harness: Harness) -> None:
    async def idle(input: str, agent: Runtime) -> str:
        return "ok"

    agent = harness.wrap(idle, id="idle")
    events = [e async for e in agent.stream("x", user="u")]
    assert events[-1].data["spent"] == dict.fromkeys(budget.SPENT_KEYS, 0)


async def test_a_framework_run_call_past_the_budget_is_refused_at_the_decision_point(
    harness: Harness,
) -> None:
    """A call its framework runs itself (``bridge.permitted``) or a graph's state tool
    (``bridge.hooked_only``), made once the run's budget is spent, gets the typed refusal the
    model reads (``BUDGET_EXCEEDED``), as a harness tool's call does."""
    from trellis.contracts import ToolOutcome, ToolStatus
    from trellis.harness.tools import bridge
    from trellis.harness.tools.base import ToolSpec

    seen: list[Any] = []

    async def fn(input: str, agent: Runtime) -> Any:
        budget.account(agent, model="m", input_tokens=60, output_tokens=60)
        spec = ToolSpec(name="Read", side_effects="read")
        seen.append(await bridge.permitted(spec, {"path": "a"}))
        seen.append(await bridge.hooked_only(ToolSpec(name="write_todos"), {"todos": []}))
        return "ok"

    await harness.wrap(fn, id="framework-like", budget=Budget(max_tokens=100)).run("go", user="u")
    assert len(seen) == 2, seen
    for outcome in seen:
        assert isinstance(outcome, ToolOutcome) and outcome.status is ToolStatus.ERROR, outcome
        assert outcome.error_class == budget.BUDGET_EXCEEDED, outcome
        assert outcome.output.startswith(f"{outcome.tool} was not run: {budget.SPENT}"), outcome


LEDGER: str = "\n".join(["sku,units", *(f"S{n},{n}" for n in range(30_000))])


@pytest.mark.parametrize("framework", ["react", "deepagents"])
async def test_readers_and_a_frameworks_state_tools_do_not_count_toward_max_tool_calls(
    harness: Harness, framework: str, tmp_path: Any
) -> None:
    """``Budget(max_tool_calls=)`` counts the calls the harness runs (``bridge.call``): one
    each. Not counted: the readers of a kept result (``read_file``, ``query_result``, answered
    by ``results.decided`` on every adapter), a framework's own state tools (Deep Agents'
    ``write_todos``, ``ls``, …: ``middleware.STATE_TOOLS``), and a call denied before it ran."""
    from tests.support.adapters import BUILDERS
    from trellis import Deny, Hooks
    from trellis.harness.journal import content_key

    @tool(side_effects="read")
    def ledger() -> str:
        """The ledger: every line."""
        return LEDGER

    @tool(side_effects="read")
    def closed() -> str:
        """A tool nobody may call."""
        return "never"

    class DenyClosed(Hooks):
        async def before_tool(self, call: Any) -> Any:
            return Deny("closed") if call.tool == "closed" else None

    ref = "call_1_0" if framework == "deepagents" else content_key("result", LEDGER)
    kept = f"/large_tool_results/{ref}"
    state = [("write_todos", {"todos": []}), ("ls", {"path": "/"})]
    plan = [
        ("ledger", {}),
        ("query_result", {"file_path": kept, "sql": "SELECT count(*) AS n FROM result"}),
        ("query_result", {"file_path": kept, "sql": "SELECT sum(units) AS s FROM result"}),
        ("read_file", {"file_path": kept, "offset": 0, "limit": 3}),
        ("closed", {}),
        *(state if framework == "deepagents" else []),
    ]
    target, tools = await BUILDERS[framework](harness, [ledger, closed], tmp_path, plan)
    agent = arm(harness.wrap(target, id=f"free-{framework}", hooks=[DenyClosed()]), tools)
    events = [e async for e in agent.stream("count the ledger", user="u")]
    called = [e.data.get("tool") for e in events if e.type is RunEventType.TOOL_CALL_START]
    assert called.count("query_result") == 2 and "read_file" in called, called
    assert events[-1].data["spent"]["tool_calls"] == 1, (called, events[-1].data)
