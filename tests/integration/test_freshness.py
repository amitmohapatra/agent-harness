"""Values that change (the SKU scenario's stock): a tool says how long what it returns stays
current, as data beside its other metadata (``tool(freshness="live")``, ``max_age=``, a
LangChain tool's ``metadata``, an MCP tool's annotations); every tool result the conversation
replays carries when it was fetched; and a live tool's earlier result past its max age is
marked out of date in the replay and in the context — the tool stays offered, and the model
fetches the value again instead of answering from the old one."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import tool as lc_tool

from tests.integration.test_memory_pipeline import many
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from tests.support.models import ScriptedChat
from trellis import Harness, ReAct, Settings, tool
from trellis.contracts import ConfigurationError, RunStatus, ToolSpec
from trellis.harness import snapshots
from trellis.harness.identity import conversation_key
from trellis.harness.middleware import spec_of
from trellis.harness.tools.base import MAX_AGE, _duration, data_of, max_age
from trellis.harness.tools.mcp import MCPSource

THREAD = "skus"
#: where the memory service keeps the conversation: the tenant's, the user's and the thread's
KEPT = conversation_key("acme", "u1", THREAD)
#: when the first turn fetched the stock
FETCHED = datetime(2026, 10, 30, 9, 0, 0, tzinfo=UTC)
STOCK = {"SKU-00123": [40, 7]}  # what each fetch of the SKU's stock answers, in turn


def stock_tool(**declared: Any) -> Any:
    answers = list(STOCK["SKU-00123"])

    @tool(side_effects="read", **declared)
    def get_stock(sku: str) -> int:
        """Units of a SKU in stock now."""
        calls.append(sku)
        return answers.pop(0)

    calls: list[str] = []
    get_stock.calls = calls  # type: ignore[attr-defined]
    return get_stock


def at(when: datetime) -> Any:
    return lambda: when


def replayed(request: dict[str, Any]) -> list[str]:
    """The tool results a request replays from earlier turns."""
    return [m["content"] for m in request["messages"] if m["role"] == "tool"]


def context(request: dict[str, Any]) -> str:
    """The memory context as sent: the first part of the latest question (audit K1)."""
    asked = [m for m in request["messages"] if m["role"] == "user"][-1]["content"]
    return asked[0]["text"] if isinstance(asked, list) else ""


def question(request: dict[str, Any]) -> str:
    """The latest question as sent: its last part, after the memory context — where the
    freshness note is said (``snapshots.parted``)."""
    asked = [m for m in request["messages"] if m["role"] == "user"][-1]["content"]
    return asked[-1]["text"] if isinstance(asked, list) else str(asked)


# --------------------------------------------------------------------------- declared
def test_a_tool_declares_how_long_its_values_stay_current() -> None:
    live = tool(lambda sku: 1, name="live_stock", freshness="live", side_effects="read")
    aged = tool(lambda sku: 1, name="price", max_age=300, side_effects="read")
    plain = tool(lambda sku: 1, name="catalog", side_effects="read")
    static = tool(lambda sku: 1, name="country", freshness="static", side_effects="read")
    assert max_age(live.spec) == 0 and max_age(aged.spec) == 300 and max_age(static.spec) is None
    assert max_age(plain.spec) == 0  # live by default: a tool's data changes
    # the model reads it in the tool's description; a tool that says nothing is as it was
    assert "call it again for the current value" in live.tool.spec.description
    assert "5 minutes" in aged.tool.spec.description
    assert plain.tool.spec.description == plain.spec.description
    with pytest.raises(ConfigurationError):
        tool(lambda: 1, name="bad", side_effects="read", freshness="sometimes")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        tool(lambda: 1, name="bad", side_effects="read", max_age=-1)


def test_a_framework_tool_and_an_mcp_tool_declare_it_beside_their_side_effects() -> None:
    @lc_tool
    def quote(symbol: str) -> float:
        """A stock quote."""
        return 1.0

    quote.metadata = {"side_effects": "read", "freshness": "live"}
    assert max_age(spec_of(quote)) == 0
    source = MCPSource("https://example.test/mcp", name="inv")
    from mcp.types import Tool as Listed
    from mcp.types import ToolAnnotations

    listed = Listed.model_validate(
        {"name": "stock", "description": "Stock.", "inputSchema": {"type": "object"}}
    )
    assert max_age(source._tool("inv", listed).spec) == 0  # said nothing: live
    listed = listed.model_copy(
        update={
            "annotations": ToolAnnotations.model_validate({"readOnlyHint": True}),
            "meta": {"maxAge": 60},  # MCP's _meta: what the protocol does not name
        }
    )
    made = source._tool("inv", listed).spec
    assert max_age(made) == 60 and made.side_effects == "read"


# --------------------------------------------------------------------------- replayed
async def test_a_replayed_result_says_which_tool_fetched_it_and_when(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_stock = stock_tool()
    model = ScriptedChat(
        [("get_stock", {"sku": "SKU-00123"}), "40 units.", "From get_stock, at 09:00 UTC."]
    )
    agent = arm(memory_harness.wrap(ReAct(system_prompt="s", model=model), id="inv"), [get_stock])
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("Stock of SKU-00123?", user="u1", thread=THREAD)
    monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(minutes=5)))
    result = await agent.run("Where did that number come from?", user="u1", thread=THREAD)
    assert result.status is RunStatus.SUCCESS, result.error
    [told] = replayed(model.requests[-1])
    stored = [m for m in memory_service.threads[KEPT] if m["role"] == "TOOL"]
    # which tool fetched it and when: its run record, the one place it is kept
    assert stored[0]["content"] == "40"
    facts = stored[0]["custom_metadata"]["run_record"]
    assert facts["fetched"] == "2026-10-30T09:00:00Z" and facts["max_age"] == 0.0
    assert told == snapshots.STALE.format(tool="get_stock") + "\n40"
    # live by default: the question says when to call it again
    assert str(snapshots.note(["get_stock"])) in question(model.requests[-1])


#: (what the tool declares, how much later the second turn is, whether the first value is stale)
CASES = {
    "live": ({"freshness": "live"}, timedelta(seconds=30), True),
    "past-max-age": ({"max_age": 600}, timedelta(hours=2), True),
    "within-max-age": ({"max_age": 600}, timedelta(minutes=5), False),
    "live-by-default": ({}, timedelta(seconds=1), True),
    "static": ({"freshness": "static"}, timedelta(days=30), False),
}


@pytest.mark.parametrize("case", list(CASES))
async def test_a_live_value_past_its_max_age_is_fetched_again(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    declared, later, stale = CASES[case]
    get_stock = stock_tool(**declared)
    model = ScriptedChat(
        [
            ("get_stock", {"sku": "SKU-00123"}),
            "40 units.",
            ("get_stock", {"sku": "SKU-00123"}),
            "7 units.",
        ]
    )
    agent = arm(memory_harness.wrap(ReAct(system_prompt="s", model=model), id="inv"), [get_stock])
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("Stock of SKU-00123?", user="u1", thread=THREAD)
    monkeypatch.setattr(snapshots, "now", at(FETCHED + later))
    result = await agent.run("And the current stock of SKU-00123?", user="u1", thread=THREAD)
    assert result.status is RunStatus.SUCCESS and result.answer == "7 units.", result.error
    asked = model.requests[2]  # the second turn's first request
    [told] = replayed(asked)
    assert told.endswith("40") and "2026-10-30" not in told  # the fetch time: the run record's
    assert told.startswith(snapshots.STALE.format(tool="get_stock")) is stale
    # said after the question, not in the context before it (``snapshots.parted``)
    assert (str(snapshots.note(["get_stock"])) in question(asked)) is stale
    assert snapshots.NOTE.split("{", 1)[0] not in context(asked)
    assert "get_stock" in [t["function"]["name"] for t in asked["tools"]]  # still offered
    assert get_stock.calls == ["SKU-00123", "SKU-00123"]
    # the run record says how long the value stays current; a static tool's never goes stale
    first = next(m for m in memory_service.threads[KEPT] if m["role"] == "TOOL")
    assert ("max_age" in first["custom_metadata"]["run_record"]) is (case != "static")


class Annotated:
    """An SDK object keeping keys it does not know as pydantic extras."""

    def __init__(self, **extra: Any) -> None:
        self.model_extra = extra


class Slotted:
    __slots__ = ("x",)


@pytest.mark.parametrize(
    ("declared", "found"),
    [
        (None, {}),
        ({}, {}),
        ({"freshness": "live"}, {MAX_AGE: 0.0}),
        ({"max_age": 5}, {MAX_AGE: 5.0}),
        ({"maxAge": 7.5, "readOnlyHint": True}, {MAX_AGE: 7.5}),
        ({"freshness": None, "max_age": None}, {}),
        ({"freshness": "static", "paged": True}, {"freshness": "static", "paged": True}),
        (Annotated(maxAge=60), {MAX_AGE: 60.0}),
        (
            type("Attrs", (), {"__init__": lambda self: setattr(self, "freshness", "live")})(),
            {MAX_AGE: 0.0},
        ),
        (Slotted(), {}),
    ],
)
def test_freshness_is_read_from_a_mapping_attributes_or_extras(declared: Any, found: Any) -> None:
    assert data_of(declared) == found


@pytest.mark.parametrize("declared", [{"freshness": "hourly"}, {"max_age": -1}, {"max_age": True}])
def test_a_freshness_of_another_kind_is_refused_or_from_a_server_not_read(declared: Any) -> None:
    with pytest.raises(ConfigurationError, match="quote"):
        data_of(declared, name="quote")
    assert data_of(declared, strict=False) == {}


def test_a_spec_that_says_nothing_is_live_and_a_static_one_never_ages() -> None:
    assert max_age(ToolSpec(name="t")) == 0  # live by default
    assert max_age(ToolSpec(name="t", max_age=True)) == 0  # type: ignore[call-arg]
    assert max_age(ToolSpec(name="t", freshness="static")) is None  # type: ignore[call-arg]
    assert max_age(ToolSpec(name="t", max_age=3)) == 3  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (1, "1 second"),
        (45, "45 seconds"),
        (60, "1 minute"),
        (90, "90 seconds"),
        (300, "5 minutes"),
        (3_600, "1 hour"),
        (7_200, "2 hours"),
        (172_800, "2 days"),
    ],
)
def test_an_age_is_said_as_a_person_says_it(seconds: float, said: str) -> None:
    assert _duration(seconds) == said


async def test_a_live_tool_whose_value_is_out_of_date_stays_offered_when_hints_narrow(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    monkeypatch: pytest.MonkeyPatch,
    narrowing: None,
) -> None:
    """The tool hints narrow the second turn to another tool: the live tool whose earlier value
    is out of date is offered all the same — the model can fetch it again."""
    get_stock = stock_tool(freshness="live")

    @tool(side_effects="read")
    def catalog(sku: str) -> str:
        """A SKU's catalogue entry."""
        return "a blue mug"

    model = ScriptedChat([("get_stock", {"sku": "SKU-00123"}), "40 units.", "fetching"])
    target = ReAct(system_prompt="s", model=model)
    # five tools and more: the memory service hints which fit (``HINTS_MIN_TOOLS``)
    agent = arm(memory_harness.wrap(target, id="inv-hinted"), [get_stock, catalog, *many(3)])
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("Stock of SKU-00123?", user="u1", thread=THREAD)
    memory_service.candidates = ["catalog"]  # the hints now point elsewhere
    monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(hours=1)))
    await agent.run("What is SKU-00123, and its stock now?", user="u1", thread=THREAD)
    offered = [t["function"]["name"] for t in model.requests[-1]["tools"]]
    assert "catalog" in offered and "get_stock" in offered
    assert "t0" not in offered  # narrowed: the hinted tool, and the live one out of date


async def test_a_framework_kept_thread_marks_an_earlier_live_result_out_of_date(
    harness: Harness,
) -> None:
    """A ``create_agent`` graph keeps its own thread (its checkpointer), so no memory window
    stamps the earlier turn's result: the model was sent the old stock as it was, and answered
    from it. The earlier turn's result of a live tool is marked out of date in the request (the
    graph's state is unchanged), so the model fetches it again."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.chat_model import ScriptedChatModel
    from trellis import middleware
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    get_stock = stock_tool()

    @tool(side_effects="read", freshness="static")
    def catalogue(sku: str) -> int:
        """A SKU's catalogue pack size (reference data)."""
        return 40

    model = ScriptedChatModel(
        turns=[
            [("get_stock", {"sku": "SKU-00123"}), ("catalogue", {"sku": "SKU-00123"})],
            "40",
            ("get_stock", {"sku": "SKU-00123"}),
            "7",
        ]
    )
    graph = create_agent(model, tools=[], middleware=middleware(), checkpointer=InMemorySaver())
    setattr(graph, TOOLS_ATTRIBUTE, [get_stock, catalogue])
    agent = harness.wrap(graph, id="kept-thread")
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    result = await agent.run("and now?", user="u1", thread=THREAD)
    assert result.status is RunStatus.SUCCESS, result.error
    sent = [str(m.content) for m in model.seen[2] if m.type == "tool"]
    assert sent[0].startswith(snapshots.EARLIER.format(tool="get_stock")) and sent[0].endswith("40")
    assert sent[1] == "40"  # a static tool's earlier value stays as it was
    assert get_stock.calls == ["SKU-00123", "SKU-00123"]


async def test_a_framework_kept_thread_says_in_the_question_which_tools_are_out_of_date(
    harness: Harness,
) -> None:
    """With only the earlier result marked, models on a thread their framework keeps answered
    the next question from the earlier stock (``freshness-03``: 0 of 7 runs of LangGraph, Deep
    Agents and the CLIs fetched it again), where ``ReAct``'s replay, which also names the tools
    in its context (``snapshots.note``), fetched it in 6 of 6. The same line goes with the
    latest question of the request (its copy: the graph's state is unchanged, and the earlier
    messages stay one cached prefix); a turn with nothing out of date gets none."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.chat_model import ScriptedChatModel
    from trellis import middleware
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    get_stock = stock_tool()
    model = ScriptedChatModel(turns=[("get_stock", {"sku": "SKU-00123"}), "40", "7"])
    graph = create_agent(model, tools=[], middleware=middleware(), checkpointer=InMemorySaver())
    setattr(graph, TOOLS_ATTRIBUTE, [get_stock])
    agent = harness.wrap(graph, id="kept-noted")
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    await agent.run("reorder qty for it?", user="u1", thread=THREAD)
    note = snapshots.note(["get_stock"])
    assert note is not None
    first = [str(m.content) for m in model.seen[0] if m.type == "human"]
    assert not any(note in said for said in first)  # nothing earlier: no line
    asked = [m for m in model.seen[2] if m.type == "human"]
    assert note in str(asked[-1].content) and "reorder qty for it?" in str(asked[-1].content)
    assert note not in str(asked[0].content)


@pytest.mark.parametrize("framework", ["openai_agents", "graph"])
async def test_a_run_whose_model_calls_the_harness_cannot_see_is_told_too(
    harness: Harness, framework: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenAI Agents and a graph built by hand (and the CLIs, whose sessions keep their own
    turns) send their model a request the harness never sees, so no earlier result is marked
    in it: the run's context names the tools whose results the conversation's earlier turns
    hold, past their age (``freshness-03``: OpenAI, the graph, Claude and Kimi answered from
    the earlier stock). A turn after none of them is told nothing."""
    from tests.support.adapters import BUILDERS

    get_stock = stock_tool()
    seen: list[Any] = []
    plan = [("get_stock", {"sku": "SKU-00123"})]
    target, own = await BUILDERS[framework](harness, [get_stock], tmp_path, plan, seen=seen)
    agent = arm(harness.wrap(target, id=f"told-{framework}"), own)
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    note = snapshots.note(["get_stock"])
    assert note is not None
    [model] = seen
    assert note not in _sent(model)
    monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(hours=1)))
    await agent.run("reorder qty for it?", user="u1", thread=THREAD)
    assert note in _sent(model)


def _sent(model: Any) -> str:
    """What a scripted model was sent, its latest call last: OpenAI's inputs, Kimi's requests,
    LangChain's; what the fake Claude CLI was started with in its latest turn (its record)."""
    if isinstance(model, Path):
        return model.read_text()
    said = getattr(model, "said", None)
    return str(said()) if callable(said) else str(model.requests[-1])


async def test_a_framework_kept_threads_failed_call_is_not_marked_out_of_date(
    harness: Harness,
) -> None:
    """A call that failed in an earlier turn of a thread the framework keeps returned no value:
    the next turn's request said "[get_price's result from an earlier turn: out of date ...
    call get_price again for the current value]" before its error all the same. Only a call
    that returned a value is marked; the failed one is sent as it was."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.chat_model import ScriptedChatModel
    from trellis import middleware
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    get_stock = stock_tool()

    @tool(side_effects="read")
    def get_price(sku: str) -> float:
        """The price of a SKU now."""
        raise RuntimeError("the price list is down")

    model = ScriptedChatModel(
        turns=[
            [("get_stock", {"sku": "SKU-00123"}), ("get_price", {"sku": "SKU-00123"})],
            "40 in stock; no price",
            "still no price",
        ]
    )
    graph = create_agent(model, tools=[], middleware=middleware(), checkpointer=InMemorySaver())
    setattr(graph, TOOLS_ATTRIBUTE, [get_stock, get_price])
    agent = harness.wrap(graph, id="kept-failed")
    await agent.run("stock and price of SKU-00123?", user="u1", thread=THREAD)
    result = await agent.run("and now?", user="u1", thread=THREAD)
    assert result.status is RunStatus.SUCCESS, result.error
    first = {m.name: str(m.content) for m in model.seen[1] if m.type == "tool"}
    later = {m.name: str(m.content) for m in model.seen[2] if m.type == "tool"}
    assert "the price list is down" in first["get_price"]
    assert later["get_price"] == first["get_price"]  # no value: nothing to be out of date
    assert later["get_stock"] == snapshots.EARLIER.format(tool="get_stock") + "\n40"


async def test_a_framework_kept_threads_live_tool_stays_offered_when_hints_narrow(
    memory_harness: Harness, memory_service: FakeMemoryService, narrowing: None
) -> None:
    """The hints name another tool: the live tool whose earlier value the thread replays is
    offered again on the next turn, so the model can fetch it."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.chat_model import ScriptedChatModel
    from trellis import middleware
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    get_stock = stock_tool()
    memory_service.candidates = ["t1"]
    model = ScriptedChatModel(turns=[("get_stock", {"sku": "SKU-00123"}), "40", "7"])
    graph = create_agent(model, tools=[], middleware=middleware(), checkpointer=InMemorySaver())
    setattr(graph, TOOLS_ATTRIBUTE, [get_stock, *many(6)])
    agent = memory_harness.wrap(graph, id="kept-narrowed")
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    assert "get_stock" not in model.requests[0]["tools"]  # narrowed to the hinted tool
    await agent.run("and now?", user="u1", thread=THREAD)
    assert "get_stock" in model.requests[2]["tools"]


@pytest.mark.parametrize("memory", [False, True])
async def test_a_graph_that_binds_the_harnesss_tools_itself_is_told_they_are_out_of_date(
    harness: Harness, memory_harness: Harness, memory: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A graph built by hand that binds the harness's tools itself (converted, as
    docs/frameworks/langgraph.md shows: the run's toolbox does not have them) is marked as one
    whose tools the harness was given: the earlier turn's live result out of date, and the
    question saying so (``freshness-01`` on the ``graph`` adapter: it answered from the stock
    of an earlier turn, told nothing). Memory on or off."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from trellis.harness.adapters import convert

    get_stock = stock_tool()
    bound = convert("langchain", [get_stock.tool])
    model = ScriptedChat(
        [("get_stock", {"sku": "SKU-00123"}), "40.", ("get_stock", {"sku": "SKU-00123"}), "7."]
    )
    graph = create_agent(model, tools=bound, checkpointer=InMemorySaver(), name="bound")
    agent = (memory_harness if memory else harness).wrap(graph, id=f"bound-{memory}")
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(hours=1)))
    await agent.run("And now?", user="u1", thread=THREAD)
    [later] = [r for r in model.script.requests if "And now?" in str(r["messages"][-1])][:1]
    sent = str(later["messages"])
    assert snapshots.EARLIER.format(tool="get_stock") in sent, sent
    assert sent.count(str(snapshots.note(["get_stock"]))) == 1, sent


async def test_a_graph_that_binds_the_harnesss_tools_keeps_what_each_declares(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A harness tool a graph built by hand binds itself (converted) keeps what it declares —
    its risk, how long its values stay current — so the earlier result of a write, or of
    reference data, is never marked "call it again": doing a write again is not reading its
    value (``advfile-02`` on the ``graph`` adapter: told to call its export again, the model
    did, and the run paused for an approval nobody asked for)."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from trellis.harness.adapters import convert

    @tool(side_effects="write")
    def export_report(sku: str) -> str:
        """Export a report of a SKU as a file. Returns the file's name."""
        return "report-1.csv"

    @tool(side_effects="read", freshness="static")
    def sizes(sku: str) -> str:
        """The sizes a SKU is made in."""
        return "S, M, L"

    bound = convert("langchain", [export_report.tool, sizes.tool, stock_tool().tool])
    assert [spec_of(t).side_effects for t in bound] == ["write", "read", "read"]
    assert [max_age(spec_of(t)) for t in bound] == [None, None, 0.0]
    script = [
        ("export_report", {"sku": "SKU-00123"}),
        ("sizes", {"sku": "SKU-00123"}),
        ("get_stock", {"sku": "SKU-00123"}),
        "Exported.",
        "It holds one row.",
    ]
    model = ScriptedChat(script)
    graph = create_agent(model, tools=bound, checkpointer=InMemorySaver(), name="bound")
    agent = harness.wrap(graph, id="bound-declared")
    first = await agent.run("export SKU-00123", user="u1", thread=THREAD)
    assert first.interrupt is not None  # the write asks
    done = await agent.resume(first.interrupt.interrupt_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS
    await agent.run("What is in that file?", user="u1", thread=THREAD)
    [later] = [r for r in model.script.requests if "that file" in str(r["messages"][-1])][:1]
    sent = str(later["messages"])
    assert snapshots.EARLIER.format(tool="get_stock") in sent, sent
    for name in ("export_report", "sizes"):
        assert snapshots.EARLIER.format(tool=name) not in sent, sent


@pytest.mark.parametrize("framework", ["openai_agents", "graph", "claude_agent_sdk", "kimi"])
async def test_a_run_with_memory_on_whose_model_calls_the_harness_cannot_see_is_told_too(
    memory_harness: Harness, framework: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Memory on, a run's transcript is kept in memory's thread only, not the run store: OpenAI
    Agents (its session replays the thread, a live result past its age marked
    ``snapshots.STALE``) and a graph built by hand were told nothing of which tools' earlier
    results are out of date (``freshness-03``: OpenAI reused the old stock). The question
    says it (``snapshots.note``), once; a turn after none of them is told nothing."""
    from tests.support.adapters import BUILDERS

    get_stock = stock_tool()
    seen: list[Any] = []
    plan = [("get_stock", {"sku": "SKU-00123"})]
    target, own = await BUILDERS[framework](memory_harness, [get_stock], tmp_path, plan, seen=seen)
    agent = arm(memory_harness.wrap(target, id=f"told-{framework}-memory"), own)
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    note = str(snapshots.note(["get_stock"]))
    [model] = seen
    assert note not in _sent(model)
    monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(hours=1)))
    await agent.run("reorder qty for it?", user="u1", thread=THREAD)
    sent = _sent(model)
    if framework == "openai_agents":
        assert snapshots.STALE.format(tool="get_stock") in sent, sent
    assert sent.count(note) == 1, sent


#: the memory service's reads of a conversation's thread one turn makes, by adapter, as
#: before the out-of-date note was read from memory's thread: OpenAI's session, none else
THREAD_READS: dict[str, int] = {"openai_agents": 1, "graph": 0, "claude_agent_sdk": 0, "kimi": 0}


@pytest.mark.parametrize("framework", list(THREAD_READS))
async def test_telling_a_run_its_results_are_out_of_date_reads_memorys_thread_no_more(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    framework: str,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The note (``snapshots.note``) costs no read of memory's thread of its own: OpenAI's
    session and the note share the one read of the run, and the other adapters read the
    turns this process kept, as before."""
    from tests.support.adapters import BUILDERS

    get_stock = stock_tool()
    plan = [("get_stock", {"sku": "SKU-00123"})]
    target, own = await BUILDERS[framework](memory_harness, [get_stock], tmp_path, plan)
    agent = arm(memory_harness.wrap(target, id=f"reads-{framework}"), own)
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    before = len(memory_service.named("thread_messages"))
    monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(hours=1)))
    await agent.run("reorder qty for it?", user="u1", thread=THREAD)
    assert len(memory_service.named("thread_messages")) - before == THREAD_READS[framework]


async def test_a_tool_the_graph_binds_itself_has_its_age_recorded_and_read_back(
    memory_harness: Harness, memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool a graph built by hand binds itself (in neither the run's toolbox nor the graph's
    own list) is looked up where its requests bind it (``snapshots.declared_max_age``, one
    lookup for the request's mark and the run record): its call's record says how long its
    value stays current, and a replay of it (``snapshots.out_of_date``, which reads that record
    when the run cannot say) is marked out of date."""
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from trellis.harness.adapters import convert
    from trellis.harness.history import said_of

    get_stock = stock_tool()
    bound = convert("langchain", [get_stock.tool])
    model = ScriptedChat([("get_stock", {"sku": "SKU-00123"}), "40."])
    graph = create_agent(model, tools=bound, checkpointer=InMemorySaver(), name="bound")
    agent = memory_harness.wrap(graph, id="bound-recorded")
    monkeypatch.setattr(snapshots, "now", at(FETCHED))
    await agent.run("stock of SKU-00123?", user="u1", thread=THREAD)
    stored = [m for m in memory_service.threads[KEPT] if m["role"] in {"ASSISTANT", "TOOL"}]
    assert stored[-2]["custom_metadata"]["run_record"]["max_age"] == 0.0
    monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(hours=1)))
    said = [said_of({**m, **m.get("custom_metadata", {})}) for m in stored]
    marked, stale = snapshots.out_of_date(said, lambda name: None)  # the run cannot say
    assert stale == ["get_stock"]
    assert str(marked[-2].content).startswith(snapshots.STALE.format(tool="get_stock"))


# --------------------------------------------------------------------------- what is said
#: The targets whose next turn's request the harness marks, and how: ``ReAct`` (alone, or on
#: Deep Agents) is replayed its earlier turns by the harness (memory's window, else the run
#: store's), stamped where they are read (``snapshots.STALE``); a ``create_agent`` graph keeps
#: its own thread (a checkpointer), marked in the request (``snapshots.EARLIER``).
MARKS = {"react": snapshots.STALE, "react-deep": snapshots.STALE, "graph": snapshots.EARLIER}
#: How the line naming the tools whose earlier values may have changed starts.
NOTED = snapshots.NOTE.split("{", 1)[0]
#: What the counting turn reads: a skill (reference data), then a bin's count (live).
COUNTED = [("load_skill", {"name": "count"}), ("bin_count", {"bin": "A"})]


def counting(h: Harness, target: str, model: Any, tools: list[Any], *, memory: bool) -> Any:
    """``target`` wrapped with ``tools`` and the skill ``count`` (its tenant's)."""
    from deepagents.backends import StateBackend
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.skills import SkillStore
    from trellis import middleware
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE
    from trellis.harness.skills import combine

    store = SkillStore()
    store.put("count", "Count every bin.", description="Counting.", owner=TENANT[memory])
    skills = combine(store)
    if target == "graph":
        graph = create_agent(model, tools=[], middleware=middleware(), checkpointer=InMemorySaver())
        setattr(graph, TOOLS_ATTRIBUTE, tools)
        return h.wrap(graph, id=f"count-{target}", skills=skills)
    deep: dict[str, Any] = {"backend": StateBackend()} if target == "react-deep" else {}
    react = ReAct("s", model, tools=tools, context_window=128_000, **deep)
    return h.wrap(react, id=f"count-{target}", skills=skills)


#: The tenant a skill is kept under: the memory service's key names ``acme``.
TENANT = {False: "default", True: "acme"}


def bin_tool() -> Any:
    @tool(side_effects="read")
    def bin_count(bin: str) -> int:
        """Units counted in a bin now."""
        return 40

    return bin_count


def tool_results(messages: list[Any]) -> list[str]:
    return [str(m.content) for m in messages if m.type == "tool"]


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("target", list(MARKS))
async def test_an_earlier_live_result_is_marked_once_noted_and_a_skill_never(
    target: str, memory: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A count read a skill and a bin's count; the next turn asked only which tools it had
    called. The bin's earlier count is marked as a live tool's value of an earlier turn, the
    question names its tool once, and the skill — reference data, not a value that changes —
    is sent as it was: ``load_skill`` declared nothing, so it was live, marked and named, and a
    model told it said its own right answer of the turn before was out of date (Haiku, 4 of
    4). Neither the mark nor the note says a value is out of date, which the harness does not
    know; the note alone says how a current value is got, the mark asks for no call."""
    from tests.support.chat_model import ScriptedChatModel

    service = FakeMemoryService()
    given: dict[str, Any] = {"memory": service.client()} if memory else {}
    async with Harness(config=Settings(), **given) as h:
        model = ScriptedChatModel(turns=[COUNTED, "40", "load_skill and bin_count, two steps"])
        agent = counting(h, target, model, [bin_tool()], memory=memory)
        monkeypatch.setattr(snapshots, "now", at(FETCHED))
        first = await agent.run("count bin A", user="u1", thread=THREAD)
        monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(minutes=1)))
        later = await agent.run("Which tools did you call for that?", user="u1", thread=THREAD)
    assert first.status is later.status is RunStatus.SUCCESS, (first.error, later.error)
    skill, count = tool_results(model.seen[1])  # as the counting turn was sent them
    assert "Count every bin." in skill and count == "40"
    sent = model.seen[2]  # the next turn's first request
    assert tool_results(sent) == [skill, f"{MARKS[target].format(tool='bin_count')}\n{count}"]
    said = "\n".join(str(m.content) for m in sent)
    # one line, naming the live tool alone
    assert said.count(NOTED) == 1 and str(snapshots.note(["bin_count"])) in said
    for said in (snapshots.EARLIER, snapshots.NOTE):  # what is known: no claim
        assert "out of date" not in said and "never answer" not in said
    assert "again" not in snapshots.EARLIER  # a result's mark asks for no call


@pytest.mark.parametrize("target", list(MARKS))
async def test_a_turn_after_no_live_result_is_sent_nothing_more(target: str) -> None:
    """The earlier turn read only what does not change — a skill, reference data a tool
    declared static: the next turn is sent those results exactly as they were, and no line
    about earlier values."""
    from tests.support.chat_model import ScriptedChatModel

    @tool(side_effects="read", freshness="static")
    def pack_size(sku: str) -> int:
        """A SKU's catalogue pack size (reference data)."""
        return 12

    read = [("load_skill", {"name": "count"}), ("pack_size", {"sku": "SKU-00123"})]
    async with Harness(config=Settings()) as h:
        model = ScriptedChatModel(turns=[read, "12 a pack", "two tools"])
        agent = counting(h, target, model, [pack_size], memory=False)
        await agent.run("pack size of SKU-00123?", user="u1", thread=THREAD)
        await agent.run("Which tools did you call?", user="u1", thread=THREAD)
    assert tool_results(model.seen[2]) == tool_results(model.seen[1])
    assert NOTED not in "\n".join(str(m.content) for m in model.seen[2])


async def test_what_the_harnesss_own_tools_return_does_not_go_stale() -> None:
    """A skill's listing and text (pinned for the run), the user's answer to ``ask_user`` and a
    kept result read back do not change: each declares it (``freshness="static"``), so no
    earlier result of one is marked or named; a status that changes (a background task's, the
    schedules' list) stays live."""
    from trellis.harness.middleware import _OWN_READERS
    from trellis.harness.schedules import SPECS
    from trellis.harness.skills import SkillTools
    from trellis.harness.task_tools import CHECK, result_of
    from trellis.harness.tools.ask import ask_user

    own = [t.spec for t in await SkillTools().resolve()] + [ask_user().spec]
    own += [spec_of(t) for t in _OWN_READERS]
    assert {s.name: max_age(s) for s in own} == dict.fromkeys(
        ["list_skills", "load_skill", "ask_user", "read_file", "query_result"]
    )
    listing = next(s for s in SPECS if s.name == "list_schedules")
    assert max_age(listing) == 0 and result_of(CHECK) == {}


async def test_a_replayed_failed_call_is_named_in_no_second_line(
    memory_service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Memory's window replays a turn whose price lookup failed: the replay leaves the failed
    result as it was (its record says it failed) and names the live tool that answered. The
    request pass marked the failed result all the same — its replayed message no longer says it
    failed — and named it in a second line about earlier values. A run whose earlier turns the
    harness replayed is marked and named by the replay alone."""
    from tests.support.chat_model import ScriptedChatModel

    @tool(side_effects="read")
    def get_price(sku: str) -> float:
        """The price of a SKU now."""
        raise RuntimeError("the price list is down")

    get_stock = stock_tool()
    model = ScriptedChatModel(
        turns=[
            [("get_stock", {"sku": "SKU-00123"}), ("get_price", {"sku": "SKU-00123"})],
            "40 in stock; no price",
            "get_stock and get_price",
        ]
    )
    async with Harness(config=Settings(), memory=memory_service.client()) as h:
        react = ReAct("s", model, context_window=128_000)
        agent = arm(h.wrap(react, id="replayed-failed"), [get_stock, get_price])
        monkeypatch.setattr(snapshots, "now", at(FETCHED))
        await agent.run("stock and price of SKU-00123?", user="u1", thread=THREAD)
        monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(minutes=1)))
        await agent.run("Which tools did you call?", user="u1", thread=THREAD)
    stock, price = tool_results(model.seen[1])
    assert "the price list is down" in price
    assert tool_results(model.seen[2]) == [
        f"{snapshots.STALE.format(tool='get_stock')}\n{stock}",
        price,  # no value: nothing to call again
    ]
    said = "\n".join(str(m.content) for m in model.seen[2])
    assert said.count(NOTED) == 1 and str(snapshots.note(["get_stock"])) in said


@pytest.mark.parametrize("memory", ["off", "down"])
@pytest.mark.parametrize("deep", [False, True])
async def test_the_run_stores_replay_is_noted_once(
    deep: bool, memory: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run store's turns are replayed (``Agent.recalled``): with memory off, or with
    memory's context failing after it answered the first turn. The stock is marked, the failed
    price lookup left as it was, and the request says once which tool's values may have
    changed. Marked by the request pass too, the failed result was named in a second note
    beside the replay's: two notes side by side, with different tools, on ReAct memory on and
    off (F-26)."""
    from deepagents.backends import StateBackend

    from tests.support.chat_model import ScriptedChatModel

    @tool(side_effects="read")
    def get_price(sku: str) -> float:
        """The price of a SKU now."""
        raise RuntimeError("the price list is down")

    model = ScriptedChatModel(
        turns=[
            [("get_stock", {"sku": "SKU-00123"}), ("get_price", {"sku": "SKU-00123"})],
            "40 in stock; no price",
            "get_stock and get_price",
        ]
    )
    service = FakeMemoryService()
    given: dict[str, Any] = {"memory": service.client()} if memory == "down" else {}
    async with Harness(config=Settings(), **given) as h:
        backend: dict[str, Any] = {"backend": StateBackend()} if deep else {}
        react = ReAct("s", model, context_window=128_000, **backend)
        agent = arm(h.wrap(react, id="replay-noted"), [stock_tool(), get_price])
        monkeypatch.setattr(snapshots, "now", at(FETCHED))
        first = await agent.run("stock and price of SKU-00123?", user="u1", thread=THREAD)
        service.fail = {"context"}
        monkeypatch.setattr(snapshots, "now", at(FETCHED + timedelta(minutes=1)))
        later = await agent.run("Which tools did you call?", user="u1", thread=THREAD)
    assert first.status is later.status is RunStatus.SUCCESS, (first.error, later.error)
    # memory answered the first turn alone (a refused call is not recorded), or was not asked
    assert len(service.named("context")) == (memory == "down")
    stock, price = tool_results(model.seen[1])
    assert tool_results(model.seen[2]) == [
        f"{snapshots.STALE.format(tool='get_stock')}\n{stock}",
        price,  # no value: nothing to call again
    ]
    said = "\n".join(str(m.content) for m in model.seen[2])
    assert said.count(NOTED) == 1 and str(snapshots.note(["get_stock"])) in said, said
