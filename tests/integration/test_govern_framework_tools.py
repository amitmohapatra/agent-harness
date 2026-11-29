"""The framework's own tools governed: a ``create_agent`` graph's tools through its tool nodes
(and ``GovernTools``, which ``middleware()`` and ``ReAct`` have), an OpenAI Agents agent's ``FunctionTool``\\ s
through ``h.wrap`` on a copy — each call decided by governance (a read runs, a change is
announced, an irreversible one asks), journaled (a resume does not run it again) and seen on
the run's events; the harness's own tools and the graph's state tools are let through."""

from __future__ import annotations

from typing import Any

import pytest
from agents import Agent, function_tool
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool as lc_tool
from langgraph.checkpoint.memory import InMemorySaver

from tests.integration.test_langgraph_library import by_hand
from tests.support.arm import Governed, declaring, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.openai_model import Args, ScriptedModel, Turn
from trellis import Harness, ReAct, tool
from trellis.contracts import RunEventType, RunStatus
from trellis.harness.middleware import GovernTools, side_effects_of
from trellis.harness.tools.bridge import SAME_CALL

ran: list[str] = []


@lc_tool
def lookup(sku: str) -> str:
    """Look a SKU up."""
    ran.append(f"lookup {sku}")
    return f"{sku}: 7"


lookup.metadata = {"side_effects": "read"}


@lc_tool
async def refund(order: str) -> str:
    """Refund an order."""
    ran.append(f"refund {order}")
    return f"refunded {order}"


refund.metadata = {"side_effects": "irreversible"}


@lc_tool
def broken(x: str) -> str:
    """Fail."""
    raise ValueError("the service is down")


broken.metadata = {"side_effects": "write"}


@tool(side_effects="irreversible")
def wire(to: str) -> str:
    """Wire money."""
    ran.append(f"wire {to}")
    return f"wired {to}"


def graph(model: Any, *tools: Any) -> Any:
    return create_agent(
        model, tools=list(tools), middleware=[GovernTools()], checkpointer=InMemorySaver()
    )


def results(events: list[Any]) -> dict[str, Any]:
    return {
        e.data["tool"]: e.data["status"] for e in events if e.type is RunEventType.TOOL_CALL_RESULT
    }


def setup_function() -> None:
    ran.clear()


async def test_a_graphs_own_read_runs_and_is_on_the_runs_events(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("lookup", {"sku": "a"}), "a: 7"])
    agent = harness.wrap(graph(model, lookup), id="g")
    events = [e async for e in agent.stream("a?", user="u", thread="t")]
    assert results(events) == {"lookup": "ok"} and ran == ["lookup a"]


def test_the_removed_governance_middleware_says_what_governs_instead(harness: Harness) -> None:
    with pytest.raises(
        AttributeError,
        match=r"h.governance_middleware\(\) was removed: .*"
        r"governed already, middleware\(\) includes the same governance",
    ):
        harness.governance_middleware  # noqa: B018  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(AttributeError, match="'Harness' object has no attribute 'nothing'"):
        harness.nothing  # noqa: B018  # pyright: ignore[reportAttributeAccessIssue]


async def test_an_irreversible_own_tool_asks_and_a_resume_runs_nothing_twice(
    harness: Harness,
) -> None:
    model = ScriptedChatModel(
        turns=[[("lookup", {"sku": "o1"}), ("refund", {"order": "o1"})], "refunded"]
    )
    agent = harness.wrap(graph(model, lookup, refund), id="g")
    paused = await agent.run("refund o1", user="u", thread="t")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.question.startswith("Approve refund?")
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert done.answer == "refunded"
    assert ran == ["lookup o1", "refund o1"]  # the read was journaled, not run again


@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_an_own_tool_that_fails_is_an_error_the_model_reads(harness: Harness) -> None:
    model = ScriptedChatModel(turns=[("broken", {"x": "1"}), "it failed"])
    agent = harness.wrap(graph(model, broken), id="g")
    events = [e async for e in agent.stream("x", user="u", thread="t")]
    assert results(events) == {"broken": "error"}
    assert "the service is down" in str(model.seen[-1][-1].content)


async def test_the_harness_tools_and_state_tools_go_through_as_they_are(
    harness: Harness,
) -> None:
    from langchain.agents.middleware import TodoListMiddleware

    model = ScriptedChatModel(
        turns=[("write_todos", {"todos": []}), ("wire", {"to": "ada"}), "wired"]
    )
    target = create_agent(  # type: ignore[call-overload]
        model,
        tools=await native_tools(harness, wire, framework="langgraph"),
        middleware=[TodoListMiddleware(), GovernTools()],  # type: ignore[list-item]
        checkpointer=InMemorySaver(),
    )
    agent = harness.wrap(target, id="g")
    paused = await agent.run("wire ada", user="u", thread="t")
    assert paused.interrupt is not None  # asked once, by the harness tool's own governance
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert done.answer == "wired" and ran == ["wire ada"]


def told(model: ScriptedChatModel) -> list[tuple[str, Any]]:
    """The tool messages the model's last call read: (call id, content)."""
    return [(m.tool_call_id, m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]


async def test_an_own_write_repeated_in_one_step_never_runs_more_than_was_approved(
    harness: Harness,
) -> None:
    """APR: a write of the graph's own made twice in one step is no longer answered by
    the harness in the first one's name (the library runs each call; a read made twice runs
    twice: ``test_create_agent_library``). What holds for a write that asks: no call runs
    before a person approved one, none runs more often than was approved, and every call is
    answered with the tool's own result."""
    model = ScriptedChatModel(turns=[[("refund", {"order": "o1"})] * 2, "refunded"])
    agent = harness.wrap(graph(model, refund), id="g")
    result = await agent.run("refund o1", user="u", thread="t")
    assert result.status is RunStatus.PAUSED and ran == []
    approved = 0
    while result.status is RunStatus.PAUSED:
        assert result.interrupt is not None and approved < 2
        approved += 1
        result = await agent.resume(result.interrupt.interrupt_id, "approve", reviewer="r")
        assert len(ran) <= approved
    assert result.status is RunStatus.SUCCESS and result.answer == "refunded", result.error
    assert 1 <= len(ran) <= approved
    assert told(model) == [(f"call_1_{n}", "refunded o1") for n in range(2)]


def plain(model: Any, *tools: Any) -> Any:
    """A plain LangGraph graph (a model node, ``ToolNode``), checkpointed."""
    return by_hand(model, list(tools), checkpointer=InMemorySaver())


async def approved_each_time(agent: Any, prompt: str, limit: int) -> tuple[Any, int]:
    """The run of ``agent``, every question it pauses on approved (at most ``limit``): its
    result and how many questions it asked."""
    result = await agent.run(prompt, user="u", thread="t")
    questions = 0
    while result.status is RunStatus.PAUSED and questions < limit:
        assert result.interrupt is not None
        questions += 1
        result = await agent.resume(result.interrupt.interrupt_id, "approve", reviewer="r")
    return result, questions


@pytest.mark.parametrize("build", [graph, plain], ids=["create_agent", "plain_graph"])
async def test_each_identical_write_of_one_step_is_asked_about_once_and_runs_once(
    harness: Harness, build: Any
) -> None:
    """APR (decision C2): N identical writes of the graph's own in one model step are N calls
    — each asked about once, each run once when approved, each answered under its own id with
    its own result — and the stall rule (the same call made step after step) refuses none of
    them: they are one step's. The journal tells them apart by the id the model gave each
    (``Journal.called_by``, ``answered_by``): the step made again after a pause replays the
    calls that ran, by id, and asks about the rest."""
    model = ScriptedChatModel(turns=[[("refund", {"order": "o1"})] * 3, "refunded"])
    result, questions = await approved_each_time(harness.wrap(build(model, refund), id="g"), "r", 4)
    assert result.status is RunStatus.SUCCESS, result.error
    assert (questions, ran) == (3, ["refund o1"] * 3)
    assert told(model) == [(f"call_1_{n}", "refunded o1") for n in range(3)]


async def test_each_identical_write_of_one_openai_reply_is_asked_about_once_and_runs_once(
    harness: Harness,
) -> None:
    """The same for an OpenAI agent's own tool: three identical calls of one reply, three
    questions, three runs."""

    @function_tool
    def ship(order: str) -> str:
        """Ship an order."""
        ran.append(f"ship {order}")
        return f"shipped {order}"

    calls: list[tuple[str, Args]] = [("ship", {"order": "o1"})] * 3
    turns: list[Turn] = [calls, "shipped"]
    target = Agent(name="s", model=ScriptedModel(turns))
    target.tools.append(ship)
    agent = declaring(harness, ship="irreversible").wrap(target, id="sdk")
    result, questions = await approved_each_time(agent, "ship o1", 4)
    assert result.status is RunStatus.SUCCESS, result.error
    assert (questions, ran) == (3, ["ship o1"] * 3)


async def test_the_harness_tools_repeated_in_one_step_of_a_plain_graph_run_once(
    harness: Harness,
) -> None:
    """A graph given the harness's tools as its own (no ``HarnessTools``): their calls go
    through the bridge themselves, and a repeat in one step does not run."""
    model = ScriptedChatModel(turns=[[("wire", {"to": "ada"})] * 2, "wired"])
    target = create_agent(
        model,
        tools=await native_tools(harness, wire, framework="langgraph"),
        checkpointer=InMemorySaver(),
    )
    agent = harness.wrap(target, id="plain")
    paused = await agent.run("wire ada", user="u", thread="t")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="r")
    assert done.answer == "wired" and ran == ["wire ada"]
    assert told(model) == [
        ("call_1_0", "wired ada"),
        ("call_1_1", SAME_CALL.format(first="call_1_0")),
    ]


async def test_react_governs_a_tool_its_given_middleware_brings(harness: Harness) -> None:
    from langchain.agents.middleware import AgentMiddleware

    class Brings(AgentMiddleware):
        def __init__(self) -> None:
            super().__init__()
            self.tools = [refund]

    model = ScriptedChatModel(turns=[("refund", {"order": "o2"}), "refunded"])
    target = ReAct("s", model, middleware=[Brings()])
    paused = await harness.wrap(target, id="r").run("refund o2", user="u")
    assert paused.interrupt is not None and ran == []


def test_a_tools_risk_is_declared_else_annotated_else_none() -> None:
    assert side_effects_of({"side_effects": "read"}) == "read"
    assert side_effects_of({"annotations": {"readOnlyHint": True}}) == "read"
    assert side_effects_of({"annotations": {"destructiveHint": True}}) == "irreversible"
    assert side_effects_of({"annotations": {}}) == "irreversible"  # as an MCP tool's
    assert side_effects_of(None) == "unknown"  # nothing said: governance asks


@pytest.mark.parametrize(
    ("hints", "asks"),
    [({"read_only_hint": True}, False), ({"destructive_hint": True}, True), ({}, True)],
)
async def test_a_langchain_mcp_tools_annotations_are_its_risk(
    harness: Harness, hints: dict[str, bool], asks: bool
) -> None:
    """A tool ``langchain.mcp`` made of an MCP server's carries the server's annotations in
    its metadata — ``metadata["mcp"]["tool"]["annotations"]``, their names in snake case, as
    that library (and ``langchain-mcp-adapters``) writes them: they are its risk, as an MCP
    tool's are. One that only reads runs unasked; one that is destructive, or gives no hint,
    waits for a person."""

    @lc_tool
    def lookup(order: str) -> str:
        """Look an order up on the server."""
        ran.append(order)
        return f"{order}: shipped"

    lookup.metadata = {"mcp": {"tool": {"annotations": hints}, "server": {"name": "orders"}}}
    model = ScriptedChatModel(turns=[("lookup", {"order": "o1"}), "shipped"])
    result = await harness.wrap(create_agent(model, tools=[lookup]), id="mcp").run("o1?", user="u")
    assert (result.interrupt is not None) is asks
    assert ran == ([] if asks else ["o1"])


# --------------------------------------------------------------------------- OpenAI Agents
@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_an_sdk_agents_own_tool_is_governed_on_a_copy(harness: Harness) -> None:
    @function_tool
    def ship(order: str) -> str:
        """Ship an order."""
        ran.append(f"ship {order}")
        return f"shipped {order}"

    target = Agent(name="s", model=ScriptedModel([("ship", {"order": "o1"}), "shipped"]))
    target.tools.append(ship)
    tools_before = list(target.tools)
    agent = declaring(harness, ship="write").wrap(target, id="sdk")  # the catalog says what
    events = [e async for e in agent.stream("ship o1", user="u")]
    assert results(events) == {"ship": "ok"} and ran == ["ship o1"]
    notices = [
        e for e in events if e.type is RunEventType.CUSTOM and e.data.get("name") == "tool_notice"
    ]
    assert notices  # a change, announced
    assert target.tools == tools_before and target.tools[0] is ship  # yours, unchanged


@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_an_error_the_tool_itself_reports_is_an_error_outcome(harness: Harness) -> None:
    from langchain_core.tools import ToolException

    @lc_tool
    def picky(x: str) -> str:
        """Refuse."""
        raise ToolException("not that one")

    picky.metadata = {"side_effects": "write"}

    picky.handle_tool_error = True
    model = ScriptedChatModel(turns=[("picky", {"x": "1"}), "refused"])
    events = [e async for e in harness.wrap(graph(model, picky), id="g").stream("x", user="u")]
    assert results(events) == {"picky": "error"}


async def test_the_graphs_state_tools_keep_their_state_and_are_recorded_not_governed(
    harness: Harness,
) -> None:
    """A state tool (``write_todos``) changes the graph's state: it is recorded once as the
    run's call, as the framework ran it, and never governed (nothing asked, nothing journaled)."""
    from langchain.agents.middleware import TodoListMiddleware

    todos = [{"content": "count a", "status": "in_progress"}]
    model = ScriptedChatModel(turns=[("write_todos", {"todos": todos}), "planned"])
    target = create_agent(  # type: ignore[call-overload]
        model,
        middleware=[TodoListMiddleware(), GovernTools()],  # type: ignore[list-item]
        checkpointer=InMemorySaver(),
    )
    governed = Governed()
    agent = harness.wrap(target, id="g", hooks=[governed])
    events = [e async for e in agent.stream("plan", user="u", thread="t")]
    ended = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert [(e.data["tool"], e.data["status"]) for e in ended] == [("write_todos", "ok")]
    assert governed.of([("write_todos", {"todos": todos})]) == []  # recorded, not governed
    assert all(e.type is not RunEventType.INTERRUPT for e in events)  # nothing asked
    thread = await harness.conversation(user="u", thread="t")
    state = await target.aget_state({"configurable": {"thread_id": thread}})
    assert state.values["todos"] == todos
