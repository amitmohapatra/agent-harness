"""``ReAct`` on Deep Agents (a ``backend`` given) in a long chat on one graph thread: Deep
Agents' summarization keeps the older turns in the graph's state and sends the model its summary
in their place. The window is fitted (``FitWindow``) by what the model is sent: a request well
under the window keeps every tool's description whole, however long the conversation the state
keeps. On main ``FitWindow`` counted the state's messages, the summarized ones too: once they
were over the window it cut the tools' descriptions to their first sentence (Deep Agents'
``grep`` among them) in requests far below it."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import HumanMessage, convert_to_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool as lc_tool

from tests.support.arm import arm, declaring
from tests.support.memory import FakeMemoryService
from tests.support.models import Script, ScriptedChat, Turn
from trellis import Harness, ReAct, tool
from trellis.harness.automatic import JournalBackend

WINDOW = 32_000
#: what "well under the window" is: a request this far under it has room for every description
WELL_UNDER = 0.8
TURNS = 16


def tokens(body: dict[str, Any]) -> int:
    """A request's tokens as the model's server counts them: of what the request holds (its
    messages and tools), here by the estimate's own rule, so a tokenizer of the same count."""
    messages = convert_to_messages(body.get("messages") or [])
    return count_tokens_approximately(messages, tools=body.get("tools") or None)


def filler(lead: str, size: int) -> str:
    words = f"{lead} " + " ".join(
        f"row-{n} shipped to depot {n % 17} on schedule" for n in range(size)
    )
    return words[: size * 10]


@lc_tool
def lookup_order(order_id: str) -> str:
    """Look an order up by its id."""
    return filler(f"order {order_id}:", 400)


@lc_tool
def order_history(order_id: str) -> str:
    """The history of an order."""
    return filler(f"history of {order_id}:", 400)


class Server(Script):
    """Each turn: two lookups, then an answer; a request to summarize answered with a summary;
    every reply's usage what the request it answers holds (:func:`tokens`)."""

    def __init__(self) -> None:
        super().__init__([])
        self.summaries = 0

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        reply = super().reply(body)
        size = tokens(body)
        reply["usage"] = {"prompt_tokens": size, "completion_tokens": 5, "total_tokens": size + 5}
        return reply

    def next(self, body: dict[str, Any]) -> Any:
        messages = body["messages"]
        if "Messages to summarize" in str(messages[-1].get("content")):
            self.summaries += 1
            return "SESSION INTENT: answer order questions. " + "fact " * 200
        asked = max(n for n, m in enumerate(messages) if m.get("role") == "user")
        done = sum(1 for m in messages[asked:] if m.get("role") == "tool")
        order = str(messages[asked].get("content")).rsplit(" ", 1)[-1]
        if done == 0:
            return ("lookup_order", {"order_id": order})
        if done == 1:
            return ("order_history", {"order_id": order})
        return f"Order {order} shipped on schedule. " + "detail " * 40


def described(body: dict[str, Any]) -> dict[str, str]:
    return {t["function"]["name"]: t["function"]["description"] for t in body.get("tools") or []}


async def test_a_request_well_under_the_window_keeps_every_tool_description_whole() -> None:
    server = Server()
    graph = ReAct(
        system_prompt="You help customers with their orders.",
        model=ScriptedChat(script=server),
        tools=[lookup_order, order_history],
        context_window=WINDOW,
        backend=JournalBackend(),
        max_steps=10_000,  # the step limit counts the graph's thread: one thread is the chat
    )
    config: Any = {"configurable": {"thread_id": "chat"}, "recursion_limit": 100}
    for turn in range(TURNS):
        await graph.ainvoke({"messages": [HumanMessage(f"Where is order o-{turn}")]}, config)
    state = (await graph.aget_state(config)).values
    assert server.summaries >= 1
    # the conversation the state keeps is over the window: the summary is what keeps it out
    assert count_tokens_approximately(state["messages"]) > WINDOW
    asked = [b for b in server.requests if b.get("tools")]  # the model's calls, not summaries'
    whole = described(asked[0])
    under = [b for b in asked if tokens(b) < WELL_UNDER * WINDOW]
    cut = [
        (n, name, tokens(b))
        for n, b in enumerate(under)
        for name, said in described(b).items()
        if name in whole and said != whole[name]
    ]
    assert under and not cut, cut[:5]


@tool(side_effects="read")
def shelf_audit(n: int) -> str:
    """The shelf audit of a store's category."""
    return f"audit {n}: " + ",".join(f"bay{k}:{k * 3}" for k in range(250))


class Steps(Script):
    """Five audits a step, then an answer; a request to summarize answered with a summary;
    every reply's usage what the request it answers holds (:func:`tokens`)."""

    def __init__(self, steps: int) -> None:
        super().__init__(
            [[("shelf_audit", {"n": 10 * s + k}) for k in range(5)] for s in range(steps)]
        )
        self.turns.append("done")
        self.summaries = 0

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        reply = super().reply(body)
        size = tokens(body)
        reply["usage"] = {"prompt_tokens": size, "completion_tokens": 5, "total_tokens": size + 5}
        return reply

    def next(self, body: dict[str, Any]) -> Any:
        if "Messages to summarize" in str(body["messages"][-1].get("content")):
            self.summaries += 1
            return "SESSION INTENT: audit the shelves. NEXT STEPS: answer."
        return super().next(body)


def unanswerable(body: dict[str, Any]) -> list[str]:
    """The tool results a request sends whose call is not in the assistant message before
    them: a provider refuses the request (Anthropic: "unexpected tool_use_id")."""
    called: set[str] = set()
    found = []
    for m in body["messages"]:
        if m.get("role") == "assistant":
            called = {c["id"] for c in m.get("tool_calls") or []}
        elif m.get("role") == "tool" and m["tool_call_id"] not in called:
            found.append(m["tool_call_id"])
        elif m.get("role") != "tool":
            called = set()
    return found


async def test_after_a_summary_no_request_sends_a_result_without_its_call(
    memory_harness: Harness,
) -> None:
    """In a run, the run's note (its pushed context) goes ahead of the graph's messages; Deep
    Agents' summarization keeps its cut as an index of the graph's state. Counted in a list one
    message longer than the state, the first summary's cut fell one message later in the
    state: the call after it was sent the results of the step the summary kept, without the
    assistant message that called them."""
    server = Steps(14)
    target = ReAct(
        system_prompt="You audit shelves.",
        model=ScriptedChat(script=server),
        context_window=WINDOW,
        backend=JournalBackend(),
        max_steps=50,
    )
    agent = arm(memory_harness.wrap(target, id="audits"), [shelf_audit])
    done = await agent.run("audit the shelves", user="u")
    assert server.summaries >= 1
    broken = [(n, unanswerable(b)) for n, b in enumerate(server.requests) if unanswerable(b)]
    assert not broken, broken
    assert done.answer == "done", done.error
    # the run's note is still sent with every model call, the summarized ones too
    asked = [b for b in server.requests if b.get("tools")]
    assert all("The user prefers email." in str(b["messages"]) for b in asked)


#: A memory context of ranked items, about the most the harness pushes to a 32,000-token
#: window (``clients.memory.CONTEXT_TOKEN_MAX``: 8,000 tokens): items the window may leave out.
RANKED = "## Most relevant\n" + "\n".join(
    f"- [m{n}] the audit note of store S{n} says bay {n} is restocked weekly" for n in range(300)
)


async def test_a_request_with_a_large_memory_context_fits_the_window_after_a_summary(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """A long question beside a memory context near its cap: the window's fit leaves the
    context's lowest-ranked items out, and Deep Agents' summarization after it summarizes the
    question. The model is then sent the context (and the question, ahead of the summary) by
    the last of the harness's layers: it sent the context whole, as the run pushed it, and the
    request was over the window."""
    memory_service.context_text = RANKED
    server = Steps(1)
    target = ReAct(
        system_prompt="You audit shelves.",
        model=ScriptedChat(script=server),
        context_window=WINDOW,
        backend=JournalBackend(),
    )
    agent = arm(memory_harness.wrap(target, id="audits"), [shelf_audit])
    done = await agent.run("audit the shelves " + "word " * 19_000, user="u")
    assert done.answer == "done", done.error
    assert server.summaries >= 1
    asked = [b for b in server.requests if b.get("tools")]
    assert "[m0]" in str(asked[-1]["messages"])  # the context is sent, its best items first
    over = [(n, tokens(b)) for n, b in enumerate(asked) if tokens(b) > WINDOW]
    assert not over, over


class LongSummary(Steps):
    """:class:`Steps` whose summary is long: some 4,000 words, as a model may write one."""

    words = 4_000

    def next(self, body: dict[str, Any]) -> Any:
        said = super().next(body)
        if said == "SESSION INTENT: audit the shelves. NEXT STEPS: answer.":
            return said + " " + "fact " * self.words
        return said


async def test_a_request_fits_the_window_after_a_long_summary_of_its_question(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """As above, the summary long: the question is put back ahead of the summary after the
    window's fit, so the request sent was the fitted one and the summary besides, over the
    window by the summary's size where that is more than the reply's room."""
    memory_service.context_text = RANKED
    server = LongSummary(1)
    target = ReAct(
        system_prompt="You audit shelves.",
        model=ScriptedChat(script=server),
        context_window=WINDOW,
        backend=JournalBackend(),
    )
    agent = arm(memory_harness.wrap(target, id="audits"), [shelf_audit])
    done = await agent.run("audit the shelves " + "word " * 19_000, user="u")
    assert done.answer == "done", done.error
    assert server.summaries >= 1
    asked = [b for b in server.requests if b.get("tools")]
    assert "audit the shelves word" in str(asked[-1]["messages"])  # the question is sent
    over = [(n, tokens(b)) for n, b in enumerate(asked) if tokens(b) > WINDOW]
    assert not over, over


class LongerSummary(LongSummary):
    words = 8_000


async def test_a_question_and_summary_over_the_window_fail_typed_and_are_never_sent(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """As above, the summary so long that it and the question put back ahead of it are over the
    window by themselves: nothing left to leave out, the run fails with the typed error naming
    the window before the request is sent, never a request over the window."""
    memory_service.context_text = RANKED
    server = LongerSummary(1)
    target = ReAct(
        system_prompt="You audit shelves.",
        model=ScriptedChat(script=server),
        context_window=WINDOW,
        backend=JournalBackend(),
    )
    agent = arm(memory_harness.wrap(target, id="audits"), [shelf_audit])
    done = await agent.run("audit the shelves " + "word " * 19_000, user="u")
    assert server.summaries >= 1
    assert done.error is not None and done.error.code == "CONTEXT_TOO_LARGE", done.error
    asked = [b for b in server.requests if b.get("tools")]
    over = [(n, tokens(b)) for n, b in enumerate(asked) if tokens(b) > WINDOW]
    assert not over, over


@tool(side_effects="read")
def bay_table(n: int) -> str:
    """The bays of a store's category, a row each."""
    return "bay,planned,found\n" + "\n".join(
        f"{k},{k * 3},{k * 2}" for k in range(120 * (1 + n % 3))
    )


@pytest.mark.parametrize(("calls", "steps"), [(5, 14), (1, 40)])
async def test_summaries_beside_kept_tables_never_part_a_call_from_its_result(
    memory_harness: Harness, calls: int, steps: int
) -> None:
    """Tables the run keeps (each result's note names where its rows are saved), summarized
    again and again — in steps of several calls and of one: no request sends a result
    without its call."""
    server = Steps(0)
    audits: list[Turn] = [
        [("bay_table", {"n": 10 * s + k}) for k in range(calls)] for s in range(steps)
    ]
    server.turns = [*audits, "done"]
    target = ReAct(
        system_prompt="You tabulate bays.",
        model=ScriptedChat(script=server),
        context_window=WINDOW,
        backend=JournalBackend(),
        max_steps=80,
    )
    agent = arm(memory_harness.wrap(target, id="bays"), [bay_table])
    done = await agent.run("tabulate the bays", user="u")
    assert done.answer == "done", done.error
    assert server.summaries >= 1
    assert any("also saved at" in str(b["messages"]) for b in server.requests)
    broken = [(n, unanswerable(b)) for n, b in enumerate(server.requests) if unanswerable(b)]
    assert not broken, broken


async def test_a_deep_agents_graph_of_its_own_never_parts_a_call_from_its_result(
    memory_harness: Harness,
) -> None:
    """A team's own ``create_deep_agent`` graph, its summarization Deep Agents' own: the run's
    note comes in the graph's input, so the summarization counts the state's messages."""
    from deepagents import create_deep_agent

    server = Steps(14)
    model = ScriptedChat(script=server)
    model.profile = {"max_input_tokens": WINDOW}  # where Deep Agents' summarization starts
    agent = arm(
        memory_harness.wrap(create_deep_agent(model=model, tools=[]), id="own"), [shelf_audit]
    )
    done = await agent.run("audit the shelves", user="u")
    assert done.answer == "done", done.error
    assert server.summaries >= 1
    broken = [(n, unanswerable(b)) for n, b in enumerate(server.requests) if unanswerable(b)]
    assert not broken, broken


async def test_react_without_a_backend_leaves_older_turns_out_whole(
    memory_harness: Harness,
) -> None:
    """``ReAct`` with no Deep Agents capability: no summarization, the window fitted by
    leaving older turns out (``FitWindow``) — a call and its results go together."""
    server = Steps(0)
    server.turns = []
    for t in range(8):
        server.turns += [
            [("shelf_audit", {"n": 100 * t + k}) for k in range(5)],
            [("shelf_audit", {"n": 100 * t + 50 + k}) for k in range(5)],
            f"answer {t}",
        ]
    target = ReAct(
        system_prompt="You audit shelves.",
        model=ScriptedChat(script=server),
        context_window=12_000,
        max_steps=80,
    )
    agent = arm(memory_harness.wrap(target, id="plain"), [shelf_audit])
    for t in range(8):
        done = await agent.run(f"audit round {t}", user="u", thread="chat")
        assert done.answer == f"answer {t}", done.error
    last = server.requests[-1]["messages"]
    assert not any(m.get("tool_calls") for m in last[:4])  # older turns' calls left out
    broken = [(n, unanswerable(b)) for n, b in enumerate(server.requests) if unanswerable(b)]
    assert not broken, broken


@lc_tool
def stock_dump(n: int) -> str:
    """The stock of a store, a line per item."""
    return "\n".join(f"store {n} item {k}: {k * 7} units in bay {k % 40}" for k in range(1_300))


async def test_a_result_cleared_in_a_step_over_the_budget_is_read_back_whole(
    memory_harness: Harness,
) -> None:
    """One step's results each under Deep Agents' eviction limit, together over its budget:
    the run's clearing marked the step's older results, and Deep Agents' own overflow handling
    then offloads every result of the step as it is given them and puts its stub in the
    graph's state in their place. Given the marks, it saved a mark as the result and the
    whole result was nowhere: read back, it was the mark pointing to itself."""
    server = Steps(0)
    server.turns = [
        [("stock_dump", {"n": k}) for k in range(5)],
        ("read_file", {"file_path": "/large_tool_results/call_1", "offset": 0, "limit": 5}),
        "done",
    ]
    target = ReAct(
        system_prompt="You count stock.",
        model=ScriptedChat(script=server),
        tools=[stock_dump],
        context_window=WINDOW,
        backend=JournalBackend(),
    )
    agent = arm(declaring(memory_harness, stock_dump="read").wrap(target, id="stock"), [])
    done = await agent.run("count the stock", user="u")
    assert done.answer == "done", done.error
    read = [m for m in server.requests[-1]["messages"] if m.get("role") == "tool"][-1]
    assert "store 0 item 0: 0 units" in str(read["content"]), read["content"]
