"""``ReAct`` on Deep Agents (a ``backend`` given) in a long chat on one graph thread: Deep
Agents' summarization keeps the older turns in the graph's state and sends the model its summary
in their place. The window is fitted (``FitWindow``) by what the model is sent: a request well
under the window keeps every tool's description whole, however long the conversation the state
keeps. On main ``FitWindow`` counted the state's messages, the summarized ones too: once they
were over the window it cut the tools' descriptions to their first sentence (Deep Agents'
``grep`` among them) in requests far below it."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, convert_to_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool as lc_tool

from tests.support.models import Script, ScriptedChat
from trellis import ReAct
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
