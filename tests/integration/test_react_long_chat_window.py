"""Plain ``ReAct`` (no backend: ``FitWindow`` leaves the older turns out), memory off, in a long
chat on one graph thread, the model's server reporting each request's size as what that request
holds: once the older turns' questions and answers no longer fit the window together, a request
keeps the newest of them that fit, the oldest left out first, and a value said in an earlier turn
is still sent while its turn fits. On main every older turn was left out at once: from then on
each request held the current turn alone, the window nearly empty."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, convert_to_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool as lc_tool

from tests.support.models import Script, ScriptedChat
from trellis import ReAct
from trellis.harness.adapters.base import FIT_SHARE

WINDOW = 8_000
TURNS = 90
#: the turn whose question says the value, and the value
SAID_AT = 45
VALUE = "ZEBRA-4417"


def tokens(body: dict[str, Any]) -> int:
    """A request's tokens as the model's server counts them: of what the request holds (its
    messages and tools), here by the estimate's own rule, so a tokenizer of the same count."""
    messages = convert_to_messages(body.get("messages") or [])
    return count_tokens_approximately(messages, tools=body.get("tools") or None)


def filler(lead: str, size: int) -> str:
    words = f"{lead} " + " ".join(f"row-{n} shipped to depot {n % 17}" for n in range(size))
    return words[: size * 10]


@lc_tool
def lookup_order(order_id: str) -> str:
    """Look an order up by its id."""
    return filler(f"order {order_id}:", 60)


@lc_tool
def order_history(order_id: str) -> str:
    """The history of an order."""
    return filler(f"history of {order_id}:", 60)


def question(turn: int) -> str:
    said = f" My account code is {VALUE}." if turn == SAID_AT else ""
    return f"Turn {turn}: where is my order?{said} " + "please check " * 20 + f"o-{turn}"


class Server(Script):
    """Each turn: two lookups, then an answer; every reply's usage what the request it answers
    holds (:func:`tokens`)."""

    def __init__(self) -> None:
        super().__init__([])

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        reply = super().reply(body)
        size = tokens(body)
        reply["usage"] = {"prompt_tokens": size, "completion_tokens": 5, "total_tokens": size + 5}
        return reply

    def next(self, body: dict[str, Any]) -> Any:
        messages = body["messages"]
        asked = max(n for n, m in enumerate(messages) if m.get("role") == "user")
        done = sum(1 for m in messages[asked:] if m.get("role") == "tool")
        order = str(messages[asked].get("content")).rsplit(" ", 1)[-1]
        if done == 0:
            return ("lookup_order", {"order_id": order})
        if done == 1:
            return ("order_history", {"order_id": order})
        return f"Order {order} shipped on schedule. " + "detail " * 30


def asked_in(body: dict[str, Any]) -> list[int]:
    """The turns whose questions the request holds."""
    said = [str(m.get("content")) for m in body["messages"] if m.get("role") == "user"]
    return [int(s.split(":", 1)[0].removeprefix("Turn ")) for s in said if s.startswith("Turn ")]


async def test_a_long_chat_keeps_the_newest_older_turns_that_fit_never_the_current_alone() -> None:
    server = Server()
    graph = ReAct(
        system_prompt="You help customers with their orders.",
        model=ScriptedChat(script=server),
        tools=[lookup_order, order_history],
        context_window=WINDOW,
        max_steps=10_000,  # the step limit counts the graph's thread: one thread is the chat
    )
    config: Any = {"configurable": {"thread_id": "chat"}, "recursion_limit": 100}
    starts: list[int] = []
    for turn in range(TURNS):
        starts.append(len(server.requests))
        await graph.ainvoke({"messages": [HumanMessage(question(turn))]}, config)
    state = (await graph.aget_state(config)).values
    # the older turns' questions and answers alone are over the window: some must be left out
    said = [
        m for m in state["messages"] if m.type == "human" or (m.type == "ai" and not m.tool_calls)
    ]
    assert count_tokens_approximately(said) > WINDOW
    late = server.requests[starts[-1] :]
    for body in late:
        turns = asked_in(body)
        assert turns[-1] == TURNS - 1
        older = turns[:-1]
        # the newest older turns, none skipped, and not the current turn alone
        assert older, f"only the current turn was sent ({tokens(body)} tokens of {WINDOW})"
        assert older == list(range(older[0], TURNS - 1)), older
        # only as far as it must: the turn before the oldest kept would not have fit too
        before = [
            m for m in said if f"Turn {older[0] - 1}:" in m.text or f"o-{older[0] - 1} " in m.text
        ]
        assert tokens(body) + count_tokens_approximately(before) > FIT_SHARE * WINDOW
    # whole turns put back: no request splits a tool call from its result
    for body in server.requests:
        called = {c["id"] for m in body["messages"] for c in m.get("tool_calls") or []}
        results = {m["tool_call_id"] for m in body["messages"] if m.get("role") == "tool"}
        assert results == called, sorted(results ^ called)[:3]
    # a value said in an earlier turn is still sent while its turn fits
    assert SAID_AT in asked_in(late[-1])
    assert all(VALUE in str(body["messages"]) for body in late)
