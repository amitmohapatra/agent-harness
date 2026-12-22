"""``FitWindow``: a model call never fails because its request does not fit the window — the
tools narrowed (the used ones kept, the hinted ones next, then by how much each is about the
request), their descriptions compacted, older results cleared and cut, older turns left out —
each only as far as needed, said on the run and counted; a request that fits is the same object;
one whose user message alone cannot fit fails saying so."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, SummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import StructuredTool

from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from trellis import Harness, ReAct, middleware, tool
from trellis.contracts import ConfigurationError, RunEventType, RunStatus
from trellis.harness import middleware as ours
from trellis.harness.events import WARNING
from trellis.harness.middleware import (
    FIT_SHARE,
    FITTED,
    ContextTooLarge,
    FitWindow,
    RunCheckpointer,
    _size,
)
from trellis.harness.tools.results import PREFIX as READ_PREFIX

LONG = "Looks something up in one of the many systems this company runs. " * 6


def lc(name: str, text: str = LONG) -> Any:
    def run(query: str) -> str:
        return query

    return StructuredTool.from_function(
        func=run, name=name, description=f"{name}: {text}", args_schema=None
    )


def request(
    messages: list[Any], tools: list[Any], system: str = "You help.", **settings: Any
) -> ModelRequest[Any]:
    model = ScriptedChatModel(turns=[])
    return ModelRequest(
        model=model,
        messages=messages,
        system_message=SystemMessage(content=system),
        tools=tools,
        tool_choice=None,
        response_format=None,
        state={"messages": messages},
        runtime=None,  # type: ignore[arg-type]
        model_settings=settings,
    )


async def sent(fit: FitWindow, given: ModelRequest[Any]) -> ModelRequest[Any]:
    seen: list[ModelRequest[Any]] = []

    async def handler(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(r)
        return ModelResponse(result=[AIMessage(content="ok")])

    await fit.awrap_model_call(given, handler)
    return seen[0]


async def test_a_request_that_fits_is_sent_as_it_is() -> None:
    given = request([HumanMessage("hi")], [lc("a")])
    assert await sent(FitWindow(100_000), given) is given
    assert await sent(FitWindow(), given) is given  # no window known: it steps aside
    with pytest.raises(ConfigurationError, match="a window is a number of tokens"):
        FitWindow(0)
    with pytest.raises(TypeError, match=r"FitWindow\(optional=\) was removed: .*tool guidance"):
        FitWindow(optional=("a text",))  # pyright: ignore[reportCallIssue]


async def test_a_request_the_size_of_its_budget_exactly_is_sent_as_it_is() -> None:
    given = request([HumanMessage("how many SKUs are over 100?")], [lc("a"), lc("b")])
    size = _size(given)
    window = next(w for w in range(size, 2 * size) if FitWindow(w)._budget(given) == size)
    assert await sent(FitWindow(window), given) is given  # it fits: the same object
    assert await sent(FitWindow(window - 2), given) is not given  # a token less: made to fit


async def test_a_model_error_that_is_no_overflow_is_raised_and_not_sent_again() -> None:
    given = request([HumanMessage("hi")], [lc("a")])
    calls: list[ModelRequest[Any]] = []

    async def failing(r: ModelRequest[Any]) -> ModelResponse[Any]:
        calls.append(r)
        raise RuntimeError("the provider is down")

    with pytest.raises(RuntimeError, match="the provider is down"):
        await FitWindow(100_000).awrap_model_call(given, failing)
    assert len(calls) == 1


async def test_the_tools_are_narrowed_to_the_most_relevant_then_compacted() -> None:
    tools = [lc(f"tool_{n}") for n in range(40)] + [lc("refund_order", "Refunds an order.")]
    given = request([HumanMessage("please refund order o-7")], tools)
    window = int(_size(request([HumanMessage("please refund order o-7")], tools[:12])) / 0.95)
    out = await sent(FitWindow(window), given)
    names = [t["function"]["name"] if isinstance(t, dict) else t.name for t in out.tools]
    assert "refund_order" in names  # it shares the request's words
    assert len(names) < len(tools)
    assert _size(out) <= int(window * 0.95)
    tiny = int(_size(request([HumanMessage("please refund order o-7")], tools[:3])) / 0.95)
    compact = await sent(FitWindow(tiny), given)
    described = [t["function"]["description"] for t in compact.tools if isinstance(t, dict)]
    assert described and all(len(d) <= ours.FIT_DESCRIPTION for d in described)


async def test_older_results_are_cleared_cut_and_older_turns_left_out() -> None:
    big = "x" * 40_000
    messages = [
        SystemMessage("remembered"),
        HumanMessage("first"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "a", "args": {}}]),
        ToolMessage(big, tool_call_id="c1"),
        AIMessage(content="done"),
        HumanMessage("second"),
        AIMessage(content="", tool_calls=[{"id": "c2", "name": "a", "args": {}}]),
        ToolMessage(big, tool_call_id="c2"),
    ]
    out = await sent(FitWindow(6000), request(messages, [lc("a")]))
    results = [m.text for m in out.messages if isinstance(m, ToolMessage)]
    # one clearing pass (LangChain's ClearToolUsesEdit, before it): FitWindow only cuts
    assert all("cleared" not in r for r in results)
    assert "characters cut to fit the window" in results[-1]
    assert not hasattr(ours, "FIT_CLEARED") and not hasattr(ours, "read_result")
    assert _size(out) <= int(6000 * 0.95)
    kept = await sent(FitWindow(6000, turns=False), request(messages, [lc("a")]))
    assert kept.messages[1].text == "first"  # a summarization after it has the older turns


async def test_a_user_message_that_cannot_fit_fails_naming_the_window() -> None:
    given = request([HumanMessage("y" * 40_000)], [lc("a")], max_tokens=500)
    with pytest.raises(ContextTooLarge, match="the user's message alone"):
        await sent(FitWindow(4000), given)


async def test_a_reply_reserve_past_the_window_is_said_as_that_never_a_negative_room() -> None:
    """The reply the call reserves is as much as the window holds for a request: said with
    both figures, not as a request "more than the -196" tokens the window holds."""
    given = request([HumanMessage("hello")], [lc("a")], max_tokens=8_000)
    with pytest.raises(ContextTooLarge) as refused:
        await sent(FitWindow(4000), given)
    said = str(refused.value)
    assert "the reply this call reserves (8000 tokens)" in said, said
    assert "3800 tokens" in said and "-" not in said.replace("max_tokens", ""), said


async def test_a_window_given_below_the_models_own_reserves_the_reply_out_of_the_models_own() -> (
    None
):
    """``middleware(context_window=)`` below the model's own window — 16,000 tokens for a model
    of 200,000 that replies up to 64,000, as a team's ``create_agent`` is given it: the reply is
    reserved out of the model's own window, as ``ReAct(context_window=)`` does, not out of the
    one given, which left nothing for the input and refused every request of the run."""
    given = request([HumanMessage("hello")], [lc("a")], max_tokens=64_000)
    own = given.model.model_copy(update={"profile": {"max_input_tokens": 200_000}})
    given = given.override(model=own)
    assert FitWindow(16_000)._budget(given) == int(16_000 * FIT_SHARE)
    assert await sent(FitWindow(16_000), given) is given
    # a model that says no window of its own: the reply is still taken out of the one given
    alone = request([HumanMessage("hello")], [lc("a")], max_tokens=1_000)
    assert FitWindow(16_000)._budget(alone) == int(16_000 * FIT_SHARE) - 1_000


@pytest.mark.parametrize(
    ("without", "finds"),
    [({"runs"}, True), ({"runs", "memory"}, True), ({"runs", "tool_search"}, False)],
    ids=["memory-off", "without-memory", "without-tool-search"],
)
async def test_react_on_a_small_window_with_many_tools_runs_and_says_what_it_dropped(
    harness: Harness, without: set[str], finds: bool
) -> None:
    """Memory off, the line naming the held tools says the window's own ``tool_search`` finds
    one, offered beside them (``without={"memory"}`` leaves it on); without ``tool_search``,
    that nothing offers them at this size."""
    many = []
    for n in range(60):

        def look(query: str, n: int = n) -> str:
            return f"found {query}"

        many.append(tool(look, name=f"look_{n}", description=LONG, side_effects="read"))
    model = ScriptedChatModel(turns=[("look_3", {"query": "a"}), "found it"])
    target = ReAct("s", model, context_window=4096)
    agent = arm(harness.wrap(target, id="crowded", without=without), many)
    events = [e async for e in agent.stream("look a up with look_3", user="u")]
    finished = [e for e in events if e.type is RunEventType.RUN_FINISHED][-1]
    assert finished.data.get("result") == "found it", finished.data
    said = [
        e.data for e in events if e.type is RunEventType.CUSTOM and e.data.get("name") == WARNING
    ]
    assert any(d.get("code") == "context_fit" for d in said), said
    assert len(model.requests[0]["tools"]) < 60
    assert "look_3" in model.requests[1]["tools"]  # a tool the run used stays offered
    # the same tools call after call (a prompt cache keeps its prefix)
    assert model.requests[1]["tools"] == model.requests[0]["tools"]
    # a tool is never held back in silence: the instructions name each one not offered, once,
    # after the day (said once too)
    told = model.seen[0][0].text
    held = {f"look_{n}" for n in range(60)} - set(model.requests[0]["tools"])
    line = next(part for part in told.split("\n\n") if part.startswith(ours._HELD))
    assert held and held == set(line.split(": ")[1].split(", "))
    assert told.count(ours._HELD) == 1
    assert (ours.FIT_FOUND if finds else ours.FIT_NOT_FOUND) in line
    assert (ours.TOOL_SEARCH in model.requests[0]["tools"]) is finds
    assert told.count("It is now") == 1 and model.seen[1][0].text.count("It is now") == 1
    # and the one tool there was room for by its signature alone (callable, its description
    # left out) gives that room to the window's own tool_search (test_the_window_s_tool_search_
    # takes_one_tool_s_room)
    assert (ours.FIT_SIGNATURE in model.described[0].values()) is not finds


def crowded() -> list[Any]:
    """60 tools of some 100 tokens each, as the run's own."""
    many = []
    for n in range(60):

        def look(query: str, n: int = n) -> str:
            return f"found {query}"

        many.append(tool(look, name=f"look_{n}", description=LONG, side_effects="read"))
    return many


@pytest.mark.parametrize("window", [4096, 6000, 8000])
async def test_the_window_s_tool_search_takes_one_tool_s_room(
    harness: Harness, window: int
) -> None:
    """What the window's own ``tool_search`` costs a request where it holds tools back: one
    tool's room — one of the run's own tools offered whole is offered by its signature alone,
    or one offered by its signature is held (at 4,096 tokens, the one there was)."""
    whole: dict[bool, set[str]] = {}
    signed: dict[bool, set[str]] = {}
    for finds in (True, False):
        model = ScriptedChatModel(turns=["found it"])
        without = {"runs"} if finds else {"runs", "tool_search"}
        target = ReAct("s", model, context_window=window)
        wrapped = harness.wrap(target, id=f"crowded-{finds}", without=without)
        await arm(wrapped, crowded()).run("look a up with look_3", user="u")
        said = {n: d for n, d in model.described[0].items() if n.startswith("look_")}
        whole[finds] = {n for n, d in said.items() if d != ours.FIT_SIGNATURE}
        signed[finds] = set(said) - whole[finds]
        assert (ours.TOOL_SEARCH in model.requests[0]["tools"]) is finds
    demoted = whole[False] - whole[True]  # whole without it, by its signature with it
    dropped = (whole[False] | signed[False]) - (whole[True] | signed[True])  # held with it
    assert whole[True] <= whole[False] and len(demoted) + len(dropped) == 1


async def test_a_window_alone_in_a_graph_offers_no_tool_search_nothing_runs(
    harness: Harness,
) -> None:
    """``FitWindow`` given to ``create_agent`` without the rest of ``middleware()``: no
    ``HarnessTools`` runs the window's own ``tool_search``, and LangChain refuses a run whose
    middleware offers a tool nothing runs ("Middleware added tools that the agent doesn't know
    how to execute") — so it is not offered, and the run goes on as before."""
    model = ScriptedChatModel(turns=["found it"])
    tools = [lc(f"look_{n}") for n in range(60)]
    graph = create_agent(
        model, tools=tools, middleware=[FitWindow(4096)], checkpointer=RunCheckpointer()
    )
    done = await harness.wrap(graph, id="alone").run("look a up with look_3", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    told = model.seen[0][0].text
    assert ours.TOOL_SEARCH not in model.requests[0]["tools"] and ours.FIT_NOT_FOUND in told


async def test_middleware_on_create_agent_fits_with_its_window(harness: Harness) -> None:
    model = ScriptedChatModel(turns=["ok"])
    graph = create_agent(
        model,
        tools=[lc(f"t{n}") for n in range(60)],
        middleware=middleware(context_window=4096),
        checkpointer=RunCheckpointer(),
    )
    result = await harness.wrap(graph, id="fits").run("hello", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert len(model.requests[0]["tools"]) < 60


MEMORY = "\n".join(
    [
        "## Profile",
        "### standing",
        "- Answer in French.",
        "## Learned skills for this task",
        "- refund: lookup_order then refund_order (worked 90% of 10 runs)",
        "## Most relevant",
        "- [m2] 2026-01-02 u: the order o-7 was damaged",
        "## Memories",
        "- [m1] 2026-01-01 u: likes tea",
        "- [m2] (above)",
        "- [m3] 2026-01-03 u: never ship to the old address",
        "- [m4] 2026-01-04 u: " + "lived in Paris for a while " * 20,
        "- [m5] 2026-01-05 u: " + "talked about the weather at length " * 20,
    ]
)


def remembered(**settings: Any) -> ModelRequest[Any]:
    context = SystemMessage(MEMORY, id=ours.CONTEXT_MESSAGE_ID)
    return request([context, HumanMessage("refund o-7")], [], **settings)


async def test_memory_is_trimmed_last_its_lowest_ranked_items_first_never_rules_or_the_plan() -> (
    None
):
    given = remembered()
    whole = _size(given)
    fits_without_m5 = int((whole - 130) / 0.95)
    before = FITTED["memory"]
    out = await sent(FitWindow(fits_without_m5), given)
    text = out.messages[0].text
    assert "[m5]" not in text and "[m4]" in text  # the last first, only as far as needed
    assert FITTED["memory"] == before + 1
    unranked = "\n".join(
        line for line in MEMORY.split("\n") if not any(f"[m{n}]" in line for n in (1, 4, 5))
    )
    without = request(
        [SystemMessage(unranked, id=ours.CONTEXT_MESSAGE_ID), HumanMessage("refund o-7")],
        [],
    )
    out = await sent(FitWindow(int(_size(without) / 0.95) + 2), given)
    left = out.messages[0].text
    for kept in (
        "Answer in French.",
        "refund: lookup_order",
        "never ship",
        "[m2] 2026",
        "[m2] (above)",
    ):
        assert kept in left  # standing instructions, the plan, a rule, the best-ranked: kept
    assert not any(f"[m{n}]" in left for n in (1, 4, 5))
    least = int(_size(request([HumanMessage("refund o-7")], [])) / 0.95) + 5
    bare = (await sent(FitWindow(least), given)).messages[0].text  # every item that may go: gone
    assert not any(f"[m{n}]" in bare for n in (1, 2, 4, 5)) and "never ship" in bare
    pinned = SystemMessage("## Profile\n- Answer in French." * 40, id=ours.CONTEXT_MESSAGE_ID)
    only = request([pinned, HumanMessage("refund o-7")], [])
    assert (await sent(FitWindow(least), only)).messages[0] is pinned  # nothing it may drop


async def test_memory_stays_whole_when_a_summarization_after_it_makes_it_fit() -> None:
    older = [HumanMessage("earlier " * 400), AIMessage(content="ok " * 400)]
    context = SystemMessage(MEMORY, id=ours.CONTEXT_MESSAGE_ID)
    given = request([context, *older, HumanMessage("refund o-7")], [])
    window = int((_size(given) - 200) / 0.95)
    out = await sent(FitWindow(window, turns=False), given)
    assert out.messages[0].text == MEMORY  # the older turns are the summarization's to shrink
    assert len(out.messages) == len(given.messages)


class Named(ScriptedChatModel):
    """A scripted model with a name, as a provider's chat model has one."""

    model_name: str = ""


#: How model servers word the refusal of a request over their window, naming the window:
#: OpenAI's and vLLM's, Anthropic's, llama.cpp's, and a gateway's relay of one.
LIMIT_SAID = [
    "This model's maximum context length is {limit} tokens. However, you requested {size} tokens",
    "prompt is too long: {size} tokens > {limit} maximum",
    "the request exceeds the available context size ({limit} tokens), try increasing it",
    "context_length_exceeded: maximum context length is {limit} tokens, request ({size} tokens)",
]


@pytest.mark.parametrize("seed", range(24))
async def test_a_window_no_one_says_is_learned_from_the_servers_own_refusal(seed: int) -> None:
    """A provider whose model list names no window (a local server), a model the library has
    no profile of, and no ``context_window`` given: nothing was fitted, and the first request
    over the model's window ended the run with the server's refusal. The refusal names the
    window: it is the model's from then on — that request is fitted to it and sent again,
    and the model's later requests are fitted at once. A refusal that names no window is the
    call's, as before."""
    import random

    from trellis.contracts import ModelError

    rng = random.Random(seed)
    wording = LIMIT_SAID[seed % len(LIMIT_SAID)]
    tools = [lc(f"tool_{n}") for n in range(30)]
    turns = [
        m
        for n in range(rng.randrange(6, 40))
        for m in (HumanMessage(f"q{n} " * 60), AIMessage("a " * 60))
    ]
    given = request([*turns, HumanMessage("please refund order o-7")], tools)
    given = given.override(model=Named(turns=[], model_name=f"local-{seed}"))
    size = _size(given)
    limit = rng.randrange(size // 4, size - 10)  # the request is over the model's window
    seen: list[int] = []

    async def server(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(_size(r))
        if seen[-1] > limit:
            raise ModelError(wording.format(limit=limit, size=seen[-1]), source="langgraph")
        return ModelResponse(result=[AIMessage(content="ok")])

    fit = FitWindow(None)  # no one said the window
    assert fit._budget(given) is None
    await fit.awrap_model_call(given, server)
    assert seen[0] == size and seen[-1] <= int(limit * 0.95) and len(seen) == 2
    seen.clear()
    await fit.awrap_model_call(given, server)  # learned: fitted at once, no refusal
    assert len(seen) == 1 and seen[0] <= int(limit * 0.95)

    async def unsaid(r: ModelRequest[Any]) -> ModelResponse[Any]:
        raise ModelError("the request exceeds the available context size", source="langgraph")

    other = request([HumanMessage("hi")], []).override(
        model=Named(turns=[], model_name=f"unsaid-{seed}")
    )
    with pytest.raises(ModelError):
        await FitWindow(None).awrap_model_call(other, unsaid)
    # a model with no name: its call is fitted all the same, and nothing is kept of it
    nameless, seen[:] = request([*turns, HumanMessage("please refund order o-7")], tools), []
    await FitWindow(None).awrap_model_call(nameless, server)
    assert len(seen) == 2 and seen[-1] <= int(limit * 0.95)
    assert list(ours._LEARNED._data) == [f"local-{seed}"]
    ours._LEARNED._data.clear()


def test_the_tools_keep_the_order_they_were_first_offered_in() -> None:
    class Run:  # a run, as the order is kept per run
        pass

    hooks, run = ours.ModelHooks(), Run()
    a, b, c, d = (lc(n, "x.") for n in "abcd")

    def order(*tools: Any) -> list[str]:
        out = hooks._in_order(request([HumanMessage("hi")], list(tools)), run)  # type: ignore[arg-type]
        return [ours._named(t) for t in out.tools]

    assert order(c, a) == ["c", "a"]  # the first call's as given (HarnessTools orders them)
    assert order(d, a, c, b) == ["c", "a", "d", "b"]  # those offered later after them, as given
    assert order(b, a) == ["a", "b"]  # narrowed (a request over the window), its order kept
    assert order(c, b, a, d) == ["c", "a", "d", "b"]  # back in their places
    given = request([HumanMessage("hi")], [a])
    assert hooks._in_order(given, run) is given and hooks._in_order(given, None) is given  # type: ignore[arg-type]


async def test_a_request_the_server_refuses_as_too_large_is_fitted_by_its_count() -> None:
    from langchain_core.exceptions import ContextOverflowError

    from trellis.contracts import ModelError

    tools = [lc(f"tool_{n}") for n in range(30)]
    given = request([HumanMessage("please refund order o-7")], tools)
    window = int(_size(given) / 0.95) + 50  # fits by the estimate
    seen: list[ModelRequest[Any]] = []
    refusals = [
        ModelError(
            f"the model call failed (400): request ({_size(given) * 2} tokens) exceeds the "
            "available context size",
            source="langgraph",
        )
    ]

    async def handler(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(r)
        if refusals:
            raise refusals.pop()
        return ModelResponse(result=[AIMessage(content="ok")])

    fit, before = FitWindow(window), FITTED["refit"]
    model = Named(turns=[], model_name="counts-twice")  # a model with a name: it keeps a ratio
    given = given.override(model=model)
    await fit.awrap_model_call(given, handler)
    assert seen[0] is given and _size(seen[1]) <= int(window * 0.95) // 2  # the server's count
    assert FITTED["refit"] == before + 1 and ours._RATIOS.get("counts-twice")
    seen.clear()
    await fit.awrap_model_call(given, handler)  # that model's later calls: fitted at once
    assert len(seen) == 1 and len(seen[0].tools) < len(tools)
    ours._RATIOS._data.clear()

    async def refused(r: ModelRequest[Any]) -> ModelResponse[Any]:
        raise ContextOverflowError("prompt is too long")

    with pytest.raises(ContextOverflowError):  # once only: a second refusal is the call's
        await fit.awrap_model_call(given, refused)
    assert ours._RATIOS.get("counts-twice") is None  # no count said: nothing kept
    ours._RATIOS._data.clear()

    async def broken(r: ModelRequest[Any]) -> ModelResponse[Any]:
        raise ModelError("the model call failed (500): boom", source="langgraph")

    with pytest.raises(ModelError, match="boom"):  # anything else is not a refusal
        await fit.awrap_model_call(given, broken)


async def test_the_ratio_is_learned_from_what_replies_say_their_requests_were() -> None:
    from langchain_core.messages.ai import UsageMetadata

    ours._RATIOS._data.clear()
    tools = [lc(f"tool_{n}") for n in range(30)]
    given = request([HumanMessage("please refund order o-7")], tools)
    given = given.override(model=Named(turns=[], model_name="says-its-count"))
    counted = _size(given)
    window = int((counted - 40) / 0.95)  # over the window by the estimate
    seen: list[ModelRequest[Any]] = []
    said: list[int] = [int(counted * 0.5), int(counted * 0.9)]
    hooks = ours.ModelHooks()  # where the model is called: what it counted is learned there

    async def replied(r: ModelRequest[Any]) -> ModelResponse[Any]:
        usage = UsageMetadata(input_tokens=said.pop(0), output_tokens=1, total_tokens=1)
        return ModelResponse(result=[AIMessage(content="ok", usage_metadata=usage)])

    async def handler(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(r)
        return await hooks.awrap_model_call(r, replied)

    fit = FitWindow(window)
    await fit.awrap_model_call(given, handler)
    # nothing learned yet: fitted by the estimate (some tools by their signature alone)
    assert not all(ours._whole(t) for t in seen[0].tools)
    name = ours._model_name(given.model) or ""
    first = ours._RATIOS.get(name)
    assert first is not None and first >= ours.FIT_RATIOS[0]  # within the bounds
    await fit.awrap_model_call(given, handler)
    assert seen[1] is given  # fits by the model's own count: sent as it is
    assert ours._RATIOS.get(name) == pytest.approx(
        (first + 0.9 * counted / _size(seen[1])) / 2, 0.05
    )

    async def silent(r: ModelRequest[Any]) -> ModelResponse[Any]:
        return ModelResponse(result=[])

    before = ours._RATIOS.get(name)
    await fit.awrap_model_call(given, silent)  # a reply that says nothing teaches nothing
    assert ours._RATIOS.get(name) == before
    usage = UsageMetadata(input_tokens=counted * 2, output_tokens=1, total_tokens=1)
    ours._calibrated("", counted, AIMessage(content="ok", usage_metadata=usage))
    assert "" not in ours._RATIOS._data  # a model with no name: every such model would share it
    ours._RATIOS._data.clear()

    async def summarized(r: ModelRequest[Any]) -> ModelResponse[Any]:
        return await handler(r.override(tools=r.tools[:1]))  # a summarization after it

    said.append(_size(given.override(tools=tools[:1])))  # the model counts as estimated
    await FitWindow(window * 10).awrap_model_call(given, summarized)
    assert ours._RATIOS.get(name) == pytest.approx(1.0, 0.05)  # of the request it was sent


def test_the_longest_results_are_cut_first_and_only_as_far_as_needed() -> None:
    calls = [
        AIMessage(content="", tool_calls=[{"id": f"c{n}", "name": "a", "args": {}}]) for n in (1, 2)
    ]
    messages = [
        HumanMessage("go"),
        calls[0],
        ToolMessage("y" * 4_000, tool_call_id="c1"),
        calls[1],
        ToolMessage("x" * 40_000, tool_call_id="c2"),
    ]
    given = request(messages, [])
    out = ours._cut(given, _size(given) - 2_000)
    assert out.messages[2].text == "y" * 4_000  # the shorter one is left whole
    assert "characters cut to fit the window" in out.messages[4].text
    small = request([HumanMessage("go"), calls[0], ToolMessage("z" * 50, tool_call_id="c1")], [])
    assert ours._cut(small, 1) is small  # too short to cut


async def test_tools_dropped_to_fit_come_back_once_the_older_turns_are_left_out() -> None:
    """A long chat on a small window: the tools are narrowed (to none, past ``FIT_KEEP``) before
    the older turns are left out, and leaving them out frees the room; the tools that fit then
    are offered again — a request with no tool left the model nothing to fetch with (a 6,000-token
    window, Haiku: every turn after the fourth offered no tool, the model saying it had none)."""
    older = []
    for n in range(20):
        older += [HumanMessage(f"question {n}: {LONG}"), AIMessage(content=f"answer {n}: {LONG}")]
    messages = [*older, HumanMessage("How many footwear SKUs are priced above £100?")]
    tools = [lc(name) for name in ("sku_catalog", "sales_summary", "stock_level", "store_list")]
    out = await sent(FitWindow(3000), request(messages, tools))
    # the older turns left out, the oldest first: the newest that fit beside the tools stay
    # (questions and answers 8 to 19), and the turn before them (7) would not have fit too
    assert out.messages == [*older[16:], messages[-1]]
    assert _size(out) + count_tokens_approximately(older[14:16]) > int(3000 * 0.95)
    assert [t["function"]["name"] if isinstance(t, dict) else t.name for t in out.tools] == [
        "sku_catalog", "sales_summary", "stock_level", "store_list",
    ]  # fmt: skip
    assert _size(out) <= int(3000 * 0.95)


async def test_every_older_turn_comes_back_once_the_tools_past_the_kept_ones_are_narrowed() -> None:
    """An older turn that does not fit beside the kept tools' descriptions, with a latest turn
    that fills most of the window: the turn is left out while the tools are fitted beside the
    latest turn — the one past what fits offered by its signature — and the room that frees
    takes it back, whole. Every older turn comes back: none is left out that fits."""
    window = 640
    budget = int(window * FIT_SHARE)
    many = [lc(f"tool_{n}") for n in range(20)]
    older = [HumanMessage("hi"), AIMessage(content="ok")]
    question = HumanMessage("tool_3 please " + "x " * 100)
    given = request([*older, question], many)
    # beside the kept tools, compacted (the fitting's first two steps), the older turn is over
    kept = ours._narrowed(given, budget, None, least=ours.FIT_KEEP, given=many)
    compacted = kept.override(tools=[ours._compact(t) for t in kept.tools])
    assert len(compacted.tools) == ours.FIT_KEEP and _size(compacted) > budget
    before = FITTED["turns"]
    out = await sent(FitWindow(window), given)
    assert FITTED["turns"] == before + 1
    assert out.messages == [*older, question]  # every older turn back
    said = [(ours._named(t), ours._whole(t)) for t in out.tools]
    assert said == [*((f"tool_{n}", True) for n in range(7)), ("tool_7", False)]
    assert _size(out) <= budget


async def test_older_turns_are_left_out_before_the_tools_the_question_needs() -> None:
    """The tools a question needs, and the question, go after the older turns: a request over
    the window keeps the most relevant tools — :data:`FIT_KEEP` of them beside those it must
    keep (the run's used ones, the graph's own state tools) — and leaves the older turns out
    first (their calls and results; their questions and answers fit here). Before, the tools
    were narrowed to the must-keep ones alone to make room for older
    turns that were then left out too: on the ``deepagents`` adapter at 6,000 tokens the
    catalog questions had only Deep Agents' file tools, no catalog (0 of 12 answered)."""
    state = [lc(name, "Works on the agent's files.") for name in sorted(ours.STATE_TOOLS)]
    catalog = lc("sku_catalog", "The SKUs of a category with their prices.")
    others = [lc(f"tool_{n}", "Looks something up.") for n in range(12)]
    older = [
        HumanMessage("How many knitwear SKUs are priced above 100?"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "sku_catalog", "args": {}}]),
        ToolMessage("SKU-1,knitwear,120.00\n" * 400, tool_call_id="c1"),
        AIMessage(content="132 of them."),
    ]
    question = HumanMessage("How many outerwear SKUs are priced above 100?")
    tools = [*state, catalog, *others]
    given = request([*older, question], tools)
    room = request([question], [*state, catalog, *others[:8]])
    out = await sent(FitWindow(int((_size(room) + 100) / 0.95)), given)
    assert out.messages == [older[0], older[3], question]  # the older turn: its call left out
    names = {ours._named(t) for t in out.tools}
    assert "sku_catalog" in names and names >= ours.STATE_TOOLS
    assert len(names - ours.STATE_TOOLS) >= 8  # 8 at least, beside the ones it must keep


async def test_a_note_appended_for_the_call_is_not_the_question_the_latest_turn_starts_at() -> None:
    """At the step limit (or the budget) the call is told to answer now in a user message the
    harness appends to the request, not to the conversation: the latest turn still starts at
    the user's question. It started at the note, so a request over the window kept the note
    alone and the model answered "I made no tool calls" (the ``deepagents`` adapter at 6,000
    tokens, turn 11)."""
    from trellis.harness import budget

    older = [HumanMessage("first " * 2_000, id="h0"), AIMessage(content="ok", id="a0")]
    turn = [
        HumanMessage("How many outerwear SKUs?", id="h1"),
        AIMessage(content="", id="a1", tool_calls=[{"id": "c1", "name": "a", "args": {}}]),
        ToolMessage("120 of them", tool_call_id="c1", id="t1"),
    ]
    state = [*older, *turn]
    note = HumanMessage(budget.LIMIT.format(limit=12))
    given = request(state, [lc("a")]).override(messages=[*state, note])
    out = await sent(FitWindow(int((_size(given) - 1_000) / 0.95)), given)
    assert out.messages == [*turn, note]  # the older turn left out, the question kept


async def test_a_refusal_after_a_summarization_cuts_the_latest_turns_results() -> None:
    """With a summarization after it (Deep Agents'), the results are its to offload — but it
    keeps a ``read_file`` page whole, and on a small window that page and its summary did not
    fit (its own check refused the request, saying no size): fitted again, the latest turn's
    longest results are cut too, the older turns' left for the summary, every message where
    it was (the summary's cut point counts them)."""
    from langchain_core.exceptions import ContextOverflowError

    calls = [
        AIMessage(content="", tool_calls=[{"id": f"c{n}", "name": "a", "args": {}}]) for n in (1, 2)
    ]
    messages = [
        HumanMessage("the first question"),
        calls[0],
        ToolMessage("y" * 8_000, tool_call_id="c1"),
        AIMessage(content="its answer"),
        HumanMessage("the run's question"),
        calls[1],
        ToolMessage("x" * 8_000, tool_call_id="c2"),
    ]
    given = request(messages, [])
    seen: list[ModelRequest[Any]] = []

    async def handler(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(r)
        if len(seen) == 1:
            raise ContextOverflowError("Context remains above the input budget after compaction")
        return ModelResponse(result=[AIMessage(content="ok")])

    window = int((_size(ours._latest(given)) + 50) / 0.95)  # the latest turn alone fits
    await FitWindow(window, turns=False).awrap_model_call(given, handler)
    assert seen[0].messages == messages  # the results were the summarization's
    again = seen[1].messages
    assert len(again) == len(messages) and again[2].text == "y" * 8_000  # older: as they were
    assert "characters cut to fit the window" in again[6].text


async def test_with_a_summarization_after_it_the_turns_its_summary_replaced_are_not_counted() -> (
    None
):
    """Deep Agents' summarization keeps the turns it summarized in the graph's state and sends
    its summary in their place: ``FitWindow`` before it counts what the model is sent. Under the
    window by that count the request goes as it is, every description whole, however long the
    state's turns; over it, it is fitted by that count, every message still where it was (the
    summarization cuts at the index its summary names)."""
    from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
    from langchain_core.messages import add_notification_metadata

    older = [HumanMessage("an old question"), AIMessage("y" * 40_000)] * 2
    latest = [HumanMessage("the run's question")]
    messages = [*older, *latest]
    summary = add_notification_metadata(HumanMessage("SUMMARY"), source="summarization")
    event = {"cutoff_index": len(older), "summary_message": summary, "file_path": None}
    given = request(messages, [lc("a"), lc("b")])
    state: Any = {"messages": messages, SUMMARIZATION_EVENT_KEY: event}  # the graph's, as kept
    given = given.override(state=state)
    shown = _size(given.override(messages=[summary, *latest]))
    window = int((shown + 100) / FIT_SHARE)
    assert _size(given) > window  # the state's turns alone are over it
    assert await sent(FitWindow(window, turns=False), given) is given
    fitted = await sent(FitWindow(int((shown - 20) / FIT_SHARE), turns=False), given)
    assert fitted.messages == messages  # the summarization's to cut, at its index
    assert all(len(ours._described(t)) <= ours.FIT_DESCRIPTION for t in fitted.tools)


async def test_with_a_summarization_after_it_a_todo_list_its_summary_replaced_is_said() -> None:
    """The ``write_todos`` call that wrote the todo list, in the turns Deep Agents' summary
    replaced, is in the graph's state, not in what the model is sent: the list the state keeps
    is said at the start of the latest question, as when the call is left out to fit the
    window, every message still where it was. A call the summary kept is read there."""
    from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
    from langchain_core.messages import add_notification_metadata

    todos = [{"content": "check sunday tides", "status": "pending"}]
    call = {"id": "w1", "name": "write_todos", "args": {"todos": todos}}
    older = [
        HumanMessage("plan it"),
        AIMessage(content="", tool_calls=[call]),
        ToolMessage("Updated todo list", tool_call_id="w1"),
        AIMessage("planned"),
    ]
    messages = [*older, HumanMessage("what is pending?")]
    summary = add_notification_metadata(HumanMessage("SUMMARY"), source="summarization")
    event = {"cutoff_index": len(older), "summary_message": summary, "file_path": None}
    state: Any = {"messages": messages, "todos": todos, SUMMARIZATION_EVENT_KEY: event}
    given = request(messages, [lc("a")]).override(state=state)
    out = await sent(FitWindow(100_000, turns=False), given)
    said = ours.TODOS_SHOWN.format(todos="- [pending] check sunday tides")
    assert out.messages[-1].text == f"{said}\n\nwhat is pending?"  # the question set apart
    assert out.messages[:-1] == older  # the summarization's to cut, at its index
    kept: Any = {**state, SUMMARIZATION_EVENT_KEY: {**event, "cutoff_index": 1}}
    read = given.override(state=kept)  # the summary keeps the call
    assert await sent(FitWindow(100_000, turns=False), read) is read


def test_what_is_said_after_instructions_given_as_blocks_is_set_apart() -> None:
    """Instructions given as content blocks (Deep Agents' on an Anthropic model: its caching
    middleware marks them) keep their blocks; a line the harness says after them is one more,
    set apart as Deep Agents sets apart a block it adds — a provider joins the blocks as they
    are, so a bare one was glued to the line before it."""
    blocks: list[Any] = [{"type": "text", "text": "You help.", "cache_control": {"type": "x"}}]
    given = request([HumanMessage("q")], [lc("a")]).override(
        system_message=SystemMessage(content=blocks)
    )
    held = ours._held_said(given, ["a", "b"]).system_message
    assert held is not None and isinstance(held.content, list) and held.content[:1] == blocks
    line: Any = held.content[1]
    assert line["text"].startswith(f"\n\n{ours._HELD}"), held.content
    assert ours.after(blocks, "Said.") == [*blocks, {"type": "text", "text": "\n\nSaid."}]
    assert ours.after([], "Said.") == [{"type": "text", "text": "Said."}]
    assert ours.after("q", "Said.") == "q\n\nSaid."
    assert ours.after("", "Said.") == "Said."


def test_the_readers_of_a_kept_result_stay_offered_when_the_tools_are_narrowed() -> None:
    """A result the run keeps is previewed with the call that reads it (``query_result``,
    ``read_file``): narrowing the tools never drops those — a small window left the model a
    preview saying to call ``query_result`` and no ``query_result``, so it paged 250 rows with
    ``read_file`` and could not count them."""
    from trellis.harness.tools.query import QUERY_RESULT
    from trellis.harness.tools.results import READ_FILE

    tools = [lc(f"tool_{n}") for n in range(12)] + [lc(QUERY_RESULT), lc(READ_FILE)]
    given = request([HumanMessage("how many over 100?")], tools)
    kept: Any = {"messages": given.messages, "files": {f"{READ_PREFIX}/r1": {}}}  # Deep Agents'
    given = given.override(state=kept)
    out = ours._narrowed(given, 1, None, least=0, signed=0)
    assert {ours._named(t) for t in out.tools} == {QUERY_RESULT, READ_FILE}
    state: Any = {"messages": given.messages}
    bare = ours._narrowed(given.override(state=state), 1, None, least=0, signed=0)
    assert QUERY_RESULT not in {ours._named(t) for t in bare.tools}  # nothing kept to read
    # short of a refusal by the model's server, the tools ranked first stay by their signature
    floor = ours._narrowed(given, 1, None, least=0)
    whole = {ours._named(t) for t in floor.tools if ours._whole(t)}
    assert whole == {QUERY_RESULT, READ_FILE} and len(floor.tools) == 2 + 8  # the first 8


def test_a_providers_own_tool_stays_whole_when_the_tools_are_narrowed() -> None:
    """A provider's own tool (``provider_tools``: a ``dict`` with a type of its own) is the
    provider's definition, not a schema of ours to cut to a signature: it stays as given, and
    a function's schema given as a ``dict`` is narrowed as any tool."""
    search = {"type": "web_search_20250305", "name": "web_search", "max_uses": 2}
    schema = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}
    tools: list[Any] = [*(lc(f"tool_{n}") for n in range(12)), search, schema]
    out = ours._narrowed(request([HumanMessage("x")], tools), 1, None, least=0, signed=0)
    assert out.tools == [search]


def _calls(message: Any) -> list[Any]:
    return message.tool_calls if isinstance(message, AIMessage) else []


async def test_older_turns_lose_their_calls_and_results_before_their_questions_and_answers() -> (
    None
):
    """Older turns are left out in layers, as memory's window gives them: first their tool
    calls and results, the oldest turn's first and only as far as it must, each such turn then
    its question and answer; whole, the oldest first, only when those do not fit either. They went all at once:
    a long chat on a 6,000-token window lost the first turn's answer ("£985,471.57") with every
    other, where the questions and answers of all 13 turns were a few hundred tokens (the
    scripted ``deepagents`` run of ``advconv-05``, turn 13)."""
    older: list[Any] = []
    for n in range(6):
        call = {"id": f"c{n}", "name": "a", "args": {}}
        older += [
            HumanMessage(f"question {n}"),
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(f"row {n}\n" * 600, tool_call_id=f"c{n}"),
            AIMessage(content=f"answer {n}"),
        ]
    question = HumanMessage("and the first answer again?")
    given = request([*older, question], [lc("a")])
    spoken = [m for m in older if not isinstance(m, ToolMessage) and not _calls(m)]
    # room for every question and answer, and for three of the six results cut as far as they go
    window = int((_size(request([*spoken, question], [lc("a")])) + 250) / 0.95)
    out = await sent(FitWindow(window), given)
    assert _size(out) <= int(window * 0.95)
    said = [m.text for m in out.messages if not isinstance(m, ToolMessage) and not _calls(m)]
    assert said == [m.text for m in spoken] + [question.text]  # every question and answer
    results = [m.tool_call_id for m in out.messages if isinstance(m, ToolMessage)]
    calls = [c["id"] for m in out.messages for c in _calls(m)]
    assert results == calls == ["c3", "c4", "c5"]  # the oldest turns' first, as far as it must
    # the questions and answers do not fit either: the older turns whole, the oldest first
    tiny = int((_size(request([question], [])) + 20) / 0.95)
    out = await sent(FitWindow(tiny), request([*older, question], []))
    assert out.messages == [older[-4], older[-1], question]  # the newest that fits stays
    assert (await sent(FitWindow(tiny - 10), request([*older, question], []))).messages == [
        question
    ]  # none fits
    # a summarization after it has the older turns: none of their messages is taken out
    kept = await sent(FitWindow(window, turns=False), given)
    assert len(kept.messages) == len(given.messages)


# ------------------------------------------------------------------ a tool's provider fields
def test_a_tool_made_smaller_keeps_the_fields_its_provider_reads() -> None:
    """Fitting the window makes a tool's definition smaller — its description cut, then its
    signature alone. A tool carrying provider fields (LangChain's ``extras``: Anthropic's
    ``defer_loading``, a ``cache_control``) keeps them, read where the provider's own
    conversion reads them; a provider's own tool (a definition that is no function: web
    search) is sent as it is; any other tool is made smaller as before."""
    from langchain_anthropic.chat_models import convert_to_anthropic_tool

    def lookup(order: str) -> str:
        """Look an order up. A second sentence nobody needs."""
        return order

    extras = {"defer_loading": True, "cache_control": {"type": "ephemeral"}}
    given = StructuredTool.from_function(lookup, extras=extras)
    for smaller, said in (
        (ours._compact(given), "Look an order up."),
        (ours._signature(given), ours.FIT_SIGNATURE),
    ):
        sent: dict[str, Any] = dict(convert_to_anthropic_tool(smaller))
        assert (sent["defer_loading"], sent["cache_control"]) == (True, {"type": "ephemeral"})
        assert sent["description"] == said and list(sent["input_schema"]["properties"]) == ["order"]
    search = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}
    assert ours._compact(search) == search and ours._signature(search) == search
    plain = ours._compact(StructuredTool.from_function(lookup))
    assert isinstance(plain, dict) and plain["function"]["description"] == "Look an order up."


# -------------------------------------------------- a graph that summarizes its own history
def long_talk() -> list[Any]:
    """Three turns, each with a long answer: more than a small window holds, and nothing a
    clearing of tool results makes smaller."""
    said: list[Any] = []
    for asked in ("first", "second", "third"):
        said += [HumanMessage(asked), AIMessage(content=f"did {asked} " + "x" * 12_000)]
    return [*said, HumanMessage("and now?")]


@pytest.mark.parametrize("summarized", [True, False])
async def test_a_graphs_own_summarization_has_the_older_turns_and_fitting_only_guards_the_window(
    harness: Harness, summarized: bool
) -> None:
    """LangChain's ``SummarizationMiddleware`` beside ``middleware()``: the summarization
    runs once, as on its own, and fitting guards the window after it. Where what it kept is
    still more than the window, fitting leaves the turns it kept out, the oldest first — never the summary,
    which is what is left of the turns before them (it was left out too: the model was sent
    the question alone). Without it, fitting leaves the older turns out itself, as ever."""
    model, summarizer = ScriptedChatModel(turns=["answered"]), ScriptedChatModel(turns=["SUMMARY"])
    # what it keeps (the last two turns) is itself more than the window: the library's choice
    own = SummarizationMiddleware(model=summarizer, trigger=("messages", 6), keep=("messages", 5))
    stack = [*([own] if summarized else []), *middleware(context_window=6000)]
    graph = create_agent(model, tools=[], middleware=stack)
    events = [e async for e in harness.wrap(graph, id="talk").stream(long_talk(), user="u")]
    assert events[-1].data["result"] == "answered"
    sent = " ".join(m.text for m in model.seen[-1])
    if summarized:
        assert summarizer.turns == [] and "SUMMARY" in sent  # it ran, once
        # the summary stays, once, ahead of the question: only the turns after it are left out,
        # the oldest first, the newest that fits staying
        kept = [m.text for m in model.seen[-1]][1:]
        assert kept[0].endswith("SUMMARY") and kept[1:] == [m.text for m in long_talk()[4:]]
    else:
        fitted = [str(e.data) for e in events if e.data.get("code") == "context_fit"]
        assert "did second" not in sent and any("turns" in said for said in fitted)


# ------------------------------------------------------------------ one long turn
async def test_a_latest_turn_too_long_for_the_window_has_its_older_steps_said_in_a_line_each() -> (
    None
):
    """A turn of many small steps — 200 lookups, each a call and a short result — is over a
    small window by itself, and no earlier step fits it: no result is long enough to cut, no
    older turn is there to leave out. Its older steps are then left out, the oldest first and
    only as far as it must, each said in a line of its own (the call and the head of its
    result) in one note where they were, after the question; the latest steps stay whole, and
    the request fits. It was sent whole: ``ReAct(context_window=8000)`` sent ~19,000 tokens on
    the scenario suite's 200-step task (LR-02), where a real server refuses it and the run
    fails."""
    steps: list[Any] = []
    for n in range(200):
        call = {"id": f"call_{n:012d}", "name": "lookup", "args": {"key": f"k{n}"}}
        steps += [
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(f"value-of-k{n}", tool_call_id=f"call_{n:012d}"),
        ]
    question = HumanMessage("look up k0 to k199")
    given = request([question, *steps], [lc("lookup")])
    window = 8000
    assert _size(given) > window  # over the window by its steps alone
    out = await sent(FitWindow(window), given)
    assert _size(out) <= int(window * 0.95), _size(out)
    assert out.messages[0] is question
    note = out.messages[1]
    assert isinstance(note, HumanMessage) and not ours.typed(note)  # no question of the user's
    left = int(ours.STEPS_LEFT_COUNT.search(note.text)[1])  # type: ignore[index]
    lines = [line for line in note.text.splitlines() if line.startswith("- ")]
    assert len(lines) == left and 'lookup({"key":"k0"}) -> value-of-k0' in lines[0]
    kept = out.messages[2:]
    calls = [c["id"] for m in kept for c in _calls(m)]
    results = [m.tool_call_id for m in kept if isinstance(m, ToolMessage)]
    assert calls == results == [f"call_{n:012d}" for n in range(left, 200)]  # the latest, whole
    assert len(calls) >= ours.KEEP_STEPS
    assert FITTED["steps"] >= 1
    # a summarization after it has the turn: nothing of it is taken out
    kept_whole = await sent(FitWindow(window, turns=False), given)
    assert len(kept_whole.messages) == len(given.messages)


def test_a_note_of_older_steps_lists_what_fits_and_cuts_each_line() -> None:
    """The note's lines are each cut to a line (a long result's start, long arguments); when
    the lines alone do not fit, the earliest are not listed and the note says how many; a turn
    with no older step past the latest few, or no question, is left as it is."""
    steps: list[Any] = []
    for n in range(40):
        calls = [
            {"id": f"call_{n}_{k}", "name": "lookup", "args": {"key": "k" * 300}} for k in "ab"
        ]
        # the second call of each step has no result (the run ended before it came back)
        steps += [
            AIMessage(content="", tool_calls=calls),
            ToolMessage("r" * 500, tool_call_id=calls[0]["id"]),
        ]
    question = HumanMessage("look them all up")
    given = request([question, *steps], [])
    out = ours._steps_said(given, 2500)
    note = out.messages[1].text
    assert "the first" in note and "not listed" in note
    lines = [line for line in note.splitlines() if line.startswith("- ")]
    assert lines and all(len(line) <= 2 * ours.STEP_LINE + 20 for line in lines)
    assert lines[-1].endswith("-> ") and "…" in lines[-2]  # a call with no result, then a cut
    few = request([question, *steps[: 2 * ours.KEEP_STEPS]], [])
    assert ours._steps_said(few, 10) is few  # only the latest steps: nothing to leave out
    unasked = request([question, *steps], []).override(state={"messages": []})
    assert ours._steps_said(unasked, 10) is unasked  # no question of the user's in the state


async def test_a_fit_that_leaves_the_turns_to_a_summary_says_only_the_tools_were_narrowed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With a summarization after it no turn is left out: the step that then narrows the tools
    further is said as the tools' (it was said as ``turns``, read as turns the chat lost)."""
    older = [m for n in range(8) for m in (HumanMessage(f"q{n} " + LONG), AIMessage(LONG))]
    messages = [*older, HumanMessage("and now?")]
    given = request(messages, [lc(f"tool_{n}") for n in range(30)])
    window = int(_size(given.override(tools=[])) / FIT_SHARE)  # full with its turns alone
    with caplog.at_level(logging.INFO, logger="trellis.run"):
        fitted = await sent(FitWindow(window, turns=False), given)
    assert fitted.messages == messages and len(fitted.tools) < len(given.tools)
    [said] = [r.getMessage() for r in caplog.records if "made to fit" in r.getMessage()]
    assert said.endswith("tokens): tools, descriptions"), said
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="trellis.run"):
        left = await sent(FitWindow(window), given)
    assert len(left.messages) < len(messages)
    assert "turns" in caplog.text  # turns it did leave out are said
