"""The window's own ``tool_search`` (``middleware.FINDER``): offered where a narrowing holds a
tool back and the run has no other, it finds the held tools by what they are for, and those it
names are offered from the next call, as memory's ``tool_search`` finds are."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from tests.unit.test_narrowing import Run, fitted, offered, situation
from trellis.contracts import ToolSpec
from trellis.harness import middleware as ours
from trellis.harness import runtime as runtime_module
from trellis.harness.clients.memory import TOOL_SEARCH
from trellis.harness.middleware import FINDER, FINDER_FOUND, FINDER_NONE, FIT_FINDS, FitWindow
from trellis.harness.tools.base import Tool

SHIP = "book_courier_pickup"


def lc(name: str, description: str, **args: str) -> StructuredTool:
    """A LangChain tool of ``description`` whose arguments are ``args``, each described."""
    properties = {a: {"type": "string", "description": d} for a, d in args.items()}
    schema = {"type": "object", "properties": properties}
    return StructuredTool(name=name, description=description, args_schema=schema, func=print)


def with_courier(count: int) -> tuple[ModelRequest[Any], Run]:
    """:func:`situation`'s request, and a tool the question names no word of, ranked last."""
    request, runtime, _ = situation(count, 0, 0)
    runtime.fitting = ()
    courier = lc(SHIP, "Books a courier to collect a parcel from an address.", address="Where.")
    return request.override(tools=[*request.tools, courier]), runtime


async def call(window: FitWindow, request: ModelRequest[Any], runtime: Run) -> ModelRequest[Any]:
    """What ``window`` sends of ``request`` in ``runtime``'s run (the same window call after
    call, as a graph's)."""
    seen: list[ModelRequest[Any]] = []

    async def handler(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(r)
        return ModelResponse(result=[AIMessage(content="ok")])

    token = runtime_module._current.set(runtime)  # type: ignore[arg-type]
    try:
        await window.awrap_model_call(request, handler)
    finally:
        runtime_module._current.reset(token)
    return seen[0]


async def found(runtime: Run, task: str) -> dict[str, Any]:
    """What the run's ``tool_search`` returns for ``task``, run as the bridge runs it."""
    finder = runtime.toolbox[TOOL_SEARCH]
    assert isinstance(finder, Tool)
    token = runtime_module._current.set(runtime)  # type: ignore[arg-type]
    try:
        return await finder.run({"task": task})  # type: ignore[no-any-return]
    finally:
        runtime_module._current.reset(token)


def line_of(request: ModelRequest[Any]) -> str:
    told = request.system_message.text if request.system_message is not None else ""
    return next((p for p in told.split("\n\n") if p.startswith(ours._HELD)), "")


async def test_a_held_tool_is_found_by_what_it_is_for_and_offered_from_the_next_call() -> None:
    request, runtime = with_courier(120)
    window = FitWindow(2_000, finder=True)
    first = await call(window, request, runtime)
    assert SHIP not in offered(first) and TOOL_SEARCH in offered(first)
    assert ours.FIT_FOUND in line_of(first)
    finder = runtime.toolbox[TOOL_SEARCH]
    assert isinstance(finder, Tool) and finder.spec == FINDER and finder.feature == "tool_finder"
    said = await found(runtime, "send a parcel by courier")
    assert said["said"] == FINDER_FOUND
    assert said["tools"][0] == {
        "name": SHIP,
        "description": "Books a courier to collect a parcel from an address.",
        "arguments": ["address"],
    }
    assert runtime.fitting[0] == SHIP
    again = await call(window, request, runtime)
    assert SHIP in offered(again) and TOOL_SEARCH in offered(again)
    await found(runtime, "send a parcel by courier")
    assert runtime.fitting.count(SHIP) == 1  # found again: named once


async def test_it_names_a_few_the_best_first_and_none_the_task_shares_no_term_with() -> None:
    tools = [lc(f"stock_{n}", "Looks up the stock of a store.", store="Which.") for n in range(9)]
    best = lc("stock_count", "Counts the stock on hand of a store, by its store id.", store="Id.")
    said = ours._found([*tools, best], "count the stock on hand")
    assert len(said) == FIT_FINDS and said[0]["name"] == "stock_count"
    assert ours._found([*tools, best], "zebra") == []
    assert ours._found([], "anything") == []


def test_the_providers_own_tools_are_the_providers_to_find() -> None:
    deferred = lc("parcel_rates", "Rates of a parcel by its weight.", weight="Grams.")
    deferred.extras = {"defer_loading": True}
    defined = {"type": "web_search_20250305", "name": "web_search"}
    function = {
        "type": "function",
        "function": {
            "name": "parcel_track",
            "description": "Tracks a parcel by its number. Any carrier.",
            "parameters": {"type": "object", "properties": {"number": {"type": "string"}}},
        },
    }
    anthropic = {"name": "parcel_label", "description": "Prints a parcel's label.",
                 "input_schema": {"type": "object", "properties": {"parcel": {}}}}  # fmt: skip
    bare = {"type": "function", "function": {"name": "parcel_weigh", "description": "Weighs."}}
    finder = FitWindow(1_000)._offered
    tools = [deferred, defined, function, anthropic, bare, finder]
    said = {f["name"]: f for f in ours._found(tools, "parcel web search tool")}
    assert set(said) == {"parcel_track", "parcel_label", "parcel_weigh"}
    assert said["parcel_track"]["description"] == "Tracks a parcel by its number."
    assert said["parcel_track"]["arguments"] == ["number"]
    assert (
        said["parcel_label"]["arguments"] == ["parcel"] and said["parcel_weigh"]["arguments"] == []
    )


def memorys(runtime: Run) -> None:
    """Memory's ``tool_search`` in the run's toolbox, not offered this call."""

    async def run(args: dict[str, Any]) -> Any:
        return {}

    spec = ToolSpec(name=TOOL_SEARCH, source="memory")
    runtime.toolbox[TOOL_SEARCH] = Tool(spec, run, feature="tool_search")


@pytest.mark.parametrize(
    "other", ["without-tool-search", "memorys", "held-at-a-stall", "a-window-alone"]
)
async def test_a_run_without_it_or_with_another_tool_search_is_offered_none(other: str) -> None:
    """Off for the run, memory's in its toolbox, held back at a stall, or a ``FitWindow`` built
    alone (no ``HarnessTools`` beside it runs one: LangChain refuses the run)."""
    request, runtime = with_courier(120)
    if other == "without-tool-search":
        runtime.without = {"tool_finder"}
    elif other == "memorys":
        memorys(runtime)
    elif other == "held-at-a-stall":
        runtime.offers = lambda name: name != TOOL_SEARCH  # type: ignore[method-assign]
    held = runtime.toolbox.get(TOOL_SEARCH)
    if other == "a-window-alone":
        out = await call(FitWindow(2_000), request, runtime)
    else:
        out = await fitted(2_000, request, runtime)
    assert TOOL_SEARCH not in offered(out) and ours.FIT_NOT_FOUND in line_of(out)
    assert runtime.toolbox.get(TOOL_SEARCH) is held


@pytest.mark.parametrize(("count", "window", "turn"), [(3, 8_000, 400_000), (40, 6_000, 0)])
async def test_a_narrowing_that_holds_nothing_back_is_as_without_it(
    count: int, window: int, turn: int
) -> None:
    """Every tool offered, whole or by its signature (beside the readers of a result cut): no
    ``tool_search`` added, none said."""
    request, runtime, _ = situation(count, turn, 0)
    runtime.fitting = ()
    out = await fitted(window, request, runtime)
    assert {ours._named(t) for t in request.tools} <= set(offered(out))
    assert TOOL_SEARCH not in offered(out) and TOOL_SEARCH not in runtime.toolbox
    assert not line_of(out)


def test_compacted_it_says_all_it_says_whole() -> None:
    """Its description is one sentence a narrowing does not cut (:data:`FIT_DESCRIPTION`)."""
    compact = ours._compact(FitWindow(1_000)._offered)
    assert ours._described(compact) == FINDER.description
    assert len(FINDER.description) <= ours.FIT_DESCRIPTION


def test_a_tool_whose_schema_names_no_arguments_takes_none() -> None:
    """An MCP tool that takes nothing (``{"type": "object"}``): ``BaseTool.args`` raises on
    it, which would end every search of the run."""
    bare = StructuredTool(
        name="ping_status", description="Says the service's status.", args_schema={"type": "object"},
        func=print,
    )  # fmt: skip
    assert ours._found([bare], "service status") == [
        {"name": "ping_status", "description": "Says the service's status.", "arguments": []}
    ]


def test_the_harness_tools_never_offer_it_themselves() -> None:
    """In the run's toolbox once a window held a tool back, it is the window's to offer: a
    sub-agent's ``HarnessTools`` (Deep Agents' ``task``, the same run) would offer it
    unasked."""
    finder = FitWindow(1_000, finder=True)._finder

    async def run(args: dict[str, Any]) -> Any:
        return args

    own = Tool(ToolSpec(name="lookup", description="Looks a thing up."), run)
    given = SimpleNamespace(toolbox={"lookup": own, TOOL_SEARCH: finder})
    assert set(ours.HarnessTools()._converted(given)) == {"lookup"}  # type: ignore[arg-type]


async def test_with_nothing_held_yet_it_finds_nothing() -> None:
    runtime = Run(set(), None)
    window = FitWindow(2_000, finder=True)
    runtime.toolbox[TOOL_SEARCH] = window._finder
    said = await found(runtime, "send a parcel")
    assert said == {"tools": [], "said": FINDER_NONE} and runtime.fitting == ()


async def test_a_question_in_another_language_is_searched_for_in_the_tools_own_words() -> None:
    """Past the window a tool is found by the words of its name and description: a question in
    Hindi shares none with an English catalog, so the tools it needs are held and, 2,000 of them
    in 24,000 tokens, not even named (the order a request's words give is a head start, never
    what decides a tool's reach). The model finds them with ``tool_search`` in the tools' own
    words, which its argument says, and so does a search in the user's words that found none."""
    request, runtime = with_courier(120)
    hindi = request.override(messages=[HumanMessage("इस पते से पार्सल उठाने के लिए कूरियर बुक करो")])
    window = FitWindow(2_000, finder=True)
    first = await call(window, hindi, runtime)
    assert SHIP not in offered(first) and TOOL_SEARCH in offered(first)
    schema = FINDER.input_schema
    assert schema is not None
    task = schema["properties"]["task"]["description"]
    assert "the words of the tools' own names and descriptions" in task
    none = await found(runtime, "कूरियर बुक करो")
    assert (
        none["tools"] == [] and "the words of the tools' own names and descriptions" in none["said"]
    )
    said = await found(runtime, "book a courier to collect a parcel")
    assert said["tools"][0]["name"] == SHIP and said["said"] == FINDER_FOUND
