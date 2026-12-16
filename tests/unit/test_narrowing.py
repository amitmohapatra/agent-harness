"""Whatever the window, a tool the task needs is offered when the model reaches for it, and a
tool held back can be found: ``FitWindow``'s narrowing over generated situations — any number
of tools, the chosen ones at any position, any window, a latest turn of any size."""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from tests.support.chat_model import ScriptedChatModel
from trellis.harness import middleware as ours
from trellis.harness import runtime as runtime_module
from trellis.harness.clients.memory import TOOL_SEARCH
from trellis.harness.journal import Journal
from trellis.harness.middleware import FitWindow

COUNTS = (3, 9, 18, 40, 120)
WINDOWS = (2_000, 6_000, 8_000, 16_000, 64_000)
#: The latest turn's own steps, in characters: none, some, and more than any window here.
TURNS = (0, 6_000, 400_000)


class Run:
    """What the narrowing reads of a run: the tools it used and those the hints say fit."""

    def __init__(self, used: set[str], fitting: set[str] | None) -> None:
        self.used, self.fitting = used, tuple(sorted(fitting or ()))
        self.events = SimpleNamespace(warning=lambda *said: None)
        self.replay = SimpleNamespace(journal=Journal())  # what a run keeps, as every run
        self.earlier_results: dict[str, str] = {}
        self.toolbox: dict[str, object] = {}  # the run's own tools: none runs code
        self.native: dict[str, object] = {}
        self.without: set[str] = set()  # the parts it is without (``Runtime.uses``)

    def uses(self, feature: str) -> bool:
        return feature not in self.without

    def offers(self, name: str) -> bool:
        return True


def made(name: str, rng: random.Random) -> Any:
    def run(key: str, limit: int = 10) -> str:
        return key

    words = " ".join(rng.choice(("stock", "price", "store", "order", "audit")) for _ in range(40))
    return StructuredTool.from_function(func=run, name=name, description=f"Looks up {words}.")


def situation(count: int, turn: int, seed: int) -> tuple[ModelRequest[Any], Run, set[str]]:
    """A request with ``count`` tools, a few of them chosen for the task (the hints'), a few
    used by the run, at random positions, and a latest turn of ``turn`` characters of the
    model's own steps (what it wrote, and results too short to cut)."""
    rng = random.Random(f"{count}-{turn}-{seed}")
    names = [f"tool_{n}" for n in range(count)]
    chosen = set(rng.sample(names, k=min(3, count)))
    used = set(rng.sample(names, k=min(2, count)))
    messages: list[Any] = [HumanMessage("Which order is late, and by how many days?")]
    for step in range(turn // 1_500):  # the model's own steps: nothing in them is cut shorter
        call = {"id": f"c{step}", "name": sorted(used)[0], "args": {}}
        messages += [
            AIMessage(content="thinking it over " * 60, tool_calls=[call]),
            ToolMessage("row,value\n" * 50, tool_call_id=f"c{step}"),
        ]
    request = ModelRequest(
        model=ScriptedChatModel(turns=[]),
        messages=messages,
        system_message=SystemMessage(content="You help."),
        tools=[made(name, rng) for name in names],
        tool_choice=None,
        response_format=None,
        state={"messages": messages},
        runtime=None,  # type: ignore[arg-type]
        model_settings={},
    )
    return request, Run(used, chosen), chosen | used


async def fitted(window: int, request: ModelRequest[Any], runtime: Run) -> ModelRequest[Any]:
    seen: list[ModelRequest[Any]] = []

    async def handler(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(r)
        return ModelResponse(result=[AIMessage(content="ok")])

    token = runtime_module._current.set(runtime)  # type: ignore[arg-type]
    try:
        # as ``ReAct`` and ``middleware()`` build it: its own tool_search where it holds tools back
        await FitWindow(window, finder=True).awrap_model_call(request, handler)
    finally:
        runtime_module._current.reset(token)
    return seen[0]


def offered(request: ModelRequest[Any]) -> dict[str, Any]:
    return {ours._named(t): t for t in request.tools}


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("count", COUNTS)
async def test_a_tool_the_task_chose_is_offered_at_any_window(
    count: int, window: int, turn: int, seed: int
) -> None:
    """The tools the run used and those the hints chose are in every request, whatever the
    window, the number of tools, their position among them, or the size of the latest turn."""
    request, runtime, chosen = situation(count, turn, seed)
    sent = offered(await fitted(window, request, runtime))
    assert chosen <= set(sent), (sorted(chosen - set(sent)), len(sent))


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("count", COUNTS)
async def test_a_tool_held_back_is_named_and_can_be_found(
    count: int, window: int, turn: int, seed: int
) -> None:
    """A tool the request no longer offers is never dropped in silence: the instructions name
    them, the most relevant first as far as :data:`FIT_HELD_SHARE` of the budget, count the
    rest, and say what finds one."""
    request, runtime, _ = situation(count, turn, seed)
    request = request.override(tools=[*request.tools, made(TOOL_SEARCH, random.Random(seed))])
    out = await fitted(window, request, runtime)
    sent = offered(out)
    held = {ours._named(t) for t in request.tools} - set(sent)
    told = out.system_message.text if out.system_message is not None else ""
    if not held:
        assert ours._HELD not in told  # nothing held: nothing said
        return
    assert TOOL_SEARCH in sent  # what finds a held tool is never held itself
    line = next(part for part in told.split("\n\n") if part.startswith(ours._HELD))
    *named, last = line.split(": ")[1].split(", ")
    more = ours.FIT_HELD_MORE.format(count=len(held) - len(named))
    if last != more:  # every one named
        named, more = [*named, last], ""
    assert set(named) <= held and len(set(named)) == len(named)
    assert set(named) == held or (
        more and sum(len(n) + 2 for n in named) / 4 <= window * 0.95 * ours.FIT_HELD_SHARE
    )
    assert ours.FIT_FOUND in line


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("count", COUNTS)
async def test_the_tools_ranked_first_stay_callable_when_the_latest_turn_fills_the_window(
    count: int, window: int
) -> None:
    """With nothing chosen for the task (no hints) and a latest turn that alone fills the
    window, the tools ranked first are still offered — by their signature, the name and the
    arguments a call takes — and the run's used ones as they were: the model reaches for a
    tool it has not called yet and it is there (``long-multi-02`` at 8k: three of three runs
    said "none of my tools hold supplier delivery data" of a tool dropped a step before)."""
    request, runtime, _ = situation(count, TURNS[-1], 0)
    runtime.fitting = ()
    used = runtime.used
    sent = offered(await fitted(window, request, runtime))
    assert used <= set(sent)
    # the generated tools (those it must keep besides — ``read_file`` — may be compacted)
    beside = [n for n in sent if n not in used and n.removeprefix("tool_").isdigit()]
    assert len(beside) >= min(ours.FIT_KEEP, count - len(used))
    for name in beside[: ours.FIT_KEEP]:
        function = sent[name]["function"] if isinstance(sent[name], dict) else None
        assert function is None or set(function["parameters"]["properties"]) == {"key", "limit"}


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("window", WINDOWS[1:])
@pytest.mark.parametrize("count", COUNTS)
async def test_a_question_with_any_number_of_tools_fits_with_what_is_said_of_the_held_ones(
    count: int, window: int, seed: int
) -> None:
    """The line naming the held tools is part of what must fit: its room is set aside."""
    request, runtime, _ = situation(count, 0, seed)
    out = await fitted(window, request, runtime)
    assert ours._size(out) <= int(window * 0.95)


def test_a_signature_is_a_tools_name_and_arguments() -> None:
    tool = made("supplier_info", random.Random(0))
    bare = ours._signature(tool)
    assert isinstance(bare, dict)  # no provider fields of its own: a plain definition
    function = bare["function"]
    assert function["name"] == "supplier_info" and function["description"] == ours.FIT_SIGNATURE
    assert function["parameters"]["properties"] == {
        "key": {"type": "string"},
        "limit": {"type": "integer", "default": 10},
    }
    assert function["parameters"]["required"] == ["key"]
    assert ours._signature(bare) == bare  # a signature already


async def test_a_large_tool_it_must_keep_does_not_crowd_out_the_tools_of_the_task() -> None:
    """A tool it must keep — ``write_todos``, a state tool, its description 1,100 tokens — is
    kept whole only where the others still fit beside it, else by its first sentence: at 8,000
    tokens Haiku was held back the sales tools the question needed (and said so) to keep
    ``write_todos`` whole, which the descriptions step then cut anyway."""
    from langchain.agents.middleware import TodoListMiddleware

    request, runtime, _ = situation(40, 0, 0)
    runtime.fitting = ()
    assert len(offered(await fitted(6_000, request, runtime))) == 40  # all of them fit
    todos = TodoListMiddleware().tools[0]
    request = request.override(tools=[todos, *request.tools])
    sent = offered(await fitted(6_000, request, runtime))
    assert set(sent) == {ours._named(t) for t in request.tools}  # nothing held back for it
    assert ours._described(sent["write_todos"]) == ours._described(ours._compact(todos))


def shop(count: int) -> ModelRequest[Any]:
    """A question about one tool among ``count`` that share only its everyday words with it."""

    def run(item: str, page: int = 1) -> str:
        return item

    tools: list[Any] = [
        StructuredTool.from_function(
            func=run,
            name=f"shop_page_{n:02d}",
            description="Lists the items of the shop in the order the account of the user keeps "
            "them, a page of the results at a time.",
        )
        for n in range(count)
    ]
    tools.append(
        StructuredTool.from_function(
            func=run, name="count_stock", description="Counts units on hand."
        )
    )
    asked: list[Any] = [HumanMessage("How many units of the blue lamp are on hand in the shop?")]
    return ModelRequest(
        model=ScriptedChatModel(turns=[]),
        messages=asked,
        system_message=SystemMessage(content="You help."),
        tools=tools,
        tool_choice=None,
        response_format=None,
        state={"messages": asked},
        runtime=None,  # type: ignore[arg-type]
        model_settings={},
    )


@pytest.mark.parametrize("window", (2_000, 3_000))
async def test_the_tool_a_question_is_about_is_ranked_first_not_those_sharing_its_common_words(
    window: int,
) -> None:
    """Nothing chosen for the task, nothing used: the tools are ranked by what the question
    says (BM25: a term fewer tools hold counts more, a long description no more for its length).
    By the words a tool shares with it, each everyday one counting as much as the rarest, the
    shop's sixty listings ("the", "of", "in", "shop": four words) came before the one tool that
    counts units on hand (three), and the window held it back."""
    request = shop(60)
    out = await fitted(window, request, Run(used=set(), fitting=set()))
    sent = offered(out)
    assert len(sent) < len(request.tools)  # the window holds tools back
    assert "count_stock" in sent and ours._described(sent["count_stock"]) == "Counts units on hand."


def test_a_word_joined_by_underscores_is_its_words() -> None:
    """A question naming ``stock_level`` asks for the words of ``stock level``, as a tool's
    name is read — a term across the ``_`` matched nothing."""
    from trellis.harness import skills

    assert skills._terms("stock_level") == skills._terms("stock level")
    assert skills._terms("list-project_resources") == skills._terms("list project resources")


@pytest.mark.parametrize("offered", [False, True])
def test_the_window_counts_what_the_run_is_told_of_schedules_and_reads_no_more_of_the_run(
    offered: bool,
) -> None:
    """What a run offered a schedule tool is told of schedules after its instructions
    (``schedules.told``, added after the window is fitted) is counted with the request; a run
    offered none adds nothing. The fitting reads the run's tools (and its limits, where it is
    offered a schedule tool) — not when it started nor its user's zone."""
    from langchain_core.messages.utils import count_tokens_approximately

    from trellis.harness import schedules

    request, run, _ = situation(3, 0, 0)
    if offered:
        run.toolbox = {"schedule_task": object()}
        run.schedule_limits = None  # type: ignore[attr-defined]
    told = schedules.told(run)  # type: ignore[arg-type]
    extra = count_tokens_approximately([SystemMessage(content=told)]) if told else 0
    token = runtime_module._current.set(run)  # type: ignore[arg-type]
    try:
        _, counted = FitWindow(64_000)._within(request, 64_000)
    finally:
        runtime_module._current.reset(token)
    assert (told is not None) is offered
    assert counted == ours._size(request) + extra
