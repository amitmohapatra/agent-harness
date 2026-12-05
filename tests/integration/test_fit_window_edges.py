"""``FitWindow`` at its edges: thousands of tools of generated names, a server that holds less
than the window given, a refusal that would teach a ratio no text has, tools that join a run
after it was narrowed, OpenAPI schemas nested deep, and tools the provider defers itself."""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.tools import StructuredTool

from tests.integration.test_fit_window import LIMIT_SAID, LONG, Named, lc, request, sent
from tests.unit.test_narrowing import Run
from trellis.contracts import ModelError
from trellis.harness import middleware as ours
from trellis.harness import runtime as runtime_module
from trellis.harness.middleware import FIT_SHARE, ContextTooLarge, FitWindow, _named, _size


@pytest.fixture(autouse=True)
def forgotten() -> Any:
    """What a model's server taught is kept by the model's name, for the process: none of it
    carries from one test to another."""
    ours._RATIOS._data.clear()
    ours._LEARNED._data.clear()
    yield
    ours._RATIOS._data.clear()
    ours._LEARNED._data.clear()


async def in_run(fit: FitWindow, given: ModelRequest[Any], run: Run) -> ModelRequest[Any]:
    token = runtime_module._current.set(run)  # type: ignore[arg-type]
    try:
        return await sent(fit, given)
    finally:
        runtime_module._current.reset(token)


def names(given: ModelRequest[Any]) -> list[str]:
    return [ours._named(t) for t in given.tools]


def held_line(given: ModelRequest[Any]) -> tuple[list[str], int]:
    """The tools the line after the instructions names, and how many more it counts."""
    told = given.system_message.text if given.system_message is not None else ""
    said = told.split(ours._HELD, 1)[1].split(": ", 1)[1]
    *named, last = said.split(", ")
    if last.startswith("and ") and last.endswith(" more"):
        return named, int(last.split()[1])
    return [*named, last], 0


# ------------------------------------------------------------------ thousands of tools
def operation(n: int) -> str:
    """An operation's name as an OpenAPI document's generator makes it: about 60 characters."""
    return f"get_api_v2_organizations_org_id_projects_project_id_record_{n:04d}"


async def test_thousands_of_tools_are_fitted_and_the_line_names_the_most_relevant_held() -> None:
    """2,000 operations of an OpenAPI document and 1,000 tools the question is about, at a
    32,000-token window: naming every held tool after the instructions took 33,000 tokens, more
    than the window, and the call failed as if the user's message alone were too long. The line
    takes a share of the window (:data:`FIT_HELD_SHARE`): the held tools the question is most
    about by name, the rest counted, and the tools offered take the room it leaves (reserving
    the whole line's size left 8 tools in 7% of the room). The instructions are what they
    were, not that line."""
    tools = [
        *(lc(operation(n), "Returns a record.") for n in range(2000)),
        *(lc(f"list_project_resources_{n}", "Lists the resources of a project.") for n in range(1000)),
    ]  # fmt: skip
    given = request([HumanMessage("list the resources of project p-1")], tools)
    fit = FitWindow(32_000)
    out = await sent(fit, given)
    budget = fit._budget(given)
    assert budget is not None and budget * 0.9 < _size(out) <= budget  # the room is used
    named, more = held_line(out)
    held = len(tools) - len(out.tools)
    assert held > 0 and len(named) + more == held and more > 0
    assert set(named).isdisjoint(names(out))
    assert all(name.startswith("list_project_resources_") for name in named)  # most relevant
    assert sum(len(name) + 2 for name in named) / 4 <= budget * ours.FIT_HELD_SHARE
    assert _size(ours._bare(out)) == _size(ours._bare(given))


# ------------------------------------------------------- what the model's server says
@pytest.mark.parametrize("wording", LIMIT_SAID)
async def test_a_server_naming_a_window_below_the_one_given_is_fitted_to_it_from_then_on(
    wording: str,
) -> None:
    """A window given and a profile's above the one the model's server holds (a route that
    serves the model with less than its profile says): the refusal names the server's window,
    and the request was sent again as it was — the same object, refused again, the run ended.
    It is fitted to the window the server named, and the model's later requests are fitted to
    it at once; a model with no name has its call fitted, nothing kept."""
    talk = [
        m
        for n in range(30)
        for m in (HumanMessage(f"q{n} " + "words " * 400), AIMessage(f"a{n} " + "facts " * 400))
    ]
    given = request([*talk, HumanMessage("and the first answer?")], [lc("a"), lc("b")])
    counted = _size(given)
    limit = int(counted * 0.8)
    seen: list[int] = []

    async def server(r: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(_size(r))
        if seen[-1] > limit:
            raise ModelError(wording.format(limit=limit, size=seen[-1]), source="langgraph")
        return ModelResponse(result=[AIMessage(content="ok")])

    model = Named(
        turns=[], model_name="served-smaller", profile={"max_input_tokens": int(counted * 1.5)}
    )
    fit = FitWindow(int(counted * 1.2))
    await fit.awrap_model_call(given.override(model=model), server)
    assert len(seen) == 2 and seen[1] <= int(limit * FIT_SHARE)
    assert seen[1] > int(limit * FIT_SHARE / 1.1)  # fitted to that window, no tighter
    seen.clear()
    await fit.awrap_model_call(given.override(model=model), server)  # fitted at once
    assert len(seen) == 1 and seen[0] <= int(limit * FIT_SHARE)
    seen.clear()
    await FitWindow(int(counted * 1.2)).awrap_model_call(given, server)  # no name
    assert len(seen) == 2 and seen[1] <= int(limit * FIT_SHARE)
    assert list(ours._LEARNED._data) == ["served-smaller"]


IMAGE = {"type": "image", "source_type": "base64", "data": "iVBORw0KGgo=", "mime_type": "image/png"}


async def test_a_ratio_a_refusal_teaches_stays_within_its_bounds_and_is_a_named_models() -> None:
    """The count gives an image 85 tokens; a provider counts a screenshot as some 1,600. A
    refusal of 40 of them taught a ratio of 18 for the model, for the process: an unrelated
    conversation of 9,000 tokens at a 47,500-token budget then lost 12 of its 17 messages.
    The call itself is fitted by its own count (40 screenshots are more than the window: said
    so); the model keeps a ratio within :data:`FIT_RATIOS`, and a model with no name none."""
    shots = HumanMessage(
        content=[
            {"type": "text", "text": "what changed across these screenshots?"},
            *([IMAGE] * 40),
        ]
    )
    model = Named(turns=[], model_name="sees-images")
    given = request([shots], [lc("click"), lc("type_text")])
    real = _size(given) + 40 * 1_600

    async def provider(r: ModelRequest[Any]) -> ModelResponse[Any]:
        if r.messages == given.messages:
            raise ModelError(f"prompt is too long: {real} tokens > 50000 maximum", source="x")
        return ModelResponse(result=[AIMessage(content="ok")])

    with pytest.raises(ContextTooLarge):
        await FitWindow(50_000).awrap_model_call(given.override(model=model), provider)
    assert ours._RATIOS.get("sees-images") == ours.FIT_RATIOS[1]
    talk = [
        m
        for n in range(8)
        for m in (HumanMessage(f"question {n}: " + "details " * 300), AIMessage("facts " * 300))
    ]
    later = request([*talk, HumanMessage("and the first answer?")], [lc("weather"), lc("news")])
    later = later.override(model=model)
    assert await sent(FitWindow(50_000), later) is later  # fits by any ratio it may hold
    ours._RATIOS._data.clear()
    with pytest.raises(ContextTooLarge):
        await FitWindow(50_000).awrap_model_call(given, provider)  # no name: nothing kept
    assert not ours._RATIOS._data


def wide(name: str, fields: int = 600) -> Any:
    """A tool whose arguments are many, none described: its signature is as large as it is."""
    schema = {
        "type": "object",
        "properties": {f"field_{n}": {"type": "string"} for n in range(fields)},
        "required": [],
    }
    return StructuredTool.from_function(
        func=lambda **_: "", name=name, description=f"{name}.", args_schema=schema
    )


async def test_a_request_sent_over_its_budget_knowingly_teaches_no_more_than_its_count() -> None:
    """The tools ranked first are offered by their signature whatever the room
    (:data:`FIT_KEEP`); signatures this large are over the window by themselves, and the server
    refuses each such request, saying its count — the estimate's, exactly. Each refusal
    raised the model's ratio by a tenth, as if the estimate were off (1.61 after five calls):
    a request sent over its budget knowingly says only what its count says."""
    tools = [wide(f"update_project_{k}") for k in range(12)]
    model = Named(turns=[], model_name="wide-tools")
    given = request([HumanMessage("update the project settings")], tools).override(model=model)
    fit, refused = FitWindow(16_000), 0

    async def server(r: ModelRequest[Any]) -> ModelResponse[Any]:
        nonlocal refused
        if _size(r) > 16_000:
            refused += 1
            raise ModelError(f"prompt is too long: {_size(r)} tokens > 16000 maximum", source="x")
        usage = UsageMetadata(input_tokens=_size(r), output_tokens=1, total_tokens=2)
        return ModelResponse(result=[AIMessage(content="ok", usage_metadata=usage)])

    for _ in range(5):
        await fit.awrap_model_call(given, server)
    assert refused == 5  # the floor is offered at every window size: the server decides
    assert ours._RATIOS.get("wide-tools") == pytest.approx(1.0)


# ------------------------------------------------------------- a run's later calls
TOOLS = [lc(f"tool_{n}") for n in range(40)]


def asked(result: str) -> list[Any]:
    call = AIMessage(content="", tool_calls=[{"id": "c1", "name": "tool_3", "args": {}}])
    return [HumanMessage("which order is late?"), call, ToolMessage(result, tool_call_id="c1")]


async def test_a_tool_that_joins_a_narrowed_run_is_ranked_as_any_other() -> None:
    """A tool the request did not have when an earlier call of the run was narrowed (``task``,
    which ``LongTaskTools`` adds once a task is long; a source ``agent.tools.use`` adds) was
    held for the rest of the run, as if that call had held it back, with room for it. The tools
    an earlier call held back stay held (the same set call after call); a new one is ranked."""
    run = Run(used={"tool_3"}, fitting=set())
    fit = FitWindow(3_000)
    first = await in_run(fit, request(asked("row\n" * 1_500), TOOLS), run)
    task = lc("task", "Asks a helper.")
    later = await in_run(fit, request(asked("[cleared]"), [*TOOLS, task]), run)
    assert len(first.tools) < len(TOOLS) and len(later.tools) < len(TOOLS) + 1
    assert "task" in names(later)
    assert set(names(later)) - {"task"} <= set(names(first))  # what it held stays held


async def test_a_call_that_fits_offers_every_tool_and_a_later_narrowing_starts_afresh() -> None:
    """Far over the window, then under it (a result cleared), then over it by less: the second
    call offered every tool, and the third still held all those the first held back — though
    the second had offered them, and there was room for some. A call that fits ends the run's
    narrowed set: the next narrowing is a first one."""
    run = Run(used={"tool_3"}, fitting=set())
    fit = FitWindow(int((_size(request(asked("[cleared]"), TOOLS)) + 300) / FIT_SHARE))
    first = await in_run(fit, request(asked("row\n" * 1_500), TOOLS), run)
    fits = request(asked("[cleared]"), TOOLS)
    assert len(first.tools) < len(TOOLS) and await in_run(fit, fits, run) is fits
    again = request(asked("row\n" * 1_000), TOOLS)
    third = await in_run(fit, again, run)
    fresh = await in_run(FitWindow(fit.window), again, Run(used={"tool_3"}, fitting=set()))
    assert len(first.tools) < len(third.tools) < len(TOOLS)
    assert names(third) == names(fresh)


# ------------------------------------------------------------------ what a tool is
LEAF = {"type": "string", "description": "A field as the API documents it, at length. " * 4}
NESTED = {
    "type": "object",
    "description": "The resource.",
    "properties": {
        "description": {"type": "string", "description": "An argument named description."},
        "body": {
            "type": "object",
            "description": "The body.",
            "properties": {
                "name": LEAF,
                "tags": {"type": "array", "description": "Its tags.", "items": LEAF},
            },
        },
        "either": {"anyOf": [LEAF, {"type": "integer", "description": "A number."}]},
        "extra": {"type": "object", "additionalProperties": LEAF},
        "thing": {"$ref": "#/$defs/Thing"},
    },
    "$defs": {"Thing": {"type": "object", "description": "A thing.", "properties": {"id": LEAF}}},
    "required": ["description"],
}
BARE = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "body": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
        },
        "either": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        "extra": {"type": "object", "additionalProperties": {"type": "string"}},
        "thing": {"$ref": "#/$defs/Thing"},
    },
    "$defs": {"Thing": {"type": "object", "properties": {"id": {"type": "string"}}}},
    "required": ["description"],
}  # fmt: skip
#: As LangChain makes a tool's arguments a definition: each ``$ref`` in its place.
INLINED = {
    "type": "object",
    "properties": {
        **BARE["properties"],
        "thing": {"type": "object", "properties": {"id": {"type": "string"}}},
    },
    "required": ["description"],
}


def test_a_signature_says_no_description_at_any_depth_and_keeps_every_argument() -> None:
    """An OpenAPI operation's arguments are objects of objects, each described: its "signature"
    (no description) was 13,354 tokens of 13,369, the descriptions below the first level kept,
    and eight of them were offered whatever the room. No description is said at any depth —
    of a property, an item, a choice, a definition — and every argument stays, one named
    ``description`` too."""
    tool = StructuredTool.from_function(
        func=lambda **_: "", name="update", description="Updates it. More.", args_schema=NESTED
    )
    for smaller, said in ((ours._compact(tool), "Updates it."), (ours._signature(tool), None)):
        assert isinstance(smaller, dict)
        function = smaller["function"]
        assert function["parameters"] == INLINED
        assert function["description"] == (said or ours.FIT_SIGNATURE)
    flat = {"name": "update", "description": "Updates it. More.", "input_schema": NESTED}
    compacted = ours._compact(flat)
    assert isinstance(compacted, dict) and compacted["input_schema"] == BARE  # Anthropic's form


def test_a_tool_in_anthropics_form_made_smaller_stays_in_it_with_its_fields() -> None:
    """A tool given as Anthropic defines one (``input_schema``) was made an OpenAI function
    when its description was cut, its ``cache_control`` and ``defer_loading`` dropped."""
    given = {
        "name": "lookup_order",
        "description": "Look an order up. More text.",
        "input_schema": {"type": "object", "properties": {"order": {"type": "string"}}},
        "cache_control": {"type": "ephemeral"},
    }
    smaller = ours._compact(given)
    assert smaller == {**given, "description": "Look an order up."}
    assert ours._signature(given) == {**given, "description": ours.FIT_SIGNATURE}
    assert ours._named(smaller) == "lookup_order" and given["description"].endswith("text.")


def deferred(name: str) -> Any:
    return StructuredTool.from_function(
        func=lambda query: query,
        name=name,
        description=f"{name}: {LONG}",
        extras={"defer_loading": True},
    )


SEARCH = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}


async def test_a_tool_the_provider_defers_is_neither_counted_nor_narrowed() -> None:
    """A tool marked ``defer_loading`` is known to the request and not loaded into the model's
    context until the provider's tool search surfaces it (Anthropic's tool search). Counted as
    if loaded, 300 of them were 41,000 tokens of a request the model is sent as 37, and 80 were
    held back — out of the provider's own search. They are not counted, and stay as they are,
    whatever the tools loaded beside them are made: fewer, then signatures."""
    crm = [deferred(f"crm_tool_{n}") for n in range(300)]
    given = request([HumanMessage("find the customer acme")], [SEARCH, *crm])
    assert await sent(FitWindow(32_000), given) is given
    loaded = [lc(f"tool_{n}") for n in range(60)]
    mixed = request([HumanMessage("find the customer acme")], [SEARCH, *crm, *loaded])
    fit = FitWindow(850)  # the eight kept whole are more than it holds
    out = await sent(fit, mixed)
    assert [t for t in out.tools if any(t is c for c in crm)] == crm  # each as it was
    kept = [t for t in out.tools if _named(t).startswith("tool_")]
    assert 0 < len(kept) < len(loaded)
    assert all(isinstance(t, dict) for t in kept)  # made signatures
    budget = fit._budget(mixed)
    assert budget is not None and _size(out) <= budget
    compacted = ours._compact(lc("lookup"))
    assert isinstance(compacted, dict)
    flat = {**compacted, "defer_loading": True}
    assert _size(request([], [flat])) == _size(request([], []))
