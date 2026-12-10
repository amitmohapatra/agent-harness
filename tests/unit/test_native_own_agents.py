"""The harness's own agents stitched end to end, through the public API (``ReAct`` wrapped
and run, memory off, a scripted model): ``main`` (``ReAct`` on LangChain's ``create_agent``,
whose long-task tools ``automatic.py`` turns on) and ``deep`` (``ReAct`` on Deep Agents: a
backend given). What each test proves is said in its name; what other tests prove already is
cited in ``benchmark/cost/native_surface.py`` (``OWN_AGENTS``)."""

from __future__ import annotations

import collections
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pytest
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from tests.support.chat_model import ScriptedChatModel, _with_path
from tests.support.skills import SkillStore
from trellis import Harness, ReAct, Settings, ask_user, mcp, stdio, tool
from trellis.contracts import RunStatus
from trellis.harness.automatic import JournalBackend
from trellis.harness.skills import combine

SERVER: Final = str(Path(__file__).resolve().parents[1] / "support" / "mcp_server.py")
VARIANTS: Final = ("main", "deep")
#: The harness's helper tools every run of either variant is offered (rule B: no framework
#: tool does their job): the schedule tools, ``list_runs``.
HELPERS: Final = {"schedule_task", "list_schedules", "update_schedule", "cancel_schedule",
                  "list_runs"}  # fmt: skip
#: Deep Agents' own tools on the deep variant, from its first step.
DEEP: Final = {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute",
               "task", "write_todos"}  # fmt: skip
#: The harness's helpers a framework tool replaces (rule B): never offered on either variant,
#: whose shell is Deep Agents' ``execute`` and whose file reader is Deep Agents' ``read_file``.
REPLACED: Final = {"sandbox_exec", "sandbox_read", "sandbox_write"}


class Recording(ScriptedChatModel):
    """The scripted model, keeping each binding's whole tool schemas and filling the path of
    the last result kept (``chat_model.SAVED``) into a scripted call."""

    schemas: list[dict[str, dict[str, Any]]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        self.schemas.append(
            {f["function"]["name"]: f["function"] for f in map(convert_to_openai_tool, tools)}
        )
        return super().bind_tools(tools, **kw)

    def _generate(self, messages: list[BaseMessage], *a: Any, **kw: Any) -> Any:
        if self.turns and not isinstance(self.turns[0], str):
            self.turns[0] = _with_path(self.turns[0], messages)
        return super()._generate(messages, *a, **kw)


@tool(side_effects="read")
def stock(sku: str) -> int:
    """Units of a SKU in stock, in every warehouse."""
    return 7


#: Every sales row: 9,000 rows, past what a model is handed whole.
ROWS: Final = "sku,units\n" + "".join(f"a-{n},{n % 10}\n" for n in range(9000))


@tool(side_effects="read")
def rows() -> str:
    """Every sales row, as a CSV table."""
    return ROWS


@tool(side_effects="irreversible")
def retire(sku: str) -> str:
    """Retire a SKU for good."""
    return f"retired {sku}"


def _agent(variant: str, model: Any, **kw: Any) -> Any:
    if variant == "deep":
        kw["backend"] = JournalBackend()
    return ReAct("s", model, **kw)


async def _run(
    variant: str, turns: list[Any], *, runs: int = 1, hooks: Sequence[Any] = (), **kw: Any
) -> tuple[Any, list[Any]]:
    model = Recording(turns=turns)
    h = Harness(config=Settings(host_execution="allow"), memory=False, gateway=False)
    try:
        agent = h.wrap(_agent(variant, model, **kw), id=f"own-{variant}", hooks=list(hooks))
        done = [await agent.run("how many a?", user="u", thread="t") for _ in range(runs)]
    finally:
        await h.aclose()
    return model, done


def _offered(model: Any) -> list[list[str]]:
    return [list(r.get("tools") or ()) for r in model.requests]


def _once(model: Any) -> None:
    for names in _offered(model):
        twice = [n for n, c in collections.Counter(names).items() if c > 1]
        assert not twice, twice


# --------------------------------------------------------------------------- 1. tools
@pytest.mark.parametrize("variant", VARIANTS)
async def test_a_teams_tools_its_mcp_tools_and_the_helpers_reach_the_model_once_each(
    variant: str,
) -> None:
    server = mcp(stdio(sys.executable, SERVER), name="notes")
    model, [done] = await _run(variant, ["done"], tools=[stock, server])
    assert done.status is RunStatus.SUCCESS, done.error
    _once(model)
    [names] = _offered(model)
    served = {n for n in names if n.startswith("notes-")}
    assert served == {f"notes-{t}" for t in ("read_note", "add_note", "delete_note",
                                             "served_calls", "whoami", "fail", "crash")}  # fmt: skip
    # no ``execute``: a test's agents get no shell by themselves (``tests/conftest.py``
    # ``no_code_sandbox_here``; the shell given by default: ``test_code_default.py``)
    own = DEEP - {"execute"} if variant == "deep" else set()
    # exactly these: a framework's own planning is offered once, never beside a second one
    assert set(names) == {"stock", *served, *HELPERS, *own}, set(names)
    assert not set(names) & (REPLACED | {"query_result", "tool_search", "ask_user"})
    # each with its own schema, as declared
    schema = model.schemas[0]
    declared = convert_to_openai_tool(stock)["function"]
    assert schema["stock"]["description"] == declared["description"]
    assert schema["stock"]["parameters"]["properties"] == declared["parameters"]["properties"]
    assert schema["notes-read_note"]["parameters"]["required"] == ["path"]
    assert schema["notes-add_note"]["description"] == "Add a note."


@pytest.mark.parametrize("variant", VARIANTS)
async def test_a_large_result_is_kept_its_readers_offered_once_paged_and_queried(
    variant: str,
) -> None:
    """Past what a model is handed whole, the result is kept: one ``read_file`` (the harness's
    on ``main``, Deep Agents' own on ``deep``) pages it, ``query_result`` counts all its rows."""
    from tests.support.chat_model import SAVED

    turns = [("rows", {}),
             ("read_file", {"file_path": SAVED, "offset": 0, "limit": 5}),
             ("query_result", {"file_path": SAVED, "sql": "select count(*) from result"}),
             "9000 rows"]  # fmt: skip
    model, [done] = await _run(variant, turns, tools=[rows])
    assert done.status is RunStatus.SUCCESS and done.answer == "9000 rows", done.error
    _once(model)
    first, *after = _offered(model)
    assert "query_result" not in first
    assert all({"read_file", "query_result"} <= set(n) for n in after)
    page, counted = [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)][1:]
    assert "a-0,0" in page and "a-8999" not in page
    assert "9000" in counted


@pytest.mark.parametrize("variant", VARIANTS)
async def test_ask_user_pauses_the_run_and_its_answer_resumes_it(variant: str) -> None:
    model = Recording(turns=[("ask_user", {"question": "Which SKU?"}), "you said a-7"])
    h = Harness(config=Settings(host_execution="allow"), memory=False, gateway=False)
    try:
        agent = h.wrap(_agent(variant, model, tools=[ask_user()]), id=f"ask-{variant}")
        paused = await agent.run("count", user="u", thread="t")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="a-7",
                                  reviewer="u")  # fmt: skip
    finally:
        await h.aclose()
    assert done.status is RunStatus.SUCCESS and done.answer == "you said a-7"
    _once(model)
    [answered] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert "a-7" in str(answered.content)


# --------------------------------------------------------------------------- 2. skills
def _skills() -> Any:
    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL.",
              files={"rules.md": "No SELECT *."})  # fmt: skip
    return combine(store)


@pytest.mark.parametrize("variant", VARIANTS)
async def test_skills_are_listed_once_loaded_with_their_files_and_a_plain_question_loads_none(
    variant: str,
) -> None:
    """Both variants list skills with the harness's ``list_skills`` and ``load_skill`` (react.py
    ``ReAct(skills=)``; Deep Agents' own ``SkillsMiddleware`` is not used): the listing once,
    in the instructions; each tool once on every call."""
    plain, [said] = await _run(variant, ["no skill needed"], tools=[stock], skills=_skills())
    assert said.answer == "no skill needed"
    loads = [("load_skill", {"name": "sql-review"}),
             ("load_skill", {"name": "sql-review", "path": "rules.md"}), "done"]  # fmt: skip
    loaded, [done] = await _run(variant, loads, tools=[stock], skills=_skills())
    assert done.status is RunStatus.SUCCESS, done.error
    for model in (plain, loaded):
        _once(model)
        assert all(n.count("load_skill") == n.count("list_skills") == 1 for n in _offered(model))
        [system] = [m for m in model.seen[0] if m.type == "system"]
        assert str(system.content).count("Reviews SQL.") == 1
    skill, file = [str(m.content) for m in loaded.seen[-1] if isinstance(m, ToolMessage)]
    assert "Check every JOIN." in skill and file == "No SELECT *."


# --------------------------------------------------------------------------- 3. FitWindow
def _many(count: int) -> list[Any]:
    def one(n: int) -> Any:
        def op(sku: str) -> int:
            return n

        op.__name__ = f"op_{n}"
        op.__doc__ = f"Operation {n} on a SKU: " + "the details of what it does " * 6
        return tool(side_effects="read")(op)

    return [one(n) for n in range(count)]


@pytest.mark.parametrize("variant", VARIANTS)
async def test_a_narrowed_window_offers_tool_search_and_the_tool_found_is_called_next(
    variant: str,
) -> None:
    """300 tools on a 16,000-token window: narrowed, ``tool_search`` offered once; a held tool
    it finds is offered on the next call, and its call runs (memory off)."""
    model, [done] = await _run(variant, [("tool_search", {"task": "operation 287 on a SKU"}),
                                         ("op_287", {"sku": "a"}), "287"],
                               tools=_many(300), context_window=16_000)  # fmt: skip
    assert done.status is RunStatus.SUCCESS and done.answer == "287", done.error
    _once(model)
    first, found, _ = _offered(model)
    assert "tool_search" in first and "op_287" not in first and len(first) < 300
    assert "op_287" in found
    result = [m for m in model.seen[-1] if isinstance(m, ToolMessage)][-1]
    assert str(result.content) == "287"


# --------------------------------------------------------------------------- 4. Deep Agents
async def test_the_deep_variants_task_helper_is_a_child_run_whose_irreversible_call_is_approved() -> (
    None
):
    """``task``'s general-purpose helper: a child run; its call of an irreversible tool waits
    for a person like any (governance inside a sub-agent), then runs once; the helper is offered
    the tools once and no ``task`` of its own."""
    turns = [("task", {"description": "retire a-1", "subagent_type": "general-purpose"}),
             ("retire", {"sku": "a-1"}), "retired", "a-1 is retired"]  # fmt: skip
    model = Recording(turns=turns)
    h = Harness(config=Settings(host_execution="allow"), memory=False, gateway=False)
    try:
        agent = h.wrap(_agent("deep", model, tools=[retire]), id="deep-task")
        paused = await agent.run("retire a-1", user="u", thread="t")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
        kids = [r async for r in h.runs.iterate(parent_run_id=paused.run_id)]
    finally:
        await h.aclose()
    assert done.status is RunStatus.SUCCESS and done.answer == "a-1 is retired", done.error
    assert [k.status for k in kids] == [RunStatus.SUCCESS]
    _once(model)
    helper = _offered(model)[1]
    assert "retire" in helper and "task" not in helper


# --------------------------------------------------------------------------- 5. context
@pytest.mark.parametrize("variant", VARIANTS)
async def test_the_instructions_are_one_system_message_the_same_every_turn(variant: str) -> None:
    """Two turns of one conversation: one system message, the same on both; the second turn's
    request holds the first turn's messages and only the new question after them."""
    model, done = await _run(variant, ["one", "two"], runs=2, tools=[stock])
    assert [d.answer for d in done] == ["one", "two"]
    first, second = model.seen
    systems = [[m for m in seen if m.type == "system"] for seen in (first, second)]
    assert [len(s) for s in systems] == [1, 1] and systems[0][0].content == systems[1][0].content
    assert len(second) == len(first) + 2
    assert [m.type for m in second[len(first) :]] == ["ai", "human"]


@pytest.mark.parametrize("variant", VARIANTS)
async def test_the_step_limit_is_max_steps_model_calls_on_either_variant(variant: str) -> None:
    """``max_steps`` (the benchmark's ``--max-steps``, every arm's): told the limit, the model
    gets one call more without tools; still calling one, the run says it stopped."""
    turns: list[Any] = [("stock", {"sku": f"s{n}"}) for n in range(5)]
    model, [done] = await _run(variant, turns, tools=[stock], max_steps=3)
    assert done.error is not None and "the step limit (3) was reached" in done.error.message
    assert len(model.requests) == 4


# --------------------------------------------------------------------------- automatic
@tool(side_effects="read")
def report() -> str:
    """The whole stock report, every line of it."""
    return "stock report line. " * 3_600  # past half of the smallest window with room


async def test_the_automatic_long_task_tools_join_once_each_and_the_instructions_stay() -> None:
    """``main`` once its conversation outgrows half the window (``automatic.long_task``): the
    long-task tools join the request once each, beside the tools it had, and the instructions
    are the ones it started with (``test_react_long_tasks.py`` proves when they join)."""
    from trellis.harness.automatic import MIN_WINDOW, SCRATCH, TASK, TODOS

    model, [done] = await _run("main", [("report", {}), ("stock", {"sku": "a"}), "7"],
                               tools=[stock, report], context_window=MIN_WINDOW)  # fmt: skip
    assert done.status is RunStatus.SUCCESS and done.answer == "7", done.error
    _once(model)
    before, after, _ = _offered(model)
    # none is offered twice (``_once``), none of the tools it had is lost, the long-task tools
    # all join (its ``read_file`` it had: the harness's reader of a kept result), and the
    # instructions do not change
    assert set(before) <= set(after), set(before) - set(after)
    assert set(after) - set(before) == {TODOS, TASK, *SCRATCH}, set(after) - set(before)
    assert model.seen[1][0].content == model.seen[0][0].content
