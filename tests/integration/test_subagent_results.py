"""A sub-agent's kept results are its parent's to read: a child run (a ``ReAct``'s
``subagents=`` call, ``agent.run`` from a run's code) keeps its large results in its journal,
which lives in its parent's while it works; as it ends they become the parent's own, so the
parent reads, binds, pages and hands them on by the ref the child answered with — through the
one resolver every reader uses (``tools.query.saved``, ``tools.results.stored``). A framework's
own helpers (Deep Agents' ``task``, an OpenAI agent tool or hand-off, Claude's subagents) keep
theirs in the run's journal already: their calls are the run's."""

from __future__ import annotations

import json
import uuid
from typing import Any

from agents import Agent as OpenAIAgent
from deepagents import create_deep_agent

from tests.support.arm import native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.durable import SharedSaver
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import Harness, ReAct, Runtime, tool
from trellis.contracts import RunStatus
from trellis.harness.runtime import current
from trellis.harness.sandbox import SandboxSource
from trellis.harness.sandbox.base import SandboxSpec
from trellis.harness.tools import bound, query, results, shown

ROWS = [{"store": f"S{n:03}", "revenue": n * 10, "note": "x" * 120} for n in range(800)]
TEXT = json.dumps(ROWS)  # past the keep limit
seen: dict[str, Any] = {}


async def analyst(input: str, agent: Runtime) -> str:
    """Analyse the stores and keep every row."""
    path = results.keep(TEXT)
    assert path is not None
    return results.ref_of(path)


async def _read_by(runtime: Runtime, ref: str) -> None:
    """What every reader of ``runtime``'s run finds under ``ref``."""
    seen["kept_by"] = await results.kept_by(runtime, ref)
    seen["saved"] = f"{results.PREFIX}/{ref}" in query.saved(runtime)
    table = shown.names(TEXT)[0]
    rows = {"rows": {bound.ROWS_KEY: {"ref": ref, "table": table, "limit": 3}}}
    expanded = await bound.expanded(runtime, rows)
    seen["rows"] = None if expanded is None else expanded[0]["rows"]
    box = Box()
    await SandboxSource(None, SandboxSpec(), 10).with_results(runtime, box)  # type: ignore[arg-type]
    seen["files"] = box.files


class Box:
    """A sandbox that only holds what is written into it."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data


async def test_a_nested_runs_kept_result_is_its_parents_to_read(harness: Harness) -> None:
    child = harness.wrap(analyst, id="analyst")

    async def lead(input: str, agent: Runtime) -> str:
        ref = str((await child.run(input, user=agent.user)).answer)
        await _read_by(agent, ref)
        return ref

    result = await harness.wrap(lead, id="lead").run("go", user="ada", thread="t-1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert seen["kept_by"] == TEXT and seen["saved"]
    assert [r["store"] for r in seen["rows"]] == ["S000", "S001", "S002"]
    # the parent's sandbox holds it as a file, where a skill's script reads it
    assert seen["files"] == {f"{results.PREFIX}/{result.answer}": TEXT.encode()}
    # past the run: the parent's own stored result, as the routes read it
    assert await _stored(harness, result.run_id, str(result.answer)) == TEXT


@tool(side_effects="read")
async def probe(ref: str) -> str:
    """Read a kept result by its ref."""
    runtime = current()
    assert runtime is not None
    await _read_by(runtime, ref)
    return "read"


async def test_a_sub_agent_tools_kept_result_is_its_parents_to_read(harness: Harness) -> None:
    child = harness.wrap(analyst, id="analyst")
    ref = results.ref_of(f"{results.PREFIX}/{results.content_key('result', TEXT)}")
    model = ScriptedChat([("analyst", {"message": "go"}), ("probe", {"ref": ref}), "done"])
    react = ReAct(system_prompt="p", model=model, tools=[probe], subagents=[child])
    result = await harness.wrap(react, id="lead").run("go", user="ada", thread="t-1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert seen["kept_by"] == TEXT and seen["saved"] and len(seen["rows"]) == 3
    assert await _stored(harness, result.run_id, ref) == TEXT


async def _stored(harness: Harness, run_id: str, ref: str) -> str | None:
    record = await harness.runs.get(run_id)
    assert record is not None
    return await results.stored(harness, record.tenant_id, run_id, ref)


@tool(side_effects="read")
def sales() -> list[dict[str, Any]]:
    """Every store's sales."""
    return ROWS


async def test_a_deep_agents_tasks_kept_result_is_the_runs_to_query(harness: Harness) -> None:
    given = await native_tools(harness, sales, framework="deepagents")
    sub = ScriptedChatModel(turns=[("sales", {}), "kept"])
    sql = "SELECT count(*) AS n FROM task"  # the tool that handed it to the run
    main = ScriptedChatModel(
        turns=[
            ("task", {"description": "sales", "subagent_type": "analyst"}),
            ("query_result", {"sql": sql}),
            "done",
        ]
    )
    graph = create_deep_agent(
        model=main,
        tools=given,
        system_prompt="You hand sales to the analyst.",
        subagents=[
            {
                "name": "analyst",
                "description": "Sales.",
                "system_prompt": "Go.",
                "tools": given,
                "model": sub,
            }
        ],
        checkpointer=SharedSaver(uuid.uuid4().hex),
    )
    result = await harness.wrap(graph, id="desk").run("go", user="ada", thread="t-1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = [str(m.content) for m in main.seen[-1] if m.type == "tool"]
    assert told[-1].splitlines() == ["n", "800"], told[-1]


async def test_an_openai_agent_tools_kept_result_is_the_runs_to_query(harness: Harness) -> None:
    inner = ScriptedModel([("sales", {}), "kept"], ids="analyst_")
    given = await native_tools(harness, sales, framework="openai_agents")
    analyst_ = OpenAIAgent(name="analyst", model=inner, tools=given)
    check = analyst_.as_tool(tool_name="analyse", tool_description="Analyse the sales.")
    sql = "SELECT count(*) AS n FROM sales"
    model = ScriptedModel([("analyse", {"input": "go"}), ("query_result", {"sql": sql}), "done"])
    desk = harness.wrap(OpenAIAgent(name="desk", model=model, tools=[check]), id="desk")
    result = await desk.run("go", user="ada", thread="t-1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = [
        i
        for i in model.inputs[-1]
        if isinstance(i, dict) and i.get("type") == "function_call_output"
    ]
    assert str(told[-1]["output"]).splitlines() == ["n", "800"], told[-1]


async def test_a_child_that_paused_hands_on_what_it_kept_before_its_pause(harness: Harness) -> None:
    """A child's kept result stored by reference as its pause saved it (``Journal.stored``)
    is its parent's too once the child goes on and ends."""

    async def asker(input: str, agent: Runtime) -> str:
        path = results.keep(TEXT)
        assert path is not None
        await agent.ask("Go on?")
        return results.ref_of(path)

    child = harness.wrap(asker, id="asker")

    async def lead(input: str, agent: Runtime) -> str:
        ref = str((await child.run(input, user=agent.user)).answer)
        await _read_by(agent, ref)
        return ref

    parent = harness.wrap(lead, id="lead")
    paused = await parent.run("go", user="ada", thread="t-1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    result = await parent.resume(
        paused.interrupt.interrupt_id, "answer", answer="yes", reviewer="ada"
    )
    assert result.status is RunStatus.SUCCESS, result.error
    assert seen["kept_by"] == TEXT and await _stored(harness, result.run_id, ref_of(TEXT)) == TEXT


def ref_of(text: str) -> str:
    return results.content_key("result", text)
