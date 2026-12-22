"""Sub-agents: any wrapped agent is a tool of any other (``ReAct(subagents=[...])``); each call
is a child run — named by its parent's call, inheriting its tenant, user, thread, time and trace —
that answers, fails, or pauses its parent with its question (the parent's resume answers it);
after a crash the parent's next attempt continues it from the journal its progress saved;
cancelling the parent cancels it."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from agents import Agent as OpenAIAgent
from agents import function_tool
from langchain.agents import create_agent
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.integration.test_every_call_decided import EVERY_ARM, target_of
from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.journals import journal_of
from tests.support.memory import FakeMemoryService
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import Deny, Harness, Hooks, ReAct, Runtime, tool
from trellis.contracts import ConfigurationError, RunRecord, RunStatus, ToolCall
from trellis.harness import own_runs, telemetry
from trellis.harness.adapters.acp import ACPAgent
from trellis.harness.asking import SUBAGENT
from trellis.harness.clients.memory import DOCUMENTS
from trellis.harness.features import WITHOUT
from trellis.harness.identity import AGENT_GROUP
from trellis.harness.runs import LocalRuns
from trellis.harness.subagents import SubAgent
from trellis.harness.tools import bridge
from trellis.runs import Job

#: These tests are about what a write does once it runs, not whether it asks.
pytestmark = pytest.mark.usefixtures("writes_unasked")

done: list[str] = []


@tool(side_effects="read")
async def lookup(topic: str) -> str:
    """Look a topic up."""
    done.append(f"lookup {topic}")
    return f"facts about {topic}"


@tool(side_effects="write")
def file(note: str) -> str:
    """File a note."""
    done.append(f"file {note}")
    return f"filed {note}"


@pytest.fixture(autouse=True)
def _reset() -> None:
    done.clear()


async def children(h: Harness, parent_run_id: str) -> list[RunRecord]:
    found = [s async for s in h.runs.iterate(parent_run_id=parent_run_id)]
    records = [await h.runs.get(s.run_id) for s in found]
    return sorted((r for r in records if r is not None), key=lambda r: r.agent_id)


def researcher(h: Harness, name: str = "research") -> Any:
    async def research(input: str, agent: Runtime) -> str:
        """Research a topic and report what was found."""
        return str(await agent.tools.call("lookup", topic=input))

    return arm(h.wrap(research, id=name, version="r-2"), [lookup])


async def test_a_child_run_of_any_framework_answers_its_parents_call(harness: Harness) -> None:
    graph = create_agent(
        ScriptedChatModel(turns=[("lookup", {"topic": "graphs"}), "graphs are graphs"]),
        tools=await native_tools(harness, lookup, framework="langgraph"),
    )
    openai = OpenAIAgent(
        name="o", model=ScriptedModel([("lookup", {"topic": "sdks"}), "sdks are sdks"])
    )
    react = ReAct(system_prompt="r", model=ScriptedChat([("lookup", {"topic": "loops"}), "loops"]))
    kids = [
        researcher(harness),
        harness.wrap(graph, id="graph"),
        arm(harness.wrap(openai, id="openai"), [lookup]),
        arm(harness.wrap(react, id="react"), [lookup]),
    ]
    model = ScriptedChat(
        [
            [("research", {"message": "trees"}), ("graph", {"message": "g"})],
            [("openai", {"message": "o"}), ("react", {"message": "r"})],
            "all four answered",
        ]
    )
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="lead"), list(kids))
    result = await parent.run("research", user="ada", thread="t1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = [m["content"] for m in model.requests[1]["messages"] if m["role"] == "tool"]
    assert told == ["facts about trees", "graphs are graphs"]
    told = [m["content"] for m in model.requests[2]["messages"] if m["role"] == "tool"]
    assert told[2:] == ["sdks are sdks", "loops"]
    records = await children(harness, result.run_id)
    assert [r.agent_id for r in records] == ["graph", "openai", "react", "research"]
    for record in records:
        assert record.status is RunStatus.SUCCESS
        assert (record.user_id, record.thread_id, record.tenant_id) == ("ada", "t1", "default")
    assert records[3].agent_version == "r-2" and records[3].input == "trees"
    assert {
        t["function"]["name"]: t["function"]["description"] for t in model.requests[0]["tools"]
    }["research"] == "Research a topic and report what was found."
    sent = {t["function"]["name"]: t["function"]["parameters"] for t in model.requests[0]["tools"]}
    assert sent["research"] == {  # what the model is told a child's tool takes: the task alone
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "the task, with everything the agent needs to know to do it",
            }
        },
        "required": ["message"],
        "additionalProperties": False,
    }


async def test_children_that_only_read_run_at_once(harness: Harness) -> None:
    together = asyncio.Barrier(2)

    async def waits(input: str, agent: Runtime) -> str:
        await asyncio.wait_for(together.wait(), 1)  # only when both run at once
        return str(await agent.tools.call("lookup", topic=input))

    first = arm(harness.wrap(waits, id="first"), [lookup])
    second = arm(harness.wrap(waits, id="second"), [lookup])
    model = ScriptedChat([[("first", {"message": "a"}), ("second", {"message": "b"})], "both"])
    tools = [first, second]
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="pair"), tools)
    assert (await parent.run("x", user="u")).answer == "both"


@pytest.mark.host_execution
async def test_what_a_child_does_decides_whether_its_tool_reads(harness: Harness) -> None:
    async def nothing(input: str, agent: Runtime) -> str:
        return input

    async def tool_of(agent: Any, **kwargs: Any) -> Any:
        given = {"name": None, "description": None, "side_effects": None, **kwargs}
        [made] = await SubAgent(agent, **given).resolve()
        return made.spec

    # a function target's code calls what it calls: write, unless its tools are declared
    assert (await tool_of(harness.wrap(nothing, id="unseen"))).side_effects == "write"
    described = harness.wrap(nothing, id="described", description="Does nothing, well.")
    assert (await tool_of(described)).description == "Does nothing, well."
    reads = arm(harness.wrap(nothing, id="reads"), [lookup])
    writes = arm(harness.wrap(nothing, id="writes"), [lookup, file])
    assert (await tool_of(reads)).side_effects == "read"
    assert (await tool_of(writes)).side_effects == "write"
    assert (await tool_of(writes, side_effects="read", name="w")).side_effects == "read"
    assert (await tool_of(harness.wrap(nothing, id="bare"))).description.startswith(
        "Ask the bare agent to do a task"
    )

    @function_tool
    def own(x: str) -> str:
        """The SDK's own tool: the harness does not run it."""
        return x

    model = ScriptedModel(["x"])
    sdk = harness.wrap(OpenAIAgent(name="o", model=model, tools=[own]), id="sdk")
    assert (await tool_of(sdk)).side_effects == "write"
    graph = create_agent(ScriptedChatModel(turns=["x"]), tools=[own_langchain])
    assert (await tool_of(harness.wrap(graph, id="graph"))).side_effects == "write"
    from claude_agent_sdk import ClaudeAgentOptions

    claude = harness.wrap(ClaudeAgentOptions(), id="claude")
    assert (await tool_of(claude)).side_effects == "write"
    # an ACP agent runs its own tools (its shell, its file edits) in its own process
    acp = harness.wrap(ACPAgent(command=("an-acp-agent",)), id="acp")
    assert (await tool_of(acp)).side_effects == "write"


def own_langchain(x: str) -> str:
    """A graph's own tool, not built with h.tools."""
    return x


async def test_a_child_that_asks_pauses_its_parent_and_the_answer_reaches_it(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    asked: list[str] = []

    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text."""
        done.append(f"publish {text}")
        return f"published {text}"

    async def editor(input: str, agent: Runtime) -> str:
        asked.append(input)
        tone = await agent.ask("Which tone?", options=["warm", "dry"])
        return str(await agent.tools.call("publish", text=f"{input} ({tone})"))

    child = arm(memory_harness.wrap(editor, id="editor"), [publish])
    model = ScriptedChat([("editor", {"message": "news"}), "published"])
    parent = arm(memory_harness.wrap(ReAct(system_prompt="p", model=model), id="desk"), [child])
    paused = await parent.run("publish the news", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    question = paused.interrupt
    assert question.run_id == paused.run_id and question.question == "Which tone?"
    assert question.options == ["warm", "dry"] and question.assignee == "user:ada"
    [kid] = await children(memory_harness, paused.run_id)
    assert kid.awaiting is not None and question.reason is kid.awaiting.reason  # a choice
    assert kid.status is RunStatus.PAUSED and kid.awaiting is not None
    assert question.payload == {
        SUBAGENT: {
            "agent_id": "editor",
            "run_id": kid.run_id,
            "interrupt_id": kid.awaiting.interrupt_id,
        }
    }
    # the person sees the question once, on the parent; the child is answered through it
    assert [s.run_id for s in await memory_harness.inbox("user:ada")] == [paused.run_id]
    with pytest.raises(ConfigurationError, match="is a sub-agent's run: answer the question"):
        await child.resume(kid.awaiting.interrupt_id, "answer", answer="dry", reviewer="ed")
    approval = await parent.resume(question.interrupt_id, "answer", answer="dry", reviewer="ed")
    assert approval.status is RunStatus.PAUSED and approval.interrupt is not None
    assert approval.interrupt.tool_call is not None
    assert approval.interrupt.tool_call.args == {"text": "news (dry)"}
    finished = await parent.resume(approval.interrupt.interrupt_id, "approve", reviewer="ed")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "published"
    assert done == ["publish news (dry)"] and asked == ["news", "news", "news"]
    [kid] = await children(memory_harness, paused.run_id)
    assert kid.status is RunStatus.SUCCESS and kid.attempt == 3
    await memory_harness.writes.drain()
    # the approval is the child's feedback, where the call was made, once
    [feedback] = [f for f in memory_service.named("feedback") if f.body.get("verdict") == "approve"]
    assert feedback.body["agent_run_id"] == kid.run_id


async def test_what_a_childs_question_expects_and_who_it_escalates_to_reach_its_parent(
    harness: Harness,
) -> None:
    from datetime import UTC, datetime

    due = datetime(2026, 12, 1, tzinfo=UTC)

    async def budgeter(input: str, agent: Runtime) -> str:
        found = await agent.ask(
            "Budget?", expects={"type": "number"}, escalate_to="user:boss", deadline=due
        )
        return str(found)

    child = harness.wrap(budgeter, id="budgeter")
    model = ScriptedChat([("budgeter", {"message": "plan"}), "planned"])
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="lead"), [child])
    paused = await parent.run("plan it", user="ada")
    question = paused.interrupt
    assert question is not None and question.expects == {"type": "number"}
    assert (question.escalate_to, question.deadline) == ("user:boss", due)


async def test_a_large_table_a_child_asks_about_reaches_its_parent_by_reference(
    harness: Harness,
) -> None:
    async def reviewer(input: str, agent: Runtime) -> str:
        rows = [{"sku": f"s{n}", "note": "x" * 40} for n in range(600)]  # past the inline bytes
        return str(await agent.ask("Approve these?", table=rows))

    child = harness.wrap(reviewer, id="reviewer")
    model = ScriptedChat([("reviewer", {"message": "check"}), "checked"])
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="lead"), [child])
    paused = await parent.run("check them", user="ada")
    [kid] = await children(harness, paused.run_id)
    assert kid.awaiting is not None and kid.awaiting.payload_ref is not None
    assert paused.interrupt is not None
    assert paused.interrupt.payload_ref == kid.awaiting.payload_ref


async def test_a_child_that_fails_is_an_error_its_parents_model_reads(harness: Harness) -> None:
    async def broken(input: str, agent: Runtime) -> str:
        raise ValueError("no data")

    child = harness.wrap(broken, id="broken")
    model = ScriptedChat([("broken", {"message": "x"}), ("broken", {"message": "x"}), "gave up"])
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="boss"), [child])
    result = await parent.run("x", user="u")
    assert result.answer == "gave up"
    told = model.requests[1]["messages"][-1]["content"]
    assert told == "broken failed: the broken agent's run ended ERROR: no data"


class Crash(BaseException):
    """The worker process dies: nothing more is written, the lease lapses."""


async def test_a_worker_killed_inside_a_child_repeats_none_of_its_side_effects(
    harness: Harness,
) -> None:
    crashes = [Crash()]

    @tool(side_effects="read")
    def boom() -> str:
        """The worker dies here, once."""
        if crashes:
            raise crashes.pop()
        return "fine"

    async def filer(input: str, agent: Runtime) -> str:
        filed = await agent.tools.call("file", note=input)
        await agent.tools.call("boom")
        return str(filed)

    child = arm(harness.wrap(filer, id="filer"), [file, boom])
    model = ScriptedChat([("filer", {"message": "n1"}), "filed n1"])
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="clerk"), [child])
    store = harness.runs
    assert isinstance(store, LocalRuns)
    handle = await parent.start("file n1", user="u")
    worker = harness.worker([parent])
    claimed = await store.claim(worker.worker_id, [parent.id])
    assert claimed is not None
    with pytest.raises(Crash):
        await parent.execute(
            Job(record=claimed.run, worker_id=worker.worker_id, lease_seconds=60, store=store)
        )
    held, _ = store._leases[handle.id]
    store._leases[handle.id] = (held, datetime.now(UTC) - timedelta(seconds=1))
    [kid] = await children(harness, handle.id)
    assert kid.status is RunStatus.RUNNING  # cut by the crash
    saved = await journal_of(store, await handle.status())
    assert kid.run_id in saved.children
    assert await harness.worker([parent]).run_once()
    result = await handle.result(wait=5)
    assert result.status is RunStatus.SUCCESS and result.answer == "filed n1", result.error
    assert done == ["file n1"]  # filed once, before the crash
    [kid] = await children(harness, handle.id)
    assert kid.status is RunStatus.SUCCESS and kid.output == "filed n1"
    assert len(model.requests) == 2  # the parent's first step was replayed


async def test_cancelling_a_parent_cancels_its_children(harness: Harness) -> None:
    started = asyncio.Event()

    async def slow(input: str, agent: Runtime) -> str:
        started.set()
        await asyncio.sleep(30)
        return "never"

    async def asks(input: str, agent: Runtime) -> str:
        return str(await agent.ask("Go on?"))

    running = harness.wrap(slow, id="slow")
    model = ScriptedChat([("slow", {"message": "x"})])
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="p1"), [running])
    task = asyncio.create_task(parent.run("x", user="u"))
    await asyncio.wait_for(started.wait(), 5)
    [record] = [s async for s in harness.runs.iterate(agent_id="p1")]
    await parent.cancel(record.run_id, reason="stop")
    assert (await task).status is RunStatus.CANCELLED
    [kid] = await children(harness, record.run_id)
    assert kid.status is RunStatus.CANCELLED

    waiting = harness.wrap(asks, id="asks")
    for reason in ("cancel", "resume"):
        model = ScriptedChat([("asks", {"message": "x"})])
        tools = [waiting]
        parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id=f"p-{reason}"), tools)
        paused = await parent.run("x", user="u")
        assert paused.interrupt is not None
        if reason == "cancel":
            await parent.cancel(paused.run_id, reason="no longer needed")
        else:
            ended = await parent.resume(paused.interrupt.interrupt_id, "cancel", reviewer="r")
            assert ended.status is RunStatus.CANCELLED
        [kid] = await children(harness, paused.run_id)
        assert kid.status is RunStatus.CANCELLED  # nobody is left waiting on it

    async def delegates(input: str, agent: Runtime) -> str:
        return str(await agent.tools.call("asks", message=input))

    # a framework that keeps nothing going for its children outside its attempts: the same
    coded = arm(harness.wrap(delegates, id="p-code"), [waiting])
    paused = await coded.run("x", user="u")
    assert paused.interrupt is not None, paused.error
    await coded.cancel(paused.run_id, reason="no longer needed")
    [kid] = await children(harness, paused.run_id)
    assert kid.status is RunStatus.CANCELLED


async def test_a_child_has_what_is_left_of_its_parents_time_and_its_deadline(
    harness: Harness,
) -> None:
    started = asyncio.Event()

    async def slow(input: str, agent: Runtime) -> str:
        started.set()
        await asyncio.sleep(30)
        return "never"

    child = harness.wrap(slow, id="slow")
    deadline = datetime.now(UTC) + timedelta(hours=1)
    # The parent's time must run out while its child runs, not before the child starts: on a
    # busy machine a run used up 0.3 s before its first tool call, and there was no child to
    # look at. So the limit follows the event, not a fixed clock: it is doubled until a run's
    # child has started within it.
    limit = 0.3
    while True:
        model = ScriptedChat([("slow", {"message": "x"})])
        target = ReAct(system_prompt="p", model=model)
        parent = arm(harness.wrap(target, id=f"timed-{limit}"), [child])
        result = await parent.run("x", user="u", run_timeout=limit, deadline=deadline)
        assert result.status is RunStatus.TIMEOUT
        if started.is_set():
            break
        limit *= 2
        assert limit < 60, "no child started within a minute of its parent's time"
    [kid] = await children(harness, result.run_id)
    assert kid.timeout_seconds is not None and kid.timeout_seconds <= limit
    assert kid.deadline == deadline
    assert kid.final  # it stopped with its parent


async def test_a_childs_own_time_limit_holds_inside_a_parent_that_has_one(
    harness: Harness,
) -> None:
    """A helper wrapped with its own limit (``h.wrap(run_timeout=)``) times out at it, also
    when its parent has a longer limit of its own (found by the adversarial matrix, X09)."""

    async def slow(input: str, agent: Runtime) -> str:
        await asyncio.sleep(30)
        return "never"

    child = harness.wrap(slow, id="slow", run_timeout=0.2)
    model = ScriptedChat([("slow", {"message": "x"}), "the scan timed out"])
    parent = arm(harness.wrap(ReAct(system_prompt="p", model=model), id="timed"), [child])
    result = await asyncio.wait_for(parent.run("x", user="u", run_timeout=20), 10)
    assert result.status is RunStatus.SUCCESS, (result.status, result.error)
    [kid] = await children(harness, result.run_id)
    assert kid.status is RunStatus.TIMEOUT and kid.timeout_seconds == 0.2


async def test_a_childs_spans_are_in_its_parents_trace_under_the_call(
    harness: Harness, spans: InMemorySpanExporter
) -> None:
    model = ScriptedChat([("research", {"message": "x"}), "done"])
    parent = arm(
        harness.wrap(ReAct(system_prompt="p", model=model), id="lead"),
        [researcher(harness)],
    )
    result = await parent.run("x", user="u")
    by_name = {s.name: s for s in spans.get_finished_spans()}
    lead, research = by_name["invoke_agent lead"], by_name["invoke_agent research"]
    call = by_name["execute_tool research"]
    assert lead.context is not None and research.context is not None and call.context is not None
    assert (
        research.context.trace_id == lead.context.trace_id == telemetry.trace_id_of(result.run_id)
    )
    assert research.parent is not None and research.parent.span_id == call.context.span_id
    attributes = dict(research.attributes or {})
    assert attributes["trellis.parent_run_id"] == result.run_id
    assert "langfuse.trace.name" not in attributes


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_any_framework_calls_a_child_and_answers_its_question(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """Every arm's agent calls a wrapped agent (a sub-agent, as its tool) that asks: its
    question pauses the parent, and the parent's resume answers it in the child."""

    async def asks(input: str, agent: Runtime) -> str:
        """Ask which colour, then paint."""
        colour = await agent.ask("Which colour?", options=["red", "blue"])
        return f"painted {input} {colour}"

    child = harness.wrap(asks, id="painter")
    plan = [("painter", {"message": "the door"})]
    target, tools = await ARMS[framework](harness, [child], tmp_path, plan)
    wrapped = harness.wrap(target, id=f"parent-{framework}", framework_options=options_of(target))
    parent = arm(wrapped, tools)
    paused = await parent.run("paint", user="u")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    assert paused.interrupt.question == "Which colour?"
    result = await parent.resume(
        paused.interrupt.interrupt_id, "answer", answer="blue", reviewer="r"
    )
    assert result.status is RunStatus.SUCCESS, result.error
    [kid] = await children(harness, paused.run_id)
    assert kid.status is RunStatus.SUCCESS and kid.output == "painted the door blue"


class Denies(Hooks):
    """Denies every call of the sub-agent ``helper``; the run's trajectory at its end."""

    def __init__(self) -> None:
        self.trajectory: list[Any] = []

    async def before_tool(self, call: ToolCall) -> Deny | None:
        return Deny("not now") if call.tool.endswith("helper") else None

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.trajectory = list(run.replay.journal.trajectory)


async def finder(message: str, agent: Runtime) -> str:
    """Find a thing."""
    return f"the helper found: {message}"


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_a_sub_agents_call_is_decided_at_the_decision_point_on_every_arm(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """A call of a sub-agent (a wrapped agent, the parent's tool) is decided where every call
    is: a hook that denies it stops it before the child starts — no child run, one refused step
    of the parent's trajectory."""
    kid = harness.wrap(finder, id="helper")
    plan = [("helper", {"message": "north"})]
    target = await target_of(harness, adapter, tmp_path, plan, [kid])
    hooks = Denies()
    wrapped = harness.wrap(
        target, id=f"lead-{adapter}", hooks=[hooks], framework_options=options_of(target)
    )
    done = await arm(wrapped, [kid]).run("ask the helper", user="u", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    assert await children(harness, done.run_id) == []
    [outcome] = [o for c, o in hooks.trajectory if c.tool.endswith("helper")]
    assert outcome.metadata.get(bridge.REFUSED) == "Denied", outcome


@pytest.mark.parametrize("adapter", EVERY_ARM)
async def test_a_sub_agents_run_is_read_from_its_parents_step_on_every_arm(
    adapter: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent's record names, at its sub-agent's step, the child run that call started;
    a later run of the same agent and user reads that child run's answer at its own address
    (``/runs/<child>``), through its parent."""
    from tests.integration.test_list_runs import AGENT, USER, asked_in
    from trellis import Settings
    from trellis.harness.tools import past_runs

    config = Settings(files_url=(tmp_path / "files").as_uri(), host_execution="allow")
    async with Harness(config=config) as h:
        kid = h.wrap(finder, id="helper")
        plan = [("helper", {"message": "north"})]
        target = await target_of(h, adapter, tmp_path, plan, [kid])
        wrapped = h.wrap(target, id=AGENT, framework_options=options_of(target))
        lead = arm(wrapped, [kid])
        done = await lead.run("ask the helper", user=USER, thread="a", run_timeout=30)
        assert done.status is RunStatus.SUCCESS, done.error
        [child] = await children(h, done.run_id)
        await asked_in(h, monkeypatch)
        monkeypatch.setattr(past_runs, "current", own_runs.current)
        steps = await past_runs.read(f"/runs/{done.run_id}/steps")
        answer = await past_runs.read(f"/runs/{child.run_id}/answer")
        about = await past_runs.read(f"/runs/{child.run_id}")
    assert f"started the run {child.run_id}" in steps, steps
    assert answer.endswith("the helper found: north"), answer
    assert f"by a sub-agent's call in run {done.run_id}" in about, about


# ------------------------------------------------------------- agent.run inside a run: a child
async def test_a_run_called_inside_a_run_is_its_child(
    memory_harness: Harness, memory_service: FakeMemoryService
) -> None:
    """``agent.run`` from a run's own code is that run's child, as a sub-agent's call is: its
    record names the parent and the tree's group, it takes the parent's tenant, thread,
    documents, deadline and what the parent is without (adding its own), it never works past the
    parent's time, and its memory scope is derived from the parent's."""
    seen: dict[str, Any] = {}

    async def note(input: str, agent: Runtime) -> str:
        seen["without"] = sorted(agent.without)
        return f"noted {input}"

    child = memory_harness.wrap(note, id="note")

    async def boss(input: str, agent: Runtime) -> str:
        first = await child.run(input, user=agent.user, without={"judges"})
        second = await child.run("again", user=agent.user)
        return f"{first.answer}; {second.answer}"

    parent = memory_harness.wrap(boss, id="boss")
    deadline = datetime.now(UTC) + timedelta(hours=1)
    result = await parent.run(
        "x",
        user="ada",
        thread="t-1",
        run_timeout=60,
        deadline=deadline,
        without={"grounding"},
        document_ids=["doc_1"],
    )
    assert result.answer == "noted x; noted again", result.error
    kids = await children(memory_harness, result.run_id)
    assert len(kids) == 2 and len({k.run_id for k in kids}) == 2  # each its own run
    for kid in kids:
        assert kid.parent_run_id == result.run_id and kid.thread_id == "t-1"
        assert kid.user_id == "ada" and kid.deadline == deadline
        assert kid.timeout_seconds is not None and kid.timeout_seconds <= 60
        assert kid.metadata[AGENT_GROUP] == result.run_id
        assert kid.metadata[DOCUMENTS] == ["doc_1"]
    assert "grounding" in kids[0].metadata[WITHOUT]
    assert "grounding" in seen["without"]
    asked = [c for c in memory_service.named("context") if c.scope.get("agent_id") == "note"]
    assert asked and all(c.scope["parent_agent_run_id"] == result.run_id for c in asked)


async def test_a_nested_run_that_asks_pauses_its_parent_and_is_found_again(
    harness: Harness,
) -> None:
    started: list[str] = []

    async def asks(input: str, agent: Runtime) -> str:
        started.append(agent.run_id)
        return f"tone {await agent.ask('Which tone?', options=['warm', 'dry'])}"

    child = harness.wrap(asks, id="asks")

    async def desk(input: str, agent: Runtime) -> str:
        answered = await child.run(input, user=agent.user)
        return str(answered.answer)

    parent = harness.wrap(desk, id="desk")
    paused = await parent.run("news", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    [kid] = await children(harness, paused.run_id)
    assert paused.interrupt.question == "Which tone?" and kid.status is RunStatus.PAUSED
    assert paused.interrupt.payload is not None
    assert paused.interrupt.payload[SUBAGENT]["run_id"] == kid.run_id
    finished = await parent.resume(
        paused.interrupt.interrupt_id, "answer", answer="dry", reviewer="ada"
    )
    assert finished.status is RunStatus.SUCCESS and finished.answer == "tone dry"
    assert set(started) == {kid.run_id}  # the parent's re-run found the same child
    [kid] = await children(harness, paused.run_id)
    assert kid.status is RunStatus.SUCCESS


async def test_cancelling_a_parent_cancels_its_nested_run(harness: Harness) -> None:
    started = asyncio.Event()

    async def slow(input: str, agent: Runtime) -> str:
        started.set()
        await asyncio.sleep(30)
        return "never"

    child = harness.wrap(slow, id="slow-nested")

    async def boss(input: str, agent: Runtime) -> str:
        return str((await child.run(input, user=agent.user)).answer)

    parent = harness.wrap(boss, id="boss-nested")
    task = asyncio.create_task(parent.run("x", user="u"))
    await asyncio.wait_for(started.wait(), 5)
    [record] = [s async for s in harness.runs.iterate(agent_id="boss-nested")]
    await parent.cancel(record.run_id, reason="stop")
    assert (await task).status is RunStatus.CANCELLED
    [kid] = await children(harness, record.run_id)
    assert kid.status is RunStatus.CANCELLED


async def test_a_stream_or_a_queued_run_inside_a_run_names_its_parent(harness: Harness) -> None:
    async def echo(input: str, agent: Runtime) -> str:
        return f"ok {input}"

    child = harness.wrap(echo, id="streamed")
    handles: list[Any] = []

    async def boss(input: str, agent: Runtime) -> str:
        events = [e async for e in child.stream("s", user=agent.user)]
        handles.append(await child.start("q", user=agent.user))
        return str(events[-1].data.get("result"))

    result = await harness.wrap(boss, id="boss-stream").run("x", user="u", thread="t-9")
    assert result.answer == "ok s", result.error
    kids = await children(harness, result.run_id)
    assert len(kids) == 2 and handles[0].id in {k.run_id for k in kids}
    assert all(k.parent_run_id == result.run_id and k.thread_id == "t-9" for k in kids)


@pytest.mark.parametrize("framework", sorted(set(BUILDERS) - {"function"}))
async def test_a_file_a_sub_agent_keeps_reaches_the_user_and_its_path_the_parent(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """A file a sub-agent's run keeps for the user (``Runtime.save_file``) is the parent run's
    own: one ``file`` event on the parent's stream, served by the parent run's files route to
    its user alone — and the sub-agent's answer the parent reads names it by the path its
    readers take (``/files/<run>/<name>``), so it can say where it is or read it."""
    import httpx
    from fastapi import FastAPI, Request

    from trellis.harness.agui.sse import decode

    async def writer(input: str, agent: Runtime) -> str:
        await agent.save_file("sub.csv", b"a,b\n1,2\n", source="writer", content_type="text/csv")
        return "wrote it"

    sub = harness.wrap(writer, id="writer")
    target, tools = await BUILDERS[framework](
        harness, [sub], tmp_path, [("writer", {"message": "write it"})]
    )
    agent = arm(harness.wrap(target, id=f"boss-{framework}", framework_options=options_of(target)),
                tools)  # fmt: skip
    app = FastAPI()

    def user_of(request: Request) -> str:
        return request.headers.get("x-user", "")

    agent.serve_chat(app, path="/c", identity=user_of)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://a", headers={"x-user": "u1"}
    ) as http:
        body = {"threadId": "t", "messages": [{"id": "m", "role": "user", "content": "go"}]}
        events = [e for _, e in decode((await http.post("/c/run", json=body)).text)]
        run_id = events[-1]["runId"]
        files = [e["value"] for e in events if e.get("name") == "file"]
        mine = await http.get(f"/c/runs/{run_id}/files/sub.csv")
        theirs = await http.get(f"/c/runs/{run_id}/files/sub.csv", headers={"x-user": "u2"})
    assert [f["url"] for f in files] == [f"/c/runs/{run_id}/files/sub.csv"], files
    assert mine.status_code == 200 and mine.content == b"a,b\n1,2\n"
    assert theirs.status_code == 404
    told = [str(e["content"]) for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert any(f"/files/{run_id}/sub.csv" in t for t in told), told


async def test_a_sub_agent_stopped_at_its_step_limit_still_gives_its_caller_what_it_found(
    harness: Harness,
) -> None:
    """A sub-agent's run that stopped at a limit (``PARTIAL``) has an answer: its caller's model
    reads it, and that it was cut short and why — not an error in its place. The caller's run,
    within its own limit, ends ``SUCCESS``."""

    @tool(side_effects="read")
    def look(topic: str) -> str:
        """Look a topic up."""
        return f"seen {topic}"

    inner = ScriptedChat([("look", {"topic": "a"}), "a was seen; b was not looked up"])
    research = harness.wrap(ReAct("You research.", inner, tools=[look], max_steps=1), id="research")
    model = ScriptedChat([("research", {"message": "a and b"}), "a only"])
    agent = harness.wrap(ReAct("You help.", model, subagents=[research]), id="caller")
    done = await agent.run("look up a and b", user="u")
    assert done.status is RunStatus.SUCCESS and done.answer == "a only", done.error
    read = model.requests[1]["messages"][-1]["content"]
    assert read.startswith("a was seen; b was not looked up")
    assert "stopped before it was done" in read and "the step limit (1) was reached" in read


async def test_a_sub_agent_stopped_with_no_answer_is_an_error_its_caller_reads(
    harness: Harness,
) -> None:
    async def silent(input: str, agent: Runtime) -> None:
        """Say nothing."""
        agent.budget_spent = "the step limit (1) was reached"

    helper = harness.wrap(silent, id="silent")
    model = ScriptedChat([("silent", {"message": "go"}), "it said nothing"])
    agent = harness.wrap(ReAct("You help.", model, subagents=[helper]), id="caller")
    done = await agent.run("go", user="u")
    assert done.answer == "it said nothing", done.error
    assert "run ended PARTIAL" in model.requests[1]["messages"][-1]["content"]
