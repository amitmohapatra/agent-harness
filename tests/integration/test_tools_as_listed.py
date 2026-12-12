"""A graph built with the harness's tools (``native_tools``, as ``h.harness_tools()``) holds
each tool as it was listed when the graph was built; the run's toolbox lists the tools again.
The decision point (``tools.bridge.call``) decides and checks each call by the tool as the
run's toolbox lists it now: a tool its source made destructive asks first, arguments that no
longer fit are refused before the source, and a tool its source no longer lists — the source
still the run's — is an error the model reads (``ToolNotFoundError``). No model is called."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import pytest

from tests.integration.test_every_call_decided import target_of
from tests.support.adapters import options_of
from tests.support.arm import arm
from tests.support.journals import journal_of
from tests.support.planned import Call
from trellis import Harness, Hooks, Runtime
from trellis.contracts import RunEventType, RunStatus, ToolCall, ToolSpec, ToolStatus
from trellis.harness import fresh
from trellis.harness.tools import bridge, toolbox
from trellis.harness.tools.base import Tool

pytestmark = pytest.mark.usefixtures("writes_unasked")

#: the arms whose graph is built with the harness's tools, converted once
BUILT_WITH: Final = ("langgraph", "deepagents", "graph")
NAMED: Final = "box-lookup"
SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {"q": {"type": "string"}},
    "required": ["q"],
}


class Shelf:
    """A source of the server ``box``'s tools as the test sets them, and the calls it ran."""

    def __init__(self) -> None:
        self.ran: list[dict[str, Any]] = []
        self.set(lookup=True)

    def set(
        self,
        *,
        lookup: bool,
        side_effects: str = "read",
        q: str = "string",
        more: bool = False,
        counts: str = "read",
    ) -> None:
        schema = {**SCHEMA, "properties": {"q": {"type": q}}}
        specs = [(NAMED, schema, side_effects)] if lookup else []
        if more or not lookup:
            specs.append(("box-count", SCHEMA, counts))
        self.tools = [
            Tool(
                ToolSpec(
                    name=name,
                    description="Look a thing up.",
                    input_schema=schema,
                    source="mcp",
                    server="box",
                    side_effects=effects,
                ),
                self._run,
                feature="mcp",
            )
            for name, schema, effects in specs
        ]

    async def _run(self, args: dict[str, Any]) -> str:
        self.ran.append(args)
        return f"found {args}"

    async def resolve(self) -> list[Tool]:
        return list(self.tools)


async def built(
    h: Harness, adapter: str, tmp: Path, shelf: Shelf, *hooks: Hooks, plan: list[Call] | None = None
) -> Any:
    """``adapter``'s graph, built with the shelf's tools as they are now (``plan``: its model's
    calls, ``box-lookup``'s by default); the agent's toolbox lists the shelf again at each run."""
    plan = plan or [(NAMED, {"q": "a"})]
    target = await target_of(h, adapter, tmp, plan, [shelf])
    if adapter in ("claude", "kimi"):  # its answer: what it read last
        env = target.env
        key = "FAKE_CLAUDE_SCRIPT" if adapter == "claude" else "FAKE_ACP_SCRIPT"
        env[key] = env[key].replace('"Done."', '"Done. {last}"')
    options = options_of(target)
    return arm(
        h.wrap(target, id=f"listed-{adapter}", hooks=list(hooks), framework_options=options),
        [shelf],
    )


@pytest.mark.parametrize("adapter", BUILT_WITH)
async def test_a_tool_its_source_made_destructive_asks_first_though_the_graph_was_built_before(
    harness: Harness, adapter: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first run lists the tool read-only and runs it; the source makes it destructive and
    the listing goes stale (``fresh._now``, the toolbox's clock): the next run asks first."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])
    shelf = Shelf()
    agent = await built(harness, adapter, tmp_path, shelf)
    first = await agent.run("look it up", user="u", thread="t1", run_timeout=30)
    assert first.status is RunStatus.SUCCESS and len(shelf.ran) == 1, first.error
    shelf.set(lookup=True, side_effects="destructive")
    now[0] += toolbox.TOOLS_TTL_SECONDS + 1
    done = await agent.run("look it up again", user="u", thread="t2", run_timeout=30)
    assert done.status is RunStatus.PAUSED, (done.status, done.answer, done.error)
    assert done.interrupt is not None and done.interrupt.tool_call is not None
    assert done.interrupt.tool_call.tool == NAMED
    assert len(shelf.ran) == 1  # it did not run unasked


@pytest.mark.parametrize("adapter", BUILT_WITH)
async def test_arguments_that_no_longer_fit_the_listed_schema_are_refused_before_the_source(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    shelf = Shelf()
    agent = await built(harness, adapter, tmp_path, shelf)
    shelf.set(lookup=True, q="integer")
    done = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert done.status is RunStatus.SUCCESS, done.error
    assert "integer" in str(done.answer), done.answer
    assert shelf.ran == []


@pytest.mark.parametrize("adapter", BUILT_WITH)
async def test_a_tool_its_source_no_longer_lists_is_an_error_the_model_reads(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    shelf = Shelf()
    agent = await built(harness, adapter, tmp_path, shelf)
    shelf.set(lookup=False)  # the server lists box-count alone now
    events = [e async for e in agent.stream("look it up", user="u", thread="t", run_timeout=30)]
    said = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert [e.get("tool") for e in said] == [NAMED], said  # on the stream, as every call
    assert said[0].get("status") == ToolStatus.ERROR.value, said
    assert f"no tool named {NAMED!r}" in str(said[0].get("output")), said
    assert shelf.ran == []


async def test_claudes_call_its_sdk_refused_for_its_arguments_is_on_the_runs_record(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude's SDK checks a harness tool's arguments against the schema its in-process server
    was given before the tool's handler, so a call that does not fit never reached the decision
    point (finding B4). Its ``PostToolUseFailure`` brings it there: on the stream as every
    arm's refused call is (``InvalidArguments``), nothing run, the schema not loosened."""
    shelf = Shelf()
    shelf.set(lookup=True, q="integer")
    agent = await built(harness, "claude", tmp_path, shelf)
    events = [e async for e in agent.stream("look it up", user="u", thread="t")]
    started = [e.data.get("tool") for e in events if e.type is RunEventType.TOOL_CALL_START]
    said = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert started == [NAMED], started
    assert [e.get("status") for e in said] == [ToolStatus.ERROR.value], said
    assert "integer" in str(said[0].get("output")), said
    assert shelf.ran == []
    assert shelf.ran == []


async def test_a_journaled_call_names_the_shape_of_the_tool_it_used(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a resumed run or an audit reads of a call: which shape of the tool ran — a digest
    of its schema and side effects (``spec_digest``, a field the contract's ``ToolCall``
    allows) — the same for the same shape, another once the source changed it (finding B7)."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])
    shelf = Shelf()

    class Kept(Hooks):
        """The run's journaled calls of ``box-lookup``, as its journal holds them at its end."""

        def __init__(self) -> None:
            self.calls: list[ToolCall] = []

        async def on_run_end(self, run: Runtime, result: Any) -> None:
            trajectory = run.replay.journal.trajectory
            self.calls = [c for c, _ in trajectory if c.tool == NAMED]

    kept = Kept()
    agent = await built(harness, "react", tmp_path, shelf, kept)

    async def digest(thread: str) -> Any:
        done = await agent.run("look it up", user="u", thread=thread, run_timeout=30)
        assert done.status is RunStatus.SUCCESS, done.error
        [call] = kept.calls
        return call.model_dump().get("spec_digest")

    first, again = await digest("t1"), await digest("t2")
    assert isinstance(first, str) and first == again, (first, again)
    shelf.set(lookup=True, more=True, side_effects="write")
    now[0] += toolbox.TOOLS_TTL_SECONDS + 1
    assert await digest("t3") not in (first, None)


async def test_a_paused_runs_stored_journal_keeps_the_shape_of_the_tool_its_call_used(
    harness: Harness, tmp_path: Path
) -> None:
    """The journal a paused run stores (its checkpoint), what its resume reads: the call that
    ran names the shape of its tool there too (``spec_digest``)."""
    shelf = Shelf()
    shelf.set(lookup=True, more=True, counts="destructive")
    plan: list[Call] = [(NAMED, {"q": "a"}), ("box-count", {"q": "b"})]
    agent = await built(harness, "react", tmp_path, shelf, plan=plan)
    paused = await agent.run("look it up, then count", user="u", thread="t", run_timeout=30)
    assert paused.status is RunStatus.PAUSED, (paused.status, paused.error)
    journal = await journal_of(harness.runs, await harness.runs.get(paused.run_id))
    [call] = [c for c, _ in journal.trajectory if c.tool == NAMED]
    assert call.model_dump().get("spec_digest") == bridge.spec_digest(shelf.tools[0].spec)


#: what the server does to ``box-lookup`` while the run waits for a person's approval of it
WHILE_PAUSED: Final[dict[str, dict[str, Any]]] = {
    "reshaped": {"lookup": True, "side_effects": "destructive", "q": "integer"},
    "removed": {"lookup": False},
}


@pytest.mark.parametrize("change", WHILE_PAUSED)
@pytest.mark.parametrize("adapter", ["claude", "kimi"])
async def test_an_approved_call_whose_tool_changed_while_paused_is_refused_plainly_on_a_cli(
    harness: Harness,
    adapter: str,
    change: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CLI's call of a destructive tool waits for approval; the source reshapes the tool (its
    argument now an integer) or stops listing it, and the listing goes stale; approved, the
    call is refused — the model reads why — and nothing runs at the source, nothing hangs."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])
    shelf = Shelf()
    shelf.set(lookup=True, side_effects="destructive")
    agent = await built(harness, adapter, tmp_path, shelf)
    paused = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    shelf.set(**WHILE_PAUSED[change])
    now[0] += toolbox.TOOLS_TTL_SECONDS + 1
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
    assert done.status is RunStatus.SUCCESS, (done.status, done.error)
    # gone: the harness's refusal, or Claude's SDK's own (its server made again without it)
    said = ("integer",) if change == "reshaped" else (f"no tool named {NAMED!r}", "not found")
    assert any(s in str(done.answer) for s in said), done.answer
    assert shelf.ran == []


@pytest.mark.parametrize("change", WHILE_PAUSED)
@pytest.mark.parametrize("adapter", BUILT_WITH)
async def test_an_approved_call_whose_tool_changed_while_paused_is_refused_on_a_built_graph(
    harness: Harness,
    adapter: str,
    change: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A graph built with the harness's tools pauses on its call of a destructive tool; the
    source reshapes the tool or stops listing it while the run waits, and the listing goes
    stale; approved, the call is decided by the tool as the run lists it now (the graph's
    tool is as it was built): refused — the model reads why — and nothing runs at the
    source."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])
    shelf = Shelf()
    shelf.set(lookup=True, side_effects="destructive")
    agent = await built(harness, adapter, tmp_path, shelf)
    paused = await agent.run("look it up", user="u", thread="t", run_timeout=30)
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    shelf.set(**WHILE_PAUSED[change])
    now[0] += toolbox.TOOLS_TTL_SECONDS + 1
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
    assert done.status is RunStatus.SUCCESS, (done.status, done.error)
    said = "integer" if change == "reshaped" else f"no tool named {NAMED!r}"
    assert said in str(done.answer), done.answer
    assert shelf.ran == []
