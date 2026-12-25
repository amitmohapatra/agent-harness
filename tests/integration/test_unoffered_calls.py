"""A call of a tool the run does not offer — one the model made up, or one an earlier turn had —
is on the run's record on every arm, as any refused call is: its entries on the stream and one
step of the trajectory saying why (``bridge.REFUSED``: ``ToolNotFoundError``), with the words the
model read. The model goes on, and so does the run. No model is called."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import pytest
from agents import Agent, RunConfig, function_tool
from claude_agent_sdk import ClaudeAgentOptions
from openai.types.responses import ResponseCustomToolCall, ResponseFunctionToolCall

from tests.integration.test_acp import fake
from tests.integration.test_acp_background import END, LOOK
from tests.integration.test_claude_background_session import BACKGROUND, calls, child_of, when
from tests.integration.test_claude_background_session import options as background_options
from tests.integration.test_refusals_on_record import Kept
from tests.support.adapters import ARMS, CLI, options_of
from tests.support.arm import arm
from tests.support.openai_model import Items, ScriptedModel
from trellis import Harness, Hooks, Runtime, tool
from trellis.contracts import RunEventType, RunOutcome, RunStatus, ToolCall, ToolOutcome
from trellis.harness import fresh, trail
from trellis.harness.tools import bridge, toolbox
from trellis.harness.tools.sources import as_source

#: each arm whose framework runs a model's calls, and what it tells its model of one it has not
TOLD: Final = {
    "react": "beta is not a valid tool, try one of [",
    "react-deep": "beta is not a valid tool, try one of [",
    "middleware": "beta is not a valid tool, try one of [",
    "langgraph": "beta is not a valid tool, try one of [",
    "deepagents": "beta is not a valid tool, try one of [",
    "graph": "beta is not a valid tool, try one of [",
    "openai_agents": "Tool 'beta' not found.",
    "openai-sandbox": "Tool 'beta' not found.",
    "claude_agent_sdk": "Tool 'beta' not found",
    "kimi": 'Tool "mcp__trellis__beta" not found',
}
EVERY: Final = [
    pytest.param(n, marks=pytest.mark.host_execution) if n == "openai-sandbox" else n
    for n in sorted(TOLD)
]
CALLS: Final = (
    RunEventType.TOOL_CALL_START,
    RunEventType.TOOL_CALL_ARGS,
    RunEventType.TOOL_CALL_END,
    RunEventType.TOOL_CALL_RESULT,
)


@tool(side_effects="read")
def alpha(q: str = "") -> str:
    """Alpha."""
    return "alpha ran"


class Seen(Kept):
    """The trajectory, and every call the run's tool hooks were shown."""

    def __init__(self) -> None:
        super().__init__()
        self.hooked: list[str] = []

    async def before_tool(self, call: ToolCall) -> None:
        self.hooked.append(call.tool)

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
        self.hooked.append(call.tool)
        return outcome


async def streamed(agent: Any, **options: Any) -> list[Any]:
    return [e async for e in agent.stream("go", user="u", **options)]


def said_of(events: list[Any], name: str) -> list[Any]:
    """The stream's entries of the calls of ``name``."""
    refs = {e.tool_call_id for e in events
            if e.type is RunEventType.TOOL_CALL_START and e.data["tool"] == name}  # fmt: skip
    return [e for e in events if e.type in CALLS and e.tool_call_id in refs]


def said(output: Any) -> str:
    """A step's output in words (Kimi Code's is its text parts, as JSON)."""
    return str(output).replace('\\"', '"')


def not_offered(kept: Kept, name: str) -> list[tuple[ToolCall, ToolOutcome]]:
    """The steps of ``name``, each refused as a tool the run does not offer."""
    steps = [(c, o) for c, o in kept.trajectory if c.tool == name]
    assert all(o.metadata.get(bridge.REFUSED) == "ToolNotFoundError" for _, o in steps), steps
    return steps


@pytest.mark.parametrize("name", EVERY)
async def test_a_call_of_a_tool_the_run_does_not_offer_is_on_its_record(
    harness: Harness, tmp_path: Path, name: str
) -> None:
    plan = [("beta", {"q": "1"}), ("alpha", {"q": "2"})]
    target, tools = await ARMS[name](harness, [alpha], tmp_path, plan)
    kept = Seen()
    wrapped = harness.wrap(target, id="un", hooks=[kept], framework_options=options_of(target))
    events = await streamed(arm(wrapped, tools))
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1]
    assert "alpha ran" in str(events[-1].data["result"])  # the model went on
    entries = said_of(events, "beta")
    assert [e.type for e in entries] == list(CALLS), entries
    assert entries[1].data["args"] == {"q": "1"}
    assert entries[-1].data["status"] == "error" and TOLD[name] in said(entries[-1].data["output"])
    [(call, outcome)] = not_offered(kept, "beta")
    assert call.args == {"q": "1"} and TOLD[name] in said(outcome.output), outcome
    # as every call refused before it is decided: no hook saw it, and it is no call spent
    assert set(kept.hooked) == {"alpha"} and events[-1].data["spent"]["tool_calls"] == 1
    assert await steps_of(harness, events[-1].run_id) == [*GONE, ("alpha", None)]


@pytest.mark.parametrize("name", ["graph", "openai_agents"])
async def test_a_model_calling_it_over_and_over_is_stopped_as_any_loop_is(
    harness: Harness, tmp_path: Path, name: str
) -> None:
    """Where the harness words what the model reads, the third call in a row is refused as a
    loop, as a harness tool's is."""
    target, tools = await ARMS[name](harness, [alpha], tmp_path, [("beta", {"q": "1"})] * 3)
    kept = Kept()
    events = await streamed(arm(harness.wrap(target, id="loops", hooks=[kept]), tools))
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1]
    whys = [o.metadata[bridge.REFUSED] for _, o in kept.trajectory]
    assert whys == ["ToolNotFoundError", "ToolNotFoundError", bridge.REPEATED]
    assert str(kept.trajectory[-1][1].output) in str(events[-1].data["result"])  # as it read


# ------------------------------------------------------------------------- OpenAI Agents
@pytest.mark.parametrize("words", ["Only alpha exists.", None], ids=["worded", "default"])
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
async def test_the_teams_own_words_for_it_are_what_the_model_reads_and_the_record_says(
    harness: Harness, words: str | None, sync: bool
) -> None:
    asked: list[tuple[str, str]] = []

    def formatter(args: Any) -> str | None:
        asked.append((args.kind, args.tool_name))
        return words

    async def later(args: Any) -> str | None:
        return formatter(args)

    model = ScriptedModel([("beta", {"q": "1"}), "done"])
    config = RunConfig(tool_error_formatter=formatter if sync else later)
    kept = Kept()
    agent = harness.wrap(Agent(name="a", model=model), id="worded", hooks=[kept])
    done = await agent.run("go", user="u", framework_options={"run_config": config})
    assert done.status is RunStatus.SUCCESS, done.error
    read = words or "Tool 'beta' not found."
    [(_, outcome)] = not_offered(kept, "beta")
    assert outcome.output == read and read in json.dumps(model.inputs[1], default=str)
    assert asked == [("tool_not_found", "beta")]


async def test_the_teams_formatter_that_fails_loses_no_record(harness: Harness) -> None:
    def broken(args: Any) -> str:
        raise ValueError("no words")

    model = ScriptedModel([("beta", {"q": "1"}), "done"])
    kept = Kept()
    agent = harness.wrap(Agent(name="a", model=model), id="broken", hooks=[kept])
    options = {"run_config": RunConfig(tool_error_formatter=broken)}
    done = await agent.run("go", user="u", framework_options=options)
    assert done.status is RunStatus.SUCCESS, done.error
    [(_, outcome)] = not_offered(kept, "beta")
    assert outcome.output == "Tool 'beta' not found."  # the SDK's, as without the harness


async def test_a_made_up_patch_call_is_recorded_by_the_name_the_model_called(
    harness: Harness,
) -> None:
    """The SDK is handed such a call under another name (``openai_sdk._plain_item``)."""
    call = ResponseCustomToolCall(
        call_id="call_c", input="+hi", name="apply_patch", type="custom_tool_call"
    )
    kept = Kept()
    model = ScriptedModel([Items(call), "done"])
    agent = harness.wrap(Agent(name="a", model=model), id="patch", hooks=[kept])
    done = await agent.run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    [(made, _)] = not_offered(kept, "apply_patch")
    assert made.args == {"input": "+hi"}


async def test_an_agent_tools_agent_calling_one_has_it_on_record(harness: Harness) -> None:
    @function_tool
    def look() -> str:
        """Look."""
        return "seen"

    made = ResponseFunctionToolCall(
        call_id="in_1", name="beta", arguments="{}", type="function_call"
    )
    inner = Agent(name="inner", model=ScriptedModel([Items(made), "inner done"]), tools=[look])
    helper = inner.as_tool(tool_name="ask_inner", tool_description="Ask.")
    outer = Agent(
        name="outer", model=ScriptedModel([("ask_inner", {"input": "go"}), "done"]), tools=[helper]
    )
    events = await streamed(harness.wrap(outer, id="nested"))
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1]
    assert [e.type for e in said_of(events, "beta")] == list(CALLS)


# ------------------------------------------------------------------------- Claude Code
def claude(tmp_path: Path, steps: list[Any]) -> ClaudeAgentOptions:
    env = {
        "FAKE_CLAUDE_SCRIPT": json.dumps(steps),
        "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
        "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
    }
    return ClaudeAgentOptions(cli_path=CLI, cwd=str(tmp_path), env=env)


async def test_a_built_in_claude_code_does_not_offer_is_on_record(
    harness: Harness, tmp_path: Path
) -> None:
    """Refused inside the CLI: no hook of the harness's sees it, only its result."""
    made = {"builtin": "WebSearch", "args": {"query": "x"}}
    target = claude(tmp_path, [made, {"text": "went on"}])
    target.disallowed_tools = ["WebSearch"]
    kept = Kept()
    events = await streamed(harness.wrap(target, id="off", hooks=[kept]))
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1]
    assert [e.type for e in said_of(events, "WebSearch")] == list(CALLS)
    [(call, outcome)] = not_offered(kept, "WebSearch")
    assert call.args == {"query": "x"} and "No such tool available" in str(outcome.output)


@pytest.mark.parametrize("denies", [True, False], ids=["denied", "fails"])
async def test_a_call_claude_code_offers_is_recorded_as_it_was(
    harness: Harness, tmp_path: Path, denies: bool
) -> None:
    """One a hook denied, or that failed as it ran, has its own step and no other."""
    (tmp_path / "a.txt").write_text("a")
    made = {"builtin": "Read", "args": {"file_path": str(tmp_path / "a.txt")}, "fails": "no"}

    class Denies(Kept):
        async def before_tool(self, call: ToolCall) -> Any:
            from trellis import Deny

            return Deny("not here") if denies else None

    kept = Denies()
    target = claude(tmp_path, [made, {"text": "went on"}])
    events = await streamed(harness.wrap(target, id="offered", hooks=[kept]))
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1]
    if not denies:  # one that failed: its framework's call, reported once
        assert [e.type for e in said_of(events, "Read")] == list(CALLS)
    whys = [o.metadata.get(bridge.REFUSED) for c, o in kept.trajectory if c.tool == "Read"]
    assert whys == (["Denied"] if denies else [])


async def test_a_subagents_call_of_one_is_its_own_runs(harness: Harness, tmp_path: Path) -> None:
    steps = [
        {"agent": "general-purpose", "prompt": "look", "steps": [
            {"tool": "beta", "args": {"q": "1"}}, {"text": "nothing"}]},
        {"text": "went on"},
    ]  # fmt: skip
    events = await streamed(arm(harness.wrap(claude(tmp_path, steps), id="sub"), [alpha]))
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1]
    assert [e.type for e in said_of(events, "beta")] == list(CALLS)


# ------------------------------------------------------------------------- a refused call
@pytest.mark.parametrize("name", EVERY)
async def test_a_call_a_hook_denies_is_as_it_was(
    harness: Harness, tmp_path: Path, name: str
) -> None:
    """A call the run offers and refuses otherwise: its one step, of its own reason."""

    class Denies(Kept):
        async def before_tool(self, call: ToolCall) -> Any:
            from trellis import Deny

            return Deny("not here")

    kept: Hooks = Denies()
    target, tools = await ARMS[name](harness, [alpha], tmp_path, [("alpha", {"q": "1"})])
    wrapped = harness.wrap(target, id="den", hooks=[kept], framework_options=options_of(target))
    events = await streamed(arm(wrapped, tools))
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1]
    assert [e.type for e in said_of(events, "alpha")] == list(CALLS)
    whys = [o.metadata.get(bridge.REFUSED) for _, o in kept.trajectory]
    assert whys == ["Denied"]


# ------------------------------------------------------------------------- a kept process
class Source:
    """A tool source whose tools change between turns."""

    def __init__(self, *has: Any) -> None:
        self.has = list(has)

    async def resolve(self) -> list[Any]:
        return [t for f in self.has for t in await as_source(f).resolve()]


@tool(side_effects="read")
def beta(q: str = "") -> str:
    """Beta."""
    return "beta ran"


@pytest.fixture
def later(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """The sources' listings are stale from now on."""
    now = [1000.0]
    monkeypatch.setattr(fresh, "_now", lambda: now[0])

    def pass_on() -> None:
        now[0] += toolbox.TOOLS_TTL_SECONDS + 1

    return pass_on


CHAT: Final[dict[str, Any]] = {"user": "u1", "thread": "chat"}


async def steps_of(harness: Harness, run_id: str) -> list[tuple[str, str | None]]:
    """The tool and the error class of each step the run's record keeps."""
    record = await harness.runs.get(run_id, tenant="default")
    assert record is not None
    kept = await trail.read(harness.runs.artifacts, record)
    return [(s["tool"], s.get("error_class")) for s in (kept or {}).get("steps", [])]


GONE: Final = [("beta", "ToolNotFoundError")]


@pytest.mark.host_execution
@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_a_tool_a_kept_process_still_lists_is_refused_on_record_once(
    harness: Harness, tmp_path: Path, later: Callable[[], None], cli: str
) -> None:
    """While work goes on in its background the process lists what it did as it started: a call
    of a tool the turn has no more reaches the harness, which answers it (``NO_TOOL``)."""
    source, call = Source(alpha, beta), {"tool": "beta", "args": {"q": "1"}}
    if cli == "claude":
        turns = [[BACKGROUND, {"text": "started"}], [call, {"text": "read: {last}"}]]
        target: Any = background_options(tmp_path, turns)
    else:
        work = {"agent": LOOK, "background": {"after": 30.0, "result": "never"}}
        target = fake(tmp_path, [work, {"text": "started"}, END, call, {"text": "read: {last}"}])
    agent = arm(harness.wrap(target, id=f"lost-{cli}"), [source])
    assert (await agent.run("look", **CHAT)).status is RunStatus.SUCCESS
    source.has = [alpha]
    later()
    second = await agent.run("and beta?", **CHAT)
    assert second.answer == "read: no tool named 'beta'", second
    assert await steps_of(harness, second.run_id) == GONE


class Ended(Hooks):
    """Each run's steps as it ended: the tool and why it was refused."""

    def __init__(self) -> None:
        self.steps: dict[str, list[tuple[str, str | None]]] = {}

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        kept = run.replay.journal.trajectory
        self.steps[run.run_id] = [(c.tool, o.metadata.get(bridge.REFUSED)) for c, o in kept]


@pytest.mark.host_execution
async def test_a_background_subagents_call_of_one_is_on_its_own_runs_record(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code's: its attempt is served its own messages."""
    ended = Ended()
    target = background_options(tmp_path, [[BACKGROUND, {"text": "started"}]])
    agent = arm(harness.wrap(target, id="bg-claude", hooks=[ended]), [alpha])
    first = await agent.run("look", **CHAT)
    child = await child_of(harness, first.run_id)
    said = await calls(tmp_path, {"tool": "beta", "args": {"q": "1"}})
    assert not said["ok"]
    (tmp_path / "tasks" / "t1.done").write_text("looked")
    await when(harness, child.run_id, RunStatus.SUCCESS)
    assert first.run_id in ended.steps  # the turn's own, with no step of its child's
    assert {run_id: steps for run_id, steps in ended.steps.items() if steps} == {child.run_id: GONE}


@pytest.mark.host_execution
async def test_a_kimi_background_subagents_call_of_one_is_on_its_own_runs_record(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi Code's: ACP shows none of its calls, its log does."""
    ended = Ended()
    asks = {"tool": "beta", "args": {"q": "1"}}
    work = {"agent": LOOK, "background": {"after": 0.3, "asks": asks, "result": "looked"}}
    agent = arm(
        harness.wrap(fake(tmp_path, [work, {"text": "started"}]), id="bg-kimi", hooks=[ended]),
        [alpha],
    )
    first = await agent.run("look", **CHAT)
    child = await child_of(harness, first.run_id)
    await when(harness, child.run_id, RunStatus.SUCCESS)
    assert first.run_id in ended.steps  # the turn's own, with no step of its child's
    assert {run_id: steps for run_id, steps in ended.steps.items() if steps} == {child.run_id: GONE}
