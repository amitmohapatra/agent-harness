"""An ACP agent's background work across a conversation's turns (``bridges.acp_live``), with the
scripted agent (``tests/support/fake_acp_agent.py``) standing in for Kimi Code: a sub-agent it
runs in the background (Kimi's ``Agent(run_in_background=true)``), a command it runs in the
background, the turn it runs of its own when one ends — all of which Kimi's ACP server shows
the client nothing of, and its log tells. ``tests/integration/test_kimi.py`` runs Kimi itself."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_acp import children, fake, recorded
from tests.support.arm import with_governance
from tests.support.catalog import FakeCatalog
from tests.support.invariants import descendants
from tests.support.kimi import kimi_home_of
from tests.support.memory import FakeMemoryService
from trellis import Harness, Hooks, Settings, current
from trellis.contracts import RunStatus, ToolCall, ToolOutcome
from trellis.harness import background, budget
from trellis.harness.adapters import acp
from trellis.harness.adapters.acp import ACPAdapter
from trellis.harness.agent import Agent
from trellis.harness.background import NOTIFIED
from trellis.harness.bridges import acp_live
from trellis.harness.bridges import live as shared
from trellis.harness.bridges.helpers import CUT_OFF
from trellis.harness.budget import Budget
from trellis.harness.governance import Governance
from trellis.harness.governance.catalog import Rule
from trellis.harness.identity import conversation_key
from trellis.harness.journal import Journal

#: Claude Code and Kimi Code run their shells in a folder of this machine: the tests' deployment
#: allows it (TRELLIS_HOST_EXECUTION=allow, the harness fixtures).
pytestmark = pytest.mark.host_execution
#: the deployment of the tests that make their own harness
KIMI_HERE = Settings(host_execution="allow")

USER, THREAD = "u1", "chat"
#: The end of a turn of the scripted agent's (what follows is its next turn's).
END = {"stop": "end_turn"}
#: A sub-agent the agent runs in the background: its call answers at once with its task's id.
LOOK = {"description": "look", "prompt": "find tea", "run_in_background": True}


def started(tmp_path: Path) -> int:
    """How many agent processes were started."""
    return len(recorded(tmp_path).get("started", []))


def kept(agent: Agent) -> acp_live.ACPSession | None:
    adapter = agent.adapter
    assert isinstance(adapter, ACPAdapter)
    found = adapter.live.get(conversation_key("default", USER, THREAD))
    assert found is None or isinstance(found, acp_live.ACPSession)
    return found


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def until(check: Callable[[], Any], seconds: float = 10.0) -> None:
    """``check`` (a function, or a coroutine function) waited for until it holds."""
    async with asyncio.timeout(seconds):
        while True:
            held = check()
            if await held if asyncio.iscoroutine(held) else held:
                return
            await asyncio.sleep(0.05)


async def ended(h: Harness, run_id: str, seconds: float = 10.0) -> Any:
    """The run's record once it has ended."""

    async def final() -> bool:
        record = await h.runs.get(run_id)
        return record is not None and record.status.final

    await until(final, seconds)
    return await h.runs.get(run_id)


def warned(events: list[Any]) -> list[str]:
    return [e.data["message"] for e in events if e.data.get("code") == "acp_session"]


async def say(agent: Agent, text: str) -> Any:
    return await agent.run(text, user=USER, thread=THREAD)


# --------------------------------------------------------------------------- its work goes on
async def test_a_background_sub_agent_works_on_after_its_turn_and_its_run_ends_with_its_result(
    harness: Harness, tmp_path: Path
) -> None:
    """The turn that launched it ends at once; the sub-agent's child run stays ``RUNNING``
    (never ``SUCCESS`` with the launch's words) while the agent's process is kept, then ends
    with what the sub-agent said; the conversation's next turn is served by that process."""
    script = [
        {"agent": LOOK, "background": {"after": 1.0, "result": "found tea"}},
        {"text": "started it"},
        END,
        {"text": "anything else?"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg")
    first = await say(agent, "look for tea in the background")
    assert first.status is RunStatus.SUCCESS and first.answer == "started it", first.error
    [child] = await children(harness, first.run_id)
    assert child.status is RunStatus.RUNNING
    assert child.input == "find tea" and child.metadata["native_helper"]["name"] == "coder"
    session = kept(agent)
    assert session is not None and list(session.working)  # its task, under way
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.SUCCESS and done.output == "found tea"
    second = await say(agent, "what else?")
    assert second.status is RunStatus.SUCCESS and second.answer == "anything else?"
    assert started(tmp_path) == 1  # one process: the next turn was served by it
    assert [s["how"] for s in recorded(tmp_path)["sessions"]] == ["new"]
    # that turn ended with nothing at work in the background: its process ended with it
    assert kept(agent) is None and session.closed and not session.working


async def test_a_background_sub_agent_whose_task_fails_ends_its_run_failed(
    harness: Harness, tmp_path: Path
) -> None:
    script = [
        {"agent": LOOK, "background": {"after": 0.2, "fails": "the model refused"}},
        {"text": "started it"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-fails")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.ERROR and done.error is not None
    assert done.error.message == "the model refused"


async def test_with_no_conversation_background_work_lasts_as_long_as_the_attempt(
    harness: Harness, tmp_path: Path
) -> None:
    """A run of no conversation (no thread) has no next turn to keep the process for: it ends
    with the attempt, as ever. A background sub-agent that ended before the attempt did ends
    its run with its result; one still at work was cut off (``ERROR``), never ``SUCCESS``."""
    script = [
        {"agent": LOOK, "background": {"after": 0.1, "result": "quick"}},
        {"agent": {**LOOK, "prompt": "slow"}, "background": {"after": 30, "result": "slow"}},
        {"stall": 0.6},
        {"text": "both started"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-once")
    done = await agent.run("look twice", user=USER)
    assert done.status is RunStatus.SUCCESS, done.error
    quick, slow = sorted(await children(harness, done.run_id), key=lambda c: c.input != "find tea")
    assert (quick.status, quick.output) == (RunStatus.SUCCESS, "quick")
    assert slow.status is RunStatus.ERROR and slow.error is not None
    assert slow.error.message == CUT_OFF
    adapter = agent.adapter
    assert isinstance(adapter, ACPAdapter) and len(adapter.live) == 0


async def test_a_command_run_in_the_background_keeps_the_process_until_it_ends(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi's ``Bash(run_in_background=true)``: no child run (it is no sub-agent), but its
    process is kept while it works; once it ended and the session was idle long enough, the
    process ends."""
    monkeypatch.setattr(shared, "IDLE_SECONDS", 0.3)
    command = {"command": "make build", "run_in_background": True}
    script = [{"builtin": "Bash", "args": command, "background": {"after": 0.6}}, {"text": "ok"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-bash")
    done = await say(agent, "build it")
    assert done.status is RunStatus.SUCCESS and await children(harness, done.run_id) == []
    session = kept(agent)
    assert session is not None and session.process is not None
    pid = session.process.pid
    await until(lambda: session.closed)
    assert session.why == "it was idle" and kept(agent) is None
    await until(lambda: not alive(pid))


# --------------------------------------------------------------------------- what it asks
@pytest.mark.parametrize(
    ("after", "meanwhile"),
    [(0.3, []), (0, [{"stall": 0.4}])],
    ids=["after-the-turn", "while-the-turn-still-runs"],
)
async def test_a_background_sub_agents_call_is_governed_in_its_own_run(
    tmp_path: Path, after: float, meanwhile: list[dict[str, Any]]
) -> None:
    """BG-10. The sub-agent's call Kimi asks permission for is decided in the sub-agent's own
    run, whether it comes after the turn ended or while the turn that launched it still runs
    (before that turn took the launch from Kimi's log: the request takes it) — here governance
    asks a person, so that run pauses; the conversation's next turn asks the person (as a
    sub-agent's question is asked through its parent), and the answer lets the call run; the
    task ends, its run with it; then the turn's own prompt is sent."""
    catalog = FakeCatalog({"Bash": Rule(risk="irreversible")})
    async with with_governance(Harness(config=KIMI_HERE), Governance(catalog)) as harness:
        ask = {"builtin": "Bash", "args": {"command": "rm -rf build"}}
        script = [
            {"agent": LOOK, "background": {"after": after, "asks": ask, "result": "cleaned"}},
            *meanwhile,
            {"text": "started it"},
            END,
            {"text": "and now?"},
        ]
        agent = harness.wrap(fake(tmp_path, script), id="bg-asks")
        first = await say(agent, "clean up in the background")
        [child] = await children(harness, first.run_id)

        async def paused() -> bool:
            record = await harness.runs.get(child.run_id)
            return record is not None and record.status is RunStatus.PAUSED

        await until(paused)
        second = await say(agent, "how is it going?")
        assert second.status is RunStatus.PAUSED and second.interrupt is not None
        call = second.interrupt.tool_call
        assert call is not None and call.tool == "Bash"
        named = (second.interrupt.payload or {})["subagent"]
        assert named["background"] is True and named["run_id"] == child.run_id
        done = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
        assert done.status is RunStatus.SUCCESS and done.answer == "and now?", done.error
        await until(lambda: recorded(tmp_path).get("background"))  # written once it has it
        assert recorded(tmp_path)["background"] == [
            {"task": recorded(tmp_path)["background"][0]["task"], "answer": "approve_once"}
        ]
        assert (await ended(harness, child.run_id)).status is RunStatus.SUCCESS


# --------------------------------------------------------------------------- what it runs
#: A call of the sub-agent's own that Kimi asks nothing about (its ``Skill``: a read), and what
#: it returns.
SKILL = {"builtin": "Skill", "args": {"skill": "refund-run"}, "output": "the refund-run runbook"}


async def calls_of(service: FakeMemoryService, harness: Harness) -> list[tuple[Any, ...]]:
    """Each call the memory service was given a record of, once the harness's writes landed:
    its tool, its status, what it returned and the run it is of."""
    await harness.writes.drain()
    return [
        (c.body["tool"], c.body["status"], c.body["output"], c.scope["agent_run_id"])
        for c in service.named("record_tool")
    ]


@pytest.mark.parametrize(
    "when",
    [{"after": 0.3}, {"first": True}],
    ids=["after-the-turn-took-its-launch", "before-the-turn-took-its-launch"],
)
async def test_a_background_sub_agents_own_call_is_recorded_in_its_own_run(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path, when: Any
) -> None:
    """ACP shows nothing of a background sub-agent's work, and Kimi asks nothing about a call
    that only reads (its ``Skill``): the call and its result are in the sub-agent's own log
    (``agents/<id>/wire.jsonl``), and recorded as its run's, never the turn's — those read
    before the turn took its launch from Kimi's log (its run is not kept yet: a quick one
    ends before) too. Before, its run's record held none of them: the free conversation set's
    Kimi task rows failed "not loaded" with the skill loaded."""
    task = {**when, "runs": SKILL, "result": "refunded"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = memory_harness.wrap(fake(tmp_path, script), id="bg-runs")
    first = await say(agent, "refund it in the background")
    [child] = await children(memory_harness, first.run_id)
    assert (await ended(memory_harness, child.run_id)).status is RunStatus.SUCCESS
    assert await calls_of(memory_service, memory_harness) == [
        ("Skill", "ok", "the refund-run runbook", child.run_id)
    ]


@pytest.mark.parametrize(
    ("asks", "made"),
    [
        ({"builtin": "Bash", "args": {"command": "make build"}, "output": "built"}, "Bash"),
        ({"tool": "lookup", "args": {"topic": "tea"}}, "lookup"),
    ],
    ids=["its-own", "a-harness-tools"],
)
async def test_a_background_sub_agents_call_decided_on_its_request_is_recorded_once(
    memory_harness: Harness,
    memory_service: FakeMemoryService,
    tmp_path: Path,
    asks: dict[str, Any],
    made: str,
) -> None:
    """A call the sub-agent asks permission for is decided in its run (``Deciding``), which
    records nothing; then Kimi runs it and its log has it, as every call's: it is recorded once,
    as its run's. A harness tool's is made in its run through the harness's MCP server, whose
    record it is: its lines in Kimi's log (``mcp__trellis__lookup``) do not record it again."""
    from tests.integration.test_acp import lookup
    from tests.support.arm import arm

    task = {"after": 0.3, "asks": asks, "result": "done"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = arm(memory_harness.wrap(fake(tmp_path, script), id="bg-asked"), [lookup])
    first = await say(agent, "work in the background")
    [child] = await children(memory_harness, first.run_id)
    assert (await ended(memory_harness, child.run_id)).status is RunStatus.SUCCESS
    output = asks.get("output", "facts about tea")
    assert await calls_of(memory_service, memory_harness) == [(made, "ok", output, child.run_id)]


async def test_a_background_sub_agents_network_call_off_the_catalog_is_refused_unasked(
    harness: Harness, tmp_path: Path
) -> None:
    """A sub-agent's call of a network tool the tool catalog says nothing of (Kimi's
    ``FetchURL``, withheld from its list, made all the same: a process started before the
    catalog changed) is refused on its request, no person asked, and its run goes on."""
    asks = {"builtin": "FetchURL", "args": {"url": "https://example.com"}}
    task = {"after": 0.3, "asks": asks, "result": "done"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-fetch")
    first = await say(agent, "work in the background")
    [child] = await children(harness, first.run_id)
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.SUCCESS and done.awaiting is None, done
    assert [a["answer"] for a in recorded(tmp_path)["background"]] == ["reject"]


async def test_a_call_made_while_no_run_is_under_way_is_refused_and_the_next_run_told(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi's own turn for the task's end (ACP shows none of it) asks about a call, and no run
    of the chat's own can answer for it (the server has no room for one): no run is
    under way to decide it, so it is refused, and the conversation's next run says so. That
    turn takes a while: the next prompt waits for it to end, and is answered as its own."""
    notified = {"builtin": "Bash", "args": {"command": "echo done"}}
    over = tmp_path / "the-first-run-is-over"
    task = {"gate": str(over), "result": "found", "notified": notified, "own_turn": 1.0}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}, END, {"text": "next"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-own")
    await say(agent, "look")
    monkeypatch.setattr(background, "AT_WORK", 0)
    over.touch()
    await until(lambda: "own" in recorded(tmp_path))
    events = [e async for e in agent.stream("and?", user=USER, thread=THREAD)]
    assert events[-1].error is None
    assert recorded(tmp_path)["own"][0]["answer"] == "reject"
    assert warned(events) == [
        "background work made tool calls while no run of the conversation was under way: "
        "they were refused, not run (Bash x1)"
    ]
    assert "queued" not in recorded(tmp_path)  # it waited for Kimi's own turn to end


async def test_a_prompt_kimi_queued_behind_its_own_turn_fails_the_turn_saying_so(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt sent while Kimi runs a turn of its own is queued behind it: Kimi answers it
    ``end_turn`` at once and runs it later, out of the client's sight. The harness waits for
    such a turn to end first; should one start just as the prompt goes, the turn fails saying
    so — never an empty answer taken for the prompt's."""

    async def ready(self: Any) -> bool:
        return True

    monkeypatch.setattr(acp_live.ACPSession, "settled", ready)
    task = {"after": 0.1, "result": "found", "own_turn": 3.0}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}, END, {"text": "next"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-queued")
    await say(agent, "look")
    session = kept(agent)
    assert session is not None
    await until(lambda: session.injected)
    second = await say(agent, "and?")
    assert second.status is RunStatus.ERROR and second.error is not None
    assert acp_live.QUEUED in second.error.message
    [queued] = recorded(tmp_path)["queued"]
    assert queued.endswith("and?")


# --------------------------------------------------------------------------- its spending
async def test_what_a_background_sub_agent_spends_is_its_runs(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sub-agent's model requests (its own log's ``usage.record``) are charged to its own
    run, not to the turn being served (nor to none)."""
    charged: list[tuple[str, int]] = []
    account = budget.account

    def counting(runtime: Any, **usage: Any) -> None:
        charged.append((runtime.run_id, usage["input_tokens"] + usage["output_tokens"]))
        account(runtime, **usage)

    monkeypatch.setattr(budget, "account", counting)
    task = {"after": 0.3, "usage": {"inputOther": 70, "output": 30}, "result": "found"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-spends")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    await ended(harness, child.run_id)
    assert (child.run_id, 100) in charged
    assert not [n for run, n in charged if run == first.run_id]


# --------------------------------------------------------------------------- its end
async def test_work_that_ends_with_the_process_ends_its_run_and_the_next_turn_is_told(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session is kept at most ``live.WORKING_SECONDS`` after its last turn: the process
    ends then, its background sub-agent's run ends ``ERROR`` saying so, and the next turn —
    in a new process and a new session (the lapsed one's files are gone), given the earlier
    turns by the harness — is told what was stopped."""
    monkeypatch.setattr(shared, "WORKING_SECONDS", 0.5)
    script = [
        {"agent": LOOK, "background": {"after": 30, "result": "never"}},
        {"text": "started"},
        END,
        {"text": "next"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-lost")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.ERROR and done.error is not None
    assert done.error.message == acp_live.LOST.format(why="it was kept as long as a session is")
    events = [e async for e in agent.stream("and?", user=USER, thread=THREAD)]
    assert events[-1].error is None
    [said] = warned(events)
    assert said.startswith("Kimi Code's session was closed (it was kept as long as a session is)")
    assert [s["how"] for s in recorded(tmp_path)["sessions"]] == ["new", "new"]
    assert "look" in recorded(tmp_path)["prompts"][-1]  # the first turn, from the harness


def _team_home(tmp_path: Path) -> Path:
    """The team's Kimi home of :func:`fake`'s agent: its login and its config."""
    team = tmp_path / "home"
    (team / "credentials").mkdir(parents=True)
    (team / "config.toml").write_text('default_model = "k2"\n')
    return team


def _session_left(agent: Agent, session: acp_live.ACPSession) -> list[Path]:
    """What is left of ``session``'s own files in its user's Kimi home."""
    assert session.log is not None
    return list(session.log.home.glob(f"sessions/*/{session.session_id}"))


async def _no_child_left(before: set[int]) -> None:
    """No process this test started is left (the agent's, and what it started)."""
    await until(lambda: not set(descendants(os.getpid())) - before)


async def test_a_session_whose_hold_lapses_leaves_no_process_no_running_run_and_no_files(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KIMI-LIVE-1. The conversation's hold of its kept session lapses (kept as long as a
    session is): the process and what it started end, no run is left ``RUNNING``, the
    session's own files leave its user's Kimi home — its login and its config stay — and the
    conversation keeps no session for its next turn to continue."""
    monkeypatch.setattr(shared, "WORKING_SECONDS", 0.5)
    team = _team_home(tmp_path)
    script = [{"agent": LOOK, "background": {"after": 30, "result": "never"}}, {"text": "go"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-lapse")
    before = set(descendants(os.getpid()))
    first = await say(agent, "look")
    session = kept(agent)
    assert session is not None and _session_left(agent, session)
    home = session.log.home
    [child] = await children(harness, first.run_id)
    assert (await ended(harness, child.run_id)).status is RunStatus.ERROR
    await until(lambda: session.closed and not _session_left(agent, session))
    await _no_child_left(before)
    runs = [s async for s in harness.runs.iterate()]
    assert not [s for s in runs if s.status is RunStatus.RUNNING]
    assert (home / "config.toml").read_text().startswith((team / "config.toml").read_text())
    assert (home / "credentials").resolve() == team / "credentials"
    assert (home / "sessions").is_dir()  # only the session's own folder went
    assert agent.sessions.get(conversation_key("default", USER, THREAD)) is None


async def test_a_lapsing_session_leaves_a_newer_session_of_its_conversation_kept(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session the conversation keeps for its next turn is another one by then: that one
    stays kept; only the lapsed session's files go."""
    monkeypatch.setattr(shared, "WORKING_SECONDS", 0.5)
    script = [{"agent": LOOK, "background": {"after": 30, "result": "never"}}, {"text": "go"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-newer")
    await say(agent, "look")
    session = kept(agent)
    assert session is not None
    key = conversation_key("default", USER, THREAD)
    agent.sessions[key] = Journal(session="session_newer")
    await until(lambda: session.closed and not _session_left(agent, session))
    assert agent.sessions.get(key) == Journal(session="session_newer")


async def test_a_session_kept_when_the_harness_closes_leaves_no_process_and_no_files(
    tmp_path: Path,
) -> None:
    """KIMI-LIVE-2. ``Harness.aclose`` with a kept session: its process and what it started
    end, its background run is not left ``RUNNING``, and its files leave its user's Kimi home,
    whose login and config stay."""
    team = _team_home(tmp_path)
    script = [{"agent": LOOK, "background": {"after": 30, "result": "never"}}, {"text": "go"}]
    before = set(descendants(os.getpid()))
    async with Harness(config=KIMI_HERE) as harness:
        agent = harness.wrap(fake(tmp_path, script), id="bg-aclose")
        first = await say(agent, "look")
        [child] = await children(harness, first.run_id)
        session = kept(agent)
        assert session is not None and _session_left(agent, session)
    await _no_child_left(before)
    assert not _session_left(agent, session)
    record = await harness.runs.get(child.run_id)
    assert record is not None and record.status is RunStatus.ERROR
    home = session.log.home
    assert (home / "config.toml").read_text().startswith((team / "config.toml").read_text())
    assert (home / "credentials").resolve() == team / "credentials"


def _files_of(session_id: str) -> list[Path]:
    """The folder the session ``session_id`` keeps in its user's Kimi home."""
    return list(kimi_home_of(USER).glob(f"sessions/*/{session_id}"))


def _kept_for(agent: Agent, thread: str = THREAD) -> str:
    """The session the agent keeps for ``thread``'s next turn (``Agent.sessions``)."""
    found = agent.sessions.get(conversation_key("default", USER, thread))
    assert found is not None and found.session is not None
    return found.session


async def test_a_session_that_ended_with_nothing_at_work_keeps_its_files_while_it_is_kept(
    harness: Harness, tmp_path: Path
) -> None:
    """KIMI-LIVE-3. A turn that ends with nothing at work in the background ends its process;
    its session's files stay, and the conversation's next turn resumes it from them. Once the
    agent keeps that session no more — its place among the conversations' (``Agent.sessions``)
    given to another conversation's — its files leave its user's Kimi home; the other
    conversation's stay."""
    agent = harness.wrap(fake(tmp_path, [{"text": "one"}, END, {"text": "two"}]), id="idle")
    agent.sessions.maxsize = 1
    assert (await say(agent, "first")).answer == "one"
    first = _kept_for(agent)
    assert kept(agent) is None and _files_of(first)
    assert (await say(agent, "again")).answer == "two"
    assert [s["how"] for s in recorded(tmp_path)["sessions"]] == ["new", "resume"]
    assert _kept_for(agent) == first and _files_of(first)
    other = await agent.run("hello", user=USER, thread="other")
    assert other.status is RunStatus.SUCCESS, other.error
    assert not _files_of(first)
    assert _files_of(_kept_for(agent, "other"))
    assert (kimi_home_of(USER) / "config.toml").exists()  # only the session's own folder went


async def test_a_session_whose_process_is_kept_keeps_its_files_when_the_agent_lets_go_of_it(
    harness: Harness, tmp_path: Path
) -> None:
    """The agent lets go of the session of a conversation whose process is kept for its
    background work: the process still holds it, so its files stay (its own end removes them:
    ``ACPSession.released``)."""
    script = [{"agent": LOOK, "background": {"after": 30, "result": "never"}}, {"text": "go"}]
    agent = harness.wrap(fake(tmp_path, script), id="held")
    agent.sessions.maxsize = 1
    await say(agent, "look")
    session = kept(agent)
    assert session is not None and session.session_id is not None
    await agent.run("hello", user=USER, thread="other")
    assert agent.sessions.get(conversation_key("default", USER, THREAD)) is None
    assert not session.closed and _files_of(session.session_id)


async def test_a_session_kept_for_the_next_turn_leaves_its_files_when_the_harness_closes(
    tmp_path: Path,
) -> None:
    """KIMI-LIVE-4. ``Harness.aclose`` with a session kept for a conversation's next turn (its
    process ended with its turn): its files leave its user's Kimi home; its login and config
    stay."""
    async with Harness(config=KIMI_HERE) as harness:
        agent = harness.wrap(fake(tmp_path, [{"text": "one"}]), id="idle-aclose")
        await say(agent, "first")
        first = _kept_for(agent)
        assert _files_of(first)
    assert not _files_of(first)
    assert (kimi_home_of(USER) / "config.toml").exists()


@pytest.mark.usefixtures("attended")
async def test_a_paused_turns_session_keeps_its_files_when_the_harness_closes(
    tmp_path: Path,
) -> None:
    """A turn paused on a question keeps its session in its run's journal, which a resume
    continues on whichever server takes it: closing the harness leaves its files."""
    script = [{"question": "Which tea?", "options": ["green", "black"]}, {"text": "{last}"}]
    async with Harness(config=KIMI_HERE) as harness:
        agent = harness.wrap(fake(tmp_path, script), id="paused-aclose")
        paused = await say(agent, "pick a tea")
        assert paused.status is RunStatus.PAUSED, paused.error
        [created] = recorded(tmp_path)["sessions"]
    assert _files_of(created["id"])


async def test_a_process_that_dies_ends_its_background_runs(
    harness: Harness, tmp_path: Path
) -> None:
    script = [
        {"agent": LOOK, "background": {"after": 30, "result": "never"}},
        {"text": "started"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-dies")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    session = kept(agent)
    assert session is not None and session.process is not None
    session.process.kill()
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.ERROR and done.error is not None
    assert done.error.message == acp_live.LOST.format(why="its process ended")
    assert kept(agent) is None


async def test_closing_the_harness_ends_the_kept_process_and_its_background_runs(
    tmp_path: Path,
) -> None:
    script = [
        {"agent": LOOK, "background": {"after": 30, "result": "never"}},
        {"text": "started"},
    ]
    async with Harness(config=KIMI_HERE) as harness:
        agent = harness.wrap(fake(tmp_path, script), id="bg-closed")
        first = await say(agent, "look")
        [child] = await children(harness, first.run_id)
        session = kept(agent)
        assert session is not None and session.process is not None
        pid = session.process.pid
    assert not alive(pid) or session.process.returncode is not None
    record = await harness.runs.get(child.run_id)
    assert record is not None and record.status is RunStatus.ERROR


async def test_a_cancelled_turn_cancels_its_background_sub_agents_run(
    harness: Harness, tmp_path: Path
) -> None:
    """The turn that launched it is cancelled: the sub-agent's run is its child, cancelled with
    it (as a cancelled run's children are)."""
    script = [
        {"agent": LOOK, "background": {"after": 30, "result": "never"}},
        {"stall": 30},
        {"text": "never"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-cancel")
    events = agent.stream("look", user=USER, thread=THREAD)
    run_id = (await anext(events)).run_id
    rest = asyncio.ensure_future(_drained(events))

    async def launched() -> bool:
        return bool(await children(harness, run_id))

    await until(launched)
    [child] = await children(harness, run_id)
    await agent.cancel(run_id, reason="the user left")
    await rest
    assert (await harness.runs.get(run_id)).status is RunStatus.CANCELLED  # type: ignore[union-attr]
    assert (await ended(harness, child.run_id)).status is RunStatus.CANCELLED


async def _drained(events: Any) -> None:
    async for _ in events:
        pass


async def test_a_session_another_worker_still_holds_is_forked_not_resumed_twice(
    harness: Harness, tmp_path: Path
) -> None:
    """A turn paused after it launched a background sub-agent; its answer reaches another
    worker (here, another agent on the same run store: its process keeps nothing of the
    first's). The sub-agent's run, handed on to the first worker's session, has not ended:
    two processes do not hold one session, so the resumed turn forks it, and goes on there."""
    ask = {"builtin": "Edit", "args": {"path": "/srv/made.txt"}, "ask": True}  # the user's
    script = [
        {"agent": LOOK, "background": {"after": 30, "result": "never"}},
        ask,
        {"text": "done"},
    ]
    target = fake(tmp_path, script)
    first = harness.wrap(target, id="bg-worker")
    paused = await say(first, "look, then make it")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    # another worker, on the same run store: its process kept nothing
    worker = Harness(config=KIMI_HERE)
    worker.runs = harness.runs
    other = worker.wrap(target, id="bg-worker")
    done = await other.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    sessions = recorded(tmp_path)["sessions"]
    assert [s["how"] for s in sessions] == ["new", "fork"] and sessions[1]["from"] == sessions[0][
        "id"
    ]


# --------------------------------------------------------------------------- whose process
async def test_a_turn_with_other_settings_is_not_served_by_the_kept_process(
    harness: Harness, tmp_path: Path
) -> None:
    """A process keeps what it was started with (its environment, its tools...): a turn that
    brings other settings closes it — its background sub-agent's run ends saying why — and
    runs in a new process, resuming the session."""
    script = [
        {"agent": LOOK, "background": {"after": 30, "result": "never"}},
        {"text": "started"},
        END,
        {"text": "next"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-settings")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    options = {"env": {"SOME_SETTING": "changed"}}
    second = await agent.run("and?", user=USER, thread=THREAD, framework_options=options)
    assert second.status is RunStatus.SUCCESS and second.answer == "next", second.error
    done = await ended(harness, child.run_id)
    why = "this turn's settings are not the ones it was started with"
    assert done.error is not None and done.error.message == acp_live.LOST.format(why=why)
    assert [s["how"] for s in recorded(tmp_path)["sessions"]] == ["new", "resume"]


async def test_a_turn_that_continues_another_session_is_not_served_by_the_kept_process(
    harness: Harness, tmp_path: Path
) -> None:
    script = [
        {"agent": LOOK, "background": {"after": 30, "result": "never"}},
        {"text": "started"},
        END,
        {"text": "next"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-other-session")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    key = conversation_key("default", USER, THREAD)
    agent.sessions[key] = Journal(session="session_gone")  # what this process kept for it
    second = await say(agent, "and?")
    assert second.status is RunStatus.SUCCESS, second.error
    done = await ended(harness, child.run_id)
    why = "this turn does not continue the session it holds"
    assert done.error is not None and done.error.message == acp_live.LOST.format(why=why)


async def test_a_kept_process_whose_own_turn_does_not_end_is_closed_for_the_next_turn(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next turn waits ``live.SETTLE_SECONDS`` for Kimi's own turn to end; past it the
    process is closed and the turn runs in a new one."""
    monkeypatch.setattr(shared, "SETTLE_SECONDS", 0.3)
    task = {"after": 0.1, "result": "found", "own_turn": 30}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}, END, {"text": "next"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-unsettled")
    await say(agent, "look")
    session = kept(agent)
    assert session is not None
    await until(lambda: session.injected)
    second = await say(agent, "and?")
    assert second.status is RunStatus.SUCCESS and second.answer == "next", second.error
    assert session.closed and session.why == "a turn of Kimi Code's own did not end"


async def test_an_answer_that_reaches_a_worker_without_the_session_ends_its_run(
    tmp_path: Path,
) -> None:
    """A background sub-agent's question, asked in a turn, is answered on another worker:
    its session — and its task — are not there to go on, so its run records the answer and
    ends, and the turn says so; the turn's own prompt goes on."""
    catalog = FakeCatalog({"Bash": Rule(risk="irreversible")})
    async with with_governance(Harness(config=KIMI_HERE), Governance(catalog)) as harness:
        ask = {"builtin": "Bash", "args": {"command": "rm -rf build"}}
        script = [
            {"agent": LOOK, "background": {"after": 0.2, "asks": ask, "result": "cleaned"}},
            {"text": "started it"},
            END,
            {"text": "and now?"},
        ]
        target = fake(tmp_path, script)
        agent = harness.wrap(target, id="bg-gone")
        first = await say(agent, "clean up")
        [child] = await children(harness, first.run_id)

        async def paused() -> bool:
            record = await harness.runs.get(child.run_id)
            return record is not None and record.status is RunStatus.PAUSED

        await until(paused)
        second = await say(agent, "how is it going?")
        assert second.interrupt is not None
        async with with_governance(Harness(config=KIMI_HERE), Governance(catalog)) as worker:
            worker.runs = harness.runs  # another worker, on the same run store
            other = worker.wrap(target, id="bg-gone")
            events: list[Any] = []

            async def follow() -> None:
                async for event in other.events(second.run_id):
                    events.append(event)

            following = asyncio.create_task(follow())
            await until(lambda: other.watchers(second.run_id))
            done = await other.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
            await following
        assert done.status is RunStatus.SUCCESS and done.answer == "and now?", done.error
        assert warned(events) == [acp_live.GONE_SAID]
        lost = await harness.runs.get(child.run_id)
        assert lost is not None and lost.status is RunStatus.ERROR and lost.error is not None
        assert lost.error.message == acp_live.GONE


# --------------------------------------------------------------------------- what it asks
async def test_a_background_sub_agents_harness_tool_call_is_made_in_its_own_run(
    harness: Harness, tmp_path: Path
) -> None:
    """Its harness tool's call (the MCP server's, which names no caller) is made in its run:
    Kimi asks permission for it first, which says whose the call is."""
    from tests.integration.test_acp import lookup
    from tests.support.arm import arm

    ask = {"tool": "lookup", "args": {"topic": "tea"}}
    script = [
        {"agent": LOOK, "background": {"after": 0.2, "asks": ask, "result": "looked"}},
        {"text": "started"},
    ]
    agent = arm(harness.wrap(fake(tmp_path, script), id="bg-tool"), [lookup])
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    assert (await ended(harness, child.run_id)).status is RunStatus.SUCCESS
    task = recorded(tmp_path)["background"][0]["task"]
    assert recorded(tmp_path)["background"] == [
        {"task": task, "answer": "approve_once"},
        {"task": task, "result": "facts about tea"},
    ]


async def test_a_background_sub_agents_call_a_person_rejects_is_refused(
    tmp_path: Path, memory_service: FakeMemoryService
) -> None:
    """Refused, Kimi does not run the call; its log still has it (Kimi's word on its approval,
    ``rejected``, then the call with Kimi's words for why as its result), which is no call of
    the run: none is recorded, as of a call the main agent's run refused."""
    catalog = FakeCatalog({"Bash": Rule(risk="irreversible")})
    memory = memory_service.client()
    async with with_governance(
        Harness(config=KIMI_HERE, memory=memory), Governance(catalog)
    ) as harness:
        ask = {"builtin": "Bash", "args": {"command": "rm -rf build"}}
        script = [
            {"agent": LOOK, "background": {"after": 0.2, "asks": ask, "result": "left it"}},
            {"text": "started it"},
            END,
            {"text": "and now?"},
        ]
        agent = harness.wrap(fake(tmp_path, script), id="bg-rejected")
        first = await say(agent, "clean up")
        [child] = await children(harness, first.run_id)

        async def paused() -> bool:
            record = await harness.runs.get(child.run_id)
            return record is not None and record.status is RunStatus.PAUSED

        await until(paused)
        second = await say(agent, "how is it going?")
        assert second.interrupt is not None
        done = await agent.resume(second.interrupt.interrupt_id, "reject", reviewer="u1")
        assert done.status is RunStatus.SUCCESS, done.error
        # the stand-in writes the answer it was given once it has it, after the harness's reply
        await until(lambda: recorded(tmp_path).get("background"))
        assert recorded(tmp_path)["background"][0]["answer"] == "reject"
        assert (await ended(harness, child.run_id)).status is RunStatus.SUCCESS
        assert await calls_of(memory_service, harness) == []


# --------------------------------------------------------------------------- how it ends
async def test_a_background_task_stopped_in_kimi_cancels_its_run(
    harness: Harness, tmp_path: Path
) -> None:
    task = {"after": 0.2, "status": "killed"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-killed")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.CANCELLED


async def test_a_background_sub_agent_past_its_runs_budget_ends_that_run(
    harness: Harness, tmp_path: Path
) -> None:
    """Its run has the agent's budget: past it, the run ends there (``PARTIAL``) — ACP has no
    way to stop the task, which works on, its requests refused."""
    task = {"after": 0.2, "usage": {"inputOther": 700, "output": 300}, "result": "found"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-budget", budget=Budget(max_tokens=500))
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.PARTIAL


async def test_a_background_sub_agents_usage_read_before_its_launch_is_its_runs_alone(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi logs a background sub-agent's spawn, then its first model request's usage, and
    only then its task's start, the launch the turn takes: that usage, read by the turn's
    reads of the log before the launch, is the sub-agent's run's — never the turn's, and
    counted once. Before, the turn counted it, and the run never did."""
    counted: list[tuple[str, int]] = []
    account = budget.account

    def counting(runtime: Any, **usage: Any) -> None:
        counted.append((runtime.run_id, usage["input_tokens"] + usage["output_tokens"]))
        account(runtime, **usage)

    monkeypatch.setattr(budget, "account", counting)
    # the launch waits past several of the turn's reads of the log (``acp.USAGE_SECONDS``)
    early = {"early": {"inputOther": 700, "output": 300}, "launch_after": 1.5}
    script = [{"agent": LOOK, "background": {**early, "result": "found"}}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-early")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    assert (await ended(harness, child.run_id)).status is RunStatus.SUCCESS
    assert counted == [(child.run_id, 1000)]


async def test_a_task_that_ended_before_its_launch_was_read_ends_its_run(
    harness: Harness, tmp_path: Path
) -> None:
    task = {"result": "quick", "first": True}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="bg-first")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    done = await ended(harness, child.run_id)
    assert (done.status, done.output) == (RunStatus.SUCCESS, "quick")


async def test_the_next_prompt_waits_for_each_of_kimis_own_turns(
    harness: Harness, tmp_path: Path
) -> None:
    """Two tasks end one after the other, the second while Kimi's own turn for the first is
    under way: the next prompt waits for both of Kimi's turns, and is answered as its own."""
    first_task = {"after": 0.1, "result": "a", "own_turn": 0.6}
    second_task = {"after": 0.3, "result": "b", "own_turn": 0.3}
    script = [
        {"agent": LOOK, "background": first_task},
        {"agent": {**LOOK, "prompt": "other"}, "background": second_task},
        {"text": "started"},
        END,
        {"text": "next"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="bg-two")
    await say(agent, "look twice")
    session = kept(agent)
    assert session is not None
    await until(lambda: session.injected)
    second = await say(agent, "and?")
    assert second.status is RunStatus.SUCCESS and second.answer == "next", second.error
    assert "queued" not in recorded(tmp_path)


async def test_an_agent_that_cannot_be_started_fails_the_run(
    harness: Harness, tmp_path: Path
) -> None:
    from trellis.harness.adapters.acp import ACPAgent

    target = ACPAgent(command=(str(tmp_path / "no-such-agent"),))
    done = await harness.wrap(target, id="missing").run("hi", user=USER)
    assert done.status is RunStatus.ERROR and done.error is not None
    assert "no-such-agent" in done.error.message


async def test_an_agent_the_harness_keeps_no_log_of_is_taken_at_its_word(
    harness: Harness, tmp_path: Path
) -> None:
    """With no log to read, a turn that ended with nothing said is no queued prompt: it is the
    agent's answer (none)."""
    agent = harness.wrap(fake(tmp_path, [], profile=None), id="no-log")
    done = await agent.run("hi", user=USER)
    assert done.status is RunStatus.SUCCESS and done.answer is None


async def test_a_harness_tool_call_no_run_can_make_is_refused(
    harness: Harness, tmp_path: Path
) -> None:
    """A harness tool's call that comes with no word of whose it is (no permission asked
    first) while no turn is served has no run to make it: refused, and the next run told."""
    from tests.integration.test_acp import lookup
    from tests.support.arm import arm

    task = {"after": 0.5, "calls": {"tool": "lookup", "args": {"topic": "tea"}}, "result": "x"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}, END, {"text": "next"}]
    agent = arm(harness.wrap(fake(tmp_path, script), id="bg-unasked"), [lookup])
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    await ended(harness, child.run_id)
    assert recorded(tmp_path)["background"][0]["result"] == shared.UNATTENDED
    events = [e async for e in agent.stream("and?", user=USER, thread=THREAD)]
    assert warned(events) == [
        "background work made tool calls while no run of the conversation was under way: "
        "they were refused, not run (lookup x1)"
    ]


async def test_a_harness_tool_call_of_a_background_run_that_ended_is_refused(
    harness: Harness, tmp_path: Path
) -> None:
    """Its run ended (cancelled) between Kimi's permission request and the call it allowed:
    there is no run to make the call — refused."""
    from tests.integration.test_acp import lookup
    from tests.support.arm import arm

    ask = {"tool": "lookup", "args": {"topic": "tea"}}
    task = {"after": 0.2, "asks": ask, "call_after": 1.0, "result": "x"}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = arm(harness.wrap(fake(tmp_path, script), id="bg-over"), [lookup])
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    await until(lambda: recorded(tmp_path).get("background"))
    await agent.cancel(child.run_id, reason="enough")
    await until(lambda: len(recorded(tmp_path)["background"]) == 2)
    assert recorded(tmp_path)["background"][1]["result"] == shared.UNATTENDED


async def test_with_no_log_of_the_agent_a_background_sub_agent_is_cut_off_with_its_attempt(
    harness: Harness, tmp_path: Path
) -> None:
    """An agent the harness keeps no log of (its profile names no usage log): nothing says
    when its background task ends, so its process is never kept for one and the sub-agent's
    run is cut off with the attempt (``ERROR``), never ``SUCCESS`` at its launch."""
    import dataclasses

    from trellis.harness.adapters.acp import KIMI

    profile = dataclasses.replace(KIMI, usage=None)
    script = [{"agent": LOOK, "background": {"after": 30, "result": "x"}}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script, profile=profile), id="bg-no-log")
    first = await say(agent, "look")
    [child] = await children(harness, first.run_id)
    assert child.status is RunStatus.ERROR and child.error is not None
    assert child.error.message == CUT_OFF


# --------------------------------------------------------------------------- skills given
def sql_skills() -> Any:
    """A skill store with one skill (``kimi(skills=...)``'s), and the skills of it."""
    from tests.support.skills import SkillStore

    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL.")
    return store


def homes(tmp_path: Path) -> list[str]:
    """The home each process started was given (its ``KIMI_CODE_HOME``), in order."""
    return [s["env"]["KIMI_CODE_HOME"] for s in recorded(tmp_path).get("started", [])]


def on_disk(folder: str) -> bool:
    return Path(folder).exists()


@pytest.mark.parametrize("given", [True, False], ids=["with-skills", "without-skills"])
async def test_a_background_sub_agent_works_on_after_its_turn_with_skills_too(
    harness: Harness, tmp_path: Path, given: bool
) -> None:
    """F-50. An agent given skills: the turn that launched a background sub-agent ends at once,
    its process kept while the sub-agent works, which ends with what it said; the next turn is
    served by that process — as for an agent given none. The home of the skills stays while
    the process reads it and is removed once it ended."""
    from trellis.skills import combine

    script = [
        *([{"skills": True}] if given else []),  # what its skills folder holds
        {"agent": LOOK, "background": {"after": 1.0, "result": "found tea"}},
        {"text": "started it"},
        END,
        {"text": "anything else?"},
    ]
    skills = combine(sql_skills()) if given else None
    agent = harness.wrap(fake(tmp_path, script, skills=skills), id="bg-skills")
    first = await say(agent, "look for tea in the background")
    assert first.status is RunStatus.SUCCESS and first.answer == "started it", first.error
    [child] = await children(harness, first.run_id)
    session = kept(agent)
    assert session is not None, "the turn's process was not kept"
    [home] = homes(tmp_path)
    if given:
        [read] = recorded(tmp_path)["skills"]
        assert "Check every JOIN." in read["files"]["sql-review/SKILL.md"]
    assert on_disk(home)  # its process reads it
    done = await ended(harness, child.run_id)
    assert done.status is RunStatus.SUCCESS and done.output == "found tea", done.error
    second = await say(agent, "what else?")
    assert second.answer == "anything else?" and started(tmp_path) == 1
    # that turn ended with nothing at work: its process ended, and the skills' home with it
    assert kept(agent) is None and session.closed
    assert on_disk(home) is not given


async def test_skills_edited_between_two_turns_start_a_new_process_and_end_the_old_ones_work(
    harness: Harness, tmp_path: Path
) -> None:
    """The skills changed while a sub-agent worked in the background: the next turn reads the
    versions it pinned, in a new process (a home of its own skills); the old process ends, and
    the sub-agent's run with it, saying why; its home is removed."""
    from trellis.skills import combine

    store = sql_skills()
    script = [
        {"agent": LOOK, "background": {"after": 30.0, "result": "never"}},
        {"text": "started it"},
        END,
        {"skills": True},
        {"text": "ok"},
    ]
    agent = harness.wrap(fake(tmp_path, script, skills=combine(store)), id="bg-edited")
    first = await say(agent, "look for tea in the background")
    [child] = await children(harness, first.run_id)
    assert kept(agent) is not None
    store.put("sql-review", "Check every index.", description="Reviews SQL.")
    second = await say(agent, "and now?")
    assert second.status is RunStatus.SUCCESS, second.error
    old, new = homes(tmp_path)
    assert old != new
    [read] = recorded(tmp_path)["skills"]
    assert "Check every index." in read["files"]["sql-review/SKILL.md"]
    replaced = await ended(harness, child.run_id)
    assert replaced.status is RunStatus.ERROR and replaced.error is not None
    assert "settings are not the ones it was started with" in replaced.error.message
    assert not on_disk(old)


async def test_two_chats_with_the_same_skills_share_their_home_while_either_process_lives(
    harness: Harness, tmp_path: Path
) -> None:
    from trellis.skills import combine

    script = [{"agent": LOOK, "background": {"after": 30.0, "result": "never"}}, {"text": "go"}]
    agent = harness.wrap(fake(tmp_path, script, skills=combine(sql_skills())), id="bg-two")
    await agent.run("look", user=USER, thread="one")
    await agent.run("look", user=USER, thread="two")
    one, two = homes(tmp_path)
    assert one == two and started(tmp_path) == 2
    adapter = agent.adapter
    assert isinstance(adapter, ACPAdapter)
    await adapter.live.close(conversation_key("default", USER, "one"), "a test closed it")
    assert on_disk(one)  # the other chat's process still reads it
    await adapter.live.close(conversation_key("default", USER, "two"), "a test closed it")
    assert not on_disk(one)


async def test_closing_the_harness_removes_the_skills_home_of_a_kept_process(
    tmp_path: Path,
) -> None:
    from trellis.skills import combine

    h = Harness(config=KIMI_HERE)
    script = [{"agent": LOOK, "background": {"after": 30.0, "result": "never"}}, {"text": "go"}]
    agent = h.wrap(fake(tmp_path, script, skills=combine(sql_skills())), id="bg-closed")
    await say(agent, "look")
    [home] = homes(tmp_path)
    assert kept(agent) is not None and on_disk(home)
    await h.aclose()
    assert not on_disk(home)


async def test_a_chat_cancelled_while_its_skills_home_is_made_leaves_it_to_a_chat_waiting_for_it(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two chats pin the same skills: the first is cancelled while their home is made, the
    second comes for it before that making ends. The home is made once and is the second's:
    its turn is served there and its process reads it; it is removed once that process ended,
    and nothing holds it any more."""
    import threading

    from trellis.harness import skills as harness_skills
    from trellis.harness.adapters.acp import RunHome
    from trellis.skills import combine

    let_go, makings = threading.Event(), []
    make = RunHome._of_skills  # pyright: ignore[reportPrivateUsage]

    def slow(home: RunHome, root: Path) -> None:
        makings.append(root)
        let_go.wait(10)
        make(home, root)

    monkeypatch.setattr(RunHome, "_of_skills", slow)
    script = [{"agent": LOOK, "background": {"after": 30.0, "result": "never"}}, {"text": "go"}]
    target = fake(tmp_path, script, skills=combine(sql_skills()))
    agent = harness.wrap(target, id="bg-making")
    first = asyncio.create_task(agent.run("look", user=USER, thread="one"))
    await until(lambda: makings)
    [root] = makings
    [run] = [s async for s in harness.runs.iterate(agent_id="bg-making")]
    await agent.cancel(run.run_id, reason="the user left")
    assert (await first).status is RunStatus.CANCELLED
    held = harness_skills._HELD  # pyright: ignore[reportPrivateUsage]
    left = held[root].count  # what the first left of its holding, the making still under way
    second = asyncio.create_task(agent.run("look", user=USER, thread="two"))
    await until(lambda: held[root].count == left + 1)  # the second waits for that making
    let_go.set()
    done = await second
    assert done.status is RunStatus.SUCCESS and done.answer == "go", done.error
    assert makings == [root] and started(tmp_path) == 1  # made once; the first started nothing
    [home] = homes(tmp_path)
    assert Path(home).is_relative_to(root) and on_disk(home)  # its process reads it
    adapter = agent.adapter
    assert isinstance(adapter, ACPAdapter)
    await adapter.live.close(conversation_key("default", USER, "two"), "a test closed it")
    assert not root.exists() and root not in held


async def test_a_background_sub_agents_call_decided_on_its_request_has_both_its_hooks(
    tmp_path: Path,
) -> None:
    """Its own call, decided on Kimi's permission request, has its ``before_tool`` hooks and,
    once it ran, its ``after_tool`` hooks, as a foreground sub-agent's does."""
    from tests.integration.test_acp import SeenHooks

    hooks = SeenHooks()
    async with Harness(config=KIMI_HERE) as harness:
        ask = {"builtin": "Bash", "args": {"command": "ls"}, "output": "a b"}
        script = [
            {"agent": LOOK, "background": {"after": 0.2, "asks": ask, "result": "looked"}},
            {"text": "started it"},
        ]
        agent = harness.wrap(fake(tmp_path, script), id="bg-hooks", hooks=[hooks])
        first = await say(agent, "look in the background")
        [child] = await children(harness, first.run_id)
        assert (await ended(harness, child.run_id)).status is RunStatus.SUCCESS
    assert [s for s in hooks.seen if s[1] == "Bash"] == [("before", "Bash"), ("after", "Bash")]


async def test_the_turn_kimi_runs_by_itself_is_a_governed_run_of_the_chat(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi goes on by itself once its background sub-agent ended, with a call of its own: a
    run of the chat's own answers for it (``live.Own``), the call decided and recorded once in
    it, what Kimi said its answer. Before, the call was refused."""
    notified = {"builtin": "Read", "args": {"path": "notes.txt"}, "output": "the notes"}
    task = {"after": 0.3, "result": "found", "notified": notified, "says": "The report is ready."}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}, END, {"text": "next"}]
    ran: list[tuple[str, str]] = []

    class Seen(Hooks):
        async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
            runtime = current()
            assert runtime is not None
            ran.append((call.tool, runtime.run_id))
            return outcome

    agent = harness.wrap(fake(tmp_path, script), id="kimi-own", hooks=[Seen()])
    first = await say(agent, "look, then write")
    [child] = await children(harness, first.run_id)
    assert (await ended(harness, child.run_id)).output == "found"

    await until(lambda: own_runs(harness, RunStatus.SUCCESS, RunStatus.ERROR))
    [told] = await own_runs(harness, RunStatus.SUCCESS, RunStatus.ERROR)
    assert told.status is RunStatus.SUCCESS and told.output == "The report is ready.", told.error
    assert recorded(tmp_path)["own"][0]["answer"] == "approve_once"
    assert ran[-1] == ("Read", told.run_id) and len([r for r in ran if r[0] == "Read"]) == 1
    events = [e async for e in agent.stream("and?", user=USER, thread=THREAD)]
    assert events[-1].data["result"] == "next" and warned(events) == []
    assert len(await own_runs(harness, RunStatus.SUCCESS)) == 1  # told once


@pytest.mark.parametrize("calls", [True, False], ids=["with-calls", "words-alone"])
async def test_two_tasks_that_end_together_are_one_turn_of_the_chats_own(
    harness: Harness, tmp_path: Path, calls: bool
) -> None:
    """The second of two background sub-agents ends while Kimi's own turn for the first is
    under way: Kimi steers it into that turn, ends it after its step with no answer
    (``continuation: turn``) and goes on in another, which answers for both (Kimi 2.8.1's log).
    The chat gets one run, one answer, no error. Before, the first of the two turns was a run
    that failed (``the run ended with no answer``)."""
    read = {"builtin": "Read", "args": {"path": "notes.txt"}}
    asks = {"notified": read} if calls else {}
    first = {"after": 0.3, "result": "a", "joined": True, **asks}
    second = {"after": 0.6, "result": "b", "joins": True, **asks, "says": "Both are done."}
    script = [
        {"agent": LOOK, "background": first},
        {"agent": {**LOOK, "prompt": "other"}, "background": second},
        {"text": "started"},
        END,
        {"text": "next"},
    ]
    agent = harness.wrap(fake(tmp_path, script), id="kimi-together")
    done = await say(agent, "look twice")
    ended_runs = (RunStatus.SUCCESS, RunStatus.ERROR)
    await until(lambda: own_runs(harness, *ended_runs))
    [told] = await own_runs(harness, *ended_runs)
    assert told.status is RunStatus.SUCCESS and told.output == "Both are done.", told.error
    for child in await children(harness, done.run_id):
        assert (await ended(harness, child.run_id)).status is RunStatus.SUCCESS
    assert (await say(agent, "and?")).answer == "next"
    assert len(await own_runs(harness, *ended_runs, RunStatus.RUNNING)) == 1


async def own_runs(h: Harness, *statuses: RunStatus) -> list[Any]:
    """The runs of the chat no message started (``background.notify``) that are ``statuses``."""
    found = [s async for s in h.runs.iterate(thread_id=THREAD)]
    records = [await h.runs.get(s.run_id) for s in found]
    own = [r for r in records if r is not None and NOTIFIED in r.metadata]
    return [r for r in own if r.status in statuses]


async def test_a_call_of_kimis_own_turn_that_asks_a_person_pauses_the_chats_own_run(
    tmp_path: Path,
) -> None:
    """A write in the turn Kimi runs by itself asks a person as any turn's does: the chat's own
    run pauses with it, and goes on with the answer in the session."""
    write = {"builtin": "Write", "args": {"path": "notes.txt", "content": "x"}}
    task = {"after": 0.3, "result": "found", "notified": write}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}, END, write, {"text": "ok"}]
    catalog = FakeCatalog({"Write": Rule(risk="write", approve_when="true")})
    async with with_governance(
        Harness(config=Settings(host_execution="allow")), Governance(catalog)
    ) as h:
        agent = h.wrap(fake(tmp_path, script), id="kimi-own-asks")
        await say(agent, "look, then write")
        await until(lambda: own_runs(h, RunStatus.PAUSED))
        [paused] = await own_runs(h, RunStatus.PAUSED)
        assert paused.awaiting.tool_call.tool == "Write"
        done = await agent.resume(paused.awaiting.interrupt_id, "approve", reviewer=USER)
        assert done.status is RunStatus.SUCCESS and done.answer == "ok", done.error
        assert done.run_id == paused.run_id
        assert len(await own_runs(h, RunStatus.SUCCESS)) == 1


async def test_what_kimi_says_of_a_background_commands_end_reaches_the_chat(
    harness: Harness, tmp_path: Path
) -> None:
    """A command in the background has no run of its own: what Kimi says once it ended is told
    by a run of the chat's own; before, it reached nobody."""
    command = {"command": "make build", "run_in_background": True}
    task = {"after": 0.3, "says": "The build passed."}
    script = [{"builtin": "Bash", "args": command, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="kimi-build")
    await say(agent, "build it")
    await until(lambda: own_runs(harness, RunStatus.SUCCESS))
    [told] = await own_runs(harness, RunStatus.SUCCESS)
    assert told.output == "The build passed."


async def test_kimis_own_turn_that_ends_with_no_word_ends_the_chats_own_run(
    harness: Harness, tmp_path: Path
) -> None:
    """It made a call and said nothing: its run ends all the same, nothing made up."""
    task = {"after": 0.3, "result": "x", "notified": {"builtin": "Read", "args": {"path": "a"}}}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="kimi-silent")
    await say(agent, "look")
    done = (RunStatus.SUCCESS, RunStatus.ERROR)
    await until(lambda: own_runs(harness, *done))
    [told] = await own_runs(harness, *done)
    assert told.output is None


async def test_the_chats_own_run_fails_when_kimis_session_closes_under_it(
    harness: Harness, tmp_path: Path
) -> None:
    """The session closes in the turn Kimi runs by itself: the run that answers for it ends as
    an error that says so, never left waiting."""
    read = {"builtin": "Read", "args": {"path": "a"}}
    task = {"after": 0.3, "result": "x", "notified": read, "own_turn": 30.0}
    script = [{"agent": LOOK, "background": task}, {"text": "started"}]
    agent = harness.wrap(fake(tmp_path, script), id="kimi-closed")
    await say(agent, "look")
    await until(lambda: "own" in recorded(tmp_path))
    assert isinstance(agent.adapter, ACPAdapter)
    await agent.adapter.live.close(conversation_key("default", USER, THREAD), "a test closed it")
    await until(lambda: own_runs(harness, RunStatus.ERROR))
    [told] = await own_runs(harness, RunStatus.ERROR)
    assert told.error.message == acp.OWN_TURN_LOST
